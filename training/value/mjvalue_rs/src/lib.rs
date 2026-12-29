//! mjvalue_rs：场况模型的高吞吐数据管线（PyO3 扩展）。
//!
//! - `Stream`：多线程回放压缩牌谱块，按“抽半庄 → 每座位抽 k 个决策点”产生样本，
//!   经有限缓冲区随机混合后按批交给 Python（numpy 数组，零拷贝移交所有权）。
//!   轨迹模式（trajectory=true，v2 全局场况模型用）：按“抽半庄 → 抽局 → 抽座位”保留整条轨迹，
//!   缓冲区以轨迹为单位随机混合、每条只用一次，同一条轨迹的样本在一个批次里连续出现。
//! - `process_game`：单场全部样本（测试 / 与 libriichi GameplayLoader 对拍用）。
//! - `process_games`：自对弈牌谱多场并行编码（轨迹模式，指定座位）。
//! - `tokens_for_events`：推理时把 MJAI 事件前缀转换为玩家视角事件 token。

mod game;
mod luck;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use anyhow::{Context, Result, bail};
use crossbeam_channel::{Receiver, bounded};
use memmap2::Mmap;
use numpy::{PyArray1, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use game::{EV_FIELDS, GameOptions, OBS_CHANNELS, OBS_SIZE, OBS_TILES, ORACLE_ROWS, ORACLE_SIZE, Sample};

struct Order {
    perm: Vec<u32>,
    pos: usize,
    epoch: u64,
}

#[derive(Default)]
struct Stats {
    games_ok: AtomicU64,
    games_failed: AtomicU64,
    samples: AtomicU64,
    epochs_started: AtomicU64,
}

fn game_rng(seed: u64, game_ref: u32, epoch: u64) -> ChaCha8Rng {
    let mix = seed ^ (game_ref as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ epoch.wrapping_mul(0xD1B5_4A32_D192_ED03);
    ChaCha8Rng::seed_from_u64(mix)
}

fn read_game(blob: &[u8], offset: u64, length: u32) -> Result<String> {
    let start = offset as usize;
    let end = start + length as usize;
    if end > blob.len() {
        bail!("index out of blob bounds");
    }
    let raw = zstd::bulk::decompress(&blob[start..end], 64 << 20).context("zstd")?;
    String::from_utf8(raw).context("utf8")
}

/// 多线程样本流。shuffle=false 且 loop_forever=false 时用于验证：每场按 (种子, 牌局) 确定性抽样，
/// 遍历一次后结束，结果与线程数无关（批次顺序可能不同，汇总指标不变）。
#[pyclass]
struct Stream {
    rx: Option<Receiver<Vec<Sample>>>,
    stop: Arc<AtomicBool>,
    workers: Vec<JoinHandle<()>>,
    buffer: Vec<(Sample, u8)>,
    /// 轨迹模式的缓冲区：每个元素是一条完整轨迹；traj_buffered 为其中样本总数
    traj_buffer: Vec<Vec<Sample>>,
    traj_buffered: usize,
    trajectory: bool,
    batch_size: usize,
    reuse: u8,
    buffer_samples: usize,
    shuffle: bool,
    with_tokens: bool,
    rng: ChaCha8Rng,
    exhausted: bool,
    stats: Arc<Stats>,
    failures: Arc<Mutex<Vec<String>>>,
}

#[pymethods]
impl Stream {
    #[new]
    #[pyo3(signature = (blob_path, offsets, lengths, game_refs, *, k_per_seat, batch_size, threads, seed,
                        shuffle = true, loop_forever = true, with_obs = true, with_tokens = true,
                        buffer_samples = 16384, reuse = 1, with_oracle = false, trajectory = false,
                        kyoku_per_game = 1, seats_per_kyoku = 1))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        blob_path: String,
        offsets: Vec<u64>,
        lengths: Vec<u32>,
        game_refs: Vec<u32>,
        k_per_seat: usize,
        batch_size: usize,
        threads: usize,
        seed: u64,
        shuffle: bool,
        loop_forever: bool,
        with_obs: bool,
        with_tokens: bool,
        buffer_samples: usize,
        reuse: u8,
        with_oracle: bool,
        trajectory: bool,
        kyoku_per_game: usize,
        seats_per_kyoku: usize,
    ) -> PyResult<Self> {
        let n = offsets.len();
        if n == 0 || lengths.len() != n || game_refs.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err("offsets/lengths/game_refs 长度不一致或为空"));
        }
        if batch_size == 0 || threads == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err("batch_size/threads 必须为正"));
        }
        let file = std::fs::File::open(&blob_path)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{blob_path}: {e}")))?;
        // SAFETY: 只读映射；训练期间数据块文件不会被修改
        let blob = Arc::new(unsafe { Mmap::map(&file) }.map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?);
        let index = Arc::new((offsets, lengths, game_refs));
        let mut first = ChaCha8Rng::seed_from_u64(seed);
        let mut perm: Vec<u32> = (0..n as u32).collect();
        if shuffle {
            shuffle_in_place(&mut perm, &mut first);
        }
        let order = Arc::new(Mutex::new(Order { perm, pos: 0, epoch: 0 }));
        let stop = Arc::new(AtomicBool::new(false));
        let stats = Arc::new(Stats::default());
        stats.epochs_started.store(1, Ordering::Relaxed);
        let failures = Arc::new(Mutex::new(Vec::new()));
        let (tx, rx) = bounded::<Vec<Sample>>(threads * 8);
        let opts = Arc::new(GameOptions { k_per_seat, with_obs, with_oracle, trajectory, kyoku_per_game, seats_per_kyoku,
                                          seats: None });

        let mut workers = Vec::with_capacity(threads);
        for _ in 0..threads {
            let (tx, blob, index, order, stop, stats, failures, opts) =
                (tx.clone(), blob.clone(), index.clone(), order.clone(), stop.clone(), stats.clone(), failures.clone(), opts.clone());
            workers.push(std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let (i, epoch) = {
                        let mut o = order.lock().unwrap();
                        if o.pos == o.perm.len() {
                            if !loop_forever {
                                return;
                            }
                            o.epoch += 1;
                            o.pos = 0;
                            if shuffle {
                                let mut r = ChaCha8Rng::seed_from_u64(seed.wrapping_add(o.epoch.wrapping_mul(7919)));
                                shuffle_in_place(&mut o.perm, &mut r);
                            }
                            stats.epochs_started.fetch_add(1, Ordering::Relaxed);
                        }
                        let i = o.perm[o.pos] as usize;
                        o.pos += 1;
                        (i, o.epoch)
                    };
                    let (offs, lens, refs) = &*index;
                    let result = read_game(&blob, offs[i], lens[i]).and_then(|text| {
                        let mut rng = game_rng(seed, refs[i], epoch);
                        game::process_game(&text, refs[i], &opts, &mut rng)
                    });
                    match result {
                        Ok(samples) => {
                            stats.games_ok.fetch_add(1, Ordering::Relaxed);
                            stats.samples.fetch_add(samples.len() as u64, Ordering::Relaxed);
                            if tx.send(samples).is_err() {
                                return; // 接收端已关闭
                            }
                        }
                        Err(e) => {
                            stats.games_failed.fetch_add(1, Ordering::Relaxed);
                            let mut f = failures.lock().unwrap();
                            if f.len() < 50 {
                                f.push(format!("game_ref {}: {e:#}", refs[i]));
                            }
                        }
                    }
                }
            }));
        }
        drop(tx);
        Ok(Self {
            rx: Some(rx),
            stop,
            workers,
            buffer: Vec::with_capacity(if trajectory { 0 } else { buffer_samples + 4096 }),
            traj_buffer: Vec::new(),
            traj_buffered: 0,
            trajectory,
            batch_size,
            // 轨迹模式每条轨迹只用一次
            reuse: if trajectory { 1 } else { reuse.max(1) },
            buffer_samples: buffer_samples.max(batch_size),
            shuffle,
            with_tokens,
            rng: ChaCha8Rng::seed_from_u64(seed ^ 0xA5A5_A5A5),
            exhausted: false,
            stats,
            failures,
        })
    }

    /// 取下一批；验证模式遍历完后返回 None。等待数据时释放 GIL。
    fn next_batch<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        if self.trajectory {
            return self.next_traj_batch(py);
        }
        let target = if self.shuffle { self.buffer_samples } else { self.batch_size };
        let rx = self.rx.clone();
        let reuse = self.reuse;
        let (buffer, exhausted) = (&mut self.buffer, &mut self.exhausted);
        py.allow_threads(|| {
            if let Some(rx) = rx {
                while !*exhausted && buffer.len() < target {
                    match rx.recv() {
                        Ok(samples) => buffer.extend(samples.into_iter().map(|s| (s, reuse))),
                        Err(_) => *exhausted = true,
                    }
                }
            }
        });
        if self.buffer.is_empty() {
            return Ok(None);
        }
        let take = self.batch_size.min(self.buffer.len());
        let batch: Vec<Sample> = if self.shuffle {
            (0..take)
                .map(|_| {
                    // 每个样本最多被取 reuse 次（每次进入不同的随机批次）；最后一次取用时移出缓冲区
                    let j = self.rng.random_range(0..self.buffer.len());
                    if self.buffer[j].1 > 1 {
                        self.buffer[j].1 -= 1;
                        self.buffer[j].0.clone()
                    } else {
                        self.buffer.swap_remove(j).0
                    }
                })
                .collect()
        } else {
            self.buffer.drain(..take).map(|(s, _)| s).collect()
        };
        Ok(Some(batch_to_dict(py, &batch, self.with_tokens)?))
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("games_ok", self.stats.games_ok.load(Ordering::Relaxed))?;
        d.set_item("games_failed", self.stats.games_failed.load(Ordering::Relaxed))?;
        d.set_item("samples", self.stats.samples.load(Ordering::Relaxed))?;
        d.set_item("epochs_started", self.stats.epochs_started.load(Ordering::Relaxed))?;
        d.set_item("buffered", self.buffer.len())?;
        d.set_item("failures", self.failures.lock().unwrap().clone())?;
        Ok(d)
    }

    fn close(&mut self) {
        self.shutdown();
    }
}

impl Stream {
    /// 轨迹模式取批：缓冲区攒够 buffer_samples 个样本后，随机取整条轨迹拼成一批（样本数 >= batch_size，
    /// 最后一条轨迹不截断，所以批量会略有浮动）；验证模式按顺序取。
    fn next_traj_batch<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let target = if self.shuffle { self.buffer_samples } else { self.batch_size };
        let rx = self.rx.clone();
        let (buffer, buffered, exhausted) = (&mut self.traj_buffer, &mut self.traj_buffered, &mut self.exhausted);
        py.allow_threads(|| {
            if let Some(rx) = rx {
                while !*exhausted && *buffered < target {
                    match rx.recv() {
                        Ok(samples) => {
                            *buffered += samples.len();
                            split_trajectories(samples, buffer);
                        }
                        Err(_) => *exhausted = true,
                    }
                }
            }
        });
        if self.traj_buffer.is_empty() {
            return Ok(None);
        }
        let mut batch: Vec<Sample> = Vec::with_capacity(self.batch_size + 64);
        let mut traj_id: Vec<u32> = Vec::with_capacity(self.batch_size + 64);
        let mut n_traj = 0u32;
        while batch.len() < self.batch_size && !self.traj_buffer.is_empty() {
            let traj = if self.shuffle {
                let j = self.rng.random_range(0..self.traj_buffer.len());
                self.traj_buffer.swap_remove(j)
            } else {
                self.traj_buffer.remove(0)
            };
            self.traj_buffered -= traj.len();
            traj_id.extend(std::iter::repeat_n(n_traj, traj.len()));
            batch.extend(traj);
            n_traj += 1;
        }
        let d = batch_to_dict(py, &batch, self.with_tokens)?;
        d.set_item("traj", PyArray1::from_vec(py, traj_id.into_iter().map(i64::from).collect::<Vec<_>>()))?;
        Ok(Some(d))
    }

    fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.rx.take(); // 关闭接收端，阻塞在 send 上的线程随即退出
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// 一场牌局的样本（按座位、再按局排列）切成 (座位, 局) 轨迹。
fn split_trajectories(samples: Vec<Sample>, out: &mut Vec<Vec<Sample>>) {
    let mut cur: Vec<Sample> = Vec::new();
    for s in samples {
        if let Some(last) = cur.last() {
            if last.seat != s.seat || last.kyoku != s.kyoku {
                out.push(std::mem::take(&mut cur));
            }
        }
        cur.push(s);
    }
    if !cur.is_empty() {
        out.push(cur);
    }
}

fn shuffle_in_place(v: &mut [u32], rng: &mut ChaCha8Rng) {
    for i in (1..v.len()).rev() {
        let j = rng.random_range(0..=i);
        v.swap(i, j);
    }
}

fn batch_to_dict<'py>(py: Python<'py>, batch: &[Sample], with_tokens: bool) -> PyResult<Bound<'py, PyDict>> {
    let b = batch.len();
    let d = PyDict::new(py);
    let has_obs = batch.iter().all(|s| s.obs.len() == OBS_SIZE);
    if has_obs {
        let mut obs = Vec::with_capacity(b * OBS_SIZE);
        for s in batch {
            obs.extend_from_slice(&s.obs);
        }
        d.set_item("obs_f16_bits", PyArray1::from_vec(py, obs).reshape([b, OBS_CHANNELS, OBS_TILES])?)?;
    }
    if batch.iter().all(|s| s.oracle.len() == ORACLE_SIZE) && !batch.is_empty() {
        let mut oracle = Vec::with_capacity(b * ORACLE_SIZE);
        for s in batch {
            oracle.extend_from_slice(&s.oracle);
        }
        d.set_item("oracle_f16_bits", PyArray1::from_vec(py, oracle).reshape([b, ORACLE_ROWS, OBS_TILES])?)?;
    }
    let mut mask = Vec::with_capacity(b * game::ACTION_SPACE);
    for s in batch {
        mask.extend_from_slice(&s.mask);
    }
    d.set_item("mask", PyArray1::from_vec(py, mask).reshape([b, game::ACTION_SPACE])?)?;
    if with_tokens {
        let l = batch.iter().map(|s| s.tokens.len()).max().unwrap_or(1).max(1);
        let mut tok = vec![0u8; b * l * EV_FIELDS];
        for (i, s) in batch.iter().enumerate() {
            for (j, t) in s.tokens.iter().enumerate() {
                let o = (i * l + j) * EV_FIELDS;
                tok[o..o + EV_FIELDS].copy_from_slice(t);
            }
        }
        d.set_item("tokens", PyArray1::from_vec(py, tok).reshape([b, l, EV_FIELDS])?)?;
    }
    macro_rules! col {
        ($name:literal, $f:expr) => {
            d.set_item($name, PyArray1::from_vec(py, batch.iter().map($f).collect::<Vec<_>>()))?;
        };
    }
    col!("n_tokens", |s: &Sample| s.tokens.len() as u16);
    col!("action", |s: &Sample| s.action as i64);
    col!("kan_select", |s: &Sample| s.kan_select);
    col!("seat", |s: &Sample| s.seat as i64);
    col!("kyoku", |s: &Sample| s.kyoku as i64);
    col!("n_kyoku", |s: &Sample| s.n_kyoku as i64);
    col!("at_turn", |s: &Sample| s.at_turn);
    col!("shanten", |s: &Sample| s.shanten);
    col!("deal_in", |s: &Sample| s.deal_in);
    col!("outcome", |s: &Sample| s.outcome as i64);
    col!("game_ref", |s: &Sample| s.game_ref as i64);
    col!("event_idx", |s: &Sample| s.event_idx as i64);
    col!("step", |s: &Sample| s.step as i64);
    col!("traj_len", |s: &Sample| s.traj_len as i64);
    Ok(d)
}

/// 单场牌谱的全部样本（k_per_seat=0）或抽样样本。错误时抛出 ValueError，附原因。
/// seats（轨迹模式）：只保留这些座位在全部局的决策点，例如自对弈里学习者坐的座位。
#[pyfunction]
#[pyo3(signature = (text, game_ref = 0, k_per_seat = 0, seed = 0, with_obs = true, with_oracle = false,
                    trajectory = false, kyoku_per_game = 0, seats_per_kyoku = 4, seats = None))]
#[allow(clippy::too_many_arguments)]
fn process_game<'py>(py: Python<'py>, text: &str, game_ref: u32, k_per_seat: usize, seed: u64, with_obs: bool,
                     with_oracle: bool, trajectory: bool, kyoku_per_game: usize, seats_per_kyoku: usize,
                     seats: Option<Vec<u8>>) -> PyResult<Bound<'py, PyDict>> {
    let seats = seats.map(|v| {
        let mut m = [false; 4];
        for s in v {
            m[(s % 4) as usize] = true;
        }
        m
    });
    let opts = GameOptions { k_per_seat, with_obs, with_oracle, trajectory, kyoku_per_game, seats_per_kyoku, seats };
    let mut rng = game_rng(seed, game_ref, 0);
    let samples = game::process_game(text, game_ref, &opts, &mut rng)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{e:#}")))?;
    batch_to_dict(py, &samples, true)
}

/// 自对弈用：多场牌谱并行编码（轨迹模式，每场只保留 seats[i] 的座位），game_ref = 在 texts 里的下标。
/// 结果按场的顺序拼接，与逐场调用 process_game 再拼接完全相同；编码时释放 GIL，用 threads 个线程（0 = 全部核）。
/// v4 观测里的 sp 特征很耗 CPU，单线程逐场编码会成为自对弈的瓶颈。
#[pyfunction]
#[pyo3(signature = (texts, seats, with_obs = true, with_oracle = false, threads = 0, with_tokens = true))]
fn process_games<'py>(py: Python<'py>, texts: Vec<String>, seats: Vec<Vec<u8>>, with_obs: bool, with_oracle: bool,
                      threads: usize, with_tokens: bool) -> PyResult<Bound<'py, PyDict>> {
    if texts.len() != seats.len() {
        return Err(pyo3::exceptions::PyValueError::new_err("texts 与 seats 长度不同"));
    }
    let n = texts.len();
    let threads = if threads == 0 { std::thread::available_parallelism().map_or(4, |v| v.get()) } else { threads }.clamp(1, n.max(1));
    let next = AtomicU64::new(0);
    let results: Vec<(usize, Result<Vec<Sample>>)> = py.allow_threads(|| {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .map(|_| {
                    scope.spawn(|| {
                        let mut out = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed) as usize;
                            if i >= n {
                                break;
                            }
                            let mut m = [false; 4];
                            for &s in &seats[i] {
                                m[(s % 4) as usize] = true;
                            }
                            let opts = GameOptions { k_per_seat: 0, with_obs, with_oracle, trajectory: true, kyoku_per_game: 0,
                                                     seats_per_kyoku: 4, seats: Some(m) };
                            let mut rng = game_rng(0, i as u32, 0);
                            out.push((i, game::process_game(&texts[i], i as u32, &opts, &mut rng)));
                        }
                        out
                    })
                })
                .collect();
            handles.into_iter().flat_map(|h| h.join().expect("encode thread panicked")).collect()
        })
    });
    let mut per_game: Vec<Option<Vec<Sample>>> = (0..n).map(|_| None).collect();
    for (i, r) in results {
        per_game[i] = Some(r.map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("第 {i} 场：{e:#}")))?);
    }
    let samples: Vec<Sample> = per_game.into_iter().flatten().flatten().collect();
    batch_to_dict(py, &samples, with_tokens)
}

/// 推理用：MJAI 事件 JSON 行（可为进行中的牌局）→ seat 视角本局 token [n, 8]。
#[pyfunction]
fn tokens_for_events<'py>(py: Python<'py>, lines: Vec<String>, seat: u8) -> PyResult<Bound<'py, PyDict>> {
    let events = game::parse_events(&lines.join("\n")).map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{e:#}")))?;
    let toks = game::tokens_for_prefix(&events, seat).map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{e:#}")))?;
    let n = toks.len();
    let flat: Vec<u8> = toks.into_iter().flatten().collect();
    let d = PyDict::new(py);
    d.set_item("tokens", PyArray1::from_vec(py, flat).reshape([n, EV_FIELDS])?)?;
    Ok(d)
}

/// 评估用的运气修正：一场牌谱 → 随机事件与要送进 V_g 的局面（见 luck.rs）。编码时释放 GIL，单线程；
/// 并行由调用方用多个 Python 线程同时调用实现。
///
/// 返回 dict：
/// - 局面 [N]：obs_f16_bits [N,1012,34]、oracle_f16_bits [N,51,34]、tokens [N,L,8]、n_tokens、
///   sample_event（所属事件下标）、weight（基线权重）、actual（是否实际发生的局面）
/// - 事件 [M]：ev_kind（0 配牌 / 1 摸牌）、ev_seat（编码视角）、ev_kyoku、ev_idx（牌谱事件下标）、
///   ev_shanten（摸牌前向听，配牌为 -2）、ev_corrected（是否产生运气项）
/// - n_kyoku
#[pyfunction]
#[pyo3(signature = (text, seed = 0, full_max_shanten = 1, k_other = 4, k_deal = 16, draw_seats = None, actual_all = false))]
#[allow(clippy::too_many_arguments)]
fn luck_game<'py>(py: Python<'py>, text: String, seed: u64, full_max_shanten: i8, k_other: usize, k_deal: usize,
                  draw_seats: Option<Vec<u8>>, actual_all: bool) -> PyResult<Bound<'py, PyDict>> {
    let draw_seats = draw_seats.map(|v| {
        let mut m = [false; 4];
        for s in v {
            m[(s % 4) as usize] = true;
        }
        m
    });
    let opts = luck::LuckOptions { full_max_shanten, k_other, k_deal, draw_seats, actual_all };
    let g = py
        .allow_threads(|| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            luck::process(&text, &opts, &mut rng)
        })
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{e:#}")))?;
    let n = g.samples.len();
    let d = PyDict::new(py);
    let mut obs = Vec::with_capacity(n * OBS_SIZE);
    let mut oracle = Vec::with_capacity(n * ORACLE_SIZE);
    let l = g.samples.iter().map(|s| s.tokens.len()).max().unwrap_or(1).max(1);
    let mut tok = vec![0u8; n * l * EV_FIELDS];
    for (i, s) in g.samples.iter().enumerate() {
        obs.extend_from_slice(&s.obs);
        oracle.extend_from_slice(&s.oracle);
        for (j, t) in s.tokens.iter().enumerate() {
            let o = (i * l + j) * EV_FIELDS;
            tok[o..o + EV_FIELDS].copy_from_slice(t);
        }
    }
    d.set_item("obs_f16_bits", PyArray1::from_vec(py, obs).reshape([n, OBS_CHANNELS, OBS_TILES])?)?;
    d.set_item("oracle_f16_bits", PyArray1::from_vec(py, oracle).reshape([n, ORACLE_ROWS, OBS_TILES])?)?;
    d.set_item("tokens", PyArray1::from_vec(py, tok).reshape([n, l, EV_FIELDS])?)?;
    macro_rules! col {
        ($name:literal, $it:expr) => {
            d.set_item($name, PyArray1::from_vec(py, $it.collect::<Vec<_>>()))?;
        };
    }
    col!("n_tokens", g.samples.iter().map(|s| s.tokens.len() as i64));
    col!("sample_event", g.samples.iter().map(|s| s.event as i64));
    col!("weight", g.samples.iter().map(|s| s.weight));
    col!("actual", g.samples.iter().map(|s| s.actual));
    col!("ev_kind", g.events.iter().map(|e| e.kind as i64));
    col!("ev_seat", g.events.iter().map(|e| e.seat as i64));
    col!("ev_kyoku", g.events.iter().map(|e| e.kyoku as i64));
    col!("ev_idx", g.events.iter().map(|e| e.event_idx as i64));
    col!("ev_shanten", g.events.iter().map(|e| e.shanten_before as i64));
    col!("ev_corrected", g.events.iter().map(|e| e.corrected));
    d.set_item("n_kyoku", g.n_kyoku)?;
    Ok(d)
}

#[pymodule]
fn mjvalue_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Stream>()?;
    m.add_function(wrap_pyfunction!(process_game, m)?)?;
    m.add_function(wrap_pyfunction!(process_games, m)?)?;
    m.add_function(wrap_pyfunction!(tokens_for_events, m)?)?;
    m.add_function(wrap_pyfunction!(luck_game, m)?)?;
    m.add("OBS_SHAPE", (OBS_CHANNELS, OBS_TILES))?;
    m.add("ACTION_SPACE", game::ACTION_SPACE)?;
    m.add("MAX_EVENTS", game::MAX_EVENTS)?;
    m.add("EV_FIELDS", EV_FIELDS)?;
    m.add("TILE_UNKNOWN", game::TILE_UNKNOWN)?;
    m.add("NUM_OUTCOMES", 7)?;
    m.add("ORACLE_ROWS", ORACLE_ROWS)?;
    m.add("SCHEMA_VERSION", 1)?;
    Ok(())
}
