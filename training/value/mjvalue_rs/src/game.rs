//! 单场牌谱 → 场况模型样本。
//!
//! 决策点与动作标签的判定逐行沿用 Mortal `libriichi::dataset::gameplay` 的规则（同一 46 维动作空间、
//! 同样的杠选牌二段决策、同样的“主动放弃鸣牌/荣和才记 pass”判定），观测由 libriichi 的
//! `PlayerState::encode_obs(4, at_kan_select)` 生成，因此与软件里运行的 Mortal 输入完全相同。
//!
//! 在此基础上为每个样本附加：
//! - 玩家视角事件 token（B1 的事件分支用）：只含该玩家当时能看到的事件，他家摸牌只记“有一次摸牌”；
//! - 当前窗口放铳标签：该玩家这一手弃牌/加杠后，紧接着是否被荣和（含抢杠）；
//! - 本局结果类别（自身视角）。
//! 半庄终局名次、GRP 势函数 Φ 等标签在 Python 侧按 (game_ref, kyoku, seat) 查表附加。
//!
//! v2 起另有两项（全局场况模型 V_g 用）：
//! - 特权观测：三家对手的手牌、赤宝、向听、听牌、振听，逐行沿用 libriichi `Board::encode_oracle_obs`
//!   的前 51 行（v4）；**不含**牌山顺序、岭上牌与里宝牌（之后的行），见 `encode_oracle`；
//! - 轨迹模式：每场随机抽 kyoku_per_game 个局、每局抽 seats_per_kyoku 个座位，保留该座位在该局的
//!   全部决策点（按发生顺序），供 TD(λ) 自举使用。

use anyhow::{Context, Result, bail};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use riichi::chi_type::ChiType;
use riichi::mjai::Event;
use riichi::state::{ActionCandidate, PlayerState};
use riichi::tile::Tile;

pub const OBS_VERSION: u32 = 4;
pub const OBS_CHANNELS: usize = 1012;
pub const OBS_TILES: usize = 34;
pub const OBS_SIZE: usize = OBS_CHANNELS * OBS_TILES;
pub const ACTION_SPACE: usize = 46;
/// 每个样本保留的本局事件 token 上限（含开头的 BOS）。实测一局玩家视角事件远少于此；
/// 超过时整场拒收并计数，不静默截断（v2 第 4.2 节）。
pub const MAX_EVENTS: usize = 256;
pub const EV_FIELDS: usize = 8;
/// 特权观测行数：3 家对手 × (手牌 4 + 赤宝 3 + 向听 one-hot 7 + 向听标量 1 + 听牌 1 + 振听 1)
pub const ORACLE_ROWS: usize = 51;
pub const ORACLE_SIZE: usize = ORACLE_ROWS * OBS_TILES;

// token 字段：[类型, 相对行动者, 牌, 手切/摸切, 消耗牌0, 消耗牌1, 消耗牌2, 相对目标]
pub const EV_BOS: u8 = 1;
pub const EV_TSUMO: u8 = 2;
pub const EV_DAHAI: u8 = 3;
pub const EV_CHI: u8 = 4;
pub const EV_PON: u8 = 5;
pub const EV_DAIMINKAN: u8 = 6;
pub const EV_KAKAN: u8 = 7;
pub const EV_ANKAN: u8 = 8;
pub const EV_REACH: u8 = 9;
pub const EV_REACH_ACCEPTED: u8 = 10;
pub const EV_DORA: u8 = 11;
/// 牌编码：0 = 无，1..=37 = libriichi 牌号 + 1（含三张赤五），38 = 看不见的牌
pub const TILE_UNKNOWN: u8 = 38;

// 本局结果类别（自身视角）
pub const OUT_WIN: u8 = 0; // 自己和了（自摸或荣和）
pub const OUT_DEAL_IN: u8 = 1; // 自己放铳
pub const OUT_OTHER_TSUMO: u8 = 2; // 他家自摸（自己被摸）
pub const OUT_BYSTANDER: u8 = 3; // 他家之间荣和，与自己无关
pub const OUT_DRAW_PLUS: u8 = 4; // 流局且自己点数增加（听牌料）
pub const OUT_DRAW_MINUS: u8 = 5; // 流局且自己点数减少（未听）
pub const OUT_DRAW_ZERO: u8 = 6; // 流局且无点数变化（中途流局、全员听牌/未听）

#[derive(Clone)]
pub struct Sample {
    pub obs: Vec<u16>, // f16 位模式，[1012*34]
    pub oracle: Vec<u16>, // f16 位模式，[51*34]；未请求时为空
    pub mask: [u8; ACTION_SPACE],
    pub tokens: Vec<[u8; EV_FIELDS]>,
    pub action: i16,
    pub kan_select: u8,
    pub seat: u8,
    pub kyoku: u8,
    pub n_kyoku: u8,
    pub at_turn: u8,
    pub shanten: i8,
    pub deal_in: i8, // -1 不适用（非弃牌/加杠），0/1
    pub outcome: u8,
    pub game_ref: u32,
    /// 触发该决策的事件（即 libriichi 刚处理完的事件）在牌谱中的下标；人类动作是其后第一个（跳过立直成立/新宝牌）事件
    pub event_idx: u32,
    /// 轨迹模式：本条轨迹（同一局、同一座位）内的序号与长度；其他模式为 0
    pub step: u16,
    pub traj_len: u16,
}

/// 抽样前保存的候选决策点（状态快照只在被蓄水池选中时才复制）。
struct Candidate {
    state: PlayerState,
    tokens: Vec<[u8; EV_FIELDS]>,
    action: i16,
    kan_select: bool,
    kyoku: u8,
    deal_in: i8,
    event_idx: u32,
    oracle: Vec<u16>,
}

/// seat 视角的特权观测（对手手牌等），与 libriichi `Board::encode_oracle_obs(seat, 4)` 的前 51 行逐元素相同。
/// 牌山顺序、岭上牌、宝牌/里宝牌指示牌不编码：看到牌山意味着摸牌不再是随机事件，运气分解失去意义。
pub fn encode_oracle(states: &[PlayerState; 4], seat: u8) -> Vec<u16> {
    let mut arr = vec![0f32; ORACLE_SIZE];
    let fill = |arr: &mut [f32], row: usize, v: f32| arr[row * OBS_TILES..(row + 1) * OBS_TILES].fill(v);
    let mut idx = 0usize;
    for k in 1..4u8 {
        let state = &states[((seat + k) % 4) as usize];
        for (tile_id, &count) in state.tehai().iter().enumerate() {
            for r in 0..count as usize {
                arr[(idx + r) * OBS_TILES + tile_id] = 1.;
            }
        }
        idx += 4;
        for (i, &has) in state.akas_in_hand().iter().enumerate() {
            if has {
                fill(&mut arr, idx + i, 1.);
            }
        }
        idx += 3;
        // 和了形（-1）只在和牌瞬间出现，按 0 向听处理，避免越界
        let n = state.shanten().max(0) as usize;
        fill(&mut arr, idx + n.min(6), 1.);
        idx += 7;
        fill(&mut arr, idx, n as f32 / 6.);
        idx += 1;
        for (t, &w) in state.waits().iter().enumerate() {
            if w {
                arr[idx * OBS_TILES + t] = 1.;
            }
        }
        idx += 1;
        if state.at_furiten() {
            fill(&mut arr, idx, 1.);
        }
        idx += 1;
    }
    debug_assert_eq!(idx, ORACLE_ROWS);
    arr.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect()
}

#[inline]
pub(crate) fn tile_code(t: Tile) -> u8 {
    t.as_u8() + 1
}

#[inline]
fn rel(actor: u8, seat: u8) -> u8 {
    (actor + 4 - seat) % 4
}

/// 把一个公开事件转换为 seat 视角的 token；不产生 token 的事件返回 None。
pub fn event_token(ev: &Event, seat: u8) -> Option<[u8; EV_FIELDS]> {
    let t = match *ev {
        Event::Tsumo { actor, pai } => {
            let tile = if actor == seat { tile_code(pai) } else { TILE_UNKNOWN };
            [EV_TSUMO, rel(actor, seat), tile, 0, 0, 0, 0, 0]
        }
        Event::Dahai { actor, pai, tsumogiri } => {
            [EV_DAHAI, rel(actor, seat), tile_code(pai), if tsumogiri { 2 } else { 1 }, 0, 0, 0, 0]
        }
        Event::Chi { actor, target, pai, consumed } => [
            EV_CHI, rel(actor, seat), tile_code(pai), 0,
            tile_code(consumed[0]), tile_code(consumed[1]), 0, rel(target, seat) + 1,
        ],
        Event::Pon { actor, target, pai, consumed } => [
            EV_PON, rel(actor, seat), tile_code(pai), 0,
            tile_code(consumed[0]), tile_code(consumed[1]), 0, rel(target, seat) + 1,
        ],
        Event::Daiminkan { actor, target, pai, consumed } => [
            EV_DAIMINKAN, rel(actor, seat), tile_code(pai), 0,
            tile_code(consumed[0]), tile_code(consumed[1]), tile_code(consumed[2]), rel(target, seat) + 1,
        ],
        Event::Kakan { actor, pai, consumed } => [
            EV_KAKAN, rel(actor, seat), tile_code(pai), 0,
            tile_code(consumed[0]), tile_code(consumed[1]), tile_code(consumed[2]), 0,
        ],
        // 暗杠对所有人公开（四张牌型）；牌字段为去赤后的牌种，消耗牌记其余三张以保留赤牌信息
        Event::Ankan { actor, consumed } => [
            EV_ANKAN, rel(actor, seat), tile_code(consumed[0].deaka()), 0,
            tile_code(consumed[1]), tile_code(consumed[2]), tile_code(consumed[3]), 0,
        ],
        Event::Reach { actor } => [EV_REACH, rel(actor, seat), 0, 0, 0, 0, 0, 0],
        Event::ReachAccepted { actor } => [EV_REACH_ACCEPTED, rel(actor, seat), 0, 0, 0, 0, 0, 0],
        Event::Dora { dora_marker } => [EV_DORA, 0, tile_code(dora_marker), 0, 0, 0, 0, 0],
        _ => return None,
    };
    Some(t)
}

pub const BOS_TOKEN: [u8; EV_FIELDS] = [EV_BOS, 0, 0, 0, 0, 0, 0, 0];

pub fn parse_events(text: &str) -> Result<Vec<Event>> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<Event>(l).with_context(|| format!("bad event: {}", &l[..l.len().min(80)])))
        .collect()
}

/// 每局、每个座位的结果类别。
fn kyoku_outcomes(events: &[Event]) -> Result<Vec<[u8; 4]>> {
    let mut out = Vec::new();
    let mut hora: Vec<(u8, u8)> = Vec::new();
    let mut draw: Option<[i32; 4]> = None;
    for ev in events {
        match ev {
            Event::StartKyoku { .. } => {
                hora.clear();
                draw = None;
            }
            Event::Hora { actor, target, .. } => hora.push((*actor, *target)),
            Event::Ryukyoku { deltas } => draw = Some(deltas.unwrap_or([0; 4])),
            Event::EndKyoku => {
                let mut r = [0u8; 4];
                for seat in 0..4u8 {
                    r[seat as usize] = if !hora.is_empty() {
                        if hora.iter().any(|&(a, _)| a == seat) {
                            OUT_WIN
                        } else if hora.iter().any(|&(a, t)| t == seat && a != seat) {
                            OUT_DEAL_IN
                        } else if hora.iter().any(|&(a, t)| a == t) {
                            OUT_OTHER_TSUMO
                        } else {
                            OUT_BYSTANDER
                        }
                    } else if let Some(d) = draw {
                        match d[seat as usize].signum() {
                            1 => OUT_DRAW_PLUS,
                            -1 => OUT_DRAW_MINUS,
                            _ => OUT_DRAW_ZERO,
                        }
                    } else {
                        bail!("end_kyoku without hora/ryukyoku");
                    };
                }
                out.push(r);
            }
            _ => {}
        }
    }
    Ok(out)
}

/// 第 i 个事件若是某家弃牌/加杠，紧随其后的荣和（含抢杠、多家荣和）里是否有人和这家。
fn deal_in_labels(events: &[Event]) -> Vec<i8> {
    let mut labels = vec![-1i8; events.len()];
    for (i, ev) in events.iter().enumerate() {
        let actor = match *ev {
            Event::Dahai { actor, .. } | Event::Kakan { actor, .. } => actor,
            _ => continue,
        };
        let mut hit = 0i8;
        for next in &events[i + 1..] {
            match *next {
                Event::Hora { actor: a, target, .. } => {
                    if target == actor && a != actor {
                        hit = 1;
                    }
                }
                _ => break,
            }
        }
        labels[i] = hit;
    }
    labels
}

pub struct GameOptions {
    /// 每个座位每场抽取的决策点数；0 表示全部保留（按发生顺序，测试与对拍用）。轨迹模式下不使用
    pub k_per_seat: usize,
    pub with_obs: bool,
    /// 附加特权观测（对手手牌等，见 `encode_oracle`）
    pub with_oracle: bool,
    /// 轨迹模式：每场抽 kyoku_per_game 个局（0 = 全部局），每局抽 seats_per_kyoku 个座位（1..=4），
    /// 保留所选座位在所选局的全部决策点（不含杠选牌二段决策），按发生顺序
    pub trajectory: bool,
    pub kyoku_per_game: usize,
    pub seats_per_kyoku: usize,
    /// 轨迹模式：只保留这些座位的全部局（自对弈只编码学习者座位）；设置后忽略 kyoku_per_game / seats_per_kyoku
    pub seats: Option<[bool; 4]>,
}

/// 从 0..n 里无放回抽 k 个（k = 0 或 k >= n 时全取），返回按 0..n 的布尔表。
fn choose(n: usize, k: usize, rng: &mut ChaCha8Rng) -> Vec<bool> {
    let mut idx: Vec<usize> = (0..n).collect();
    let k = if k == 0 { n } else { k.min(n) };
    for i in 0..k {
        let j = rng.random_range(i..n);
        idx.swap(i, j);
    }
    let mut out = vec![false; n];
    for &i in &idx[..k] {
        out[i] = true;
    }
    out
}

/// 处理一场牌谱，返回该场抽到的全部样本。rng 决定抽样，由调用方按 (种子, 牌局) 确定性构造。
/// 样本按座位、再按发生顺序排列；轨迹模式下同一 (座位, 局) 的样本连续，step/traj_len 已填好。
pub fn process_game(text: &str, game_ref: u32, opts: &GameOptions, rng: &mut ChaCha8Rng) -> Result<Vec<Sample>> {
    let events = parse_events(text)?;
    if events.len() < 4 || !matches!(events[0], Event::StartGame { .. }) {
        bail!("empty or invalid game log");
    }
    let outcomes = kyoku_outcomes(&events)?;
    let n_kyoku = outcomes.len();
    if n_kyoku == 0 || n_kyoku > 255 {
        bail!("bad kyoku count {n_kyoku}");
    }
    let deal_in = deal_in_labels(&events);
    // 轨迹模式：先定好要保留哪些 (局, 座位)
    let keep: Option<Vec<[bool; 4]>> = if let (true, Some(seats)) = (opts.trajectory, opts.seats) {
        Some(vec![seats; n_kyoku])
    } else if opts.trajectory {
        let ks = choose(n_kyoku, opts.kyoku_per_game, rng);
        let mut rows = Vec::with_capacity(n_kyoku);
        for on in ks {
            let mut seats = [false; 4];
            if on {
                for (s, v) in choose(4, opts.seats_per_kyoku.clamp(1, 4), rng).into_iter().enumerate() {
                    seats[s] = v;
                }
            }
            rows.push(seats);
        }
        Some(rows)
    } else {
        None
    };
    let per_seat = replay_all(&events, &deal_in, opts, keep.as_deref(), rng)?;
    let mut samples = Vec::new();
    for (seat, chosen) in per_seat.into_iter().enumerate() {
        let seat = seat as u8;
        let first = samples.len();
        for c in chosen {
            let kyoku = c.kyoku as usize;
            if kyoku >= n_kyoku {
                bail!("decision after last kyoku");
            }
            let (feature, mask_arr) = c.state.encode_obs(OBS_VERSION, c.kan_select);
            let obs = if opts.with_obs {
                let flat = feature.as_slice().context("obs not contiguous")?;
                if flat.len() != OBS_SIZE {
                    bail!("unexpected obs size {}", flat.len());
                }
                flat.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect()
            } else {
                Vec::new()
            };
            let mut mask = [0u8; ACTION_SPACE];
            for (m, &b) in mask.iter_mut().zip(mask_arr.iter()) {
                *m = b as u8;
            }
            if c.action < 0 || mask[c.action as usize] == 0 {
                bail!("label {} not legal under mask (seat {seat}, kyoku {kyoku})", c.action);
            }
            samples.push(Sample {
                obs,
                oracle: c.oracle,
                mask,
                tokens: c.tokens,
                action: c.action,
                kan_select: c.kan_select as u8,
                seat,
                kyoku: c.kyoku,
                n_kyoku: n_kyoku as u8,
                at_turn: c.state.at_turn(),
                shanten: c.state.shanten(),
                deal_in: c.deal_in,
                outcome: outcomes[kyoku][seat as usize],
                game_ref,
                event_idx: c.event_idx,
                step: 0,
                traj_len: 0,
            });
        }
        if opts.trajectory {
            // 同一座位的样本已按局递增排列：按局切段，填轨迹内序号与长度
            let mut i = first;
            while i < samples.len() {
                let mut j = i;
                while j < samples.len() && samples[j].kyoku == samples[i].kyoku {
                    j += 1;
                }
                let len = (j - i) as u16;
                for (t, s) in samples[i..j].iter_mut().enumerate() {
                    s.step = t as u16;
                    s.traj_len = len;
                }
                i = j;
            }
        }
    }
    Ok(samples)
}

/// 四个座位同步回放（每个事件依次更新四家的 PlayerState），任一座位的决策点都能读到对手当时的状态。
/// 普通模式：每个座位按蓄水池抽样保留 k 个决策点（k=0 全保留）；轨迹模式：保留 keep 指定的 (局, 座位) 的全部决策点。
fn replay_all(
    events: &[Event],
    deal_in: &[i8],
    opts: &GameOptions,
    keep: Option<&[[bool; 4]]>,
    rng: &mut ChaCha8Rng,
) -> Result<[Vec<Candidate>; 4]> {
    let mut states: [PlayerState; 4] = std::array::from_fn(|s| PlayerState::new(s as u8));
    let mut tokens: [Vec<[u8; EV_FIELDS]>; 4] = std::array::from_fn(|_| Vec::with_capacity(MAX_EVENTS));
    let mut kept: [Vec<Candidate>; 4] = Default::default();
    let mut seen = [0usize; 4];
    let mut kyoku_idx = 0usize;
    let k = opts.k_per_seat;

    for (i, wnd) in events.windows(4).enumerate() {
        let cur = &wnd[0];
        let next_idx = if matches!(wnd[1], Event::ReachAccepted { .. } | Event::Dora { .. }) { i + 2 } else { i + 1 };
        let next = &events[next_idx];

        match cur {
            Event::StartKyoku { .. } => {
                for t in &mut tokens {
                    t.clear();
                    t.push(BOS_TOKEN);
                }
            }
            Event::EndKyoku => kyoku_idx += 1,
            _ => {}
        }
        let mut cans_all = [ActionCandidate::default(); 4];
        for seat in 0..4u8 {
            let s = seat as usize;
            cans_all[s] = states[s].update(cur).with_context(|| format!("replay failed at event {i} seat {seat}"))?;
            if let Some(tok) = event_token(cur, seat) {
                if tokens[s].len() >= MAX_EVENTS {
                    bail!("too_many_events");
                }
                tokens[s].push(tok);
            }
        }

        for seat in 0..4u8 {
            let s = seat as usize;
            let cans = cans_all[s];
            if !cans.can_act() {
                continue;
            }
            let Some((label, kan_select)) = action_label(wnd, next, &cans, seat) else { continue };
            // 只有自己的弃牌/加杠有“当前窗口放铳”标签；动作事件就是 next
            let own_action = matches!(*next, Event::Dahai { actor, .. } | Event::Kakan { actor, .. } if actor == seat);
            let di = if own_action { deal_in[next_idx] } else { -1 };
            let kyoku = kyoku_idx as u8;
            let make = |kan: bool, action: i16| Candidate {
                state: states[s].clone(),
                tokens: tokens[s].clone(),
                action,
                kan_select: kan,
                kyoku,
                deal_in: di,
                event_idx: i as u32,
                oracle: if opts.with_oracle { encode_oracle(&states, seat) } else { Vec::new() },
            };
            if let Some(keep) = keep {
                // 轨迹模式：不保留杠选牌二段决策（与一段决策是同一局面）
                if keep.get(kyoku_idx).is_some_and(|row| row[s]) {
                    kept[s].push(make(false, label as i16));
                }
                continue;
            }
            // 蓄水池抽样（k=0 全保留）；候选只在被选中时才构造（复制状态较贵）
            let mut offer = |make_it: &dyn Fn() -> Candidate| {
                if k == 0 || kept[s].len() < k {
                    kept[s].push(make_it());
                } else {
                    let j = rng.random_range(0..=seen[s]);
                    if j < k {
                        kept[s][j] = make_it();
                    }
                }
                seen[s] += 1;
            };
            offer(&|| make(false, label as i16));
            if let Some(kan) = kan_select {
                offer(&|| make(true, kan as i16));
            }
        }
    }
    Ok(kept)
}

/// 人类在该决策点的动作标签（46 维）与杠选牌（若有）。规则与 libriichi gameplay.rs（always_include_kan_select=true）一致。
fn action_label(wnd: &[Event], next: &Event, cans: &ActionCandidate, seat: u8) -> Option<(usize, Option<usize>)> {
    let mut kan_select: Option<usize> = None;
    let label: Option<usize> = match *next {
        Event::Dahai { pai, .. } => Some(pai.as_usize()),
        Event::Reach { .. } => Some(37),
        Event::Chi { actor, pai, consumed, .. } if actor == seat => match ChiType::new(consumed, pai) {
            ChiType::Low => Some(38),
            ChiType::Mid => Some(39),
            ChiType::High => Some(40),
        },
        Event::Pon { actor, .. } if actor == seat => Some(41),
        Event::Daiminkan { actor, pai, .. } if actor == seat => {
            kan_select = Some(pai.deaka().as_usize());
            Some(42)
        }
        Event::Kakan { pai, .. } => {
            kan_select = Some(pai.deaka().as_usize());
            Some(42)
        }
        Event::Ankan { consumed, .. } => {
            kan_select = Some(consumed[0].deaka().as_usize());
            Some(42)
        }
        Event::Ryukyoku { .. } if cans.can_ryukyoku => Some(44),
        _ => {
            let mut ret = None;
            let has_any_ron = matches!(wnd[1], Event::Hora { .. });
            if has_any_ron {
                for ev in &wnd[1..] {
                    match *ev {
                        Event::EndKyoku => break,
                        Event::Hora { actor, .. } if actor == seat => {
                            ret = Some(43);
                            break;
                        }
                        _ => (),
                    }
                }
            }
            if ret.is_none()
                && (cans.can_chi() && matches!(next, Event::Tsumo { .. })
                    || (cans.can_pon || cans.can_daiminkan || cans.can_ron_agari) && !has_any_ron)
            {
                ret = Some(45);
            }
            ret
        }
    };
    label.map(|l| (l, kan_select))
}

/// 推理用：给定一段 MJAI 事件（玩家视角或完整牌谱均可），返回 seat 视角下本局到目前为止的 token。
pub fn tokens_for_prefix(events: &[Event], seat: u8) -> Result<Vec<[u8; EV_FIELDS]>> {
    let mut tokens = Vec::new();
    for ev in events {
        if matches!(ev, Event::StartKyoku { .. }) {
            tokens.clear();
            tokens.push(BOS_TOKEN);
            continue;
        }
        if let Some(t) = event_token(ev, seat) {
            tokens.push(t);
        }
    }
    if tokens.is_empty() {
        bail!("no start_kyoku in events");
    }
    if tokens.len() > MAX_EVENTS {
        bail!("too_many_events");
    }
    Ok(tokens)
}
