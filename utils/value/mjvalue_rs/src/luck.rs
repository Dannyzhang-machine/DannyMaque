//! 评估用的运气修正（AIVAT 式控制变量）：为一场牌谱里的随机事件生成"实际发生"与"换一种结果"的 V_g 输入。
//!
//! 随机事件 c 的运气项 luck_c = V(c 发生后) − E_{c'}[V(换成 c' 发生后)]。在 c 之前的历史条件下期望为 0，
//! 所以从结果里减掉全部运气项后估计量仍然无偏；V 不准只会让方差降得少一些。
//!
//! 这里的"状态"是全知视角减去牌山顺序：四家手牌、牌河、副露、已翻开的宝牌指示牌都已知，牌山里剩下的牌
//! （活牌山、岭上、未翻开的宝牌和里宝指示牌）顺序未知。牌山是均匀随机排列，所以下一次摸到的牌是全部未见牌里
//! 的均匀抽样——这正是 V_g（看三家手牌、不看牌山）的信息集合。
//!
//! 两类事件：
//! - **摸牌**（含岭上牌）：摸牌者 p 摸到 t 之后是 p 的决策点。替代结果按牌种（34 种 + 3 张赤五 = 37 种）
//!   枚举，权重为该牌种在未见牌里的张数占比；或者按张均匀抽 K 张（同牌种合并权重）。V 从 p 的视角编码
//!   （v4 观测 + 特权观测 + 事件 token），挑战者的效用由 24 排列分布在 Python 侧读出。
//!   是否枚举、抽几张由摸牌**之前**的向听数决定（只依赖已发生的事，不影响无偏性）：低向听时一张牌的影响大。
//! - **配牌**（每局开头：四家配牌 + 宝牌指示牌 + 庄家第一摸）：实际状态是庄家第一次决策点；
//!   替代结果为 K 次重新洗牌，权重 1/K。
//!
//! 里宝牌和杠后新翻的宝牌指示牌暂不处理（运气项留在结果里，不影响无偏性）。

use anyhow::{Context, Result, bail};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use riichi::mjai::Event;
use riichi::state::PlayerState;
use riichi::tile::Tile;

use crate::game::{
    BOS_TOKEN, EV_FIELDS, MAX_EVENTS, OBS_SIZE, OBS_VERSION, encode_oracle, event_token, parse_events, tile_code,
};

/// 牌种数：0..34 普通牌，34/35/36 为赤 5m/5p/5s（libriichi 的牌号）。
pub const KINDS: usize = 37;

pub const EVENT_DEAL: u8 = 0;
pub const EVENT_DRAW: u8 = 1;

#[derive(Clone, Debug)]
pub struct LuckOptions {
    /// 摸牌者摸牌前向听数 ≤ 这个值时枚举全部牌种；-1 表示从不枚举
    pub full_max_shanten: i8,
    /// 不枚举的摸牌事件抽几张替代牌（0 = 不修正这次摸牌）
    pub k_other: usize,
    /// 配牌事件重新洗牌几次（0 = 不修正配牌）
    pub k_deal: usize,
    /// 只修正这些座位的摸牌（None = 四家都修正）
    pub draw_seats: Option<[bool; 4]>,
    /// 没被修正的摸牌也输出"实际"样本（只用于场况模型诊断，不产生运气项）
    pub actual_all: bool,
}

/// 一个随机事件。
pub struct LuckEvent {
    pub kind: u8,
    /// 编码视角的座位（摸牌者 / 庄家）
    pub seat: u8,
    pub kyoku: u8,
    /// 事件在牌谱里的下标（摸牌：tsumo 事件；配牌：start_kyoku 事件）
    pub event_idx: u32,
    /// 摸牌前的向听数（配牌事件为 -2）
    pub shanten_before: i8,
    /// 有替代结果（会产生运气项）
    pub corrected: bool,
}

/// 一个要送进 V_g 的局面。
pub struct LuckSample {
    pub obs: Vec<u16>,
    pub oracle: Vec<u16>,
    pub tokens: Vec<[u8; EV_FIELDS]>,
    pub event: u32,
    /// 这个局面在基线 E_{c'}[V] 里的权重（实际局面可以是 0）
    pub weight: f32,
    pub actual: bool,
}

pub struct LuckGame {
    pub events: Vec<LuckEvent>,
    pub samples: Vec<LuckSample>,
    pub n_kyoku: u8,
}

fn kind_of(t: Tile) -> usize {
    t.as_usize()
}

fn tile_of(kind: usize) -> Tile {
    Tile::try_from(kind).expect("tile kind in 0..37")
}

/// 一副完整牌的各牌种张数。
fn full_counts() -> [u8; KINDS] {
    let mut c = [4u8; KINDS];
    for five in [4usize, 13, 22] {
        c[five] = 3; // 普通 5m / 5p / 5s
    }
    for aka in 34..37 {
        c[aka] = 1;
    }
    c
}

fn encode_f16(state: &PlayerState) -> Result<Vec<u16>> {
    let (feature, _mask) = state.encode_obs(OBS_VERSION, false);
    let flat = feature.as_slice().context("obs not contiguous")?;
    if flat.len() != OBS_SIZE {
        bail!("unexpected obs size {}", flat.len());
    }
    Ok(flat.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect())
}

/// 从 counts 里按张均匀抽一张（不放回由调用方负责）。
fn draw_instance(counts: &[u8; KINDS], total: u32, rng: &mut ChaCha8Rng) -> usize {
    let mut r = rng.random_range(0..total);
    for (k, &c) in counts.iter().enumerate() {
        if r < c as u32 {
            return k;
        }
        r -= c as u32;
    }
    unreachable!("counts sum mismatch")
}

pub fn process(text: &str, opts: &LuckOptions, rng: &mut ChaCha8Rng) -> Result<LuckGame> {
    let events = parse_events(text)?;
    if events.len() < 4 || !matches!(events[0], Event::StartGame { .. }) {
        bail!("empty or invalid game log");
    }
    let mut states: [PlayerState; 4] = std::array::from_fn(|s| PlayerState::new(s as u8));
    let mut tokens: [Vec<[u8; EV_FIELDS]>; 4] = std::array::from_fn(|_| Vec::with_capacity(MAX_EVENTS));
    let mut unseen = full_counts();
    let mut kyoku_idx = 0u8;
    let mut out = LuckGame { events: Vec::new(), samples: Vec::new(), n_kyoku: 0 };
    let mut pending_deal: Option<(usize, Event)> = None; // (start_kyoku 下标, 事件) 等庄家第一摸

    for (i, ev) in events.iter().enumerate() {
        // 摸牌事件：在更新状态之前记下摸牌者的向听数、未见牌，需要替代局面时克隆摸牌前的状态
        let draw_info = match *ev {
            Event::Tsumo { actor, pai } => {
                let p = actor as usize;
                let shanten = states[p].shanten();
                let plan = if pending_deal.is_some() { DrawPlan::Deal } else { plan_draw(opts, p, shanten) };
                let before = matches!(plan, DrawPlan::Full | DrawPlan::Sample).then(|| states[p].clone());
                Some((actor, pai, shanten, unseen, plan, before))
            }
            _ => None,
        };
        match ev {
            Event::StartKyoku { dora_marker, tehais, .. } => {
                unseen = full_counts();
                for hand in tehais {
                    for &t in hand {
                        unseen[kind_of(t)] -= 1;
                    }
                }
                unseen[kind_of(*dora_marker)] -= 1;
                for t in &mut tokens {
                    t.clear();
                    t.push(BOS_TOKEN);
                }
                pending_deal = Some((i, ev.clone()));
            }
            Event::Tsumo { pai, .. } => {
                let k = kind_of(*pai);
                if unseen[k] == 0 {
                    bail!("event {i}: drew {pai:?} but no unseen copy left");
                }
                unseen[k] -= 1;
            }
            Event::Dora { dora_marker } => {
                unseen[kind_of(*dora_marker)] -= 1;
            }
            Event::EndKyoku => {
                kyoku_idx += 1;
            }
            _ => {}
        }
        for seat in 0..4u8 {
            let s = seat as usize;
            states[s].update(ev).with_context(|| format!("replay failed at event {i} seat {seat}"))?;
            if let Some(tok) = event_token(ev, seat) {
                if tokens[s].len() >= MAX_EVENTS {
                    bail!("too_many_events");
                }
                tokens[s].push(tok);
            }
        }

        let Some((actor, pai, shanten_before, unseen_before, plan, before)) = draw_info else { continue };
        let p = actor as usize;
        let oracle = encode_oracle(&states, actor);

        // 庄家第一摸：配牌事件（配牌 + 宝牌指示牌 + 第一摸算作一个随机事件）
        if matches!(plan, DrawPlan::Deal) {
            let (deal_idx, start) = pending_deal.take().context("deal plan without start_kyoku")?;
            let corrected = opts.k_deal > 0;
            let ev_id = out.events.len() as u32;
            out.events.push(LuckEvent {
                kind: EVENT_DEAL, seat: actor, kyoku: kyoku_idx, event_idx: deal_idx as u32,
                shanten_before: -2, corrected,
            });
            out.samples.push(LuckSample {
                obs: encode_f16(&states[p])?, oracle, tokens: tokens[p].clone(), event: ev_id, weight: 0.0, actual: true,
            });
            for _ in 0..opts.k_deal {
                out.samples.push(alt_deal(&start, actor, ev_id, 1.0 / opts.k_deal as f32, rng)?);
            }
            continue;
        }

        let full = matches!(plan, DrawPlan::Full);
        let k = if matches!(plan, DrawPlan::Sample) { opts.k_other } else { 0 };
        let corrected = full || k > 0;
        if !corrected && !opts.actual_all {
            continue;
        }
        let ev_id = out.events.len() as u32;
        out.events.push(LuckEvent {
            kind: EVENT_DRAW, seat: actor, kyoku: kyoku_idx, event_idx: i as u32, shanten_before, corrected,
        });

        // 基线权重（按牌种）
        let total: u32 = unseen_before.iter().map(|&c| c as u32).sum();
        if total == 0 {
            bail!("event {i}: no unseen tiles before draw");
        }
        let mut weight = [0f32; KINDS];
        if full {
            for (kd, &c) in unseen_before.iter().enumerate() {
                weight[kd] = c as f32 / total as f32;
            }
        } else if k > 0 {
            for _ in 0..k {
                weight[draw_instance(&unseen_before, total, rng)] += 1.0 / k as f32;
            }
        }
        let actual_kind = kind_of(pai);
        // 实际局面：直接用回放后的状态
        out.samples.push(LuckSample {
            obs: encode_f16(&states[p])?, oracle: oracle.clone(), tokens: tokens[p].clone(), event: ev_id,
            weight: weight[actual_kind], actual: true,
        });
        if !corrected {
            continue;
        }
        let before = before.context("missing pre-draw state")?;
        for (kd, &w) in weight.iter().enumerate() {
            if w == 0.0 || kd == actual_kind {
                continue;
            }
            let t = tile_of(kd);
            let mut st = before.clone();
            st.update(&Event::Tsumo { actor, pai: t }).with_context(|| format!("alternative draw {t:?} at {i}"))?;
            let mut tok = tokens[p].clone();
            if let Some(last) = tok.last_mut() {
                last[2] = tile_code(t);
            }
            out.samples.push(LuckSample { obs: encode_f16(&st)?, oracle: oracle.clone(), tokens: tok, event: ev_id,
                                          weight: w, actual: false });
        }
    }
    out.n_kyoku = kyoku_idx;
    Ok(out)
}

#[derive(Clone, Copy)]
enum DrawPlan {
    /// 本局第一摸：配牌事件
    Deal,
    /// 枚举全部牌种
    Full,
    /// 抽 k_other 张
    Sample,
    /// 不修正
    Skip,
}

fn plan_draw(opts: &LuckOptions, p: usize, shanten_before: i8) -> DrawPlan {
    if !opts.draw_seats.is_none_or(|m| m[p]) {
        DrawPlan::Skip
    } else if shanten_before <= opts.full_max_shanten {
        DrawPlan::Full
    } else if opts.k_other > 0 {
        DrawPlan::Sample
    } else {
        DrawPlan::Skip
    }
}

/// 重新洗牌的配牌：四家配牌、宝牌指示牌、庄家第一摸都换掉，其余（场风、局数、本场、供托、点数）不变。
fn alt_deal(start: &Event, oya: u8, ev_id: u32, weight: f32, rng: &mut ChaCha8Rng) -> Result<LuckSample> {
    let Event::StartKyoku { bakaze, kyoku, honba, kyotaku, oya: oya_ev, scores, .. } = *start else {
        bail!("not a start_kyoku");
    };
    debug_assert_eq!(oya, oya_ev);
    let mut wall: Vec<Tile> = Vec::with_capacity(136);
    for (kd, &c) in full_counts().iter().enumerate() {
        for _ in 0..c {
            wall.push(tile_of(kd));
        }
    }
    // Fisher–Yates，只需要前 54 张
    for j in 0..54 {
        let r = rng.random_range(j..wall.len());
        wall.swap(j, r);
    }
    let tehais: [[Tile; 13]; 4] = std::array::from_fn(|s| wall[s * 13..(s + 1) * 13].try_into().unwrap());
    let dora_marker = wall[52];
    let first = wall[53];
    let evs = [
        Event::StartKyoku { bakaze, dora_marker, kyoku, honba, kyotaku, oya, scores, tehais },
        Event::Tsumo { actor: oya, pai: first },
    ];
    let mut states: [PlayerState; 4] = std::array::from_fn(|s| PlayerState::new(s as u8));
    let start_game = Event::StartGame { names: Default::default(), seed: None };
    let mut tokens = vec![BOS_TOKEN];
    for st in &mut states {
        st.update(&start_game)?;
    }
    for ev in &evs {
        for st in &mut states {
            st.update(ev)?;
        }
        if let Some(t) = event_token(ev, oya) {
            tokens.push(t);
        }
    }
    let o = oya as usize;
    Ok(LuckSample {
        obs: encode_f16(&states[o])?, oracle: encode_oracle(&states, oya), tokens, event: ev_id, weight, actual: false,
    })
}
