//! Auto-play signal planner & local HTTP POST dispatcher.
//!
//! Direct local `SendInput` mouse clicking has been removed. When auto-play is
//! enabled (or background HTTP forwarding is enabled in Settings), this module
//! computes the target Majsoul 16:9 canvas and screen coordinates for the top
//! model recommendation (discard, riichi two-step, call, win, or skip) and
//! sends a structured JSON payload via local `POST http://127.0.0.1:<port>/decision`
//! to ChiShu's built-in Codex fake-model gateway (or an external listener).

use crate::{
    bot::BotResponse,
    bridge::majsoul::tile::{compare_pai, ms_to_mjai},
    capture::diagnostics::MajsoulOpWindow,
    game_state::GameStateSnapshot,
    ipc::AppState,
    schema::MjaiEvent,
};
use rand::Rng;
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeSet, VecDeque};
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::time::{Duration, Instant};
use tauri::{Emitter, Runtime};

pub const SIGNAL_PATH: &str = "/decision";
pub const CANCEL_PATH: &str = "/cancel";
pub const CONTEXT_LIMIT: usize = 3;
const SIGNAL_TIMEOUT: Duration = Duration::from_millis(400);
/// Typical inference + Codex `cua_repl` round-trip latency subtracted from
/// sampled human reaction time when scheduling the pre-POST wait.
const PIPELINE_OVERHEAD_MS: u64 = 250;
/// Cap on pre-POST delay so Majsoul's 5s base turn timer is respected.
const MAX_PRE_POST_DELAY_MS: u64 = 4800;
/// Base grace window after `StartKyoku` (`ActionNewRound`) so Turn-0 clicks
/// wait for Majsoul's dealing animation (especially dealer 14-tile deal in a VM)
/// to finish before firing.
const ROUND_START_BASE_GRACE_MS: u64 = 3300;
/// Base grace window after our own `Chi` / `Pon` / `Kan` meld event so the
/// follow-up discard waits for Majsoul's call calligraphy + meld slide animation.
const MELD_ANIMATION_BASE_GRACE_MS: u64 = 1600;
/// Maximum automatic re-click attempts when Majsoul's client does not emit an
/// outbound `inputOperation` / `inputChiPengGang` packet after a click.
const MAX_CLICK_RETRIES: u32 = 2;
const INITIAL_CONFIRM_TIMEOUT_MS: u64 = 2100;
const RETRY_CONFIRM_TIMEOUT_MS: u64 = 1500;

/// Action category for the fitted human reaction-time & spatial-scatter model
/// (`human_clicks_20261221.jsonl`, 193/203 human actions after dropping the
/// slowest 5% distraction outliers; overall shifted log-normal KS = 0.0433).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ClickClass {
    Tsumogiri,
    Tedashi,
    Button,
    Candidate,
}

impl ClickClass {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            ClickClass::Tsumogiri => "tsumogiri",
            ClickClass::Tedashi => "tedashi",
            ClickClass::Button => "button",
            ClickClass::Candidate => "candidate",
        }
    }
}

fn sample_standard_normal(rng: &mut impl Rng) -> f64 {
    let u1: f64 = rng.random_range(1e-12_f64..1.0_f64);
    let u2: f64 = rng.random_range(0.0_f64..1.0_f64);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Sample a human-like pre-POST wait duration (ms) from the fitted shifted
/// log-normal model $T = t_0 + \exp(\mu + \sigma Z)$ minus pipeline overhead,
/// clamped to safe bounds so Majsoul's 5s base turn timer is never exceeded.
pub(crate) fn sample_human_delay_ms(class: ClickClass, rng: &mut impl Rng) -> u64 {
    let (t0, mu, sigma, min_target, max_target) = match class {
        // Fitted on n=55 tsumogiri actions (slowest 3 dropped), KS=0.0783, median ~1015ms.
        ClickClass::Tsumogiri => (470.0_f64, 6.3009_f64, 1.0059_f64, 500.0_f64, 4200.0_f64),
        // Fitted on n=124 tedashi actions (slowest 6 dropped), KS=0.0520, median ~1514ms.
        ClickClass::Tedashi => (500.0_f64, 6.9212_f64, 0.8893_f64, 560.0_f64, 4800.0_f64),
        // Fitted on n=14 call/riichi/win button actions (slowest 1 dropped), median ~1956ms.
        ClickClass::Button => (800.0_f64, 7.0531_f64, 0.9151_f64, 850.0_f64, 4200.0_f64),
        // Secondary candidate popup selection after pressing chi/pon/kan.
        ClickClass::Candidate => (350.0_f64, 6.05_f64, 0.45_f64, 420.0_f64, 1400.0_f64),
    };
    let z = sample_standard_normal(rng);
    let target_ms = (t0 + (mu + sigma * z).exp()).clamp(min_target, max_target);
    let wait_ms = (target_ms.round() as u64).saturating_sub(PIPELINE_OVERHEAD_MS);
    wait_ms.max(250)
}

/// Sample inter-click delay (ms) between pressing a button (riichi / chi / pon / kan)
/// and clicking the follow-up tile or candidate combination popup.
pub(crate) fn sample_riichi_follow_delay_ms(rng: &mut impl Rng) -> u64 {
    let z = sample_standard_normal(rng);
    let ms = (350.0_f64 + (6.15_f64 + 0.45_f64 * z).exp()).clamp(450.0_f64, 1400.0_f64);
    ms.round() as u64
}

pub(crate) fn sample_candidate_follow_delay_ms(rng: &mut impl Rng) -> u64 {
    let z = sample_standard_normal(rng);
    let ms = (320.0_f64 + (5.70_f64 + 0.40_f64 * z).exp()).clamp(420.0_f64, 1200.0_f64);
    ms.round() as u64
}

/// Sample 2D truncated Gaussian click dispersion `(dx, dy)` in resolution-
/// independent Majsoul 16:9 canvas units (added to canonical center before
/// projecting to physical screen pixels & window fractions).
pub(crate) fn sample_human_canvas_offset(class: ClickClass, rng: &mut impl Rng) -> (f64, f64) {
    let (mx, sx, min_x, max_x, my, sy, min_y, max_y) = match class {
        // Fitted on n=58 tsumogiri clicks, clamped strictly inside tile center
        // so small windows (e.g. 720p VM) never clip an adjacent tile seam.
        ClickClass::Tsumogiri => (
            0.0014_f64, 0.10_f64, -0.18_f64, 0.18_f64,
            -0.12_f64, 0.10_f64, -0.28_f64, 0.12_f64,
        ),
        // Fitted on n=130 tedashi clicks, clamped safely inside the tile body.
        ClickClass::Tedashi => (
            -0.025_f64, 0.10_f64, -0.18_f64, 0.18_f64,
            -0.12_f64, 0.10_f64, -0.28_f64, 0.12_f64,
        ),
        // Fitted on n=64..68 action-button clicks (button width ~1.9, height ~0.85).
        ClickClass::Button => (
            0.06_f64, 0.20_f64, -0.38_f64, 0.42_f64,
            -0.06_f64, 0.10_f64, -0.22_f64, 0.16_f64,
        ),
        // Tight safe scatter inside a secondary chi/pon/kan candidate card (card ~1.4 x 1.05).
        ClickClass::Candidate => (
            0.0_f64, 0.11_f64, -0.24_f64, 0.24_f64,
            0.0_f64, 0.08_f64, -0.18_f64, 0.18_f64,
        ),
    };
    let dx = (mx + sx * sample_standard_normal(rng)).clamp(min_x, max_x);
    let dy = (my + sy * sample_standard_normal(rng)).clamp(min_y, max_y);
    (dx, dy)
}

#[derive(Debug, Clone, Serialize)]
pub struct AutoPlayRecord {
    pub id: u64,
    pub decision_id: u64,
    /// `"posted"` (HTTP POST sent) | `"dispatched"` (Codex tool_call emitted) |
    /// `"retrying"` (no client packet observed, auto-retrying) |
    /// `"confirmed"` (client outbound packet or turn advance confirmed) |
    /// `"escalated"` (error / unconfirmed after retries)
    pub status: &'static str,
    pub summary: String,
    pub action: String,
    pub tile: Option<String>,
    pub target: &'static str,
    pub x: i32,
    pub y: i32,
    pub probability: f64,
    pub round: String,
    pub turn: u32,
    pub detail: Option<String>,
    pub ts_ms: i64,
}

#[derive(Default)]
pub struct Control {
    pub enabled: bool,
    pub generation: u64,
    pub next_record_id: u64,
    pub next_decision_id: u64,
    pub history: VecDeque<AutoPlayRecord>,
}

impl Control {
    pub fn alloc_decision_id(&mut self) -> u64 {
        self.next_decision_id += 1;
        self.next_decision_id
    }

    pub fn push_record(
        &mut self,
        status: &'static str,
        signal: &DecisionSignal,
        detail: Option<String>,
    ) -> Vec<AutoPlayRecord> {
        let now_ms = chrono::Utc::now().timestamp_millis();
        if signal.decision_id > 0 {
            if let Some(existing) = self
                .history
                .iter_mut()
                .rev()
                .find(|r| r.decision_id == signal.decision_id)
            {
                if existing.status != "confirmed" || status == "confirmed" {
                    existing.status = status;
                    existing.x = signal.x;
                    existing.y = signal.y;
                    existing.detail = detail;
                    existing.ts_ms = now_ms;
                }
                return self.history.iter().cloned().collect();
            }
        }
        self.next_record_id += 1;
        let rec = AutoPlayRecord {
            id: self.next_record_id,
            decision_id: signal.decision_id,
            status,
            summary: signal.summary.clone(),
            action: signal.action.clone(),
            tile: signal.tile.clone(),
            target: signal.target,
            x: signal.x,
            y: signal.y,
            probability: signal.probability,
            round: signal.game.round.clone(),
            turn: signal.game.turn,
            detail,
            ts_ms: now_ms,
        };
        if self.history.len() >= CONTEXT_LIMIT {
            self.history.pop_front();
        }
        self.history.push_back(rec);
        self.history.iter().cloned().collect()
    }

    pub fn update_decision_status(
        &mut self,
        decision_id: u64,
        status: &'static str,
        detail: Option<String>,
    ) -> Option<Vec<AutoPlayRecord>> {
        if decision_id == 0 {
            return None;
        }
        let existing = self
            .history
            .iter_mut()
            .rev()
            .find(|r| r.decision_id == decision_id)?;
        if existing.status == "confirmed" && status != "confirmed" {
            return None;
        }
        existing.status = status;
        existing.detail = detail;
        existing.ts_ms = chrono::Utc::now().timestamp_millis();
        Some(self.history.iter().cloned().collect())
    }

    pub fn push_json_record(
        &mut self,
        status: &'static str,
        signal: &Value,
        detail: Option<String>,
    ) -> Vec<AutoPlayRecord> {
        let now_ms = chrono::Utc::now().timestamp_millis();
        let decision_id = signal
            .get("decision_id")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if decision_id > 0 {
            if let Some(existing) = self
                .history
                .iter_mut()
                .rev()
                .find(|r| r.decision_id == decision_id)
            {
                if existing.status != "confirmed" || status == "confirmed" {
                    existing.status = status;
                    existing.detail = detail;
                    existing.ts_ms = now_ms;
                }
                return self.history.iter().cloned().collect();
            }
        }
        self.next_record_id += 1;
        let summary = crate::codex_fake_model::format_decision_message(signal);
        let action = signal
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("click")
            .to_string();
        let tile = signal.get("tile").and_then(Value::as_str).map(String::from);
        let target = match signal.get("target").and_then(Value::as_str) {
            Some("button") => "button",
            Some("candidate") => "candidate",
            _ => "tile",
        };
        let x = signal.get("x").and_then(Value::as_i64).unwrap_or(0) as i32;
        let y = signal.get("y").and_then(Value::as_i64).unwrap_or(0) as i32;
        let probability = signal.get("probability").and_then(Value::as_f64).unwrap_or(0.0);
        let round = signal
            .get("game")
            .and_then(|g| g.get("round"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let turn = signal
            .get("game")
            .and_then(|g| g.get("turn"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let rec = AutoPlayRecord {
            id: self.next_record_id,
            decision_id,
            status,
            summary,
            action,
            tile,
            target,
            x,
            y,
            probability,
            round,
            turn,
            detail,
            ts_ms: now_ms,
        };
        if self.history.len() >= CONTEXT_LIMIT {
            self.history.pop_front();
        }
        self.history.push_back(rec);
        self.history.iter().cloned().collect()
    }

    pub fn records(&self) -> Vec<AutoPlayRecord> {
        self.history.iter().cloned().collect()
    }
}

pub async fn set_enabled<R: Runtime>(app: &tauri::AppHandle<R>, state: &AppState, enabled: bool) {
    {
        let mut control = state.auto_discard.lock().await;
        control.enabled = enabled;
        control.generation += 1;
    }
    let _ = app.emit("auto-discard", enabled);
    let fake_model_on = state.config.read().await.auto_discard.fake_model_enabled;
    if enabled && fake_model_on {
        if let Err(err) = crate::codex_fake_model::start_codex_runner(app, state).await {
            tracing::warn!("auto-start codex runner failed: {err}");
            let _ = state.notify_bus.send(
                crate::schema::Notification::warn("未能自动拉起 Codex")
                    .body(err)
                    .id("codex-runner"),
            );
        }
    } else if !enabled {
        crate::codex_fake_model::stop_codex_runner(app, state).await;
    }
}

pub async fn clear_context<R: Runtime>(app: &tauri::AppHandle<R>, state: &AppState) {
    let mut control = state.auto_discard.lock().await;
    control.history.clear();
    let _ = app.emit("auto-play-context", Vec::<AutoPlayRecord>::new());
}

// Same tile order and geometry as frontend/lib/overlayLayout.ts.
pub(crate) fn tile_position(hand: &[String], drawn: Option<&str>, dealer_first: bool, tile: &str) -> Option<(f64, f64)> {
    const ORDER: [&str; 37] = [
        "1m", "2m", "3m", "4m", "5mr", "5m", "6m", "7m", "8m", "9m",
        "1p", "2p", "3p", "4p", "5pr", "5p", "6p", "7p", "8p", "9p",
        "1s", "2s", "3s", "4s", "5sr", "5s", "6s", "7s", "8s", "9s",
        "E", "S", "W", "N", "P", "F", "C",
    ];
    if hand.len() > 14 || hand.len() % 3 != 2 || hand.iter().any(|t| !ORDER.contains(&t.as_str())) {
        return None;
    }
    let mut sorted: Vec<&str> = hand.iter().map(String::as_str).collect();
    sorted.sort_by_key(|t| ORDER.iter().position(|x| x == t));
    let separate = !dealer_first && drawn.is_some_and(|d| sorted.contains(&d));
    if separate {
        let d = drawn?;
        let i = sorted.iter().rposition(|t| *t == d)?;
        sorted.remove(i);
        if tile == d {
            return Some((2.23125 + sorted.len() as f64 * 0.790625 + 0.246875, 8.3625));
        }
    }
    let i = sorted.iter().rposition(|t| *t == tile)?;
    Some((2.23125 + i as f64 * 0.790625, 8.3625))
}

// Same button order and geometry as frontend/src/lib/overlayLayout.ts.
pub(crate) const BUTTONS: [(f64, f64); 6] = [
    (10.875, 7.0),
    (8.6375, 7.0),
    (6.4, 7.0),
    (10.875, 5.9),
    (8.6375, 5.9),
    (6.4, 5.9),
];

// Majsoul secondary call-candidate popup geometry on the 16:9 canvas (Akagi / majsoul-helper).
// Cards are centered around index 5 (7.83125, 6.3) with half-step spacing 0.83375
// (card pitch 1.6675). Formula for `len` candidates at 0-based `idx`: slot = 6 + 2*idx - len.
pub(crate) const CANDIDATES: [(f64, f64); 11] = [
    (3.6625, 6.3),
    (4.49625, 6.3),
    (5.33, 6.3),
    (6.16375, 6.3),
    (6.9975, 6.3),
    (7.83125, 6.3),
    (8.665, 6.3),
    (9.49875, 6.3),
    (10.3325, 6.3),
    (11.16625, 6.3),
    (12.0, 6.3),
];

// Majsoul secondary kan-candidate popup (4 tiles wide per card, centered at index 3 = 7.825, 6.3).
// Formula for `len` candidates at 0-based `idx`: slot = 4 + 2*idx - len.
pub(crate) const CANDIDATES_KAN: [(f64, f64); 7] = [
    (4.325, 6.3),
    (5.4915, 6.3),
    (6.6583, 6.3),
    (7.825, 6.3),
    (8.9917, 6.3),
    (10.1583, 6.3),
    (11.325, 6.3),
];

pub(crate) fn candidate_position(len: usize, idx: usize) -> Option<(f64, f64)> {
    if len < 2 || idx >= len {
        return None;
    }
    let slot = (6isize) + 2 * (idx as isize) - (len as isize);
    if (0..CANDIDATES.len() as isize).contains(&slot) {
        return Some(CANDIDATES[slot as usize]);
    }
    let x = (7.83125 + (idx as f64 - (len as f64 - 1.0) / 2.0) * 1.6675).clamp(1.0, 15.0);
    Some((x, 6.3))
}

pub(crate) fn kan_candidate_position(len: usize, idx: usize) -> Option<(f64, f64)> {
    if len < 2 || idx >= len {
        return None;
    }
    let slot = (4isize) + 2 * (idx as isize) - (len as isize);
    if (0..CANDIDATES_KAN.len() as isize).contains(&slot) {
        return Some(CANDIDATES_KAN[slot as usize]);
    }
    let x = (7.825 + (idx as f64 - (len as f64 - 1.0) / 2.0) * 2.3334).clamp(1.0, 15.0);
    Some((x, 6.3))
}

fn majsoul_op_to_button(op_type: u8) -> Option<&'static str> {
    match op_type {
        2 => Some("chi"),
        3 => Some("pon"),
        4 | 5 | 6 => Some("kan"),
        7 => Some("reach"),
        8 => Some("tsumo"),
        9 => Some("ron"),
        10 => Some("ryukyoku"),
        _ => None,
    }
}

fn button_priority(op: &str, responding: bool) -> Option<u8> {
    match op {
        "none" => Some(0),
        "tsumo" | "ron" => Some(1),
        "reach" => Some(2),
        "kan" => Some(if responding { 2 } else { 3 }),
        "pon" => Some(3),
        "chi" => Some(4),
        "ryukyoku" => Some(5),
        _ => None,
    }
}

fn button_position(
    options: &[Value],
    target_op: &str,
    responding: bool,
    majsoul_ops: Option<&MajsoulOpWindow>,
    our_seat: u8,
) -> Option<(f64, f64)> {
    // Prefer the authoritative server operation_list when it matches our seat
    // and includes the target op (so hidden/extra buttons never shift indices).
    if let Some(win) = majsoul_ops.filter(|w| w.seat == our_seat) {
        let mut ops = BTreeSet::new();
        for op in &win.ops {
            if let Some(name) = majsoul_op_to_button(op.op_type) {
                if button_priority(name, responding).is_some() {
                    ops.insert(name);
                }
            }
        }
        if !ops.is_empty() && (target_op == "none" || ops.contains(target_op)) {
            ops.insert("none");
            let mut sorted: Vec<&str> = ops.into_iter().collect();
            sorted.sort_by_key(|op| (button_priority(op, responding).unwrap_or(u8::MAX), *op));
            if let Some(idx) = sorted.iter().position(|op| *op == target_op) {
                return BUTTONS.get(idx).copied();
            }
        }
    }

    let mut ops = BTreeSet::new();
    for row in options {
        if let Some(kind) = row.get("kind").and_then(Value::as_str) {
            if kind != "discard" && button_priority(kind, responding).is_some() {
                ops.insert(kind);
            }
        }
    }
    if ops.is_empty() {
        return None;
    }
    ops.insert("none");
    let mut sorted: Vec<&str> = ops.into_iter().collect();
    sorted.sort_by_key(|op| (button_priority(op, responding).unwrap_or(u8::MAX), *op));
    let idx = sorted.iter().position(|op| *op == target_op)?;
    BUTTONS.get(idx).copied()
}

fn parse_ms_combination(raw: &str) -> Vec<String> {
    let mut out: Vec<String> = raw
        .split('|')
        .filter(|s| !s.is_empty())
        .map(|tok| ms_to_mjai(tok).unwrap_or(tok).to_string())
        .collect();
    out.sort_by(|a, b| compare_pai(a, b));
    out
}

fn strip_red(tile: &str) -> &str {
    tile.strip_suffix('r').unwrap_or(tile)
}

fn normalized_tiles(tiles: &[String]) -> Vec<String> {
    let mut out = tiles.to_vec();
    out.sort_by(|a, b| compare_pai(a, b));
    out
}

fn normalized_base_tiles(tiles: &[String]) -> Vec<String> {
    let mut out: Vec<String> = tiles.iter().map(|t| strip_red(t).to_string()).collect();
    out.sort_by(|a, b| compare_pai(a, b));
    out
}

fn match_combination_index(candidates: &[Vec<String>], want: &[String]) -> Option<usize> {
    if candidates.len() < 2 {
        return None;
    }
    if !want.is_empty() {
        let want_exact = normalized_tiles(want);
        if let Some(idx) = candidates.iter().position(|c| *c == want_exact) {
            return Some(idx);
        }
        let want_base = normalized_base_tiles(want);
        let base_matches: Vec<usize> = candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| normalized_base_tiles(c) == want_base)
            .map(|(i, _)| i)
            .collect();
        if !base_matches.is_empty() {
            // Prefer red-five combination when base tiles match and red wasn't distinguished.
            return base_matches
                .iter()
                .copied()
                .find(|&i| candidates[i].iter().any(|t| t.ends_with('r')))
                .or_else(|| base_matches.first().copied());
        }
    }
    // Never leave the popup stuck unanswered if a choice popup is definitely open.
    Some(0)
}

/// Derive Majsoul's ordered chi combinations from hand + called tile as a
/// fallback when live `operation_list` isn't available (e.g. unit tests / replays).
fn infer_chi_combinations(hand: &[String], called: &str) -> Vec<Vec<String>> {
    let base = strip_red(called);
    let bytes = base.as_bytes();
    if bytes.len() != 2 || !bytes[0].is_ascii_digit() || !matches!(bytes[1], b'm' | b'p' | b's') {
        return Vec::new();
    }
    let num = (bytes[0] - b'0') as i32;
    let suit = bytes[1] as char;
    let variants_for = |n: i32| -> Vec<String> {
        if !(1..=9).contains(&n) {
            return Vec::new();
        }
        let plain = format!("{n}{suit}");
        let mut out = Vec::new();
        if n == 5 {
            let red = format!("5{suit}r");
            if hand.iter().any(|t| t == &red) {
                out.push(red);
            }
        }
        if hand.iter().any(|t| t == &plain) {
            out.push(plain);
        }
        out
    };
    let mut combos = Vec::new();
    for (da, db) in [(-2, -1), (-1, 1), (1, 2)] {
        let va = variants_for(num + da);
        let vb = variants_for(num + db);
        for a in &va {
            for b in &vb {
                let mut pair = vec![a.clone(), b.clone()];
                pair.sort_by(|x, y| compare_pai(x, y));
                if !combos.contains(&pair) {
                    combos.push(pair);
                }
            }
        }
    }
    combos
}

fn infer_pon_combinations(hand: &[String], called: &str) -> Vec<Vec<String>> {
    let base = strip_red(called);
    let bytes = base.as_bytes();
    if bytes.len() != 2 || bytes[0] != b'5' || !matches!(bytes[1], b'm' | b'p' | b's') {
        return Vec::new();
    }
    let suit = bytes[1] as char;
    let red = format!("5{suit}r");
    let plain = format!("5{suit}");
    let n_red = hand.iter().filter(|t| *t == &red).count();
    let n_plain = hand.iter().filter(|t| *t == &plain).count();
    if n_red >= 1 && n_plain >= 2 {
        vec![vec![red, plain.clone()], vec![plain.clone(), plain]]
    } else {
        Vec::new()
    }
}

fn extract_consumed(top: &Value, response: &BotResponse) -> Vec<String> {
    if let Some(arr) = top.get("consumed").and_then(Value::as_array) {
        let v: Vec<String> = arr
            .iter()
            .filter_map(Value::as_str)
            .map(String::from)
            .collect();
        if !v.is_empty() {
            return v;
        }
    }
    match &response.action {
        MjaiEvent::Chi { consumed, .. } | MjaiEvent::Pon { consumed, .. } => consumed.to_vec(),
        MjaiEvent::Ankan { consumed, .. } => consumed.to_vec(),
        MjaiEvent::Kakan { pai, consumed, .. } => {
            let mut v = consumed.to_vec();
            v.push(pai.clone());
            v
        }
        _ => Vec::new(),
    }
}

fn plan_meld_candidate_click(
    action: &str,
    responding: bool,
    tile: Option<&str>,
    top: &Value,
    response: &BotResponse,
    hand: &[String],
    our_seat: u8,
    majsoul_ops: Option<&MajsoulOpWindow>,
) -> Option<NextClickPlan> {
    let server_ops = majsoul_ops.filter(|w| w.seat == our_seat);
    match action {
        "chi" => {
            let candidates: Vec<Vec<String>> = if let Some(win) = server_ops {
                match win.ops.iter().find(|op| op.op_type == 2) {
                    Some(op) => op.combination.iter().map(|s| parse_ms_combination(s)).collect(),
                    None => return None,
                }
            } else {
                infer_chi_combinations(hand, tile?)
            };
            if candidates.len() < 2 {
                return None;
            }
            let want = extract_consumed(top, response);
            let idx = match_combination_index(&candidates, &want)?;
            let pt = candidate_position(candidates.len(), idx)?;
            let combo_text = candidates[idx].join("+");
            Some(NextClickPlan {
                target: "candidate",
                action: "chi_select".to_string(),
                click_class: ClickClass::Candidate,
                tile: combo_text.clone(),
                label: format!("选择吃牌组合 {combo_text} ({}/{})", idx + 1, candidates.len()),
                canvas: pt,
            })
        }
        "pon" => {
            let candidates: Vec<Vec<String>> = if let Some(win) = server_ops {
                match win.ops.iter().find(|op| op.op_type == 3) {
                    Some(op) => op.combination.iter().map(|s| parse_ms_combination(s)).collect(),
                    None => return None,
                }
            } else {
                infer_pon_combinations(hand, tile?)
            };
            if candidates.len() < 2 {
                return None;
            }
            let want = extract_consumed(top, response);
            let idx = match_combination_index(&candidates, &want)?;
            let pt = candidate_position(candidates.len(), idx)?;
            let combo_text = candidates[idx].join("+");
            Some(NextClickPlan {
                target: "candidate",
                action: "pon_select".to_string(),
                click_class: ClickClass::Candidate,
                tile: combo_text.clone(),
                label: format!("选择碰牌组合 {combo_text} ({}/{})", idx + 1, candidates.len()),
                canvas: pt,
            })
        }
        "kan" if !responding => {
            let win = server_ops?;
            let candidates: Vec<Vec<String>> = win
                .ops
                .iter()
                .filter(|op| op.op_type == 4 || op.op_type == 6)
                .flat_map(|op| op.combination.iter().map(|s| parse_ms_combination(s)))
                .collect();
            if candidates.len() < 2 {
                return None;
            }
            let want_tile = tile
                .map(String::from)
                .or_else(|| match &response.action {
                    MjaiEvent::Ankan { consumed, .. } => Some(consumed[0].clone()),
                    MjaiEvent::Kakan { pai, .. } => Some(pai.clone()),
                    _ => None,
                });
            let idx = want_tile
                .as_deref()
                .and_then(|wt| {
                    let base = strip_red(wt);
                    candidates
                        .iter()
                        .position(|c| c.first().is_some_and(|t| strip_red(t) == base))
                })
                .unwrap_or(0);
            let pt = kan_candidate_position(candidates.len(), idx)?;
            let tile_label = want_tile.unwrap_or_else(|| {
                candidates[idx]
                    .first()
                    .map(|t| strip_red(t).to_string())
                    .unwrap_or_else(|| "kan".to_string())
            });
            Some(NextClickPlan {
                target: "candidate",
                action: "kan_select".to_string(),
                click_class: ClickClass::Candidate,
                tile: tile_label.clone(),
                label: format!("选择杠牌 {tile_label} ({}/{})", idx + 1, candidates.len()),
                canvas: pt,
            })
        }
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq)]
struct NextClickPlan {
    target: &'static str,
    action: String,
    click_class: ClickClass,
    tile: String,
    label: String,
    canvas: (f64, f64),
}

#[derive(Debug, Clone, PartialEq)]
struct SignalPlan {
    target: &'static str,
    action: String,
    click_class: ClickClass,
    tile: Option<String>,
    probability: f64,
    canvas: (f64, f64),
    next_click: Option<NextClickPlan>,
}

#[derive(Debug, Clone, Serialize)]
pub struct NextClickSignal {
    pub x: i32,
    pub y: i32,
    pub canvas_x: f64,
    pub canvas_y: f64,
    pub jitter_canvas_x: f64,
    pub jitter_canvas_y: f64,
    pub delay_ms: u64,
    pub win_frac_x: f64,
    pub win_frac_y: f64,
    pub norm_x: Option<f64>,
    pub norm_y: Option<f64>,
    pub target: &'static str,
    pub action: String,
    pub tile: String,
    pub label: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DecisionGameContext {
    pub round: String,
    pub bakaze: String,
    pub kyoku: u8,
    pub honba: u8,
    pub kyotaku: u32,
    pub turn: u32,
    pub our_seat: u8,
    pub oya: u8,
    pub score: i32,
    pub dora_markers: Vec<String>,
    pub hand: Vec<String>,
    pub drawn_tile: Option<String>,
    pub riichi_declared: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct DecisionSignal {
    pub decision_id: u64,
    pub retry_attempt: u32,
    pub x: i32,
    pub y: i32,
    pub canvas_x: f64,
    pub canvas_y: f64,
    pub jitter_canvas_x: f64,
    pub jitter_canvas_y: f64,
    pub delay_ms: u64,
    pub click_class: &'static str,
    pub win_frac_x: f64,
    pub win_frac_y: f64,
    pub hwnd: isize,
    pub norm_x: Option<f64>,
    pub norm_y: Option<f64>,
    pub target: &'static str,
    pub action: String,
    pub tile: Option<String>,
    pub probability: f64,
    pub summary: String,
    pub game: DecisionGameContext,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_click: Option<NextClickSignal>,
    pub ts_ms: i64,
}

pub(crate) fn screen_point(rect: crate::overlay::GameRect, point: (f64, f64)) -> (f64, f64) {
    let unit = (rect.width as f64 / 16.0).min(rect.height as f64 / 9.0);
    let x = rect.x as f64 + (rect.width as f64 - unit * 16.0) / 2.0 + point.0 * unit;
    let y = rect.y as f64 + (rect.height as f64 - unit * 9.0) / 2.0 + point.1 * unit;
    (x, y)
}

#[cfg(windows)]
fn virtual_screen_bounds() -> Option<(i32, i32, i32, i32)> {
    use windows_sys::Win32::UI::WindowsAndMessaging::*;
    let (left, top, width, height) = unsafe {
        (
            GetSystemMetrics(SM_XVIRTUALSCREEN),
            GetSystemMetrics(SM_YVIRTUALSCREEN),
            GetSystemMetrics(SM_CXVIRTUALSCREEN),
            GetSystemMetrics(SM_CYVIRTUALSCREEN),
        )
    };
    (width > 1 && height > 1).then_some((left, top, width, height))
}

#[cfg(not(windows))]
fn virtual_screen_bounds() -> Option<(i32, i32, i32, i32)> {
    None
}

fn normalize_point(x: f64, y: f64, bounds: Option<(i32, i32, i32, i32)>) -> (Option<f64>, Option<f64>) {
    let Some((left, top, width, height)) = bounds else {
        return (None, None);
    };
    if width <= 1 || height <= 1 {
        return (None, None);
    }
    (
        Some((x - left as f64) / (width - 1) as f64),
        Some((y - top as f64) / (height - 1) as f64),
    )
}

fn plan_signal(
    response: &BotResponse,
    game: &GameStateSnapshot,
    majsoul_ops: Option<&MajsoulOpWindow>,
) -> Option<SignalPlan> {
    if game.num_players != 4 {
        return None;
    }
    let our_seat = game.our_seat?;
    let meta = response.meta.as_ref()?;
    if meta.get("model_error").is_some() {
        return None;
    }
    let context = meta.get("decision_context")?;
    if !crate::bot::manager::decision_is_current(context, game) {
        return None;
    }
    let options = meta.get("options")?.as_array()?;
    let mut top = None;
    let mut best = -1.0;
    for row in options {
        let p = row.get("probability")?.as_f64()?;
        if !(0.0..=1.0).contains(&p) {
            return None;
        }
        if p > best {
            best = p;
            top = Some(row);
        }
    }
    let top = top?;
    let action = top.get("kind")?.as_str()?;
    let tile = top.get("tile").and_then(Value::as_str).map(String::from);
    let me = game.players.iter().find(|p| p.seat == our_seat)?;
    let first = me.river.is_empty() && game.oya == our_seat && me.tehai.len() == 14 && me.melds.is_empty();
    if action == "discard" {
        let pai = tile.as_deref()?;
        let canvas = tile_position(&me.tehai, me.drawn_tile.as_deref(), first, pai)?;
        let is_tsumogiri = !first && me.drawn_tile.as_deref() == Some(pai);
        return Some(SignalPlan {
            target: "tile",
            action: action.to_string(),
            click_class: if is_tsumogiri {
                ClickClass::Tsumogiri
            } else {
                ClickClass::Tedashi
            },
            tile,
            probability: best,
            canvas,
            next_click: None,
        });
    }
    let responding = context.get("kind").and_then(Value::as_str) == Some("response");
    let canvas = button_position(options, action, responding, majsoul_ops, our_seat)?;
    let next_click = if action == "reach" {
        tile.as_deref().and_then(|pai| {
            tile_position(&me.tehai, me.drawn_tile.as_deref(), first, pai).map(|pt| NextClickPlan {
                target: "tile",
                action: "discard".to_string(),
                click_class: ClickClass::Tedashi,
                tile: pai.to_string(),
                label: format!("立直宣言切出 {pai}"),
                canvas: pt,
            })
        })
    } else if matches!(action, "chi" | "pon" | "kan") {
        plan_meld_candidate_click(
            action,
            responding,
            tile.as_deref(),
            top,
            response,
            &me.tehai,
            our_seat,
            majsoul_ops,
        )
    } else {
        None
    };
    Some(SignalPlan {
        target: "button",
        action: action.to_string(),
        click_class: ClickClass::Button,
        tile,
        probability: best,
        canvas,
        next_click,
    })
}

fn action_label(action: &str) -> &'static str {
    match action {
        "discard" => "切出",
        "reach" => "立直",
        "chi" => "吃",
        "pon" => "碰",
        "kan" => "杠",
        "tsumo" => "自摸",
        "ron" => "荣和",
        "ryukyoku" => "流局",
        "none" => "跳过",
        _ => "操作",
    }
}

pub(crate) fn wind_label(wind: &str) -> &'static str {
    match wind {
        "E" => "东",
        "S" => "南",
        "W" => "西",
        "N" => "北",
        _ => "局",
    }
}

pub(crate) fn window_fraction(x: f64, y: f64, win_rect: crate::overlay::GameRect) -> (f64, f64) {
    let w = (win_rect.width as f64).max(1.0);
    let h = (win_rect.height as f64).max(1.0);
    (
        ((x - win_rect.x as f64) / w).clamp(0.0, 1.0),
        ((y - win_rect.y as f64) / h).clamp(0.0, 1.0),
    )
}

#[allow(clippy::too_many_arguments)]
fn build_signal(
    plan: &SignalPlan,
    game: &GameStateSnapshot,
    hwnd: isize,
    client_rect: crate::overlay::GameRect,
    win_rect: crate::overlay::GameRect,
    bounds: Option<(i32, i32, i32, i32)>,
    humanize: bool,
    extra_delay_ms: u64,
    decision_id: u64,
    retry_attempt: u32,
    rng: &mut impl Rng,
) -> DecisionSignal {
    let (jitter_x, jitter_y, delay_ms) = if retry_attempt > 0 {
        // Automatic retry aims dead-center with zero extra pre-POST wait.
        (0.0, 0.0, 0)
    } else if humanize {
        let (dx, dy) = sample_human_canvas_offset(plan.click_class, rng);
        let d = sample_human_delay_ms(plan.click_class, rng)
            .saturating_add(extra_delay_ms)
            .min(MAX_PRE_POST_DELAY_MS);
        (dx, dy, d)
    } else {
        (0.0, 0.0, extra_delay_ms.min(MAX_PRE_POST_DELAY_MS))
    };
    let final_canvas = (plan.canvas.0 + jitter_x, plan.canvas.1 + jitter_y);
    let (x, y) = screen_point(client_rect, final_canvas);
    let (win_frac_x, win_frac_y) = window_fraction(x, y, win_rect);
    let (norm_x, norm_y) = normalize_point(x, y, bounds);
    let ix = x.round() as i32;
    let iy = y.round() as i32;
    let follow_extra = extra_delay_ms.min(500);
    let next_click = plan.next_click.as_ref().map(|nc| {
        let (njx, njy, ndelay) = if retry_attempt > 0 {
            let d = match nc.click_class {
                ClickClass::Candidate => 420u64.saturating_add(follow_extra).min(1800),
                _ => 480u64.saturating_add(follow_extra).min(1800),
            };
            (0.0, 0.0, d)
        } else if humanize {
            let (dx, dy) = sample_human_canvas_offset(nc.click_class, rng);
            let d = match nc.click_class {
                ClickClass::Candidate => sample_candidate_follow_delay_ms(rng),
                _ => sample_riichi_follow_delay_ms(rng),
            }
            .saturating_add(follow_extra)
            .min(1800);
            (dx, dy, d)
        } else {
            let d = match nc.click_class {
                ClickClass::Candidate => 380u64.saturating_add(follow_extra).min(1800),
                _ => 450u64.saturating_add(follow_extra).min(1800),
            };
            (0.0, 0.0, d)
        };
        let n_canvas = (nc.canvas.0 + njx, nc.canvas.1 + njy);
        let (nx, ny) = screen_point(client_rect, n_canvas);
        let (nfx, nfy) = window_fraction(nx, ny, win_rect);
        let (nnx, nny) = normalize_point(nx, ny, bounds);
        NextClickSignal {
            x: nx.round() as i32,
            y: ny.round() as i32,
            canvas_x: n_canvas.0,
            canvas_y: n_canvas.1,
            jitter_canvas_x: njx,
            jitter_canvas_y: njy,
            delay_ms: ndelay,
            win_frac_x: nfx,
            win_frac_y: nfy,
            norm_x: nnx,
            norm_y: nny,
            target: nc.target,
            action: nc.action.clone(),
            tile: nc.tile.clone(),
            label: nc.label.clone(),
        }
    });
    let our_seat = game.our_seat.unwrap_or(0);
    let me = game.players.iter().find(|p| p.seat == our_seat);
    let turn = if game.turn_count > 0 {
        game.turn_count
    } else {
        me.map(|p| p.river.len() as u32 + 1).unwrap_or(1)
    };
    let bakaze_str = game.bakaze.clone();
    let round = format!("{}{}局", wind_label(&bakaze_str), game.kyoku);
    let act_text = match (&plan.tile, plan.action.as_str(), &plan.next_click) {
        (Some(t), "discard", _) => format!("切出 {t}"),
        (Some(t), "reach", _) => format!("立直（随后切出 {t}）"),
        (Some(t), other, Some(nc)) => format!("{} {t}（{}）", action_label(other), nc.label),
        (None, other, Some(nc)) => format!("{}（{}）", action_label(other), nc.label),
        (Some(t), other, None) => format!("{} {t}", action_label(other)),
        (None, other, None) => action_label(other).to_string(),
    };
    let summary = format!(
        "{round} {}本场 第{turn}巡：{act_text}（{:.1}%），点击 ({ix}, {iy})",
        game.honba,
        plan.probability * 100.0
    );
    let game_ctx = DecisionGameContext {
        round,
        bakaze: bakaze_str,
        kyoku: game.kyoku,
        honba: game.honba,
        kyotaku: game.kyotaku,
        turn,
        our_seat,
        oya: game.oya,
        score: me.map(|p| p.score).unwrap_or(0),
        dora_markers: game.dora_markers.clone(),
        hand: me.map(|p| p.tehai.clone()).unwrap_or_default(),
        drawn_tile: me.and_then(|p| p.drawn_tile.clone()),
        riichi_declared: me.map(|p| p.riichi_declared).unwrap_or(false),
    };
    DecisionSignal {
        decision_id,
        retry_attempt,
        x: ix,
        y: iy,
        canvas_x: final_canvas.0,
        canvas_y: final_canvas.1,
        jitter_canvas_x: jitter_x,
        jitter_canvas_y: jitter_y,
        delay_ms,
        click_class: plan.click_class.as_str(),
        win_frac_x,
        win_frac_y,
        hwnd,
        norm_x,
        norm_y,
        target: plan.target,
        action: plan.action.clone(),
        tile: plan.tile.clone(),
        probability: plan.probability,
        summary,
        game: game_ctx,
        next_click,
        ts_ms: chrono::Utc::now().timestamp_millis(),
    }
}

fn post_signal(port: u16, signal: &DecisionSignal) -> Result<(), String> {
    let body = serde_json::to_vec(signal).map_err(|e| format!("序列化决策信号失败: {e}"))?;
    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
    let mut stream = TcpStream::connect_timeout(&addr, SIGNAL_TIMEOUT)
        .map_err(|e| format!("连接本地端口 {addr} 失败: {e}"))?;
    let _ = stream.set_write_timeout(Some(SIGNAL_TIMEOUT));
    let _ = stream.set_read_timeout(Some(SIGNAL_TIMEOUT));
    let header = format!(
        "POST {SIGNAL_PATH} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream
        .write_all(header.as_bytes())
        .and_then(|_| stream.write_all(&body))
        .and_then(|_| stream.flush())
        .map_err(|e| format!("发送决策信号到 {addr} 失败: {e}"))?;
    let mut resp = [0u8; 128];
    if let Ok(n) = stream.read(&mut resp) {
        if n > 0 {
            let first_line = String::from_utf8_lossy(&resp[..n]);
            let status_line = first_line.lines().next().unwrap_or("");
            if !status_line.contains(" 2") {
                return Err(format!("接收端返回非 2xx 状态: {status_line}"));
            }
        }
    }
    Ok(())
}

fn post_cancel(port: u16, decision_id: u64) {
    if port == 0 || decision_id == 0 {
        return;
    }
    let body = format!("{{\"decision_id\":{decision_id}}}");
    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(200)) else {
        return;
    };
    let _ = stream.set_write_timeout(Some(Duration::from_millis(200)));
    let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
    let req = format!(
        "POST {CANCEL_PATH} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(req.as_bytes());
    let _ = stream.flush();
    let mut buf = [0u8; 64];
    let _ = stream.read(&mut buf);
}

enum ConfirmOutcome {
    ClientAction(String),
    StateAdvanced,
    Aborted,
    TimedOut,
}

async fn wait_for_click_confirmation(
    st: &AppState,
    generation: u64,
    expected_snapshot: &GameStateSnapshot,
    start_client_seq: u64,
    notify: &std::sync::Arc<tokio::sync::Notify>,
    timeout: Duration,
) -> ConfirmOutcome {
    let deadline = Instant::now() + timeout;
    loop {
        // 1) Check outbound Majsoul client RPC (`inputOperation` / `inputChiPengGang`).
        if let Ok(diag) = st.capture_diagnostics.lock() {
            if diag.client_action_seq > start_client_seq {
                let desc = diag
                    .last_client_action
                    .as_ref()
                    .map(|a| a.describe())
                    .unwrap_or_else(|| "客户端操作".to_string());
                return ConfirmOutcome::ClientAction(desc);
            }
        }
        // 2) Check if user toggled auto-play off or game ended.
        if st.auto_discard.lock().await.generation != generation {
            return ConfirmOutcome::Aborted;
        }
        // 3) Fallback: check if server already advanced game state.
        let still_same_turn = st
            .game_tracker
            .lock()
            .await
            .snapshot()
            .as_ref()
            == Some(expected_snapshot);
        if !still_same_turn {
            return ConfirmOutcome::StateAdvanced;
        }
        let now = Instant::now();
        if now >= deadline {
            return ConfirmOutcome::TimedOut;
        }
        let step = (deadline - now).min(Duration::from_millis(120));
        let notified = notify.notified();
        let _ = tokio::time::timeout(step, notified).await;
    }
}

pub fn spawn<R: Runtime>(app: tauri::AppHandle<R>, state: AppState) {
    let mut responses = state.bot_response_bus.subscribe();
    let mut events = state.mjai_bus.subscribe();
    tauri::async_runtime::spawn(async move {
        let mut last_posted: Option<GameStateSnapshot> = None;
        let mut last_round_start: Option<Instant> = None;
        let mut last_our_meld_at: Option<Instant> = None;
        loop {
            tokio::select! {
                biased;
                event = events.recv() => {
                    match event {
                        Ok(MjaiEvent::StartGame { .. } | MjaiEvent::EndGame { .. }) => {
                            last_posted = None;
                            last_round_start = None;
                            last_our_meld_at = None;
                            set_enabled(&app, &state, false).await;
                        }
                        Ok(MjaiEvent::StartKyoku { .. }) => {
                            last_round_start = Some(Instant::now());
                            last_our_meld_at = None;
                        }
                        Ok(
                            MjaiEvent::Chi { actor, .. }
                            | MjaiEvent::Pon { actor, .. }
                            | MjaiEvent::Daiminkan { actor, .. }
                            | MjaiEvent::Ankan { actor, .. }
                            | MjaiEvent::Kakan { actor, .. },
                        ) => {
                            let our_seat = state.game_tracker.lock().await.our_seat();
                            if our_seat == Some(actor) {
                                last_our_meld_at = Some(Instant::now());
                            }
                        }
                        Ok(_) => {}
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                            last_posted = None;
                            set_enabled(&app, &state, false).await;
                        }
                        Err(_) => return,
                    }
                }
                response = responses.recv() => {
                    let Ok(response) = response else { continue; };
                    let (platform_kind, auto_cfg) = {
                        let cfg = state.config.read().await;
                        (cfg.platform.kind, cfg.auto_discard.clone())
                    };
                    if platform_kind != crate::config::Platform::Majsoul { continue; }
                    let auto_on = state.auto_discard.lock().await.enabled;
                    if (!auto_on && !auto_cfg.signal_enabled) || auto_cfg.signal_port == 0 {
                        continue;
                    }
                    let Some(snapshot) = state.game_tracker.lock().await.snapshot() else { continue; };
                    if last_posted.as_ref() == Some(&snapshot) { continue; }
                    let majsoul_ops = state
                        .capture_diagnostics
                        .lock()
                        .ok()
                        .and_then(|d| d.latest_majsoul_ops.clone());
                    let Some(sig_plan) = plan_signal(&response, &snapshot, majsoul_ops.as_ref()) else { continue; };

                    let Some(hwnd) = crate::overlay::win::foreground_game()
                        .or_else(crate::overlay::win::find_game)
                    else {
                        tracing::debug!("auto_discard POST skipped: Majsoul window unavailable");
                        continue;
                    };
                    let Some(rect) = crate::overlay::win::client_rect(hwnd) else {
                        tracing::debug!("auto_discard POST skipped: Majsoul client_rect unavailable");
                        continue;
                    };
                    let win_rect = crate::overlay::win::window_rect(hwnd).unwrap_or(rect);

                    last_posted = Some(snapshot.clone());
                    let expected_snapshot = snapshot.clone();
                    let (generation, decision_id) = {
                        let mut ctl = state.auto_discard.lock().await;
                        let did = ctl.alloc_decision_id();
                        (ctl.generation, did)
                    };
                    let humanize = auto_cfg.humanize_enabled;
                    let extra_delay_ms = auto_cfg.extra_delay_ms;
                    let mut signal = {
                        let mut rng = rand::rng();
                        build_signal(
                            &sig_plan,
                            &snapshot,
                            hwnd,
                            rect,
                            win_rect,
                            virtual_screen_bounds(),
                            humanize,
                            extra_delay_ms,
                            decision_id,
                            0,
                            &mut rng,
                        )
                    };
                    // Ensure Turn-0 clicks wait out Majsoul's round-start dealing animation.
                    if let Some(rs) = last_round_start {
                        let grace_ms = ROUND_START_BASE_GRACE_MS
                            .saturating_add(extra_delay_ms)
                            .min(4200);
                        let elapsed_ms = rs.elapsed().as_millis() as u64;
                        if elapsed_ms < grace_ms {
                            let rem = grace_ms - elapsed_ms;
                            if signal.delay_ms < rem {
                                signal.delay_ms = rem;
                            }
                        }
                    }
                    // Ensure post-chi/pon/kan discards wait out Majsoul's meld animation.
                    if let Some(ms_at) = last_our_meld_at {
                        let grace_ms = MELD_ANIMATION_BASE_GRACE_MS
                            .saturating_add(extra_delay_ms.min(500))
                            .min(2600);
                        let elapsed_ms = ms_at.elapsed().as_millis() as u64;
                        if elapsed_ms < grace_ms {
                            let rem = grace_ms - elapsed_ms;
                            if signal.delay_ms < rem {
                                signal.delay_ms = rem;
                            }
                        }
                    }
                    let port = auto_cfg.signal_port;
                    let app_h = app.clone();
                    let st = state.clone();
                    // Capture client outbound action sequence BEFORE sleeping so
                    // manual clicks (including manual "跳过") during pre-POST wait
                    // are detected immediately and never followed by a stale click.
                    let (start_client_seq, client_notify) = match st.capture_diagnostics.lock() {
                        Ok(diag) => (diag.client_action_seq, diag.client_action_notify.clone()),
                        Err(_) => (0, std::sync::Arc::new(tokio::sync::Notify::new())),
                    };
                    tauri::async_runtime::spawn(async move {
                        if signal.delay_ms > 0 {
                            tokio::time::sleep(Duration::from_millis(signal.delay_ms)).await;
                            // Abort cleanly if the user toggled auto-play off, manually acted,
                            // or the turn already advanced.
                            let ctl_gen = st.auto_discard.lock().await.generation;
                            if ctl_gen != generation {
                                return;
                            }
                            if let Ok(diag) = st.capture_diagnostics.lock() {
                                if diag.client_action_seq > start_client_seq {
                                    return;
                                }
                            }
                            let still_same_turn = st
                                .game_tracker
                                .lock()
                                .await
                                .snapshot()
                                .as_ref()
                                == Some(&expected_snapshot);
                            if !still_same_turn {
                                return;
                            }
                        }

                        let verify_started = Instant::now();

                        for attempt in 0..=MAX_CLICK_RETRIES {
                            let current_sig = if attempt == 0 {
                                signal.clone()
                            } else {
                                // Re-sample live Majsoul window rect and aim dead-center on retry.
                                let live_hwnd = crate::overlay::win::foreground_game()
                                    .or_else(crate::overlay::win::find_game)
                                    .unwrap_or(hwnd);
                                let live_rect = crate::overlay::win::client_rect(live_hwnd).unwrap_or(rect);
                                let live_win = crate::overlay::win::window_rect(live_hwnd).unwrap_or(live_rect);
                                let mut rng = rand::rng();
                                build_signal(
                                    &sig_plan,
                                    &expected_snapshot,
                                    live_hwnd,
                                    live_rect,
                                    live_win,
                                    virtual_screen_bounds(),
                                    false,
                                    extra_delay_ms,
                                    decision_id,
                                    attempt,
                                    &mut rng,
                                )
                            };

                            if attempt > 0 {
                                let mut control = st.auto_discard.lock().await;
                                let records = control.push_record(
                                    "retrying",
                                    &current_sig,
                                    Some(format!(
                                        "未收到客户端发包，自动补点 ({attempt}/{MAX_CLICK_RETRIES})"
                                    )),
                                );
                                let _ = app_h.emit("auto-play-context", records);
                                tracing::info!(
                                    "auto_discard retrying decision_id={decision_id} attempt={attempt}/{MAX_CLICK_RETRIES} at ({}, {})",
                                    current_sig.x,
                                    current_sig.y
                                );
                            }

                            let mut sig_for_post = current_sig.clone();
                            sig_for_post.ts_ms = chrono::Utc::now().timestamp_millis();
                            let res = tokio::task::spawn_blocking(move || post_signal(port, &sig_for_post)).await;
                            match res {
                                Ok(Ok(())) => {
                                    if attempt == 0 {
                                        let mut control = st.auto_discard.lock().await;
                                        let detail = if current_sig.delay_ms > 0 {
                                            format!("已推送 · 延迟 {}ms，等待确认", current_sig.delay_ms)
                                        } else {
                                            "已推送，等待客户端确认".to_string()
                                        };
                                        let records = control.push_record("posted", &current_sig, Some(detail));
                                        let _ = app_h.emit("auto-play-context", records);
                                    }
                                }
                                Ok(Err(err)) => {
                                    tracing::warn!("auto_discard signal POST failed: {err}");
                                    let mut control = st.auto_discard.lock().await;
                                    let records = control.push_record("escalated", &current_sig, Some(err.clone()));
                                    let _ = app_h.emit("auto-play-context", records);
                                    if auto_on {
                                        let _ = st.notify_bus.send(
                                            crate::schema::Notification::error("决策信号推送失败")
                                                .body(err)
                                                .id("auto-post-error"),
                                        );
                                    }
                                    return;
                                }
                                Err(e) => {
                                    tracing::warn!("auto_discard post task join error: {e}");
                                    return;
                                }
                            }

                            // Only run closed-loop retry verification when auto-play is actually active.
                            if !auto_on {
                                return;
                            }

                            let base_timeout_ms = if attempt == 0 {
                                INITIAL_CONFIRM_TIMEOUT_MS
                            } else {
                                RETRY_CONFIRM_TIMEOUT_MS
                            };
                            let extra_two_step_ms = current_sig
                                .next_click
                                .as_ref()
                                .map(|nc| nc.delay_ms.saturating_add(800))
                                .unwrap_or(0);
                            let wait_budget = Duration::from_millis(base_timeout_ms + extra_two_step_ms);

                            match wait_for_click_confirmation(
                                &st,
                                generation,
                                &expected_snapshot,
                                start_client_seq,
                                &client_notify,
                                wait_budget,
                            )
                            .await
                            {
                                ConfirmOutcome::ClientAction(desc) => {
                                    let _ = tokio::task::spawn_blocking(move || post_cancel(port, decision_id)).await;
                                    let elapsed_ms = verify_started.elapsed().as_millis();
                                    let detail = if attempt == 0 {
                                        format!("客户端已发包({desc}) · {elapsed_ms}ms")
                                    } else {
                                        format!("第{attempt}次补点成功 · 客户端已发包({desc}) · {elapsed_ms}ms")
                                    };
                                    let mut control = st.auto_discard.lock().await;
                                    if let Some(records) = control.update_decision_status(decision_id, "confirmed", Some(detail)) {
                                        let _ = app_h.emit("auto-play-context", records);
                                    }
                                    return;
                                }
                                ConfirmOutcome::StateAdvanced => {
                                    let _ = tokio::task::spawn_blocking(move || post_cancel(port, decision_id)).await;
                                    let elapsed_ms = verify_started.elapsed().as_millis();
                                    let detail = if attempt == 0 {
                                        format!("牌局已推进 · {elapsed_ms}ms")
                                    } else {
                                        format!("第{attempt}次补点后牌局已推进 · {elapsed_ms}ms")
                                    };
                                    let mut control = st.auto_discard.lock().await;
                                    if let Some(records) = control.update_decision_status(decision_id, "confirmed", Some(detail)) {
                                        let _ = app_h.emit("auto-play-context", records);
                                    }
                                    return;
                                }
                                ConfirmOutcome::Aborted => {
                                    let _ = tokio::task::spawn_blocking(move || post_cancel(port, decision_id)).await;
                                    return;
                                }
                                ConfirmOutcome::TimedOut => {
                                    if attempt == MAX_CLICK_RETRIES {
                                        let mut control = st.auto_discard.lock().await;
                                        if let Some(records) = control.update_decision_status(
                                            decision_id,
                                            "escalated",
                                            Some(format!("补点 {MAX_CLICK_RETRIES} 次后仍未检测到客户端发包")),
                                        ) {
                                            let _ = app_h.emit("auto-play-context", records);
                                        }
                                        tracing::warn!(
                                            "auto_discard decision_id={decision_id} unconfirmed after {MAX_CLICK_RETRIES} retries"
                                        );
                                    }
                                }
                            }
                        }
                    });
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_keeps_red_fives_and_drawn_tile_distinct() {
        let hand = ["5m", "5mr", "1m", "5m", "9p"].map(String::from);
        assert_eq!(
            tile_position(&hand, Some("5m"), false, "5m"),
            Some((2.23125 + 4.0 * 0.790625 + 0.246875, 8.3625))
        );
        assert_eq!(
            tile_position(&hand, Some("5m"), false, "5mr"),
            Some((2.23125 + 0.790625, 8.3625))
        );
        assert_eq!(tile_position(&hand, None, false, "C"), None);
        assert_eq!(tile_position(&["?".into(), "1m".into()], None, false, "1m"), None);
    }

    fn fixture() -> (BotResponse, GameStateSnapshot) {
        use serde_json::json;
        let game = serde_json::from_value(json!({
            "bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":1,"current_player":0,
            "turn_count":1,"phase":"wait_act","is_done":false,"num_players":4,"our_seat":0,"dora_markers":[],
            "players":[{"seat":0,"tehai":["1m","9p"],"melds":[],"river":[],"score":25000,
                "riichi_declared":false,"riichi_stage":false,"double_riichi":false,"riichi_declaration_index":null,"drawn_tile":"9p"}]
        })).unwrap();
        let response = serde_json::from_value(json!({"type":"dahai","actor":0,"pai":"9p","tsumogiri":true,
            "meta":{"decision_context":{"actor":0,"bakaze":"E","kyoku":1,"honba":0,"discards":0,"hand":["1m","9p"]},
                "options":[{"kind":"discard","tile":"9p","probability":0.8},{"kind":"reach","tile":"1m","probability":0.2}]}
        })).unwrap();
        (response, game)
    }

    #[test]
    fn signal_plan_rejects_stale_and_covers_discard_and_reach() {
        let (mut response, mut game) = fixture();
        let rect = crate::overlay::GameRect { x: 0, y: 0, width: 1920, height: 1080 };
        let discard_plan = plan_signal(&response, &game, None).expect("discard signal");
        assert_eq!(discard_plan.target, "tile");
        assert_eq!(discard_plan.action, "discard");
        let mut rng = rand::rng();
        let discard_sig = build_signal(&discard_plan, &game, 460792, rect, rect, Some((0, 0, 1920, 1080)), false, 0, 1, 0, &mut rng);
        assert_eq!(discard_sig.x, ((2.23125_f64 + 1.0 * 0.790625 + 0.246875) * 120.0).round() as i32);
        assert_eq!(discard_sig.y, (8.3625_f64 * 120.0).round() as i32);
        assert_eq!(discard_sig.game.round, "东1局");
        assert!(discard_sig.summary.contains("切出 9p"));

        game.honba += 1;
        assert!(plan_signal(&response, &game, None).is_none());
        game.honba -= 1;

        response.meta.as_mut().unwrap()["options"][1]["probability"] = serde_json::json!(0.9);
        let reach_plan = plan_signal(&response, &game, None).expect("reach signal");
        assert_eq!(reach_plan.target, "button");
        assert_eq!(reach_plan.action, "reach");
        assert_eq!(reach_plan.canvas, BUTTONS[1]);
        let nc = reach_plan.next_click.as_ref().unwrap();
        assert_eq!(nc.tile, "1m");
        assert_eq!(nc.target, "tile");
        assert_eq!(nc.action, "discard");
    }

    #[test]
    fn posts_json_signal_to_local_http_port() {
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let _ = sock.set_read_timeout(Some(Duration::from_secs(2)));
            let mut buf = Vec::new();
            let mut chunk = [0u8; 512];
            loop {
                let n = sock.read(&mut chunk).unwrap_or(0);
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    let header = String::from_utf8_lossy(&buf[..pos]).to_string();
                    let content_len = header
                        .lines()
                        .find_map(|line| {
                            let (k, v) = line.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    if buf.len() >= pos + 4 + content_len {
                        break;
                    }
                }
            }
            let _ = sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok");
            String::from_utf8(buf).unwrap()
        });

        let (response, game) = fixture();
        let rect = crate::overlay::GameRect { x: 100, y: 50, width: 1600, height: 900 };
        let sig_plan = plan_signal(&response, &game, None).unwrap();
        let mut rng = rand::rng();
        let signal = build_signal(&sig_plan, &game, 460792, rect, rect, Some((0, 0, 1920, 1080)), false, 0, 1, 0, &mut rng);
        post_signal(port, &signal).expect("HTTP POST should succeed");

        let raw = server.join().unwrap();
        assert!(raw.starts_with("POST /decision HTTP/1.1\r\n"));
        let (_, body) = raw.split_once("\r\n\r\n").unwrap();
        let parsed: Value = serde_json::from_str(body).unwrap();
        assert_eq!(parsed["x"], signal.x);
        assert_eq!(parsed["y"], signal.y);
        assert_eq!(parsed["game"]["round"], "东1局");
    }

    #[test]
    fn context_history_keeps_only_recent_three_records() {
        let (response, game) = fixture();
        let rect = crate::overlay::GameRect { x: 0, y: 0, width: 1920, height: 1080 };
        let sig_plan = plan_signal(&response, &game, None).unwrap();
        let mut control = Control::default();
        let mut rng = rand::rng();
        for i in 1..=5 {
            let mut sig = build_signal(&sig_plan, &game, 460792, rect, rect, Some((0, 0, 1920, 1080)), false, 0, i as u64, 0, &mut rng);
            sig.summary = format!("第{i}巡切牌");
            let status = if i == 5 { "escalated" } else { "posted" };
            let detail = (i == 5).then(|| "工具返回 false".to_string());
            control.push_record(status, &sig, detail);
        }
        let recs = control.records();
        assert_eq!(recs.len(), 3);
        assert_eq!(recs[0].summary, "第3巡切牌");
        assert_eq!(recs[2].status, "escalated");

        // Updating an existing decision_id updates in-place instead of consuming another slot.
        let updated = control.update_decision_status(4, "confirmed", Some("客户端已发包".into())).unwrap();
        assert_eq!(updated.len(), 3);
        assert_eq!(updated[1].status, "confirmed");
        // Confirmed status is sticky and cannot be downgraded by a late dispatched update.
        assert!(control.update_decision_status(4, "dispatched", Some("late".into())).is_none());
    }

    #[test]
    fn humanized_delay_and_scatter_stay_within_safe_bounds() {
        let mut rng = rand::rng();
        for class in [
            ClickClass::Tsumogiri,
            ClickClass::Tedashi,
            ClickClass::Button,
            ClickClass::Candidate,
        ] {
            let mut delays = Vec::with_capacity(400);
            for _ in 0..400 {
                let d = sample_human_delay_ms(class, &mut rng);
                assert!((250..=4600).contains(&d), "delay out of bounds for {class:?}: {d}");
                delays.push(d);
                let (dx, dy) = sample_human_canvas_offset(class, &mut rng);
                match class {
                    ClickClass::Tsumogiri | ClickClass::Tedashi => {
                        assert!((-0.18..=0.18).contains(&dx), "tile dx out of hitbox: {dx}");
                        assert!((-0.28..=0.12).contains(&dy), "tile dy out of hitbox: {dy}");
                    }
                    ClickClass::Button => {
                        assert!((-0.38..=0.42).contains(&dx), "button dx out of hitbox: {dx}");
                        assert!((-0.22..=0.16).contains(&dy), "button dy out of hitbox: {dy}");
                    }
                    ClickClass::Candidate => {
                        assert!((-0.24..=0.24).contains(&dx), "candidate dx out of hitbox: {dx}");
                        assert!((-0.18..=0.18).contains(&dy), "candidate dy out of hitbox: {dy}");
                    }
                }
            }
            delays.sort_unstable();
            let med = delays[delays.len() / 2];
            assert!((350..=2600).contains(&med), "unexpected median for {class:?}: {med}ms");
        }

        let (response, game) = fixture();
        let rect = crate::overlay::GameRect { x: 0, y: 0, width: 1920, height: 1080 };
        let plan = plan_signal(&response, &game, None).unwrap();
        assert_eq!(plan.click_class, ClickClass::Tsumogiri);
        let sig = build_signal(&plan, &game, 460792, rect, rect, Some((0, 0, 1920, 1080)), true, 500, 10, 0, &mut rng);
        assert!(sig.delay_ms >= 750);
        assert_eq!(sig.click_class, "tsumogiri");
        // Jittered screen coordinates must remain consistent with jittered canvas_x/y.
        let (expected_sx, expected_sy) = screen_point(rect, (sig.canvas_x, sig.canvas_y));
        assert_eq!(sig.x, expected_sx.round() as i32);
        assert_eq!(sig.y, expected_sy.round() as i32);

        // Retry signal aims dead-center with zero pre-POST delay.
        let retry_sig = build_signal(&plan, &game, 460792, rect, rect, Some((0, 0, 1920, 1080)), true, 500, 10, 1, &mut rng);
        assert_eq!(retry_sig.delay_ms, 0);
        assert_eq!(retry_sig.jitter_canvas_x, 0.0);
        assert_eq!(retry_sig.jitter_canvas_y, 0.0);
        assert_eq!(retry_sig.retry_attempt, 1);
    }

    #[test]
    fn chi_pon_kan_multi_option_candidate_selection() {
        use crate::capture::diagnostics::MajsoulOperation;
        use serde_json::json;

        let game: GameStateSnapshot = serde_json::from_value(json!({
            "bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"current_player":0,
            "turn_count":5,"phase":"wait_response","is_done":false,"num_players":4,"our_seat":1,"dora_markers":[],
            "players":[
                {"seat":0,"tehai":[],"melds":[],"river":[{"tile":"5m","tedashi":true,"is_riichi":false}],"score":25000,
                 "riichi_declared":false,"riichi_stage":false,"double_riichi":false,"riichi_declaration_index":null,"drawn_tile":null},
                {"seat":1,"tehai":["3m","4m","6m","7m","5pr","5p","6p","1s","2s","3s","9s","E","E"],"melds":[],"river":[],"score":25000,
                 "riichi_declared":false,"riichi_stage":false,"double_riichi":false,"riichi_declaration_index":null,"drawn_tile":null}
            ]
        })).unwrap();

        // 1) Single chi combination -> NO secondary click.
        let single_ops = MajsoulOpWindow {
            seat: 1,
            action_name: "ActionDiscardTile".into(),
            ops: vec![MajsoulOperation { op_type: 2, combination: vec!["4m|6m".into()] }],
        };
        let chi_resp: BotResponse = serde_json::from_value(json!({
            "type":"chi","actor":1,"target":0,"pai":"5m","consumed":["4m","6m"],
            "meta":{
                "decision_context":{"actor":1,"bakaze":"E","kyoku":1,"honba":0,"discards":0,"kind":"response","target":0,"target_discards":1,
                    "hand":["1s","2s","3m","3s","4m","5p","5pr","6m","6p","7m","9s","E","E"]},
                "options":[
                    {"kind":"chi","tile":"5m","consumed":["4m","6m"],"probability":0.85},
                    {"kind":"none","tile":null,"probability":0.15}
                ]
            }
        })).unwrap();
        let single_plan = plan_signal(&chi_resp, &game, Some(&single_ops)).unwrap();
        assert_eq!(single_plan.action, "chi");
        assert!(single_plan.next_click.is_none());

        // 2) Three chi combinations -> picks middle card (slot 5) for 4m+6m, right card (slot 7) for 6m+7m.
        let tri_ops = MajsoulOpWindow {
            seat: 1,
            action_name: "ActionDiscardTile".into(),
            ops: vec![MajsoulOperation {
                op_type: 2,
                combination: vec!["3m|4m".into(), "4m|6m".into(), "6m|7m".into()],
            }],
        };
        let mid_plan = plan_signal(&chi_resp, &game, Some(&tri_ops)).unwrap();
        let mid_nc = mid_plan.next_click.as_ref().expect("mid chi candidate");
        assert_eq!(mid_nc.target, "candidate");
        assert_eq!(mid_nc.action, "chi_select");
        assert_eq!(mid_nc.canvas, CANDIDATES[5]);

        let mut high_resp = chi_resp.clone();
        high_resp.meta.as_mut().unwrap()["options"][0]["consumed"] = json!(["6m", "7m"]);
        let high_plan = plan_signal(&high_resp, &game, Some(&tri_ops)).unwrap();
        assert_eq!(high_plan.next_click.as_ref().unwrap().canvas, CANDIDATES[7]);

        // 3) Fallback without server ops derives the exact same 3 combinations from hand.
        let fallback_plan = plan_signal(&high_resp, &game, None).unwrap();
        assert_eq!(fallback_plan.next_click.as_ref().unwrap().canvas, CANDIDATES[7]);

        // 4) Red-5 vs plain-5 chi combinations: ["0p|6p", "5p|6p"].
        let red_ops = MajsoulOpWindow {
            seat: 1,
            action_name: "ActionDiscardTile".into(),
            ops: vec![MajsoulOperation {
                op_type: 2,
                combination: vec!["0p|6p".into(), "5p|6p".into()],
            }],
        };
        let mut red_resp = chi_resp.clone();
        red_resp.meta.as_mut().unwrap()["options"][0]["tile"] = json!("7p");
        red_resp.meta.as_mut().unwrap()["options"][0]["consumed"] = json!(["5pr", "6p"]);
        let red_plan = plan_signal(&red_resp, &game, Some(&red_ops)).unwrap();
        assert_eq!(red_plan.next_click.as_ref().unwrap().canvas, CANDIDATES[4]);

        red_resp.meta.as_mut().unwrap()["options"][0]["consumed"] = json!(["5p", "6p"]);
        let plain_plan = plan_signal(&red_resp, &game, Some(&red_ops)).unwrap();
        assert_eq!(plain_plan.next_click.as_ref().unwrap().canvas, CANDIDATES[6]);

        // 5) Pon with red-5 choice: ["0p|5p", "5p|5p"].
        let pon_ops = MajsoulOpWindow {
            seat: 1,
            action_name: "ActionDiscardTile".into(),
            ops: vec![MajsoulOperation {
                op_type: 3,
                combination: vec!["0p|5p".into(), "5p|5p".into()],
            }],
        };
        let pon_resp: BotResponse = serde_json::from_value(json!({
            "type":"pon","actor":1,"target":0,"pai":"5p","consumed":["5pr","5p"],
            "meta":{
                "decision_context":{"actor":1,"bakaze":"E","kyoku":1,"honba":0,"discards":0,"kind":"response","target":0,"target_discards":1,
                    "hand":["1s","2s","3m","3s","4m","5p","5pr","6m","6p","7m","9s","E","E"]},
                "options":[
                    {"kind":"pon","tile":"5p","consumed":["5pr","5p"],"probability":0.9},
                    {"kind":"none","tile":null,"probability":0.1}
                ]
            }
        })).unwrap();
        let pon_plan = plan_signal(&pon_resp, &game, Some(&pon_ops)).unwrap();
        assert_eq!(pon_plan.next_click.as_ref().unwrap().action, "pon_select");
        assert_eq!(pon_plan.next_click.as_ref().unwrap().canvas, CANDIDATES[4]);

        // 6) Multiple own-turn kans (ankan + kakan) -> uses CANDIDATES_KAN.
        let kan_game: GameStateSnapshot = serde_json::from_value(json!({
            "bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":1,"current_player":0,
            "turn_count":4,"phase":"wait_act","is_done":false,"num_players":4,"our_seat":0,"dora_markers":[],
            "players":[{"seat":0,"tehai":["1m","1m","1m","1m","9p"],"melds":[],"river":[],"score":25000,
                "riichi_declared":false,"riichi_stage":false,"double_riichi":false,"riichi_declaration_index":null,"drawn_tile":"9p"}]
        })).unwrap();
        let kan_ops = MajsoulOpWindow {
            seat: 0,
            action_name: "ActionDealTile".into(),
            ops: vec![
                MajsoulOperation { op_type: 4, combination: vec!["1m|1m|1m|1m".into()] },
                MajsoulOperation { op_type: 6, combination: vec!["9p|9p|9p|9p".into()] },
            ],
        };
        let kan_resp: BotResponse = serde_json::from_value(json!({
            "type":"kakan","actor":0,"pai":"9p","consumed":["9p","9p","9p"],
            "meta":{
                "decision_context":{"actor":0,"bakaze":"E","kyoku":1,"honba":0,"discards":0,"hand":["1m","1m","1m","1m","9p"]},
                "options":[
                    {"kind":"kan","tile":"9p","probability":0.8},
                    {"kind":"discard","tile":"9p","probability":0.2}
                ]
            }
        })).unwrap();
        let kan_plan = plan_signal(&kan_resp, &kan_game, Some(&kan_ops)).unwrap();
        let kan_nc = kan_plan.next_click.as_ref().expect("kan candidate");
        assert_eq!(kan_nc.action, "kan_select");
        assert_eq!(kan_nc.canvas, CANDIDATES_KAN[4]);
    }
}
