//! Auto-play signal planner & local HTTP POST dispatcher.
//!
//! Direct local `SendInput` mouse clicking has been removed. When auto-play is
//! enabled (or background HTTP forwarding is enabled in Settings), this module
//! computes the target Majsoul 16:9 canvas and screen coordinates for the top
//! model recommendation (discard, riichi two-step, call, win, or skip) and
//! sends a structured JSON payload via local `POST http://127.0.0.1:<port>/decision`
//! to ChiShu's built-in Codex fake-model gateway (or an external listener).

use crate::{bot::BotResponse, game_state::GameStateSnapshot, ipc::AppState, schema::MjaiEvent};
use rand::Rng;
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeSet, VecDeque};
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::time::Duration;
use tauri::{Emitter, Runtime};

pub const SIGNAL_PATH: &str = "/decision";
pub const CONTEXT_LIMIT: usize = 3;
const SIGNAL_TIMEOUT: Duration = Duration::from_millis(400);
/// Typical inference + Codex `cua_repl` round-trip latency subtracted from
/// sampled human reaction time when scheduling the pre-POST wait.
const PIPELINE_OVERHEAD_MS: u64 = 250;

/// Action category for the fitted human reaction-time & spatial-scatter model
/// (`human_clicks_20261221.jsonl`, 193/203 human actions after dropping the
/// slowest 5% distraction outliers; overall shifted log-normal KS = 0.0433).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ClickClass {
    Tsumogiri,
    Tedashi,
    Button,
}

impl ClickClass {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            ClickClass::Tsumogiri => "tsumogiri",
            ClickClass::Tedashi => "tedashi",
            ClickClass::Button => "button",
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
    };
    let z = sample_standard_normal(rng);
    let target_ms = (t0 + (mu + sigma * z).exp()).clamp(min_target, max_target);
    let wait_ms = (target_ms.round() as u64).saturating_sub(PIPELINE_OVERHEAD_MS);
    wait_ms.max(250)
}

/// Sample inter-click delay (ms) between pressing the riichi button and
/// clicking the declaration discard tile.
pub(crate) fn sample_riichi_follow_delay_ms(rng: &mut impl Rng) -> u64 {
    let z = sample_standard_normal(rng);
    let ms = (350.0_f64 + (6.15_f64 + 0.45_f64 * z).exp()).clamp(450.0_f64, 1400.0_f64);
    ms.round() as u64
}

/// Sample 2D truncated Gaussian click dispersion `(dx, dy)` in resolution-
/// independent Majsoul 16:9 canvas units (added to canonical center before
/// projecting to physical screen pixels & window fractions).
pub(crate) fn sample_human_canvas_offset(class: ClickClass, rng: &mut impl Rng) -> (f64, f64) {
    let (mx, sx, min_x, max_x, my, sy, min_y, max_y) = match class {
        // Fitted on n=58 tsumogiri clicks (tile half-width 0.395, height ~1.2).
        ClickClass::Tsumogiri => (
            0.0014_f64, 0.1389_f64, -0.28_f64, 0.26_f64,
            -0.1986_f64, 0.1337_f64, -0.48_f64, 0.14_f64,
        ),
        // Fitted on n=130 tedashi clicks.
        ClickClass::Tedashi => (
            -0.0450_f64, 0.1233_f64, -0.28_f64, 0.24_f64,
            -0.2277_f64, 0.1464_f64, -0.50_f64, 0.14_f64,
        ),
        // Fitted on n=64..68 action-button clicks (button width ~1.9, height ~0.85).
        ClickClass::Button => (
            0.1174_f64, 0.2838_f64, -0.50_f64, 0.55_f64,
            -0.1402_f64, 0.1457_f64, -0.32_f64, 0.20_f64,
        ),
    };
    let dx = (mx + sx * sample_standard_normal(rng)).clamp(min_x, max_x);
    let dy = (my + sy * sample_standard_normal(rng)).clamp(min_y, max_y);
    (dx, dy)
}

#[derive(Debug, Clone, Serialize)]
pub struct AutoPlayRecord {
    pub id: u64,
    /// `"posted"` (HTTP POST sent) | `"dispatched"` (Codex tool_call emitted) | `"escalated"` (error / fallback)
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
    pub history: VecDeque<AutoPlayRecord>,
}

impl Control {
    pub fn push_record(
        &mut self,
        status: &'static str,
        signal: &DecisionSignal,
        detail: Option<String>,
    ) -> Vec<AutoPlayRecord> {
        self.next_record_id += 1;
        let rec = AutoPlayRecord {
            id: self.next_record_id,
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
            ts_ms: chrono::Utc::now().timestamp_millis(),
        };
        if self.history.len() >= CONTEXT_LIMIT {
            self.history.pop_front();
        }
        self.history.push_back(rec);
        self.history.iter().cloned().collect()
    }

    pub fn push_json_record(
        &mut self,
        status: &'static str,
        signal: &Value,
        detail: Option<String>,
    ) -> Vec<AutoPlayRecord> {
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
            ts_ms: chrono::Utc::now().timestamp_millis(),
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

fn button_position(options: &[Value], target_op: &str, responding: bool) -> Option<(f64, f64)> {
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

#[derive(Debug, Clone, PartialEq)]
struct SignalPlan {
    target: &'static str,
    action: String,
    click_class: ClickClass,
    tile: Option<String>,
    probability: f64,
    canvas: (f64, f64),
    next_click: Option<(String, (f64, f64))>,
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
    pub tile: String,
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

fn plan_signal(response: &BotResponse, game: &GameStateSnapshot) -> Option<SignalPlan> {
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
    let canvas = button_position(options, action, responding)?;
    let next_click = if action == "reach" {
        tile.as_deref().and_then(|pai| {
            tile_position(&me.tehai, me.drawn_tile.as_deref(), first, pai)
                .map(|pt| (pai.to_string(), pt))
        })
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

fn build_signal(
    plan: &SignalPlan,
    game: &GameStateSnapshot,
    hwnd: isize,
    client_rect: crate::overlay::GameRect,
    win_rect: crate::overlay::GameRect,
    bounds: Option<(i32, i32, i32, i32)>,
    humanize: bool,
    rng: &mut impl Rng,
) -> DecisionSignal {
    let (jitter_x, jitter_y, delay_ms) = if humanize {
        let (dx, dy) = sample_human_canvas_offset(plan.click_class, rng);
        (dx, dy, sample_human_delay_ms(plan.click_class, rng))
    } else {
        (0.0, 0.0, 0)
    };
    let final_canvas = (plan.canvas.0 + jitter_x, plan.canvas.1 + jitter_y);
    let (x, y) = screen_point(client_rect, final_canvas);
    let (win_frac_x, win_frac_y) = window_fraction(x, y, win_rect);
    let (norm_x, norm_y) = normalize_point(x, y, bounds);
    let ix = x.round() as i32;
    let iy = y.round() as i32;
    let next_click = plan.next_click.as_ref().map(|(tile, pt)| {
        let (njx, njy, ndelay) = if humanize {
            let (dx, dy) = sample_human_canvas_offset(ClickClass::Tedashi, rng);
            (dx, dy, sample_riichi_follow_delay_ms(rng))
        } else {
            (0.0, 0.0, 450)
        };
        let n_canvas = (pt.0 + njx, pt.1 + njy);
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
            tile: tile.clone(),
        }
    });
    let our_seat = game.our_seat.unwrap_or(0);
    let me = game.players.iter().find(|p| p.seat == our_seat);
    let bakaze_str = game.bakaze.clone();
    let round = format!("{}{}局", wind_label(&bakaze_str), game.kyoku);
    let act_text = match (&plan.tile, plan.action.as_str()) {
        (Some(t), "discard") => format!("切出 {t}"),
        (Some(t), "reach") => format!("立直（随后切出 {t}）"),
        (Some(t), other) => format!("{} {t}", action_label(other)),
        (None, other) => action_label(other).to_string(),
    };
    let summary = format!(
        "{round} {}本场 第{}巡：{act_text}（{:.1}%），点击 ({ix}, {iy})",
        game.honba,
        game.turn_count,
        plan.probability * 100.0
    );
    let game_ctx = DecisionGameContext {
        round,
        bakaze: bakaze_str,
        kyoku: game.kyoku,
        honba: game.honba,
        kyotaku: game.kyotaku,
        turn: game.turn_count,
        our_seat,
        oya: game.oya,
        score: me.map(|p| p.score).unwrap_or(0),
        dora_markers: game.dora_markers.clone(),
        hand: me.map(|p| p.tehai.clone()).unwrap_or_default(),
        drawn_tile: me.and_then(|p| p.drawn_tile.clone()),
        riichi_declared: me.map(|p| p.riichi_declared).unwrap_or(false),
    };
    DecisionSignal {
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

pub fn spawn<R: Runtime>(app: tauri::AppHandle<R>, state: AppState) {
    let mut responses = state.bot_response_bus.subscribe();
    let mut events = state.mjai_bus.subscribe();
    tauri::async_runtime::spawn(async move {
        let mut last_posted: Option<GameStateSnapshot> = None;
        loop {
            tokio::select! {
                biased;
                event = events.recv() => {
                    match event {
                        Ok(MjaiEvent::StartGame { .. } | MjaiEvent::EndGame { .. }) => {
                            last_posted = None;
                            set_enabled(&app, &state, false).await;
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
                    let Some(sig_plan) = plan_signal(&response, &snapshot) else { continue; };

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
                    let generation = state.auto_discard.lock().await.generation;
                    let humanize = auto_cfg.humanize_enabled;
                    let signal = {
                        let mut rng = rand::rng();
                        build_signal(
                            &sig_plan,
                            &snapshot,
                            hwnd,
                            rect,
                            win_rect,
                            virtual_screen_bounds(),
                            humanize,
                            &mut rng,
                        )
                    };
                    let port = auto_cfg.signal_port;
                    let app_h = app.clone();
                    let st = state.clone();
                    tauri::async_runtime::spawn(async move {
                        if signal.delay_ms > 0 {
                            tokio::time::sleep(Duration::from_millis(signal.delay_ms)).await;
                            // Abort cleanly if the user toggled auto-play off or the turn already advanced.
                            let ctl_gen = st.auto_discard.lock().await.generation;
                            if ctl_gen != generation {
                                return;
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
                        let mut sig_for_post = signal.clone();
                        sig_for_post.ts_ms = chrono::Utc::now().timestamp_millis();
                        let res = tokio::task::spawn_blocking(move || post_signal(port, &sig_for_post)).await;
                        match res {
                            Ok(Ok(())) => {
                                let mut control = st.auto_discard.lock().await;
                                let detail = if signal.delay_ms > 0 {
                                    format!("POST 127.0.0.1:{port}/decision · 延迟 {}ms", signal.delay_ms)
                                } else {
                                    format!("POST 127.0.0.1:{port}/decision")
                                };
                                let records = control.push_record("posted", &signal, Some(detail));
                                let _ = app_h.emit("auto-play-context", records);
                            }
                            Ok(Err(err)) => {
                                tracing::warn!("auto_discard signal POST failed: {err}");
                                let mut control = st.auto_discard.lock().await;
                                let records = control.push_record("escalated", &signal, Some(err.clone()));
                                let _ = app_h.emit("auto-play-context", records);
                                if auto_on {
                                    let _ = st.notify_bus.send(
                                        crate::schema::Notification::error("决策信号推送失败")
                                            .body(err)
                                            .id("auto-post-error"),
                                    );
                                }
                            }
                            Err(e) => {
                                tracing::warn!("auto_discard post task join error: {e}");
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
        let discard_plan = plan_signal(&response, &game).expect("discard signal");
        assert_eq!(discard_plan.target, "tile");
        assert_eq!(discard_plan.action, "discard");
        let mut rng = rand::rng();
        let discard_sig = build_signal(&discard_plan, &game, 460792, rect, rect, Some((0, 0, 1920, 1080)), false, &mut rng);
        assert_eq!(discard_sig.x, ((2.23125_f64 + 1.0 * 0.790625 + 0.246875) * 120.0).round() as i32);
        assert_eq!(discard_sig.y, (8.3625_f64 * 120.0).round() as i32);
        assert_eq!(discard_sig.game.round, "东1局");
        assert!(discard_sig.summary.contains("切出 9p"));

        game.honba += 1;
        assert!(plan_signal(&response, &game).is_none());
        game.honba -= 1;

        response.meta.as_mut().unwrap()["options"][1]["probability"] = serde_json::json!(0.9);
        let reach_plan = plan_signal(&response, &game).expect("reach signal");
        assert_eq!(reach_plan.target, "button");
        assert_eq!(reach_plan.action, "reach");
        assert_eq!(reach_plan.canvas, BUTTONS[1]);
        assert_eq!(reach_plan.next_click.as_ref().unwrap().0, "1m");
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
        let sig_plan = plan_signal(&response, &game).unwrap();
        let mut rng = rand::rng();
        let signal = build_signal(&sig_plan, &game, 460792, rect, rect, Some((0, 0, 1920, 1080)), false, &mut rng);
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
        let sig_plan = plan_signal(&response, &game).unwrap();
        let mut control = Control::default();
        let mut rng = rand::rng();
        for i in 1..=5 {
            let mut sig = build_signal(&sig_plan, &game, 460792, rect, rect, Some((0, 0, 1920, 1080)), false, &mut rng);
            sig.summary = format!("第{i}巡切牌");
            let status = if i == 5 { "escalated" } else { "posted" };
            let detail = (i == 5).then(|| "工具返回 false".to_string());
            control.push_record(status, &sig, detail);
        }
        let recs = control.records();
        assert_eq!(recs.len(), 3);
        assert_eq!(recs[0].summary, "第3巡切牌");
        assert_eq!(recs[2].status, "escalated");
    }

    #[test]
    fn humanized_delay_and_scatter_stay_within_safe_bounds() {
        let mut rng = rand::rng();
        for class in [ClickClass::Tsumogiri, ClickClass::Tedashi, ClickClass::Button] {
            let mut delays = Vec::with_capacity(400);
            for _ in 0..400 {
                let d = sample_human_delay_ms(class, &mut rng);
                assert!((250..=4600).contains(&d), "delay out of bounds for {class:?}: {d}");
                delays.push(d);
                let (dx, dy) = sample_human_canvas_offset(class, &mut rng);
                match class {
                    ClickClass::Tsumogiri | ClickClass::Tedashi => {
                        assert!((-0.28..=0.26).contains(&dx), "tile dx out of hitbox: {dx}");
                        assert!((-0.50..=0.14).contains(&dy), "tile dy out of hitbox: {dy}");
                    }
                    ClickClass::Button => {
                        assert!((-0.50..=0.55).contains(&dx), "button dx out of hitbox: {dx}");
                        assert!((-0.32..=0.20).contains(&dy), "button dy out of hitbox: {dy}");
                    }
                }
            }
            delays.sort_unstable();
            let med = delays[delays.len() / 2];
            assert!((500..=2600).contains(&med), "unexpected median for {class:?}: {med}ms");
        }

        let (response, game) = fixture();
        let rect = crate::overlay::GameRect { x: 0, y: 0, width: 1920, height: 1080 };
        let plan = plan_signal(&response, &game).unwrap();
        assert_eq!(plan.click_class, ClickClass::Tsumogiri);
        let sig = build_signal(&plan, &game, 460792, rect, rect, Some((0, 0, 1920, 1080)), true, &mut rng);
        assert!(sig.delay_ms >= 250);
        assert_eq!(sig.click_class, "tsumogiri");
        // Jittered screen coordinates must remain consistent with jittered canvas_x/y.
        let (expected_sx, expected_sy) = screen_point(rect, (sig.canvas_x, sig.canvas_y));
        assert_eq!(sig.x, expected_sx.round() as i32);
        assert_eq!(sig.y, expected_sy.round() as i32);
    }
}
