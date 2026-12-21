//! Human click & timing telemetry recorder for Majsoul.
//!
//! When `auto_discard.human_telemetry_enabled` is true, this module installs a
//! read-only Windows low-level mouse hook (`WH_MOUSE_LL`) on a dedicated thread
//! and correlates every click inside the foreground Majsoul client window with:
//! - Exact press/release timestamps (`hold_ms`, `since_prev_click_ms`,
//!   `since_turn_anchor_ms`, `since_bot_response_ms`, `dwell_before_down_ms`)
//! - Physical pixel coordinates, window fractions, and inverse-projected
//!   resolution-independent 16:9 canvas coordinates (plus offset from the
//!   nearest hand-tile or action-button center)
//! - Pre-click mouse approach trajectory (path length, straightness ratio,
//!   peak speed, and downsampled curve)
//! - Subsequent `mjai` actions by `our_seat` (`dahai`, `reach`, `chi`, `pon`,
//!   `kan`, `hora`) joined back to the triggering click(s) and exact expected
//!   tile center (`tsumogiri` vs `tedashi`, reaction time, spatial error).
//!
//! Raw records are appended line-by-line to
//! `<logging.dir>/human_telemetry/human_clicks_YYYYMMDD.jsonl`.
//! When disabled, the hook is uninstalled cleanly so zero overhead remains.

use crate::auto_discard::{tile_position, wind_label, window_fraction, BUTTONS};
use crate::bot::BotResponse;
use crate::game_state::GameStateSnapshot;
use crate::ipc::AppState;
use crate::overlay::GameRect;
use crate::schema::MjaiEvent;
use serde::Serialize;
use serde_json::Value;
use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tauri::{Emitter, Runtime};
use tokio::sync::{mpsc, Notify};

const MOVE_BUFFER_MAX: usize = 96;
const MOVE_WINDOW_MS: u64 = 1200;
const DWELL_RADIUS_PX: f64 = 6.0;
const MAX_TRAJECTORY_POINTS: usize = 24;
const RECENT_CLICKS_MAX: usize = 12;
const ACTION_CLICK_WINDOW_MS: u64 = 3000;
const TILE_W_CANVAS: f64 = 0.790625;
const TILE_H_CANVAS: f64 = 1.2;
const BUTTON_W_CANVAS: f64 = 1.9;
const BUTTON_H_CANVAS: f64 = 0.85;

#[derive(Debug, Clone, Serialize)]
pub struct HumanTelemetryStatus {
    pub enabled: bool,
    pub hook_active: bool,
    pub output_path: String,
    pub output_dir: String,
    pub clicks_recorded: u64,
    pub actions_recorded: u64,
    pub games_recorded: u64,
    pub last_click_at_ms: Option<i64>,
    pub last_error: Option<String>,
}

impl Default for HumanTelemetryStatus {
    fn default() -> Self {
        Self {
            enabled: false,
            hook_active: false,
            output_path: String::new(),
            output_dir: String::new(),
            clicks_recorded: 0,
            actions_recorded: 0,
            games_recorded: 0,
            last_click_at_ms: None,
            last_error: None,
        }
    }
}

pub struct TelemetryControl {
    pub status: HumanTelemetryStatus,
    pub reload: Arc<Notify>,
}

impl Default for TelemetryControl {
    fn default() -> Self {
        Self {
            status: HumanTelemetryStatus::default(),
            reload: Arc::new(Notify::new()),
        }
    }
}

pub async fn get_status(state: &AppState) -> HumanTelemetryStatus {
    state.human_telemetry.lock().await.status.clone()
}

pub async fn notify_config_changed(state: &AppState) {
    let reload = state.human_telemetry.lock().await.reload.clone();
    reload.notify_one();
}

pub async fn stop_hook(state: &AppState) {
    let reload = {
        let mut ctl = state.human_telemetry.lock().await;
        ctl.status.enabled = false;
        ctl.status.hook_active = false;
        ctl.reload.clone()
    };
    reload.notify_one();
    win_hook::clear_sender();
}

#[derive(Debug, Clone, Copy)]
struct RawMouseEvent {
    kind: MouseKind,
    x: i32,
    y: i32,
    injected: bool,
    ts_ms: i64,
    mono_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MouseKind {
    Move,
    LeftDown,
    LeftUp,
    RightDown,
    RightUp,
}

#[derive(Debug, Clone, Copy, Serialize)]
struct RectJson {
    x: i32,
    y: i32,
    width: u32,
    height: u32,
}

impl From<GameRect> for RectJson {
    fn from(r: GameRect) -> Self {
        Self {
            x: r.x,
            y: r.y,
            width: r.width,
            height: r.height,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct TrajectoryPoint {
    dt_ms_before_down: i64,
    x: i32,
    y: i32,
    canvas_x: f64,
    canvas_y: f64,
}

#[derive(Debug, Clone, Serialize)]
struct TrajectorySummary {
    move_samples: usize,
    move_start_x: i32,
    move_start_y: i32,
    move_start_canvas_x: f64,
    move_start_canvas_y: f64,
    path_length_px: f64,
    straight_dist_px: f64,
    straightness_ratio: Option<f64>,
    move_duration_ms: u64,
    peak_speed_px_per_s: f64,
    dwell_before_down_ms: u64,
    trajectory: Vec<TrajectoryPoint>,
}

#[derive(Debug, Clone, Serialize)]
struct NearestSlot {
    kind: &'static str,
    slot_index: usize,
    is_drawn_slot: bool,
    center_canvas_x: f64,
    center_canvas_y: f64,
    dx_canvas: f64,
    dy_canvas: f64,
    dx_unit_frac: f64,
    dy_unit_frac: f64,
}

#[derive(Debug, Clone, Serialize)]
struct GameBrief {
    game_seq: u64,
    kyoku_seq: u64,
    round: String,
    bakaze: String,
    kyoku: u8,
    honba: u8,
    kyotaku: u32,
    turn: u32,
    our_seat: Option<u8>,
    oya: u8,
    phase: String,
    hand_len: usize,
    melds_count: usize,
    drawn_tile: Option<String>,
    riichi_declared: bool,
    any_other_riichi: bool,
}

#[derive(Debug, Clone, Serialize)]
struct BotBrief {
    mono_ms: u64,
    top_action: Option<String>,
    top_tile: Option<String>,
    top_prob: Option<f64>,
    available_ops: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
struct GameBoundaryRecord {
    record_type: &'static str,
    event: &'static str,
    game_seq: u64,
    kyoku_seq: u64,
    ts_ms: i64,
    mono_ms: u64,
    our_seat: Option<u8>,
    num_players: Option<u8>,
    round: Option<String>,
    honba: Option<u8>,
}

#[derive(Debug, Clone, Serialize)]
struct TurnAnchorRecord {
    record_type: &'static str,
    anchor_id: u64,
    trigger_event: String,
    ts_ms: i64,
    mono_ms: u64,
    game: Option<GameBrief>,
    bot: Option<BotBrief>,
}

#[derive(Debug, Clone, Serialize)]
struct ClickRecord {
    record_type: &'static str,
    click_id: u64,
    button: &'static str,
    injected: bool,
    auto_discard_enabled: bool,
    down_ts_ms: i64,
    up_ts_ms: i64,
    down_mono_ms: u64,
    up_mono_ms: u64,
    hold_ms: u64,
    since_prev_click_ms: Option<u64>,
    since_turn_anchor_ms: Option<i64>,
    since_bot_response_ms: Option<i64>,
    turn_anchor_id: Option<u64>,
    down_x: i32,
    down_y: i32,
    up_x: i32,
    up_y: i32,
    drag_dx: i32,
    drag_dy: i32,
    hwnd: isize,
    client_rect: RectJson,
    window_rect: RectJson,
    win_frac_x: f64,
    win_frac_y: f64,
    canvas_x: f64,
    canvas_y: f64,
    region: &'static str,
    nearest_slot: Option<NearestSlot>,
    approach: TrajectorySummary,
    game: Option<GameBrief>,
    bot: Option<BotBrief>,
}

#[derive(Debug, Clone, Serialize)]
struct OurActionRecord {
    record_type: &'static str,
    action_id: u64,
    action_type: &'static str,
    pai: Option<String>,
    tsumogiri: Option<bool>,
    ts_ms: i64,
    mono_ms: u64,
    turn_anchor_id: Option<u64>,
    reaction_time_ms: Option<i64>,
    event_after_anchor_ms: Option<i64>,
    matched_click_id: Option<u64>,
    recent_click_ids: Vec<u64>,
    clicks_in_turn: usize,
    click_to_event_ms: Option<i64>,
    click_injected: Option<bool>,
    actual_canvas_x: Option<f64>,
    actual_canvas_y: Option<f64>,
    expected_canvas_x: Option<f64>,
    expected_canvas_y: Option<f64>,
    click_offset_canvas_x: Option<f64>,
    click_offset_canvas_y: Option<f64>,
    matched_bot_top: Option<bool>,
    game: Option<GameBrief>,
    bot: Option<BotBrief>,
}

#[derive(Debug, Clone)]
struct PendingDown {
    button: &'static str,
    x: i32,
    y: i32,
    injected: bool,
    ts_ms: i64,
    mono_ms: u64,
    hwnd: isize,
    client_rect: GameRect,
    window_rect: GameRect,
    approach: TrajectorySummary,
}

#[derive(Debug, Clone)]
struct RecentClickMeta {
    click_id: u64,
    button: &'static str,
    injected: bool,
    down_mono_ms: u64,
    up_mono_ms: u64,
    canvas_x: f64,
    canvas_y: f64,
    consumed: bool,
}

#[derive(Debug, Clone)]
struct TurnAnchorState {
    anchor_id: u64,
    mono_ms: u64,
}

pub(crate) fn screen_to_canvas(rect: GameRect, x: f64, y: f64) -> (f64, f64) {
    let unit = (rect.width as f64 / 16.0).min(rect.height as f64 / 9.0).max(1e-6);
    let origin_x = rect.x as f64 + (rect.width as f64 - unit * 16.0) / 2.0;
    let origin_y = rect.y as f64 + (rect.height as f64 - unit * 9.0) / 2.0;
    ((x - origin_x) / unit, (y - origin_y) / unit)
}

fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

fn classify_canvas_point(
    canvas_x: f64,
    canvas_y: f64,
    hand_len: Option<usize>,
    has_drawn_sep: bool,
) -> (&'static str, Option<NearestSlot>) {
    // Hand tile strip sits around y = 8.3625 (approx 7.65 .. 9.0).
    if (7.55..=9.05).contains(&canvas_y) && (1.6..=14.2).contains(&canvas_x) {
        let total = hand_len.unwrap_or(14).clamp(1, 14);
        let base_count = if has_drawn_sep && total >= 2 {
            total - 1
        } else {
            total
        };
        let mut best: Option<(f64, NearestSlot)> = None;
        for i in 0..base_count {
            let cx = 2.23125 + i as f64 * TILE_W_CANVAS;
            let cy = 8.3625;
            let dx = canvas_x - cx;
            let dy = canvas_y - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            if best.as_ref().is_none_or(|(d, _)| dist < *d) {
                best = Some((
                    dist,
                    NearestSlot {
                        kind: "hand_tile",
                        slot_index: i,
                        is_drawn_slot: false,
                        center_canvas_x: round4(cx),
                        center_canvas_y: round4(cy),
                        dx_canvas: round4(dx),
                        dy_canvas: round4(dy),
                        dx_unit_frac: round4(dx / TILE_W_CANVAS),
                        dy_unit_frac: round4(dy / TILE_H_CANVAS),
                    },
                ));
            }
        }
        if has_drawn_sep && total >= 2 {
            let cx = 2.23125 + base_count as f64 * TILE_W_CANVAS + 0.246875;
            let cy = 8.3625;
            let dx = canvas_x - cx;
            let dy = canvas_y - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            if best.as_ref().is_none_or(|(d, _)| dist < *d) {
                best = Some((
                    dist,
                    NearestSlot {
                        kind: "drawn_tile",
                        slot_index: base_count,
                        is_drawn_slot: true,
                        center_canvas_x: round4(cx),
                        center_canvas_y: round4(cy),
                        dx_canvas: round4(dx),
                        dy_canvas: round4(dy),
                        dx_unit_frac: round4(dx / TILE_W_CANVAS),
                        dy_unit_frac: round4(dy / TILE_H_CANVAS),
                    },
                ));
            }
        }
        if let Some((_, slot)) = best {
            let region = if slot.is_drawn_slot {
                "drawn_tile"
            } else {
                "hand_tile"
            };
            return (region, Some(slot));
        }
    }

    // Action buttons sit in two rows at y = 7.0 and y = 5.9, x in [6.4, 8.6375, 10.875].
    let mut best_btn: Option<(f64, NearestSlot)> = None;
    for (idx, &(bx, by)) in BUTTONS.iter().enumerate() {
        let dx = canvas_x - bx;
        let dy = canvas_y - by;
        if dx.abs() <= BUTTON_W_CANVAS * 0.65 && dy.abs() <= BUTTON_H_CANVAS * 0.7 {
            let dist = (dx * dx + dy * dy).sqrt();
            if best_btn.as_ref().is_none_or(|(d, _)| dist < *d) {
                best_btn = Some((
                    dist,
                    NearestSlot {
                        kind: "action_button",
                        slot_index: idx,
                        is_drawn_slot: false,
                        center_canvas_x: round4(bx),
                        center_canvas_y: round4(by),
                        dx_canvas: round4(dx),
                        dy_canvas: round4(dy),
                        dx_unit_frac: round4(dx / BUTTON_W_CANVAS),
                        dy_unit_frac: round4(dy / BUTTON_H_CANVAS),
                    },
                ));
            }
        }
    }
    if let Some((_, slot)) = best_btn {
        return ("action_button", Some(slot));
    }

    ("table_other", None)
}

fn summarize_trajectory(
    moves: &VecDeque<(u64, i32, i32)>,
    down_mono_ms: u64,
    down_x: i32,
    down_y: i32,
    client_rect: GameRect,
) -> TrajectorySummary {
    let min_mono = down_mono_ms.saturating_sub(MOVE_WINDOW_MS);
    let recent: Vec<(u64, i32, i32)> = moves
        .iter()
        .copied()
        .filter(|(t, _, _)| *t >= min_mono && *t <= down_mono_ms)
        .collect();

    if recent.is_empty() {
        let (cx, cy) = screen_to_canvas(client_rect, down_x as f64, down_y as f64);
        return TrajectorySummary {
            move_samples: 0,
            move_start_x: down_x,
            move_start_y: down_y,
            move_start_canvas_x: round4(cx),
            move_start_canvas_y: round4(cy),
            path_length_px: 0.0,
            straight_dist_px: 0.0,
            straightness_ratio: None,
            move_duration_ms: 0,
            peak_speed_px_per_s: 0.0,
            dwell_before_down_ms: 0,
            trajectory: Vec::new(),
        };
    }

    // Dwell before mousedown: scan backward from mousedown while within DWELL_RADIUS_PX.
    let mut dwell_start = down_mono_ms;
    for &(t, x, y) in recent.iter().rev() {
        let d = (((x - down_x) as f64).powi(2) + ((y - down_y) as f64).powi(2)).sqrt();
        if d <= DWELL_RADIUS_PX {
            dwell_start = t;
        } else {
            break;
        }
    }
    let dwell_before_down_ms = down_mono_ms.saturating_sub(dwell_start);

    // Compute path length, peak speed, and straightness across recent moves + final down point.
    let mut path_length_px = 0.0_f64;
    let mut peak_speed_px_per_s = 0.0_f64;
    let mut prev = recent[0];
    for &(t, x, y) in recent.iter().skip(1) {
        let seg = (((x - prev.1) as f64).powi(2) + ((y - prev.2) as f64).powi(2)).sqrt();
        path_length_px += seg;
        let dt = t.saturating_sub(prev.0);
        if dt > 0 {
            let speed = seg * 1000.0 / dt as f64;
            if speed > peak_speed_px_per_s {
                peak_speed_px_per_s = speed;
            }
        }
        prev = (t, x, y);
    }
    let tail_seg = (((down_x - prev.1) as f64).powi(2) + ((down_y - prev.2) as f64).powi(2)).sqrt();
    path_length_px += tail_seg;

    let first = recent[0];
    let straight_dist_px =
        (((down_x - first.1) as f64).powi(2) + ((down_y - first.2) as f64).powi(2)).sqrt();
    let straightness_ratio = (path_length_px > 1.0).then(|| round4(straight_dist_px / path_length_px));
    let move_duration_ms = down_mono_ms.saturating_sub(first.0);
    let (scx, scy) = screen_to_canvas(client_rect, first.1 as f64, first.2 as f64);

    // Downsample trajectory evenly to at most MAX_TRAJECTORY_POINTS.
    let stride = (recent.len() as f64 / MAX_TRAJECTORY_POINTS as f64).max(1.0);
    let mut trajectory = Vec::with_capacity(recent.len().min(MAX_TRAJECTORY_POINTS));
    let mut idx = 0.0;
    while (idx as usize) < recent.len() && trajectory.len() < MAX_TRAJECTORY_POINTS {
        let (t, x, y) = recent[idx as usize];
        let (cx, cy) = screen_to_canvas(client_rect, x as f64, y as f64);
        trajectory.push(TrajectoryPoint {
            dt_ms_before_down: t as i64 - down_mono_ms as i64,
            x,
            y,
            canvas_x: round4(cx),
            canvas_y: round4(cy),
        });
        idx += stride;
    }

    TrajectorySummary {
        move_samples: recent.len(),
        move_start_x: first.1,
        move_start_y: first.2,
        move_start_canvas_x: round4(scx),
        move_start_canvas_y: round4(scy),
        path_length_px: round4(path_length_px),
        straight_dist_px: round4(straight_dist_px),
        straightness_ratio,
        move_duration_ms,
        peak_speed_px_per_s: round4(peak_speed_px_per_s),
        dwell_before_down_ms,
        trajectory,
    }
}

fn game_brief(snapshot: &GameStateSnapshot, game_seq: u64, kyoku_seq: u64) -> GameBrief {
    let me = snapshot
        .our_seat
        .and_then(|seat| snapshot.players.iter().find(|p| p.seat == seat));
    let any_other_riichi = snapshot.players.iter().any(|p| {
        Some(p.seat) != snapshot.our_seat && (p.riichi_declared || p.riichi_stage)
    });
    let round = format!("{}{}局", wind_label(&snapshot.bakaze), snapshot.kyoku);
    let phase = match snapshot.phase {
        crate::game_state::snapshot::Phase::WaitAct => "wait_act",
        crate::game_state::snapshot::Phase::WaitResponse => "wait_response",
    }
    .to_string();
    GameBrief {
        game_seq,
        kyoku_seq,
        round,
        bakaze: snapshot.bakaze.clone(),
        kyoku: snapshot.kyoku,
        honba: snapshot.honba,
        kyotaku: snapshot.kyotaku,
        turn: snapshot.turn_count,
        our_seat: snapshot.our_seat,
        oya: snapshot.oya,
        phase,
        hand_len: me.map(|p| p.tehai.len()).unwrap_or(0),
        melds_count: me.map(|p| p.melds.len()).unwrap_or(0),
        drawn_tile: me.and_then(|p| p.drawn_tile.clone()),
        riichi_declared: me.map(|p| p.riichi_declared).unwrap_or(false),
        any_other_riichi,
    }
}

fn bot_brief(response: &BotResponse, mono_ms: u64) -> BotBrief {
    let mut top_action = None;
    let mut top_tile = None;
    let mut top_prob = None;
    let mut available_ops = Vec::new();
    if let Some(options) = response
        .meta
        .as_ref()
        .and_then(|m| m.get("options"))
        .and_then(Value::as_array)
    {
        let mut best = -1.0_f64;
        for row in options {
            if let Some(kind) = row.get("kind").and_then(Value::as_str) {
                if !available_ops.iter().any(|k| k == kind) {
                    available_ops.push(kind.to_string());
                }
            }
            if let Some(p) = row.get("probability").and_then(Value::as_f64) {
                if p > best {
                    best = p;
                    top_prob = Some(round4(p));
                    top_action = row.get("kind").and_then(Value::as_str).map(String::from);
                    top_tile = row.get("tile").and_then(Value::as_str).map(String::from);
                }
            }
        }
    }
    BotBrief {
        mono_ms,
        top_action,
        top_tile,
        top_prob,
        available_ops,
    }
}

fn point_inside_rect(rect: GameRect, x: i32, y: i32) -> bool {
    x >= rect.x
        && y >= rect.y
        && x < rect.x.saturating_add(rect.width as i32)
        && y < rect.y.saturating_add(rect.height as i32)
}

fn telemetry_dir_and_file(log_dir: &Path) -> (PathBuf, PathBuf) {
    let dir = log_dir.join("human_telemetry");
    let date = chrono::Local::now().format("%Y%m%d");
    let file = dir.join(format!("human_clicks_{date}.jsonl"));
    (dir, file)
}

struct JsonlSink {
    path: PathBuf,
    writer: BufWriter<File>,
}

impl JsonlSink {
    fn open(path: PathBuf) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("创建采集目录 {} 失败: {e}", parent.display()))?;
        }
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| format!("打开采集文件 {} 失败: {e}", path.display()))?;
        Ok(Self {
            path,
            writer: BufWriter::new(file),
        })
    }

    fn write_record<T: Serialize>(&mut self, record: &T) -> Result<(), String> {
        serde_json::to_writer(&mut self.writer, record)
            .map_err(|e| format!("序列化采集记录失败: {e}"))?;
        self.writer
            .write_all(b"\n")
            .and_then(|_| self.writer.flush())
            .map_err(|e| format!("写入采集文件失败: {e}"))
    }
}

#[cfg(windows)]
mod win_hook {
    use super::{MouseKind, RawMouseEvent};
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;
    use tokio::sync::mpsc;
    use windows_sys::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
    use windows_sys::Win32::System::Threading::GetCurrentThreadId;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CallNextHookEx, GetMessageW, PostThreadMessageW, SetWindowsHookExW, UnhookWindowsHookEx,
        MSG, MSLLHOOKSTRUCT, WH_MOUSE_LL, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE, WM_QUIT,
        WM_RBUTTONDOWN, WM_RBUTTONUP,
    };

    const LLMHF_INJECTED_MASK: u32 = 0x0000_0003;
    const MOVE_MIN_INTERVAL_MS: u32 = 14;

    static HOOK_TX: OnceLock<Mutex<Option<mpsc::UnboundedSender<RawMouseEvent>>>> = OnceLock::new();
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    static LAST_MOVE_TICK: AtomicU32 = AtomicU32::new(0);

    pub fn mono_ms() -> u64 {
        EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
    }

    fn tx_slot() -> &'static Mutex<Option<mpsc::UnboundedSender<RawMouseEvent>>> {
        HOOK_TX.get_or_init(|| Mutex::new(None))
    }

    pub fn clear_sender() {
        if let Ok(mut guard) = tx_slot().lock() {
            *guard = None;
        }
    }

    unsafe extern "system" fn mouse_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code >= 0 && lparam != 0 {
            let kind = match wparam as u32 {
                WM_MOUSEMOVE => Some(MouseKind::Move),
                WM_LBUTTONDOWN => Some(MouseKind::LeftDown),
                WM_LBUTTONUP => Some(MouseKind::LeftUp),
                WM_RBUTTONDOWN => Some(MouseKind::RightDown),
                WM_RBUTTONUP => Some(MouseKind::RightUp),
                _ => None,
            };
            if let Some(kind) = kind {
                let info = &*(lparam as *const MSLLHOOKSTRUCT);
                let mut should_send = true;
                if kind == MouseKind::Move {
                    let prev = LAST_MOVE_TICK.load(Ordering::Relaxed);
                    if info.time.wrapping_sub(prev) < MOVE_MIN_INTERVAL_MS {
                        should_send = false;
                    } else {
                        LAST_MOVE_TICK.store(info.time, Ordering::Relaxed);
                    }
                }
                if should_send {
                    if let Ok(guard) = tx_slot().try_lock() {
                        if let Some(tx) = guard.as_ref() {
                            let ev = RawMouseEvent {
                                kind,
                                x: info.pt.x,
                                y: info.pt.y,
                                injected: (info.flags & LLMHF_INJECTED_MASK) != 0,
                                ts_ms: chrono::Utc::now().timestamp_millis(),
                                mono_ms: mono_ms(),
                            };
                            let _ = tx.send(ev);
                        }
                    }
                }
            }
        }
        CallNextHookEx(std::ptr::null_mut(), code, wparam, lparam)
    }

    pub struct HookGuard {
        thread_id: u32,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl HookGuard {
        pub fn start(tx: mpsc::UnboundedSender<RawMouseEvent>) -> Result<Self, String> {
            let _ = EPOCH.get_or_init(Instant::now);
            {
                let mut guard = tx_slot()
                    .lock()
                    .map_err(|_| "mouse hook sender lock poisoned".to_string())?;
                *guard = Some(tx);
            }
            let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<u32, String>>(1);
            let handle = std::thread::Builder::new()
                .name("chishu-human-mouse-hook".into())
                .spawn(move || {
                    let tid = unsafe { GetCurrentThreadId() };
                    let hook = unsafe {
                        SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_proc), std::ptr::null_mut(), 0)
                    };
                    if hook.is_null() {
                        let err = std::io::Error::last_os_error();
                        let _ = ready_tx.send(Err(format!("安装鼠标监听钩子失败: {err}")));
                        return;
                    }
                    let _ = ready_tx.send(Ok(tid));
                    let mut msg: MSG = unsafe { std::mem::zeroed() };
                    loop {
                        let ret = unsafe { GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) };
                        if ret <= 0 {
                            break;
                        }
                    }
                    unsafe { UnhookWindowsHookEx(hook) };
                })
                .map_err(|e| format!("启动鼠标监听线程失败: {e}"))?;

            match ready_rx.recv_timeout(std::time::Duration::from_secs(3)) {
                Ok(Ok(thread_id)) => Ok(Self {
                    thread_id,
                    handle: Some(handle),
                }),
                Ok(Err(err)) => {
                    clear_sender();
                    let _ = handle.join();
                    Err(err)
                }
                Err(_) => {
                    clear_sender();
                    Err("等待鼠标监听钩子初始化超时".to_string())
                }
            }
        }
    }

    impl Drop for HookGuard {
        fn drop(&mut self) {
            clear_sender();
            if self.thread_id != 0 {
                unsafe {
                    PostThreadMessageW(self.thread_id, WM_QUIT, 0, 0);
                }
            }
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }
}

#[cfg(not(windows))]
mod win_hook {
    use super::RawMouseEvent;
    use std::sync::OnceLock;
    use std::time::Instant;
    use tokio::sync::mpsc;

    static EPOCH: OnceLock<Instant> = OnceLock::new();

    pub fn mono_ms() -> u64 {
        EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
    }

    pub fn clear_sender() {}

    pub struct HookGuard;
    impl HookGuard {
        pub fn start(_tx: mpsc::UnboundedSender<RawMouseEvent>) -> Result<Self, String> {
            Err("当前平台不支持全局鼠标点击采集".to_string())
        }
    }
}

pub fn spawn<R: Runtime>(app: tauri::AppHandle<R>, state: AppState) {
    tauri::async_runtime::spawn(async move {
        let mut mjai_rx = state.mjai_bus.subscribe();
        let mut bot_rx = state.bot_response_bus.subscribe();
        let reload = state.human_telemetry.lock().await.reload.clone();

        let (mouse_tx, mut mouse_rx) = mpsc::unbounded_channel::<RawMouseEvent>();
        let mut hook_guard: Option<win_hook::HookGuard> = None;
        let mut sink: Option<JsonlSink> = None;
        let mut enabled = false;

        let mut move_buf: VecDeque<(u64, i32, i32)> = VecDeque::with_capacity(MOVE_BUFFER_MAX);
        let mut pending_left: Option<PendingDown> = None;
        let mut pending_right: Option<PendingDown> = None;
        let mut recent_clicks: VecDeque<RecentClickMeta> = VecDeque::with_capacity(RECENT_CLICKS_MAX);

        let mut click_seq: u64 = 0;
        let mut action_seq: u64 = 0;
        let mut anchor_seq: u64 = 0;
        let mut game_seq: u64 = 0;
        let mut kyoku_seq: u64 = 0;
        let mut prev_click_mono: Option<u64> = None;
        let mut latest_anchor: Option<TurnAnchorState> = None;
        let mut latest_bot: Option<BotBrief> = None;
        let mut pre_action_snapshot: Option<GameStateSnapshot> = None;

        let sync_state = |app: &tauri::AppHandle<R>,
                          state: &AppState,
                          enabled: bool,
                          hook_active: bool,
                          output_dir: &Path,
                          output_path: &Path,
                          clicks: u64,
                          actions: u64,
                          games: u64,
                          last_click_at_ms: Option<i64>,
                          last_error: Option<String>| {
            let status = HumanTelemetryStatus {
                enabled,
                hook_active,
                output_path: output_path.to_string_lossy().into_owned(),
                output_dir: output_dir.to_string_lossy().into_owned(),
                clicks_recorded: clicks,
                actions_recorded: actions,
                games_recorded: games,
                last_click_at_ms,
                last_error,
            };
            let st = state.clone();
            let app_h = app.clone();
            async move {
                st.human_telemetry.lock().await.status = status.clone();
                let _ = app_h.emit("human-telemetry-status", &status);
            }
        };

        let mut last_click_at_ms: Option<i64> = None;
        let mut last_error: Option<String> = None;
        let mut current_dir = PathBuf::new();
        let mut current_path = PathBuf::new();

        // Perform initial config sync immediately.
        let mut check_interval = tokio::time::interval(Duration::from_secs(2));
        check_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

        let reconcile = |want_enabled: bool,
                         log_dir_cfg: &Path,
                         enabled: &mut bool,
                         hook_guard: &mut Option<win_hook::HookGuard>,
                         sink: &mut Option<JsonlSink>,
                         current_dir: &mut PathBuf,
                         current_path: &mut PathBuf,
                         last_error: &mut Option<String>,
                         mouse_tx: &mpsc::UnboundedSender<RawMouseEvent>| {
            let log_root = crate::util::resolve_dir(log_dir_cfg);
            let (dir, file_path) = telemetry_dir_and_file(&log_root);
            *current_dir = dir;
            *current_path = file_path.clone();

            if want_enabled {
                if hook_guard.is_none() {
                    match win_hook::HookGuard::start(mouse_tx.clone()) {
                        Ok(g) => {
                            *hook_guard = Some(g);
                            *last_error = None;
                            tracing::info!(
                                "human_telemetry: mouse hook active, writing to {}",
                                file_path.display()
                            );
                        }
                        Err(e) => {
                            tracing::warn!("human_telemetry: failed to start hook: {e}");
                            *last_error = Some(e);
                        }
                    }
                }
                if sink.as_ref().is_none_or(|s| s.path != file_path) {
                    match JsonlSink::open(file_path) {
                        Ok(s) => {
                            *sink = Some(s);
                            if hook_guard.is_some() {
                                *last_error = None;
                            }
                        }
                        Err(e) => {
                            tracing::warn!("human_telemetry: {e}");
                            *last_error = Some(e);
                        }
                    }
                }
            } else if *enabled || hook_guard.is_some() || sink.is_some() {
                *hook_guard = None;
                *sink = None;
                *last_error = None;
                tracing::info!("human_telemetry: stopped and mouse hook removed");
            }
            *enabled = want_enabled;
        };

        {
            let cfg = state.config.read().await;
            let want = cfg.auto_discard.human_telemetry_enabled;
            let log_dir_cfg = cfg.logging.dir.clone();
            drop(cfg);
            reconcile(
                want,
                &log_dir_cfg,
                &mut enabled,
                &mut hook_guard,
                &mut sink,
                &mut current_dir,
                &mut current_path,
                &mut last_error,
                &mouse_tx,
            );
            sync_state(
                &app,
                &state,
                enabled,
                hook_guard.is_some(),
                &current_dir,
                &current_path,
                click_seq,
                action_seq,
                game_seq,
                last_click_at_ms,
                last_error.clone(),
            )
            .await;
        }

        loop {
            tokio::select! {
                _ = reload.notified() => {
                    let cfg = state.config.read().await;
                    let want = cfg.auto_discard.human_telemetry_enabled;
                    let log_dir_cfg = cfg.logging.dir.clone();
                    drop(cfg);
                    reconcile(
                        want,
                        &log_dir_cfg,
                        &mut enabled,
                        &mut hook_guard,
                        &mut sink,
                        &mut current_dir,
                        &mut current_path,
                        &mut last_error,
                        &mouse_tx,
                    );
                    sync_state(
                        &app,
                        &state,
                        enabled,
                        hook_guard.is_some(),
                        &current_dir,
                        &current_path,
                        click_seq,
                        action_seq,
                        game_seq,
                        last_click_at_ms,
                        last_error.clone(),
                    ).await;
                }
                _ = check_interval.tick() => {
                    let cfg = state.config.read().await;
                    let want = cfg.auto_discard.human_telemetry_enabled;
                    let log_dir_cfg = cfg.logging.dir.clone();
                    drop(cfg);
                    let prev_enabled = enabled;
                    let prev_hook = hook_guard.is_some();
                    let prev_path = current_path.clone();
                    reconcile(
                        want,
                        &log_dir_cfg,
                        &mut enabled,
                        &mut hook_guard,
                        &mut sink,
                        &mut current_dir,
                        &mut current_path,
                        &mut last_error,
                        &mouse_tx,
                    );
                    if prev_enabled != enabled || prev_hook != hook_guard.is_some() || prev_path != current_path {
                        sync_state(
                            &app,
                            &state,
                            enabled,
                            hook_guard.is_some(),
                            &current_dir,
                            &current_path,
                            click_seq,
                            action_seq,
                            game_seq,
                            last_click_at_ms,
                            last_error.clone(),
                        ).await;
                    }
                }
                maybe_ev = mouse_rx.recv() => {
                    let Some(ev) = maybe_ev else { continue; };
                    if !enabled {
                        continue;
                    }
                    match ev.kind {
                        MouseKind::Move => {
                            if move_buf.len() >= MOVE_BUFFER_MAX {
                                move_buf.pop_front();
                            }
                            move_buf.push_back((ev.mono_ms, ev.x, ev.y));
                        }
                        MouseKind::LeftDown | MouseKind::RightDown => {
                            let Some(hwnd) = crate::overlay::win::foreground_game() else {
                                continue;
                            };
                            let Some(client_rect) = crate::overlay::win::client_rect(hwnd) else {
                                continue;
                            };
                            if !point_inside_rect(client_rect, ev.x, ev.y) {
                                continue;
                            }
                            let window_rect = crate::overlay::win::window_rect(hwnd).unwrap_or(client_rect);
                            let approach = summarize_trajectory(&move_buf, ev.mono_ms, ev.x, ev.y, client_rect);
                            let down = PendingDown {
                                button: if ev.kind == MouseKind::LeftDown { "left" } else { "right" },
                                x: ev.x,
                                y: ev.y,
                                injected: ev.injected,
                                ts_ms: ev.ts_ms,
                                mono_ms: ev.mono_ms,
                                hwnd,
                                client_rect,
                                window_rect,
                                approach,
                            };
                            if let Some(snap) = state.game_tracker.lock().await.snapshot() {
                                pre_action_snapshot = Some(snap);
                            }
                            if ev.kind == MouseKind::LeftDown {
                                pending_left = Some(down);
                            } else {
                                pending_right = Some(down);
                            }
                        }
                        MouseKind::LeftUp | MouseKind::RightUp => {
                            let pending = if ev.kind == MouseKind::LeftUp {
                                pending_left.take()
                            } else {
                                pending_right.take()
                            };
                            let Some(down) = pending else { continue; };
                            let snap = state.game_tracker.lock().await.snapshot();
                            if snap.is_some() {
                                pre_action_snapshot = snap.clone();
                            }
                            let (cx, cy) = screen_to_canvas(down.client_rect, down.x as f64, down.y as f64);
                            let (wfx, wfy) = window_fraction(down.x as f64, down.y as f64, down.window_rect);
                            let (hand_len, has_drawn_sep) = snap
                                .as_ref()
                                .and_then(|g| {
                                    let seat = g.our_seat?;
                                    let me = g.players.iter().find(|p| p.seat == seat)?;
                                    let first = me.river.is_empty()
                                        && g.oya == seat
                                        && me.tehai.len() == 14
                                        && me.melds.is_empty();
                                    let sep = !first
                                        && me.drawn_tile.as_deref().is_some_and(|d| me.tehai.iter().any(|t| t == d));
                                    Some((Some(me.tehai.len()), sep))
                                })
                                .unwrap_or((None, false));
                            let (region, nearest_slot) = classify_canvas_point(cx, cy, hand_len, has_drawn_sep);

                            click_seq += 1;
                            let hold_ms = ev.mono_ms.saturating_sub(down.mono_ms);
                            let since_prev_click_ms = prev_click_mono.map(|p| down.mono_ms.saturating_sub(p));
                            prev_click_mono = Some(down.mono_ms);

                            let since_turn_anchor_ms = latest_anchor
                                .as_ref()
                                .map(|a| down.mono_ms as i64 - a.mono_ms as i64);
                            let since_bot_response_ms = latest_bot
                                .as_ref()
                                .map(|b| down.mono_ms as i64 - b.mono_ms as i64);
                            let auto_discard_enabled = state.auto_discard.lock().await.enabled;

                            let record = ClickRecord {
                                record_type: "click",
                                click_id: click_seq,
                                button: down.button,
                                injected: down.injected || ev.injected,
                                auto_discard_enabled,
                                down_ts_ms: down.ts_ms,
                                up_ts_ms: ev.ts_ms,
                                down_mono_ms: down.mono_ms,
                                up_mono_ms: ev.mono_ms,
                                hold_ms,
                                since_prev_click_ms,
                                since_turn_anchor_ms,
                                since_bot_response_ms,
                                turn_anchor_id: latest_anchor.as_ref().map(|a| a.anchor_id),
                                down_x: down.x,
                                down_y: down.y,
                                up_x: ev.x,
                                up_y: ev.y,
                                drag_dx: ev.x - down.x,
                                drag_dy: ev.y - down.y,
                                hwnd: down.hwnd,
                                client_rect: down.client_rect.into(),
                                window_rect: down.window_rect.into(),
                                win_frac_x: round4(wfx),
                                win_frac_y: round4(wfy),
                                canvas_x: round4(cx),
                                canvas_y: round4(cy),
                                region,
                                nearest_slot,
                                approach: down.approach,
                                game: snap.as_ref().map(|g| game_brief(g, game_seq, kyoku_seq)),
                                bot: latest_bot.clone(),
                            };

                            if recent_clicks.len() >= RECENT_CLICKS_MAX {
                                recent_clicks.pop_front();
                            }
                            recent_clicks.push_back(RecentClickMeta {
                                click_id: click_seq,
                                button: down.button,
                                injected: down.injected || ev.injected,
                                down_mono_ms: down.mono_ms,
                                up_mono_ms: ev.mono_ms,
                                canvas_x: round4(cx),
                                canvas_y: round4(cy),
                                consumed: false,
                            });

                            if let Some(s) = sink.as_mut() {
                                if let Err(e) = s.write_record(&record) {
                                    tracing::warn!("human_telemetry: {e}");
                                    last_error = Some(e);
                                }
                            }
                            last_click_at_ms = Some(ev.ts_ms);
                            sync_state(
                                &app,
                                &state,
                                enabled,
                                hook_guard.is_some(),
                                &current_dir,
                                &current_path,
                                click_seq,
                                action_seq,
                                game_seq,
                                last_click_at_ms,
                                last_error.clone(),
                            ).await;
                        }
                    }
                }
                bot_ev = bot_rx.recv() => {
                    let Ok(response) = bot_ev else { continue; };
                    if !enabled {
                        continue;
                    }
                    let now_mono = win_hook::mono_ms();
                    let now_ts = chrono::Utc::now().timestamp_millis();
                    let snap = state.game_tracker.lock().await.snapshot();
                    if snap.is_some() {
                        pre_action_snapshot = snap.clone();
                    }
                    let brief = bot_brief(&response, now_mono);
                    latest_bot = Some(brief.clone());

                    // If no mjai anchor was recorded within the last 250 ms (e.g.
                    // call-response window after an opponent discard), record a
                    // bot_response anchor too.
                    let need_anchor = latest_anchor
                        .as_ref()
                        .is_none_or(|a| now_mono.saturating_sub(a.mono_ms) > 250);
                    if need_anchor {
                        anchor_seq += 1;
                        latest_anchor = Some(TurnAnchorState {
                            anchor_id: anchor_seq,
                            mono_ms: now_mono,
                        });
                    }
                    let rec = TurnAnchorRecord {
                        record_type: "turn_anchor",
                        anchor_id: latest_anchor.as_ref().map(|a| a.anchor_id).unwrap_or(anchor_seq),
                        trigger_event: "bot_response".to_string(),
                        ts_ms: now_ts,
                        mono_ms: now_mono,
                        game: snap.as_ref().map(|g| game_brief(g, game_seq, kyoku_seq)),
                        bot: Some(brief),
                    };
                    if let Some(s) = sink.as_mut() {
                        let _ = s.write_record(&rec);
                    }
                }
                mjai_ev = mjai_rx.recv() => {
                    let Ok(ev) = mjai_ev else { continue; };
                    if !enabled {
                        continue;
                    }
                    let now_mono = win_hook::mono_ms();
                    let now_ts = chrono::Utc::now().timestamp_millis();

                    match &ev {
                        MjaiEvent::StartGame { id, num_players, .. } => {
                            game_seq += 1;
                            kyoku_seq = 0;
                            latest_anchor = None;
                            latest_bot = None;
                            pre_action_snapshot = None;
                            recent_clicks.clear();
                            let rec = GameBoundaryRecord {
                                record_type: "game_boundary",
                                event: "start_game",
                                game_seq,
                                kyoku_seq,
                                ts_ms: now_ts,
                                mono_ms: now_mono,
                                our_seat: *id,
                                num_players: Some(*num_players),
                                round: None,
                                honba: None,
                            };
                            if let Some(s) = sink.as_mut() {
                                let _ = s.write_record(&rec);
                            }
                            sync_state(
                                &app,
                                &state,
                                enabled,
                                hook_guard.is_some(),
                                &current_dir,
                                &current_path,
                                click_seq,
                                action_seq,
                                game_seq,
                                last_click_at_ms,
                                last_error.clone(),
                            ).await;
                        }
                        MjaiEvent::EndGame => {
                            let rec = GameBoundaryRecord {
                                record_type: "game_boundary",
                                event: "end_game",
                                game_seq,
                                kyoku_seq,
                                ts_ms: now_ts,
                                mono_ms: now_mono,
                                our_seat: pre_action_snapshot.as_ref().and_then(|g| g.our_seat),
                                num_players: pre_action_snapshot.as_ref().map(|g| g.num_players),
                                round: None,
                                honba: None,
                            };
                            if let Some(s) = sink.as_mut() {
                                let _ = s.write_record(&rec);
                            }
                            latest_anchor = None;
                            latest_bot = None;
                            pre_action_snapshot = None;
                        }
                        MjaiEvent::StartKyoku { bakaze, kyoku, honba, .. } => {
                            kyoku_seq += 1;
                            latest_anchor = None;
                            latest_bot = None;
                            pre_action_snapshot = None;
                            let rec = GameBoundaryRecord {
                                record_type: "game_boundary",
                                event: "start_kyoku",
                                game_seq,
                                kyoku_seq,
                                ts_ms: now_ts,
                                mono_ms: now_mono,
                                our_seat: None,
                                num_players: None,
                                round: Some(format!("{}{}局", wind_label(bakaze), kyoku)),
                                honba: Some(*honba),
                            };
                            if let Some(s) = sink.as_mut() {
                                let _ = s.write_record(&rec);
                            }
                        }
                        _ => {
                            let snap_now = state.game_tracker.lock().await.snapshot();
                            let our_seat = snap_now
                                .as_ref()
                                .and_then(|g| g.our_seat)
                                .or_else(|| pre_action_snapshot.as_ref().and_then(|g| g.our_seat));

                            // Detect turn anchors (when it becomes our decision window).
                            let anchor_trigger: Option<&'static str> = match (&ev, our_seat) {
                                (MjaiEvent::Tsumo { actor, .. }, Some(me)) if *actor == me => Some("tsumo"),
                                (MjaiEvent::Dahai { actor, .. }, Some(me)) if *actor != me => Some("other_dahai"),
                                (MjaiEvent::Reach { actor, .. }, Some(me)) if *actor == me => Some("reach_declared"),
                                (MjaiEvent::Chi { actor, .. }, Some(me)) if *actor == me => Some("after_chi"),
                                (MjaiEvent::Pon { actor, .. }, Some(me)) if *actor == me => Some("after_pon"),
                                _ => None,
                            };

                            // Detect actions performed BY our_seat so we can bind them to recent clicks.
                            let our_act: Option<(&'static str, Option<String>, Option<bool>)> = match (&ev, our_seat) {
                                (MjaiEvent::Dahai { actor, pai, tsumogiri }, Some(me)) if *actor == me => {
                                    Some(("dahai", Some(pai.clone()), Some(*tsumogiri)))
                                }
                                (MjaiEvent::Reach { actor, pai }, Some(me)) if *actor == me => {
                                    Some(("reach", pai.clone(), None))
                                }
                                (MjaiEvent::Chi { actor, pai, .. }, Some(me)) if *actor == me => {
                                    Some(("chi", Some(pai.clone()), None))
                                }
                                (MjaiEvent::Pon { actor, pai, .. }, Some(me)) if *actor == me => {
                                    Some(("pon", Some(pai.clone()), None))
                                }
                                (MjaiEvent::Daiminkan { actor, pai, .. }, Some(me)) if *actor == me => {
                                    Some(("daiminkan", Some(pai.clone()), None))
                                }
                                (MjaiEvent::Kakan { actor, pai, .. }, Some(me)) if *actor == me => {
                                    Some(("kakan", Some(pai.clone()), None))
                                }
                                (MjaiEvent::Ankan { actor, consumed }, Some(me)) if *actor == me => {
                                    Some(("ankan", consumed.first().cloned(), None))
                                }
                                (MjaiEvent::Hora { actor, .. }, Some(me)) if *actor == me => {
                                    Some(("hora", None, None))
                                }
                                (MjaiEvent::Kita { actor, pai }, Some(me)) if *actor == me => {
                                    Some(("kita", pai.clone(), None))
                                }
                                _ => None,
                            };

                            if let Some((action_type, pai, tsumogiri)) = our_act {
                                action_seq += 1;
                                // Collect unconsumed left clicks within ACTION_CLICK_WINDOW_MS.
                                let min_click_mono = now_mono.saturating_sub(ACTION_CLICK_WINDOW_MS);
                                let mut recent_ids = Vec::new();
                                let mut matched_idx: Option<usize> = None;
                                for (idx, c) in recent_clicks.iter().enumerate() {
                                    if c.button == "left" && !c.consumed && c.up_mono_ms >= min_click_mono && c.up_mono_ms <= now_mono {
                                        recent_ids.push(c.click_id);
                                        if !c.injected || matched_idx.is_none() {
                                            matched_idx = Some(idx);
                                        }
                                    }
                                }
                                let matched = matched_idx.map(|i| recent_clicks[i].clone());
                                // Mark these clicks consumed so subsequent actions don't double-bind them.
                                for c in recent_clicks.iter_mut() {
                                    if recent_ids.contains(&c.click_id) {
                                        c.consumed = true;
                                    }
                                }

                                let ref_snap = pre_action_snapshot.as_ref().or(snap_now.as_ref());
                                let expected_canvas = if action_type == "dahai" {
                                    pai.as_deref().and_then(|tile| {
                                        let g = ref_snap?;
                                        let seat = g.our_seat?;
                                        let me = g.players.iter().find(|p| p.seat == seat)?;
                                        let first = me.river.is_empty()
                                            && g.oya == seat
                                            && me.tehai.len() == 14
                                            && me.melds.is_empty();
                                        tile_position(&me.tehai, me.drawn_tile.as_deref(), first, tile)
                                    })
                                } else {
                                    None
                                };

                                let (actual_cx, actual_cy) = matched
                                    .as_ref()
                                    .map(|m| (Some(m.canvas_x), Some(m.canvas_y)))
                                    .unwrap_or((None, None));
                                let (off_x, off_y) = match (actual_cx, actual_cy, expected_canvas) {
                                    (Some(ax), Some(ay), Some((ex, ey))) => {
                                        (Some(round4(ax - ex)), Some(round4(ay - ey)))
                                    }
                                    _ => (None, None),
                                };
                                let reaction_time_ms = match (&matched, &latest_anchor) {
                                    (Some(m), Some(a)) => Some(m.down_mono_ms as i64 - a.mono_ms as i64),
                                    _ => None,
                                };
                                let event_after_anchor_ms = latest_anchor
                                    .as_ref()
                                    .map(|a| now_mono as i64 - a.mono_ms as i64);
                                let click_to_event_ms = matched
                                    .as_ref()
                                    .map(|m| now_mono as i64 - m.down_mono_ms as i64);
                                let matched_bot_top = latest_bot.as_ref().map(|b| {
                                    match (action_type, b.top_action.as_deref()) {
                                        ("dahai", Some("discard")) => pai.is_some() && pai == b.top_tile,
                                        ("reach", Some("reach")) => true,
                                        ("chi", Some("chi")) | ("pon", Some("pon")) => true,
                                        ("daiminkan" | "kakan" | "ankan", Some("kan")) => true,
                                        ("hora", Some("tsumo" | "ron")) => true,
                                        _ => false,
                                    }
                                });

                                let rec = OurActionRecord {
                                    record_type: "our_action",
                                    action_id: action_seq,
                                    action_type,
                                    pai,
                                    tsumogiri,
                                    ts_ms: now_ts,
                                    mono_ms: now_mono,
                                    turn_anchor_id: latest_anchor.as_ref().map(|a| a.anchor_id),
                                    reaction_time_ms,
                                    event_after_anchor_ms,
                                    matched_click_id: matched.as_ref().map(|m| m.click_id),
                                    clicks_in_turn: recent_ids.len(),
                                    recent_click_ids: recent_ids,
                                    click_to_event_ms,
                                    click_injected: matched.as_ref().map(|m| m.injected),
                                    actual_canvas_x: actual_cx,
                                    actual_canvas_y: actual_cy,
                                    expected_canvas_x: expected_canvas.map(|(x, _)| round4(x)),
                                    expected_canvas_y: expected_canvas.map(|(_, y)| round4(y)),
                                    click_offset_canvas_x: off_x,
                                    click_offset_canvas_y: off_y,
                                    matched_bot_top,
                                    game: ref_snap.map(|g| game_brief(g, game_seq, kyoku_seq)),
                                    bot: latest_bot.clone(),
                                };
                                if let Some(s) = sink.as_mut() {
                                    let _ = s.write_record(&rec);
                                }
                                sync_state(
                                    &app,
                                    &state,
                                    enabled,
                                    hook_guard.is_some(),
                                    &current_dir,
                                    &current_path,
                                    click_seq,
                                    action_seq,
                                    game_seq,
                                    last_click_at_ms,
                                    last_error.clone(),
                                ).await;
                            }

                            if let Some(trigger) = anchor_trigger {
                                anchor_seq += 1;
                                latest_anchor = Some(TurnAnchorState {
                                    anchor_id: anchor_seq,
                                    mono_ms: now_mono,
                                });
                                let rec = TurnAnchorRecord {
                                    record_type: "turn_anchor",
                                    anchor_id: anchor_seq,
                                    trigger_event: trigger.to_string(),
                                    ts_ms: now_ts,
                                    mono_ms: now_mono,
                                    game: snap_now.as_ref().map(|g| game_brief(g, game_seq, kyoku_seq)),
                                    bot: None,
                                };
                                if let Some(s) = sink.as_mut() {
                                    let _ = s.write_record(&rec);
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auto_discard::screen_point;

    #[test]
    fn screen_to_canvas_inverts_screen_point_across_aspect_ratios() {
        let rects = [
            GameRect { x: 0, y: 0, width: 3840, height: 2160 },
            GameRect { x: 100, y: 40, width: 2560, height: 1080 },
            GameRect { x: 0, y: 0, width: 1200, height: 1000 },
        ];
        let pt = (9.346875, 8.3625);
        for rect in rects {
            let (sx, sy) = screen_point(rect, pt);
            let (cx, cy) = screen_to_canvas(rect, sx, sy);
            assert!((cx - pt.0).abs() < 1e-6, "x mismatch for {rect:?}: {cx} vs {}", pt.0);
            assert!((cy - pt.1).abs() < 1e-6, "y mismatch for {rect:?}: {cy} vs {}", pt.1);
        }
    }

    #[test]
    fn classifies_hand_drawn_and_button_slots_with_offsets() {
        let (region, slot) = classify_canvas_point(2.23125 + 3.0 * TILE_W_CANVAS + 0.1, 8.30, Some(14), true);
        assert_eq!(region, "hand_tile");
        let s = slot.unwrap();
        assert_eq!(s.slot_index, 3);
        assert!(!s.is_drawn_slot);
        assert!((s.dx_canvas - 0.1).abs() < 1e-3);

        let drawn_cx = 2.23125 + 13.0 * TILE_W_CANVAS + 0.246875;
        let (region, slot) = classify_canvas_point(drawn_cx - 0.05, 8.40, Some(14), true);
        assert_eq!(region, "drawn_tile");
        assert!(slot.unwrap().is_drawn_slot);

        let (region, slot) = classify_canvas_point(10.875 + 0.12, 7.0 - 0.05, Some(14), true);
        assert_eq!(region, "action_button");
        assert_eq!(slot.unwrap().slot_index, 0);
    }

    #[test]
    fn summarizes_approach_trajectory_and_dwell() {
        let rect = GameRect { x: 0, y: 0, width: 1920, height: 1080 };
        let mut moves = VecDeque::new();
        moves.push_back((1000, 100, 100));
        moves.push_back((1050, 200, 100));
        moves.push_back((1100, 300, 100));
        moves.push_back((1140, 302, 101));
        moves.push_back((1200, 301, 100));
        let summary = summarize_trajectory(&moves, 1250, 300, 100, rect);
        assert_eq!(summary.move_samples, 5);
        assert!(summary.dwell_before_down_ms >= 150);
        assert!(summary.straightness_ratio.unwrap() > 0.95);
        assert!(summary.peak_speed_px_per_s >= 1900.0);
        assert!(!summary.trajectory.is_empty());
    }

    #[test]
    fn jsonl_sink_appends_valid_json_lines() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("human_telemetry").join("test.jsonl");
        let mut sink = JsonlSink::open(path.clone()).unwrap();
        let rec = GameBoundaryRecord {
            record_type: "game_boundary",
            event: "start_game",
            game_seq: 1,
            kyoku_seq: 0,
            ts_ms: 1700000000000,
            mono_ms: 42,
            our_seat: Some(0),
            num_players: Some(4),
            round: None,
            honba: None,
        };
        sink.write_record(&rec).unwrap();
        let content = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 1);
        let v: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(v["record_type"], "game_boundary");
        assert_eq!(v["event"], "start_game");
    }
}
