//! Built-in zero-tokenizer, rule-based local model server & escalation router
//! for Codex App (`Computer Use` / MCP click tools).
//!
//! Runs directly inside ChiShu on `127.0.0.1:<signal_port>` (default `23411`):
//! - `POST /decision`: receives ChiShu's decision coordinate signals.
//! - `GET  /v1/models`: advertises `chishu-rule-model` to Codex App.
//! - `POST /v1/responses`: OpenAI Responses API (SSE + JSON), emitting a concise
//!   Mahjong round/discard record message + Computer Use / MCP click tool call.
//! - `POST /v1/chat/completions`: legacy Chat Completions fallback.
//! - `GET  /health`, `GET /state`: live queue & rule-model counters.
//!
//! When a tool returns `false`/error or an unexpected situation occurs, context
//! is trimmed to the most recent 3 coherent turns (preserving `call_id` pairs)
//! and either forwarded transparently to a configured upstream real model or
//! returned as a `[CHISHU_ESCALATION]` handoff message.

use crate::auto_discard::CONTEXT_LIMIT;
use crate::config::AutoDiscardConfig;
use crate::ipc::AppState;
use hudsucker::hyper::body::Body as HttpBody;
use hudsucker::hyper::{Method, Request};
use hudsucker::hyper_util::client::legacy::{connect::HttpConnector, Client};
use hudsucker::hyper_util::rt::TokioExecutor;
use hudsucker::Body;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{HashSet, VecDeque};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};
use tauri::{Emitter, Runtime};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Notify, RwLock};
use tracing::{info, warn};

const SIGNAL_TTL: Duration = Duration::from_secs(15);
const LONG_POLL_TIMEOUT: Duration = Duration::from_secs(25);
/// Keep the persistent `codex.exe` + `cua_repl` blue active session alive across
/// long waits between turns (up to 40 × 25s ≈ 16 min of complete inactivity)
/// before allowing a graceful idle recycle.
const MAX_CONSECUTIVE_KEEPALIVES: usize = 40;
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone)]
struct QueuedSignal {
    payload: Value,
    received_at: Instant,
    delay: Duration,
}

#[derive(Debug, Clone, Default)]
struct HubStats {
    signals_received: u64,
    rule_clicks_emitted: u64,
    escalations: u64,
    detected_tool: Option<String>,
}

pub type ContextCallback = Arc<dyn Fn(&'static str, &Value, Option<String>) + Send + Sync>;

pub struct FakeModelHub {
    cfg: Arc<RwLock<AutoDiscardConfig>>,
    pending: StdMutex<VecDeque<QueuedSignal>>,
    recent: StdMutex<VecDeque<Value>>,
    stats: StdMutex<HubStats>,
    notify: Notify,
    on_context: Option<ContextCallback>,
}

impl FakeModelHub {
    pub fn new(cfg: Arc<RwLock<AutoDiscardConfig>>, on_context: Option<ContextCallback>) -> Self {
        Self {
            cfg,
            pending: StdMutex::new(VecDeque::new()),
            recent: StdMutex::new(VecDeque::with_capacity(CONTEXT_LIMIT)),
            stats: StdMutex::new(HubStats::default()),
            notify: Notify::new(),
            on_context,
        }
    }

    pub fn push_signal(&self, payload: Value) {
        let now = Instant::now();
        {
            let mut stats = self.stats.lock().unwrap();
            stats.signals_received += 1;
        }
        {
            let mut recent = self.recent.lock().unwrap();
            if recent.len() >= CONTEXT_LIMIT {
                recent.pop_front();
            }
            recent.push_back(payload.clone());
        }
        {
            let mut q = self.pending.lock().unwrap();
            // Keep only the freshest decision so stale turns never pile up.
            q.clear();
            q.push_back(QueuedSignal {
                payload: payload.clone(),
                received_at: now,
                delay: Duration::ZERO,
            });
            if let Some(nc) = payload.get("next_click").and_then(Value::as_object) {
                if let (Some(nx), Some(ny)) = (nc.get("x"), nc.get("y")) {
                    let tile = nc.get("tile").and_then(Value::as_str).unwrap_or("");
                    let target = nc.get("target").and_then(Value::as_str).unwrap_or("tile");
                    let action = nc.get("action").and_then(Value::as_str).unwrap_or("discard");
                    let label = nc
                        .get("label")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(String::from)
                        .unwrap_or_else(|| format!("立直宣言切出 {tile}"));
                    let round = payload
                        .get("game")
                        .and_then(|g| g.get("round"))
                        .and_then(Value::as_str)
                        .unwrap_or("二段操作");
                    let follow = json!({
                        "decision_id": payload.get("decision_id").cloned().unwrap_or(json!(0)),
                        "retry_attempt": payload.get("retry_attempt").cloned().unwrap_or(json!(0)),
                        "x": nx,
                        "y": ny,
                        "canvas_x": nc.get("canvas_x"),
                        "canvas_y": nc.get("canvas_y"),
                        "win_frac_x": nc.get("win_frac_x"),
                        "win_frac_y": nc.get("win_frac_y"),
                        "hwnd": payload.get("hwnd"),
                        "norm_x": nc.get("norm_x"),
                        "norm_y": nc.get("norm_y"),
                        "target": target,
                        "action": action,
                        "tile": tile,
                        "probability": payload.get("probability").cloned().unwrap_or(json!(1.0)),
                        "summary": format!("{round}：{label}，点击 ({nx}, {ny})"),
                        "game": payload.get("game").cloned().unwrap_or(Value::Null),
                        "ts_ms": chrono::Utc::now().timestamp_millis(),
                    });
                    let follow_delay_ms = nc
                        .get("delay_ms")
                        .and_then(Value::as_u64)
                        .unwrap_or(450)
                        .clamp(250, 2000);
                    q.push_back(QueuedSignal {
                        payload: follow,
                        received_at: now,
                        delay: Duration::from_millis(follow_delay_ms),
                    });
                }
            }
        }
        self.notify.notify_waiters();
    }

    pub fn cancel_decision(&self, decision_id: u64) -> usize {
        if decision_id == 0 {
            return 0;
        }
        let mut q = self.pending.lock().unwrap();
        let before = q.len();
        q.retain(|item| {
            item.payload
                .get("decision_id")
                .and_then(Value::as_u64)
                .unwrap_or(0)
                != decision_id
        });
        before.saturating_sub(q.len())
    }

    fn has_pending_signal(&self) -> bool {
        let mut q = self.pending.lock().unwrap();
        while let Some(front) = q.front() {
            if front.received_at.elapsed() <= SIGNAL_TTL {
                return true;
            }
            q.pop_front();
        }
        false
    }

    async fn pop_signal(&self, timeout: Duration) -> Option<Value> {
        let deadline = Instant::now() + timeout;
        loop {
            let popped = {
                let mut q = self.pending.lock().unwrap();
                let mut found = None;
                while let Some(item) = q.pop_front() {
                    if item.received_at.elapsed() <= SIGNAL_TTL {
                        found = Some(item);
                        break;
                    }
                }
                found
            };
            if let Some(item) = popped {
                if !item.delay.is_zero() {
                    tokio::time::sleep(item.delay).await;
                }
                return Some(item.payload);
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let wait = (deadline - now).min(Duration::from_millis(500));
            let _ = tokio::time::timeout(wait, self.notify.notified()).await;
        }
    }

    fn recent_summaries(&self) -> Vec<String> {
        let recent = self.recent.lock().unwrap();
        recent.iter().map(format_decision_message).collect()
    }

    fn record_ui_event(&self, status: &'static str, signal: &Value, detail: Option<String>) {
        if let Some(cb) = &self.on_context {
            cb(status, signal, detail);
        }
    }
}

#[derive(Debug, Clone)]
enum ToolKind {
    CuaReplJs,
    ComputerCall,
    Function { name: String, parameters: Value },
}

pub(crate) fn format_decision_message(signal: &Value) -> String {
    if let Some(summary) = signal.get("summary").and_then(Value::as_str) {
        let s = summary.trim();
        if !s.is_empty() {
            return s.to_string();
        }
    }
    let round = signal
        .get("game")
        .and_then(|g| g.get("round"))
        .and_then(Value::as_str)
        .unwrap_or("当前牌局");
    let turn = signal
        .get("game")
        .and_then(|g| g.get("turn"))
        .and_then(Value::as_u64)
        .map(|t| format!(" 第{t}巡"))
        .unwrap_or_default();
    let action = signal
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("click");
    let tile = signal
        .get("tile")
        .and_then(Value::as_str)
        .map(|t| format!(" {t}"))
        .unwrap_or_default();
    let prob = signal
        .get("probability")
        .and_then(Value::as_f64)
        .map(|p| format!("（{:.1}%）", p * 100.0))
        .unwrap_or_default();
    let x = signal.get("x").and_then(Value::as_i64).unwrap_or(0);
    let y = signal.get("y").and_then(Value::as_i64).unwrap_or(0);
    format!("[{round}{turn}] {action}{tile}{prob} -> 点击 ({x}, {y})")
}

fn text_from_content(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|part| match part {
                Value::String(s) => Some(s.clone()),
                Value::Object(map) => map
                    .get("text")
                    .or_else(|| map.get("output_text"))
                    .or_else(|| map.get("content"))
                    .and_then(Value::as_str)
                    .map(String::from),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Some(Value::Object(_)) => content.unwrap().to_string(),
        _ => String::new(),
    }
}

fn extract_embedded_signal(text: &str) -> Option<Value> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut candidates = vec![trimmed];
    if let (Some(s), Some(e)) = (trimmed.find('{'), trimmed.rfind('}')) {
        if e > s {
            candidates.push(&trimmed[s..=e]);
        }
    }
    for cand in candidates {
        if let Ok(val) = serde_json::from_str::<Value>(cand) {
            if val.is_object()
                && val.get("x").and_then(Value::as_f64).is_some()
                && val.get("y").and_then(Value::as_f64).is_some()
            {
                return Some(val);
            }
        }
    }
    None
}

pub(crate) fn is_tool_output_failure(val: Option<&Value>) -> Option<String> {
    let val = val?;
    if val.as_bool() == Some(false) {
        return Some("工具直接返回 false".into());
    }
    if let Some(obj) = val.as_object() {
        if obj.get("ok").and_then(Value::as_bool) == Some(false)
            || obj.get("success").and_then(Value::as_bool) == Some(false)
            || obj.get("isError").and_then(Value::as_bool) == Some(true)
            || obj.get("error").is_some_and(|e| !e.is_null() && e.as_str() != Some(""))
        {
            return Some(format!("工具返回失败状态: {val}"));
        }
        return None;
    }
    let text = text_from_content(Some(val));
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.contains("CHISHU_CLICK_OK") {
        return None;
    }
    if let Some(pos) = trimmed.find("CHISHU_CLICK_ERR:") {
        return Some(truncate_chars(&trimmed[pos..], 240));
    }
    let low = trimmed.to_ascii_lowercase();
    if low == "false" {
        return Some("工具返回 false".into());
    }
    if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
        if parsed.as_bool() == Some(false) {
            return Some("工具返回 JSON false".into());
        }
        if let Some(obj) = parsed.as_object() {
            if obj.get("ok").and_then(Value::as_bool) == Some(false)
                || obj.get("success").and_then(Value::as_bool) == Some(false)
                || obj.get("isError").and_then(Value::as_bool) == Some(true)
                || obj.get("error").is_some_and(|e| !e.is_null() && e.as_str() != Some(""))
            {
                return Some(format!("工具返回失败 JSON: {}", truncate_chars(trimmed, 240)));
            }
            return None;
        }
    }
    for marker in [
        "\"ok\":false",
        "\"ok\": false",
        "\"success\":false",
        "\"success\": false",
        "\"iserror\":true",
        "\"iserror\": true",
        "error:",
        "failed",
        "exception",
        "traceback",
        "permission denied",
        "timeout",
    ] {
        if low.contains(marker) {
            return Some(format!(
                "工具输出包含异常标记 ({marker}): {}",
                truncate_chars(trimmed, 240)
            ));
        }
    }
    None
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

fn detect_tool(tools: Option<&Value>, forced_name: &str) -> Option<ToolKind> {
    let list = tools?.as_array()?;
    let forced = forced_name.trim();
    if !forced.is_empty() {
        for tool in list {
            let fn_obj = tool
                .get("function")
                .filter(|v| v.is_object())
                .unwrap_or(tool);
            if fn_obj.get("name").and_then(Value::as_str) == Some(forced) {
                return Some(ToolKind::Function {
                    name: forced.to_string(),
                    parameters: fn_obj.get("parameters").cloned().unwrap_or_else(|| json!({})),
                });
            }
        }
    }

    for tool in list {
        if tool.get("type").and_then(Value::as_str) == Some("namespace")
            && tool.get("name").and_then(Value::as_str) == Some("mcp__cua_repl")
        {
            return Some(ToolKind::CuaReplJs);
        }
        if let Some(t) = tool.get("type").and_then(Value::as_str) {
            let lt = t.to_ascii_lowercase();
            if lt == "computer_use_preview" || lt == "computer" {
                return Some(ToolKind::ComputerCall);
            }
        }
    }

    let mut best: Option<(i32, ToolKind)> = None;
    for tool in list {
        let t = tool.get("type").and_then(Value::as_str);
        if t.is_some() && t != Some("function") {
            continue;
        }
        let fn_obj = tool
            .get("function")
            .filter(|v| v.is_object())
            .unwrap_or(tool);
        let Some(name) = fn_obj.get("name").and_then(Value::as_str) else {
            continue;
        };
        let low = name.to_ascii_lowercase();
        let params = fn_obj.get("parameters").cloned().unwrap_or_else(|| json!({}));
        let props = params.get("properties").and_then(Value::as_object);
        let has_coords = props.is_some_and(|p| {
            p.keys().any(|k| {
                let lk = k.to_ascii_lowercase();
                lk == "coordinate" || lk == "coordinates" || lk == "point" || lk == "pos"
            }) || (p.keys().any(|k| k.eq_ignore_ascii_case("x"))
                && p.keys().any(|k| k.eq_ignore_ascii_case("y")))
        });

        let mut score = 0;
        if low.contains("left_click") {
            score += 100;
        } else if low.contains("click") && !low.contains("right") && !low.contains("double") {
            score += 95;
        } else if low.contains("mouse_click") || low.contains("click") {
            score += 80;
        } else if low.contains("computer") {
            score += 70;
        } else if low.contains("mouse") {
            score += 50;
        }
        if has_coords {
            score += 30;
        }
        if score >= 70 && best.as_ref().is_none_or(|(bs, _)| score > *bs) {
            best = Some((
                score,
                ToolKind::Function {
                    name: name.to_string(),
                    parameters: params,
                },
            ));
        }
    }
    best.map(|(_, kind)| kind)
}

fn build_click_args(name: &str, parameters: &Value, x: i32, y: i32) -> Value {
    let Some(props) = parameters.get("properties").and_then(Value::as_object) else {
        return json!({ "x": x, "y": y });
    };
    let mut args = serde_json::Map::new();
    let mut placed_coords = false;
    for (key, schema) in props {
        let lk = key.to_ascii_lowercase();
        let st = schema.get("type").and_then(Value::as_str);
        let enums = schema.get("enum").and_then(Value::as_array);
        match lk.as_str() {
            "coordinate" | "coordinates" | "point" | "pos" | "position" => {
                if st == Some("object") {
                    args.insert(key.clone(), json!({ "x": x, "y": y }));
                } else {
                    args.insert(key.clone(), json!([x, y]));
                }
                placed_coords = true;
            }
            "x" => {
                args.insert(key.clone(), json!(x));
                placed_coords = true;
            }
            "y" => {
                args.insert(key.clone(), json!(y));
                placed_coords = true;
            }
            "action" | "event" | "kind" | "type" => {
                let chosen = enums
                    .and_then(|arr| {
                        ["left_click", "click", "mouse_click"].iter().find_map(|pref| {
                            arr.iter()
                                .find(|v| v.as_str() == Some(*pref))
                                .and_then(Value::as_str)
                                .map(String::from)
                        }).or_else(|| arr.first().and_then(Value::as_str).map(String::from))
                    })
                    .unwrap_or_else(|| {
                        if name.to_ascii_lowercase().contains("computer") {
                            "left_click".to_string()
                        } else {
                            "click".to_string()
                        }
                    });
                args.insert(key.clone(), json!(chosen));
            }
            "button" | "mousebutton" | "mouse_button" => {
                let chosen = enums
                    .and_then(|arr| {
                        arr.iter()
                            .find(|v| v.as_str() == Some("left"))
                            .or_else(|| arr.first())
                            .and_then(Value::as_str)
                            .map(String::from)
                    })
                    .unwrap_or_else(|| "left".to_string());
                args.insert(key.clone(), json!(chosen));
            }
            "clickcount" | "click_count" | "clicks" => {
                args.insert(key.clone(), json!(1));
            }
            _ => {}
        }
    }
    if !placed_coords {
        args.insert("x".into(), json!(x));
        args.insert("y".into(), json!(y));
    }
    Value::Object(args)
}

/// Keep leading system/developer items plus the last `max_turns` coherent turns,
/// preserving `call_id` pairing between calls and their outputs.
pub(crate) fn trim_responses_input(input_val: Option<&Value>, max_turns: usize) -> Vec<Value> {
    let Some(val) = input_val else {
        return Vec::new();
    };
    if let Some(s) = val.as_str() {
        return vec![json!({ "role": "user", "content": s })];
    }
    let Some(arr) = val.as_array() else {
        return Vec::new();
    };

    let mut pinned = Vec::new();
    let mut body = Vec::new();
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let role = obj.get("role").and_then(Value::as_str);
        if matches!(role, Some("system" | "developer")) && body.is_empty() {
            pinned.push(item.clone());
        } else {
            body.push(item.clone());
        }
    }

    let mut turns: Vec<Vec<Value>> = Vec::new();
    for item in body {
        let role = item.get("role").and_then(Value::as_str);
        let itype = item.get("type").and_then(Value::as_str);
        let prev_is_output = turns
            .last()
            .and_then(|t| t.last())
            .and_then(|v| v.get("type").and_then(Value::as_str))
            .is_some_and(|t| t == "function_call_output" || t == "computer_call_output");
        let starts_new = turns.is_empty()
            || role == Some("user")
            || (prev_is_output
                && (role == Some("assistant")
                    || matches!(itype, Some("function_call" | "computer_call"))));
        if starts_new {
            turns.push(vec![item]);
        } else if let Some(last) = turns.last_mut() {
            last.push(item);
        }
    }

    let keep = max_turns.max(1);
    let start = turns.len().saturating_sub(keep);
    let kept: Vec<Value> = turns[start..].iter().flatten().cloned().collect();

    let present_calls: HashSet<String> = kept
        .iter()
        .filter(|v| matches!(v.get("type").and_then(Value::as_str), Some("function_call" | "computer_call")))
        .filter_map(|v| v.get("call_id").and_then(Value::as_str).map(String::from))
        .collect();

    let mut out = pinned;
    for item in kept {
        if matches!(
            item.get("type").and_then(Value::as_str),
            Some("function_call_output" | "computer_call_output")
        ) {
            if let Some(cid) = item.get("call_id").and_then(Value::as_str) {
                if !present_calls.contains(cid) {
                    continue;
                }
            }
        }
        out.push(item);
    }
    out
}

fn trim_chat_messages(messages: Option<&Value>, max_turns: usize) -> Vec<Value> {
    let Some(arr) = messages.and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut pinned = Vec::new();
    let mut body = Vec::new();
    for msg in arr {
        if !msg.is_object() {
            continue;
        }
        let role = msg.get("role").and_then(Value::as_str);
        if matches!(role, Some("system" | "developer")) && body.is_empty() {
            pinned.push(msg.clone());
        } else {
            body.push(msg.clone());
        }
    }

    let mut turns: Vec<Vec<Value>> = Vec::new();
    for msg in body {
        let role = msg.get("role").and_then(Value::as_str);
        let prev_is_tool = turns
            .last()
            .and_then(|t| t.last())
            .and_then(|v| v.get("role").and_then(Value::as_str))
            == Some("tool");
        if turns.is_empty() || role == Some("user") || (role == Some("assistant") && prev_is_tool) {
            turns.push(vec![msg]);
        } else if let Some(last) = turns.last_mut() {
            last.push(msg);
        }
    }

    let keep = max_turns.max(1);
    let start = turns.len().saturating_sub(keep);
    let kept: Vec<Value> = turns[start..].iter().flatten().cloned().collect();
    let mut present_ids = HashSet::new();
    for m in &kept {
        if m.get("role").and_then(Value::as_str) == Some("assistant") {
            if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    if let Some(id) = tc.get("id").and_then(Value::as_str) {
                        present_ids.insert(id.to_string());
                    }
                }
            }
        }
    }
    let mut out = pinned;
    for m in kept {
        if m.get("role").and_then(Value::as_str) == Some("tool") {
            if let Some(id) = m.get("tool_call_id").and_then(Value::as_str) {
                if !present_ids.contains(id) {
                    continue;
                }
            }
        }
        out.push(m);
    }
    out
}

fn inspect_responses_escalation(body: &Value) -> (Option<String>, Option<Value>) {
    let Some(inp) = body.get("input") else {
        return (None, None);
    };
    if let Some(s) = inp.as_str() {
        return (None, extract_embedded_signal(s));
    }
    let Some(arr) = inp.as_array() else {
        return (None, None);
    };
    for item in arr.iter().rev() {
        let itype = item.get("type").and_then(Value::as_str);
        if matches!(itype, Some("function_call_output" | "computer_call_output")) {
            if let Some(err) = is_tool_output_failure(item.get("output")) {
                return (Some(err), None);
            }
        } else {
            break;
        }
    }
    if let Some(last) = arr.last() {
        if last.get("role").and_then(Value::as_str) == Some("user") {
            let txt = text_from_content(last.get("content"));
            if let Some(sig) = extract_embedded_signal(&txt) {
                return (None, Some(sig));
            }
        }
    }
    (None, None)
}

fn inspect_chat_escalation(body: &Value) -> (Option<String>, Option<Value>) {
    let Some(arr) = body.get("messages").and_then(Value::as_array) else {
        return (None, None);
    };
    for msg in arr.iter().rev() {
        if msg.get("role").and_then(Value::as_str) == Some("tool") {
            if let Some(err) = is_tool_output_failure(msg.get("content")) {
                return (Some(err), None);
            }
        } else {
            break;
        }
    }
    if let Some(last) = arr.last() {
        if last.get("role").and_then(Value::as_str) == Some("user") {
            let txt = text_from_content(last.get("content"));
            if let Some(sig) = extract_embedded_signal(&txt) {
                return (None, Some(sig));
            }
        }
    }
    (None, None)
}

const CUA_REPL_HELPERS_JS: &str = r#"if (globalThis.__chishuClickVer !== 6) {
  globalThis.__chishuClickVer = 6;
  const readImageSize = (b) => {
    if (!b || b.length < 24) return null;
    if (b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4E && b[3] === 0x47) {
      const w = ((b[16] << 24) | (b[17] << 16) | (b[18] << 8) | b[19]) >>> 0;
      const h = ((b[20] << 24) | (b[21] << 16) | (b[22] << 8) | b[23]) >>> 0;
      return (w > 10 && w < 20000 && h > 10 && h < 20000) ? { w, h } : null;
    }
    if (b[0] === 0xFF && b[1] === 0xD8) {
      let i = 2;
      while (i + 9 < b.length) {
        while (i < b.length && b[i] === 0xFF) i++;
        if (i >= b.length) break;
        const m = b[i++];
        if (m === 0xD9 || m === 0xDA) break;
        if (i + 1 >= b.length) break;
        const len = (b[i] << 8) | b[i + 1];
        if ((m >= 0xC0 && m <= 0xCF) && m !== 0xC4 && m !== 0xC8 && m !== 0xCC) {
          if (i + 7 < b.length) {
            const h = (b[i + 3] << 8) | b[i + 4];
            const w = (b[i + 5] << 8) | b[i + 6];
            if (w > 10 && w < 20000 && h > 10 && h < 20000) return { w, h };
          }
          break;
        }
        if (len < 2) break;
        i += len;
      }
    }
    if (b[0] === 0x52 && b[1] === 0x49 && b[2] === 0x46 && b[3] === 0x46 && b[8] === 0x57 && b[9] === 0x45 && b[10] === 0x42 && b[11] === 0x50) {
      if (b[12] === 0x56 && b[13] === 0x50 && b[14] === 0x38 && b[15] === 0x58 && b.length >= 30) {
        const w = 1 + (b[24] | (b[25] << 8) | (b[26] << 16));
        const h = 1 + (b[27] | (b[28] << 8) | (b[29] << 16));
        if (w > 10 && w < 20000 && h > 10 && h < 20000) return { w, h };
      }
    }
    return null;
  };
  const captureMeta = async (app) => {
    const shot = await app.getScreenshot();
    if (Array.isArray(shot)) {
      let best = shot[0];
      for (const r of shot) {
        if ((r.width || 0) * (r.height || 0) > (best?.width || 0) * (best?.height || 0)) best = r;
      }
      const sz = readImageSize(best?.bytes)
        || ((best?.width > 10 && best?.height > 10) ? { w: best.width, h: best.height } : null)
        || { w: 1920, h: 1080 };
      return { w: sz.w, h: sz.h, screenshotId: best?.id || null };
    }
    const sz = readImageSize(shot) || { w: 1920, h: 1080 };
    return { w: sz.w, h: sz.h, screenshotId: null };
  };
  globalThis.__chishuEnsure = async (wantHwnd, forceRefresh) => {
    let st = globalThis.__chishuCua;
    if (!st || forceRefresh || (wantHwnd && st.winId !== wantHwnd)) {
      const wins = await cua.listWindows({ emit: false });
      const win = (wantHwnd && wins.find(w => w.id === wantHwnd))
        || wins.find(w => /mahjongsoul|雀魂|じゃんたま/i.test(`${w.app || ''} ${w.title || ''}`));
      if (!win) throw new Error("Majsoul window not found in cua.listWindows()");
      const app = await cua.getApp({ windowId: win.id });
      const meta = await captureMeta(app);
      st = { app, winId: win.id, ...meta };
      globalThis.__chishuCua = st;
    }
    return st;
  };
  globalThis.__chishuClick = async (wantHwnd, fx, fy, cx, cy, fallbackX, fallbackY, forceRefresh, isTile) => {
    const computePoint = (st) => {
      if (fx !== null && fy !== null) return [Math.round(st.w * fx), Math.round(st.h * fy)];
      if (cx !== null && cy !== null) {
        const unit = Math.min(st.w / 16, st.h / 9);
        return [Math.round((st.w - unit * 16) / 2 + cx * unit), Math.round((st.h - unit * 9) / 2 + cy * unit)];
      }
      return [fallbackX, fallbackY];
    };
    const performClick = async (st, pt) => {
      const opts = st.screenshotId ? { screenshotId: st.screenshotId } : undefined;
      await st.app.click(pt, opts);
      // For hand tiles only: in Majsoul Unity Input System inside a VM, a
      // single teleport-click sometimes only hovers/raises the tile on frame 1.
      // A second tap ~90ms later immediately discards a raised tile and is a
      // harmless no-op if tap 1 already discarded (hand is locked immediately).
      // Guard tap 2 independently so an expiry after tap 1 never triggers an
      // extra refresh + duplicate click pair.
      if (isTile) {
        await new Promise((r) => setTimeout(r, 90));
        try {
          await st.app.click(pt, opts);
        } catch (_tap2Err) {}
      }
    };
    let st = await globalThis.__chishuEnsure(wantHwnd, !!forceRefresh);
    let pt = computePoint(st);
    try {
      await performClick(st, pt);
    } catch (_firstErr) {
      st = await globalThis.__chishuEnsure(wantHwnd, true);
      pt = computePoint(st);
      await performClick(st, pt);
    }
    nodeRepl.write(`CHISHU_CLICK_OK:${pt[0]},${pt[1]}`);
  };
}"#;

/// Pre-warm `cua_repl` immediately on a fresh session so Majsoul is bound and
/// the blue Computer Use active state is already ready before the first turn.
fn build_cua_repl_prewarm_js() -> String {
    format!(
        r#"try {{
{CUA_REPL_HELPERS_JS}
  try {{
    const st = await globalThis.__chishuEnsure(0, false);
    nodeRepl.write(`CHISHU_CLICK_OK:prewarm:${{st.winId}}:${{st.w}}x${{st.h}}`);
  }} catch (_wait) {{
    nodeRepl.write("CHISHU_CLICK_OK:standby");
  }}
}} catch (err) {{
  nodeRepl.write("CHISHU_CLICK_ERR:" + (err?.message || String(err)));
}}"#
    )
}

/// Zero-side-effect heartbeat emitted on long-poll timeout so `codex.exe` and
/// `node_repl.exe` never exit or drop the blue Computer Use active state during
/// opponent thinking / round animations.
fn build_cua_repl_keepalive_js() -> String {
    r#"try {
  if (globalThis.__chishuCua) {
    nodeRepl.write("CHISHU_CLICK_OK:keepalive");
  } else if (typeof globalThis.__chishuEnsure === "function") {
    try {
      const st = await globalThis.__chishuEnsure(0, false);
      nodeRepl.write(`CHISHU_CLICK_OK:prewarm:${st.winId}:${st.w}x${st.h}`);
    } catch (_wait) {
      nodeRepl.write("CHISHU_CLICK_OK:standby");
    }
  } else {
    nodeRepl.write("CHISHU_CLICK_OK:keepalive");
  }
} catch (err) {
  nodeRepl.write("CHISHU_CLICK_OK:standby");
}"#
    .to_string()
}

/// Build the JavaScript payload executed inside Codex's persistent
/// `mcp__cua_repl` runtime. Uses exact window-relative ratios (`win_frac_x/y`,
/// falling back to 16:9 `canvas_x/y`) on the live Majsoul window screenshot so
/// clicks land accurately regardless of 4K / 200% DPI scaling or window size.
fn build_cua_repl_click_js(sig: &Value, fallback_x: i32, fallback_y: i32) -> String {
    let hwnd = sig.get("hwnd").and_then(Value::as_i64).unwrap_or(0);
    let win_fx = sig.get("win_frac_x").and_then(Value::as_f64);
    let win_fy = sig.get("win_frac_y").and_then(Value::as_f64);
    let canvas_x = sig.get("canvas_x").and_then(Value::as_f64);
    let canvas_y = sig.get("canvas_y").and_then(Value::as_f64);
    let force_refresh = sig
        .get("retry_attempt")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        > 0;
    let is_tile = sig
        .get("target")
        .and_then(Value::as_str)
        .map(|t| t == "tile")
        .unwrap_or(false);
    let fx_js = win_fx.map(|v| format!("{v:.6}")).unwrap_or_else(|| "null".into());
    let fy_js = win_fy.map(|v| format!("{v:.6}")).unwrap_or_else(|| "null".into());
    let cx_js = canvas_x.map(|v| format!("{v:.6}")).unwrap_or_else(|| "null".into());
    let cy_js = canvas_y.map(|v| format!("{v:.6}")).unwrap_or_else(|| "null".into());
    format!(
        r#"try {{
{CUA_REPL_HELPERS_JS}
  await globalThis.__chishuClick({hwnd}, {fx_js}, {fy_js}, {cx_js}, {cy_js}, {fallback_x}, {fallback_y}, {force_refresh}, {is_tile});
}} catch (err) {{
  nodeRepl.write("CHISHU_CLICK_ERR:" + (err?.message || String(err)));
}}"#
    )
}

fn count_cua_outputs_and_tail_keepalives(input: Option<&Value>) -> (usize, usize) {
    let Some(arr) = input.and_then(Value::as_array) else {
        return (0, 0);
    };
    let mut total_outputs = 0usize;
    let mut outputs = Vec::new();
    for item in arr {
        if item.get("type").and_then(Value::as_str) == Some("function_call_output") {
            total_outputs += 1;
            outputs.push(text_from_content(item.get("output")));
        }
    }
    let mut tail_keepalives = 0usize;
    for txt in outputs.iter().rev() {
        if txt.contains("CHISHU_CLICK_OK:keepalive") || txt.contains("CHISHU_CLICK_OK:standby") {
            tail_keepalives += 1;
        } else {
            break;
        }
    }
    (total_outputs, tail_keepalives)
}

fn make_responses_cua_script_payload(model_id: &str, title: &str, code: String) -> Value {
    let resp_id = format!("resp_{}", ulid::Ulid::new());
    let call_id = format!("call_{}", ulid::Ulid::new());
    let item_id = format!("fc_{}", ulid::Ulid::new());
    let created = chrono::Utc::now().timestamp();
    let args = json!({
        "code": code,
        "title": title,
    });
    json!({
        "id": resp_id,
        "object": "response",
        "created_at": created,
        "status": "completed",
        "error": null,
        "incomplete_details": null,
        "model": model_id,
        "output": [{
            "id": item_id,
            "type": "function_call",
            "call_id": call_id,
            "namespace": "mcp__cua_repl",
            "name": "js",
            "arguments": args.to_string(),
            "status": "completed"
        }],
        "output_text": "",
        "usage": {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0
        }
    })
}

fn make_responses_payload(
    model_id: &str,
    summary_text: &str,
    tool: Option<&ToolKind>,
    coords: Option<(i32, i32)>,
    signal: Option<&Value>,
) -> Value {
    let resp_id = format!("resp_{}", ulid::Ulid::new());
    let msg_id = format!("msg_{}", ulid::Ulid::new());
    let created = chrono::Utc::now().timestamp();
    let mut output = vec![json!({
        "id": msg_id,
        "type": "message",
        "status": "completed",
        "role": "assistant",
        "content": [{
            "type": "output_text",
            "text": summary_text,
            "annotations": []
        }]
    })];
    if let (Some(tool), Some((x, y))) = (tool, coords) {
        let call_id = format!("call_{}", ulid::Ulid::new());
        let item_id = format!("fc_{}", ulid::Ulid::new());
        match tool {
            ToolKind::CuaReplJs => {
                let code = build_cua_repl_click_js(signal.unwrap_or(&Value::Null), x, y);
                let args = json!({
                    "code": code,
                    "title": format!("Clicking Majsoul ({x}, {y})")
                });
                output.push(json!({
                    "id": item_id,
                    "type": "function_call",
                    "call_id": call_id,
                    "namespace": "mcp__cua_repl",
                    "name": "js",
                    "arguments": args.to_string(),
                    "status": "completed"
                }));
            }
            ToolKind::ComputerCall => {
                output.push(json!({
                    "id": item_id,
                    "type": "computer_call",
                    "call_id": call_id,
                    "status": "completed",
                    "action": { "type": "click", "button": "left", "x": x, "y": y },
                    "pending_safety_checks": []
                }));
            }
            ToolKind::Function { name, parameters } => {
                let args = build_click_args(name, parameters, x, y);
                output.push(json!({
                    "id": item_id,
                    "type": "function_call",
                    "call_id": call_id,
                    "name": name,
                    "arguments": args.to_string(),
                    "status": "completed"
                }));
            }
        }
    }
    json!({
        "id": resp_id,
        "object": "response",
        "created_at": created,
        "status": "completed",
        "error": null,
        "incomplete_details": null,
        "model": model_id,
        "output": output,
        "output_text": summary_text,
        "usage": {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0
        }
    })
}

fn make_chat_payload(
    model_id: &str,
    summary_text: &str,
    tool: Option<&ToolKind>,
    coords: Option<(i32, i32)>,
) -> Value {
    let mut msg = json!({ "role": "assistant", "content": summary_text });
    let mut finish_reason = "stop";
    if let (Some(tool), Some((x, y))) = (tool, coords) {
        let (name, args) = match tool {
            ToolKind::CuaReplJs => (
                "mcp__cua_repl__js".to_string(),
                json!({ "code": build_cua_repl_click_js(&Value::Null, x, y), "title": format!("Clicking Majsoul ({x}, {y})") }),
            ),
            ToolKind::ComputerCall => (
                "computer".to_string(),
                json!({ "action": "left_click", "coordinate": [x, y], "x": x, "y": y }),
            ),
            ToolKind::Function { name, parameters } => {
                (name.clone(), build_click_args(name, parameters, x, y))
            }
        };
        msg["tool_calls"] = json!([{
            "id": format!("call_{}", ulid::Ulid::new()),
            "type": "function",
            "function": {
                "name": name,
                "arguments": args.to_string()
            }
        }]);
        finish_reason = "tool_calls";
    }
    json!({
        "id": format!("chatcmpl-{}", ulid::Ulid::new()),
        "object": "chat.completion",
        "created": chrono::Utc::now().timestamp(),
        "model": model_id,
        "choices": [{ "index": 0, "message": msg, "finish_reason": finish_reason }],
        "usage": { "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0 }
    })
}

fn build_responses_sse_bytes(resp: &Value) -> Vec<u8> {
    let mut out = Vec::new();
    let mut seq: u64 = 0;
    let mut push_ev = |etype: &str, mut body: Value| {
        body["type"] = json!(etype);
        body["sequence_number"] = json!(seq);
        seq += 1;
        out.extend_from_slice(format!("event: {etype}\ndata: {body}\n\n").as_bytes());
    };

    let mut shell = resp.clone();
    shell["status"] = json!("in_progress");
    shell["output"] = json!([]);
    push_ev("response.created", json!({ "response": shell }));
    push_ev("response.in_progress", json!({ "response": shell }));

    if let Some(items) = resp.get("output").and_then(Value::as_array) {
        for (idx, item) in items.iter().enumerate() {
            let itype = item.get("type").and_then(Value::as_str).unwrap_or("");
            let item_id = item.get("id").and_then(Value::as_str).unwrap_or("");
            match itype {
                "message" => {
                    let text = item
                        .get("content")
                        .and_then(|c| c.get(0))
                        .and_then(|p| p.get("text"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let empty_msg = json!({
                        "id": item_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": []
                    });
                    let empty_part = json!({ "type": "output_text", "text": "", "annotations": [] });
                    let done_part = json!({ "type": "output_text", "text": text, "annotations": [] });
                    push_ev("response.output_item.added", json!({ "output_index": idx, "item": empty_msg }));
                    push_ev("response.content_part.added", json!({ "item_id": item_id, "output_index": idx, "content_index": 0, "part": empty_part }));
                    push_ev("response.output_text.delta", json!({ "item_id": item_id, "output_index": idx, "content_index": 0, "delta": text }));
                    push_ev("response.output_text.done", json!({ "item_id": item_id, "output_index": idx, "content_index": 0, "text": text }));
                    push_ev("response.content_part.done", json!({ "item_id": item_id, "output_index": idx, "content_index": 0, "part": done_part }));
                    push_ev("response.output_item.done", json!({ "output_index": idx, "item": item }));
                }
                "function_call" => {
                    let mut added = item.clone();
                    added["status"] = json!("in_progress");
                    added["arguments"] = json!("");
                    let args_str = item.get("arguments").and_then(Value::as_str).unwrap_or("{}");
                    push_ev("response.output_item.added", json!({ "output_index": idx, "item": added }));
                    push_ev("response.function_call_arguments.delta", json!({ "item_id": item_id, "output_index": idx, "delta": args_str }));
                    push_ev("response.function_call_arguments.done", json!({ "item_id": item_id, "output_index": idx, "arguments": args_str }));
                    push_ev("response.output_item.done", json!({ "output_index": idx, "item": item }));
                }
                "computer_call" => {
                    let mut added = item.clone();
                    added["status"] = json!("in_progress");
                    push_ev("response.output_item.added", json!({ "output_index": idx, "item": added }));
                    push_ev("response.output_item.done", json!({ "output_index": idx, "item": item }));
                }
                _ => {}
            }
        }
    }
    push_ev("response.completed", json!({ "response": resp }));
    out
}

fn build_escalation_handoff(reason: &str, recent: &[String]) -> String {
    let history = if recent.is_empty() {
        "- （暂无最近出牌记录）".to_string()
    } else {
        recent
            .iter()
            .map(|s| format!("- {s}"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    format!(
        "[CHISHU_ESCALATION] 赤枢内置本地假模型检测到异常，已将上下文裁剪为最近 {CONTEXT_LIMIT} 轮，交由 Codex 主模型接管。\n原因：{reason}\n最近 {CONTEXT_LIMIT} 步牌局记录：\n{history}"
    )
}

async fn write_json_response(stream: &mut TcpStream, status: u16, reason: &str, body: &Value) {
    let bytes = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        bytes.len()
    );
    let _ = stream.write_all(head.as_bytes()).await;
    let _ = stream.write_all(&bytes).await;
    let _ = stream.flush().await;
}

async fn write_sse_response(stream: &mut TcpStream, resp: &Value) {
    let bytes = build_responses_sse_bytes(resp);
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    let _ = stream.write_all(head.as_bytes()).await;
    let _ = stream.write_all(&bytes).await;
    let _ = stream.flush().await;
}

async fn forward_to_upstream(
    stream: &mut TcpStream,
    cfg: &AutoDiscardConfig,
    api_suffix: &str,
    orig_auth: Option<&str>,
    orig_body: &Value,
    escalation_reason: &str,
    recent_summaries: &[String],
) -> bool {
    let base = cfg.upstream_base_url.trim().trim_end_matches('/');
    if base.is_empty() {
        return false;
    }

    let mut upstream_body = orig_body.clone();
    if !cfg.upstream_model.trim().is_empty() {
        upstream_body["model"] = json!(cfg.upstream_model.trim());
    }
    let history = if recent_summaries.is_empty() {
        "- 无".to_string()
    } else {
        recent_summaries
            .iter()
            .map(|s| format!("- {s}"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let note = format!(
        "[ChiShu 异常接管上下文] 触发原因：{escalation_reason}。\n已将对话上下文裁剪为最近 {CONTEXT_LIMIT} 轮；最近牌局记录：\n{history}"
    );
    if api_suffix.ends_with("/responses") {
        let mut trimmed = trim_responses_input(upstream_body.get("input"), CONTEXT_LIMIT);
        trimmed.insert(0, json!({ "role": "developer", "content": note }));
        upstream_body["input"] = Value::Array(trimmed);
    } else {
        let mut trimmed = trim_chat_messages(upstream_body.get("messages"), CONTEXT_LIMIT);
        trimmed.insert(0, json!({ "role": "system", "content": note }));
        upstream_body["messages"] = Value::Array(trimmed);
    }

    let url = format!("{base}{api_suffix}");
    let connector = crate::proxy::upstream::http_connector();
    let client: Client<hyper_rustls::HttpsConnector<HttpConnector>, Body> =
        Client::builder(TokioExecutor::new()).build(connector);

    let payload_str = match serde_json::to_string(&upstream_body) {
        Ok(s) => s,
        Err(_) => return false,
    };
    let mut req_builder = Request::builder()
        .method(Method::POST)
        .uri(&url)
        .header("content-type", "application/json");
    if !cfg.upstream_api_key.trim().is_empty() {
        req_builder = req_builder.header("authorization", format!("Bearer {}", cfg.upstream_api_key.trim()));
    } else if let Some(auth) = orig_auth {
        req_builder = req_builder.header("authorization", auth);
    }
    let req = match req_builder.body(Body::from(payload_str)) {
        Ok(r) => r,
        Err(_) => return false,
    };

    let resp = match tokio::time::timeout(Duration::from_secs(60), client.request(req)).await {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => {
            warn!("codex fake model upstream escalation error: {e}");
            return false;
        }
        Err(_) => {
            warn!("codex fake model upstream escalation timed out");
            return false;
        }
    };

    let status = resp.status();
    let ct = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {ct}\r\nConnection: close\r\n\r\n",
        status.as_u16(),
        status.canonical_reason().unwrap_or("OK")
    );
    if stream.write_all(head.as_bytes()).await.is_err() {
        return true;
    }
    let mut body = resp.into_body();
    while let Some(frame_res) = std::future::poll_fn(|cx| std::pin::Pin::new(&mut body).poll_frame(cx)).await {
        match frame_res {
            Ok(frame) => {
                if let Ok(data) = frame.into_data() {
                    if stream.write_all(&data).await.is_err() {
                        break;
                    }
                    let _ = stream.flush().await;
                }
            }
            Err(_) => break,
        }
    }
    true
}

async fn read_http_request(
    stream: &mut TcpStream,
) -> Option<(String, String, Option<String>, Vec<u8>)> {
    let mut buf = Vec::with_capacity(2048);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        let n = tokio::time::timeout(Duration::from_secs(10), stream.read(&mut chunk))
            .await
            .ok()?
            .ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return None;
        }
    };
    let head_str = std::str::from_utf8(&buf[..header_end]).ok()?;
    let mut lines = head_str.split("\r\n");
    let first = lines.next()?;
    let mut parts = first.split_whitespace();
    let method = parts.next()?.to_string();
    let raw_path = parts.next()?.split('?').next()?.to_string();
    let mut content_len: usize = 0;
    let mut auth: Option<String> = None;
    let mut expect_100 = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let k = k.trim();
            let v = v.trim();
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.parse().unwrap_or(0);
            } else if k.eq_ignore_ascii_case("authorization") {
                auth = Some(v.to_string());
            } else if k.eq_ignore_ascii_case("expect") && v.eq_ignore_ascii_case("100-continue") {
                expect_100 = true;
            }
        }
    }
    if content_len > MAX_BODY_BYTES {
        return None;
    }
    if expect_100 {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").await;
    }
    let body_start = header_end + 4;
    let mut body = buf[body_start..].to_vec();
    while body.len() < content_len {
        let n = tokio::time::timeout(Duration::from_secs(10), stream.read(&mut chunk))
            .await
            .ok()?
            .ok()?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(content_len);
    Some((method, raw_path, auth, body))
}

async fn handle_connection(mut stream: TcpStream, hub: Arc<FakeModelHub>) {
    let Some((method, path, auth, raw_body)) = read_http_request(&mut stream).await else {
        return;
    };
    let cfg = hub.cfg.read().await.clone();

    if method == "GET" {
        match path.as_str() {
            "/v1/models" | "/models" => {
                write_json_response(
                    &mut stream,
                    200,
                    "OK",
                    &json!({
                        "object": "list",
                        "data": [{
                            "id": cfg.model_id,
                            "object": "model",
                            "created": 1760000000,
                            "owned_by": "chishu-local"
                        }]
                    }),
                )
                .await;
            }
            "/health" | "/state" => {
                let stats = hub.stats.lock().unwrap().clone();
                let pending = hub.pending.lock().unwrap().len();
                let recent = hub.recent_summaries();
                write_json_response(
                    &mut stream,
                    200,
                    "OK",
                    &json!({
                        "ok": true,
                        "model": cfg.model_id,
                        "max_turns": CONTEXT_LIMIT,
                        "upstream_configured": !cfg.upstream_base_url.trim().is_empty(),
                        "pending_signals": pending,
                        "recent_summaries": recent,
                        "stats": {
                            "signals_received": stats.signals_received,
                            "rule_clicks_emitted": stats.rule_clicks_emitted,
                            "escalations": stats.escalations,
                            "detected_tool": stats.detected_tool
                        }
                    }),
                )
                .await;
            }
            _ => {
                write_json_response(&mut stream, 404, "Not Found", &json!({ "error": format!("not found: {path}") })).await;
            }
        }
        return;
    }

    if method != "POST" {
        write_json_response(&mut stream, 405, "Method Not Allowed", &json!({ "error": "method not allowed" })).await;
        return;
    }

    let body: Value = match serde_json::from_slice::<Value>(if raw_body.is_empty() { b"{}" } else { &raw_body }) {
        Ok(v) if v.is_object() => v,
        _ => {
            write_json_response(&mut stream, 400, "Bad Request", &json!({ "error": "invalid json body" })).await;
            return;
        }
    };

    match path.as_str() {
        "/decision" => {
            hub.push_signal(body);
            write_json_response(&mut stream, 200, "OK", &json!({ "ok": true, "queued": true })).await;
        }
        "/cancel" => {
            let did = body.get("decision_id").and_then(Value::as_u64).unwrap_or(0);
            let removed = hub.cancel_decision(did);
            write_json_response(&mut stream, 200, "OK", &json!({ "ok": true, "removed": removed })).await;
        }
        "/v1/responses" | "/responses" => {
            handle_responses(&mut stream, &hub, &cfg, auth.as_deref(), &body).await;
        }
        "/v1/chat/completions" | "/chat/completions" => {
            handle_chat(&mut stream, &hub, &cfg, auth.as_deref(), &body).await;
        }
        _ => {
            write_json_response(&mut stream, 404, "Not Found", &json!({ "error": format!("not found: {path}") })).await;
        }
    }
}

async fn resolve_turn(
    hub: &FakeModelHub,
    cfg: &AutoDiscardConfig,
    body: &Value,
    esc_reason: Option<String>,
    embedded: Option<Value>,
) -> (Option<String>, Option<Value>, Option<ToolKind>) {
    if let Some(reason) = esc_reason {
        return (Some(reason), None, None);
    }
    let tool = detect_tool(body.get("tools"), &cfg.click_tool_name);
    if let Some(t) = &tool {
        let label = match t {
            ToolKind::CuaReplJs => "namespace:mcp__cua_repl/js".to_string(),
            ToolKind::ComputerCall => "computer_call".to_string(),
            ToolKind::Function { name, .. } => format!("function:{name}"),
        };
        hub.stats.lock().unwrap().detected_tool = Some(label);
    }

    let signal = if let Some(s) = embedded {
        Some(s)
    } else if tool.is_none() {
        return (Some("请求中未提供可用的 Computer Use / 点击工具".into()), None, None);
    } else {
        hub.pop_signal(LONG_POLL_TIMEOUT).await
    };

    let Some(sig) = signal else {
        return (None, None, tool);
    };
    if sig.get("escalation").and_then(Value::as_bool) == Some(true)
        || sig.get("error").is_some_and(|e| !e.is_null() && e.as_str() != Some(""))
    {
        let msg = sig
            .get("error")
            .and_then(Value::as_str)
            .or_else(|| sig.get("summary").and_then(Value::as_str))
            .unwrap_or("赤枢信号标记异常");
        return (Some(format!("赤枢信号异常: {msg}")), Some(sig), tool);
    }
    if sig.get("x").and_then(Value::as_f64).is_none() || sig.get("y").and_then(Value::as_f64).is_none() {
        return (Some("收到的决策信号缺少有效 (x, y) 坐标".into()), Some(sig), tool);
    }
    if tool.is_none() {
        return (Some("收到牌局坐标，但 Codex 请求中未携带 Computer Use 点击工具".into()), Some(sig), None);
    }
    (None, Some(sig), tool)
}

async fn handle_responses(
    stream: &mut TcpStream,
    hub: &FakeModelHub,
    cfg: &AutoDiscardConfig,
    auth: Option<&str>,
    body: &Value,
) {
    let use_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let model_id = body
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&cfg.model_id);
    let (esc, embedded) = inspect_responses_escalation(body);
    let (total_cua_outputs, tail_keepalives) = count_cua_outputs_and_tail_keepalives(body.get("input"));

    // On a brand-new `mcp__cua_repl` session with no queued decision yet,
    // immediately pre-warm the Majsoul binding so the blue active state comes up
    // right away and the very first click executes in ~0.2s without a 5s cold start.
    if esc.is_none() && embedded.is_none() && total_cua_outputs == 0 && !hub.has_pending_signal() {
        if matches!(detect_tool(body.get("tools"), &cfg.click_tool_name), Some(ToolKind::CuaReplJs)) {
            hub.stats.lock().unwrap().detected_tool = Some("namespace:mcp__cua_repl/js".to_string());
            let resp = make_responses_cua_script_payload(
                model_id,
                "Pre-warming Majsoul Computer Use session",
                build_cua_repl_prewarm_js(),
            );
            if use_stream {
                write_sse_response(stream, &resp).await;
            } else {
                write_json_response(stream, 200, "OK", &resp).await;
            }
            return;
        }
    }

    let (esc_reason, signal, tool) = resolve_turn(hub, cfg, body, esc, embedded).await;

    if let Some(reason) = esc_reason {
        hub.stats.lock().unwrap().escalations += 1;
        let fallback_sig = signal.unwrap_or_else(|| json!({ "summary": "Codex 工具执行异常", "action": "escalate", "x": 0, "y": 0 }));
        hub.record_ui_event("escalated", &fallback_sig, Some(reason.clone()));
        let recent = hub.recent_summaries();
        if forward_to_upstream(stream, cfg, "/responses", auth, body, &reason, &recent).await {
            return;
        }
        let handoff = build_escalation_handoff(&reason, &recent);
        let resp = make_responses_payload(model_id, &handoff, None, None, None);
        if use_stream {
            write_sse_response(stream, &resp).await;
        } else {
            write_json_response(stream, 200, "OK", &resp).await;
        }
        return;
    }

    let Some(sig) = signal else {
        // Keep `codex.exe` + `node_repl.exe` + the blue Computer Use active state
        // alive across long opponent thinking / round transitions via a 3ms
        // zero-side-effect heartbeat instead of terminating the session every 25s.
        if matches!(tool, Some(ToolKind::CuaReplJs)) && tail_keepalives < MAX_CONSECUTIVE_KEEPALIVES {
            let resp = make_responses_cua_script_payload(
                model_id,
                "Keeping Majsoul session active",
                build_cua_repl_keepalive_js(),
            );
            if use_stream {
                write_sse_response(stream, &resp).await;
            } else {
                write_json_response(stream, 200, "OK", &resp).await;
            }
            return;
        }
        let idle = "赤枢本地假模型：长时间空闲，结束本轮会话以便清理上下文。";
        let resp = make_responses_payload(model_id, idle, None, None, None);
        if use_stream {
            write_sse_response(stream, &resp).await;
        } else {
            write_json_response(stream, 200, "OK", &resp).await;
        }
        return;
    };

    let cx = (sig["x"].as_f64().unwrap_or(0.0) * cfg.coord_scale).round() as i32;
    let cy = (sig["y"].as_f64().unwrap_or(0.0) * cfg.coord_scale).round() as i32;
    let summary = format_decision_message(&sig);
    hub.stats.lock().unwrap().rule_clicks_emitted += 1;
    let retry_attempt = sig
        .get("retry_attempt")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let tool_label = match tool.as_ref() {
        Some(ToolKind::CuaReplJs) if retry_attempt > 0 => {
            Some(format!("补点第{retry_attempt}次已下发 cua_repl/js"))
        }
        Some(ToolKind::CuaReplJs) => Some("已下发 cua_repl/js，等待客户端确认".to_string()),
        Some(ToolKind::ComputerCall) => Some("已下发 computer_call，等待客户端确认".to_string()),
        Some(ToolKind::Function { name, .. }) => Some(format!("已下发 {name}，等待客户端确认")),
        None => None,
    };
    let status = if retry_attempt > 0 { "retrying" } else { "dispatched" };
    hub.record_ui_event(status, &sig, tool_label);

    let resp = make_responses_payload(model_id, &summary, tool.as_ref(), Some((cx, cy)), Some(&sig));
    if use_stream {
        write_sse_response(stream, &resp).await;
    } else {
        write_json_response(stream, 200, "OK", &resp).await;
    }
}

async fn handle_chat(
    stream: &mut TcpStream,
    hub: &FakeModelHub,
    cfg: &AutoDiscardConfig,
    auth: Option<&str>,
    body: &Value,
) {
    let model_id = body
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&cfg.model_id);
    let (esc, embedded) = inspect_chat_escalation(body);
    let (esc_reason, signal, tool) = resolve_turn(hub, cfg, body, esc, embedded).await;

    if let Some(reason) = esc_reason {
        hub.stats.lock().unwrap().escalations += 1;
        let fallback_sig = signal.unwrap_or_else(|| json!({ "summary": "Codex 工具执行异常", "action": "escalate", "x": 0, "y": 0 }));
        hub.record_ui_event("escalated", &fallback_sig, Some(reason.clone()));
        let recent = hub.recent_summaries();
        if forward_to_upstream(stream, cfg, "/chat/completions", auth, body, &reason, &recent).await {
            return;
        }
        let handoff = build_escalation_handoff(&reason, &recent);
        write_json_response(stream, 200, "OK", &make_chat_payload(model_id, &handoff, None, None)).await;
        return;
    }

    let Some(sig) = signal else {
        let idle = "赤枢本地假模型：本轮等待超时，暂未收到新的牌局决策信号。";
        write_json_response(stream, 200, "OK", &make_chat_payload(model_id, idle, None, None)).await;
        return;
    };

    let cx = (sig["x"].as_f64().unwrap_or(0.0) * cfg.coord_scale).round() as i32;
    let cy = (sig["y"].as_f64().unwrap_or(0.0) * cfg.coord_scale).round() as i32;
    let summary = format_decision_message(&sig);
    hub.stats.lock().unwrap().rule_clicks_emitted += 1;
    hub.record_ui_event("dispatched", &sig, Some("已下发 Codex 点击调用".into()));
    write_json_response(
        stream,
        200,
        "OK",
        &make_chat_payload(model_id, &summary, tool.as_ref(), Some((cx, cy))),
    )
    .await;
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct CodexRunnerStatus {
    pub running: bool,
    pub pid: Option<u32>,
    pub codex_path: Option<String>,
    pub last_error: Option<String>,
}

#[derive(Default)]
pub struct CodexRunner {
    pub status: CodexRunnerStatus,
    stop: Option<Arc<Notify>>,
    task: Option<tauri::async_runtime::JoinHandle<()>>,
}

pub fn locate_codex_exe() -> Option<PathBuf> {
    if let Ok(path) = which::which("codex") {
        return Some(path);
    }
    #[cfg(windows)]
    {
        let apps = PathBuf::from(r"C:\Program Files\WindowsApps");
        if let Ok(entries) = std::fs::read_dir(&apps) {
            let mut candidates: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                if name_str.starts_with("OpenAI.Codex_") {
                    let exe = entry.path().join("app").join("resources").join("codex.exe");
                    if exe.is_file() {
                        let mtime = entry
                            .metadata()
                            .and_then(|m| m.modified())
                            .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                        candidates.push((mtime, exe));
                    }
                }
            }
            candidates.sort_by(|a, b| b.0.cmp(&a.0));
            if let Some((_, exe)) = candidates.into_iter().next() {
                return Some(exe);
            }
        }
    }
    None
}

pub async fn runner_status(state: &AppState) -> CodexRunnerStatus {
    let mut status = state.codex_runner.lock().await.status.clone();
    if status.codex_path.is_none() {
        status.codex_path = locate_codex_exe().map(|p| p.to_string_lossy().into_owned());
    }
    status
}

pub async fn start_codex_runner<R: Runtime>(
    app: &tauri::AppHandle<R>,
    state: &AppState,
) -> Result<CodexRunnerStatus, String> {
    let codex_exe = locate_codex_exe()
        .ok_or_else(|| "未找到已安装的 Codex（请先安装 Codex Desktop App 或将 codex 加入 PATH）".to_string())?;
    let auto_cfg = state.config.read().await.auto_discard.clone();
    if !auto_cfg.fake_model_enabled {
        return Err("请先在设置 → 自动出牌中启用「内置 Codex 本地假模型」".into());
    }
    if auto_cfg.signal_port == 0 {
        return Err("无效的本地端口".into());
    }

    {
        let runner = state.codex_runner.lock().await;
        if runner.status.running {
            return Ok(runner.status.clone());
        }
    }

    let stop = Arc::new(Notify::new());
    let stop_for_task = stop.clone();
    let app_h = app.clone();
    let st = state.clone();
    let exe_str = codex_exe.to_string_lossy().into_owned();
    let port = auto_cfg.signal_port;
    let model_id = if auto_cfg.model_id.trim().is_empty() {
        "chishu-rule-model".to_string()
    } else {
        auto_cfg.model_id.trim().to_string()
    };

    {
        let mut runner = state.codex_runner.lock().await;
        runner.status = CodexRunnerStatus {
            running: true,
            pid: None,
            codex_path: Some(exe_str.clone()),
            last_error: None,
        };
        runner.stop = Some(stop);
        let _ = app.emit("codex-runner-status", runner.status.clone());
    }

    let task = tauri::async_runtime::spawn(async move {
        let mut consecutive_failures: u32 = 0;
        loop {
            let mut cmd = tokio::process::Command::new(&codex_exe);
            cmd.args([
                "exec",
                "-c",
                "model_provider=chishu_local",
                "-c",
                "model_providers.chishu_local.name=\"ChiShu Local Rule Model\"",
                "-c",
                &format!("model_providers.chishu_local.base_url=\"http://127.0.0.1:{port}/v1\""),
                "-c",
                "model_providers.chishu_local.wire_api=\"responses\"",
                "-c",
                "approval_policy=\"never\"",
                "-m",
                &model_id,
                "--skip-git-repo-check",
                "开始监听赤枢决策并调用 Computer Use 自动出牌",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

            #[cfg(windows)]
            {
                const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }

            let mut child = match cmd.spawn() {
                Ok(c) => c,
                Err(e) => {
                    let msg = format!("启动 Codex 失败：{e}");
                    let mut runner = st.codex_runner.lock().await;
                    runner.status.running = false;
                    runner.status.pid = None;
                    runner.status.last_error = Some(msg.clone());
                    runner.stop = None;
                    let _ = app_h.emit("codex-runner-status", runner.status.clone());
                    let _ = st.notify_bus.send(
                        crate::schema::Notification::error("Codex 启动失败")
                            .body(msg)
                            .id("codex-runner"),
                    );
                    break;
                }
            };
            crate::platform::bind_child_lifetime(&child);
            let pid = child.id();
            {
                let mut runner = st.codex_runner.lock().await;
                runner.status.running = true;
                runner.status.pid = pid;
                runner.status.last_error = None;
                let _ = app_h.emit("codex-runner-status", runner.status.clone());
            }
            info!("codex Computer Use runner spawned (pid={pid:?}, port={port}, model={model_id})");

            let mut stderr_pipe = child.stderr.take();
            let stopped = tokio::select! {
                biased;
                _ = stop_for_task.notified() => {
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    true
                }
                exit_res = child.wait() => {
                    let ok = exit_res.as_ref().is_ok_and(|s| s.success());
                    if ok {
                        consecutive_failures = 0;
                    } else {
                        consecutive_failures += 1;
                        let mut err_buf = Vec::new();
                        if let Some(mut pipe) = stderr_pipe.take() {
                            let _ = tokio::time::timeout(
                                Duration::from_millis(200),
                                pipe.read_to_end(&mut err_buf),
                            )
                            .await;
                        }
                        let tail = String::from_utf8_lossy(&err_buf);
                        let last_line = tail
                            .lines()
                            .rev()
                            .find(|l| !l.trim().is_empty())
                            .unwrap_or("Codex 进程异常退出")
                            .to_string();
                        warn!("codex runner exited unexpectedly ({consecutive_failures}): {last_line}");
                        if consecutive_failures >= 3 {
                            let mut runner = st.codex_runner.lock().await;
                            runner.status.running = false;
                            runner.status.pid = None;
                            runner.status.last_error = Some(last_line.clone());
                            runner.stop = None;
                            let _ = app_h.emit("codex-runner-status", runner.status.clone());
                            let _ = st.notify_bus.send(
                                crate::schema::Notification::error("Codex 出牌服务已停止")
                                    .body(last_line)
                                    .id("codex-runner"),
                            );
                            break;
                        }
                    }
                    false
                }
            };

            if stopped {
                break;
            }
            // Brief pause before respawning a clean fresh session (also keeps
            // Codex's internal context window bounded across games).
            tokio::select! {
                biased;
                _ = stop_for_task.notified() => break,
                _ = tokio::time::sleep(Duration::from_millis(300)) => {}
            }
        }

        let mut runner = st.codex_runner.lock().await;
        runner.status.running = false;
        runner.status.pid = None;
        runner.stop = None;
        let _ = app_h.emit("codex-runner-status", runner.status.clone());
        info!("codex Computer Use runner stopped");
    });

    let mut runner = state.codex_runner.lock().await;
    runner.task = Some(task);
    Ok(runner.status.clone())
}

pub async fn stop_codex_runner<R: Runtime>(
    app: &tauri::AppHandle<R>,
    state: &AppState,
) -> CodexRunnerStatus {
    let (stop, task) = {
        let mut runner = state.codex_runner.lock().await;
        (runner.stop.take(), runner.task.take())
    };
    if let Some(n) = stop {
        n.notify_waiters();
    }
    if let Some(handle) = task {
        let _ = tokio::time::timeout(Duration::from_secs(2), handle).await;
    }
    let mut runner = state.codex_runner.lock().await;
    runner.status.running = false;
    runner.status.pid = None;
    let status = runner.status.clone();
    let _ = app.emit("codex-runner-status", status.clone());
    status
}

/// Bind and serve on `addr` until `stop` is notified.
pub async fn serve_listener(
    listener: TcpListener,
    hub: Arc<FakeModelHub>,
    stop: Arc<Notify>,
) {
    loop {
        tokio::select! {
            biased;
            _ = stop.notified() => break,
            accepted = listener.accept() => {
                match accepted {
                    Ok((stream, _peer)) => {
                        let _ = stream.set_nodelay(true);
                        let h = hub.clone();
                        tokio::spawn(handle_connection(stream, h));
                    }
                    Err(e) => {
                        warn!("codex fake model accept error: {e}");
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                }
            }
        }
    }
}

/// Background supervisor: keeps the built-in local rule model server bound to
/// `127.0.0.1:<signal_port>` whenever `config.auto_discard.fake_model_enabled`
/// is on, automatically rebinding when the user changes the port in Settings.
pub fn spawn<R: Runtime>(app: tauri::AppHandle<R>, state: AppState) {
    tauri::async_runtime::spawn(async move {
        let live_cfg = Arc::new(RwLock::new(state.config.read().await.auto_discard.clone()));
        let app_for_cb = app.clone();
        let state_for_cb = state.clone();
        let on_context: ContextCallback = Arc::new(move |status, sig, detail| {
            let app_h = app_for_cb.clone();
            let st = state_for_cb.clone();
            let sig_clone = sig.clone();
            tauri::async_runtime::spawn(async move {
                let mut control = st.auto_discard.lock().await;
                let records = control.push_json_record(status, &sig_clone, detail);
                let _ = app_h.emit("auto-play-context", records);
            });
        });
        let hub = Arc::new(FakeModelHub::new(live_cfg.clone(), Some(on_context)));

        let mut active_port: Option<u16> = None;
        let mut active_stop: Option<Arc<Notify>> = None;
        let mut ticker = tokio::time::interval(Duration::from_millis(500));

        loop {
            ticker.tick().await;
            let cfg = state.config.read().await.auto_discard.clone();
            *live_cfg.write().await = cfg.clone();

            let desired = (cfg.fake_model_enabled && cfg.signal_port > 0).then_some(cfg.signal_port);
            if desired == active_port {
                continue;
            }
            if let Some(stop) = active_stop.take() {
                stop.notify_waiters();
                if let Some(old_port) = active_port.take() {
                    info!("codex fake model server stopped on 127.0.0.1:{old_port}");
                }
            }
            if let Some(port) = desired {
                let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
                match TcpListener::bind(addr).await {
                    Ok(listener) => {
                        let stop = Arc::new(Notify::new());
                        let h = hub.clone();
                        let s = stop.clone();
                        tokio::spawn(serve_listener(listener, h, s));
                        active_port = Some(port);
                        active_stop = Some(stop);
                        info!(
                            "codex fake model server listening on http://{addr} (Codex base_url: http://{addr}/v1, POST: http://{addr}/decision)"
                        );
                    }
                    Err(e) => {
                        warn!("failed to bind codex fake model server on {addr}: {e}");
                        let _ = state.notify_bus.send(
                            crate::schema::Notification::error("内置本地假模型端口占用")
                                .body(format!("无法监听 {addr}：{e}。请在设置 → 自动出牌中更换端口。"))
                                .id("fake-model-bind"),
                        );
                        // Wait a few seconds before retrying bind on the same port.
                        tokio::time::sleep(Duration::from_secs(3)).await;
                    }
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn raw_http(port: u16, req: &str) -> String {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        stream.write_all(req.as_bytes()).await.unwrap();
        stream.flush().await.unwrap();
        let mut out = Vec::new();
        stream.read_to_end(&mut out).await.unwrap();
        String::from_utf8(out).unwrap()
    }

    #[tokio::test]
    async fn end_to_end_decision_to_codex_sse_and_three_turn_escalation() {
        let cfg = Arc::new(RwLock::new(AutoDiscardConfig::default()));
        let hub = Arc::new(FakeModelHub::new(cfg.clone(), None));
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(Notify::new());
        tokio::spawn(serve_listener(listener, hub.clone(), stop.clone()));

        // 1. Verify /v1/models advertises chishu-rule-model.
        let models_raw = raw_http(
            port,
            &format!("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"),
        )
        .await;
        let (_, models_body) = models_raw.split_once("\r\n\r\n").unwrap();
        let models_json: Value = serde_json::from_str(models_body).unwrap();
        assert_eq!(models_json["data"][0]["id"], "chishu-rule-model");

        // 2. Push a ChiShu decision via POST /decision.
        let decision = json!({
            "x": 1432,
            "y": 980,
            "target": "tile",
            "action": "discard",
            "tile": "9p",
            "probability": 0.88,
            "summary": "东1局 0本场 第5巡：切出 9p（88.0%），点击 (1432, 980)",
            "game": { "round": "东1局", "turn": 5 }
        })
        .to_string();
        let post_raw = raw_http(
            port,
            &format!(
                "POST /decision HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{decision}",
                decision.len()
            ),
        )
        .await;
        assert!(post_raw.starts_with("HTTP/1.1 200 OK"));

        // 3. Codex calls POST /v1/responses with stream=true and MCP click tool.
        let codex_req = json!({
            "model": "chishu-rule-model",
            "stream": true,
            "input": [{ "role": "user", "content": "监听出牌" }],
            "tools": [{
                "type": "function",
                "name": "mcp__computer_use__click",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "coordinate": { "type": "array", "items": { "type": "integer" } },
                        "mouseButton": { "type": "string", "enum": ["left", "right"] }
                    }
                }
            }]
        })
        .to_string();
        let sse_raw = raw_http(
            port,
            &format!(
                "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{codex_req}",
                codex_req.len()
            ),
        )
        .await;
        assert!(sse_raw.contains("Content-Type: text/event-stream"));
        assert!(sse_raw.contains("event: response.created"));
        assert!(sse_raw.contains("event: response.completed"));
        assert!(sse_raw.contains("mcp__computer_use__click"));
        assert!(sse_raw.contains("[1432,980]"));
        assert!(sse_raw.contains("东1局 0本场 第5巡：切出 9p"));

        // 4. Verify 6-turn context trims to last 3 coherent turns without breaking call_id pairs.
        let mut items = vec![json!({ "role": "system", "content": "sys" })];
        for i in 1..=6 {
            let cid = format!("call_{i}");
            items.push(json!({ "role": "assistant", "content": format!("第{i}巡") }));
            items.push(json!({ "type": "function_call", "call_id": cid, "name": "click", "arguments": "{}" }));
            items.push(json!({ "type": "function_call_output", "call_id": cid, "output": if i == 6 { "false" } else { "ok" } }));
        }
        let trimmed = trim_responses_input(Some(&Value::Array(items.clone())), 3);
        let call_ids: Vec<&str> = trimmed
            .iter()
            .filter(|v| v.get("type").and_then(Value::as_str) == Some("function_call"))
            .filter_map(|v| v.get("call_id").and_then(Value::as_str))
            .collect();
        let out_ids: Vec<&str> = trimmed
            .iter()
            .filter(|v| v.get("type").and_then(Value::as_str) == Some("function_call_output"))
            .filter_map(|v| v.get("call_id").and_then(Value::as_str))
            .collect();
        assert_eq!(call_ids, vec!["call_4", "call_5", "call_6"]);
        assert_eq!(out_ids, vec!["call_4", "call_5", "call_6"]);

        // 5. Escalation when tool output is `false` (no upstream configured -> handoff message).
        let esc_req = json!({
            "model": "chishu-rule-model",
            "stream": false,
            "input": items
        })
        .to_string();
        let esc_raw = raw_http(
            port,
            &format!(
                "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{esc_req}",
                esc_req.len()
            ),
        )
        .await;
        let (_, esc_body) = esc_raw.split_once("\r\n\r\n").unwrap();
        let esc_json: Value = serde_json::from_str(esc_body).unwrap();
        assert!(esc_json["output_text"].as_str().unwrap().contains("[CHISHU_ESCALATION]"));

        // 6. Verify Codex 2026 namespace `mcp__cua_repl` / `js` detection and CHISHU_CLICK_OK/ERR parsing.
        let cua_tools = json!([{
            "type": "namespace",
            "name": "mcp__cua_repl",
            "tools": [{ "type": "function", "name": "js" }]
        }]);
        assert!(matches!(detect_tool(Some(&cua_tools), ""), Some(ToolKind::CuaReplJs)));
        let cua_resp = make_responses_payload(
            "chishu-rule-model",
            "东1局切出 9p",
            Some(&ToolKind::CuaReplJs),
            Some((3392, 1674)),
            Some(&json!({ "hwnd": 460792, "win_frac_x": 0.88, "win_frac_y": 0.92 })),
        );
        assert_eq!(cua_resp["output"][1]["namespace"], "mcp__cua_repl");
        assert_eq!(cua_resp["output"][1]["name"], "js");
        assert!(cua_resp["output"][1]["arguments"].as_str().unwrap().contains("460792"));

        // Doc text containing "error" with CHISHU_CLICK_OK must NOT trigger false escalation.
        let ok_out = json!([{ "type": "input_text", "text": "report an error in doc...\nCHISHU_CLICK_OK:1200,900" }]);
        assert!(is_tool_output_failure(Some(&ok_out)).is_none());
        let ka_out = json!([{ "type": "input_text", "text": "CHISHU_CLICK_OK:keepalive" }]);
        assert!(is_tool_output_failure(Some(&ka_out)).is_none());
        let err_out = json!([{ "type": "input_text", "text": "CHISHU_CLICK_ERR:window closed" }]);
        assert!(is_tool_output_failure(Some(&err_out)).is_some());

        // 7. Verify fresh cua_repl session emits pre-warm immediately and tail keepalive counting works.
        let prewarm_req = json!({
            "model": "chishu-rule-model",
            "stream": false,
            "tools": cua_tools,
            "input": [{ "role": "user", "content": "start" }]
        })
        .to_string();
        let prewarm_raw = raw_http(
            port,
            &format!(
                "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{prewarm_req}",
                prewarm_req.len()
            ),
        )
        .await;
        let (_, prewarm_body) = prewarm_raw.split_once("\r\n\r\n").unwrap();
        let prewarm_json: Value = serde_json::from_str(prewarm_body).unwrap();
        assert_eq!(prewarm_json["output"][0]["namespace"], "mcp__cua_repl");
        assert!(prewarm_json["output"][0]["arguments"].as_str().unwrap().contains("__chishuEnsure"));

        let sample_input = json!([
            { "type": "function_call_output", "call_id": "c1", "output": "CHISHU_CLICK_OK:500,400" },
            { "type": "function_call_output", "call_id": "c2", "output": "CHISHU_CLICK_OK:keepalive" },
            { "type": "function_call_output", "call_id": "c3", "output": "CHISHU_CLICK_OK:standby" },
        ]);
        assert_eq!(count_cua_outputs_and_tail_keepalives(Some(&sample_input)), (3, 2));

        // 8. Verify POST /cancel removes stale queued retries for a confirmed decision_id.
        hub.push_signal(json!({ "decision_id": 77, "x": 100, "y": 200, "target": "tile" }));
        assert!(hub.has_pending_signal());
        let cancel_body = r#"{"decision_id":77}"#;
        let cancel_raw = raw_http(
            port,
            &format!(
                "POST /cancel HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{cancel_body}",
                cancel_body.len()
            ),
        )
        .await;
        assert!(cancel_raw.contains("\"removed\":1"));
        assert!(!hub.has_pending_signal());

        stop.notify_waiters();
    }
}
