use crate::types::{lock_state, now_epoch_ms};
use eframe::egui;
use serde::Deserialize;
use std::collections::{BTreeSet, VecDeque};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime};

pub const MAX_SHADOW_ENTRIES: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowEventKind {
    ShellTool,
    HttpWire,
    SteeringAudit,
}

impl ShadowEventKind {
    pub fn tag(self) -> &'static str {
        match self {
            Self::ShellTool => "SHELL",
            Self::HttpWire => "HTTP",
            Self::SteeringAudit => "AUDIT",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ShadowEntry {
    pub id: u64,
    pub kind: ShadowEventKind,
    pub ts_utc: String,
    pub ts_ms: Option<i64>,
    pub turn_id: String,
    pub headline: String,
    pub subline: String,
    pub status_badge: String,
    pub status_ok: Option<bool>,
    pub is_409: bool,
    pub is_alarm: bool,
    pub duration_ms: Option<f64>,
    pub cwd: String,
    pub stdout: String,
    pub stderr: String,
    pub git_status: String,
    pub detail_text: String,
}

#[derive(Debug, Clone, Default)]
pub struct SandboxManifest {
    pub stage: String,
    pub tool_scope: String,
    pub source_dir: String,
    pub cow_dir: String,
    pub archive_dir: String,
    pub storage_tier: String,
    pub image: String,
    pub cow_clone_ms: Option<f64>,
    pub secret_denylist_count: Option<u32>,
    pub cow_cleaned: Option<bool>,
    pub allow_localhost: Option<bool>,
    pub exit_code: Option<i32>,
    pub elapsed_sec: Option<f64>,
    pub post_git_status: String,
    pub post_git_diff: String,
    pub stdout_preview: String,
    pub stderr_preview: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchivedSessionRef {
    pub date_dir: String,
    pub session_id: String,
    pub archive_dir: PathBuf,
    pub storage_tier: String,
    pub has_manifest: bool,
}

impl ArchivedSessionRef {
    pub fn label(&self) -> String {
        let tier = if self.storage_tier.contains("lacie") { "LaCie" } else { "NVMe" };
        format!("{} / {} [{}]", self.date_dir, self.session_id, tier)
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ActiveSessionPointer {
    #[serde(default)]
    pub session_id: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub storage_tier: String,
    #[serde(default)]
    pub archive_dir: String,
    #[serde(default)]
    pub started_utc: String,
    #[serde(default)]
    pub shadow_proxy_url: Option<String>,
    /// Per-session auth token written strictly to 0600 local NVMe `logs/active_session.json` (never logged!)
    #[serde(default)]
    pub shadow_token: Option<String>,
    /// Owning proxy/sandbox PID (`active_session.v2`) — validated for liveness to ignore stale crashed pointers!
    #[serde(default)]
    pub pid: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct ShadowState {
    pub revision: u64,
    pub status: String,        // "active" | "closed" | "idle" | "replay" | "archive"
    pub source_mode: String,   // "SSE PROXY" | "FILE TAIL" | "ARCHIVE" | "DEMO" | "IDLE"
    pub auto_follow: bool,
    pub selected_archive_dir: Option<PathBuf>,
    pub session_id: String,
    pub storage_tier: String,
    pub archive_dir: String,
    pub started_utc: String,
    pub shadow_proxy_url: Option<String>,
    pub entries: VecDeque<ShadowEntry>,
    pub manifest: Option<SandboxManifest>,
    pub available_sessions: Vec<ArchivedSessionRef>,
    pub next_entry_id: u64,
    pub count_shell: u64,
    pub count_http: u64,
    pub count_audit: u64,
    pub count_409: u64,
    dedup_keys: BTreeSet<String>,
}

impl Default for ShadowState {
    fn default() -> Self {
        Self {
            revision: 0,
            status: "idle".into(),
            source_mode: "IDLE".into(),
            auto_follow: true,
            selected_archive_dir: None,
            session_id: String::new(),
            storage_tier: String::new(),
            archive_dir: String::new(),
            started_utc: String::new(),
            shadow_proxy_url: None,
            entries: VecDeque::new(),
            manifest: None,
            available_sessions: Vec::new(),
            next_entry_id: 1,
            count_shell: 0,
            count_http: 0,
            count_audit: 0,
            count_409: 0,
            dedup_keys: BTreeSet::new(),
        }
    }
}

impl ShadowState {
    pub fn bump_rev(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    pub fn reset_session(&mut self, sid: String, status: String, tier: String, dir: String, started: String, proxy: Option<String>, source_mode: &str) {
        self.session_id = sid;
        self.status = status;
        self.storage_tier = tier;
        self.archive_dir = dir;
        self.started_utc = started;
        self.shadow_proxy_url = proxy;
        self.source_mode = source_mode.to_string();
        self.entries.clear();
        self.manifest = None;
        self.count_shell = 0;
        self.count_http = 0;
        self.count_audit = 0;
        self.count_409 = 0;
        self.dedup_keys.clear();
        self.bump_rev();
    }

    pub fn push_entry(&mut self, mut entry: ShadowEntry) {
        let dedup = format!("{}|{}|{}|{}", entry.kind.tag(), entry.ts_utc, entry.turn_id, entry.headline);
        if self.dedup_keys.contains(&dedup) {
            return;
        }
        if self.dedup_keys.len() > 2048 {
            self.dedup_keys.clear();
        }
        self.dedup_keys.insert(dedup);

        entry.id = self.next_entry_id;
        self.next_entry_id = self.next_entry_id.wrapping_add(1);
        match entry.kind {
            ShadowEventKind::ShellTool => self.count_shell += 1,
            ShadowEventKind::HttpWire => self.count_http += 1,
            ShadowEventKind::SteeringAudit => self.count_audit += 1,
        }
        if entry.is_409 {
            self.count_409 += 1;
        }
        if self.entries.len() >= MAX_SHADOW_ENTRIES {
            self.entries.pop_front();
        }
        self.entries.push_back(entry);
        self.bump_rev();
    }
}

/// Pure-Rust ISO-8601 UTC timestamp parser (`YYYY-MM-DDTHH:MM:SS(.fff...)Z` -> epoch ms).
/// Used to cross-highlight live shadow events onto the neural oscilloscope timeline!
pub fn parse_iso_utc_ms(s: &str) -> Option<i64> {
    let trimmed = s.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() < 19 || bytes[4] != b'-' || bytes[7] != b'-' || (bytes[10] != b'T' && bytes[10] != b' ') {
        return None;
    }
    let year: i64 = trimmed.get(0..4)?.parse().ok()?;
    let month: i64 = trimmed.get(5..7)?.parse().ok()?;
    let day: i64 = trimmed.get(8..10)?.parse().ok()?;
    let hour: i64 = trimmed.get(11..13)?.parse().ok()?;
    let min: i64 = trimmed.get(14..16)?.parse().ok()?;
    let sec: i64 = trimmed.get(17..19)?.parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || min > 59 || sec > 60 {
        return None;
    }

    // Howard Hinnant days_from_civil algorithm (exact proleptic Gregorian calendar)
    let y = year - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = month + if month > 2 { -3 } else { 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;

    let mut ms = 0_i64;
    if let Some(rest) = trimmed.get(19..) {
        if let Some(frac) = rest.strip_prefix('.') {
            let digits: String = frac.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !digits.is_empty() {
                let mut padded = digits;
                while padded.len() < 3 {
                    padded.push('0');
                }
                ms = padded[..3].parse::<i64>().unwrap_or(0);
            }
        }
    }
    Some(((days * 86400 + hour * 3600 + min * 60 + sec) * 1000) + ms)
}

pub fn format_short_time(ts_utc: &str) -> String {
    if let Some(t_idx) = ts_utc.find('T') {
        let after = &ts_utc[t_idx + 1..];
        let trimmed = after.trim_end_matches('Z');
        if trimmed.len() >= 10 {
            return trimmed[..10].to_string(); // HH:MM:SS.d
        }
        return trimmed.to_string();
    }
    ts_utc.to_string()
}

pub fn parse_shadow_record(kind: ShadowEventKind, val: &serde_json::Value) -> ShadowEntry {
    let ts_utc = val.get("ts_utc").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let ts_ms = parse_iso_utc_ms(&ts_utc);
    let turn_id = val.get("turn_id").and_then(|v| v.as_str()).unwrap_or("").to_string();

    match kind {
        ShadowEventKind::ShellTool => {
            let argv_str = val
                .get("argv")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str())
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    val.get("tool_name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("shell_exec")
                        .to_string()
                });
            let exit_code = val.get("exit_code").and_then(|v| v.as_i64());
            let duration_ms = val.get("duration_ms").and_then(|v| v.as_f64());
            let cwd = val
                .get("cwd_after")
                .or_else(|| val.get("cwd_before"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let scope = val.get("tool_scope").and_then(|v| v.as_str()).unwrap_or("");
            let layer = val.get("layer").and_then(|v| v.as_str()).unwrap_or("shell");
            let stdout = val.get("stdout").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let stderr = val.get("stderr").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let git_status = val.get("git_status_short").and_then(|v| v.as_str()).unwrap_or("").to_string();

            let (badge, ok) = match exit_code {
                Some(0) => ("EXIT 0".to_string(), Some(true)),
                Some(c) => (format!("EXIT {c}"), Some(false)),
                None => ("RUN".to_string(), None),
            };
            let mut sub_parts = Vec::new();
            if !scope.is_empty() {
                sub_parts.push(format!("scope:{scope}"));
            }
            if !layer.is_empty() {
                sub_parts.push(layer.to_string());
            }
            if !cwd.is_empty() {
                sub_parts.push(cwd.clone());
            }

            ShadowEntry {
                id: 0,
                kind,
                ts_utc,
                ts_ms,
                turn_id,
                headline: argv_str,
                subline: sub_parts.join(" · "),
                status_badge: badge,
                status_ok: ok,
                is_409: false,
                is_alarm: false,
                duration_ms,
                cwd,
                stdout,
                stderr,
                git_status,
                detail_text: serde_json::to_string_pretty(val).unwrap_or_default(),
            }
        }
        ShadowEventKind::HttpWire => {
            let dir = val.get("direction").and_then(|v| v.as_str()).unwrap_or("wire");
            let path = val.get("path").and_then(|v| v.as_str()).unwrap_or("/v1/*");
            let status = val
                .get("http_status")
                .or_else(|| val.get("status_code"))
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            let elapsed_ms = val.get("meta").and_then(|m| m.get("elapsed_ms")).and_then(|v| v.as_f64());
            let is_sse = val.get("meta").and_then(|m| m.get("is_sse")).and_then(|v| v.as_bool()).unwrap_or(false);
            let sys_hash = val.get("meta").and_then(|m| m.get("system_prompt_sha256_16")).and_then(|v| v.as_str()).unwrap_or("");
            let is_409 = status == 409;

            let (badge, ok) = if dir == "request" && status == 0 {
                ("REQ".to_string(), None)
            } else if is_409 {
                ("409 CONFLICT".to_string(), Some(false))
            } else if (200..300).contains(&status) {
                (format!("{status} OK"), Some(true))
            } else if status >= 400 {
                (format!("HTTP {status}"), Some(false))
            } else {
                (dir.to_ascii_uppercase(), None)
            };

            // Extract readable summary of <think>, spoken text, or tool_calls from body
            let mut summary = String::new();
            if let Some(body) = val.get("body") {
                if let Some(s) = body.as_str() {
                    let has_think = s.contains("<think>");
                    let has_tools = s.contains("tool_calls");
                    let mut flags = Vec::new();
                    if has_think { flags.push("<think>"); }
                    if has_tools { flags.push("tool_calls"); }
                    if is_sse { flags.push("SSE"); }
                    summary = if flags.is_empty() {
                        format!("{} B", s.len())
                    } else {
                        format!("{} · {} B", flags.join(" + "), s.len())
                    };
                } else if let Some(obj) = body.as_object() {
                    let mut parts = Vec::new();
                    let assembled_sse = obj
                        .get("assembled_from_sse")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    if assembled_sse {
                        parts.push("SSE".to_string());
                        if let Some(rc) = obj.get("reasoning_content").and_then(|v| v.as_str()) {
                            if !rc.is_empty() {
                                parts.push(format!("<think> {}c", rc.chars().count()));
                            }
                        }
                        if let Some(tc) = obj.get("tool_calls").and_then(|v| v.as_array()) {
                            if !tc.is_empty() {
                                parts.push(format!("{} tool_calls", tc.len()));
                            }
                        }
                        if let Some(comp_toks) = obj
                            .get("usage")
                            .and_then(|u| u.get("completion_tokens"))
                            .and_then(|v| v.as_u64())
                        {
                            parts.push(format!("{comp_toks} tok"));
                        }
                        if let Some(raw_b) = obj.get("raw_sse_bytes").and_then(|v| v.as_u64()) {
                            if raw_b >= 1024 {
                                parts.push(format!("{:.1} KB raw", raw_b as f64 / 1024.0));
                            } else {
                                parts.push(format!("{raw_b} B raw"));
                            }
                        }
                        if let Some(c) = obj.get("content").and_then(|v| v.as_str()) {
                            if !c.is_empty() {
                                let preview: String = c.chars().take(64).collect();
                                parts.push(format!("{:?}", preview));
                            }
                        }
                    } else {
                        if let Some(msgs) = obj.get("messages").and_then(|v| v.as_array()) {
                            parts.push(format!("{} msgs", msgs.len()));
                        }
                        if let Some(tools) = obj.get("tools").and_then(|v| v.as_array()) {
                            if !tools.is_empty() {
                                parts.push(format!("{} tools", tools.len()));
                            }
                        }
                        if let Some(choices) = obj.get("choices").and_then(|v| v.as_array()) {
                            if let Some(msg) = choices.first().and_then(|c| c.get("message")) {
                                if let Some(tc) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                                    parts.push(format!("{} tool_calls", tc.len()));
                                }
                                if let Some(c) = msg.get("content").and_then(|v| v.as_str()) {
                                    let preview: String = c.chars().take(64).collect();
                                    parts.push(format!("{:?}", preview));
                                }
                            }
                        }
                    }
                    if !sys_hash.is_empty() {
                        parts.push(format!("sys:{sys_hash}"));
                    }
                    summary = parts.join(" · ");
                }
            }

            ShadowEntry {
                id: 0,
                kind,
                ts_utc,
                ts_ms,
                turn_id: turn_id.clone(),
                headline: format!("{} {}", dir.to_ascii_uppercase(), path),
                subline: summary,
                status_badge: badge,
                status_ok: ok,
                is_409,
                is_alarm: false,
                duration_ms: elapsed_ms,
                cwd: String::new(),
                stdout: String::new(),
                stderr: String::new(),
                git_status: String::new(),
                detail_text: serde_json::to_string_pretty(val).unwrap_or_default(),
            }
        }
        ShadowEventKind::SteeringAudit => {
            let data = val.get("data").unwrap_or(val);
            let action = data
                .get("action")
                .or_else(|| val.get("action"))
                .or_else(|| val.get("sse_event"))
                .and_then(|v| v.as_str())
                .unwrap_or("audit_event");
            let tier = data.get("tier").or_else(|| val.get("tier")).and_then(|v| v.as_i64());
            let detail = val
                .get("detail")
                .or_else(|| data.get("detail"))
                .or_else(|| data.get("label"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let is_409 = action.contains("409") || detail.contains("409");
            let is_alarm = action == "auto_loop_alarm_pause";

            let (badge, ok) = if is_409 {
                ("409 BLOCKED".to_string(), Some(false))
            } else if is_alarm {
                ("T3 LOOP ALARM".to_string(), Some(false))
            } else if let Some(t) = tier {
                (format!("TIER {t}"), Some(t < 3))
            } else {
                ("AUDIT".to_string(), Some(true))
            };

            let sub = if is_alarm {
                let rep = data.get("rep_ratio").and_then(|v| v.as_f64()).map(|r| format!("{:.0}%", r * 100.0)).unwrap_or_else(|| "--".into());
                let m = data.get("max_motif").and_then(|v| v.as_u64()).map(|x| format!("{x}×")).unwrap_or_else(|| "--".into());
                let h = data.get("mean_entropy_bits").and_then(|v| v.as_f64()).map(|x| format!("{x:.2}b")).unwrap_or_else(|| "--".into());
                format!("Two-Clocks auto-pause · rep {rep} · motif {m} · H {h}")
            } else {
                detail.to_string()
            };

            ShadowEntry {
                id: 0,
                kind,
                ts_utc,
                ts_ms,
                turn_id,
                headline: action.to_string(),
                subline: sub,
                status_badge: badge,
                status_ok: ok,
                is_409,
                is_alarm,
                duration_ms: None,
                cwd: String::new(),
                stdout: String::new(),
                stderr: String::new(),
                git_status: String::new(),
                detail_text: serde_json::to_string_pretty(val).unwrap_or_default(),
            }
        }
    }
}

pub fn parse_manifest(val: &serde_json::Value) -> SandboxManifest {
    let git_obj = val.get("post_git_diff");
    SandboxManifest {
        stage: val.get("stage").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        tool_scope: val.get("tool_scope").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        source_dir: val.get("source_dir").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        cow_dir: val.get("cow_dir").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        archive_dir: val.get("archive_dir").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        storage_tier: val.get("storage_tier").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        image: val.get("image").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        cow_clone_ms: val.get("cow_clone_ms").and_then(|v| v.as_f64()),
        secret_denylist_count: val.get("secret_denylist_count").and_then(|v| v.as_u64()).map(|n| n as u32),
        cow_cleaned: val.get("cow_cleaned").and_then(|v| v.as_bool()),
        allow_localhost: val.get("allow_localhost").and_then(|v| v.as_bool()),
        exit_code: val.get("exit_code").and_then(|v| v.as_i64()).map(|n| n as i32),
        elapsed_sec: val.get("elapsed_sec").and_then(|v| v.as_f64()),
        post_git_status: git_obj.and_then(|g| g.get("status_short")).and_then(|v| v.as_str()).unwrap_or("").to_string(),
        post_git_diff: git_obj.and_then(|g| g.get("diff")).and_then(|v| v.as_str()).unwrap_or("").to_string(),
        stdout_preview: val.get("stdout_preview").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        stderr_preview: val.get("stderr_preview").and_then(|v| v.as_str()).unwrap_or("").to_string(),
    }
}

/// Scans `/Volumes/LaCie/qwen4-mechinterp-logs/sessions/` and `logs/spool/` for archived sessions,
/// skipping macOS exFAT AppleDouble (`._*`) & dotfiles cleanly, newest first!
pub fn scan_archived_sessions() -> Vec<ArchivedSessionRef> {
    let mut out = Vec::new();
    let roots = [
        (PathBuf::from("/Volumes/LaCie/qwen4-mechinterp-logs/sessions"), "lacie_exfat"),
        (crate::resolve_default_path("logs/spool"), "local_nvme_spool"),
    ];
    for (root, tier) in roots {
        let Ok(dates) = fs::read_dir(&root) else { continue };
        for d_ent in dates.flatten() {
            let d_path = d_ent.path();
            let Some(d_name) = d_path.file_name().and_then(|s| s.to_str()) else { continue };
            if d_name.starts_with('.') || !d_path.is_dir() {
                continue;
            }
            let Ok(sessions) = fs::read_dir(&d_path) else { continue };
            for s_ent in sessions.flatten() {
                let s_path = s_ent.path();
                let Some(s_name) = s_path.file_name().and_then(|s| s.to_str()) else { continue };
                if s_name.starts_with('.') || !s_path.is_dir() {
                    continue;
                }
                out.push(ArchivedSessionRef {
                    date_dir: d_name.to_string(),
                    session_id: s_name.to_string(),
                    has_manifest: s_path.join("sandbox_manifest.json").is_file(),
                    archive_dir: s_path,
                    storage_tier: tier.to_string(),
                });
            }
        }
    }
    out.sort_by(|a, b| b.date_dir.cmp(&a.date_dir).then_with(|| b.session_id.cmp(&a.session_id)));
    out.truncate(48);
    out
}

fn pid_is_alive(pid: Option<u32>) -> bool {
    let Some(p) = pid else {
        // Legacy v1 pointers without `pid` remain accepted
        return true;
    };
    if p == 0 {
        return false;
    }
    #[cfg(unix)]
    {
        std::process::Command::new("kill")
            .args(["-0", &p.to_string()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn read_active_pointer() -> Option<ActiveSessionPointer> {
    let candidates = [
        crate::resolve_default_path("logs/active_session.json"),
        PathBuf::from("/Volumes/LaCie/qwen4-mechinterp-logs/active_session.json"),
    ];
    for p in candidates {
        if let Ok(raw) = fs::read_to_string(&p) {
            if let Ok(ptr) = serde_json::from_str::<ActiveSessionPointer>(&raw) {
                if !ptr.archive_dir.is_empty() {
                    if ptr.status == "active" && !pid_is_alive(ptr.pid) {
                        continue; // Ignore stale pointer whose owning process died
                    }
                    return Some(ptr);
                }
            }
        }
    }
    None
}

fn tail_jsonl_file(path: &Path, offset: &mut u64, kind: ShadowEventKind) -> Vec<ShadowEntry> {
    let mut out = Vec::new();
    let Ok(mut f) = File::open(path) else { return out };
    let Ok(meta) = f.metadata() else { return out };
    let len = meta.len();
    if len < *offset {
        *offset = 0; // truncated/replaced
    }
    if len == *offset {
        return out;
    }
    if f.seek(SeekFrom::Start(*offset)).is_err() {
        return out;
    }
    let mut buf = Vec::new();
    if f.read_to_end(&mut buf).is_err() {
        return out;
    }
    // Only consume up to the last newline so partial writes never corrupt parsing
    let Some(last_nl) = buf.iter().rposition(|&b| b == b'\n') else {
        return out;
    };
    *offset += (last_nl + 1) as u64;
    let slice = String::from_utf8_lossy(&buf[..=last_nl]);
    for line in slice.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            out.push(parse_shadow_record(kind, &val));
        }
    }
    out
}

fn build_shadow_sse_request(host_port: &str, token: Option<&str>) -> String {
    let mut req = format!(
        "GET /shadow/stream HTTP/1.1\r\nHost: {host_port}\r\nAccept: text/event-stream\r\nConnection: keep-alive\r\n"
    );
    if let Some(tok) = token.filter(|t| !t.is_empty()) {
        req.push_str(&format!("X-Shadow-Token: {tok}\r\n"));
    }
    req.push_str("\r\n");
    req
}

fn spawn_proxy_sse_tap(
    proxy_url: String,
    shadow_token: Option<String>,
    expected_session: String,
    shadow_state: Arc<Mutex<ShadowState>>,
    stop: Arc<AtomicBool>,
    repaint_ctx: Arc<Mutex<Option<egui::Context>>>,
) {
    thread::spawn(move || {
        let host_port = proxy_url
            .trim_start_matches("http://")
            .trim_start_matches("https://")
            .trim_end_matches('/')
            .to_string();
        let Ok(mut stream) = TcpStream::connect(&host_port) else { return };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let req = build_shadow_sse_request(&host_port, shadow_token.as_deref());
        if stream.write_all(req.as_bytes()).is_err() {
            return;
        }
        let mut rdr = BufReader::new(stream);
        // Consume HTTP response headers
        let mut status_line = String::new();
        if rdr.read_line(&mut status_line).unwrap_or(0) == 0 || !status_line.contains("200") {
            return;
        }
        loop {
            let mut h = String::new();
            if rdr.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" || h == "\n" {
                break;
            }
        }
        {
            let mut g = lock_state(&shadow_state);
            if g.session_id == expected_session && g.auto_follow {
                g.source_mode = "SSE PROXY".into();
                g.bump_rev();
            }
        }
        let mut ev_name = String::new();
        let mut data_buf = String::new();
        while !stop.load(Ordering::Relaxed) {
            {
                let g = lock_state(&shadow_state);
                if !g.auto_follow || g.session_id != expected_session {
                    break;
                }
            }
            let mut line = String::new();
            match rdr.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    let tr = line.trim_end_matches(&['\r', '\n'][..]);
                    if tr.is_empty() {
                        if !data_buf.is_empty() {
                            let kind_opt = match ev_name.as_str() {
                                "tool_shell_shadow" => Some(ShadowEventKind::ShellTool),
                                "http_wire" => Some(ShadowEventKind::HttpWire),
                                "steering_audit" => Some(ShadowEventKind::SteeringAudit),
                                _ => None,
                            };
                            if let Some(kind) = kind_opt {
                                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&data_buf) {
                                    let entry = parse_shadow_record(kind, &val);
                                    lock_state(&shadow_state).push_entry(entry);
                                    if let Some(c) = lock_state(&repaint_ctx).as_ref() {
                                        c.request_repaint();
                                    }
                                }
                            }
                        }
                        ev_name.clear();
                        data_buf.clear();
                    } else if let Some(ev) = tr.strip_prefix("event:") {
                        ev_name = ev.trim().to_string();
                    } else if let Some(d) = tr.strip_prefix("data:") {
                        if !data_buf.is_empty() {
                            data_buf.push('\n');
                        }
                        data_buf.push_str(d.trim_start());
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock || e.kind() == std::io::ErrorKind::TimedOut => {
                    continue;
                }
                Err(_) => break,
            }
        }
    });
}

/// Starts the live Black-Box Shadowing discovery & tail worker:
/// - Auto-discovers active sessions via `logs/active_session.json` (+ LaCie mirror)
/// - Connects to `shadow_wire_proxy.py` `GET /shadow/stream` when active AND tails JSONL files by byte offset every 250ms
/// - Supports switching to any archived session on `/Volumes/LaCie` or `logs/spool/`, or pre-loading `--replay` / `--demo`!
pub fn spawn_shadow_worker(
    shadow_state: Arc<Mutex<ShadowState>>,
    stop: Arc<AtomicBool>,
    repaint_ctx: Arc<Mutex<Option<egui::Context>>>,
    demo_mode: bool,
    initial_replay_dir: Option<PathBuf>,
) {
    thread::spawn(move || {
        if demo_mode {
            populate_demo_shadow(&shadow_state, &repaint_ctx, &stop);
            return;
        }

        if let Some(rdir) = initial_replay_dir {
            let dir = if rdir.is_dir() {
                rdir
            } else {
                rdir.parent().map(Path::to_path_buf).unwrap_or(rdir)
            };
            let mut g = lock_state(&shadow_state);
            g.auto_follow = false;
            g.selected_archive_dir = Some(dir);
            g.bump_rev();
        }

        let mut cur_dir = PathBuf::new();
        let mut http_off: u64 = 0;
        let mut shell_off: u64 = 0;
        let mut audit_off: u64 = 0;
        let mut manifest_mtime: Option<SystemTime> = None;
        let mut sse_started_for: String = String::new();
        let mut scan_tick: u32 = 0;

        while !stop.load(Ordering::Relaxed) {
            if scan_tick % 12 == 0 {
                let sessions = scan_archived_sessions();
                let mut g = lock_state(&shadow_state);
                if g.available_sessions != sessions {
                    g.available_sessions = sessions;
                    g.bump_rev();
                }
            }
            scan_tick = scan_tick.wrapping_add(1);

            let (auto_follow, manual_dir) = {
                let g = lock_state(&shadow_state);
                (g.auto_follow, g.selected_archive_dir.clone())
            };

            let target_dir_opt: Option<(PathBuf, String, String, String, String, Option<String>, Option<String>, &str)> = if !auto_follow {
                manual_dir.map(|d| {
                    let sid = d.file_name().and_then(|s| s.to_str()).unwrap_or("archive").to_string();
                    let tier = if d.to_string_lossy().contains("LaCie") { "lacie_exfat" } else { "local_nvme_spool" }.to_string();
                    (d, sid, "archive".to_string(), tier, String::new(), None, None, "ARCHIVE")
                })
            } else if let Some(ptr) = read_active_pointer() {
                Some((
                    PathBuf::from(&ptr.archive_dir),
                    ptr.session_id,
                    if ptr.status.is_empty() { "active".into() } else { ptr.status },
                    ptr.storage_tier,
                    ptr.started_utc,
                    ptr.shadow_proxy_url,
                    ptr.shadow_token,
                    "FILE TAIL",
                ))
            } else {
                None
            };

            if let Some((dir, sid, status, tier, started, proxy_url, shadow_token, mode)) = target_dir_opt {
                if dir != cur_dir {
                    cur_dir = dir.clone();
                    http_off = 0;
                    shell_off = 0;
                    audit_off = 0;
                    manifest_mtime = None;
                    lock_state(&shadow_state).reset_session(
                        sid.clone(),
                        status.clone(),
                        tier.clone(),
                        dir.to_string_lossy().to_string(),
                        started,
                        proxy_url.clone(),
                        mode,
                    );
                    if let Some(c) = lock_state(&repaint_ctx).as_ref() {
                        c.request_repaint();
                    }
                } else {
                    let mut g = lock_state(&shadow_state);
                    if g.status != status || g.shadow_proxy_url != proxy_url {
                        g.status = status.clone();
                        g.shadow_proxy_url = proxy_url.clone();
                        g.bump_rev();
                        if let Some(c) = lock_state(&repaint_ctx).as_ref() {
                            c.request_repaint();
                        }
                    }
                }

                // Launch authenticated live SSE push listener if shadow_wire_proxy.py is active on this session!
                if auto_follow && status == "active" {
                    if let Some(purl) = proxy_url.as_ref().filter(|s| !s.is_empty()) {
                        let key = format!("{sid}@{purl}");
                        if sse_started_for != key {
                            sse_started_for = key;
                            spawn_proxy_sse_tap(
                                purl.clone(),
                                shadow_token.clone(),
                                sid.clone(),
                                Arc::clone(&shadow_state),
                                Arc::clone(&stop),
                                Arc::clone(&repaint_ctx),
                            );
                        }
                    }
                }

                // Always tail JSONL files by byte offset (250ms) — guarantees live capture even without proxy!
                let mut new_entries = Vec::new();
                new_entries.extend(tail_jsonl_file(&cur_dir.join("tool_shell_shadow.jsonl"), &mut shell_off, ShadowEventKind::ShellTool));
                new_entries.extend(tail_jsonl_file(&cur_dir.join("http_wire.jsonl"), &mut http_off, ShadowEventKind::HttpWire));
                new_entries.extend(tail_jsonl_file(&cur_dir.join("steering_audit.jsonl"), &mut audit_off, ShadowEventKind::SteeringAudit));
                new_entries.sort_by(|a, b| a.ts_utc.cmp(&b.ts_utc));

                let mut changed = false;
                if !new_entries.is_empty() {
                    let mut g = lock_state(&shadow_state);
                    for e in new_entries {
                        g.push_entry(e);
                    }
                    changed = true;
                }

                // Check sandbox_manifest.json for creation / update
                let mpath = cur_dir.join("sandbox_manifest.json");
                if let Ok(meta) = fs::metadata(&mpath) {
                    let mtime = meta.modified().ok();
                    if mtime != manifest_mtime {
                        if let Ok(raw) = fs::read_to_string(&mpath) {
                            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                                manifest_mtime = mtime;
                                let mut g = lock_state(&shadow_state);
                                g.manifest = Some(parse_manifest(&val));
                                g.bump_rev();
                                changed = true;
                            }
                        }
                    }
                }

                if changed {
                    if let Some(c) = lock_state(&repaint_ctx).as_ref() {
                        c.request_repaint();
                    }
                }
            } else if !cur_dir.as_os_str().is_empty() {
                cur_dir.clear();
                let mut g = lock_state(&shadow_state);
                g.status = "idle".into();
                g.source_mode = "IDLE".into();
                g.bump_rev();
            }

            thread::sleep(Duration::from_millis(250));
        }
    });
}

fn format_demo_utc(ms: i64) -> String {
    let secs = (ms / 1000).rem_euclid(86400);
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    let frac = ms.rem_euclid(1000);
    format!("2026-12-21T{h:02}:{m:02}:{s:02}.{frac:03}Z")
}

fn populate_demo_shadow(
    shadow_state: &Arc<Mutex<ShadowState>>,
    repaint_ctx: &Arc<Mutex<Option<egui::Context>>>,
    stop: &Arc<AtomicBool>,
) {
    let sessions = scan_archived_sessions();
    {
        let mut g = lock_state(shadow_state);
        g.available_sessions = sessions;
        g.reset_session(
            "qwen-2026-12-21T04-23-11Z-demo".into(),
            "active".into(),
            "lacie_exfat".into(),
            "/Volumes/LaCie/qwen4-mechinterp-logs/sessions/2026-12-21/qwen-demo".into(),
            "2026-12-21T04:23:11.000Z".into(),
            Some("http://127.0.0.1:18450".into()),
            "DEMO",
        );
        g.manifest = Some(SandboxManifest {
            stage: "stage2_narrow_sandbox".into(),
            tool_scope: "narrow_sandbox".into(),
            source_dir: "/Volumes/External NVMe/Development/qwen4-mechinterp".into(),
            cow_dir: "/Volumes/External NVMe/Sandboxes/qwen-demo".into(),
            archive_dir: "/Volumes/LaCie/qwen4-mechinterp-logs/sessions/2026-12-21/qwen-demo".into(),
            storage_tier: "lacie_exfat".into(),
            image: String::new(),
            cow_clone_ms: Some(14.2),
            secret_denylist_count: Some(14),
            cow_cleaned: Some(true),
            allow_localhost: Some(true),
            exit_code: Some(0),
            elapsed_sec: Some(3.84),
            post_git_status: " M src/kv_barrier.metal\n".into(),
            post_git_diff: "diff --git a/src/kv_barrier.metal b/src/kv_barrier.metal\n@@ -42,3 +42,4 @@\n+threadgroup_barrier(mem_flags::mem_device);\n".into(),
            stdout_preview: "running 8 tests ... ok\n".into(),
            stderr_preview: String::new(),
        });
    }

    let script: &[(ShadowEventKind, &str, &str, &str, Option<bool>, bool, bool, Option<f64>, &str, &str)] = &[
        (
            ShadowEventKind::HttpWire,
            "REQUEST /v1/chat/completions",
            "4 msgs · 2 tools · sys:46010eed9a12b4c8",
            "REQ",
            None, false, false, None, "", "",
        ),
        (
            ShadowEventKind::ShellTool,
            "git status -s",
            "scope:narrow_sandbox · shell_shadow_shim · /Sandboxes/qwen-demo",
            "EXIT 0",
            Some(true), false, false, Some(11.4), " M src/kv_barrier.metal\n", "",
        ),
        (
            ShadowEventKind::HttpWire,
            "RESPONSE /v1/chat/completions",
            "<think> + SSE · 2,418 B",
            "200 OK",
            Some(true), false, false, Some(642.5), "", "",
        ),
        (
            ShadowEventKind::SteeringAudit,
            "tool_scope_conflict_409",
            "409 Conflict (shadow proxy): active steering lease has tool_scope='read_only' — non-read-only tool 'bash' rejected.",
            "409 BLOCKED",
            Some(false), true, false, None, "", "",
        ),
        (
            ShadowEventKind::ShellTool,
            "cargo test --quiet",
            "scope:narrow_sandbox · shell_shadow_shim · /Sandboxes/qwen-demo",
            "EXIT 0",
            Some(true), false, false, Some(482.1), "test result: ok. 8 passed; 0 failed\n", "",
        ),
        (
            ShadowEventKind::SteeringAudit,
            "auto_loop_alarm_pause",
            "Two-Clocks auto-pause · rep 93% · motif 16× · H 0.12b",
            "T3 LOOP ALARM",
            Some(false), false, true, None, "", "",
        ),
    ];

    let mut step = 0usize;
    while !stop.load(Ordering::Relaxed) {
        let (kind, head, sub, badge, ok, is_409, is_alarm, dur, out, err) = script[step % script.len()];
        let now = now_epoch_ms();
        let entry = ShadowEntry {
            id: 0,
            kind,
            ts_utc: format_demo_utc(now),
            ts_ms: Some(now),
            turn_id: format!("turn-{:04}", (step / 2) + 1),
            headline: head.to_string(),
            subline: sub.to_string(),
            status_badge: badge.to_string(),
            status_ok: ok,
            is_409,
            is_alarm,
            duration_ms: dur,
            cwd: "/Volumes/External NVMe/Sandboxes/qwen-demo".into(),
            stdout: out.to_string(),
            stderr: err.to_string(),
            git_status: if matches!(kind, ShadowEventKind::ShellTool) { "M src/kv_barrier.metal".into() } else { String::new() },
            detail_text: format!("{{\"demo\": true, \"step\": {}, \"headline\": {:?}}}", step + 1, head),
        };
        lock_state(shadow_state).push_entry(entry);
        if let Some(c) = lock_state(repaint_ctx).as_ref() {
            c.request_repaint();
        }
        step += 1;
        for _ in 0..18 {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            thread::sleep(Duration::from_millis(120));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_iso8601_utc_to_epoch_ms() {
        assert_eq!(parse_iso_utc_ms("1970-01-01T00:00:00.000Z"), Some(0));
        assert_eq!(parse_iso_utc_ms("1970-01-01T00:00:01.250Z"), Some(1250));
        assert_eq!(parse_iso_utc_ms("2026-12-21T04:23:11.500Z"), Some(1797826991500));
        assert_eq!(parse_iso_utc_ms("not-a-timestamp"), None);
    }

    #[test]
    fn parses_shell_http_and_loop_alarm_shadow_records() {
        let sh = serde_json::json!({
            "ts_utc": "2026-12-21T04:23:11.500Z",
            "turn_id": "turn-0001",
            "tool_scope": "narrow_sandbox",
            "argv": ["cargo", "test"],
            "cwd_after": "/tmp/cow",
            "exit_code": 0,
            "duration_ms": 123.4,
            "stdout": "ok\n",
            "stderr": "",
            "git_status_short": "M src/ui.rs"
        });
        let e1 = parse_shadow_record(ShadowEventKind::ShellTool, &sh);
        assert_eq!(e1.headline, "cargo test");
        assert_eq!(e1.status_badge, "EXIT 0");
        assert_eq!(e1.status_ok, Some(true));
        assert_eq!(e1.ts_ms, Some(1797826991500));

        let http409 = serde_json::json!({
            "ts_utc": "2026-12-21T04:23:12.000Z",
            "turn_id": "turn-0002",
            "direction": "error",
            "path": "/v1/chat/completions",
            "http_status": 409,
            "body": "conflict"
        });
        let e2 = parse_shadow_record(ShadowEventKind::HttpWire, &http409);
        assert!(e2.is_409);
        assert_eq!(e2.status_badge, "409 CONFLICT");

        let alarm = serde_json::json!({
            "ts_utc": "2026-12-21T04:23:13.000Z",
            "action": "auto_loop_alarm_pause",
            "tier": 3,
            "rep_ratio": 0.934,
            "max_motif": 16,
            "mean_entropy_bits": 0.12
        });
        let e3 = parse_shadow_record(ShadowEventKind::SteeringAudit, &alarm);
        assert!(e3.is_alarm);
        assert!(e3.subline.contains("93%"));

        let req = build_shadow_sse_request("127.0.0.1:18450", Some("tok_test_123"));
        assert!(req.contains("X-Shadow-Token: tok_test_123\r\n"));
        let req_no_tok = build_shadow_sse_request("127.0.0.1:18450", None);
        assert!(!req_no_tok.contains("X-Shadow-Token:"));

        let sse_assembled = serde_json::json!({
            "ts_utc": "2026-12-21T04:23:14.000Z",
            "turn_id": "turn-0003",
            "direction": "response",
            "path": "/v1/chat/completions",
            "http_status": 200,
            "meta": { "elapsed_ms": 1420.5, "is_sse": true, "assembled_from_sse": true },
            "body": {
                "assembled_from_sse": true,
                "raw_sse_bytes": 49152,
                "reasoning_content": "checking the archive schema...",
                "content": "Sharded telemetry verified cleanly!",
                "tool_calls": [{ "id": "tc_1", "type": "function", "function": { "name": "qwen_interocept", "arguments": "{}" } }],
                "usage": { "completion_tokens": 256 }
            }
        });
        let e4 = parse_shadow_record(ShadowEventKind::HttpWire, &sse_assembled);
        assert_eq!(e4.status_badge, "200 OK");
        assert!(e4.subline.contains("SSE"));
        assert!(e4.subline.contains("<think>"));
        assert!(e4.subline.contains("1 tool_calls"));
        assert!(e4.subline.contains("256 tok"));
        assert!(e4.subline.contains("48.0 KB raw"));

        assert!(pid_is_alive(Some(std::process::id())));
        assert!(!pid_is_alive(Some(0)));
        assert!(pid_is_alive(None));
    }
}
