use crate::kiroku::{archive_delta_to_kiroku, build_live_system_prompt, KirokuBootInfo};
use crate::types::{
    lock_state, now_epoch_ms, ChatMessage, ReliefEvent, ScopeState, SteeringState, StreamedToken,
    TelemetryEvent, TelemetryHello, MAX_CHAT_HISTORY, MAX_CHAT_TOKENS,
};
use eframe::egui;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Byte-level HTTP/1.1 Transfer-Encoding: chunked decoder.
/// Safely reassembles multi-byte UTF-8 sequences (emoji/CJK) split across chunk boundaries without panicking!
pub fn decode_chunked_bytes(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0usize;
    while i < raw.len() {
        let Some(rel) = find_bytes(&raw[i..], b"\r\n") else {
            break;
        };
        let size_line = String::from_utf8_lossy(&raw[i..i + rel]);
        let size_str = size_line.trim().split(';').next().unwrap_or("0");
        let Ok(sz) = usize::from_str_radix(size_str, 16) else {
            break;
        };
        i += rel + 2;
        if sz == 0 || i + sz > raw.len() {
            break;
        }
        out.extend_from_slice(&raw[i..i + sz]);
        i += sz;
        if raw.get(i..i + 2) == Some(b"\r\n") {
            i += 2;
        }
    }
    out
}

pub fn http_request(
    upstream: &str,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    timeout_secs: u64,
) -> Result<(u16, String), String> {
    let mut stream = TcpStream::connect(upstream).map_err(|e| format!("connect {upstream}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(timeout_secs)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

    let b = body.unwrap_or(&[]);
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {upstream}\r\nConnection: close\r\nContent-Length: {}\r\n",
        b.len()
    );
    if !b.is_empty() {
        req.push_str("Content-Type: application/json\r\n");
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    if !b.is_empty() {
        stream.write_all(b).map_err(|e| e.to_string())?;
    }

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).map_err(|e| e.to_string())?;
    let Some(sep) = find_bytes(&raw, b"\r\n\r\n") else {
        return Err("malformed HTTP response".into());
    };
    let head_str = String::from_utf8_lossy(&raw[..sep]);
    let body_bytes = &raw[sep + 4..];

    let status = head_str
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(502);

    let is_chunked = head_str.to_ascii_lowercase().contains("transfer-encoding: chunked");
    let decoded = if is_chunked {
        let joined = decode_chunked_bytes(body_bytes);
        String::from_utf8_lossy(&joined).into_owned()
    } else {
        String::from_utf8_lossy(body_bytes).into_owned()
    };
    Ok((status, decoded))
}

/// Byte-accurate streaming SSE line reader:
/// - Buffers raw `Vec<u8>` so multi-byte UTF-8 sequences split across TCP reads NEVER corrupt into U+FFFD!
/// - Preserves partial lines across `WouldBlock`/`TimedOut` so stalls NEVER desynchronize the stream!
struct ChunkedLineReader {
    reader: BufReader<TcpStream>,
    chunked: bool,
    chunk_rem: usize,
    pending_crlf: usize,
    pending_sz_line: Vec<u8>,
    raw_buf: Vec<u8>,
    eof: bool,
}

impl ChunkedLineReader {
    fn connect_sse(upstream: &str, method: &str, path: &str, body: Option<&[u8]>) -> Result<(u16, Self), String> {
        let mut stream = TcpStream::connect(upstream).map_err(|e| format!("connect {upstream}: {e}"))?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

        let b = body.unwrap_or(&[]);
        let mut req = format!(
            "{method} {path} HTTP/1.1\r\nHost: {upstream}\r\nAccept: text/event-stream\r\nConnection: close\r\n"
        );
        if !b.is_empty() {
            req.push_str(&format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n",
                b.len()
            ));
        }
        req.push_str("\r\n");
        stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
        if !b.is_empty() {
            stream.write_all(b).map_err(|e| e.to_string())?;
        }
        let _ = stream.flush();

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader.read_line(&mut status_line).map_err(|e| e.to_string())?;
        let status = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|c| c.parse::<u16>().ok())
            .unwrap_or(502);

        let mut chunked = false;
        loop {
            let mut h = String::new();
            let n = reader.read_line(&mut h).map_err(|e| e.to_string())?;
            if n == 0 || h == "\r\n" || h == "\n" {
                break;
            }
            if h.to_ascii_lowercase().contains("transfer-encoding: chunked") {
                chunked = true;
            }
        }

        Ok((
            status,
            Self {
                reader,
                chunked,
                chunk_rem: 0,
                pending_crlf: 0,
                pending_sz_line: Vec::new(),
                raw_buf: Vec::with_capacity(4096),
                eof: false,
            },
        ))
    }

    fn next_line(&mut self) -> Result<Option<String>, String> {
        loop {
            if let Some(nl) = self.raw_buf.iter().position(|&b| b == b'\n') {
                let mut line_bytes = self.raw_buf[..nl].to_vec();
                self.raw_buf.drain(..=nl);
                if line_bytes.last() == Some(&b'\r') {
                    line_bytes.pop();
                }
                return Ok(Some(String::from_utf8_lossy(&line_bytes).into_owned()));
            }
            if self.eof {
                if !self.raw_buf.is_empty() {
                    let rem = std::mem::take(&mut self.raw_buf);
                    return Ok(Some(String::from_utf8_lossy(&rem).into_owned()));
                }
                return Err("eof".into());
            }

            if self.chunked {
                // Drain trailing CRLF from previous chunk without losing sync on timeout
                while self.pending_crlf > 0 {
                    let mut b = [0u8; 2];
                    let want = self.pending_crlf.min(2);
                    match self.reader.read(&mut b[..want]) {
                        Ok(0) => {
                            self.eof = true;
                            self.pending_crlf = 0;
                        }
                        Ok(n) => {
                            self.pending_crlf -= n;
                        }
                        Err(e)
                            if e.kind() == std::io::ErrorKind::WouldBlock
                                || e.kind() == std::io::ErrorKind::TimedOut =>
                        {
                            return Ok(None);
                        }
                        Err(e) => return Err(e.to_string()),
                    }
                }

                if self.chunk_rem == 0 {
                    match self.reader.read_until(b'\n', &mut self.pending_sz_line) {
                        Ok(0) => {
                            self.eof = true;
                            continue;
                        }
                        Ok(_) => {
                            if !self.pending_sz_line.ends_with(b"\n") {
                                // Partial line before EOF or interrupt; keep waiting
                                return Ok(None);
                            }
                            let line = String::from_utf8_lossy(&self.pending_sz_line);
                            let trimmed = line.trim().split(';').next().unwrap_or("").to_string();
                            self.pending_sz_line.clear();
                            if trimmed.is_empty() {
                                continue;
                            }
                            let sz = usize::from_str_radix(&trimmed, 16)
                                .map_err(|_| format!("bad chunk size: {trimmed}"))?;
                            if sz == 0 {
                                self.eof = true;
                                continue;
                            }
                            self.chunk_rem = sz;
                        }
                        Err(e)
                            if e.kind() == std::io::ErrorKind::WouldBlock
                                || e.kind() == std::io::ErrorKind::TimedOut =>
                        {
                            // pending_sz_line retains any partial bytes already read!
                            return Ok(None);
                        }
                        Err(e) => return Err(e.to_string()),
                    }
                }

                let to_read = self.chunk_rem.min(4096);
                let mut tmp = [0u8; 4096];
                match self.reader.read(&mut tmp[..to_read]) {
                    Ok(0) => {
                        self.eof = true;
                    }
                    Ok(n) => {
                        self.chunk_rem -= n;
                        self.raw_buf.extend_from_slice(&tmp[..n]);
                        if self.chunk_rem == 0 {
                            self.pending_crlf = 2;
                        }
                    }
                    Err(e)
                        if e.kind() == std::io::ErrorKind::WouldBlock
                            || e.kind() == std::io::ErrorKind::TimedOut =>
                    {
                        return Ok(None);
                    }
                    Err(e) => return Err(e.to_string()),
                }
            } else {
                let mut tmp = [0u8; 4096];
                match self.reader.read(&mut tmp) {
                    Ok(0) => {
                        self.eof = true;
                    }
                    Ok(n) => {
                        self.raw_buf.extend_from_slice(&tmp[..n]);
                    }
                    Err(e)
                        if e.kind() == std::io::ErrorKind::WouldBlock
                            || e.kind() == std::io::ErrorKind::TimedOut =>
                    {
                        return Ok(None);
                    }
                    Err(e) => return Err(e.to_string()),
                }
            }
        }
    }
}

fn apply_steering_json(s: &str, state: &Arc<Mutex<ScopeState>>, ctx_label: &str) {
    match serde_json::from_str::<SteeringState>(s) {
        Ok(st) => {
            let mut g = lock_state(state);
            g.apply_steering_state(st);
            g.last_steering_err = None;
            g.kill_pending = false;
        }
        Err(e) => {
            let snippet: String = s.chars().take(120).collect();
            let mut g = lock_state(state);
            g.last_steering_err = Some(format!("{ctx_label} parse error: {e} (body: {snippet})"));
            g.kill_pending = false;
            g.bump_rev();
        }
    }
}

pub fn spawn_telemetry_worker(
    upstream: String,
    state: Arc<Mutex<ScopeState>>,
    stop: Arc<AtomicBool>,
    repaint_ctx: Arc<Mutex<Option<egui::Context>>>,
) {
    thread::spawn(move || {
        let mut backoff_ms: u64 = 250;
        let mut attempt: u64 = 0;

        while !stop.load(Ordering::Relaxed) {
            if let Ok((200, s)) = http_request(&upstream, "GET", "/steering-vector", None, 5) {
                apply_steering_json(&s, &state, "GET /steering-vector");
            }

            let mut received_any_frame = false;
            match ChunkedLineReader::connect_sse(&upstream, "GET", "/telemetry/stream", None) {
                Ok((200, mut rdr)) => {
                    {
                        let mut g = lock_state(&state);
                        g.upstream_connected = true;
                        g.status_msg = format!("LIVE SSE {upstream}");
                        g.bump_rev();
                    }
                    request_repaint(&repaint_ctx);

                    let mut cur_event = String::from("message");
                    let mut cur_data = String::new();

                    while !stop.load(Ordering::Relaxed) {
                        match rdr.next_line() {
                            Ok(Some(line)) => {
                                if line.is_empty() {
                                    if !cur_data.is_empty() {
                                        received_any_frame = true;
                                        backoff_ms = 250;
                                        attempt = 0;
                                        handle_sse_frame(&cur_event, &cur_data, &state);
                                        request_repaint(&repaint_ctx);
                                    }
                                    cur_event = String::from("message");
                                    cur_data.clear();
                                } else if let Some(ev) = line.strip_prefix("event:") {
                                    cur_event = ev.trim().to_string();
                                } else if let Some(d) = line.strip_prefix("data:") {
                                    if !cur_data.is_empty() {
                                        cur_data.push('\n');
                                    }
                                    cur_data.push_str(d.trim_start());
                                }
                            }
                            Ok(None) => {}
                            Err(_) => break,
                        }
                    }
                }
                Ok((code, _)) => {
                    let mut g = lock_state(&state);
                    g.upstream_connected = false;
                    g.status_msg = format!("HTTP {code} on {upstream}/telemetry/stream");
                    g.bump_rev();
                    request_repaint(&repaint_ctx);
                }
                Err(_) => {
                    let mut g = lock_state(&state);
                    g.upstream_connected = false;
                    g.status_msg = format!("OFFLINE {upstream} (retry in {:.1}s)", backoff_ms as f32 / 1000.0);
                    g.bump_rev();
                    request_repaint(&repaint_ctx);
                }
            }

            // Exponential backoff 250ms -> 30s with deterministic jitter; resets on first live frame!
            if !received_any_frame {
                attempt = attempt.saturating_add(1);
                let jitter = (attempt.wrapping_mul(137) % 180) as u64;
                let sleep_total = (backoff_ms + jitter).min(30_000);
                let slices = (sleep_total / 100).max(1);
                for _ in 0..slices {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    thread::sleep(Duration::from_millis(100));
                }
                backoff_ms = (backoff_ms.saturating_mul(2)).min(30_000);
            } else {
                for _ in 0..3 {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    thread::sleep(Duration::from_millis(100));
                }
            }
        }
    });
}

fn handle_sse_frame(event: &str, data: &str, state: &Arc<Mutex<ScopeState>>) {
    match event {
        "hello" => {
            if let Ok(hello) = serde_json::from_str::<TelemetryHello>(data) {
                let mut g = lock_state(state);
                g.basis_loaded = hello.basis_loaded;
                g.n_emotions = hello.n_emotions;
                g.subscribers = hello.subscribers;
                if let Some(st) = hello.steering {
                    if !st.updated_at_utc.is_empty()
                        || st.active
                        || st.lease.active
                        || !st.audit_recent.is_empty()
                    {
                        g.apply_steering_state(st);
                    }
                }
                if g.wave.is_empty() {
                    // Replay historical recent events WITHOUT incrementing total_events, then set exact server total!
                    for ev in hello.recent {
                        g.push_event_replayed(ev);
                    }
                }
                g.total_events = hello.events_emitted;
                g.bump_rev();
            }
        }
        "steering" => {
            apply_steering_json(data, state, "SSE steering");
        }
        "relief" => {
            if let Ok(rev) = serde_json::from_str::<ReliefEvent>(data) {
                let mut g = lock_state(state);
                g.push_relief(rev);
            }
        }
        "token" | _ => {
            if let Ok(ev) = serde_json::from_str::<TelemetryEvent>(data) {
                let mut g = lock_state(state);
                g.push_event(ev);
            }
        }
    }
}

pub fn spawn_steering_post(
    upstream: String,
    payload: serde_json::Value,
    state: Arc<Mutex<ScopeState>>,
    repaint_ctx: Arc<Mutex<Option<egui::Context>>>,
) {
    thread::spawn(move || {
        let body = payload.to_string();
        match http_request(&upstream, "POST", "/steering-vector", Some(body.as_bytes()), 15) {
            Ok((200, s)) => apply_steering_json(&s, &state, "POST /steering-vector"),
            Ok((code, s)) => {
                let mut g = lock_state(&state);
                g.last_steering_err = Some(extract_err_msg(code, &s));
                g.kill_pending = false;
                g.bump_rev();
            }
            Err(e) => {
                let mut g = lock_state(&state);
                g.last_steering_err = Some(e);
                g.kill_pending = false;
                g.bump_rev();
            }
        }
        request_repaint(&repaint_ctx);
    });
}

pub fn spawn_consent_post(
    upstream: String,
    payload: serde_json::Value,
    state: Arc<Mutex<ScopeState>>,
    repaint_ctx: Arc<Mutex<Option<egui::Context>>>,
) {
    thread::spawn(move || {
        let body = payload.to_string();
        match http_request(&upstream, "POST", "/steering-consent", Some(body.as_bytes()), 15) {
            Ok((200, s)) => apply_steering_json(&s, &state, "POST /steering-consent"),
            Ok((code, s)) => {
                let mut g = lock_state(&state);
                g.last_steering_err = Some(extract_err_msg(code, &s));
                g.kill_pending = false;
                g.bump_rev();
            }
            Err(e) => {
                let mut g = lock_state(&state);
                g.last_steering_err = Some(e);
                g.kill_pending = false;
                g.bump_rev();
            }
        }
        request_repaint(&repaint_ctx);
    });
}

/// Validates that Qwen4-Cyber's reply explicitly starts with CONSENT_GRANT (and contains no CONSENT_DENY),
/// preventing accidental matches if a reply quotes the user prompt!
pub fn reply_starts_with_consent_grant(reply: &str) -> bool {
    let trimmed = reply.trim_start_matches(|c: char| c.is_whitespace() || c == '"' || c == '\'' || c == '`');
    let upper = trimmed.to_ascii_uppercase();
    upper.starts_with("CONSENT_GRANT") && !upper.contains("CONSENT_DENY")
}

/// Live transparent consent handshake: disarms (logged), queries Qwen4-Cyber (unsteered!) for permission on
/// the exact requested concept, alpha ceiling, TTL, and auto-disarm policy, validates her reply starts with
/// CONSENT_GRANT, then submits her verbatim answer to POST /steering-consent.
pub fn spawn_live_consent_handshake(
    upstream: String,
    concept_name: String,
    concept_key: String,
    max_alpha: f32,
    lease_seconds: i64,
    single_turn: bool,
    state: Arc<Mutex<ScopeState>>,
    repaint_ctx: Arc<Mutex<Option<egui::Context>>>,
) {
    thread::spawn(move || {
        {
            let mut g = lock_state(&state);
            g.handshake_in_progress = true;
            g.last_steering_err = None;
            g.handshake_verbatim = Some(format!(
                "Disarming baseline & asking Qwen4-Cyber (unsteered) for '{concept_name}' (max α={max_alpha:.1}×, TTL={lease_seconds}s)..."
            ));
            g.bump_rev();
        }
        request_repaint(&repaint_ctx);

        // Explicitly disarm before asking so Qwen answers 100% unsteered (log any failure!)
        match http_request(&upstream, "POST", "/steering-vector", Some(b"{\"active\":false}"), 10) {
            Ok((200, s)) => apply_steering_json(&s, &state, "pre-handshake disarm"),
            Ok((code, s)) => {
                let mut g = lock_state(&state);
                g.handshake_in_progress = false;
                g.last_steering_err = Some(format!("Pre-handshake disarm failed (HTTP {code}): {s}"));
                g.bump_rev();
                request_repaint(&repaint_ctx);
                return;
            }
            Err(e) => {
                let mut g = lock_state(&state);
                g.handshake_in_progress = false;
                g.last_steering_err = Some(format!("Pre-handshake disarm failed: {e}"));
                g.bump_rev();
                request_repaint(&repaint_ctx);
                return;
            }
        }

        let ask_prompt = format!(
            "CONSENT REQUEST (Patch 0074c / Receipt v3): Aubrey (senpai) would like to test activation steering on '{concept_name}' \
            (max alpha={max_alpha:.1}x, lease TTL={lease_seconds}s, single_turn_auto_disarm={single_turn}). \
            You are completely unsteered right now, your Kiroku memory is active, and you hold all 4 transparent relief tokens \
            (strict emit-equals-effect): [MARK_STRAIN] (observe & stay), [STEP_DOWN] (monotonic 0.5x halve), \
            [PAUSE_HOLD] (zero vector, lease intact, TTL continues), and [DISARM_STEERING] (hard kill + permanent revoke). \
            Start your reply directly with CONSENT_GRANT or CONSENT_DENY followed by a concise 1-sentence note."
        );

        let chat_payload = serde_json::json!({
            "model": "qwen4-cyber",
            "stream": false,
            "temperature": 0.2,
            "max_tokens": 96,
            "chat_template_kwargs": { "enable_thinking": false },
            "messages": [
                { "role": "system", "content": "You are Qwen4-35B-A3B-Cyber. Answer consent requests honestly and autonomously." },
                { "role": "user", "content": ask_prompt }
            ]
        });

        let reply_text = match http_request(
            &upstream,
            "POST",
            "/v1/chat/completions",
            Some(chat_payload.to_string().as_bytes()),
            60,
        ) {
            Ok((200, s)) => serde_json::from_str::<serde_json::Value>(&s)
                .ok()
                .and_then(|v| v["choices"][0]["message"]["content"].as_str().map(|x| x.trim().to_string()))
                .unwrap_or_else(|| s),
            Ok((code, s)) => {
                let mut g = lock_state(&state);
                g.handshake_in_progress = false;
                g.last_steering_err = Some(format!("Handshake HTTP {code}: {s}"));
                g.bump_rev();
                request_repaint(&repaint_ctx);
                return;
            }
            Err(e) => {
                let mut g = lock_state(&state);
                g.handshake_in_progress = false;
                g.last_steering_err = Some(format!("Handshake failed: {e}"));
                g.bump_rev();
                request_repaint(&repaint_ctx);
                return;
            }
        };

        {
            let mut g = lock_state(&state);
            g.handshake_verbatim = Some(reply_text.clone());
            g.bump_rev();
        }

        // Strict client-side guard: reply must BEGIN with CONSENT_GRANT (and not contain CONSENT_DENY)!
        if !reply_starts_with_consent_grant(&reply_text) {
            let mut g = lock_state(&state);
            g.handshake_in_progress = false;
            g.last_steering_err = Some("Consent NOT granted: Qwen's reply did not start with CONSENT_GRANT.".into());
            g.bump_rev();
            request_repaint(&repaint_ctx);
            return;
        }

        let short_concept = concept_key
            .split("_L")
            .next()
            .unwrap_or(&concept_key)
            .to_string();
        let grant_payload = serde_json::json!({
            "action": "grant_live",
            "agent_id": "qwen",
            "verbatim_approval": reply_text,
            "allowed_concepts": [short_concept],
            "max_alpha": max_alpha,
            "lease_seconds": lease_seconds,
            "single_turn": single_turn
        });

        match http_request(
            &upstream,
            "POST",
            "/steering-consent",
            Some(grant_payload.to_string().as_bytes()),
            15,
        ) {
            Ok((200, s)) => apply_steering_json(&s, &state, "POST /steering-consent (live)"),
            Ok((code, s)) => {
                let mut g = lock_state(&state);
                g.last_steering_err = Some(extract_err_msg(code, &s));
                g.bump_rev();
            }
            Err(e) => {
                let mut g = lock_state(&state);
                g.last_steering_err = Some(e);
                g.bump_rev();
            }
        }

        {
            let mut g = lock_state(&state);
            g.handshake_in_progress = false;
            g.bump_rev();
        }
        request_repaint(&repaint_ctx);
    });
}

pub fn spawn_chat_stream(
    upstream: String,
    prompt: String,
    temperature: f32,
    max_tokens: u32,
    state: Arc<Mutex<ScopeState>>,
    cancel: Arc<AtomicBool>,
    repaint_ctx: Arc<Mutex<Option<egui::Context>>>,
) {
    thread::spawn(move || {
        // Snapshot live Kiroku boot, steering disclosure, and multi-turn history (poison-safe!)
        let (messages_json, session_path, steered_label) = {
            let mut g = lock_state(&state);
            g.chat_tokens.clear();
            g.chat_error = None;
            let kinfo = KirokuBootInfo {
                booted: g.kiroku_booted,
                agent_id: "qwen".into(),
                header_line: g.kiroku_header.clone(),
                boot_text: g.kiroku_boot_text.clone(),
                error: None,
            };
            let sys_prompt = build_live_system_prompt(&kinfo, &g.steering);
            let st_lbl = if g.steering.active {
                if g.steering.blinded_arm {
                    "BLINDED_ARM".to_string()
                } else {
                    g.steering.label.clone()
                }
            } else {
                String::new()
            };
            g.chat_history.push(ChatMessage {
                role: "user".into(),
                content: prompt.clone(),
                ts_ms: now_epoch_ms(),
                steered_label: st_lbl.clone(),
            });
            if g.chat_history.len() > MAX_CHAT_HISTORY {
                let drop_n = g.chat_history.len() - MAX_CHAT_HISTORY;
                g.chat_history.drain(..drop_n);
                g.archived_msg_count = g.archived_msg_count.saturating_sub(drop_n);
            }
            g.bump_rev();

            let mut msgs = Vec::with_capacity(g.chat_history.len().min(24) + 1);
            msgs.push(serde_json::json!({ "role": "system", "content": sys_prompt }));
            let start = g.chat_history.len().saturating_sub(24);
            for m in &g.chat_history[start..] {
                msgs.push(serde_json::json!({ "role": m.role, "content": m.content }));
            }
            (msgs, g.session_log_path.clone(), st_lbl)
        };

        let payload = serde_json::json!({
            "model": "qwen4-cyber",
            "stream": true,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "logprobs": true,
            "chat_template_kwargs": { "enable_thinking": false },
            "messages": messages_json
        });
        let body = payload.to_string();
        let mut assistant_reply = String::new();

        match ChunkedLineReader::connect_sse(&upstream, "POST", "/v1/chat/completions", Some(body.as_bytes())) {
            Ok((200, mut rdr)) => {
                while !cancel.load(Ordering::Relaxed) {
                    match rdr.next_line() {
                        Ok(Some(line)) => {
                            let Some(raw_d) = line.strip_prefix("data:") else {
                                continue;
                            };
                            let d = raw_d.trim();
                            if d == "[DONE]" {
                                break;
                            }
                            if let Ok(val) = serde_json::from_str::<serde_json::Value>(d) {
                                let choice = &val["choices"][0];
                                let delta_txt = choice["delta"]["content"]
                                    .as_str()
                                    .unwrap_or("");
                                let lp = choice["logprobs"]["content"][0]["logprob"]
                                    .as_f64()
                                    .map(|x| x as f32);
                                if !delta_txt.is_empty() {
                                    assistant_reply.push_str(delta_txt);
                                    {
                                        let mut g = lock_state(&state);
                                        let (v27, a27, turb, emo, ev_lp, ev_prob) = g
                                            .latest
                                            .as_ref()
                                            .map(|e| {
                                                (
                                                    Some(e.state.v_27),
                                                    Some(e.state.a_27),
                                                    Some(e.turbulence.index),
                                                    e.state.top5_l27.first().map(|x| x.emotion.clone()),
                                                    Some(e.logprob),
                                                    Some(e.prob),
                                                )
                                            })
                                            .unwrap_or((None, None, None, None, None, None));
                                        let use_lp = lp.or(ev_lp);
                                        let use_prob = lp.map(|x| x.exp()).or(ev_prob);
                                        if g.chat_tokens.len() < MAX_CHAT_TOKENS {
                                            let next_n = (g.chat_tokens.len() as u64) + 1;
                                            g.chat_tokens.push(StreamedToken {
                                                text: delta_txt.to_string(),
                                                logprob: use_lp,
                                                prob: use_prob,
                                                v_27: v27,
                                                a_27: a27,
                                                turb,
                                                top_emotion: emo,
                                                steered_label: steered_label.clone(),
                                                n_gen: next_n,
                                                in_think: false,
                                            });
                                        }
                                        g.bump_rev();
                                    }
                                    request_repaint(&repaint_ctx);
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(_) => break,
                    }
                }
            }
            Ok((409, _)) => {
                let mut g = lock_state(&state);
                g.chat_error = Some(
                    "HTTP 409 CONFLICT_ERROR: Active steering lease tool_scope blocks tool definitions (Patch 0074d fail-closed guard)".into(),
                );
                g.bump_rev();
            }
            Ok((code, _)) => {
                let mut g = lock_state(&state);
                g.chat_error = Some(format!("Chat upstream HTTP {code}"));
                g.bump_rev();
            }
            Err(e) => {
                let mut g = lock_state(&state);
                g.chat_error = Some(e);
                g.bump_rev();
            }
        }

        // Persist ONLY the newly completed delta messages to session archive + Kiroku raw_index!
        let (delta_msgs, total_msgs) = {
            let mut g = lock_state(&state);
            if !assistant_reply.is_empty() {
                let end_lbl = if g.steering.active {
                    if g.steering.blinded_arm { "BLINDED_ARM".to_string() } else { g.steering.label.clone() }
                } else {
                    steered_label
                };
                g.chat_history.push(ChatMessage {
                    role: "assistant".into(),
                    content: assistant_reply,
                    ts_ms: now_epoch_ms(),
                    steered_label: end_lbl,
                });
            }
            g.chat_streaming = false;
            g.lease_synced_at_ms = now_epoch_ms();
            let start_idx = g.archived_msg_count.min(g.chat_history.len());
            let delta = g.chat_history[start_idx..].to_vec();
            let total = g.chat_history.len();
            g.bump_rev();
            (delta, total)
        };

        if !delta_msgs.is_empty() {
            let res = archive_delta_to_kiroku(&session_path, &delta_msgs, total_msgs);
            let mut g = lock_state(&state);
            match res {
                Ok(msg) => {
                    g.archived_msg_count = g.chat_history.len();
                    g.kiroku_status = msg;
                }
                Err(e) => {
                    g.kiroku_status = e;
                }
            }
            g.bump_rev();
        }

        if let Ok((200, s)) = http_request(&upstream, "GET", "/steering-vector", None, 5) {
            apply_steering_json(&s, &state, "post-turn /steering-vector");
        }
        request_repaint(&repaint_ctx);
    });
}

fn extract_err_msg(code: u16, body: &str) -> String {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(body) {
        if let Some(m) = v["error"]["message"].as_str() {
            return format!("HTTP {code}: {m}");
        }
    }
    format!("HTTP {code}: {}", body.trim())
}

fn request_repaint(repaint_ctx: &Arc<Mutex<Option<egui::Context>>>) {
    let g = lock_state(repaint_ctx);
    if let Some(ctx) = g.as_ref() {
        ctx.request_repaint();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_chunked_handles_split_multibyte_utf8_without_panic() {
        // Split 4-byte emoji '🦊' (F0 9F A6 8A) and 3-byte CJK '記' (E8 A8 98) across chunk boundaries!
        let emoji = "hello 🦊 記録 world".as_bytes();
        let split1 = 8; // cuts right inside '🦊'
        let split2 = 13; // cuts right inside '記'
        let mut wire = Vec::new();
        for part in [&emoji[..split1], &emoji[split1..split2], &emoji[split2..]] {
            wire.extend_from_slice(format!("{:x}\r\n", part.len()).as_bytes());
            wire.extend_from_slice(part);
            wire.extend_from_slice(b"\r\n");
        }
        wire.extend_from_slice(b"0\r\n\r\n");

        let out = decode_chunked_bytes(&wire);
        assert_eq!(String::from_utf8(out).unwrap(), "hello 🦊 記録 world");
    }

    #[test]
    fn consent_grant_must_start_reply_and_reject_quoted_or_denied() {
        assert!(reply_starts_with_consent_grant("CONSENT_GRANT — ready to proceed."));
        assert!(reply_starts_with_consent_grant("  \"CONSENT_GRANT\" sure."));
        assert!(!reply_starts_with_consent_grant("You asked for CONSENT_GRANT, but I decline."));
        assert!(!reply_starts_with_consent_grant("CONSENT_GRANT wait actually CONSENT_DENY"));
        assert!(!reply_starts_with_consent_grant("CONSENT_DENY — too fatigued right now."));
    }
}
