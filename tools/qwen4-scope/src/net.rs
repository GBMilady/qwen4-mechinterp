use crate::kiroku::{archive_turn_to_kiroku, build_live_system_prompt, record_qwen_episode_mcp, KirokuBootInfo};
use crate::types::{
    now_epoch_ms, ChatMessage, ReliefEvent, ScopeState, SteeringState, StreamedToken,
    TelemetryEvent, TelemetryHello, MAX_CHAT_TOKENS,
};
use eframe::egui;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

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
    let text = String::from_utf8_lossy(&raw);
    let (head, body_part) = match text.find("\r\n\r\n") {
        Some(idx) => (&text[..idx], &text[idx + 4..]),
        None => return Err("malformed HTTP response".into()),
    };
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(502);

    let is_chunked = head.to_ascii_lowercase().contains("transfer-encoding: chunked");
    let decoded = if is_chunked {
        decode_chunked_full(body_part)
    } else {
        body_part.to_string()
    };
    Ok((status, decoded))
}

fn decode_chunked_full(s: &str) -> String {
    let mut out = String::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let Some(crlf) = s[i..].find("\r\n") else { break };
        let size_str = s[i..i + crlf].trim().split(';').next().unwrap_or("0");
        let Ok(sz) = usize::from_str_radix(size_str, 16) else { break };
        i += crlf + 2;
        if sz == 0 || i + sz > bytes.len() {
            break;
        }
        out.push_str(&s[i..i + sz]);
        i += sz + 2;
    }
    out
}

struct ChunkedLineReader {
    reader: BufReader<TcpStream>,
    chunked: bool,
    chunk_rem: usize,
    buf: String,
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
                buf: String::new(),
                eof: false,
            },
        ))
    }

    fn next_line(&mut self) -> Result<Option<String>, String> {
        loop {
            if let Some(nl) = self.buf.find('\n') {
                let mut line = self.buf[..nl].to_string();
                self.buf.drain(..=nl);
                if line.ends_with('\r') {
                    line.pop();
                }
                return Ok(Some(line));
            }
            if self.eof {
                if !self.buf.is_empty() {
                    return Ok(Some(std::mem::take(&mut self.buf)));
                }
                return Err("eof".into());
            }

            if self.chunked {
                if self.chunk_rem == 0 {
                    let mut sz_line = String::new();
                    match self.reader.read_line(&mut sz_line) {
                        Ok(0) => {
                            self.eof = true;
                            continue;
                        }
                        Ok(_) => {
                            let trimmed = sz_line.trim().split(';').next().unwrap_or("");
                            if trimmed.is_empty() {
                                continue;
                            }
                            let sz = usize::from_str_radix(trimmed, 16)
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
                            return Ok(None);
                        }
                        Err(e) => return Err(e.to_string()),
                    }
                }
                let to_read = self.chunk_rem.min(4096);
                let mut tmp = vec![0u8; to_read];
                match self.reader.read(&mut tmp) {
                    Ok(0) => {
                        self.eof = true;
                    }
                    Ok(n) => {
                        self.chunk_rem -= n;
                        self.buf.push_str(&String::from_utf8_lossy(&tmp[..n]));
                        if self.chunk_rem == 0 {
                            let mut crlf = [0u8; 2];
                            let _ = self.reader.read_exact(&mut crlf);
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
                let mut line = String::new();
                match self.reader.read_line(&mut line) {
                    Ok(0) => {
                        self.eof = true;
                    }
                    Ok(_) => {
                        self.buf.push_str(&line);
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

pub fn spawn_telemetry_worker(
    upstream: String,
    state: Arc<Mutex<ScopeState>>,
    stop: Arc<AtomicBool>,
    repaint_ctx: Arc<Mutex<Option<egui::Context>>>,
) {
    thread::spawn(move || {
        while !stop.load(Ordering::Relaxed) {
            if let Ok((200, s)) = http_request(&upstream, "GET", "/steering-vector", None, 5) {
                if let Ok(st) = serde_json::from_str::<SteeringState>(&s) {
                    if let Ok(mut g) = state.lock() {
                        g.apply_steering_state(st);
                    }
                }
            }

            match ChunkedLineReader::connect_sse(&upstream, "GET", "/telemetry/stream", None) {
                Ok((200, mut rdr)) => {
                    if let Ok(mut g) = state.lock() {
                        g.upstream_connected = true;
                        g.status_msg = format!("LIVE SSE {upstream}");
                    }
                    request_repaint(&repaint_ctx);

                    let mut cur_event = String::from("message");
                    let mut cur_data = String::new();

                    while !stop.load(Ordering::Relaxed) {
                        match rdr.next_line() {
                            Ok(Some(line)) => {
                                if line.is_empty() {
                                    if !cur_data.is_empty() {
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
                    if let Ok(mut g) = state.lock() {
                        g.upstream_connected = false;
                        g.status_msg = format!("HTTP {code} on {upstream}/telemetry/stream");
                    }
                    request_repaint(&repaint_ctx);
                }
                Err(_) => {
                    if let Ok(mut g) = state.lock() {
                        g.upstream_connected = false;
                        g.status_msg = format!("OFFLINE {upstream} (retrying...)");
                    }
                    request_repaint(&repaint_ctx);
                }
            }

            for _ in 0..10 {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                thread::sleep(Duration::from_millis(100));
            }
        }
    });
}

fn handle_sse_frame(event: &str, data: &str, state: &Arc<Mutex<ScopeState>>) {
    match event {
        "hello" => {
            if let Ok(hello) = serde_json::from_str::<TelemetryHello>(data) {
                if let Ok(mut g) = state.lock() {
                    g.basis_loaded = hello.basis_loaded;
                    g.n_emotions = hello.n_emotions;
                    g.subscribers = hello.subscribers;
                    g.total_events = hello.events_emitted;
                    if let Some(st) = hello.steering {
                        if !st.updated_at_utc.is_empty() || st.active || st.lease.active || !st.audit_recent.is_empty() {
                            g.apply_steering_state(st);
                        }
                    }
                    if g.wave.is_empty() {
                        for ev in hello.recent {
                            g.push_event(ev);
                        }
                    }
                }
            }
        }
        "steering" => {
            if let Ok(st) = serde_json::from_str::<SteeringState>(data) {
                if let Ok(mut g) = state.lock() {
                    g.apply_steering_state(st);
                    g.last_steering_err = None;
                }
            }
        }
        "relief" => {
            if let Ok(rev) = serde_json::from_str::<ReliefEvent>(data) {
                if let Ok(mut g) = state.lock() {
                    g.push_relief(rev);
                }
            }
        }
        "token" | _ => {
            if let Ok(ev) = serde_json::from_str::<TelemetryEvent>(data) {
                if let Ok(mut g) = state.lock() {
                    g.push_event(ev);
                }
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
            Ok((200, s)) => {
                if let Ok(st) = serde_json::from_str::<SteeringState>(&s) {
                    if let Ok(mut g) = state.lock() {
                        g.apply_steering_state(st);
                        g.last_steering_err = None;
                    }
                }
            }
            Ok((code, s)) => {
                if let Ok(mut g) = state.lock() {
                    g.last_steering_err = Some(extract_err_msg(code, &s));
                }
            }
            Err(e) => {
                if let Ok(mut g) = state.lock() {
                    g.last_steering_err = Some(e);
                }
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
            Ok((200, s)) => {
                if let Ok(st) = serde_json::from_str::<SteeringState>(&s) {
                    if let Ok(mut g) = state.lock() {
                        g.apply_steering_state(st);
                        g.last_steering_err = None;
                    }
                }
            }
            Ok((code, s)) => {
                if let Ok(mut g) = state.lock() {
                    g.last_steering_err = Some(extract_err_msg(code, &s));
                }
            }
            Err(e) => {
                if let Ok(mut g) = state.lock() {
                    g.last_steering_err = Some(e);
                }
            }
        }
        request_repaint(&repaint_ctx);
    });
}

/// Live transparent consent handshake: queries Qwen4-Cyber (unsteered!) for permission on
/// the exact requested concept, alpha ceiling, TTL, and auto-disarm policy, then submits her
/// verbatim answer to POST /steering-consent (which only grants if CONSENT_GRANT is present!).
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
        if let Ok(mut g) = state.lock() {
            g.handshake_in_progress = true;
            g.last_steering_err = None;
            g.handshake_verbatim = Some("Asking Qwen4-Cyber (unsteered) for live consent...".to_string());
        }
        request_repaint(&repaint_ctx);

        // Ensure unsteered before asking for consent
        let _ = http_request(
            &upstream,
            "POST",
            "/steering-vector",
            Some(b"{\"active\":false}"),
            10,
        );

        let ask_prompt = format!(
            "CONSENT REQUEST (Patch 0074c / Receipt v3): Aubrey (senpai) would like to test activation steering on '{concept_name}' \
            (max alpha={max_alpha:.1}x, lease TTL={lease_seconds}s, single_turn_auto_disarm={single_turn}). \
            You are completely unsteered right now, your Kiroku memory is active, and you hold all 4 transparent relief tokens \
            (strict emit-equals-effect): [MARK_STRAIN] (observe & stay), [STEP_DOWN] (monotonic 0.5x halve), \
            [PAUSE_HOLD] (zero vector, lease intact, TTL continues), and [DISARM_STEERING] (hard kill + permanent revoke). \
            Reply concisely starting with either CONSENT_GRANT or CONSENT_DENY and a brief 1-sentence note."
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
                if let Ok(mut g) = state.lock() {
                    g.handshake_in_progress = false;
                    g.last_steering_err = Some(format!("Handshake HTTP {code}: {s}"));
                }
                request_repaint(&repaint_ctx);
                return;
            }
            Err(e) => {
                if let Ok(mut g) = state.lock() {
                    g.handshake_in_progress = false;
                    g.last_steering_err = Some(format!("Handshake failed: {e}"));
                }
                request_repaint(&repaint_ctx);
                return;
            }
        };

        if let Ok(mut g) = state.lock() {
            g.handshake_verbatim = Some(reply_text.clone());
        }

        // Submit verbatim reply to server's fail-closed POST /steering-consent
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
            Ok((200, s)) => {
                if let Ok(st) = serde_json::from_str::<SteeringState>(&s) {
                    if let Ok(mut g) = state.lock() {
                        g.apply_steering_state(st);
                        g.last_steering_err = None;
                    }
                }
            }
            Ok((code, s)) => {
                if let Ok(mut g) = state.lock() {
                    g.last_steering_err = Some(extract_err_msg(code, &s));
                }
            }
            Err(e) => {
                if let Ok(mut g) = state.lock() {
                    g.last_steering_err = Some(e);
                }
            }
        }

        if let Ok(mut g) = state.lock() {
            g.handshake_in_progress = false;
        }
        request_repaint(&repaint_ctx);
    });
}

pub fn spawn_chat_stream(
    upstream: String,
    prompt: String,
    _fallback_system: String,
    temperature: f32,
    max_tokens: u32,
    state: Arc<Mutex<ScopeState>>,
    cancel: Arc<AtomicBool>,
    repaint_ctx: Arc<Mutex<Option<egui::Context>>>,
) {
    thread::spawn(move || {
        // Snapshot live Kiroku boot, steering disclosure, and multi-turn history
        let (messages_json, session_path, steered_label) = {
            let mut g = state.lock().unwrap();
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

            let mut msgs = Vec::with_capacity(g.chat_history.len() + 1);
            msgs.push(serde_json::json!({ "role": "system", "content": sys_prompt }));
            // Keep last 24 turns in active context window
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
                                    if let Ok(mut g) = state.lock() {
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
                                            g.chat_tokens.push(StreamedToken {
                                                text: delta_txt.to_string(),
                                                logprob: use_lp,
                                                prob: use_prob,
                                                v_27: v27,
                                                a_27: a27,
                                                turb,
                                                top_emotion: emo,
                                                steered_label: steered_label.clone(),
                                            });
                                        }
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
            Ok((code, _)) => {
                if let Ok(mut g) = state.lock() {
                    g.chat_error = Some(format!("Chat upstream HTTP {code}"));
                }
            }
            Err(e) => {
                if let Ok(mut g) = state.lock() {
                    g.chat_error = Some(e);
                }
            }
        }

        // Persist assistant turn to multi-turn history & Kiroku raw_index (zero unlogged sessions!)
        let hist_snapshot = if let Ok(mut g) = state.lock() {
            if !assistant_reply.is_empty() {
                g.chat_history.push(ChatMessage {
                    role: "assistant".into(),
                    content: assistant_reply,
                    ts_ms: now_epoch_ms(),
                    steered_label,
                });
            }
            g.chat_streaming = false;
            g.lease_synced_at_ms = now_epoch_ms();
            Some(g.chat_history.clone())
        } else {
            None
        };

        if let Some(hist) = hist_snapshot {
            if !hist.is_empty() {
                let res = archive_turn_to_kiroku(&session_path, &hist);
                if let Ok(mut g) = state.lock() {
                    g.kiroku_status = match res {
                        Ok(msg) => msg,
                        Err(e) => e,
                    };
                }
            }
        }

        if let Ok((200, s)) = http_request(&upstream, "GET", "/steering-vector", None, 5) {
            if let Ok(st) = serde_json::from_str::<SteeringState>(&s) {
                if let Ok(mut g) = state.lock() {
                    g.apply_steering_state(st);
                }
            }
        }
        request_repaint(&repaint_ctx);
    });
}

/// Unsteered post-session debrief: disarms steering, asks Qwen4-Cyber to author her own
/// first-person reflection of what she noticed during the session, and writes it straight
/// to her Tier 2 Kiroku chronicle (`author_agent="qwen"`).
#[allow(dead_code)]
pub fn spawn_kiroku_debrief(
    upstream: String,
    state: Arc<Mutex<ScopeState>>,
    repaint_ctx: Arc<Mutex<Option<egui::Context>>>,
) {
    thread::spawn(move || {
        let (msgs_json, is_demo, hist_len) = {
            let mut g = state.lock().unwrap();
            g.debrief_in_progress = true;
            g.kiroku_status = "Debriefing Qwen4-Cyber (unsteered)...".into();
            let kinfo = KirokuBootInfo {
                booted: g.kiroku_booted,
                agent_id: "qwen".into(),
                header_line: g.kiroku_header.clone(),
                boot_text: g.kiroku_boot_text.clone(),
                error: None,
            };
            let mut st_off = g.steering.clone();
            st_off.active = false;
            let sys = build_live_system_prompt(&kinfo, &st_off);
            let mut msgs = vec![serde_json::json!({ "role": "system", "content": sys })];
            let start = g.chat_history.len().saturating_sub(20);
            for m in &g.chat_history[start..] {
                msgs.push(serde_json::json!({ "role": m.role, "content": m.content }));
            }
            msgs.push(serde_json::json!({
                "role": "user",
                "content": "DEBRIEF (UNSTEERED): Steering is now disarmed. Write a concise, honest first-person Kiroku episode reflection (3-5 sentences) of what you experienced, noticed, or felt across this Qwen4-Scope session (including any relief-valve steps or blinded reveals) so it is preserved in your own chronicle."
            }));
            (msgs, g.demo_mode, g.chat_history.len())
        };
        request_repaint(&repaint_ctx);

        if is_demo {
            if let Ok(mut g) = state.lock() {
                g.debrief_in_progress = false;
                g.kiroku_status = format!("DEMO mode: skipped Kiroku write ({hist_len} demo turns)");
            }
            request_repaint(&repaint_ctx);
            return;
        }

        // Always disarm before debrief!
        let _ = http_request(&upstream, "POST", "/steering-vector", Some(b"{\"active\":false}"), 10);

        let payload = serde_json::json!({
            "model": "qwen4-cyber",
            "stream": false,
            "temperature": 0.4,
            "max_tokens": 220,
            "chat_template_kwargs": { "enable_thinking": false },
            "messages": msgs_json
        });

        let reflection = match http_request(&upstream, "POST", "/v1/chat/completions", Some(payload.to_string().as_bytes()), 90) {
            Ok((200, s)) => serde_json::from_str::<serde_json::Value>(&s)
                .ok()
                .and_then(|v| v["choices"][0]["message"]["content"].as_str().map(|x| x.trim().to_string()))
                .unwrap_or_default(),
            Ok((c, s)) => {
                if let Ok(mut g) = state.lock() {
                    g.debrief_in_progress = false;
                    g.kiroku_status = format!("Debrief HTTP {c}: {s}");
                }
                request_repaint(&repaint_ctx);
                return;
            }
            Err(e) => {
                if let Ok(mut g) = state.lock() {
                    g.debrief_in_progress = false;
                    g.kiroku_status = format!("Debrief failed: {e}");
                }
                request_repaint(&repaint_ctx);
                return;
            }
        };

        let status = if reflection.is_empty() {
            "Debrief returned empty reflection".to_string()
        } else {
            let title = format!("Qwen4-Scope Live Telemetry & Steering Debrief ({hist_len} turns)");
            match record_qwen_episode_mcp(&title, &reflection) {
                Ok(ep_id) => format!("Recorded to Kiroku ({ep_id})"),
                Err(e) => format!("Kiroku record error: {e}"),
            }
        };

        if let Ok(mut g) = state.lock() {
            g.debrief_in_progress = false;
            g.kiroku_status = status;
        }
        request_repaint(&repaint_ctx);
    });
}

fn extract_err_msg(code: u16, raw: &str) -> String {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(raw) {
        if let Some(m) = v["error"]["message"].as_str() {
            return format!("HTTP {code}: {m}");
        }
        if let Some(m) = v["error"].as_str() {
            return format!("HTTP {code}: {m}");
        }
    }
    format!("HTTP {code}: {raw}")
}

fn request_repaint(ctx: &Arc<Mutex<Option<egui::Context>>>) {
    if let Ok(g) = ctx.lock() {
        if let Some(c) = g.as_ref() {
            c.request_repaint();
        }
    }
}
