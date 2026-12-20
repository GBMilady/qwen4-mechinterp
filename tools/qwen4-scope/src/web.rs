use crate::net::http_request;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

const UI_HTML: &str = include_str!("../ui.html");

pub struct WebConfig {
    pub port: u16,
    pub upstream: String,
    pub atlas_path: PathBuf,
    pub audit_path: PathBuf,
    pub gguf_dir: PathBuf,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn send_response(stream: &mut TcpStream, status: u16, ctype: &str, body: &[u8]) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        502 => "Bad Gateway",
        _ => "Status",
    };
    let hdr = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body);
}

/// Transparently proxy an SSE stream (GET /telemetry/stream or streaming POST /v1/chat/completions)
fn proxy_sse(mut client: TcpStream, upstream: &str, method: &str, path: &str, body: Option<&[u8]>) {
    let Ok(mut up) = TcpStream::connect(upstream) else {
        send_response(&mut client, 502, "application/json", b"{\"error\":\"upstream offline\"}");
        return;
    };
    let _ = up.set_read_timeout(Some(Duration::from_secs(30)));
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
    if up.write_all(req.as_bytes()).is_err() {
        return;
    }
    if !b.is_empty() && up.write_all(b).is_err() {
        return;
    }

    let mut buf = [0u8; 4096];
    loop {
        match up.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if client.write_all(&buf[..n]).is_err() {
                    break;
                }
                let _ = client.flush();
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(_) => break,
        }
    }
}

fn handle_client(mut stream: TcpStream, cfg: Arc<WebConfig>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let Ok(cloned) = stream.try_clone() else { return };
    let mut reader = BufReader::new(cloned);

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or("/");

    let mut content_len: usize = 0;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let t = line.trim();
        if t.is_empty() {
            break;
        }
        if let Some(rest) = t.to_ascii_lowercase().strip_prefix("content-length:") {
            content_len = rest.trim().parse().unwrap_or(0);
        }
    }

    let mut body = vec![0u8; content_len.min(4 * 1024 * 1024)];
    if !body.is_empty() {
        let _ = reader.read_exact(&mut body);
    }

    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => {
            send_response(&mut stream, 200, "text/html; charset=utf-8", UI_HTML.as_bytes());
        }
        ("GET", "/api/telemetry/stream") => {
            proxy_sse(stream, &cfg.upstream, "GET", "/telemetry/stream", None);
        }
        ("GET", "/api/telemetry") => match http_request(&cfg.upstream, "GET", "/telemetry", None, 10) {
            Ok((code, s)) => send_response(&mut stream, code, "application/json", s.as_bytes()),
            Err(e) => send_response(
                &mut stream,
                502,
                "application/json",
                format!("{{\"error\":\"{}\"}}", json_escape(&e)).as_bytes(),
            ),
        },
        ("GET", "/api/atlas") => match fs::read(&cfg.atlas_path) {
            Ok(bytes) => send_response(&mut stream, 200, "application/json", &bytes),
            Err(e) => send_response(
                &mut stream,
                404,
                "application/json",
                format!("{{\"error\":\"{}\"}}", json_escape(&e.to_string())).as_bytes(),
            ),
        },
        ("GET", "/api/ggufs") => {
            let mut items = Vec::new();
            if let Ok(rd) = fs::read_dir(&cfg.gguf_dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.extension().and_then(|s| s.to_str()) == Some("gguf") {
                        if let (Some(name), Some(full)) =
                            (p.file_name().and_then(|s| s.to_str()), p.to_str())
                        {
                            items.push((name.to_string(), full.to_string()));
                        }
                    }
                }
            }
            items.sort_by(|a, b| a.0.cmp(&b.0));
            let mut j = String::from("[");
            for (i, (n, f)) in items.iter().enumerate() {
                if i > 0 {
                    j.push(',');
                }
                j.push_str(&format!(
                    "{{\"name\":\"{}\",\"path\":\"{}\"}}",
                    json_escape(n),
                    json_escape(f)
                ));
            }
            j.push(']');
            send_response(&mut stream, 200, "application/json", j.as_bytes());
        }
        ("GET", "/api/state") => {
            let (up_ok, steer_json) =
                match http_request(&cfg.upstream, "GET", "/steering-vector", None, 5) {
                    Ok((200, s)) => (true, s),
                    Ok((c, s)) => (
                        false,
                        format!("{{\"error\":\"HTTP {c}\",\"raw\":\"{}\"}}", json_escape(&s)),
                    ),
                    Err(e) => (false, format!("{{\"error\":\"{}\"}}", json_escape(&e))),
                };
            let slots_json = match http_request(&cfg.upstream, "GET", "/slots", None, 5) {
                Ok((200, s)) => s,
                _ => "[]".to_string(),
            };
            let audit_txt = fs::read_to_string(&cfg.audit_path).unwrap_or_default();
            let lines: Vec<&str> = audit_txt.lines().rev().take(16).collect();
            let mut audit_arr = String::from("[");
            for (i, l) in lines.iter().rev().enumerate() {
                if i > 0 {
                    audit_arr.push(',');
                }
                let t = l.trim();
                if t.starts_with('{') && t.ends_with('}') {
                    audit_arr.push_str(t);
                } else {
                    audit_arr.push_str(&format!("\"{}\"", json_escape(t)));
                }
            }
            audit_arr.push(']');
            let payload = format!(
                "{{\"upstream\":\"{}\",\"upstream_ok\":{},\"steering\":{},\"slots\":{},\"audit\":{},\"sweep_log\":[]}}",
                json_escape(&cfg.upstream),
                up_ok,
                steer_json,
                slots_json,
                audit_arr
            );
            send_response(&mut stream, 200, "application/json", payload.as_bytes());
        }
        ("POST", "/api/steering-vector") => {
            match http_request(&cfg.upstream, "POST", "/steering-vector", Some(&body), 15) {
                Ok((code, s)) => send_response(&mut stream, code, "application/json", s.as_bytes()),
                Err(e) => send_response(
                    &mut stream,
                    502,
                    "application/json",
                    format!("{{\"error\":\"{}\"}}", json_escape(&e)).as_bytes(),
                ),
            }
        }
        ("GET", "/api/steering-consent") => {
            match http_request(&cfg.upstream, "GET", "/steering-consent", None, 10) {
                Ok((code, s)) => send_response(&mut stream, code, "application/json", s.as_bytes()),
                Err(e) => send_response(
                    &mut stream,
                    502,
                    "application/json",
                    format!("{{\"error\":\"{}\"}}", json_escape(&e)).as_bytes(),
                ),
            }
        }
        ("POST", "/api/steering-consent") => {
            match http_request(&cfg.upstream, "POST", "/steering-consent", Some(&body), 15) {
                Ok((code, s)) => send_response(&mut stream, code, "application/json", s.as_bytes()),
                Err(e) => send_response(
                    &mut stream,
                    502,
                    "application/json",
                    format!("{{\"error\":\"{}\"}}", json_escape(&e)).as_bytes(),
                ),
            }
        }
        ("POST", "/api/chat") => {
            if String::from_utf8_lossy(&body).contains("\"stream\":true")
                || String::from_utf8_lossy(&body).contains("\"stream\": true")
            {
                proxy_sse(stream, &cfg.upstream, "POST", "/v1/chat/completions", Some(&body));
            } else {
                match http_request(&cfg.upstream, "POST", "/v1/chat/completions", Some(&body), 90) {
                    Ok((code, s)) => send_response(&mut stream, code, "application/json", s.as_bytes()),
                    Err(e) => send_response(
                        &mut stream,
                        502,
                        "application/json",
                        format!("{{\"error\":\"{}\"}}", json_escape(&e)).as_bytes(),
                    ),
                }
            }
        }
        _ => send_response(&mut stream, 404, "application/json", b"{\"error\":\"not found\"}"),
    }
}

pub fn spawn_web_mirror(cfg: WebConfig) -> Result<String, String> {
    let addr = format!("127.0.0.1:{}", cfg.port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {addr}: {e}"))?;
    let shared = Arc::new(cfg);
    thread::spawn(move || {
        for incoming in listener.incoming() {
            if let Ok(stream) = incoming {
                let c = Arc::clone(&shared);
                thread::spawn(move || handle_client(stream, c));
            }
        }
    });
    Ok(format!("http://{addr}"))
}
