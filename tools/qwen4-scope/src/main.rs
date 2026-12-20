use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

const UI_HTML: &str = include_str!("../ui.html");

struct Config {
    port: u16,
    upstream: String,
    atlas_path: PathBuf,
    audit_path: PathBuf,
    sweep_log: Option<PathBuf>,
    gguf_dir: PathBuf,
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

fn http_upstream(upstream: &str, method: &str, path: &str, body: Option<&[u8]>) -> Result<(u16, String), String> {
    let mut stream = TcpStream::connect(upstream).map_err(|e| format!("connect {upstream}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(90)));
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
        None => return Err("malformed upstream HTTP response".into()),
    };
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(502);

    // Handle chunked transfer encoding if upstream uses it
    let is_chunked = head.to_ascii_lowercase().contains("transfer-encoding: chunked");
    let decoded = if is_chunked {
        decode_chunked(body_part)
    } else {
        body_part.to_string()
    };
    Ok((status, decoded))
}

fn decode_chunked(s: &str) -> String {
    let mut out = String::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let Some(crlf) = s[i..].find("\r\n") else { break; };
        let size_str = s[i..i + crlf].trim().split(';').next().unwrap_or("0");
        let Ok(sz) = usize::from_str_radix(size_str, 16) else { break; };
        i += crlf + 2;
        if sz == 0 || i + sz > bytes.len() {
            break;
        }
        out.push_str(&s[i..i + sz]);
        i += sz + 2;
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

fn read_tail_lines(path: &PathBuf, max_lines: usize) -> Vec<String> {
    let Ok(txt) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let lines: Vec<String> = txt.lines().map(|l| l.to_string()).collect();
    if lines.len() <= max_lines {
        lines
    } else {
        lines[lines.len() - max_lines..].to_vec()
    }
}

fn handle_client(mut stream: TcpStream, cfg: Arc<Config>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });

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
        ("GET", "/api/atlas") => {
            match fs::read(&cfg.atlas_path) {
                Ok(bytes) => send_response(&mut stream, 200, "application/json", &bytes),
                Err(e) => send_response(
                    &mut stream,
                    404,
                    "application/json",
                    format!("{{\"error\":\"{}\"}}", json_escape(&e.to_string())).as_bytes(),
                ),
            }
        }
        ("GET", "/api/ggufs") => {
            let mut items = Vec::new();
            if let Ok(rd) = fs::read_dir(&cfg.gguf_dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.extension().and_then(|s| s.to_str()) == Some("gguf") {
                        if let (Some(name), Some(full)) = (p.file_name().and_then(|s| s.to_str()), p.to_str()) {
                            items.push((name.to_string(), full.to_string()));
                        }
                    }
                }
            }
            items.sort_by(|a, b| a.0.cmp(&b.0));
            let mut j = String::from("[");
            for (i, (n, f)) in items.iter().enumerate() {
                if i > 0 { j.push(','); }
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
            let (up_ok, steer_json) = match http_upstream(&cfg.upstream, "GET", "/steering-vector", None) {
                Ok((200, s)) => (true, s),
                Ok((c, s)) => (false, format!("{{\"error\":\"HTTP {c}\",\"raw\":\"{}\"}}", json_escape(&s))),
                Err(e) => (false, format!("{{\"error\":\"{}\"}}", json_escape(&e))),
            };
            let slots_json = match http_upstream(&cfg.upstream, "GET", "/slots", None) {
                Ok((200, s)) => s,
                _ => "[]".to_string(),
            };
            let audit_lines = read_tail_lines(&cfg.audit_path, 16);
            let mut audit_arr = String::from("[");
            for (i, l) in audit_lines.iter().enumerate() {
                if i > 0 { audit_arr.push(','); }
                let trimmed = l.trim();
                if trimmed.starts_with('{') && trimmed.ends_with('}') {
                    audit_arr.push_str(trimmed);
                } else {
                    audit_arr.push_str(&format!("\"{}\"", json_escape(trimmed)));
                }
            }
            audit_arr.push(']');

            let sweep_lines = cfg
                .sweep_log
                .as_ref()
                .map(|p| read_tail_lines(p, 24))
                .unwrap_or_default();
            let mut sweep_arr = String::from("[");
            for (i, l) in sweep_lines.iter().enumerate() {
                if i > 0 { sweep_arr.push(','); }
                sweep_arr.push_str(&format!("\"{}\"", json_escape(l)));
            }
            sweep_arr.push(']');

            let payload = format!(
                "{{\"upstream\":\"{}\",\"upstream_ok\":{},\"steering\":{},\"slots\":{},\"audit\":{},\"sweep_log\":{}}}",
                json_escape(&cfg.upstream),
                up_ok,
                steer_json,
                slots_json,
                audit_arr,
                sweep_arr
            );
            send_response(&mut stream, 200, "application/json", payload.as_bytes());
        }
        ("POST", "/api/steering-vector") => {
            match http_upstream(&cfg.upstream, "POST", "/steering-vector", Some(&body)) {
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
            match http_upstream(&cfg.upstream, "POST", "/v1/chat/completions", Some(&body)) {
                Ok((code, s)) => send_response(&mut stream, code, "application/json", s.as_bytes()),
                Err(e) => send_response(
                    &mut stream,
                    502,
                    "application/json",
                    format!("{{\"error\":\"{}\"}}", json_escape(&e)).as_bytes(),
                ),
            }
        }
        _ => {
            send_response(&mut stream, 404, "application/json", b"{\"error\":\"not found\"}");
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut port: u16 = 18499;
    let mut upstream = "127.0.0.1:18449".to_string();
    let mut atlas_path = PathBuf::from("results/phase1_v1_m3pro/phase1_dynamic_atlas.json");
    let mut audit_path = PathBuf::from("logs/phase2_cotest1_audit.jsonl");
    let mut sweep_log: Option<PathBuf> = None;
    let mut gguf_dir = PathBuf::from("results/phase1_v1_m3pro/steering_ggufs");

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--port" if i + 1 < args.len() => { i += 1; port = args[i].parse().unwrap_or(18499); }
            "--upstream" if i + 1 < args.len() => { i += 1; upstream = args[i].clone(); }
            "--atlas" if i + 1 < args.len() => { i += 1; atlas_path = PathBuf::from(&args[i]); }
            "--audit" if i + 1 < args.len() => { i += 1; audit_path = PathBuf::from(&args[i]); }
            "--sweep-log" if i + 1 < args.len() => { i += 1; sweep_log = Some(PathBuf::from(&args[i])); }
            "--gguf-dir" if i + 1 < args.len() => { i += 1; gguf_dir = PathBuf::from(&args[i]); }
            _ => {}
        }
        i += 1;
    }

    let cfg = Arc::new(Config {
        port,
        upstream,
        atlas_path,
        audit_path,
        sweep_log,
        gguf_dir,
    });

    let addr = format!("127.0.0.1:{}", cfg.port);
    let listener = TcpListener::bind(&addr).expect("bind qwen4-scope port");
    eprintln!(
        "[qwen4-scope] LIVE Neural Oscilloscope at http://{addr} (upstream={}, atlas={})",
        cfg.upstream,
        cfg.atlas_path.display()
    );

    for incoming in listener.incoming() {
        if let Ok(stream) = incoming {
            let c = Arc::clone(&cfg);
            thread::spawn(move || handle_client(stream, c));
        }
    }
}
