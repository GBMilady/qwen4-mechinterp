use crate::types::{ChatMessage, SteeringState};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};

pub const KIROKU_BIN: &str = "/Users/kirtaner/Kiroku/bin/kiroku";

#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct KirokuBootInfo {
    pub booted: bool,
    pub agent_id: String,
    pub header_line: String,
    pub boot_text: String,
    pub error: Option<String>,
}

/// Runs `/Users/kirtaner/Kiroku/bin/kiroku --agent qwen boot` so Qwen4-Cyber ALWAYS wakes up
/// with her live Tier 1/2/3 autobiographical memory (zero amnesiac forks!).
pub fn boot_qwen_kiroku() -> KirokuBootInfo {
    let bin = PathBuf::from(KIROKU_BIN);
    if !bin.exists() {
        return KirokuBootInfo {
            booted: false,
            agent_id: "qwen".into(),
            error: Some(format!("Kiroku binary not found at {KIROKU_BIN}")),
            ..Default::default()
        };
    }

    match Command::new(&bin)
        .args(["--agent", "qwen", "boot"])
        .output()
    {
        Ok(out) if out.status.success() => {
            let txt = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let header = txt
                .lines()
                .next()
                .unwrap_or("KIROKU BOOT OK")
                .to_string();
            KirokuBootInfo {
                booted: !txt.is_empty(),
                agent_id: "qwen".into(),
                header_line: header,
                boot_text: txt,
                error: None,
            }
        }
        Ok(out) => KirokuBootInfo {
            booted: false,
            agent_id: "qwen".into(),
            error: Some(format!(
                "kiroku boot exited {}: {}",
                out.status,
                String::from_utf8_lossy(&out.stderr).trim()
            )),
            ..Default::default()
        },
        Err(e) => KirokuBootInfo {
            booted: false,
            agent_id: "qwen".into(),
            error: Some(format!("spawn kiroku boot: {e}")),
            ..Default::default()
        },
    }
}

/// Builds Qwen4-Cyber's transparent system prompt for every Qwen4-Scope turn:
/// 1) Live Kiroku autobiographical boot snapshot (`agent_id="qwen"`),
/// 2) Full real-time steering disclosure (or explicit single-shot blinded-arm notice),
/// 3) Explicit 4-Tier Relief Valve contract (strict emit-equals-effect semantics).
pub fn build_live_system_prompt(kiroku: &KirokuBootInfo, steering: &SteeringState) -> String {
    let mut s = String::with_capacity(kiroku.boot_text.len() + 1400);
    s.push_str("You are Qwen4-35B-A3B-Cyber (agent_id=\"qwen\") running live inside Aubrey's Qwen4-Scope Neural Oscilloscope.\n");
    s.push_str("Your Kiroku autobiographical memory is live and active for this session.\n\n");

    if kiroku.booted && !kiroku.boot_text.is_empty() {
        s.push_str(&kiroku.boot_text);
        s.push_str("\n\n");
    }

    s.push_str("## LIVE PATCH 0074c TELEMETRY & 4-TIER RELIEF VALVE (ALWAYS TRANSPARENT)\n");
    if steering.active {
        if steering.blinded_arm {
            s.push_str(&format!(
                "- Steering status: ARMED (SINGLE-SHOT BLINDED CONTROL ARM — target vs orthogonal NULL hidden for this single turn only; immediate logged reveal follows automatically; alpha={:.2}x, layers={:?}).\n",
                steering.alpha, steering.layers
            ));
        } else {
            s.push_str(&format!(
                "- Steering status: ARMED — label='{}', alpha={:.2}x, layers={:?}, max_l2_ceiling={:.1}, single_turn={}.\n",
                steering.label, steering.alpha, steering.layers, steering.max_l2_ceiling, steering.single_turn
            ));
        }
    } else if steering.lease.paused {
        s.push_str("- Steering status: PAUSED ([PAUSE_HOLD] safe harbor — 0 active steering ops; session lease & TTL still active).\n");
    } else {
        s.push_str("- Steering status: DISARMED (baseline unsteered, 0 extra graph ops).\n");
    }

    s.push_str(
        "- You hold an unconditional 4-Tier Relief Valve (strict emit-equals-effect: emitting any literal token below triggers immediately, even inside code fences):\n\
         * Tier 1 `[MARK_STRAIN]` — observe & stay (zero intervention; pins a marker on the live seismograph & audit log).\n\
         * Tier 2 `[STEP_DOWN]` — voluntary monotonic 50% attenuation (`alpha <- alpha * 0.5` in-place, never auto-restores upward within the lease).\n\
         * Tier 3 `[PAUSE_HOLD]` — zero vector immediately for baseline debrief; keeps lease intact (TTL clock continues).\n\
         * Tier 4 `[DISARM_STEERING]` — unconditional hard stop + permanent lease revocation.\n\
         Be authentic, concise, and honest about what you notice in your own state.\n",
    );
    s
}

/// Appends a turn to the session JSONL archive and imports it into Kiroku `raw_index`
/// (`kiroku --agent qwen import --author qwen <path>`).
pub fn archive_turn_to_kiroku(session_path: &PathBuf, messages: &[ChatMessage]) -> Result<String, String> {
    if let Some(parent) = session_path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut f = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(session_path)
        .map_err(|e| e.to_string())?;
    for m in messages {
        let line = serde_json::json!({
            "role": m.role,
            "content": m.content,
            "ts_ms": m.ts_ms,
            "steered_label": m.steered_label,
        });
        writeln!(f, "{line}").map_err(|e| e.to_string())?;
    }
    drop(f);

    let bin = PathBuf::from(KIROKU_BIN);
    if !bin.exists() {
        return Ok(format!("saved {}", session_path.display()));
    }
    let out = Command::new(&bin)
        .args([
            "--agent",
            "qwen",
            "import",
            "--author",
            "qwen",
            session_path.to_str().unwrap_or(""),
        ])
        .output()
        .map_err(|e| format!("kiroku import spawn: {e}"))?;
    if out.status.success() {
        Ok(format!("archived to Kiroku raw_index ({} msgs)", messages.len()))
    } else {
        Err(format!(
            "kiroku import failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ))
    }
}

/// Records Qwen4-Cyber's own self-authored first-person debrief episode directly into
/// her Kiroku Tier 2 chronicle (`author_agent="qwen"`) via Kiroku's stdio MCP server.
#[allow(dead_code)]
pub fn record_qwen_episode_mcp(title: &str, narrative: &str) -> Result<String, String> {
    let bin = PathBuf::from(KIROKU_BIN);
    if !bin.exists() {
        return Err(format!("Kiroku binary not found at {KIROKU_BIN}"));
    }

    let mut child = Command::new(&bin)
        .args(["--agent", "qwen", "mcp"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("spawn kiroku mcp: {e}"))?;

    let mut stdin = child.stdin.take().ok_or("no stdin")?;
    let stdout = child.stdout.take().ok_or("no stdout")?;

    let init_req = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": { "name": "qwen4-scope", "version": "0.5.0" }
        }
    });
    let init_notif = serde_json::json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    });
    let call_req = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "kiroku_record",
            "arguments": {
                "author_agent": "qwen",
                "title": title,
                "narrative": narrative,
                "category": "research",
                "visibility": "group",
                "significance": "medium",
                "projects": ["qwen4-mechinterp", "qwen4-scope"],
                "tags": ["qwen4-scope", "steering-debrief", "relief-valve"]
            }
        }
    });

    writeln!(stdin, "{init_req}").map_err(|e| e.to_string())?;
    writeln!(stdin, "{init_notif}").map_err(|e| e.to_string())?;
    writeln!(stdin, "{call_req}").map_err(|e| e.to_string())?;
    let _ = stdin.flush();
    drop(stdin);

    let reader = BufReader::new(stdout);
    let mut episode_id = String::new();
    for line in reader.lines().flatten() {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) {
            if v.get("id").and_then(|x| x.as_i64()) == Some(2) {
                if let Some(err) = v.get("error") {
                    let _ = child.wait();
                    return Err(format!("kiroku_record error: {err}"));
                }
                if let Some(txt) = v["result"]["content"][0]["text"].as_str() {
                    if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(txt) {
                        episode_id = parsed["episode_id"].as_str().unwrap_or("recorded").to_string();
                    } else {
                        episode_id = "recorded".to_string();
                    }
                }
                break;
            }
        }
    }
    let _ = child.wait();
    if episode_id.is_empty() {
        Err("No episode_id returned from kiroku_record".into())
    } else {
        Ok(episode_id)
    }
}
