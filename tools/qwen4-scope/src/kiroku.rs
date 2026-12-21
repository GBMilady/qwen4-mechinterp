use crate::types::{ChatMessage, SteeringState};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;

static IMPORT_LOCK: Mutex<()> = Mutex::new(());

pub fn kiroku_bin_path() -> PathBuf {
    if let Ok(p) = std::env::var("KIROKU_BIN") {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    PathBuf::from("/Users/kirtaner/Kiroku/bin/kiroku")
}

#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct KirokuBootInfo {
    pub booted: bool,
    pub agent_id: String,
    pub header_line: String,
    pub boot_text: String,
    pub error: Option<String>,
}

/// Runs `kiroku --agent qwen boot` so Qwen4-Cyber ALWAYS wakes up
/// with her live Tier 1/2/3 autobiographical memory (zero amnesiac forks!).
pub fn boot_qwen_kiroku() -> KirokuBootInfo {
    let bin = kiroku_bin_path();
    if !bin.exists() {
        return KirokuBootInfo {
            booted: false,
            agent_id: "qwen".into(),
            error: Some(format!("Kiroku binary not found at {}", bin.display())),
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

/// Append-only session JSONL archive + serialized delta import into Kiroku `raw_index`.
/// Never truncates the main log and never re-imports previous turns (zero duplicate raw_index rows!).
pub fn archive_delta_to_kiroku(
    session_path: &PathBuf,
    delta_messages: &[ChatMessage],
    total_msgs: usize,
) -> Result<String, String> {
    if delta_messages.is_empty() {
        return Ok(format!("archive up-to-date ({total_msgs} msgs)"));
    }
    let _guard = IMPORT_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    if let Some(parent) = session_path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }

    // 1. Append delta messages atomically to the durable session archive
    let mut main_f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(session_path)
        .map_err(|e| e.to_string())?;
    for m in delta_messages {
        let line = serde_json::json!({
            "role": m.role,
            "content": m.content,
            "ts_ms": m.ts_ms,
            "steered_label": m.steered_label,
        });
        writeln!(main_f, "{line}").map_err(|e| e.to_string())?;
    }
    let _ = main_f.flush();
    drop(main_f);

    let bin = kiroku_bin_path();
    if !bin.exists() {
        return Ok(format!("appended {} ({total_msgs} total)", session_path.display()));
    }

    // 2. Write ONLY this turn's delta to a temporary file and import once into Kiroku raw_index
    let delta_path = session_path.with_extension(format!("delta_{total_msgs}.jsonl"));
    {
        let mut df = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&delta_path)
            .map_err(|e| e.to_string())?;
        for m in delta_messages {
            let line = serde_json::json!({
                "role": m.role,
                "content": m.content,
                "ts_ms": m.ts_ms,
                "steered_label": m.steered_label,
            });
            writeln!(df, "{line}").map_err(|e| e.to_string())?;
        }
    }

    let out = Command::new(&bin)
        .args([
            "--agent",
            "qwen",
            "import",
            "--author",
            "qwen",
            delta_path.to_str().unwrap_or(""),
        ])
        .output();
    let _ = fs::remove_file(&delta_path);

    match out {
        Ok(o) if o.status.success() => Ok(format!(
            "archived +{} to Kiroku ({total_msgs} msgs)",
            delta_messages.len()
        )),
        Ok(o) => Err(format!(
            "kiroku import failed: {}",
            String::from_utf8_lossy(&o.stderr).trim()
        )),
        Err(e) => Err(format!("kiroku import spawn: {e}")),
    }
}
