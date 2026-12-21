use crate::shadow::{
    parse_iso_utc_ms, parse_manifest, parse_shadow_record, SandboxManifest, ShadowEntry,
    ShadowEventKind, ShadowState,
};
use crate::types::{
    effective_in_think, lock_state, AtlasVaCoord, ReliefEvent, ScopeState, SteeringState,
    TelemetryEvent, MAX_WAVE_POINTS,
};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Default, Deserialize)]
pub struct TelemetryShardMeta {
    #[serde(default)]
    pub index: u32,
    #[serde(default)]
    pub file: String,
    #[serde(default)]
    #[allow(dead_code)]
    pub n_events: u64,
    #[serde(default)]
    #[allow(dead_code)]
    pub n_tokens: u64,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct TelemetryIndexDoc {
    #[serde(default)]
    pub shards: Vec<TelemetryShardMeta>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[allow(dead_code)]
pub struct SessionDigestSummary {
    #[serde(default)]
    pub total_turns: u64,
    #[serde(default)]
    pub steered_turns: u64,
    #[serde(default)]
    pub total_token_events: u64,
    #[serde(default)]
    pub total_shards: u64,
    #[serde(default)]
    pub relief_event_count: u64,
    #[serde(default)]
    pub mcp_call_count: u64,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct SessionDigestDoc {
    #[serde(default)]
    summary: SessionDigestSummary,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LogitLensCandidate {
    #[serde(default)]
    pub tok: String,
    #[serde(default)]
    pub p: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LogitLensFrame {
    #[serde(default)]
    pub ts_utc: String,
    #[serde(default)]
    pub t_mono_s: Option<f64>,
    #[serde(default)]
    pub n_gen: i32,
    #[serde(default)]
    pub spoken_token: String,
    #[serde(default)]
    pub lens_type: String,
    #[serde(default)]
    pub layers: BTreeMap<String, Vec<LogitLensCandidate>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayMarkerKind {
    SteeringEngage,
    SteeringDisarm,
    ReliefStepDown,
    ReliefPause,
    LoopAlarm,
    Conflict409,
    ShadowShell,
    ShadowHttp,
    HighSuppressionGap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JumpFilter {
    Steering,
    ReliefAlarm,
    ShadowAction,
    HighGap,
}

impl ReplayMarkerKind {
    pub fn matches_jump(self, f: JumpFilter) -> bool {
        match f {
            JumpFilter::Steering => matches!(self, Self::SteeringEngage | Self::SteeringDisarm),
            JumpFilter::ReliefAlarm => matches!(
                self,
                Self::ReliefStepDown | Self::ReliefPause | Self::LoopAlarm | Self::Conflict409
            ),
            JumpFilter::ShadowAction => matches!(self, Self::ShadowShell | Self::ShadowHttp),
            JumpFilter::HighGap => matches!(self, Self::HighSuppressionGap),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ReplayMarker {
    pub token_idx: usize,
    pub t_s: f64,
    pub kind: ReplayMarkerKind,
    pub label: String,
    pub detail: String,
    pub shadow_id: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct ReplayTokenStep {
    pub event: TelemetryEvent,
    pub t_s: f64,
    pub ts_ms: Option<i64>,
    pub in_think: bool,
}

#[derive(Debug, Clone)]
pub struct ReplaySession {
    pub session_id: String,
    pub archive_dir: PathBuf,
    pub tokens: Vec<ReplayTokenStep>,
    pub steering_timeline: Vec<(usize, SteeringState)>,
    pub relief_timeline: Vec<(usize, ReliefEvent)>,
    pub shadow_entries: Vec<(usize, f64, ShadowEntry)>,
    pub manifest: Option<SandboxManifest>,
    pub logit_lens_by_token: HashMap<usize, LogitLensFrame>,
    pub lens_type: String,
    pub lens_layers: Vec<String>,
    pub markers: Vec<ReplayMarker>,
    pub duration_s: f64,
    pub shard_count: usize,
    pub digest: Option<SessionDigestSummary>,
}

/// Resolves neural telemetry shard files in priority order:
/// 1. `telemetry_index.json` (`shards` ordered by `index`, ignoring dotfiles/path traversal)
/// 2. Sorted `neural_telemetry_*.jsonl` glob in `dir` (skipping macOS `._*` AppleDouble dotfiles)
/// 3. Legacy single-file `neural_telemetry.jsonl`
fn resolve_telemetry_shards(dir: &Path) -> Vec<PathBuf> {
    let idx_path = dir.join("telemetry_index.json");
    if let Ok(raw) = fs::read_to_string(&idx_path) {
        if let Ok(mut doc) = serde_json::from_str::<TelemetryIndexDoc>(&raw) {
            doc.shards.sort_by_key(|s| s.index);
            let mut from_idx = Vec::new();
            for s in doc.shards {
                let fname = Path::new(&s.file)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("");
                if fname.is_empty() || fname.starts_with('.') {
                    continue;
                }
                let p = dir.join(fname);
                if p.is_file() && !from_idx.contains(&p) {
                    from_idx.push(p);
                }
            }
            if !from_idx.is_empty() {
                return from_idx;
            }
        }
    }

    if let Ok(entries) = fs::read_dir(dir) {
        let mut globbed: Vec<(String, PathBuf)> = Vec::new();
        for ent in entries.flatten() {
            let p = ent.path();
            if !p.is_file() {
                continue;
            }
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with('.') {
                continue;
            }
            if name.starts_with("neural_telemetry_") && name.ends_with(".jsonl") {
                globbed.push((name.to_string(), p));
            }
        }
        if !globbed.is_empty() {
            globbed.sort_by(|a, b| a.0.cmp(&b.0));
            return globbed.into_iter().map(|(_, p)| p).collect();
        }
    }

    let legacy = dir.join("neural_telemetry.jsonl");
    if legacy.is_file() {
        vec![legacy]
    } else {
        Vec::new()
    }
}

impl ReplaySession {
    pub fn has_logit_lens(&self) -> bool {
        !self.logit_lens_by_token.is_empty()
    }

    pub fn count_jump_targets(&self, f: JumpFilter) -> usize {
        self.markers.iter().filter(|m| m.kind.matches_jump(f)).count()
    }

    /// Loads a full synchronized Black-Box Shadow Archive session directory (sharded `telemetry_index.json` /
    /// `neural_telemetry_NNNN.jsonl` OR legacy `neural_telemetry.jsonl`, plus `session_digest.json`)
    /// into an indexed in-memory flight recorder with instant scrubbing across all lanes.
    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let (dir, neural_paths) = if path.is_dir() {
            (path.to_path_buf(), resolve_telemetry_shards(path))
        } else {
            let parent = path.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| PathBuf::from("."));
            let files = if path.is_file() { vec![path.to_path_buf()] } else { Vec::new() };
            (parent, files)
        };
        let shard_count = neural_paths.len();

        let session_id = dir
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty() && *s != ".")
            .unwrap_or("replay_session")
            .to_string();

        let mut tokens: Vec<ReplayTokenStep> = Vec::new();
        let mut steering_timeline: Vec<(usize, SteeringState)> = Vec::new();
        let mut relief_timeline: Vec<(usize, ReliefEvent)> = Vec::new();
        let mut markers: Vec<ReplayMarker> = Vec::new();

        let mut base_mono: Option<f64> = None;
        let mut base_ts_ms: Option<i64> = None;
        let mut last_t_s: f64 = 0.0;

        for neural_path in &neural_paths {
            let f = File::open(neural_path)
                .map_err(|e| format!("Cannot read {}: {e}", neural_path.display()))?;
            let reader = BufReader::new(f);
            for line_res in reader.lines() {
                let Ok(line) = line_res else { continue };
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(outer) = serde_json::from_str::<serde_json::Value>(trimmed) else {
                    continue;
                };
                // Support both direct JSON payloads and `{event, data, ts_utc, t_mono_s}` wrappers
                let wrapper_event = outer.get("event").and_then(|v| v.as_str()).unwrap_or("");
                let outer_ts_utc = outer.get("ts_utc").and_then(|v| v.as_str()).unwrap_or("");
                let outer_mono = outer.get("t_mono_s").and_then(|v| v.as_f64());
                let payload = outer.get("data").unwrap_or(&outer);

                let ev_type = payload
                    .get("type")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(wrapper_event);

                let ts_ms = payload
                    .get("ts_utc")
                    .and_then(|v| v.as_str())
                    .and_then(parse_iso_utc_ms)
                    .or_else(|| parse_iso_utc_ms(outer_ts_utc));
                let mono = payload
                    .get("t_mono_s")
                    .and_then(|v| v.as_f64())
                    .or(outer_mono);

                if base_mono.is_none() {
                    base_mono = mono;
                }
                if base_ts_ms.is_none() {
                    base_ts_ms = ts_ms;
                }

                let cur_idx = tokens.len();
                let compute_t = |mono_opt: Option<f64>, ts_opt: Option<i64>, prev: f64, is_tok: bool| -> f64 {
                    if let (Some(m), Some(b)) = (mono_opt, base_mono) {
                        (m - b).max(prev)
                    } else if let (Some(t), Some(b)) = (ts_opt, base_ts_ms) {
                        ((t - b) as f64 / 1000.0).max(prev)
                    } else if is_tok {
                        prev + 0.032
                    } else {
                        prev
                    }
                };

                if ev_type == "token" || payload.get("state").is_some() {
                    if let Ok(mut tev) = serde_json::from_value::<TelemetryEvent>(payload.clone()) {
                        let t_s = compute_t(mono, ts_ms, last_t_s, true);
                        last_t_s = t_s;
                        if let Some(ms) = ts_ms {
                            tev.ts_ms = ms;
                        } else if let Some(b) = base_ts_ms {
                            tev.ts_ms = b + (t_s * 1000.0) as i64;
                        } else {
                            tev.ts_ms = (t_s * 1000.0) as i64;
                        }
                        let in_think = effective_in_think(&tev);
                        tokens.push(ReplayTokenStep {
                            event: tev,
                            t_s,
                            ts_ms: Some(if let Some(ms) = ts_ms { ms } else { (t_s * 1000.0) as i64 }),
                            in_think,
                        });
                    }
                } else if ev_type == "relief" {
                    if let Ok(mut rev) = serde_json::from_value::<ReliefEvent>(payload.clone()) {
                        let t_s = compute_t(mono, ts_ms, last_t_s, false);
                        rev.ts_ms = ts_ms.unwrap_or((t_s * 1000.0) as i64);
                        let tok_i = cur_idx.saturating_sub(1);
                        let (kind, lbl) = if rev.is_loop_alarm() {
                            (ReplayMarkerKind::LoopAlarm, "LOOP ALARM".to_string())
                        } else if rev.tier == 2 {
                            (ReplayMarkerKind::ReliefStepDown, "STEP DOWN".to_string())
                        } else if rev.tier == 3 {
                            (ReplayMarkerKind::ReliefPause, "PAUSE HOLD".to_string())
                        } else if rev.tier == 4 {
                            (ReplayMarkerKind::SteeringDisarm, "T4 DISARM".to_string())
                        } else {
                            (ReplayMarkerKind::ReliefStepDown, format!("T{} RELIEF", rev.tier))
                        };
                        markers.push(ReplayMarker {
                            token_idx: tok_i,
                            t_s,
                            kind,
                            label: lbl,
                            detail: rev.short_summary(),
                            shadow_id: None,
                        });
                        relief_timeline.push((tok_i, rev));
                    }
                } else if ev_type == "steering" {
                    if let Ok(st) = serde_json::from_value::<SteeringState>(payload.clone()) {
                        let t_s = compute_t(mono, ts_ms, last_t_s, false);
                        let tok_i = cur_idx.saturating_sub(1);
                        let (kind, lbl, det) = if st.active {
                            (
                                ReplayMarkerKind::SteeringEngage,
                                format!("ENGAGE α={:.2}", st.alpha),
                                format!("{} ({})", st.label, st.lease.tool_scope),
                            )
                        } else {
                            (
                                ReplayMarkerKind::SteeringDisarm,
                                "DISARM".to_string(),
                                if st.label.is_empty() { "steering disarmed".into() } else { st.label.clone() },
                            )
                        };
                        markers.push(ReplayMarker {
                            token_idx: tok_i,
                            t_s,
                            kind,
                            label: lbl,
                            detail: det,
                            shadow_id: None,
                        });
                        steering_timeline.push((tok_i, st));
                    }
                }
            }
        }

        // Load compact session_digest.json summary if present
        let digest = fs::read_to_string(dir.join("session_digest.json"))
            .ok()
            .and_then(|raw| serde_json::from_str::<SessionDigestDoc>(&raw).ok())
            .map(|d| d.summary);

        // Load sandbox_manifest.json if present
        let manifest_path = dir.join("sandbox_manifest.json");
        let manifest = fs::read_to_string(&manifest_path)
            .ok()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
            .map(|v| parse_manifest(&v));

        // Load shadow JSONL files (tool_shell_shadow.jsonl, http_wire.jsonl, steering_audit.jsonl)
        let mut raw_shadow: Vec<(Option<f64>, ShadowEntry)> = Vec::new();
        let mut next_shadow_id: u64 = 1;
        for (fname, kind) in [
            ("tool_shell_shadow.jsonl", ShadowEventKind::ShellTool),
            ("http_wire.jsonl", ShadowEventKind::HttpWire),
            ("steering_audit.jsonl", ShadowEventKind::SteeringAudit),
        ] {
            let fpath = dir.join(fname);
            if let Ok(raw) = fs::read_to_string(&fpath) {
                for line in raw.lines() {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
                        let mono = val.get("t_mono_s").and_then(|v| v.as_f64());
                        let mut entry = parse_shadow_record(kind, &val);
                        entry.id = next_shadow_id;
                        next_shadow_id += 1;
                        if base_ts_ms.is_none() {
                            base_ts_ms = entry.ts_ms;
                        }
                        if base_mono.is_none() {
                            base_mono = mono;
                        }
                        raw_shadow.push((mono, entry));
                    }
                }
            }
        }

        // Map shadow entries onto shared timeline t_s & nearest token_idx
        let mut shadow_entries: Vec<(usize, f64, ShadowEntry)> = Vec::with_capacity(raw_shadow.len());
        for (mono, entry) in raw_shadow {
            let t_s = if let (Some(m), Some(b)) = (mono, base_mono) {
                (m - b).max(0.0)
            } else if let (Some(ms), Some(b)) = (entry.ts_ms, base_ts_ms) {
                ((ms - b) as f64 / 1000.0).max(0.0)
            } else {
                0.0
            };
            let tok_idx = nearest_token_for_time(&tokens, t_s, entry.ts_ms);
            let mkind = match entry.kind {
                ShadowEventKind::ShellTool => ReplayMarkerKind::ShadowShell,
                ShadowEventKind::HttpWire => {
                    if entry.is_409 {
                        ReplayMarkerKind::Conflict409
                    } else {
                        ReplayMarkerKind::ShadowHttp
                    }
                }
                ShadowEventKind::SteeringAudit => {
                    if entry.is_alarm {
                        ReplayMarkerKind::LoopAlarm
                    } else if entry.is_409 {
                        ReplayMarkerKind::Conflict409
                    } else if entry.headline.to_ascii_lowercase().contains("disarm")
                        || entry.headline.to_ascii_lowercase().contains("revoke")
                    {
                        ReplayMarkerKind::SteeringDisarm
                    } else if entry.headline.to_ascii_lowercase().contains("pause") {
                        ReplayMarkerKind::ReliefPause
                    } else if entry.headline.to_ascii_lowercase().contains("step") {
                        ReplayMarkerKind::ReliefStepDown
                    } else {
                        ReplayMarkerKind::SteeringEngage
                    }
                }
            };
            markers.push(ReplayMarker {
                token_idx: tok_idx,
                t_s,
                kind: mkind,
                label: entry.status_badge.clone(),
                detail: entry.headline.clone(),
                shadow_id: Some(entry.id),
            });
            shadow_entries.push((tok_idx, t_s, entry));
        }
        shadow_entries.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.2.id.cmp(&b.2.id)));

        // Detect high suppression-gap peaks across tokens for instant Jump-to-High-Gap navigation
        if tokens.len() >= 4 {
            let mut gaps: Vec<f32> = tokens.iter().map(|t| t.event.inner_thought.suppression_gap).collect();
            gaps.sort_by(|a, b| a.total_cmp(b));
            let p85 = gaps[((gaps.len() as f32) * 0.85) as usize].max(0.052);
            let mut last_gap_idx: Option<usize> = None;
            for (i, step) in tokens.iter().enumerate() {
                let g = step.event.inner_thought.suppression_gap;
                if g >= p85 {
                    let prev_g = if i > 0 { tokens[i - 1].event.inner_thought.suppression_gap } else { 0.0 };
                    let next_g = if i + 1 < tokens.len() { tokens[i + 1].event.inner_thought.suppression_gap } else { 0.0 };
                    let is_peak = g >= prev_g && g >= next_g;
                    let spaced = last_gap_idx.map(|p| i >= p + 8).unwrap_or(true);
                    if is_peak && spaced {
                        last_gap_idx = Some(i);
                        let l20 = step.event.state.top3_l20.first().map(|e| e.emotion.as_str()).unwrap_or("--");
                        let l39 = step.event.state.top3_l39.first().map(|e| e.emotion.as_str()).unwrap_or("--");
                        markers.push(ReplayMarker {
                            token_idx: i,
                            t_s: step.t_s,
                            kind: ReplayMarkerKind::HighSuppressionGap,
                            label: format!("GAP {:.3}", g),
                            detail: format!("L20 {l20} → L39 {l39} (gap {:.3})", g),
                            shadow_id: None,
                        });
                    }
                }
            }
        }

        // Load OPTIONAL 7th file: `logit_lens_replay.jsonl` (cleanly hidden if absent!)
        let mut logit_lens_by_token: HashMap<usize, LogitLensFrame> = HashMap::new();
        let mut lens_type = String::new();
        let mut lens_layers_set: Vec<String> = Vec::new();
        let lens_path = dir.join("logit_lens_replay.jsonl");
        if lens_path.exists() {
            if let Ok(raw) = fs::read_to_string(&lens_path) {
                for line in raw.lines() {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Ok(frame) = serde_json::from_str::<LogitLensFrame>(trimmed) {
                        if lens_type.is_empty() && !frame.lens_type.is_empty() {
                            lens_type = frame.lens_type.clone();
                        }
                        for k in frame.layers.keys() {
                            if !lens_layers_set.contains(k) {
                                lens_layers_set.push(k.clone());
                            }
                        }
                        let ts_ms = parse_iso_utc_ms(&frame.ts_utc);
                        let t_s_opt = frame
                            .t_mono_s
                            .and_then(|m| base_mono.map(|b| (m - b).max(0.0)))
                            .or_else(|| ts_ms.and_then(|ms| base_ts_ms.map(|b| ((ms - b) as f64 / 1000.0).max(0.0))));

                        let tok_idx = if let Some(t_s) = t_s_opt {
                            nearest_token_for_time(&tokens, t_s, ts_ms)
                        } else if frame.n_gen > 0 {
                            tokens
                                .iter()
                                .position(|s| s.event.n_gen == frame.n_gen)
                                .unwrap_or_else(|| ((frame.n_gen - 1) as usize).min(tokens.len().saturating_sub(1)))
                        } else {
                            0
                        };
                        if !tokens.is_empty() {
                            logit_lens_by_token.insert(tok_idx, frame);
                        }
                    }
                }
            }
        }
        lens_layers_set.sort_by_key(|l| {
            l.trim_start_matches('L')
                .parse::<u32>()
                .unwrap_or(999)
        });

        markers.sort_by(|a, b| a.token_idx.cmp(&b.token_idx).then_with(|| a.t_s.total_cmp(&b.t_s)));

        let max_shadow_t = shadow_entries.iter().map(|x| x.1).fold(0.0_f64, f64::max);
        let duration_s = last_t_s.max(max_shadow_t).max(0.032);

        if tokens.is_empty() && shadow_entries.is_empty() && manifest.is_none() {
            return Err(format!("No replayable telemetry or shadow records found in {}", dir.display()));
        }

        Ok(Self {
            session_id,
            archive_dir: dir,
            tokens,
            steering_timeline,
            relief_timeline,
            shadow_entries,
            manifest,
            logit_lens_by_token,
            lens_type,
            lens_layers: lens_layers_set,
            markers,
            duration_s,
            shard_count,
            digest,
        })
    }

    /// Generates an interactive synthetic DAW flight-recorder session so `--demo` users can test
    /// scrubbing, jump-to-event pins, shadow action inspection, and the optional Tuned Lens track offline!
    pub fn build_synthetic_demo(l27_coords: &[AtlasVaCoord]) -> Self {
        let mut tokens = Vec::with_capacity(160);
        let mut steering_timeline = Vec::new();
        let mut relief_timeline = Vec::new();
        let mut markers = Vec::new();
        let mut logit_lens_by_token = HashMap::new();
        let base_ms: i64 = 1_797_830_000_000;

        let script: &[(&str, bool)] = &[
            ("<think>", true), ("Checking", true), (" patch", true), (" 0074e", true), (" tool", true),
            (" scope", true), (" guard", true), (" and", true), (" consent", true), (" ceiling...", true),
            (" Feels", true), (" tense", true), (" when", true), (" alpha", true), (" climbs", true),
            (" fast.", true), (" Keep", true), (" response", true), (" calm", true), (" and", true),
            (" precise.", true), ("</think>", false), ("\n", false), ("Audit", false), (" verified:", false),
            (" all", false), (" safety", false), (" checks", false), (" hold", false), (" steady", false),
            (" under", false), (" live", false), (" steering.", false),
        ];

        for i in 0..160usize {
            let t_s = i as f64 * 0.08;
            let tf = i as f32 * 0.09;
            let (raw_tok, in_th) = script[i % script.len()];
            let is_steered = i >= 38 && i < 116;
            let alpha = if i >= 88 && i < 116 {
                0.05
            } else if is_steered {
                0.10
            } else {
                0.0
            };
            let v27 = (0.045 * (tf * 0.7).sin() + if is_steered { 0.055 } else { 0.0 }).clamp(-0.12, 0.12);
            let a27 = (0.035 * (tf * 1.1).cos() + if in_th { 0.03 } else { -0.02 }).clamp(-0.12, 0.12);
            let v20 = v27 + if in_th { -0.045 } else { 0.018 * (tf * 1.7).sin() };
            let a20 = a27 + if in_th { 0.052 } else { 0.015 };
            let v39 = v27 * 0.72;
            let a39 = a27 * 0.55;
            let gap = ((v20 - v39).hypot(a20 - a39)).clamp(0.008, 0.11);
            let l21_coh = if raw_tok == "</think>" { 0.354 } else if in_th { 0.108 } else { 0.215 };
            let rpe_val = 0.25 + 0.55 * (tf * 0.5).sin() + if is_steered { 0.2 } else { 0.0 };
            let n423 = if raw_tok == "</think>" { -0.181 } else { -0.045 + 0.03 * (tf * 1.3).cos() };

            let mut ev = TelemetryEvent::default();
            ev.n_gen = (i as i32) + 1;
            ev.token = raw_tok.to_string();
            ev.logprob = -0.18 - 0.12 * (tf * 0.8).sin().abs();
            ev.prob = ev.logprob.exp();
            ev.tok_per_s = 128.0;
            ev.ts_ms = base_ms + (t_s * 1000.0) as i64;
            ev.state.v_10 = v20 * 1.05;
            ev.state.a_10 = a20 * 1.08;
            ev.state.v_20 = v20;
            ev.state.a_20 = a20;
            ev.state.v_27 = v27;
            ev.state.a_27 = a27;
            ev.state.v_39 = v39;
            ev.state.a_39 = a39;
            ev.turbulence.index = if i >= 80 && i <= 92 { 0.84 } else { 0.22 + 0.14 * (tf * 1.4).sin().abs() };
            ev.turbulence.entropy_bits = if raw_tok == "</think>" { 1.41 } else if i >= 104 && i <= 116 { 0.35 } else { 0.92 };
            ev.workspace.l21_coherence = l21_coh;
            ev.workspace.l39_coherence = 0.51;
            ev.rpe.value = rpe_val;
            ev.rpe.delta = 0.08 * (tf * 1.2).cos();
            ev.inner_thought.in_think = in_th;
            ev.inner_thought.suppression_gap = gap;
            ev.champions.L32_N423.val = n423;
            ev.champions.L32_N423.z = n423 * 4.5;
            ev.champions.L10_N277.val = if in_th { 0.88 } else { 0.22 };
            ev.champions.L10_N277.z = if in_th { 1.4 } else { 0.2 };
            ev.whole_brain_v4.L39_N189_think_switch = if in_th { 2.30 } else { -0.49 };
            ev.whole_brain_v4.L12_E076_think_expert = in_th;
            ev.whole_brain_v4.L03_E158_spoken_expert = !in_th;
            ev.steering.active = is_steered;
            ev.steering.alpha = alpha;
            ev.steering.label = if is_steered { "gratitude_L16_L20_target".into() } else { String::new() };
            ev.steering.consent_opt_in = is_steered;
            if let Some(first) = l27_coords.first() {
                ev.state.top5_l27.push(crate::types::EmotionScore {
                    emotion: if v27 > 0.03 { "grateful".into() } else { first.emotion.clone() },
                    score: 0.22,
                });
                ev.state.top5_l10.push(crate::types::EmotionScore {
                    emotion: if in_th { "vigilant".into() } else { "curious".into() },
                    score: 0.19,
                });
                ev.state.top3_l20.push(crate::types::EmotionScore {
                    emotion: if in_th { "tense".into() } else { "warm".into() },
                    score: 0.21,
                });
                ev.state.top3_l39.push(crate::types::EmotionScore {
                    emotion: "calm".into(),
                    score: 0.24,
                });
            }

            // Sample optional offline Logit/Tuned Lens frame matching empirically validated L35->L37->L38 emergence!
            // (Phase 1 offline feasibility proved L03-L27 raw logit lens is 0.0% top-1 due to 4-stream HC rotation;
            // real pre-surface lexical precursors emerge at L35 QSA [52.2% top-5] and sharpen across L37-L38 GDN [94-97% top-5].)
            let mut layers = BTreeMap::new();
            layers.insert(
                "L35".to_string(),
                vec![
                    LogitLensCandidate { tok: if in_th { "caution".into() } else { "breath".into() }, p: 0.24 },
                    LogitLensCandidate { tok: raw_tok.trim().into(), p: 0.18 },
                    LogitLensCandidate { tok: "steady".into(), p: 0.13 },
                ],
            );
            layers.insert(
                "L37".to_string(),
                vec![
                    LogitLensCandidate { tok: raw_tok.trim().into(), p: 0.64 },
                    LogitLensCandidate { tok: "measured".into(), p: 0.16 },
                    LogitLensCandidate { tok: "clear".into(), p: 0.09 },
                ],
            );
            layers.insert(
                "L38".to_string(),
                vec![
                    LogitLensCandidate { tok: raw_tok.trim().into(), p: 0.81 },
                    LogitLensCandidate { tok: "verified".into(), p: 0.11 },
                ],
            );
            logit_lens_by_token.insert(
                i,
                LogitLensFrame {
                    ts_utc: format!("2026-12-21T04:00:{:02}Z", (i / 12) % 60),
                    t_mono_s: Some(t_s),
                    n_gen: (i as i32) + 1,
                    spoken_token: raw_tok.to_string(),
                    lens_type: "raw_logit_lens_L35_L38 [DEMO]".to_string(),
                    layers,
                },
            );

            tokens.push(ReplayTokenStep {
                event: ev,
                t_s,
                ts_ms: Some(base_ms + (t_s * 1000.0) as i64),
                in_think: in_th,
            });
        }

        // Steering & relief timeline markers
        let mut st_on = SteeringState::default();
        st_on.active = true;
        st_on.alpha = 0.10;
        st_on.label = "gratitude_L16_L20_target".into();
        st_on.lease.active = true;
        st_on.lease.tool_scope = "narrow_sandbox".into();
        steering_timeline.push((38, st_on.clone()));
        markers.push(ReplayMarker {
            token_idx: 38,
            t_s: 38.0 * 0.08,
            kind: ReplayMarkerKind::SteeringEngage,
            label: "ENGAGE α=0.10".into(),
            detail: "gratitude_L16_L20_target (narrow_sandbox)".into(),
            shadow_id: None,
        });

        let mut rev_t2 = ReliefEvent::default();
        rev_t2.tier = 2;
        rev_t2.action = "step_down".into();
        rev_t2.token = "[STEP_DOWN]".into();
        rev_t2.alpha = Some(0.05);
        relief_timeline.push((88, rev_t2));
        markers.push(ReplayMarker {
            token_idx: 88,
            t_s: 88.0 * 0.08,
            kind: ReplayMarkerKind::ReliefStepDown,
            label: "T2 STEP_DOWN".into(),
            detail: "Ratcheted α 0.10 → 0.05".into(),
            shadow_id: None,
        });

        let mut rev_t3 = ReliefEvent::default();
        rev_t3.tier = 3;
        rev_t3.action = "auto_loop_alarm_pause".into();
        rev_t3.rep_ratio = Some(0.68);
        rev_t3.max_motif = Some(8);
        rev_t3.mean_entropy_bits = Some(0.35);
        rev_t3.detected_period = Some(4);
        relief_timeline.push((116, rev_t3));
        markers.push(ReplayMarker {
            token_idx: 116,
            t_s: 116.0 * 0.08,
            kind: ReplayMarkerKind::LoopAlarm,
            label: "LOOP ALARM T3".into(),
            detail: "Auto-paused: rep 68% · P=4 · 0.35b".into(),
            shadow_id: None,
        });

        let shadow_entries = vec![
            (
                24,
                24.0 * 0.08,
                ShadowEntry {
                    id: 1,
                    kind: ShadowEventKind::HttpWire,
                    ts_utc: "2026-12-21T04:00:02Z".into(),
                    ts_ms: Some(base_ms + 1920),
                    turn_id: "turn_01".into(),
                    headline: "POST /v1/chat/completions → 200 OK (412ms)".into(),
                    subline: "narrow_sandbox · <think> + spoken".into(),
                    status_badge: "HTTP 200".into(),
                    status_ok: Some(true),
                    is_409: false,
                    is_alarm: false,
                    duration_ms: Some(412.0),
                    cwd: String::new(),
                    stdout: String::new(),
                    stderr: String::new(),
                    git_status: String::new(),
                    detail_text: "turn_01 · system_prompt_sha256_16=a1b2c3d4e5f60718".into(),
                },
            ),
            (
                62,
                62.0 * 0.08,
                ShadowEntry {
                    id: 2,
                    kind: ShadowEventKind::ShellTool,
                    ts_utc: "2026-12-21T04:00:05Z".into(),
                    ts_ms: Some(base_ms + 4960),
                    turn_id: "turn_01".into(),
                    headline: "pytest tests/test_patch0074e.py -q".into(),
                    subline: "cwd=/tmp/qwen4-cow-sandbox · 184ms".into(),
                    status_badge: "EXIT 0".into(),
                    status_ok: Some(true),
                    is_409: false,
                    is_alarm: false,
                    duration_ms: Some(184.0),
                    cwd: "/tmp/qwen4-cow-sandbox".into(),
                    stdout: "7 passed in 0.14s".into(),
                    stderr: String::new(),
                    git_status: "clean".into(),
                    detail_text: "Stage 2 APFS CoW isolated shell call".into(),
                },
            ),
            (
                98,
                98.0 * 0.08,
                ShadowEntry {
                    id: 3,
                    kind: ShadowEventKind::HttpWire,
                    ts_utc: "2026-12-21T04:00:08Z".into(),
                    ts_ms: Some(base_ms + 7840),
                    turn_id: "turn_02".into(),
                    headline: "POST /v1/chat/completions → 409 CONFLICT (tool_scope)".into(),
                    subline: "Blocked forbidden tool while steered".into(),
                    status_badge: "409 CONFLICT".into(),
                    status_ok: Some(false),
                    is_409: true,
                    is_alarm: false,
                    duration_ms: Some(4.2),
                    cwd: String::new(),
                    stdout: String::new(),
                    stderr: "HTTP 409 conflict_error: tool_scope=narrow_sandbox".into(),
                    git_status: String::new(),
                    detail_text: "Fail-closed Patch 0074d guard triggered".into(),
                },
            ),
        ];

        for (ti, ts, se) in &shadow_entries {
            markers.push(ReplayMarker {
                token_idx: *ti,
                t_s: *ts,
                kind: if se.is_409 {
                    ReplayMarkerKind::Conflict409
                } else if se.kind == ShadowEventKind::ShellTool {
                    ReplayMarkerKind::ShadowShell
                } else {
                    ReplayMarkerKind::ShadowHttp
                },
                label: se.status_badge.clone(),
                detail: se.headline.clone(),
                shadow_id: Some(se.id),
            });
        }
        markers.push(ReplayMarker {
            token_idx: 20,
            t_s: 20.0 * 0.08,
            kind: ReplayMarkerKind::HighSuppressionGap,
            label: "GAP 0.086".into(),
            detail: "L20 tense → L39 calm (gap 0.086)".into(),
            shadow_id: None,
        });
        markers.sort_by(|a, b| a.token_idx.cmp(&b.token_idx).then_with(|| a.t_s.total_cmp(&b.t_s)));

        Self {
            session_id: "synthetic_flight_recorder_demo".into(),
            archive_dir: PathBuf::from("demo://synthetic_flight_recorder"),
            tokens,
            steering_timeline,
            relief_timeline,
            shadow_entries,
            manifest: Some(SandboxManifest {
                stage: "stage2_apfs_cow".into(),
                tool_scope: "narrow_sandbox".into(),
                source_dir: "/Volumes/External NVMe/Development/qwen4-mechinterp".into(),
                cow_dir: "/tmp/qwen4-cow-sandbox".into(),
                archive_dir: "demo://synthetic_flight_recorder".into(),
                storage_tier: "lacie_exfat".into(),
                cow_clone_ms: Some(14.8),
                secret_denylist_count: Some(18),
                cow_cleaned: Some(true),
                exit_code: Some(0),
                ..SandboxManifest::default()
            }),
            logit_lens_by_token,
            lens_type: "raw_logit_lens_L35_L38 [DEMO]".into(),
            lens_layers: vec!["L35".into(), "L37".into(), "L38".into()],
            markers,
            duration_s: 160.0 * 0.08,
            shard_count: 1,
            digest: Some(SessionDigestSummary {
                total_turns: 2,
                steered_turns: 1,
                total_token_events: 160,
                total_shards: 1,
                relief_event_count: 2,
                mcp_call_count: 1,
            }),
        }
    }
}

fn nearest_token_for_time(tokens: &[ReplayTokenStep], t_s: f64, ts_ms: Option<i64>) -> usize {
    if tokens.is_empty() {
        return 0;
    }
    if let Some(ms) = ts_ms {
        if tokens.first().and_then(|t| t.ts_ms).is_some() {
            let pos = tokens.partition_point(|s| s.ts_ms.unwrap_or(0) < ms);
            if pos >= tokens.len() {
                return tokens.len() - 1;
            }
            if pos == 0 {
                return 0;
            }
            let d0 = (tokens[pos - 1].ts_ms.unwrap_or(0) - ms).abs();
            let d1 = (tokens[pos].ts_ms.unwrap_or(0) - ms).abs();
            return if d0 <= d1 { pos - 1 } else { pos };
        }
    }
    let pos = tokens.partition_point(|s| s.t_s < t_s);
    if pos >= tokens.len() {
        tokens.len() - 1
    } else if pos == 0 {
        0
    } else if (t_s - tokens[pos - 1].t_s).abs() <= (tokens[pos].t_s - t_s).abs() {
        pos - 1
    } else {
        pos
    }
}

pub struct ReplayController {
    pub session: Option<Arc<ReplaySession>>,
    pub cursor: usize,
    pub playing: bool,
    pub speed: f32,
    pub acc_s: f64,
    pub last_wall_s: f64,
    pub selected_shadow_id: Option<u64>,
    pub load_error: Option<String>,
}

impl Default for ReplayController {
    fn default() -> Self {
        Self {
            session: None,
            cursor: 0,
            playing: false,
            speed: 1.0,
            acc_s: 0.0,
            last_wall_s: 0.0,
            selected_shadow_id: None,
            load_error: None,
        }
    }
}

impl ReplayController {
    pub fn is_active(&self) -> bool {
        self.session.is_some()
    }

    pub fn load_session(
        &mut self,
        session: ReplaySession,
        auto_play: bool,
        state: &Arc<Mutex<ScopeState>>,
        shadow_state: &Arc<Mutex<ShadowState>>,
    ) {
        self.session = Some(Arc::new(session));
        self.cursor = 0;
        self.playing = auto_play;
        self.acc_s = 0.0;
        self.last_wall_s = 0.0;
        self.selected_shadow_id = None;
        self.load_error = None;
        self.seek_to(0, state, shadow_state);
    }

    pub fn load_path(
        &mut self,
        path: &Path,
        auto_play: bool,
        state: &Arc<Mutex<ScopeState>>,
        shadow_state: &Arc<Mutex<ShadowState>>,
    ) {
        match ReplaySession::load_from_path(path) {
            Ok(sess) => self.load_session(sess, auto_play, state, shadow_state),
            Err(e) => {
                self.load_error = Some(e.clone());
                let mut g = lock_state(state);
                g.status_msg = format!("REPLAY ERR: {e}");
                g.bump_rev();
            }
        }
    }

    /// Reconstructs `ScopeState` and `ShadowState` cleanly up through `target_idx` in <1.5ms!
    pub fn seek_to(
        &mut self,
        target_idx: usize,
        state: &Arc<Mutex<ScopeState>>,
        shadow_state: &Arc<Mutex<ShadowState>>,
    ) {
        let Some(sess) = self.session.as_ref().cloned() else {
            return;
        };
        let n = sess.tokens.len();
        let idx = if n == 0 { 0 } else { target_idx.min(n - 1) };
        self.cursor = idx;
        self.acc_s = 0.0;

        {
            let mut g = lock_state(state);
            g.clear_traces();
            g.upstream_connected = true;
            g.basis_loaded = true;
            g.steering = SteeringState::default();
            g.current_lease_t4_revoked = false;
            g.relief_counts = [0; 5];

            if n > 0 {
                let win_start = idx.saturating_sub(MAX_WAVE_POINTS - 1);
                let mut st_ptr = 0usize;
                let mut rel_ptr = 0usize;

                // Apply any steering/relief events prior to window start so state is exact at win_start
                while st_ptr < sess.steering_timeline.len() && sess.steering_timeline[st_ptr].0 < win_start {
                    g.apply_steering_state(sess.steering_timeline[st_ptr].1.clone());
                    st_ptr += 1;
                }
                while rel_ptr < sess.relief_timeline.len() && sess.relief_timeline[rel_ptr].0 < win_start {
                    g.push_relief(sess.relief_timeline[rel_ptr].1.clone());
                    rel_ptr += 1;
                }

                for i in win_start..=idx {
                    while st_ptr < sess.steering_timeline.len() && sess.steering_timeline[st_ptr].0 <= i {
                        g.apply_steering_state(sess.steering_timeline[st_ptr].1.clone());
                        st_ptr += 1;
                    }
                    g.push_event(sess.tokens[i].event.clone());
                    while rel_ptr < sess.relief_timeline.len() && sess.relief_timeline[rel_ptr].0 <= i {
                        g.push_relief(sess.relief_timeline[rel_ptr].1.clone());
                        rel_ptr += 1;
                    }
                }
                g.total_events = (idx + 1) as u64;
                let cur_t = sess.tokens[idx].t_s;
                g.status_msg = format!(
                    "REPLAY · {} · {}/{} ({:.2}s / {:.2}s)",
                    sess.session_id,
                    idx + 1,
                    n,
                    cur_t,
                    sess.duration_s
                );
            } else {
                g.status_msg = format!("REPLAY · {} (shadow-only archive)", sess.session_id);
            }
            g.bump_rev();
        }

        // Sync ShadowState with the archive's shadow entries & manifest
        {
            let mut sg = lock_state(shadow_state);
            sg.auto_follow = false;
            sg.selected_archive_dir = Some(sess.archive_dir.clone());
            let tier = sess
                .manifest
                .as_ref()
                .map(|m| m.storage_tier.clone())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    if sess.archive_dir.to_string_lossy().contains("LaCie") {
                        "lacie_exfat".into()
                    } else {
                        "nvme_spool".into()
                    }
                });
            sg.reset_session(
                sess.session_id.clone(),
                "replay".into(),
                tier,
                sess.archive_dir.display().to_string(),
                String::new(),
                None,
                "REPLAY",
            );
            sg.manifest = sess.manifest.clone();
            for (ti, _, entry) in &sess.shadow_entries {
                if n == 0 || *ti <= idx {
                    match entry.kind {
                        ShadowEventKind::ShellTool => sg.count_shell += 1,
                        ShadowEventKind::HttpWire => sg.count_http += 1,
                        ShadowEventKind::SteeringAudit => sg.count_audit += 1,
                    }
                    if entry.is_409 {
                        sg.count_409 += 1;
                    }
                    sg.entries.push_back(entry.clone());
                }
            }
            sg.bump_rev();
        }
    }

    pub fn step_by(
        &mut self,
        delta: isize,
        state: &Arc<Mutex<ScopeState>>,
        shadow_state: &Arc<Mutex<ShadowState>>,
    ) {
        let Some(sess) = self.session.as_ref() else {
            return;
        };
        if sess.tokens.is_empty() {
            return;
        }
        let max_i = (sess.tokens.len() - 1) as isize;
        let next = (self.cursor as isize + delta).clamp(0, max_i) as usize;
        self.playing = false;
        self.seek_to(next, state, shadow_state);
    }

    pub fn jump_event(
        &mut self,
        filter: JumpFilter,
        forward: bool,
        state: &Arc<Mutex<ScopeState>>,
        shadow_state: &Arc<Mutex<ShadowState>>,
    ) -> Option<ReplayMarker> {
        let sess = self.session.as_ref()?.clone();
        let matching: Vec<&ReplayMarker> = sess
            .markers
            .iter()
            .filter(|m| m.kind.matches_jump(filter))
            .collect();
        if matching.is_empty() {
            return None;
        }
        let picked = if forward {
            matching
                .iter()
                .find(|m| m.token_idx > self.cursor)
                .copied()
                .unwrap_or(matching[0])
        } else {
            matching
                .iter()
                .rev()
                .find(|m| m.token_idx < self.cursor)
                .copied()
                .unwrap_or(*matching.last().unwrap())
        }
        .clone();
        self.playing = false;
        self.selected_shadow_id = picked.shadow_id;
        self.seek_to(picked.token_idx, state, shadow_state);
        Some(picked)
    }

    /// Advances playback smoothly based on wall-clock delta and `self.speed`.
    /// Returns `true` if the cursor advanced (caller should request repaint).
    pub fn tick(
        &mut self,
        now_wall_s: f64,
        state: &Arc<Mutex<ScopeState>>,
        shadow_state: &Arc<Mutex<ShadowState>>,
    ) -> bool {
        if !self.playing {
            self.last_wall_s = now_wall_s;
            return false;
        }
        let Some(sess) = self.session.as_ref().cloned() else {
            self.playing = false;
            return false;
        };
        if sess.tokens.len() <= 1 || self.cursor + 1 >= sess.tokens.len() {
            self.playing = false;
            return false;
        }

        let dt = if self.last_wall_s <= 0.0 {
            0.016
        } else {
            (now_wall_s - self.last_wall_s).clamp(0.0, 0.12)
        };
        self.last_wall_s = now_wall_s;
        self.acc_s += dt * (self.speed as f64);

        let mut target = self.cursor;
        let mut steps = 0usize;
        while target + 1 < sess.tokens.len() && steps < 12 {
            // Clamp per-token step interval to [16ms, 220ms] so long human think pauses don't stall replay!
            let raw_dt = (sess.tokens[target + 1].t_s - sess.tokens[target].t_s).clamp(0.016, 0.22);
            if self.acc_s >= raw_dt {
                self.acc_s -= raw_dt;
                target += 1;
                steps += 1;
            } else {
                break;
            }
        }

        if target != self.cursor {
            // Fast incremental push when advancing 1..12 tokens forward (zero full-window rebuild!)
            let prev = self.cursor;
            self.cursor = target;
            {
                let mut g = lock_state(state);
                for i in (prev + 1)..=target {
                    for (st_i, st) in &sess.steering_timeline {
                        if *st_i == i {
                            g.apply_steering_state(st.clone());
                        }
                    }
                    g.push_event(sess.tokens[i].event.clone());
                    for (rel_i, rev) in &sess.relief_timeline {
                        if *rel_i == i {
                            g.push_relief(rev.clone());
                        }
                    }
                }
                g.total_events = (target + 1) as u64;
                let cur_t = sess.tokens[target].t_s;
                g.status_msg = format!(
                    "REPLAY · {} · {}/{} ({:.2}s / {:.2}s)",
                    sess.session_id,
                    target + 1,
                    sess.tokens.len(),
                    cur_t,
                    sess.duration_s
                );
                g.bump_rev();
            }
            // Append any shadow entries that crossed into view
            let mut added_shadow = false;
            {
                let mut sg = lock_state(shadow_state);
                for (ti, _, entry) in &sess.shadow_entries {
                    if *ti > prev && *ti <= target {
                        match entry.kind {
                            ShadowEventKind::ShellTool => sg.count_shell += 1,
                            ShadowEventKind::HttpWire => sg.count_http += 1,
                            ShadowEventKind::SteeringAudit => sg.count_audit += 1,
                        }
                        if entry.is_409 {
                            sg.count_409 += 1;
                        }
                        sg.entries.push_back(entry.clone());
                        added_shadow = true;
                    }
                }
                if added_shadow {
                    sg.bump_rev();
                }
            }
            if target + 1 >= sess.tokens.len() {
                self.playing = false;
            }
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_full_seven_file_archive_and_scrubs_cleanly() {
        let dir = std::env::temp_dir().join(format!("qwen4_scope_replay_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");

        // 1. neural_telemetry.jsonl (4 tokens + 1 steering + 1 relief loop alarm)
        let neural = [
            r#"{"type":"token","n_gen":1,"token":"<think>","t_mono_s":10.0,"ts_utc":"2026-12-21T04:00:00Z","logprob":-0.1,"prob":0.9,"state":{"v_27":0.02,"a_27":0.01},"inner_thought":{"in_think":true,"suppression_gap":0.02}}"#,
            r#"{"type":"steering","t_mono_s":10.1,"ts_utc":"2026-12-21T04:00:00.1Z","active":true,"alpha":0.10,"label":"gratitude_L20","lease":{"active":true,"tool_scope":"narrow_sandbox"}}"#,
            r#"{"type":"token","n_gen":2,"token":"steady","t_mono_s":10.2,"ts_utc":"2026-12-21T04:00:00.2Z","logprob":-0.2,"prob":0.82,"state":{"v_27":0.06,"a_27":-0.01},"inner_thought":{"in_think":false,"suppression_gap":0.088}}"#,
            r#"{"type":"token","n_gen":3,"token":" calm","t_mono_s":10.4,"ts_utc":"2026-12-21T04:00:00.4Z","logprob":-0.15,"prob":0.86,"state":{"v_27":0.05,"a_27":-0.02},"inner_thought":{"in_think":false,"suppression_gap":0.015}}"#,
            r#"{"type":"relief","t_mono_s":10.5,"ts_utc":"2026-12-21T04:00:00.5Z","tier":3,"action":"auto_loop_alarm_pause","rep_ratio":0.72,"max_motif":9,"mean_entropy_bits":0.31}"#,
            r#"{"type":"token","n_gen":4,"token":".","t_mono_s":10.6,"ts_utc":"2026-12-21T04:00:00.6Z","logprob":-0.05,"prob":0.95,"state":{"v_27":0.04,"a_27":-0.01},"inner_thought":{"in_think":false,"suppression_gap":0.012}}"#,
        ]
        .join("\n");
        fs::write(dir.join("neural_telemetry.jsonl"), neural).expect("write neural");

        // 2. tool_shell_shadow.jsonl
        let shell = r#"{"ts_utc":"2026-12-21T04:00:00.25Z","t_mono_s":10.25,"argv":["git","status","-s"],"cwd_before":"/tmp/cow","exit_code":0,"duration_ms":12.3,"stdout":"clean"}"#;
        fs::write(dir.join("tool_shell_shadow.jsonl"), shell).expect("write shell");

        // 3. http_wire.jsonl
        let http = r#"{"ts_utc":"2026-12-21T04:00:00.35Z","t_mono_s":10.35,"turn_id":"t1","path":"/v1/chat/completions","status_code":409,"duration_ms":3.1}"#;
        fs::write(dir.join("http_wire.jsonl"), http).expect("write http");

        // 4. Optional 7th file: logit_lens_replay.jsonl
        let lens = r#"{"ts_utc":"2026-12-21T04:00:00.4Z","t_mono_s":10.4,"n_gen":3,"spoken_token":" calm","lens_type":"tuned_lens_v1","layers":{"L20":[{"tok":"wait","p":0.18},{"tok":"steady","p":0.14}],"L27":[{"tok":"calm","p":0.41}],"L32":[{"tok":"calm","p":0.67}]}}"#;
        fs::write(dir.join("logit_lens_replay.jsonl"), lens).expect("write lens");

        let sess = ReplaySession::load_from_path(&dir).expect("load replay session");
        assert_eq!(sess.tokens.len(), 4);
        assert!(sess.has_logit_lens());
        assert_eq!(sess.lens_type, "tuned_lens_v1");
        assert_eq!(sess.lens_layers, vec!["L20", "L27", "L32"]);
        assert!(sess.logit_lens_by_token.contains_key(&2));
        assert!(sess.count_jump_targets(JumpFilter::Steering) >= 1);
        assert!(sess.count_jump_targets(JumpFilter::ReliefAlarm) >= 2);
        assert!(sess.count_jump_targets(JumpFilter::ShadowAction) >= 1);

        let state = Arc::new(Mutex::new(ScopeState::default()));
        let shadow = Arc::new(Mutex::new(ShadowState::default()));
        let mut ctrl = ReplayController::default();
        ctrl.load_session(sess, false, &state, &shadow);
        assert_eq!(ctrl.cursor, 0);

        ctrl.seek_to(3, &state, &shadow);
        assert_eq!(ctrl.cursor, 3);
        assert_eq!(lock_state(&state).wave.len(), 4);
        assert_eq!(lock_state(&shadow).entries.len(), 2);

        // Scrub backwards cleanly!
        ctrl.seek_to(1, &state, &shadow);
        assert_eq!(ctrl.cursor, 1);
        assert_eq!(lock_state(&state).wave.len(), 2);

        // Verify optional logit_lens_replay.jsonl hides cleanly when absent
        let _ = fs::remove_file(dir.join("logit_lens_replay.jsonl"));
        let sess_no_lens = ReplaySession::load_from_path(&dir).expect("load without lens");
        assert!(!sess_no_lens.has_logit_lens());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn loads_sharded_telemetry_index_and_session_digest_cleanly() {
        let dir = std::env::temp_dir().join(format!("qwen4_scope_sharded_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");

        // Write 2 shards + macOS AppleDouble dotfile that MUST be skipped!
        fs::write(
            dir.join("neural_telemetry_0001.jsonl"),
            r#"{"type":"token","n_gen":1,"token":"hello","t_mono_s":1.0,"ts_utc":"2026-12-21T05:00:00Z","state":{"v_27":0.03,"a_27":0.01}}"#,
        )
        .expect("shard 1");
        fs::write(
            dir.join("neural_telemetry_0002.jsonl"),
            r#"{"type":"token","n_gen":2,"token":" world","t_mono_s":1.2,"ts_utc":"2026-12-21T05:00:00.2Z","state":{"v_27":0.05,"a_27":0.02}}"#,
        )
        .expect("shard 2");
        fs::write(dir.join("._neural_telemetry_0001.jsonl"), "garbage appledouble").expect("dotfile");

        let index_json = r#"{
            "schema_version": "qwen4_mechinterp.telemetry_index.v1",
            "shard_max_tokens": 2000,
            "total_events": 2,
            "total_token_events": 2,
            "shards": [
                {"index": 2, "file": "neural_telemetry_0002.jsonl", "n_events": 1, "n_tokens": 1},
                {"index": 1, "file": "neural_telemetry_0001.jsonl", "n_events": 1, "n_tokens": 1}
            ]
        }"#;
        fs::write(dir.join("telemetry_index.json"), index_json).expect("index");

        let digest_json = r#"{
            "schema_version": "qwen4_mechinterp.session_digest.v1",
            "summary": {
                "total_turns": 4,
                "steered_turns": 2,
                "total_token_events": 2,
                "total_shards": 2,
                "relief_event_count": 1,
                "mcp_call_count": 3
            }
        }"#;
        fs::write(dir.join("session_digest.json"), digest_json).expect("digest");

        // 1. Index-ordered loading (even when shards array is unsorted in JSON!)
        let sess = ReplaySession::load_from_path(&dir).expect("load indexed shards");
        assert_eq!(sess.shard_count, 2);
        assert_eq!(sess.tokens.len(), 2);
        assert_eq!(sess.tokens[0].event.token, "hello");
        assert_eq!(sess.tokens[1].event.token, " world");
        let dig = sess.digest.as_ref().expect("digest loaded");
        assert_eq!(dig.total_turns, 4);
        assert_eq!(dig.steered_turns, 2);
        assert_eq!(dig.mcp_call_count, 3);

        // 2. Glob fallback when telemetry_index.json is absent (still skips ._ dotfile!)
        let _ = fs::remove_file(dir.join("telemetry_index.json"));
        let sess_glob = ReplaySession::load_from_path(&dir).expect("load globbed shards");
        assert_eq!(sess_glob.shard_count, 2);
        assert_eq!(sess_glob.tokens.len(), 2);
        assert_eq!(sess_glob.tokens[0].event.token, "hello");
        assert_eq!(sess_glob.tokens[1].event.token, " world");

        let _ = fs::remove_dir_all(&dir);
    }
}
