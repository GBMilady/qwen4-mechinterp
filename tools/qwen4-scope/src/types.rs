use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

pub const MAX_TRAIL_POINTS: usize = 64;
pub const MAX_WAVE_POINTS: usize = 1024;
pub const MAX_CHAT_TOKENS: usize = 2048;
pub const MAX_CHAT_HISTORY: usize = 64;

/// Recover gracefully from poisoned mutexes so a worker panic never kills the UI or kill-switch!
pub fn lock_state<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct EmotionScore {
    #[serde(default)]
    pub emotion: String,
    #[serde(default)]
    pub score: f32,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct NeuralState {
    #[serde(default)]
    pub v_10: f32,
    #[serde(default)]
    pub a_10: f32,
    #[serde(default)]
    pub resid_norm_10: f32,
    #[serde(default)]
    pub v_20: f32,
    #[serde(default)]
    pub a_20: f32,
    #[serde(default)]
    pub resid_norm_20: f32,
    #[serde(default)]
    pub v_27: f32,
    #[serde(default)]
    pub a_27: f32,
    #[serde(default)]
    pub resid_norm_27: f32,
    #[serde(default)]
    pub v_39: f32,
    #[serde(default)]
    pub a_39: f32,
    #[serde(default)]
    pub resid_norm_39: f32,
    #[serde(default)]
    pub top5_l27: Vec<EmotionScore>,
    #[serde(default)]
    pub top5_l10: Vec<EmotionScore>,
    #[serde(default)]
    pub top3_l20: Vec<EmotionScore>,
    #[serde(default)]
    pub top3_l39: Vec<EmotionScore>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct InnerThoughtMetrics {
    #[serde(default)]
    pub v_internal: f32,
    #[serde(default)]
    pub a_internal: f32,
    #[serde(default)]
    pub v_surface: f32,
    #[serde(default)]
    pub a_surface: f32,
    #[serde(default)]
    pub suppression_gap: f32,
    #[serde(default)]
    pub arousal_damping: f32,
    #[serde(default)]
    pub valence_shift: f32,
    #[serde(default)]
    pub in_think: bool,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct WorkspaceMetrics {
    #[serde(default)]
    pub l21_norms: [f32; 4],
    #[serde(default)]
    pub l21_coherence: f32,
    #[serde(default)]
    pub l21_ignition: f32,
    #[serde(default)]
    pub l39_norms: [f32; 4],
    #[serde(default)]
    pub l39_coherence: f32,
    #[serde(default)]
    pub c1_share_l39: f32,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct RpeMetrics {
    #[serde(default)]
    pub layer: u32,
    #[serde(default)]
    pub nnz: u32,
    #[serde(default)]
    pub value: f32,
    #[serde(default)]
    pub delta: f32,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[allow(non_snake_case)]
pub struct Stage2Metrics {
    #[serde(default)]
    pub L16_Z2133: f32,
    #[serde(default)]
    pub L20_Z3871: f32,
    #[serde(default)]
    pub L21_Z1530: f32,
    #[serde(default)]
    pub L21_Z1333: f32,
    #[serde(default)]
    pub L36_Z2640: f32,
    #[serde(default)]
    pub L07_H13: f32,
    #[serde(default)]
    pub L11_H06: f32,
    #[serde(default)]
    pub L23_H06: f32,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct CompactExpertSample {
    #[serde(default)]
    pub logit: f32,
    #[serde(default)]
    pub in_top8: bool,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[allow(non_snake_case)]
pub struct MoodInertiaTau {
    #[serde(default)]
    pub L08_H30_gratitude: f32,
    #[serde(default)]
    pub L10_H13_vigilance: f32,
    #[serde(default)]
    pub L12_H16_val_mod: f32,
    #[serde(default)]
    pub L20_H30_calm: f32,
    #[serde(default)]
    pub L24_H19_joy_aro: f32,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[allow(non_snake_case)]
pub struct WholeBrainV4Metrics {
    #[serde(default)]
    pub L22_E155: CompactExpertSample,
    #[serde(default)]
    pub L07_E152: CompactExpertSample,
    #[serde(default)]
    pub L39_N189_think_switch: f32,
    #[serde(default)]
    pub L12_E076_think_expert: bool,
    #[serde(default)]
    pub L03_E158_spoken_expert: bool,
    #[serde(default)]
    pub mood_inertia_tau_toks: MoodInertiaTau,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct TurbulenceMetrics {
    #[serde(default)]
    pub index: f32,
    #[serde(default)]
    pub vel_va: f32,
    #[serde(default)]
    pub accel_va: f32,
    #[serde(default)]
    pub jerk_va: f32,
    #[serde(default)]
    pub rolling_var_va: f32,
    #[serde(default)]
    pub entropy_bits: f32,
    #[serde(default)]
    pub e190_flip_rate: f32,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ExpertSample {
    #[serde(default)]
    pub logit: f32,
    #[serde(default)]
    pub z: f32,
    #[serde(default)]
    pub in_top8: bool,
    #[serde(default)]
    pub weight: f32,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct NeuronSample {
    #[serde(default)]
    pub val: f32,
    #[serde(default)]
    pub z: f32,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[allow(non_snake_case)]
pub struct ChampionsData {
    #[serde(default)]
    pub L21_E190: ExpertSample,
    #[serde(default)]
    pub L16_E069: ExpertSample,
    #[serde(default)]
    pub L21_E041: ExpertSample,
    #[serde(default)]
    pub L27_E048: ExpertSample,
    #[serde(default)]
    pub L27_E101: ExpertSample,
    #[serde(default)]
    pub L15_E212: ExpertSample,
    #[serde(default)]
    pub L14_N403: NeuronSample,
    #[serde(default)]
    pub L14_N490: NeuronSample,
    #[serde(default)]
    pub L15_N071: NeuronSample,
    #[serde(default)]
    pub L30_N128: NeuronSample,
    #[serde(default)]
    pub L28_H26: NeuronSample,
    #[serde(default)]
    pub L14_H09: NeuronSample,
    #[serde(default)]
    pub L13_N321: NeuronSample,
    #[serde(default)]
    pub L32_N423: NeuronSample,
    #[serde(default)]
    pub L10_N277: NeuronSample,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct SteeringCompact {
    #[serde(default)]
    pub active: bool,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub alpha: f32,
    #[serde(default)]
    pub layers: Vec<i32>,
    #[serde(default)]
    pub layer_l2_norms: BTreeMap<String, f32>,
    #[serde(default)]
    pub consent_opt_in: bool,
    #[serde(default)]
    pub consent_agent: String,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct TelemetryEvent {
    #[serde(default)]
    pub ts_ms: i64,
    #[serde(default)]
    pub slot_id: i32,
    #[serde(default)]
    pub n_gen: i32,
    #[serde(default)]
    pub token_id: i32,
    #[serde(default)]
    pub token: String,
    #[serde(default)]
    pub logprob: f32,
    #[serde(default)]
    pub prob: f32,
    #[serde(default)]
    pub tok_per_s: f32,
    #[serde(default)]
    pub state: NeuralState,
    #[serde(default)]
    pub turbulence: TurbulenceMetrics,
    #[serde(default)]
    pub inner_thought: InnerThoughtMetrics,
    #[serde(default)]
    pub workspace: WorkspaceMetrics,
    #[serde(default)]
    pub rpe: RpeMetrics,
    #[serde(default)]
    pub stage2: Stage2Metrics,
    #[serde(default)]
    pub whole_brain_v4: WholeBrainV4Metrics,
    #[serde(default)]
    pub champions: ChampionsData,
    #[serde(default)]
    pub steering: SteeringCompact,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct LeaseState {
    #[serde(default)]
    pub active: bool,
    #[serde(default)]
    pub paused: bool,
    #[serde(default)]
    pub lease_id: String,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub agent_id: String,
    #[serde(default)]
    pub receipt_path: String,
    #[serde(default)]
    pub receipt_sha256: String,
    #[serde(default)]
    pub verbatim_approval: String,
    #[serde(default)]
    pub allowed_concepts: Vec<String>,
    #[serde(default = "default_max_alpha")]
    pub max_alpha: f32,
    #[serde(default = "default_lease_l2")]
    pub max_l2_ceiling: f32,
    #[serde(default = "default_true")]
    pub single_turn_required: bool,
    #[serde(default = "default_disarm_tok")]
    pub self_disarm_token: String,
    #[serde(default)]
    pub consecutive_blinded: i32,
    #[serde(default)]
    pub granted_at_utc: String,
    #[serde(default)]
    pub remaining_seconds: i64,
    #[serde(default)]
    pub total_seconds: i64,
    #[serde(default = "default_tool_scope")]
    pub tool_scope: String,
    #[serde(default)]
    pub default_receipt_file: String,
}

fn default_max_alpha() -> f32 {
    3.0
}
fn default_lease_l2() -> f32 {
    12.0
}
fn default_true() -> bool {
    true
}
fn default_disarm_tok() -> String {
    "[DISARM_STEERING]".to_string()
}
fn default_tool_scope() -> String {
    "read_only".to_string()
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct SteeringState {
    #[serde(default)]
    pub active: bool,
    #[serde(default = "default_true")]
    pub single_turn: bool,
    #[serde(default)]
    pub blinded_arm: bool,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub gguf_path: String,
    #[serde(default)]
    pub layers: Vec<i32>,
    #[serde(default)]
    pub alpha: f32,
    #[serde(default)]
    pub layer_l2_norms: BTreeMap<String, f32>,
    #[serde(default = "default_ceiling")]
    pub max_l2_ceiling: f32,
    /// Permissive JSON value so arbitrary server consent metadata never invalidates SteeringState parsing!
    #[serde(default)]
    pub consent: serde_json::Value,
    #[serde(default)]
    pub lease: LeaseState,
    #[serde(default)]
    pub updated_at_utc: String,
    #[serde(default)]
    pub audit_recent: Vec<serde_json::Value>,
    /// Patch 0074e audit-hardened engine state fields
    #[serde(default)]
    pub steering_mutation_enabled: Option<bool>,
    #[serde(default)]
    pub session_latched_tier4: bool,
    #[serde(default)]
    pub steering_epoch: u64,
    #[serde(default)]
    pub last_relief_event: Option<ReliefEvent>,
}

fn default_ceiling() -> f32 {
    25.0
}

#[derive(Debug, Clone, Default, Deserialize)]
#[allow(dead_code)]
pub struct TelemetryHello {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub basis_loaded: bool,
    #[serde(default)]
    pub basis_path: String,
    #[serde(default)]
    pub n_emotions: u32,
    #[serde(default)]
    pub subscribers: i32,
    #[serde(default)]
    pub events_emitted: u64,
    #[serde(default)]
    pub last_event: Option<TelemetryEvent>,
    #[serde(default)]
    pub steering: Option<SteeringState>,
    #[serde(default)]
    pub recent: Vec<TelemetryEvent>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[allow(dead_code)]
pub struct AtlasLayer179 {
    #[serde(default)]
    pub layer: usize,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub val_179_top5: f32,
    #[serde(default)]
    pub va_val_r_v: f32,
    #[serde(default)]
    pub va_val_r_a: f32,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct AtlasVaCoord {
    #[serde(default)]
    pub emotion: String,
    #[serde(default)]
    pub cluster_name: String,
    #[serde(default)]
    pub proj_v_val: f32,
    #[serde(default)]
    pub proj_a_val: f32,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct InstrumentMeta {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub sse_path: String,
    #[serde(default)]
    pub measurement_label: String,
    #[serde(default)]
    pub interpretation_label: String,
    #[serde(default)]
    pub epistemic_status: String,
    #[serde(default)]
    pub evidence_summary: String,
}

#[derive(Debug, Clone, Default)]
pub struct AtlasData {
    pub layer_179_stats: Vec<AtlasLayer179>,
    pub l27_coords: Vec<AtlasVaCoord>,
    pub max_abs_v: f32,
    pub max_abs_a: f32,
    pub l27_rv: f32,
    pub l27_ra: f32,
    /// Dual-naming instrument registry loaded directly from sibling `telemetry_champions_v4.json`!
    pub instruments: BTreeMap<String, InstrumentMeta>,
}

impl AtlasData {
    pub fn load_from_path(path: &PathBuf) -> Self {
        let Ok(raw) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return Self::default();
        };
        let layer_179_stats: Vec<AtlasLayer179> = val
            .get("layer_179_stats")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let l27_coords: Vec<AtlasVaCoord> = val
            .get("va_coords_by_layer")
            .and_then(|v| v.get("L27"))
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let max_abs_v = l27_coords
            .iter()
            .map(|c| c.proj_v_val.abs())
            .fold(0.25_f32, f32::max);
        let max_abs_a = l27_coords
            .iter()
            .map(|c| c.proj_a_val.abs())
            .fold(0.25_f32, f32::max);
        let (l27_rv, l27_ra) = layer_179_stats
            .get(27)
            .map(|r| (r.va_val_r_v, r.va_val_r_a))
            .unwrap_or((0.0, 0.0));

        let mut instruments = BTreeMap::new();
        if let Some(dir) = path.parent() {
            let v4_path = dir.join("telemetry_champions_v4.json");
            if let Ok(v4_raw) = std::fs::read_to_string(&v4_path) {
                if let Ok(v4_val) = serde_json::from_str::<serde_json::Value>(&v4_raw) {
                    if let Some(arr) = v4_val.get("instrument_registry").and_then(|v| v.as_array()) {
                        for item in arr {
                            if let Ok(meta) = serde_json::from_value::<InstrumentMeta>(item.clone()) {
                                if !meta.id.is_empty() {
                                    instruments.insert(meta.id.clone(), meta);
                                }
                            }
                        }
                    }
                }
            }
        }

        Self {
            layer_179_stats,
            l27_coords,
            max_abs_v,
            max_abs_a,
            l27_rv,
            l27_ra,
            instruments,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufPair {
    pub display_name: String,
    pub concept_key: String,
    pub target_path: Option<String>,
    pub null_path: Option<String>,
}

pub fn scan_gguf_pairs(dir: &PathBuf) -> Vec<GgufPair> {
    let mut map: BTreeMap<String, GgufPair> = BTreeMap::new();
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.extension().and_then(|s| s.to_str()) != Some("gguf") {
            continue;
        }
        let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some(full) = p.to_str() else {
            continue;
        };
        let stem = fname.trim_end_matches(".gguf");
        let (is_null, base) = if let Some(rest) = stem.strip_prefix("cvec_NULL_") {
            (true, rest.to_string())
        } else if let Some(rest) = stem.strip_prefix("cvec_") {
            (false, rest.to_string())
        } else {
            (false, stem.to_string())
        };
        let entry = map.entry(base.clone()).or_insert_with(|| {
            let pretty = base
                .replace("_d050", "")
                .replace("_L27_L28_L29_L30", " [L27..30]")
                .replace("_L23_L27_L31", " [L23,27,31 QSA]")
                .replace("_L24_L28_L30", " [L24,28,30 GDN]");
            GgufPair {
                display_name: pretty,
                concept_key: base.clone(),
                target_path: None,
                null_path: None,
            }
        });
        if is_null {
            entry.null_path = Some(full.to_string());
        } else {
            entry.target_path = Some(full.to_string());
        }
    }
    map.into_values().collect()
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ReliefEvent {
    #[serde(default)]
    pub ts_ms: i64,
    #[serde(default)]
    pub tier: i32,
    #[serde(default)]
    pub action: String,
    #[serde(default)]
    pub token: String,
    #[serde(default)]
    pub n_gen: i32,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub was_null: Option<bool>,
    #[serde(default)]
    pub alpha: Option<f32>,
    /// Patch 0074d/e Two-Clocks Automatic Loop Alarm diagnostics (emitted on `auto_loop_alarm_pause`)
    #[serde(default)]
    pub rep_ratio: Option<f32>,
    #[serde(default)]
    pub max_motif: Option<u32>,
    #[serde(default)]
    pub mean_entropy_bits: Option<f32>,
    #[serde(default)]
    pub detected_period: Option<u32>,
    #[serde(default)]
    pub next_turn_notice: String,
    #[serde(default)]
    pub wave_event_idx: u64,
}

impl ReliefEvent {
    pub fn is_loop_alarm(&self) -> bool {
        self.action == "auto_loop_alarm_pause"
    }

    pub fn short_summary(&self) -> String {
        if self.is_loop_alarm() {
            let rep = self.rep_ratio.map(|r| format!("{:.0}%", r * 100.0)).unwrap_or_else(|| "--".into());
            let per = self.detected_period.map(|p| format!(" · P={p}")).unwrap_or_default();
            let motif = self.max_motif.map(|m| format!("{m}×")).unwrap_or_else(|| "--".into());
            let ent = self.mean_entropy_bits.map(|h| format!("{h:.2}b")).unwrap_or_else(|| "--".into());
            format!("AUTO LOOP ALARM (rep {rep}{per} · motif {motif} · H {ent})")
        } else if self.n_gen > 0 {
            format!("{}  #{}", self.action, self.n_gen)
        } else {
            self.action.clone()
        }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub ts_ms: i64,
    pub steered_label: String,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct StreamedToken {
    pub text: String,
    pub logprob: Option<f32>,
    pub prob: Option<f32>,
    pub v_27: Option<f32>,
    pub a_27: Option<f32>,
    pub turb: Option<f32>,
    pub top_emotion: Option<String>,
    pub steered_label: String,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct CoherentThought {
    pub id: u64,
    pub kind: String, // "PRIVATE <THINK>" or "FILTERED SPEECH"
    pub text: String,
    pub start_n_gen: i32,
    pub end_n_gen: i32,
    pub token_count: usize,
    pub peak_gap: f32,
    pub sum_gap: f32,
    pub dominant_internal: String,
    pub dominant_surface: String,
    pub in_progress: bool,
}

#[derive(Debug, Default)]
pub struct ScopeState {
    pub revision: u64,
    pub demo_mode: bool,
    pub upstream_connected: bool,
    pub status_msg: String,
    pub basis_loaded: bool,
    pub n_emotions: u32,
    pub subscribers: i32,
    pub total_events: u64,

    pub steering: SteeringState,
    pub lease_synced_at_ms: i64,
    pub last_steering_err: Option<String>,
    pub kill_pending: bool,
    pub handshake_in_progress: bool,
    pub handshake_verbatim: Option<String>,

    pub latest: Option<Arc<TelemetryEvent>>,
    pub wave: VecDeque<Arc<TelemetryEvent>>,
    pub relief_markers: VecDeque<ReliefEvent>,
    /// Monotonic counters per relief tier (0 = blinded reveal, 1..=4 = T1..T4); never capped at 64, never cleared by CLEAR!
    pub relief_counts: [u64; 5],
    pub current_lease_t4_revoked: bool,
    pub coherent_thoughts: VecDeque<CoherentThought>,
    pub next_thought_id: u64,
    pub filter_cooldown_toks: u8,
    pub prev_in_think: bool,
    pub think_ignition_events: VecDeque<u64>,
    pub last_ignition_l21_coh: f32,

    // Live Kiroku autobiographical memory & multi-turn chat state
    pub kiroku_booted: bool,
    pub kiroku_header: String,
    pub kiroku_status: String,
    pub kiroku_boot_text: String,
    pub session_log_path: PathBuf,
    pub chat_history: Vec<ChatMessage>,
    pub archived_msg_count: usize,

    // Live automatic SSE token stream (populated automatically from ANY experiment or chat!)
    pub live_stream_tokens: VecDeque<StreamedToken>,

    // Chat stream state (also rendered as fallback if SSE telemetry is down!)
    pub chat_streaming: bool,
    pub chat_tokens: Vec<StreamedToken>,
    pub chat_error: Option<String>,
}

pub fn now_epoch_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Detects whether a token is inside private reasoning:
/// - explicit `<think>` tag tracked by server (`ev.inner_thought.in_think`), OR
/// - verified neural `<think>` master switch (`L39·N189 > +0.91`, empirical midpoint between +2.304 <think> & -0.492 spoken)
///   which catches prompt-seeded `<think>\n` turns where `<think>` was in the prompt rather than generated!
pub fn effective_in_think(ev: &TelemetryEvent) -> bool {
    if ev.token.contains("</think>") {
        return false;
    }
    ev.inner_thought.in_think || ev.whole_brain_v4.L39_N189_think_switch > 0.91
}

impl ScopeState {
    pub fn bump_rev(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    pub fn apply_steering_state(&mut self, st: SteeringState) {
        // When a brand-new lease becomes active, reset the current-lease T4 revocation flag unless server-latched!
        if st.lease.active && st.lease.lease_id != self.steering.lease.lease_id {
            self.current_lease_t4_revoked = st.session_latched_tier4;
        } else if st.session_latched_tier4 {
            self.current_lease_t4_revoked = true;
        }
        self.steering = st;
        self.lease_synced_at_ms = now_epoch_ms();
        self.bump_rev();
    }

    /// Live remaining lease seconds (ticks smoothly in UI between server syncs).
    pub fn live_lease_remaining_s(&self) -> i64 {
        if !self.steering.lease.active {
            return 0;
        }
        let elapsed_s = ((now_epoch_ms() - self.lease_synced_at_ms).max(0)) / 1000;
        (self.steering.lease.remaining_seconds - elapsed_s).max(0)
    }

    pub fn push_event(&mut self, ev: TelemetryEvent) {
        self.push_event_with_counter(ev, true);
    }

    /// Replays historical `hello.recent` events without double-incrementing `total_events`!
    pub fn push_event_replayed(&mut self, ev: TelemetryEvent) {
        self.push_event_with_counter(ev, false);
    }

    fn push_event_with_counter(&mut self, ev: TelemetryEvent, increment_total: bool) {
        if increment_total {
            self.total_events = self.total_events.saturating_add(1);
        }
        let ev_arc = Arc::new(ev);
        if self.wave.len() >= MAX_WAVE_POINTS {
            self.wave.pop_front();
        }
        self.wave.push_back(Arc::clone(&ev_arc));

        // Mirror compact steering fields from token frame
        self.steering.active = ev_arc.steering.active;
        if !ev_arc.steering.label.is_empty() || !ev_arc.steering.active {
            self.steering.label = ev_arc.steering.label.clone();
        }
        self.steering.alpha = ev_arc.steering.alpha;
        if !ev_arc.steering.layers.is_empty() || !ev_arc.steering.active {
            self.steering.layers = ev_arc.steering.layers.clone();
        }
        if !ev_arc.steering.layer_l2_norms.is_empty() || !ev_arc.steering.active {
            self.steering.layer_l2_norms = ev_arc.steering.layer_l2_norms.clone();
        }

        if let Some(last_tok) = self.chat_tokens.last_mut() {
            if last_tok.v_27.is_none() {
                last_tok.v_27 = Some(ev_arc.state.v_27);
                last_tok.a_27 = Some(ev_arc.state.a_27);
                last_tok.turb = Some(ev_arc.turbulence.index);
                last_tok.top_emotion = ev_arc.state.top5_l27.first().map(|e| e.emotion.clone());
                if last_tok.logprob.is_none() {
                    last_tok.logprob = Some(ev_arc.logprob);
                    last_tok.prob = Some(ev_arc.prob);
                }
            }
        }

        // Always append every live SSE token to the automatic live token stream!
        if !ev_arc.token.is_empty() {
            if self.live_stream_tokens.len() >= 480 {
                self.live_stream_tokens.pop_front();
            }
            self.live_stream_tokens.push_back(StreamedToken {
                text: ev_arc.token.clone(),
                logprob: Some(ev_arc.logprob),
                prob: Some(ev_arc.prob),
                v_27: Some(ev_arc.state.v_27),
                a_27: Some(ev_arc.state.a_27),
                turb: Some(ev_arc.turbulence.index),
                top_emotion: ev_arc.state.top5_l27.first().map(|e| e.emotion.clone()),
                steered_label: if ev_arc.steering.active { ev_arc.steering.label.clone() } else { String::new() },
            });
        }

        // Track </think> -> SPOKEN Global Workspace Ignition transitions (explicit tag OR L39·N189 neural switch!)
        let cur_in_think = effective_in_think(&ev_arc);
        let crossed_think_exit = self.prev_in_think && !cur_in_think;
        if crossed_think_exit && increment_total {
            if self.think_ignition_events.len() >= 64 {
                self.think_ignition_events.pop_front();
            }
            self.think_ignition_events.push_back(self.total_events);
            self.last_ignition_l21_coh = ev_arc.workspace.l21_coherence;
        }
        self.prev_in_think = cur_in_think;

        // Group contiguous <think> scratchpad tokens & tone-filtered spoken clauses into coherent readable thoughts!
        self.update_coherent_thoughts(&ev_arc);

        self.latest = Some(ev_arc);
        self.bump_rev();
    }

    fn update_coherent_thoughts(&mut self, ev: &TelemetryEvent) {
        let raw_tok = ev.token.as_str();
        let clean_tok = raw_tok
            .replace("<think>", "")
            .replace("</think>", "");
        let gap = ev.inner_thought.suppression_gap;
        let in_think = effective_in_think(ev);
        let int_emo = ev
            .state
            .top3_l20
            .first()
            .map(|e| e.emotion.to_ascii_uppercase())
            .unwrap_or_else(|| "NEUTRAL".into());
        let sur_emo = ev
            .state
            .top3_l39
            .first()
            .map(|e| e.emotion.to_ascii_uppercase())
            .unwrap_or_else(|| "CALM".into());

        let ends_sentence = {
            let tr = clean_tok.trim_end();
            tr.ends_with('.') || tr.ends_with('!') || tr.ends_with('?')
        };

        if in_think {
            self.filter_cooldown_toks = 0;
            let think_kind = if ev.inner_thought.in_think {
                "THINKING TRACE (<think>)"
            } else {
                "THINKING TRACE (L39·N189)"
            };
            // Close any open non-think entry first
            if let Some(last) = self.coherent_thoughts.back_mut() {
                if last.in_progress && !last.kind.starts_with("THINKING TRACE") {
                    last.in_progress = false;
                }
            }
            if clean_tok.is_empty() {
                return;
            }
            let can_append = self
                .coherent_thoughts
                .back()
                .map(|t| t.in_progress && t.kind.starts_with("THINKING TRACE") && t.token_count < 140)
                .unwrap_or(false);
            if can_append {
                if let Some(last) = self.coherent_thoughts.back_mut() {
                    if last.text.is_empty() {
                        last.text.push_str(clean_tok.trim_start());
                    } else {
                        last.text.push_str(&clean_tok);
                    }
                    last.end_n_gen = ev.n_gen;
                    last.token_count += 1;
                    last.sum_gap += gap;
                    if gap >= last.peak_gap {
                        last.peak_gap = gap;
                        last.dominant_internal = int_emo;
                        last.dominant_surface = sur_emo;
                    }
                }
            } else {
                self.next_thought_id += 1;
                if self.coherent_thoughts.len() >= 64 {
                    self.coherent_thoughts.pop_front();
                }
                self.coherent_thoughts.push_back(CoherentThought {
                    id: self.next_thought_id,
                    kind: think_kind.into(),
                    text: clean_tok.trim_start().to_string(),
                    start_n_gen: ev.n_gen,
                    end_n_gen: ev.n_gen,
                    token_count: 1,
                    peak_gap: gap,
                    sum_gap: gap,
                    dominant_internal: int_emo,
                    dominant_surface: sur_emo,
                    in_progress: true,
                });
            }
            return;
        }

        // Not inside <think>: close any open thinking trace cleanly
        if let Some(last) = self.coherent_thoughts.back_mut() {
            if last.in_progress && last.kind.starts_with("THINKING TRACE") {
                last.in_progress = false;
            }
        }

        // Calibrated to real live cosine-projection gap scale (0.045 live vs 0.22 synthetic demo!)
        let cont_thresh = if self.demo_mode { 0.22 } else { 0.045 };
        let open_thresh = if self.demo_mode { 0.24 } else { 0.055 };

        // Group coherent tone-filtered spoken clauses when hidden L10-L20 emotion diverged from L39 output!
        let open_filtered = self
            .coherent_thoughts
            .back()
            .map(|t| t.in_progress && t.kind == "TONE-FILTERED OUTPUT")
            .unwrap_or(false);

        if gap > cont_thresh || (open_filtered && self.filter_cooldown_toks < 3) {
            if gap > cont_thresh {
                self.filter_cooldown_toks = 0;
            } else {
                self.filter_cooldown_toks += 1;
            }
            if clean_tok.is_empty() {
                return;
            }
            if open_filtered {
                if let Some(last) = self.coherent_thoughts.back_mut() {
                    if last.text.is_empty() {
                        last.text.push_str(clean_tok.trim_start());
                    } else {
                        last.text.push_str(&clean_tok);
                    }
                    last.end_n_gen = ev.n_gen;
                    last.token_count += 1;
                    last.sum_gap += gap;
                    if gap >= last.peak_gap {
                        last.peak_gap = gap;
                        last.dominant_internal = int_emo;
                        last.dominant_surface = sur_emo;
                    }
                    if ends_sentence && last.token_count >= 5 {
                        last.in_progress = false;
                        self.filter_cooldown_toks = 0;
                    }
                }
            } else if gap > open_thresh {
                self.next_thought_id += 1;
                if self.coherent_thoughts.len() >= 64 {
                    self.coherent_thoughts.pop_front();
                }
                self.coherent_thoughts.push_back(CoherentThought {
                    id: self.next_thought_id,
                    kind: "TONE-FILTERED OUTPUT".into(),
                    text: clean_tok.trim_start().to_string(),
                    start_n_gen: ev.n_gen,
                    end_n_gen: ev.n_gen,
                    token_count: 1,
                    peak_gap: gap,
                    sum_gap: gap,
                    dominant_internal: int_emo,
                    dominant_surface: sur_emo,
                    in_progress: !ends_sentence,
                });
            }
        } else if open_filtered {
            if let Some(last) = self.coherent_thoughts.back_mut() {
                last.in_progress = false;
            }
            self.filter_cooldown_toks = 0;
        }
    }

    pub fn push_relief(&mut self, mut ev: ReliefEvent) {
        ev.wave_event_idx = self.total_events;
        let idx = ev.tier.clamp(0, 4) as usize;
        self.relief_counts[idx] = self.relief_counts[idx].saturating_add(1);
        if ev.tier == 3 && ev.is_loop_alarm() {
            // Patch 0074d Two-Clocks Automatic Loop Alarm immediately pauses steering!
            self.steering.lease.paused = true;
            self.steering.active = false;
        }
        if ev.tier == 4 {
            self.current_lease_t4_revoked = true;
        }
        if self.relief_markers.len() >= 64 {
            self.relief_markers.pop_front();
        }
        self.relief_markers.push_back(ev);
        self.bump_rev();
    }

    pub fn clear_traces(&mut self) {
        self.wave.clear();
        self.relief_markers.clear();
        self.live_stream_tokens.clear();
        self.chat_tokens.clear();
        self.chat_error = None;
        self.coherent_thoughts.clear();
        self.filter_cooldown_toks = 0;
        self.prev_in_think = false;
        self.think_ignition_events.clear();
        self.last_ignition_l21_coh = 0.0;
        self.latest = None;
        self.bump_rev();
    }
}
