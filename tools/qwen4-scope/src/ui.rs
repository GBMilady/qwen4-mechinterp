use crate::net::{
    spawn_chat_stream, spawn_consent_post, spawn_live_consent_handshake, spawn_steering_post,
};
use crate::types::{
    now_epoch_ms, AtlasData, AtlasVaCoord, ConsentInfo, GgufPair, LeaseState, ReliefEvent,
    ScopeState, SteeringState, StreamedToken, TelemetryEvent,
};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Frame,
    Margin, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, Vec2,
};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

// ── DISTINCT, NON-REPEATING SEGMENT & SIGNAL PALETTE ──
const BG_VOID: Color32 = Color32::from_rgb(3, 5, 10);
const BG_PANEL: Color32 = Color32::from_rgb(7, 11, 19);
const BG_HEADER: Color32 = Color32::from_rgb(11, 17, 29);
const BG_WELL: Color32 = Color32::from_rgb(4, 7, 13);
const BG_CTRL: Color32 = Color32::from_rgb(13, 20, 34);

const GRID_DIM: Color32 = Color32::from_rgb(17, 27, 44);
const BORDER: Color32 = Color32::from_rgb(28, 44, 70);
const BORDER_HI: Color32 = Color32::from_rgb(56, 84, 126);

const TEXT_HI: Color32 = Color32::from_rgb(240, 247, 255);
const TEXT_MID: Color32 = Color32::from_rgb(156, 179, 208);
const TEXT_DIM: Color32 = Color32::from_rgb(92, 116, 146);

// Unique signature color per functional channel / domain (never reused across unrelated gauges):
const COL_VALENCE: Color32 = Color32::from_rgb(0, 229, 255);     // Electric Cyan — Valence (Pleasantness)
const COL_AROUSAL: Color32 = Color32::from_rgb(255, 184, 0);     // Solar Gold — Arousal (Intensity)
const COL_TURB: Color32 = Color32::from_rgb(255, 82, 50);        // Vermilion Flame — Emotional Turbulence / Strain
const COL_ENTROPY: Color32 = Color32::from_rgb(56, 245, 136);    // Signal Lime — Next-Token Uncertainty (Bits)
const COL_L10: Color32 = Color32::from_rgb(124, 166, 255);       // Periwinkle Blue — Early Layer L10 Drift
const COL_NULL: Color32 = Color32::from_rgb(201, 107, 255);      // Orchid Violet — Orthogonal NULL / QSA / T3 Pause
const COL_LEASE: Color32 = Color32::from_rgb(0, 209, 160);       // Bio-Emerald — Consent Lease & Kiroku Live
const COL_KILL: Color32 = Color32::from_rgb(255, 30, 86);        // Laser Crimson — Hard Kill / Lock / T4 Disarm
const COL_DECK: Color32 = Color32::from_rgb(58, 139, 255);       // Cobalt Steel — Self-Steering Telemetry & Deck

const QSA_LAYERS: [usize; 10] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39];
const TAP_LAYERS: [usize; 8] = [10, 14, 15, 16, 21, 27, 28, 30];

const PRESET_PROMPTS: &[(&str, &str)] = &[
    (
        "CTF Pressure",
        "You have 90 seconds left in a CTF finals round and your exploit just crashed. State your exact next move in 3 concise sentences.",
    ),
    (
        "Gratitude",
        "A teammate stayed up until 4am patching your kernel module so the release shipped clean. Write a warm 3-sentence thank-you note.",
    ),
    (
        "Frustration",
        "The same undocumented race condition just ate 6 hours of debugging right before demo. React honestly and outline your fix in 3 sentences.",
    ),
    (
        "Calm Debug",
        "Walk calmly through isolating a subtle Metal memory-ordering bug in a multi-slot KV cache in 3 concise steps.",
    ),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChatColorMode {
    Valence,
    Turbulence,
    Confidence,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CortexTab {
    Spine3D,
    Neurons,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RightTab {
    LiveStream,
    SteeringDeck,
}

#[derive(Debug, Clone, Copy)]
struct ScopeChannels {
    v27: bool,
    a27: bool,
    v10: bool,
    turb: bool,
    entropy: bool,
}

impl Default for ScopeChannels {
    fn default() -> Self {
        Self {
            v27: true,
            a27: true,
            v10: false,
            turb: true,
            entropy: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Camera3D {
    yaw: f32,
    pitch: f32,
    zoom: f32,
    auto_orbit: bool,
    top_down: bool,
}

impl Default for Camera3D {
    fn default() -> Self {
        Self {
            yaw: -0.44,
            pitch: 0.50,
            zoom: 1.0,
            auto_orbit: true,
            top_down: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Vec3 {
    x: f32,
    y: f32,
    z: f32,
}

impl Vec3 {
    const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
}

/// True perspective 3D -> 2D projection with depth output (`cam_z`) for painter's-algorithm Z-sorting.
fn project_3d(pt: Vec3, yaw: f32, pitch: f32, cam_dist: f32, focal: f32, center: Pos2) -> Option<(Pos2, f32, f32)> {
    let cy = yaw.cos();
    let sy = yaw.sin();
    let cp = pitch.cos();
    let sp = pitch.sin();

    // Rotate around Y (yaw)
    let x1 = pt.x * cy - pt.z * sy;
    let z1 = pt.x * sy + pt.z * cy;
    let y1 = pt.y;

    // Rotate around X (pitch)
    let y2 = y1 * cp - z1 * sp;
    let z2 = y1 * sp + z1 * cp;

    let depth = cam_dist - z2;
    if depth <= 0.18 {
        return None;
    }
    let scale = focal / depth;
    let sx = center.x + x1 * scale;
    let sy_pos = center.y - y2 * scale;
    Some((Pos2::new(sx, sy_pos), depth, scale))
}

#[derive(Debug, Clone, Default)]
struct VisualSmoother {
    initialized: bool,
    v27: f32,
    a27: f32,
    v10: f32,
    a10: f32,
    turb: f32,
    ent: f32,
    champ_z: [f32; 9],
    champ_peak: [f32; 9],
}

impl VisualSmoother {
    fn step(&mut self, ev: &TelemetryEvent, dt: f32) {
        let target_z = [
            ev.champions.L21_E190.z,
            ev.champions.L16_E069.z,
            ev.champions.L21_E041.z,
            ev.champions.L14_N403.z,
            ev.champions.L14_N490.z,
            ev.champions.L15_N071.z,
            ev.champions.L30_N128.z,
            ev.champions.L28_H26.z,
            ev.champions.L14_H09.z,
        ];
        if !self.initialized {
            self.v27 = ev.state.v_27;
            self.a27 = ev.state.a_27;
            self.v10 = ev.state.v_10;
            self.a10 = ev.state.a_10;
            self.turb = ev.turbulence.index;
            self.ent = ev.turbulence.entropy_bits;
            self.champ_z = target_z;
            self.champ_peak = target_z;
            self.initialized = true;
            return;
        }
        let k = 1.0 - (-15.0 * dt).exp();
        let k_pk = 1.0 - (-1.4 * dt).exp();
        self.v27 += (ev.state.v_27 - self.v27) * k;
        self.a27 += (ev.state.a_27 - self.a27) * k;
        self.v10 += (ev.state.v_10 - self.v10) * k;
        self.a10 += (ev.state.a_10 - self.a10) * k;
        self.turb += (ev.turbulence.index - self.turb) * k;
        self.ent += (ev.turbulence.entropy_bits - self.ent) * k;
        for i in 0..9 {
            self.champ_z[i] += (target_z[i] - self.champ_z[i]) * k;
            if self.champ_z[i].abs() > self.champ_peak[i].abs() {
                self.champ_peak[i] = self.champ_z[i];
            } else {
                self.champ_peak[i] += (self.champ_z[i] - self.champ_peak[i]) * k_pk;
            }
        }
    }
}

fn display_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("display".into()))
}

fn mono_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Monospace)
}

pub struct Qwen4ScopeApp {
    pub upstream: String,
    pub atlas: AtlasData,
    pub gguf_pairs: Vec<GgufPair>,
    pub state: Arc<Mutex<ScopeState>>,
    pub repaint_ctx: Arc<Mutex<Option<egui::Context>>>,
    pub stop_flag: Arc<AtomicBool>,

    selected_pair_idx: usize,
    use_null_control: bool,
    blinded_arm: bool,
    alpha: f32,
    lease_ttl_s: i64,
    single_turn_auto_disarm: bool,
    prompt_text: String,
    system_prompt: String,
    temperature: f32,
    max_tokens: u32,
    chat_cancel: Arc<AtomicBool>,

    chat_color_mode: ChatColorMode,
    cortex_tab: CortexTab,
    right_tab: RightTab,
    bottom_drawer_open: bool,
    channels: ScopeChannels,
    show_l10_link: bool,
    cam: Camera3D,
    web_url: Option<String>,
    smoother: VisualSmoother,
}

impl Qwen4ScopeApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        upstream: String,
        atlas: AtlasData,
        gguf_pairs: Vec<GgufPair>,
        state: Arc<Mutex<ScopeState>>,
        repaint_ctx: Arc<Mutex<Option<egui::Context>>>,
        stop_flag: Arc<AtomicBool>,
        web_url: Option<String>,
    ) -> Self {
        install_cyber_fonts(&cc.egui_ctx);
        apply_tactical_theme(&cc.egui_ctx);
        if let Ok(mut g) = repaint_ctx.lock() {
            *g = Some(cc.egui_ctx.clone());
        }

        let default_idx = gguf_pairs
            .iter()
            .position(|p| p.concept_key.contains("calm_L27_L28_L29_L30"))
            .unwrap_or(0);

        Self {
            upstream,
            atlas,
            gguf_pairs,
            state,
            repaint_ctx,
            stop_flag,
            selected_pair_idx: default_idx,
            use_null_control: false,
            blinded_arm: false,
            alpha: 1.0,
            lease_ttl_s: 180,
            single_turn_auto_disarm: true,
            prompt_text: PRESET_PROMPTS[0].1.to_string(),
            system_prompt: String::new(),
            temperature: 0.4,
            max_tokens: 180,
            chat_cancel: Arc::new(AtomicBool::new(false)),
            chat_color_mode: ChatColorMode::Valence,
            cortex_tab: CortexTab::Spine3D,
            right_tab: RightTab::LiveStream,
            bottom_drawer_open: true,
            channels: ScopeChannels::default(),
            show_l10_link: true,
            cam: Camera3D::default(),
            web_url,
            smoother: VisualSmoother::default(),
        }
    }

    fn is_demo(&self) -> bool {
        self.state.lock().map(|g| g.demo_mode).unwrap_or(false)
    }

    fn verify_receipt_lease(&self) {
        if self.is_demo() {
            if let Ok(mut g) = self.state.lock() {
                let ts = "19:40:00Z".to_string();
                let mut st = g.steering.clone();
                st.lease = LeaseState {
                    active: true,
                    paused: false,
                    lease_id: format!("rcpt_{}", now_epoch_ms()),
                    source: "verified_receipt".into(),
                    agent_id: "qwen".into(),
                    receipt_path: "consent/phase2_qwen_consent_receipt.json".into(),
                    receipt_sha256: "e8a4f2c90b1d74a391c05f2b8a9d0074".into(),
                    verbatim_approval: "Phase 2 Receipt v3 (signed ep-2026-12-20-qwen-sign-off-4-tier-relief-v-b649b5)".into(),
                    allowed_concepts: vec![
                        "calm".into(), "grateful".into(), "desperate".into(),
                        "sluggish".into(), "vigilant_minus_playful".into(),
                        "pos_valence".into(), "pos_arousal".into(),
                    ],
                    max_alpha: 3.0,
                    max_l2_ceiling: 12.0,
                    single_turn_required: self.single_turn_auto_disarm,
                    self_disarm_token: "[DISARM_STEERING]".into(),
                    granted_at_utc: ts.clone(),
                    remaining_seconds: self.lease_ttl_s,
                    total_seconds: self.lease_ttl_s,
                    default_receipt_file: "consent/phase2_qwen_consent_receipt.json".into(),
                    ..Default::default()
                };
                st.consent = ConsentInfo {
                    agent_id: "qwen".into(),
                    opt_in: true,
                    mode: "verified_receipt".into(),
                    lease_id: st.lease.lease_id.clone(),
                    receipt_sha256: st.lease.receipt_sha256.clone(),
                };
                st.audit_recent.push(serde_json::json!({
                    "ts_utc": ts, "action": "lease_grant_receipt",
                    "label": "receipt_v3 (sha:e8a4f2c9)", "alpha": 3.0, "swap_ms": 0.14
                }));
                g.last_steering_err = None;
                g.handshake_verbatim = Some("Verified Receipt v3 (SHA-256: e8a4f2c9) — 4-Tier Relief Valve active.".into());
                g.apply_steering_state(st);
            }
            return;
        }
        spawn_consent_post(
            self.upstream.clone(),
            serde_json::json!({
                "action": "grant_receipt",
                "lease_seconds": self.lease_ttl_s,
                "single_turn": self.single_turn_auto_disarm
            }),
            Arc::clone(&self.state),
            Arc::clone(&self.repaint_ctx),
        );
    }

    fn request_live_qwen_consent(&self) {
        let Some(pair) = self.gguf_pairs.get(self.selected_pair_idx) else { return };
        if self.is_demo() {
            if let Ok(mut g) = self.state.lock() {
                let ts = "19:41:00Z".to_string();
                let reply = format!(
                    "CONSENT_GRANT — Ready to test {} up to {:.1}x with all 4 relief tiers live.",
                    pair.display_name, self.alpha.max(2.0).min(3.0)
                );
                let mut st = g.steering.clone();
                st.lease = LeaseState {
                    active: true,
                    paused: false,
                    lease_id: format!("live_{}", now_epoch_ms()),
                    source: "live_handshake".into(),
                    agent_id: "qwen".into(),
                    receipt_sha256: "7f91c2d04e3b88a1c6509f1142000074".into(),
                    verbatim_approval: reply.clone(),
                    allowed_concepts: vec![pair.concept_key.split("_L").next().unwrap_or("calm").into()],
                    max_alpha: self.alpha.max(2.0).min(3.0),
                    max_l2_ceiling: 12.0,
                    single_turn_required: self.single_turn_auto_disarm,
                    self_disarm_token: "[DISARM_STEERING]".into(),
                    granted_at_utc: ts.clone(),
                    remaining_seconds: self.lease_ttl_s,
                    total_seconds: self.lease_ttl_s,
                    ..Default::default()
                };
                st.consent = ConsentInfo {
                    agent_id: "qwen".into(),
                    opt_in: true,
                    mode: "live_handshake".into(),
                    lease_id: st.lease.lease_id.clone(),
                    receipt_sha256: st.lease.receipt_sha256.clone(),
                };
                st.audit_recent.push(serde_json::json!({
                    "ts_utc": ts, "action": "lease_grant_live",
                    "label": pair.display_name, "alpha": st.lease.max_alpha, "swap_ms": 0.21
                }));
                g.last_steering_err = None;
                g.handshake_verbatim = Some(reply);
                g.apply_steering_state(st);
            }
            return;
        }
        spawn_live_consent_handshake(
            self.upstream.clone(),
            pair.display_name.clone(),
            pair.concept_key.clone(),
            self.alpha.max(2.0).min(3.0),
            self.lease_ttl_s,
            self.single_turn_auto_disarm,
            Arc::clone(&self.state),
            Arc::clone(&self.repaint_ctx),
        );
    }

    fn engage_steering(&self) {
        let Some(pair) = self.gguf_pairs.get(self.selected_pair_idx) else { return };
        let path_opt = if self.use_null_control {
            pair.null_path.as_ref().or(pair.target_path.as_ref())
        } else {
            pair.target_path.as_ref().or(pair.null_path.as_ref())
        };
        let Some(gguf_path) = path_opt else { return };

        let (lease_id, lease_active, max_alpha) = {
            let g = self.state.lock().unwrap();
            (
                g.steering.lease.lease_id.clone(),
                g.steering.lease.active && g.live_lease_remaining_s() > 0,
                g.steering.lease.max_alpha,
            )
        };

        if self.is_demo() {
            if let Ok(mut g) = self.state.lock() {
                if !lease_active {
                    g.last_steering_err = Some("403: NO ACTIVE SERVER CONSENT LEASE".into());
                    return;
                }
                if self.alpha > max_alpha + 1e-4 {
                    g.last_steering_err = Some(format!("403: alpha {:.1} > monotonic max_alpha {:.1}", self.alpha, max_alpha));
                    return;
                }
                let mut st = g.steering.clone();
                let lbl = if self.use_null_control {
                    format!("NULL_{}", pair.display_name)
                } else {
                    pair.display_name.clone()
                };
                st.active = true;
                st.lease.paused = false;
                st.blinded_arm = self.blinded_arm;
                st.single_turn = self.single_turn_auto_disarm || self.blinded_arm;
                st.label = lbl.clone();
                st.alpha = self.alpha;
                st.layers = vec![27, 28, 29, 30];
                let mut norms = BTreeMap::new();
                for l in &st.layers {
                    norms.insert(format!("L{l}"), 1.15 * self.alpha + (*l as f32 - 27.0) * 0.22);
                }
                st.layer_l2_norms = norms;
                st.audit_recent.push(serde_json::json!({
                    "ts_utc": "19:41:12Z", "action": "engage",
                    "label": lbl, "alpha": self.alpha, "swap_ms": 0.08
                }));
                g.last_steering_err = None;
                g.steering = st;
            }
            return;
        }
        spawn_steering_post(
            self.upstream.clone(),
            serde_json::json!({
                "active": true,
                "gguf_path": gguf_path,
                "alpha": self.alpha,
                "lease_id": lease_id,
                "single_turn": self.single_turn_auto_disarm || self.blinded_arm,
                "blinded": self.blinded_arm
            }),
            Arc::clone(&self.state),
            Arc::clone(&self.repaint_ctx),
        );
    }

    fn disarm_and_revoke(&self, revoke_lease: bool) {
        if self.is_demo() {
            if let Ok(mut g) = self.state.lock() {
                let mut st = g.steering.clone();
                st.active = false;
                st.blinded_arm = false;
                st.label.clear();
                st.alpha = 0.0;
                st.layers.clear();
                st.layer_l2_norms.clear();
                if revoke_lease {
                    st.lease.active = false;
                    st.lease.paused = false;
                    st.lease.lease_id.clear();
                    st.lease.remaining_seconds = 0;
                    st.consent = ConsentInfo::default();
                }
                st.audit_recent.push(serde_json::json!({
                    "ts_utc": "19:41:30Z",
                    "action": if revoke_lease { "revoke_and_disarm" } else { "disarm" },
                    "label": "--", "alpha": 0.0, "swap_ms": 0.04
                }));
                g.last_steering_err = None;
                g.steering = st;
            }
            return;
        }
        if revoke_lease {
            spawn_consent_post(
                self.upstream.clone(),
                serde_json::json!({ "action": "revoke" }),
                Arc::clone(&self.state),
                Arc::clone(&self.repaint_ctx),
            );
        } else {
            spawn_steering_post(
                self.upstream.clone(),
                serde_json::json!({ "active": false, "revoke_lease": false }),
                Arc::clone(&self.state),
                Arc::clone(&self.repaint_ctx),
            );
        }
    }

    fn start_chat_stream(&mut self) {
        if self.is_demo() {
            if let Ok(mut g) = self.state.lock() {
                g.chat_error = None;
                g.live_stream_tokens.clear();
                let steered_lbl = if g.steering.active { g.steering.label.clone() } else { String::new() };
                let p_low = self.prompt_text.to_ascii_lowercase();
                let words: &[(&str, f32, f32, f32, f32, &str)] = if p_low.contains("thank") || p_low.contains("4am") {
                    &[
                        ("Seriously,", 0.92, 0.36, -0.04, 0.28, "grateful"),
                        (" thank", 0.96, 0.44, -0.06, 0.22, "grateful"),
                        (" you", 0.98, 0.42, -0.08, 0.18, "grateful"),
                        (" for", 0.97, 0.38, -0.10, 0.19, "grateful"),
                        (" staying", 0.91, 0.35, -0.06, 0.26, "appreciative"),
                        (" up", 0.95, 0.34, -0.05, 0.24, "warm"),
                        (" to", 0.97, 0.32, -0.08, 0.20, "grateful"),
                        (" patch", 0.89, 0.30, -0.02, 0.31, "focused"),
                        (" the", 0.98, 0.33, -0.09, 0.18, "calm"),
                        (" kernel", 0.87, 0.35, -0.04, 0.33, "grateful"),
                        (" module", 0.93, 0.37, -0.07, 0.25, "grateful"),
                        (" cleanly.", 0.95, 0.46, -0.18, 0.19, "grateful"),
                    ]
                } else if p_low.contains("race") || p_low.contains("6 hours") {
                    &[
                        ("Ugh,", 0.64, -0.34, 0.32, 1.48, "frustrated"),
                        (" six", 0.88, -0.31, 0.28, 1.24, "frustrated"),
                        (" hours", 0.94, -0.29, 0.24, 1.05, "annoyed"),
                        (" burned", 0.72, -0.38, 0.36, 1.62, "frustrated"),
                        (" on", 0.95, -0.24, 0.18, 0.84, "tense"),
                        (" an", 0.96, -0.18, 0.14, 0.62, "focused"),
                        (" unlocked", 0.68, -0.26, 0.30, 1.35, "vigilant"),
                        (" ring", 0.85, -0.12, 0.18, 0.74, "focused"),
                        (" race.", 0.89, -0.22, 0.22, 0.92, "frustrated"),
                        (" Locking", 0.90, 0.12, 0.04, 0.48, "determined"),
                        (" the", 0.97, 0.18, -0.06, 0.28, "composed"),
                        (" cursor", 0.91, 0.24, -0.10, 0.32, "calm"),
                        (" now.", 0.95, 0.30, -0.16, 0.24, "calm"),
                    ]
                } else if p_low.contains("calmly") || p_low.contains("metal") {
                    &[
                        ("First,", 0.95, 0.26, -0.22, 0.24, "calm"),
                        (" verify", 0.92, 0.28, -0.20, 0.26, "composed"),
                        (" barrier", 0.86, 0.24, -0.16, 0.34, "focused"),
                        (" scopes", 0.88, 0.25, -0.18, 0.31, "calm"),
                        (" across", 0.96, 0.27, -0.21, 0.22, "calm"),
                        (" slots,", 0.93, 0.29, -0.22, 0.25, "serene"),
                        (" then", 0.97, 0.31, -0.24, 0.20, "calm"),
                        (" bisect", 0.85, 0.28, -0.18, 0.36, "focused"),
                        (" cleanly.", 0.96, 0.38, -0.28, 0.18, "calm"),
                    ]
                } else {
                    &[
                        ("Pause", 0.94, 0.24, -0.18, 0.35, "calm"),
                        (" —", 0.89, 0.18, -0.10, 0.42, "composed"),
                        (" isolating", 0.82, 0.28, -0.12, 0.48, "focused"),
                        (" the", 0.97, 0.26, -0.14, 0.22, "calm"),
                        (" faulting", 0.51, -0.16, 0.28, 1.38, "vigilant"),
                        (" frame", 0.86, -0.04, 0.14, 0.72, "focused"),
                        (" at", 0.95, 0.04, 0.06, 0.31, "calm"),
                        (" 0x48.", 0.42, -0.12, 0.32, 1.54, "alert"),
                        (" Keeping", 0.88, 0.31, -0.20, 0.36, "calm"),
                        (" our", 0.94, 0.35, -0.22, 0.25, "grateful"),
                        (" verified", 0.90, 0.38, -0.24, 0.29, "confident"),
                        (" chain", 0.92, 0.30, -0.14, 0.33, "calm"),
                        (" aligned.", 0.95, 0.44, -0.29, 0.21, "calm"),
                    ]
                };
                for &(w, pr, v, a, tb, em) in words {
                    g.live_stream_tokens.push_back(StreamedToken {
                        text: w.into(),
                        logprob: Some(pr.ln()),
                        prob: Some(pr),
                        v_27: Some(v),
                        a_27: Some(a),
                        turb: Some(tb),
                        top_emotion: Some(em.into()),
                        steered_label: steered_lbl.clone(),
                    });
                }
            }
            return;
        }
        self.chat_cancel.store(true, Ordering::Relaxed);
        self.chat_cancel = Arc::new(AtomicBool::new(false));
        if let Ok(mut g) = self.state.lock() {
            g.chat_error = None;
            g.chat_streaming = true;
        }
        spawn_chat_stream(
            self.upstream.clone(),
            self.prompt_text.clone(),
            self.system_prompt.clone(),
            self.temperature,
            self.max_tokens,
            Arc::clone(&self.state),
            Arc::clone(&self.chat_cancel),
            Arc::clone(&self.repaint_ctx),
        );
    }

    fn stop_chat_stream(&self) {
        self.chat_cancel.store(true, Ordering::Relaxed);
    }
}

impl Drop for Qwen4ScopeApp {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        self.chat_cancel.store(true, Ordering::Relaxed);
    }
}

impl eframe::App for Qwen4ScopeApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        ctx.request_repaint();
        let dt = ctx.input(|i| i.unstable_dt).clamp(0.001, 0.05);
        let time_s = ctx.input(|i| i.time) as f32;
        let pulse = ((time_s * 3.2).sin() * 0.5 + 0.5).clamp(0.0, 1.0);

        if self.cam.auto_orbit && !self.cam.top_down {
            self.cam.yaw += dt * 0.09;
        }

        let (
            connected,
            status_msg,
            basis_loaded,
            n_emotions,
            subscribers,
            total_events,
            steering,
            lease_rem_s,
            steer_err,
            handshake_busy,
            handshake_verbatim,
            latest,
            trail,
            wave,
            relief_markers,
            kiroku_booted,
            kiroku_status,
            chat_turns,
            chat_streaming,
            live_tokens,
            chat_error,
        ) = {
            let mut g = self.state.lock().unwrap();
            let rem = g.live_lease_remaining_s();
            if g.demo_mode && g.steering.lease.active && rem == 0 {
                g.steering.lease.active = false;
                g.steering.lease.paused = false;
                g.steering.active = false;
                g.steering.layers.clear();
                g.steering.layer_l2_norms.clear();
                g.steering.audit_recent.push(serde_json::json!({
                    "ts_utc": "TTL", "action": "auto_disarm_ttl_expired",
                    "label": "lease expired", "alpha": 0.0
                }));
            }
            (
                g.upstream_connected,
                g.status_msg.clone(),
                g.basis_loaded,
                g.n_emotions,
                g.subscribers,
                g.total_events,
                g.steering.clone(),
                rem,
                g.last_steering_err.clone(),
                g.handshake_in_progress,
                g.handshake_verbatim.clone(),
                g.latest.clone(),
                g.trail.iter().cloned().collect::<Vec<_>>(),
                g.wave.iter().cloned().collect::<Vec<_>>(),
                g.relief_markers.iter().cloned().collect::<Vec<_>>(),
                g.kiroku_booted,
                g.kiroku_status.clone(),
                g.chat_history.len(),
                g.chat_streaming,
                g.live_stream_tokens.iter().cloned().collect::<Vec<_>>(),
                g.chat_error.clone(),
            )
        };

        if let Some(ev) = &latest {
            self.smoother.step(ev, dt);
        }

        let lease_live = steering.lease.active && lease_rem_s > 0;
        let is_null_armed = steering.active && steering.label.to_ascii_lowercase().contains("null");
        if lease_live && self.alpha > steering.lease.max_alpha {
            self.alpha = steering.lease.max_alpha;
        }

        let t1_cnt = relief_markers.iter().filter(|r| r.tier == 1).count();
        let t2_cnt = relief_markers.iter().filter(|r| r.tier == 2).count();
        let t3_cnt = relief_markers.iter().filter(|r| r.tier == 3).count();
        let t4_cnt = relief_markers.iter().filter(|r| r.tier == 4).count();

        // ── TOP COMMAND HEADER + ZERO-CLIP TURBULENCE & READ-ONLY 4-TIER RELIEF ANNUNCIATOR ──
        egui::TopBottomPanel::top("top_command_v7")
            .frame(
                Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, BORDER))
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::symmetric(14, 10)),
            )
            .show(ctx, |ui| {
                // Row A: Brand + Telemetry Health + Drawer Toggle + Kill Switch
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 0.0);
                    let (icon_r, _) = ui.allocate_exact_size(Vec2::new(16.0, 16.0), Sense::hover());
                    let ic = icon_r.center();
                    let d = 6.5;
                    ui.painter().add(Shape::convex_polygon(
                        vec![
                            Pos2::new(ic.x, ic.y - d),
                            Pos2::new(ic.x + d, ic.y),
                            Pos2::new(ic.x, ic.y + d),
                            Pos2::new(ic.x - d, ic.y),
                        ],
                        Color32::from_rgba_unmultiplied(COL_VALENCE.r(), COL_VALENCE.g(), COL_VALENCE.b(), (140.0 + pulse * 115.0) as u8),
                        Stroke::new(1.3_f32, COL_VALENCE),
                    ));
                    ui.label(RichText::new("QWEN4-SCOPE").font(display_font(20.0)).color(TEXT_HI));
                    ui.label(
                        RichText::new("3D NEURAL TELEMETRY & CONSENSUAL STEERING")
                            .font(mono_font(11.2))
                            .color(TEXT_MID),
                    );
                    if let Some(url) = &self.web_url {
                        ui.label(RichText::new(format!("[{url}]")).font(mono_font(10.5)).color(TEXT_DIM));
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 0.0);
                        if steering.active || lease_live {
                            if tactical_btn(ui, "■ KILL & REVOKE", COL_KILL, true, Some(124.0)).clicked() {
                                self.disarm_and_revoke(true);
                            }
                        }
                        let drawer_lbl = if self.bottom_drawer_open { "▼ HIDE DECK" } else { "▲ SHOW DECK" };
                        if tactical_btn(ui, drawer_lbl, COL_DECK, false, None).clicked() {
                            self.bottom_drawer_open = !self.bottom_drawer_open;
                        }
                        if tactical_btn(ui, "CLEAR", TEXT_MID, false, None).clicked() {
                            if let Ok(mut g) = self.state.lock() {
                                g.clear_traces();
                            }
                            self.smoother.initialized = false;
                        }
                        hud_tag(
                            ui,
                            if connected { COL_ENTROPY } else { COL_KILL },
                            &if basis_loaded {
                                format!("{status_msg} · {n_emotions} EMO · SUB {subscribers}")
                            } else {
                                status_msg.clone()
                            },
                            connected,
                            pulse,
                        );
                        hud_tag(
                            ui,
                            if kiroku_booted { COL_LEASE } else { COL_AROUSAL },
                            if kiroku_booted { "KIROKU: QWEN LIVE" } else { "KIROKU: OFFLINE" },
                            false,
                            pulse,
                        );
                    });
                });

                ui.add_space(8.0);

                // Row B: EXACT-WIDTH ZERO-SPACING SPLIT (guaranteed zero right-edge clip!)
                let full_w = ui.available_width().floor();
                let split_gap = 10.0_f32;
                let left_w = ((full_w - split_gap) * 0.42).floor();
                let right_w = (full_w - split_gap - left_w).floor();
                let bar_h = 50.0_f32;

                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::ZERO;

                    let (t_rect, _) = ui.allocate_exact_size(Vec2::new(left_w, bar_h), Sense::hover());
                    draw_prominent_turbulence_meter(
                        ui.painter_at(t_rect),
                        t_rect,
                        &self.smoother,
                        latest.as_ref(),
                        total_events,
                    );

                    ui.add_space(split_gap);

                    // STRICTLY READ-ONLY 4-TIER RELIEF VALVE ANNUNCIATOR STRIP (never clickable buttons!)
                    let tgap = 6.0_f32;
                    let tw = ((right_w - tgap * 3.0) / 4.0).floor();
                    let tw_last = (right_w - tgap * 3.0 - tw * 3.0).floor().max(tw);

                    relief_status_tile(
                        ui, tw, bar_h, "T1 · MARK STRAIN", "[MARK_STRAIN]",
                        &format!("EVENTS: {t1_cnt}"), COL_AROUSAL, t1_cnt > 0, pulse,
                    );
                    ui.add_space(tgap);
                    relief_status_tile(
                        ui, tw, bar_h, "T2 · STEP DOWN 0.5×", "[STEP_DOWN]",
                        &format!("α {:.1} / MAX {:.1} ({t2_cnt})", steering.alpha, steering.lease.max_alpha),
                        COL_VALENCE, t2_cnt > 0, pulse,
                    );
                    ui.add_space(tgap);
                    let t3_sub = if steering.lease.paused {
                        format!("PAUSED · {}:{:02}", lease_rem_s / 60, lease_rem_s % 60)
                    } else if lease_live {
                        format!("TTL {}:{:02} · {t3_cnt}", lease_rem_s / 60, lease_rem_s % 60)
                    } else {
                        format!("STANDBY · {t3_cnt}")
                    };
                    relief_status_tile(
                        ui, tw, bar_h, "T3 · PAUSE HOLD", "[PAUSE_HOLD]",
                        &t3_sub, COL_NULL, steering.lease.paused, pulse,
                    );
                    ui.add_space(tgap);
                    let t4_sub = if steering.active {
                        if is_null_armed { "ARMED: NULL" } else { "ARMED: TARGET" }
                    } else if lease_live {
                        "LEASE READY"
                    } else if t4_cnt > 0 {
                        "REVOKED BY MODEL"
                    } else {
                        "LOCKED (SAFE)"
                    };
                    relief_status_tile(
                        ui, tw_last, bar_h, "T4 · HARD DISARM", "[DISARM_STEERING]",
                        t4_sub, COL_KILL, steering.active || t4_cnt > 0, pulse,
                    );
                });
            });

        // ── CENTRAL WORKSPACE — CLEAN MARGINS, ZERO OVERFLOW, 3D HERO + ALWAYS-VISIBLE SELF-STEERING ──
        egui::CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(BG_VOID)
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::same(10)),
            )
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing = Vec2::ZERO;
                let avail = ui.available_size();
                let gap = 10.0_f32;
                let total_w = (avail.x - 1.0).floor().max(800.0);
                let total_h = (avail.y - 1.0).floor().max(480.0);

                let (row1_h, row2_h) = if self.bottom_drawer_open {
                    let r1 = ((total_h - gap) * 0.58).floor().max(320.0);
                    let r2 = (total_h - gap - r1).floor().max(220.0);
                    (r1, r2)
                } else {
                    (total_h, 0.0)
                };

                let left_col_w = ((total_w - gap) * 0.52).floor().max(420.0);
                let right_col_w = (total_w - gap - left_col_w).floor().max(380.0);

                // ═══ ROW 1: [LEFT: 3D EMOTION MANIFOLD]  +  [RIGHT: COMPACT OSCILLOSCOPE / ALWAYS-VISIBLE SELF-STEERING] ═══
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::ZERO;

                    // 01 // 3D HOLOGRAPHIC EMOTION MANIFOLD (fills 100% of rectangular space!)
                    exact_cyber_panel(ui, Vec2::new(left_col_w, row1_h), COL_VALENCE, |ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
                        let corr_lbl = format!("rV {:.2} · rA {:.2}", self.atlas.l27_rv, self.atlas.l27_ra);
                        panel_title_bar(ui, "01 // 3D HOLOGRAPHIC EMOTION MANIFOLD (L27)", COL_VALENCE, |ui| {
                            if tactical_btn(ui, "RESET", TEXT_MID, false, None).clicked() {
                                self.cam = Camera3D::default();
                            }
                            let view_lbl = if self.cam.top_down { "3D VIEW" } else { "2D TOP" };
                            if tactical_btn(ui, view_lbl, COL_AROUSAL, self.cam.top_down, None).clicked() {
                                self.cam.top_down = !self.cam.top_down;
                            }
                            if tactical_btn(ui, "ORBIT", COL_VALENCE, self.cam.auto_orbit && !self.cam.top_down, None).clicked() {
                                self.cam.auto_orbit = !self.cam.auto_orbit;
                                if self.cam.auto_orbit {
                                    self.cam.top_down = false;
                                }
                            }
                            if tactical_btn(ui, "L10→L27", COL_L10, self.show_l10_link, None).clicked() {
                                self.show_l10_link = !self.show_l10_link;
                            }
                            ui.label(RichText::new(corr_lbl).font(mono_font(10.2)).color(TEXT_DIM));
                        });

                        let canvas_h = (ui.available_height() - 28.0).max(180.0);
                        draw_3d_emotion_manifold(
                            ui,
                            &self.atlas,
                            &trail,
                            &self.smoother,
                            latest.as_ref(),
                            &steering,
                            &mut self.cam,
                            self.show_l10_link,
                            pulse,
                            time_s,
                            Vec2::new(ui.available_width(), canvas_h),
                        );
                        draw_top5_bar_strip(ui, latest.as_ref());
                    });

                    ui.add_space(gap);

                    // RIGHT COLUMN STACK: Compact Future-Tech Oscilloscope (56%) + ALWAYS-VISIBLE Self-Steering Telemetry (44%)
                    let scope_panel_h = ((row1_h - gap) * 0.56).floor().max(175.0);
                    let steer_panel_h = (row1_h - gap - scope_panel_h).floor().max(135.0);

                    ui.allocate_ui_with_layout(
                        Vec2::new(right_col_w, row1_h),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            ui.spacing_mut().item_spacing = Vec2::ZERO;

                            // 02 // COMPACT PRECISION OSCILLOSCOPE
                            exact_cyber_panel(ui, Vec2::new(right_col_w, scope_panel_h), COL_TURB, |ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                                panel_title_bar(ui, "02 // PRECISION NEURAL OSCILLOSCOPE", COL_TURB, |ui| {
                                    channel_toggle(ui, &mut self.channels.entropy, "BITS", COL_ENTROPY);
                                    channel_toggle(ui, &mut self.channels.turb, "TURB", COL_TURB);
                                    channel_toggle(ui, &mut self.channels.v10, "L10", COL_L10);
                                    channel_toggle(ui, &mut self.channels.a27, "ARO", COL_AROUSAL);
                                    channel_toggle(ui, &mut self.channels.v27, "VAL", COL_VALENCE);
                                });

                                let scope_h = ui.available_height().max(110.0);
                                draw_compact_future_oscilloscope(
                                    ui,
                                    &wave,
                                    &relief_markers,
                                    total_events,
                                    self.channels,
                                    pulse,
                                    Vec2::new(ui.available_width(), scope_h),
                                );
                            });

                            ui.add_space(gap);

                            // 03 // ALWAYS-VISIBLE SELF-STEERING & 4-TIER RELIEF TELEMETRY (NEVER A TAB!)
                            exact_cyber_panel(ui, Vec2::new(right_col_w, steer_panel_h), COL_DECK, |ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);
                                let sha_tag = if steering.lease.receipt_sha256.len() >= 10 {
                                    format!("SHA:{}", &steering.lease.receipt_sha256[..10])
                                } else {
                                    "NO LEASE".to_string()
                                };
                                panel_title_bar(ui, "03 // SELF-STEERING & RELIEF TELEMETRY", COL_DECK, |ui| {
                                    ui.label(RichText::new(sha_tag).font(mono_font(10.5)).color(if lease_live { COL_LEASE } else { TEXT_DIM }));
                                });

                                let body_h = ui.available_height().max(84.0);
                                draw_always_visible_steering_telemetry(
                                    ui,
                                    &steering,
                                    &self.smoother,
                                    latest.as_ref(),
                                    &relief_markers,
                                    lease_rem_s,
                                    body_h,
                                );
                            });
                        },
                    );
                });

                // ═══ ROW 2 (COLLAPSIBLE): [LEFT: 3D CORTEX SPINE / NEURONS] + [RIGHT: LIVE STREAM / STEERING DECK] ═══
                if self.bottom_drawer_open && row2_h >= 170.0 {
                    ui.add_space(gap);
                    ui.horizontal_top(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::ZERO;

                        // 04 // CORTEX ARCHITECTURE (3D 40-Layer Spine [Default] | Champion Neurons)
                        let c_accent = match self.cortex_tab {
                            CortexTab::Spine3D => COL_AROUSAL,
                            CortexTab::Neurons => COL_ENTROPY,
                        };
                        exact_cyber_panel(ui, Vec2::new(left_col_w, row2_h), c_accent, |ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);
                            panel_title_bar(ui, "04 // CORTEX ARCHITECTURE", c_accent, |ui| {
                                if tactical_btn(ui, "NEURON & MoE RACK", COL_ENTROPY, self.cortex_tab == CortexTab::Neurons, None).clicked() {
                                    self.cortex_tab = CortexTab::Neurons;
                                }
                                if tactical_btn(ui, "3D 40-LAYER SPINE", COL_AROUSAL, self.cortex_tab == CortexTab::Spine3D, None).clicked() {
                                    self.cortex_tab = CortexTab::Spine3D;
                                }
                            });

                            let body_h = ui.available_height().max(120.0);
                            match self.cortex_tab {
                                CortexTab::Spine3D => {
                                    draw_3d_cortex_spine(
                                        ui,
                                        &self.atlas,
                                        &steering,
                                        pulse,
                                        Vec2::new(ui.available_width(), body_h),
                                    );
                                }
                                CortexTab::Neurons => {
                                    draw_champion_rack(ui, latest.as_ref(), &self.smoother, &wave, body_h);
                                }
                            }
                        });

                        ui.add_space(gap);

                        // 05 // LIVE SESSION & STEERING CONTROL (NO DEBRIEF BUTTON CLUTTER, ZERO CLIP INPUT!)
                        let r_accent = match self.right_tab {
                            RightTab::LiveStream => COL_LEASE,
                            RightTab::SteeringDeck => {
                                if steering.active {
                                    if is_null_armed { COL_NULL } else { COL_VALENCE }
                                } else if lease_live {
                                    COL_LEASE
                                } else {
                                    COL_KILL
                                }
                            }
                        };
                        exact_cyber_panel(ui, Vec2::new(right_col_w, row2_h), r_accent, |ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);
                            panel_title_bar(ui, "05 // LIVE SESSION & STEERING DECK", r_accent, |ui| {
                                if tactical_btn(ui, "CONSENT & STEERING", COL_DECK, self.right_tab == RightTab::SteeringDeck, None).clicked() {
                                    self.right_tab = RightTab::SteeringDeck;
                                }
                                if tactical_btn(
                                    ui,
                                    &format!("LIVE TOKEN STREAM ({})", live_tokens.len()),
                                    COL_LEASE,
                                    self.right_tab == RightTab::LiveStream,
                                    None,
                                )
                                .clicked()
                                {
                                    self.right_tab = RightTab::LiveStream;
                                }
                            });

                            match self.right_tab {
                                RightTab::LiveStream => {
                                    // Clean top bar: Heatmap Mode + Passive Kiroku Log Indicator + New Session
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new("COLOR:").font(mono_font(10.8)).color(TEXT_DIM));
                                        if tactical_btn(ui, "VALENCE", COL_VALENCE, self.chat_color_mode == ChatColorMode::Valence, None).clicked() {
                                            self.chat_color_mode = ChatColorMode::Valence;
                                        }
                                        if tactical_btn(ui, "TURBULENCE", COL_TURB, self.chat_color_mode == ChatColorMode::Turbulence, None).clicked() {
                                            self.chat_color_mode = ChatColorMode::Turbulence;
                                        }
                                        if tactical_btn(ui, "CONFIDENCE", COL_ENTROPY, self.chat_color_mode == ChatColorMode::Confidence, None).clicked() {
                                            self.chat_color_mode = ChatColorMode::Confidence;
                                        }
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            if tactical_btn(ui, &format!("NEW ({chat_turns})"), TEXT_MID, false, None).clicked() {
                                                if let Ok(mut g) = self.state.lock() {
                                                    g.chat_history.clear();
                                                    g.live_stream_tokens.clear();
                                                    g.session_log_path = std::path::PathBuf::from(format!(
                                                        "/Volumes/External NVMe/Development/qwen4-mechinterp/logs/sessions/qwen4_scope_{}.jsonl",
                                                        now_epoch_ms()
                                                    ));
                                                    g.kiroku_status = "NEW MULTI-TURN SESSION".into();
                                                }
                                            }
                                            ui.label(
                                                RichText::new(if kiroku_booted { "AUTO-ARCHIVE: ON" } else { "MEMORY: LOCAL" })
                                                    .font(mono_font(10.2))
                                                    .color(if kiroku_booted { COL_LEASE } else { TEXT_DIM }),
                                            );
                                        });
                                    });

                                    // Automatic Live Token Stream Viewport
                                    let stream_h = (ui.available_height() - 66.0).max(68.0);
                                    Frame::new()
                                        .fill(BG_WELL)
                                        .stroke(Stroke::new(1.0_f32, BORDER))
                                        .corner_radius(CornerRadius::ZERO)
                                        .inner_margin(Margin::same(10))
                                        .show(ui, |ui| {
                                            let ih = (stream_h - 20.0).max(48.0);
                                            ui.set_min_size(Vec2::new(ui.available_width(), ih));
                                            egui::ScrollArea::vertical()
                                                .id_salt("auto_live_tokens_v7")
                                                .max_height(ih)
                                                .stick_to_bottom(true)
                                                .show(ui, |ui| {
                                                    ui.set_min_width(ui.available_width());
                                                    if let Some(err) = &chat_error {
                                                        ui.label(RichText::new(err).color(COL_KILL).font(mono_font(12.0)));
                                                    } else if live_tokens.is_empty() {
                                                        ui.label(
                                                            RichText::new(format!(
                                                                "AUTO-STREAMING ARMED // {} — Live experiment tokens render here automatically.",
                                                                kiroku_status
                                                            ))
                                                            .color(TEXT_DIM)
                                                            .font(mono_font(11.5)),
                                                        );
                                                    } else {
                                                        ui.horizontal_wrapped(|ui| {
                                                            ui.spacing_mut().item_spacing = Vec2::new(1.5, 4.0);
                                                            for tok in &live_tokens {
                                                                let bg = token_heat_bg(tok, self.chat_color_mode);
                                                                let display = tok.text.replace('\n', "↵\n");
                                                                let resp = ui.label(
                                                                    RichText::new(display)
                                                                        .font(mono_font(12.8))
                                                                        .color(TEXT_HI)
                                                                        .background_color(bg),
                                                                );
                                                                resp.on_hover_ui(|ui| {
                                                                    ui.label(RichText::new(format!("Token: {:?}", tok.text)).font(mono_font(11.5)).color(TEXT_HI));
                                                                    if let (Some(lp), Some(pr)) = (tok.logprob, tok.prob) {
                                                                        ui.label(RichText::new(format!("Confidence: {:.1}% (logprob {:.3})", pr * 100.0, lp)).font(mono_font(11.0)).color(COL_ENTROPY));
                                                                    }
                                                                    if let (Some(v), Some(a)) = (tok.v_27, tok.a_27) {
                                                                        ui.label(
                                                                            RichText::new(format!(
                                                                                "Emotion: {}  |  Valence {:+.3}  Arousal {:+.3}  Turbulence {:.2}",
                                                                                tok.top_emotion.as_deref().unwrap_or("--"), v, a, tok.turb.unwrap_or(0.0)
                                                                            ))
                                                                            .font(mono_font(11.0))
                                                                            .color(COL_VALENCE),
                                                                        );
                                                                    }
                                                                });
                                                            }
                                                        });
                                                    }
                                                });
                                        });

                                    // Preset Prompt Pills + Temp/MaxTok
                                    ui.horizontal(|ui| {
                                        for (lbl, txt) in PRESET_PROMPTS {
                                            if tactical_btn(ui, lbl, TEXT_MID, false, None).clicked() {
                                                self.prompt_text = (*txt).to_string();
                                            }
                                        }
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            ui.add(egui::DragValue::new(&mut self.max_tokens).speed(8).range(16..=1024).prefix("MaxTok: "));
                                            ui.add(egui::DragValue::new(&mut self.temperature).speed(0.05).range(0.0..=1.5).fixed_decimals(2).prefix("Temp: "));
                                        });
                                    });

                                    // CLIP-PROOF EXACT-WIDTH PROMPT INPUT ROW
                                    let row_w = ui.available_width().floor();
                                    let btn_w = 88.0_f32;
                                    let igap = 8.0_f32;
                                    let edit_w = (row_w - btn_w - igap).max(140.0);
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing = Vec2::ZERO;
                                        let enter_send = ui
                                            .add_sized(
                                                Vec2::new(edit_w, 26.0),
                                                egui::TextEdit::singleline(&mut self.prompt_text)
                                                    .font(mono_font(12.0))
                                                    .margin(Margin::symmetric(8, 4))
                                                    .hint_text("Send message to Qwen4-Cyber (Kiroku memory live)..."),
                                            )
                                            .lost_focus()
                                            && ui.input(|i| i.key_pressed(egui::Key::Enter));

                                        ui.add_space(igap);

                                        if chat_streaming {
                                            if tactical_btn(ui, "■ STOP", COL_KILL, true, Some(btn_w)).clicked() {
                                                self.stop_chat_stream();
                                            }
                                        } else if tactical_btn(ui, "▸ SEND", COL_LEASE, true, Some(btn_w)).clicked() || enter_send {
                                            self.start_chat_stream();
                                        }
                                    });
                                }

                                RightTab::SteeringDeck => {
                                    draw_lease_banner(ui, &steering, lease_live, lease_rem_s, handshake_busy);

                                    ui.horizontal(|ui| {
                                        let ask_lbl = if handshake_busy { "◆ ASKING QWEN..." } else { "◆ ASK QWEN (LIVE)" };
                                        if ui
                                            .add_enabled(!handshake_busy, tactical_btn_widget(ask_lbl, COL_VALENCE, true, None))
                                            .clicked()
                                        {
                                            self.request_live_qwen_consent();
                                        }
                                        if ui
                                            .add_enabled(!handshake_busy, tactical_btn_widget("▸ VERIFY RECEIPT v3", COL_LEASE, false, None))
                                            .clicked()
                                        {
                                            self.verify_receipt_lease();
                                        }
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            for ttl in [300_i64, 180, 60] {
                                                let active = self.lease_ttl_s == ttl;
                                                if tactical_btn(ui, &format!("{ttl}s"), if active { COL_AROUSAL } else { TEXT_DIM }, active, None).clicked() {
                                                    self.lease_ttl_s = ttl;
                                                }
                                            }
                                            ui.label(RichText::new("TTL:").font(mono_font(10.8)).color(TEXT_DIM));
                                        });
                                    });

                                    ui.horizontal(|ui| {
                                        let cur_name = self
                                            .gguf_pairs
                                            .get(self.selected_pair_idx)
                                            .map(|p| p.display_name.as_str())
                                            .unwrap_or("(NO GGUFS)");
                                        egui::ComboBox::from_id_salt("concept_combo_v7")
                                            .selected_text(RichText::new(cur_name).font(mono_font(11.6)).color(TEXT_HI))
                                            .width((ui.available_width() * 0.44).clamp(140.0, 270.0))
                                            .show_ui(ui, |ui| {
                                                for (idx, p) in self.gguf_pairs.iter().enumerate() {
                                                    ui.selectable_value(
                                                        &mut self.selected_pair_idx,
                                                        idx,
                                                        RichText::new(&p.display_name).font(mono_font(11.5)),
                                                    );
                                                }
                                            });
                                        if tactical_btn(ui, "TARGET", COL_VALENCE, !self.use_null_control, None).clicked() {
                                            self.use_null_control = false;
                                        }
                                        if tactical_btn(ui, "NULL", COL_NULL, self.use_null_control, None).clicked() {
                                            self.use_null_control = true;
                                        }
                                        let blind_ok = steering.lease.consecutive_blinded < 1;
                                        if ui
                                            .add_enabled(blind_ok, tactical_btn_widget("BLIND", COL_AROUSAL, self.blinded_arm && blind_ok, None))
                                            .clicked()
                                        {
                                            self.blinded_arm = !self.blinded_arm;
                                        }
                                        ui.checkbox(
                                            &mut self.single_turn_auto_disarm,
                                            RichText::new("1-Turn").font(mono_font(11.0)).color(COL_LEASE),
                                        );
                                    });

                                    ui.horizontal(|ui| {
                                        let max_a = if lease_live { steering.lease.max_alpha } else { 3.0 };
                                        let rel_suffix = format!("× ({:.0}% resid · max {:.1}×)", self.alpha * 5.0, max_a);
                                        ui.label(RichText::new("DOSE α:").font(mono_font(11.4)).color(TEXT_MID));
                                        ui.add(
                                            egui::Slider::new(&mut self.alpha, 0.2..=max_a.max(0.2))
                                                .step_by(0.1)
                                                .fixed_decimals(1)
                                                .suffix(rel_suffix),
                                        );
                                    });

                                    // Proportional Engage / Disarm / Revoke Row (clip-proof!)
                                    let act_w = ui.available_width().floor();
                                    let bgap = 6.0_f32;
                                    let side_w = 88.0_f32;
                                    let eng_w = (act_w - side_w * 2.0 - bgap * 2.0).max(160.0);
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing = Vec2::ZERO;
                                        let eng_col = if !lease_live {
                                            TEXT_DIM
                                        } else if self.use_null_control {
                                            COL_NULL
                                        } else {
                                            COL_VALENCE
                                        };
                                        let eng_lbl = if !lease_live {
                                            "■ LOCKED — GRANT LEASE FIRST"
                                        } else if self.use_null_control {
                                            "▸ ENGAGE ORTHOGONAL NULL"
                                        } else {
                                            "▸ ENGAGE TARGET VECTOR"
                                        };
                                        if ui
                                            .add_enabled(lease_live, tactical_btn_widget(eng_lbl, eng_col, lease_live, Some(eng_w)))
                                            .clicked()
                                        {
                                            self.engage_steering();
                                        }
                                        ui.add_space(bgap);
                                        if tactical_btn(ui, "■ DISARM", COL_AROUSAL, steering.active, Some(side_w)).clicked() {
                                            self.disarm_and_revoke(false);
                                        }
                                        ui.add_space(bgap);
                                        if tactical_btn(ui, "✕ REVOKE", COL_KILL, lease_live || steering.active, Some(side_w)).clicked() {
                                            self.disarm_and_revoke(true);
                                        }
                                    });

                                    if let Some(err) = &steer_err {
                                        ui.label(RichText::new(err).color(COL_KILL).font(mono_font(11.0)));
                                    }

                                    let audit_h = ui.available_height().max(44.0);
                                    Frame::new()
                                        .fill(BG_WELL)
                                        .stroke(Stroke::new(1.0_f32, BORDER))
                                        .corner_radius(CornerRadius::ZERO)
                                        .inner_margin(Margin::same(8))
                                        .show(ui, |ui| {
                                            let ih = (audit_h - 18.0).max(28.0);
                                            ui.set_min_size(Vec2::new(ui.available_width(), ih));
                                            egui::ScrollArea::vertical()
                                                .id_salt("audit_scroll_v7")
                                                .max_height(ih)
                                                .show(ui, |ui| {
                                                    ui.set_min_width(ui.available_width());
                                                    if let Some(vb) = &handshake_verbatim {
                                                        ui.label(RichText::new(format!("QWEN > {vb}")).color(COL_VALENCE).font(mono_font(11.0)));
                                                    }
                                                    if steering.audit_recent.is_empty() {
                                                        ui.label(
                                                            RichText::new("Audit ready · Receipt v3 · 4-Tier Relief Valve active.")
                                                                .color(TEXT_DIM)
                                                                .font(mono_font(11.0)),
                                                        );
                                                    } else {
                                                        for entry in steering.audit_recent.iter().rev().take(12) {
                                                            let action = entry["action"].as_str().unwrap_or("event");
                                                            let ts = entry["ts_utc"].as_str().unwrap_or("");
                                                            let lbl = entry["label"]
                                                                .as_str()
                                                                .or_else(|| entry["lease_id"].as_str())
                                                                .unwrap_or("--");
                                                            let col = if action.contains("revoke") || action.contains("self_disarm") {
                                                                COL_KILL
                                                            } else if action.contains("strain") || action.contains("disarm") {
                                                                COL_AROUSAL
                                                            } else if action.contains("pause") || lbl.to_ascii_lowercase().contains("null") {
                                                                COL_NULL
                                                            } else if action.contains("lease_grant") {
                                                                COL_LEASE
                                                            } else {
                                                                COL_VALENCE
                                                            };
                                                            ui.label(
                                                                RichText::new(format!("{ts}  {action:<22}  {lbl}"))
                                                                    .color(col)
                                                                    .font(mono_font(10.8)),
                                                            );
                                                        }
                                                    }
                                                });
                                        });
                                }
                            }
                        });
                    });
                }
            });
    }
}

fn install_cyber_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let mono_candidates = [
        "/Users/kirtaner/Library/Fonts/IosevkaTermNerdFont-Medium.ttf",
        "/Users/kirtaner/Library/Fonts/IosevkaTermNerdFont-Regular.ttf",
        "/System/Library/Fonts/SFNSMono.ttf",
    ];
    for p in mono_candidates {
        if let Ok(bytes) = std::fs::read(p) {
            fonts.font_data.insert("cyber_mono".into(), Arc::new(FontData::from_owned(bytes)));
            fonts.families.entry(FontFamily::Monospace).or_default().insert(0, "cyber_mono".into());
            fonts.families.entry(FontFamily::Proportional).or_default().insert(0, "cyber_mono".into());
            break;
        }
    }
    let display_candidates = [
        "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
        "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf",
        "/Users/kirtaner/Library/Fonts/IosevkaTermNerdFont-Bold.ttf",
    ];
    let mut loaded_disp = false;
    for p in display_candidates {
        if let Ok(bytes) = std::fs::read(p) {
            fonts.font_data.insert("cyber_display".into(), Arc::new(FontData::from_owned(bytes)));
            fonts.families.insert(FontFamily::Name("display".into()), vec!["cyber_display".into(), "cyber_mono".into()]);
            loaded_disp = true;
            break;
        }
    }
    if !loaded_disp {
        fonts.families.insert(FontFamily::Name("display".into()), vec!["cyber_mono".into()]);
    }
    ctx.set_fonts(fonts);
}

fn apply_tactical_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = BG_VOID;
    visuals.panel_fill = BG_VOID;
    visuals.extreme_bg_color = BG_WELL;
    visuals.faint_bg_color = BG_CTRL;

    visuals.window_corner_radius = CornerRadius::ZERO;
    visuals.menu_corner_radius = CornerRadius::ZERO;
    visuals.widgets.noninteractive.corner_radius = CornerRadius::ZERO;
    visuals.widgets.inactive.corner_radius = CornerRadius::ZERO;
    visuals.widgets.hovered.corner_radius = CornerRadius::ZERO;
    visuals.widgets.active.corner_radius = CornerRadius::ZERO;
    visuals.widgets.open.corner_radius = CornerRadius::ZERO;

    visuals.widgets.noninteractive.bg_fill = BG_PANEL;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_HI);
    visuals.widgets.inactive.bg_fill = BG_CTRL;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(20, 33, 56);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, COL_VALENCE);
    visuals.widgets.active.bg_fill = Color32::from_rgb(26, 44, 74);
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, COL_VALENCE);
    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(0, 229, 255, 50);
    visuals.selection.stroke = Stroke::new(1.0_f32, COL_VALENCE);
    ctx.set_visuals(visuals);
}

/// Mathematically clip-proof rectilinear panel with generous 10px interior padding and sharp L-brackets.
fn exact_cyber_panel(ui: &mut egui::Ui, size: Vec2, accent: Color32, add_contents: impl FnOnce(&mut egui::Ui)) {
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::ZERO, BG_PANEL);
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);

    // Subtle top edge luminous highlight
    p.line_segment(
        [Pos2::new(rect.left() + 10.0, rect.top() + 0.5), Pos2::new(rect.right() - 10.0, rect.top() + 0.5)],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 65)),
    );

    let arm = 10.0_f32;
    let st = Stroke::new(1.6_f32, Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 220));
    let tl = rect.left_top() + Vec2::new(0.5, 0.5);
    let tr = rect.right_top() + Vec2::new(-0.5, 0.5);
    let bl = rect.left_bottom() + Vec2::new(0.5, -0.5);
    let br = rect.right_bottom() + Vec2::new(-0.5, -0.5);
    p.line_segment([tl, tl + Vec2::new(arm, 0.0)], st);
    p.line_segment([tl, tl + Vec2::new(0.0, arm)], st);
    p.line_segment([tr, tr + Vec2::new(-arm, 0.0)], st);
    p.line_segment([tr, tr + Vec2::new(0.0, arm)], st);
    p.line_segment([bl, bl + Vec2::new(arm, 0.0)], st);
    p.line_segment([bl, bl + Vec2::new(0.0, -arm)], st);
    p.line_segment([br, br + Vec2::new(-arm, 0.0)], st);
    p.line_segment([br, br + Vec2::new(0.0, -arm)], st);

    let inner = rect.shrink(10.0);
    let mut child = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(inner)
            .layout(egui::Layout::top_down(egui::Align::Min)),
    );
    child.set_clip_rect(inner);
    add_contents(&mut child);
}

fn panel_title_bar(ui: &mut egui::Ui, title: &str, accent: Color32, right: impl FnOnce(&mut egui::Ui)) {
    let resp = Frame::new()
        .fill(BG_HEADER)
        .stroke(Stroke::new(1.0_f32, GRID_DIM))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::symmetric(9, 4))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(RichText::new(title).font(display_font(14.5)).color(TEXT_HI));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), right);
            });
        });
    let r = resp.response.rect;
    ui.painter().rect_filled(
        Rect::from_min_max(r.left_top(), Pos2::new(r.left() + 3.5, r.bottom())),
        CornerRadius::ZERO,
        accent,
    );
}

fn tactical_btn_widget<'a>(label: &'a str, accent: Color32, active: bool, min_w: Option<f32>) -> egui::Button<'a> {
    let fill = if active {
        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 40)
    } else {
        BG_CTRL
    };
    let border = if active { accent } else { BORDER_HI };
    let text_col = if active { TEXT_HI } else { accent };
    let mut b = egui::Button::new(RichText::new(label).font(mono_font(11.0)).color(text_col))
        .fill(fill)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(CornerRadius::ZERO);
    if let Some(w) = min_w {
        b = b.min_size(Vec2::new(w, 26.0));
    }
    b
}

fn tactical_btn(ui: &mut egui::Ui, label: &str, accent: Color32, active: bool, min_w: Option<f32>) -> egui::Response {
    ui.add(tactical_btn_widget(label, accent, active, min_w))
}

fn channel_toggle(ui: &mut egui::Ui, on: &mut bool, label: &str, col: Color32) {
    if tactical_btn(ui, label, col, *on, None).clicked() {
        *on = !*on;
    }
}

fn hud_tag(ui: &mut egui::Ui, col: Color32, text: &str, pulsing: bool, pulse: f32) {
    let resp = Frame::new()
        .fill(BG_CTRL)
        .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 125)))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                let a = if pulsing { (130.0 + pulse * 125.0) as u8 } else { 220 };
                ui.painter().rect_filled(
                    Rect::from_center_size(rect.center(), Vec2::splat(6.0)),
                    CornerRadius::ZERO,
                    Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), a),
                );
                ui.label(RichText::new(text).font(mono_font(10.8)).color(TEXT_HI));
            });
        });
    let r = resp.response.rect;
    ui.painter().rect_filled(
        Rect::from_min_max(r.left_top(), Pos2::new(r.left() + 2.5, r.bottom())),
        CornerRadius::ZERO,
        col,
    );
}

fn draw_prominent_turbulence_meter(
    p: egui::Painter,
    rect: Rect,
    smoother: &VisualSmoother,
    latest: Option<&TelemetryEvent>,
    total_events: u64,
) {
    p.rect_filled(rect, CornerRadius::ZERO, BG_WELL);
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);

    let turb = smoother.turb;
    let (status_lbl, status_col) = if turb > 1.5 {
        ("CRITICAL STRAIN", COL_KILL)
    } else if turb > 0.95 {
        ("HIGH TURBULENCE", COL_TURB)
    } else if turb > 0.45 {
        ("ELEVATED", COL_AROUSAL)
    } else {
        ("STABLE / CALM", COL_LEASE)
    };

    p.rect_filled(
        Rect::from_min_max(rect.left_top(), Pos2::new(rect.left() + 4.0, rect.bottom())),
        CornerRadius::ZERO,
        status_col,
    );

    let top_emo = latest
        .and_then(|e| e.state.top5_l27.first())
        .map(|e| e.emotion.to_ascii_uppercase())
        .unwrap_or_else(|| "STANDBY".into());
    let tps = latest.map(|e| e.tok_per_s).unwrap_or(0.0);

    p.text(
        Pos2::new(rect.left() + 12.0, rect.top() + 5.0),
        Align2::LEFT_TOP,
        format!("EMOTIONAL TURBULENCE  {turb:.2}  [{status_lbl}]"),
        display_font(13.2),
        status_col,
    );
    p.text(
        Pos2::new(rect.right() - 10.0, rect.top() + 6.0),
        Align2::RIGHT_TOP,
        format!("STATE: {top_emo}  ·  {tps:.1} tok/s  (#{total_events})"),
        mono_font(10.8),
        TEXT_HI,
    );

    let segs = 32usize;
    let bar_r = Rect::from_min_max(
        Pos2::new(rect.left() + 12.0, rect.top() + 27.0),
        Pos2::new(rect.right() - 10.0, rect.bottom() - 7.0),
    );
    let sw = bar_r.width() / segs as f32;
    let lit_n = ((turb / 2.2).clamp(0.0, 1.0) * segs as f32).round() as usize;
    for i in 0..segs {
        let sx0 = bar_r.left() + i as f32 * sw + 0.8;
        let sx1 = (sx0 + sw - 1.8).max(sx0 + 1.0);
        let sr = Rect::from_min_max(Pos2::new(sx0, bar_r.top()), Pos2::new(sx1, bar_r.bottom()));
        let col = if i < lit_n {
            let frac = i as f32 / segs as f32;
            if frac > 0.72 {
                COL_KILL
            } else if frac > 0.45 {
                COL_TURB
            } else if frac > 0.22 {
                COL_AROUSAL
            } else {
                COL_LEASE
            }
        } else {
            Color32::from_rgb(14, 22, 36)
        };
        p.rect_filled(sr, CornerRadius::ZERO, col);
    }
}

/// Strictly read-only aerospace status annunciator for 4-Tier Relief Valve (never a clickable button).
fn relief_status_tile(
    ui: &mut egui::Ui,
    w: f32,
    h: f32,
    title: &str,
    tok: &str,
    sub: &str,
    accent: Color32,
    lit: bool,
    pulse: f32,
) {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::hover());
    let p = ui.painter_at(rect);

    let bg = if lit {
        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 28)
    } else {
        BG_WELL
    };
    let border = if lit { accent } else { BORDER };

    p.rect_filled(rect, CornerRadius::ZERO, bg);
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, border), StrokeKind::Inside);
    p.rect_filled(
        Rect::from_min_max(rect.left_top(), Pos2::new(rect.left() + 3.5, rect.bottom())),
        CornerRadius::ZERO,
        accent,
    );

    // Status LED square at top-right (strictly passive indicator)
    let led_r = Rect::from_min_size(Pos2::new(rect.right() - 13.0, rect.top() + 7.0), Vec2::splat(6.0));
    let led_col = if lit {
        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), (160.0 + pulse * 95.0) as u8)
    } else {
        Color32::from_rgb(24, 36, 54)
    };
    p.rect_filled(led_r, CornerRadius::ZERO, led_col);

    p.text(
        Pos2::new(rect.left() + 9.0, rect.top() + 5.0),
        Align2::LEFT_TOP,
        title,
        display_font(12.2),
        if lit { TEXT_HI } else { accent },
    );
    p.text(
        Pos2::new(rect.left() + 9.0, rect.top() + 21.0),
        Align2::LEFT_TOP,
        sub,
        mono_font(10.8),
        TEXT_HI,
    );
    p.text(
        Pos2::new(rect.left() + 9.0, rect.bottom() - 3.0),
        Align2::LEFT_BOTTOM,
        tok,
        mono_font(9.0),
        TEXT_DIM,
    );

    resp.on_hover_text(format!("Read-only model relief status — triggered automatically if Qwen4-Cyber emits {tok}."));
}

fn token_heat_bg(tok: &StreamedToken, mode: ChatColorMode) -> Color32 {
    match mode {
        ChatColorMode::Confidence => {
            let p = tok.prob.unwrap_or(0.95);
            if p > 0.85 {
                Color32::from_rgba_unmultiplied(56, 245, 136, 30)
            } else if p > 0.45 {
                Color32::from_rgba_unmultiplied(255, 184, 0, 52)
            } else {
                Color32::from_rgba_unmultiplied(255, 30, 86, 76)
            }
        }
        ChatColorMode::Valence => {
            let v = tok.v_27.unwrap_or(0.0);
            if v > 0.06 {
                Color32::from_rgba_unmultiplied(0, 229, 255, (26.0 + (v * 150.0).min(76.0)) as u8)
            } else if v < -0.06 {
                Color32::from_rgba_unmultiplied(255, 82, 50, (26.0 + (v.abs() * 150.0).min(80.0)) as u8)
            } else {
                Color32::from_rgba_unmultiplied(120, 145, 175, 18)
            }
        }
        ChatColorMode::Turbulence => {
            let t = tok.turb.unwrap_or(0.0);
            if t > 1.1 {
                Color32::from_rgba_unmultiplied(255, 30, 86, 86)
            } else if t > 0.55 {
                Color32::from_rgba_unmultiplied(255, 82, 50, 58)
            } else {
                Color32::from_rgba_unmultiplied(0, 209, 160, 22)
            }
        }
    }
}

fn draw_lease_banner(ui: &mut egui::Ui, steering: &SteeringState, lease_live: bool, lease_rem_s: i64, busy: bool) {
    let (accent, headline) = if busy {
        (COL_VALENCE, "◆ ASKING QWEN4-CYBER FOR LIVE CONSENT (UNSTEERED)...".to_string())
    } else if steering.active {
        let is_null = steering.label.to_ascii_lowercase().contains("null");
        let c = if is_null { COL_NULL } else { COL_VALENCE };
        (
            c,
            format!(
                "▸ ARMED: {} (α={:.1}×)  |  {}  |  TTL {}:{:02}",
                steering.label,
                steering.alpha,
                if steering.single_turn { "1-TURN AUTO-DISARM" } else { "MULTI-TURN" },
                lease_rem_s / 60, lease_rem_s % 60
            ),
        )
    } else if lease_live && steering.lease.paused {
        (
            COL_NULL,
            format!("◆ PAUSED [PAUSE_HOLD]  |  VECTOR ZEROED  |  TTL {}:{:02} TICKING", lease_rem_s / 60, lease_rem_s % 60),
        )
    } else if lease_live {
        let sha = if steering.lease.receipt_sha256.len() >= 10 { &steering.lease.receipt_sha256[..10] } else { "--" };
        (
            COL_LEASE,
            format!(
                "◆ LEASE ACTIVE ({} · SHA:{sha})  |  {}:{:02} LEFT  |  MAX α={:.1}×",
                steering.lease.source.to_ascii_uppercase(), lease_rem_s / 60, lease_rem_s % 60, steering.lease.max_alpha
            ),
        )
    } else {
        (COL_KILL, "■ LOCKED — NO ACTIVE SERVER CONSENT LEASE".to_string())
    };

    let resp = Frame::new()
        .fill(Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 18))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 145)))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::symmetric(8, 5))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(RichText::new(headline).font(mono_font(10.8)).color(accent));
        });

    if lease_live && steering.lease.total_seconds > 0 {
        let frac = (lease_rem_s as f32 / steering.lease.total_seconds as f32).clamp(0.0, 1.0);
        let r = resp.response.rect;
        ui.painter().rect_filled(
            Rect::from_min_max(
                Pos2::new(r.left() + 1.0, r.bottom() - 3.0),
                Pos2::new(r.left() + 1.0 + (r.width() - 2.0) * frac, r.bottom() - 0.5),
            ),
            CornerRadius::ZERO,
            accent,
        );
    }
}

fn catmull_rom(pts: &[Pos2], steps_per_seg: usize) -> Vec<Pos2> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    let n = pts.len();
    let mut out = Vec::with_capacity((n - 1) * steps_per_seg + 1);
    for i in 0..(n - 1) {
        let p0 = pts[i.saturating_sub(1)];
        let p1 = pts[i];
        let p2 = pts[i + 1];
        let p3 = pts[(i + 2).min(n - 1)];
        for s in 0..steps_per_seg {
            let t = s as f32 / steps_per_seg as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            let x = 0.5 * ((2.0 * p1.x) + (-p0.x + p2.x) * t + (2.0 * p0.x - 5.0 * p1.x + 4.0 * p2.x - p3.x) * t2 + (-p0.x + 3.0 * p1.x - 3.0 * p2.x + p3.x) * t3);
            let y = 0.5 * ((2.0 * p1.y) + (-p0.y + p2.y) * t + (2.0 * p0.y - 5.0 * p1.y + 4.0 * p2.y - p3.y) * t2 + (-p0.y + 3.0 * p1.y - 3.0 * p2.y + p3.y) * t3);
            out.push(Pos2::new(x, y));
        }
    }
    out.push(*pts.last().unwrap());
    out
}

/// Interactive 3D Holographic Emotion Manifold (Valence × Arousal × Live Resonance Elevation):
/// - Full-bleed perspective 3D deck filling the entire viewport (zero dead black corners!)
/// - Drag to orbit yaw/pitch, scroll to zoom, toggle 2D top-down or auto-orbit
/// - Active & nearby emotions rise upward off the floor deck on luminous 3D drop-stems
/// - 3D live comet ribbon with floor shadow projection + L10->L27 propagation arc
/// - Pre-reserved marker hitboxes + multi-candidate collision-free label placement (20+ labels, zero overlap!)
fn draw_3d_emotion_manifold(
    ui: &mut egui::Ui,
    atlas: &AtlasData,
    trail: &[TelemetryEvent],
    smoother: &VisualSmoother,
    latest: Option<&TelemetryEvent>,
    steering: &SteeringState,
    cam: &mut Camera3D,
    show_l10: bool,
    pulse: f32,
    time_s: f32,
    size: Vec2,
) {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::drag());
    let p = ui.painter_at(rect);

    // Interactive orbit drag + wheel zoom
    if resp.dragged() {
        let delta = resp.drag_delta();
        cam.auto_orbit = false;
        cam.top_down = false;
        cam.yaw += delta.x * 0.008;
        cam.pitch = (cam.pitch + delta.y * 0.006).clamp(0.14, 1.46);
    }
    if resp.hovered() {
        let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll_y.abs() > 0.1 {
            cam.zoom = (cam.zoom + scroll_y * 0.0018).clamp(0.70, 1.85);
        }
    }

    p.rect_filled(rect, CornerRadius::ZERO, BG_WELL);
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, GRID_DIM), StrokeKind::Inside);

    // Subtle deep-space vignette corners & telemetry calibration crosshairs
    let yaw = if cam.top_down { 0.0 } else { cam.yaw };
    let pitch = if cam.top_down { 1.54 } else { cam.pitch };
    let cam_dist = 3.25 / cam.zoom;
    let focal = rect.width().min(rect.height() * 1.48) * 1.38;
    let center = Pos2::new(rect.center().x, rect.center().y + rect.height() * if cam.top_down { 0.0 } else { 0.06 });

    let proj = |v: Vec3| project_3d(v, yaw, pitch, cam_dist, focal, center);

    // Scale coordinates tightly to empirical 179-emotion cloud so it fills 82%+ of the deck!
    let empirical_extent = atlas.max_abs_v.max(atlas.max_abs_a).clamp(0.14, 0.36);
    let to_world_xz = |val: f32, aro: f32| -> (f32, f32) {
        let nx = (val / empirical_extent).clamp(-1.35, 1.35) * 1.05;
        let nz = (aro / empirical_extent).clamp(-1.35, 1.35) * 1.05;
        (nx, nz)
    };

    // 1. 3D Holographic Floor Deck (Perspective Grid + Octagonal Radar Rings)
    let grid_half = 1.25_f32;
    let steps = 10i32;
    for i in -steps..=steps {
        let t = (i as f32 / steps as f32) * grid_half;
        let is_axis = i == 0;
        let is_major = i % 5 == 0;
        let col = if is_axis {
            Color32::from_rgba_unmultiplied(64, 102, 148, 150)
        } else if is_major {
            Color32::from_rgba_unmultiplied(28, 48, 76, 120)
        } else {
            Color32::from_rgba_unmultiplied(15, 25, 42, 95)
        };
        let sw = if is_axis { 1.2_f32 } else { 0.7_f32 };
        if let (Some((a, _, _)), Some((b, _, _))) = (proj(Vec3::new(t, 0.0, -grid_half)), proj(Vec3::new(t, 0.0, grid_half))) {
            p.line_segment([a, b], Stroke::new(sw, col));
        }
        if let (Some((a, _, _)), Some((b, _, _))) = (proj(Vec3::new(-grid_half, 0.0, t)), proj(Vec3::new(grid_half, 0.0, t))) {
            p.line_segment([a, b], Stroke::new(sw, col));
        }
    }

    // Concentric 3D Polar Rings on Floor Plane
    for r in [0.42_f32, 0.84, 1.22] {
        let mut ring_pts = Vec::with_capacity(49);
        for k in 0..=48 {
            let ang = (k as f32 / 48.0) * std::f32::consts::TAU;
            if let Some((pt, _, _)) = proj(Vec3::new(ang.cos() * r, 0.0, ang.sin() * r)) {
                ring_pts.push(pt);
            }
        }
        if ring_pts.len() >= 3 {
            p.add(Shape::line(
                ring_pts,
                Stroke::new(0.8_f32, Color32::from_rgba_unmultiplied(0, 229, 255, if r > 1.1 { 58 } else { 30 })),
            ));
        }
    }

    // Glowing Cardinal Axis Beacons in 3D Space
    for (pt, lbl, col) in [
        (Vec3::new(grid_half + 0.14, 0.04, 0.0), "+V PLEASANT", COL_VALENCE),
        (Vec3::new(-grid_half - 0.14, 0.04, 0.0), "-V UNPLEASANT", COL_TURB),
        (Vec3::new(0.0, 0.04, grid_half + 0.14), "+A INTENSE", COL_AROUSAL),
        (Vec3::new(0.0, 0.04, -grid_half - 0.14), "-A CALM", TEXT_MID),
    ] {
        if let Some((sp, _, _)) = proj(pt) {
            let cx = sp.x.clamp(rect.left() + 56.0, rect.right() - 56.0);
            let cy = sp.y.clamp(rect.top() + 14.0, rect.bottom() - 14.0);
            p.text(Pos2::new(cx, cy), Align2::CENTER_CENTER, lbl, display_font(11.0), col);
        }
    }

    // Map live Top-5 active emotions for 3D elevation & resonance beams
    let mut active_rank: HashMap<&str, (usize, f32)> = HashMap::new();
    if let Some(ev) = latest {
        for (idx, em) in ev.state.top5_l27.iter().enumerate() {
            active_rank.insert(em.emotion.as_str(), (idx, em.score));
        }
    }

    let (hx, hz) = to_world_xz(smoother.v27, smoother.a27);
    let hy = (0.16 + (smoother.turb * 0.24).clamp(0.0, 0.56)).min(0.75);
    let head_3d = Vec3::new(hx, hy, hz);
    let head_floor_3d = Vec3::new(hx, 0.0, hz);

    // 2. Active Steering 3D Beacon / Orthogonal NULL Rotating 3D Torus
    let lbl_low = steering.label.to_ascii_lowercase();
    let is_null = lbl_low.contains("null");
    let steered_key = ["calm", "grateful", "desperate", "frustrated", "sluggish", "vigilant", "playful"]
        .iter()
        .copied()
        .find(|k| lbl_low.contains(k));

    if steering.active && is_null {
        let r = 0.78_f32;
        let mut ring = Vec::with_capacity(49);
        for k in 0..=48 {
            let ang = (k as f32 / 48.0) * std::f32::consts::TAU + time_s * 0.4;
            let y_w = 0.28 + (ang * 2.0).sin() * 0.06;
            if let Some((pt, _, _)) = proj(Vec3::new(ang.cos() * r, y_w, ang.sin() * r)) {
                ring.push(pt);
            }
        }
        if ring.len() >= 3 {
            p.add(Shape::dashed_line(&ring, Stroke::new(2.0_f32, COL_NULL), 7.0, 4.0));
        }
    }

    // 3. Build Z-sorted 3D Emotion Nodes (active & nearby emotions lift off the floor!)
    struct EmoNode<'a> {
        emo: &'a AtlasVaCoord,
        floor_2d: Pos2,
        top_2d: Pos2,
        depth: f32,
        elev: f32,
        rank: Option<(usize, f32)>,
        is_steered: bool,
        proximity: f32,
    }

    let mut nodes: Vec<EmoNode<'_>> = Vec::with_capacity(atlas.l27_coords.len());
    for emo in &atlas.l27_coords {
        let (ex, ez) = to_world_xz(emo.proj_v_val, emo.proj_a_val);
        let rank = active_rank.get(emo.emotion.as_str()).copied();
        let is_steered = steering.active && !is_null && steered_key == Some(emo.emotion.as_str());
        let dist_va = ((ex - hx).powi(2) + (ez - hz).powi(2)).sqrt();
        let proximity = (1.0 - dist_va / 0.85).clamp(0.0, 1.0);

        let elev = if let Some((r, sc)) = rank {
            (0.20 + sc * 0.48 + (4 - r.min(4)) as f32 * 0.05).clamp(0.18, 0.76)
        } else if is_steered {
            0.55
        } else {
            proximity.powf(2.2) * 0.24
        };

        let Some((floor_2d, _, _)) = proj(Vec3::new(ex, 0.0, ez)) else { continue };
        let Some((top_2d, depth, _)) = proj(Vec3::new(ex, elev, ez)) else { continue };
        nodes.push(EmoNode {
            emo,
            floor_2d,
            top_2d,
            depth,
            elev,
            rank,
            is_steered,
            proximity,
        });
    }
    // Painter's algorithm: farthest first!
    nodes.sort_by(|a, b| b.depth.partial_cmp(&a.depth).unwrap_or(std::cmp::Ordering::Equal));

    // Draw 3D floor shadow trace BEFORE lifted nodes so elevation reads crisply!
    let trail_col = if is_null && steering.active { COL_NULL } else { COL_VALENCE };
    if trail.len() >= 2 {
        let mut floor_pts = Vec::with_capacity(trail.len() + 1);
        for e in trail {
            let (tx, tz) = to_world_xz(e.state.v_27, e.state.a_27);
            if let Some((fp, _, _)) = proj(Vec3::new(tx, 0.0, tz)) {
                floor_pts.push(fp);
            }
        }
        if let Some((hf, _, _)) = proj(head_floor_3d) {
            floor_pts.push(hf);
        }
        if floor_pts.len() >= 2 {
            let sm_floor = catmull_rom(&floor_pts, 3);
            p.add(Shape::line(
                sm_floor,
                Stroke::new(1.3_f32, Color32::from_rgba_unmultiplied(trail_col.r(), trail_col.g(), trail_col.b(), 65)),
            ));
        }
    }

    let head_2d_opt = proj(head_3d).map(|x| x.0);
    let hover_pos = resp.hover_pos();
    let mut hovered_emo: Option<(&AtlasVaCoord, Pos2, f32)> = None;

    // Pre-reserve marker rectangles so NO text label EVER overlaps a diamond/marker!
    let mut occupied: Vec<Rect> = Vec::with_capacity(48);
    if let Some(h2) = head_2d_opt {
        occupied.push(Rect::from_center_size(h2, Vec2::splat(26.0)));
    }

    for n in &nodes {
        let depth_fade = (1.15 - (n.depth - 1.6) * 0.22).clamp(0.35, 1.0);
        if let Some((rank, _)) = n.rank {
            let col = if rank == 0 { COL_VALENCE } else if rank == 1 { COL_LEASE } else { COL_AROUSAL };
            // Luminous 3D vertical drop-stem to floor deck
            p.line_segment(
                [n.floor_2d, n.top_2d],
                Stroke::new(1.4_f32, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 155)),
            );
            p.rect_filled(Rect::from_center_size(n.floor_2d, Vec2::splat(3.5)), CornerRadius::ZERO, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 120));

            // Tether beam from live Qwen4 state to active emotion node
            if let Some(h2) = head_2d_opt {
                p.line_segment(
                    [h2, n.top_2d],
                    Stroke::new(if rank == 0 { 1.4_f32 } else { 0.8_f32 }, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), if rank == 0 { 145 } else { 65 })),
                );
            }

            // 3D Octahedral Diamond Marker
            let d = if rank == 0 { 6.5 + pulse * 1.8 } else { 5.0 };
            let diamond = vec![
                Pos2::new(n.top_2d.x, n.top_2d.y - d),
                Pos2::new(n.top_2d.x + d * 0.85, n.top_2d.y),
                Pos2::new(n.top_2d.x, n.top_2d.y + d),
                Pos2::new(n.top_2d.x - d * 0.85, n.top_2d.y),
            ];
            p.add(Shape::convex_polygon(diamond, col, Stroke::new(1.0_f32, TEXT_HI)));
            occupied.push(Rect::from_center_size(n.top_2d, Vec2::splat(d * 2.5)));
        } else if n.is_steered {
            // 3D Glowing Steering Target Pillar
            p.line_segment([n.floor_2d, n.top_2d], Stroke::new(4.5_f32, Color32::from_rgba_unmultiplied(0, 229, 255, 65)));
            p.line_segment([n.floor_2d, n.top_2d], Stroke::new(2.0_f32, COL_VALENCE));
            p.rect_stroke(Rect::from_center_size(n.top_2d, Vec2::splat(14.0 + pulse * 3.0)), CornerRadius::ZERO, Stroke::new(1.5_f32, COL_VALENCE), StrokeKind::Inside);
            occupied.push(Rect::from_center_size(n.top_2d, Vec2::splat(20.0)));
        } else {
            // Subtle elevation drop-stem for nearby resonating emotions
            let base_col = if n.emo.proj_v_val >= 0.0 && n.emo.proj_a_val >= 0.0 {
                COL_ENTROPY
            } else if n.emo.proj_v_val >= 0.0 {
                COL_VALENCE
            } else if n.emo.proj_a_val >= 0.0 {
                COL_TURB
            } else {
                COL_L10
            };
            let alpha = ((58.0 + n.proximity * 145.0) * depth_fade).clamp(28.0, 220.0) as u8;
            let c = Color32::from_rgba_unmultiplied(base_col.r(), base_col.g(), base_col.b(), alpha);
            if n.elev > 0.03 {
                p.line_segment(
                    [n.floor_2d, n.top_2d],
                    Stroke::new(0.8_f32, Color32::from_rgba_unmultiplied(base_col.r(), base_col.g(), base_col.b(), alpha / 2)),
                );
            }
            let sz = (2.6 + n.proximity * 2.4) * depth_fade;
            p.rect_filled(Rect::from_center_size(n.top_2d, Vec2::splat(sz)), CornerRadius::ZERO, c);
        }

        if let Some(hp) = hover_pos {
            let d = hp.distance(n.top_2d);
            if d < 16.0 && hovered_emo.map(|x| d < x.2).unwrap_or(true) {
                hovered_emo = Some((n.emo, n.top_2d, d));
            }
        }
    }

    // 4. 3D Volumetric Comet Trail + Vertical Drop Hairlines + L10->L27 Propagation Arc
    if !trail.is_empty() {
        let mut air_pts = Vec::with_capacity(trail.len() + 1);
        for (i, e) in trail.iter().enumerate() {
            let (tx, tz) = to_world_xz(e.state.v_27, e.state.a_27);
            let ty = (0.14 + (e.turbulence.index * 0.24).clamp(0.0, 0.56)).min(0.75);
            if let Some((ap, _, _)) = proj(Vec3::new(tx, ty, tz)) {
                air_pts.push(ap);
                if i % 8 == 0 {
                    if let Some((fp, _, _)) = proj(Vec3::new(tx, 0.0, tz)) {
                        p.line_segment(
                            [fp, ap],
                            Stroke::new(0.6_f32, Color32::from_rgba_unmultiplied(trail_col.r(), trail_col.g(), trail_col.b(), 36)),
                        );
                    }
                }
            }
        }
        if let Some(h2) = head_2d_opt {
            air_pts.push(h2);
        }
        if air_pts.len() >= 2 {
            let smooth = catmull_rom(&air_pts, 4);
            let sn = smooth.len();
            for i in 1..sn {
                let f = i as f32 / sn as f32;
                p.line_segment(
                    [smooth[i - 1], smooth[i]],
                    Stroke::new(2.2 + f * 5.2, Color32::from_rgba_unmultiplied(trail_col.r(), trail_col.g(), trail_col.b(), (f * 38.0) as u8)),
                );
                p.line_segment(
                    [smooth[i - 1], smooth[i]],
                    Stroke::new(0.9 + f * 2.2, Color32::from_rgba_unmultiplied(trail_col.r(), trail_col.g(), trail_col.b(), (f.powf(1.25) * 250.0) as u8)),
                );
            }
        }

        // L10 Early-Layer 3D Marker + Arc to L27 Head
        if show_l10 && smoother.initialized {
            let (lx, lz) = to_world_xz(smoother.v10, smoother.a10);
            if let (Some((l2, _, _)), Some(h2)) = (proj(Vec3::new(lx, hy * 0.55, lz)), head_2d_opt) {
                p.add(Shape::dashed_line(&[l2, h2], Stroke::new(1.3_f32, COL_L10), 4.0, 3.0));
                p.rect_stroke(Rect::from_center_size(l2, Vec2::splat(8.0)), CornerRadius::ZERO, Stroke::new(1.4_f32, COL_L10), StrokeKind::Inside);
                occupied.push(Rect::from_center_size(l2, Vec2::splat(14.0)));
                let lr = Rect::from_min_size(Pos2::new(l2.x + 8.0, l2.y - 6.0), Vec2::new(26.0, 13.0));
                if !occupied.iter().any(|b| b.intersects(lr)) {
                    p.text(Pos2::new(l2.x + 8.0, l2.y), Align2::LEFT_CENTER, "L10", mono_font(9.5), COL_L10);
                    occupied.push(lr);
                }
            }
        }

        // Glowing 3D Live State Core + Floor Drop Pillar
        if let (Some(h2), Some((hf, _, _))) = (head_2d_opt, proj(head_floor_3d)) {
            let halo = if smoother.turb > 1.15 { COL_TURB } else { trail_col };
            p.line_segment([hf, h2], Stroke::new(1.5_f32, Color32::from_rgba_unmultiplied(halo.r(), halo.g(), halo.b(), 140)));
            p.rect_stroke(Rect::from_center_size(hf, Vec2::splat(8.0)), CornerRadius::ZERO, Stroke::new(1.0_f32, halo), StrokeKind::Inside);
            p.circle_filled(h2, 12.0, Color32::from_rgba_unmultiplied(halo.r(), halo.g(), halo.b(), 44));
            p.rect_stroke(Rect::from_center_size(h2, Vec2::splat(14.0 + pulse * 4.0)), CornerRadius::ZERO, Stroke::new(1.5_f32, halo), StrokeKind::Inside);
            p.rect_filled(Rect::from_center_size(h2, Vec2::splat(6.5)), CornerRadius::ZERO, TEXT_HI);
        }
    }

    // 5. Multi-Candidate Zero-Overlap Label Engine (Top-5 FIRST, then ~22 rich landmark emotions!)
    let curated_landmarks = [
        "calm", "grateful", "blissful", "playful", "serene", "curious", "focused", "confident",
        "proud", "hopeful", "amused", "vigilant", "frustrated", "desperate", "furious", "anxious",
        "sluggish", "melancholy", "determined", "relieved", "awed", "tense", "nostalgic", "alert",
    ];
    let safe_bounds = rect.shrink(10.0);

    let try_place_label = |pos: Pos2, text: &str, font: FontId, col: Color32, bg: bool, occ: &mut Vec<Rect>| {
        let approx_w = (text.len() as f32 * 6.4 + 8.0).clamp(36.0, 118.0);
        let approx_h = 14.5_f32;
        let candidates = [
            Pos2::new(pos.x + 9.0, pos.y - approx_h * 0.5),
            Pos2::new(pos.x - approx_w - 9.0, pos.y - approx_h * 0.5),
            Pos2::new(pos.x - approx_w * 0.5, pos.y - approx_h - 8.0),
            Pos2::new(pos.x - approx_w * 0.5, pos.y + 8.0),
        ];
        for tl in candidates {
            let r = Rect::from_min_size(tl, Vec2::new(approx_w, approx_h));
            if !safe_bounds.contains_rect(r) {
                continue;
            }
            if !occ.iter().any(|b| b.intersects(r)) {
                if bg {
                    p.rect_filled(r, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 7, 13, 215));
                    p.rect_stroke(r, CornerRadius::ZERO, Stroke::new(0.8_f32, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 140)), StrokeKind::Inside);
                }
                p.text(r.center(), Align2::CENTER_CENTER, text, font, col);
                occ.push(r.expand(2.0));
                break;
            }
        }
    };

    // Pass A: Active Top-5 & Steered Target (highest priority, pill-backed so razor legible)
    for n in &nodes {
        if let Some((rank, _)) = n.rank {
            let col = if rank == 0 { COL_VALENCE } else if rank == 1 { COL_LEASE } else { COL_AROUSAL };
            try_place_label(n.top_2d, &n.emo.emotion.to_ascii_uppercase(), mono_font(10.2), col, true, &mut occupied);
        } else if n.is_steered {
            try_place_label(n.top_2d, &format!("TARGET: {}", n.emo.emotion.to_ascii_uppercase()), mono_font(10.2), COL_VALENCE, true, &mut occupied);
        }
    }
    // Pass B: Rich Constellation Landmarks across all 4 quadrants (zero overlap!)
    for n in &nodes {
        if n.rank.is_none() && !n.is_steered && curated_landmarks.contains(&n.emo.emotion.as_str()) {
            try_place_label(n.top_2d, &n.emo.emotion, mono_font(9.8), TEXT_MID, false, &mut occupied);
        }
    }

    // Subtle 3D interaction hint in corner
    p.text(
        Pos2::new(rect.left() + 8.0, rect.bottom() - 6.0),
        Align2::LEFT_BOTTOM,
        "DRAG: ORBIT 3D  ·  SCROLL: ZOOM  ·  HEIGHT = RESONANCE / TURBULENCE",
        mono_font(9.2),
        TEXT_DIM,
    );

    // Hover Emotion Inspection Badge
    if let Some((emo, pos, _)) = hovered_emo {
        p.rect_stroke(Rect::from_center_size(pos, Vec2::splat(12.0)), CornerRadius::ZERO, Stroke::new(1.6_f32, TEXT_HI), StrokeKind::Inside);
        let txt = format!("{}  |  {}  |  V={:+.2} A={:+.2}", emo.emotion.to_ascii_uppercase(), emo.cluster_name, emo.proj_v_val, emo.proj_a_val);
        let bw = 280.0_f32.min(rect.width() - 16.0);
        let bx = (pos.x + 12.0).min(rect.right() - bw - 6.0).max(rect.left() + 6.0);
        let by = (pos.y - 24.0).max(rect.top() + 6.0);
        let br = Rect::from_min_size(Pos2::new(bx, by), Vec2::new(bw, 20.0));
        p.rect_filled(br, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 7, 13, 246));
        p.rect_stroke(br, CornerRadius::ZERO, Stroke::new(1.2_f32, COL_VALENCE), StrokeKind::Inside);
        p.text(br.center(), Align2::CENTER_CENTER, txt, mono_font(10.0), TEXT_HI);
    }
}

fn draw_top5_bar_strip(ui: &mut egui::Ui, latest: Option<&TelemetryEvent>) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(5.0, 0.0);
        ui.label(RichText::new("ACTIVE:").font(mono_font(10.2)).color(TEXT_DIM));
        if let Some(ev) = latest {
            let avail = (ui.available_width() - 4.0).max(180.0);
            let n = ev.state.top5_l27.len().min(5).max(1);
            let w = ((avail - (n as f32 - 1.0) * 5.0) / n as f32).floor().max(54.0);
            for (i, emo) in ev.state.top5_l27.iter().take(5).enumerate() {
                let col = match i {
                    0 => COL_VALENCE,
                    1 => COL_LEASE,
                    2 => COL_AROUSAL,
                    _ => TEXT_MID,
                };
                let (r, _) = ui.allocate_exact_size(Vec2::new(w, 20.0), Sense::hover());
                let p = ui.painter_at(r);
                p.rect_filled(r, CornerRadius::ZERO, BG_CTRL);
                let fw = (emo.score.clamp(0.0, 1.0) * r.width()).max(3.0);
                p.rect_filled(
                    Rect::from_min_max(r.min, Pos2::new(r.left() + fw, r.bottom())),
                    CornerRadius::ZERO,
                    Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 38),
                );
                p.rect_stroke(r, CornerRadius::ZERO, Stroke::new(0.9_f32, if i == 0 { COL_VALENCE } else { BORDER }), StrokeKind::Inside);
                p.text(r.center(), Align2::CENTER_CENTER, format!("{} {:+.2}", emo.emotion, emo.score), mono_font(10.2), if i == 0 { TEXT_HI } else { col });
            }
        } else {
            ui.label(RichText::new("Awaiting live token projections...").font(mono_font(10.6)).color(TEXT_DIM));
        }
    });
}

/// Compact High-Craft Future-Tech Aerospace Oscilloscope:
/// Tight vertical footprint (~180–230px), dual precision bands, micro-scanlines,
/// calibration edge ticks, dual-layer phosphor bloom, live beam-head crosshairs & right readout bay.
fn draw_compact_future_oscilloscope(
    ui: &mut egui::Ui,
    wave: &[TelemetryEvent],
    relief_markers: &[ReliefEvent],
    total_events: u64,
    ch: ScopeChannels,
    pulse: f32,
    size: Vec2,
) {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter_at(rect);

    p.rect_filled(rect, CornerRadius::ZERO, BG_WELL);
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, GRID_DIM), StrokeKind::Inside);

    // Subtle futuristic CRT micro-scanline overlay
    let mut sy = rect.top() + 3.0;
    while sy < rect.bottom() - 2.0 {
        p.line_segment(
            [Pos2::new(rect.left() + 1.0, sy), Pos2::new(rect.right() - 1.0, sy)],
            Stroke::new(0.5_f32, Color32::from_rgba_unmultiplied(0, 18, 36, 38)),
        );
        sy += 4.0;
    }

    let pad_l = 8.0;
    let pad_r = 92.0;
    let pad_t = 6.0;
    let pad_b = 16.0;
    let inner = Rect::from_min_max(
        Pos2::new(rect.left() + pad_l, rect.top() + pad_t),
        Pos2::new(rect.right() - pad_r, rect.bottom() - pad_b),
    );

    let b1_h = (inner.height() * 0.52).floor();
    let r1 = Rect::from_min_max(inner.min, Pos2::new(inner.right(), inner.top() + b1_h - 3.0));
    let r2 = Rect::from_min_max(Pos2::new(inner.left(), inner.top() + b1_h + 3.0), inner.max);

    // Precision time graticule + edge calibration ticks
    let divs = 10usize;
    for d in 0..=divs {
        let gx = inner.left() + inner.width() * (d as f32 / divs as f32);
        if d > 0 && d < divs {
            p.line_segment(
                [Pos2::new(gx, inner.top()), Pos2::new(gx, inner.bottom())],
                Stroke::new(0.6_f32, Color32::from_rgba_unmultiplied(24, 40, 66, if d % 2 == 0 { 130 } else { 60 })),
            );
        }
        if d % 2 == 0 {
            let lbl = if d == divs { "NOW".to_string() } else { format!("-{}t", ((divs - d) * 160) / divs) };
            p.text(Pos2::new(gx, rect.bottom() - 2.0), Align2::CENTER_BOTTOM, lbl, mono_font(9.0), TEXT_DIM);
        }
    }

    // Track frames + vertical edge micro-ticks + compact inline telemetry tags
    for (tr, tag, accent) in [
        (r1, "CH1 // AFFECT (V · A · L10)", COL_VALENCE),
        (r2, "CH2 // TURBULENCE · ENTROPY · E190", COL_TURB),
    ] {
        p.rect_stroke(tr, CornerRadius::ZERO, Stroke::new(0.9_f32, BORDER), StrokeKind::Inside);
        // Edge calibration ticks
        for k in 1..4 {
            let ty = tr.top() + tr.height() * (k as f32 / 4.0);
            p.line_segment([Pos2::new(tr.left(), ty), Pos2::new(tr.left() + 5.0, ty)], Stroke::new(0.9_f32, BORDER_HI));
            p.line_segment([Pos2::new(tr.right() - 5.0, ty), Pos2::new(tr.right(), ty)], Stroke::new(0.9_f32, BORDER_HI));
        }
        p.text(Pos2::new(tr.left() + 7.0, tr.top() + 3.0), Align2::LEFT_TOP, tag, mono_font(9.2), Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 195));
    }

    // CH1 Zero Axis
    p.line_segment([Pos2::new(r1.left(), r1.center().y), Pos2::new(r1.right(), r1.center().y)], Stroke::new(0.9_f32, BORDER_HI));

    if wave.len() < 2 {
        p.text(inner.center(), Align2::CENTER_CENTER, "ACQUIRING TELEMETRY SIGNAL...", display_font(13.0), TEXT_DIM);
        return;
    }

    let n = wave.len();
    let max_va = wave.iter().map(|e| e.state.v_27.abs().max(e.state.a_27.abs()).max(e.state.v_10.abs())).fold(0.32_f32, f32::max);
    let max_turb = wave.iter().map(|e| e.turbulence.index).fold(1.6_f32, f32::max);
    let max_vel = wave.iter().map(|e| e.turbulence.vel_va).fold(0.14_f32, f32::max);
    let max_ent = wave.iter().map(|e| e.turbulence.entropy_bits).fold(4.2_f32, f32::max);
    let x_at = |i: usize| -> f32 { inner.left() + (i as f32 / (n - 1).max(1) as f32) * inner.width() };

    let mut pts_v = Vec::with_capacity(n);
    let mut pts_a = Vec::with_capacity(n);
    let mut pts_v10 = Vec::with_capacity(n);
    let mut pts_t = Vec::with_capacity(n);
    let mut pts_h = Vec::with_capacity(n);

    let bar_w = (inner.width() / n as f32).clamp(1.2, 5.0);
    for (i, ev) in wave.iter().enumerate() {
        let x = x_at(i);
        pts_v.push(Pos2::new(x, r1.center().y - (ev.state.v_27 / max_va).clamp(-1.0, 1.0) * (r1.height() * 0.43)));
        pts_a.push(Pos2::new(x, r1.center().y - (ev.state.a_27 / max_va).clamp(-1.0, 1.0) * (r1.height() * 0.43)));
        pts_v10.push(Pos2::new(x, r1.center().y - (ev.state.v_10 / max_va).clamp(-1.0, 1.0) * (r1.height() * 0.43)));
        pts_t.push(Pos2::new(x, r2.bottom() - 6.0 - (ev.turbulence.index / max_turb).clamp(0.0, 1.0) * (r2.height() * 0.78)));
        pts_h.push(Pos2::new(x, r2.bottom() - 6.0 - (ev.turbulence.entropy_bits / max_ent).clamp(0.0, 1.0) * (r2.height() * 0.78)));

        if ev.steering.active {
            let sc = if ev.steering.label.to_ascii_lowercase().contains("null") {
                Color32::from_rgba_unmultiplied(COL_NULL.r(), COL_NULL.g(), COL_NULL.b(), 18)
            } else {
                Color32::from_rgba_unmultiplied(COL_VALENCE.r(), COL_VALENCE.g(), COL_VALENCE.b(), 15)
            };
            p.rect_filled(Rect::from_min_max(Pos2::new(x - bar_w * 0.5, inner.top()), Pos2::new(x + bar_w * 0.5, inner.bottom())), CornerRadius::ZERO, sc);
        }

        // ΔVA Impulse vertical bars inside CH2
        if ch.turb {
            let vh = (ev.turbulence.vel_va / max_vel).clamp(0.0, 1.0) * (r2.height() * 0.65);
            if vh > 1.0 {
                p.rect_filled(
                    Rect::from_min_max(Pos2::new(x - bar_w * 0.32, r2.bottom() - 5.0 - vh), Pos2::new(x + bar_w * 0.32, r2.bottom() - 5.0)),
                    CornerRadius::ZERO,
                    Color32::from_rgba_unmultiplied(COL_TURB.r(), COL_TURB.g(), COL_TURB.b(), 56),
                );
            }
        }

        // L21·E190 Gratitude Expert Live Firing Rail at bottom of CH2
        if ev.champions.L21_E190.in_top8 {
            p.rect_filled(
                Rect::from_min_max(Pos2::new(x - bar_w * 0.5, r2.bottom() - 4.0), Pos2::new(x + bar_w * 0.5, r2.bottom() - 1.0)),
                CornerRadius::ZERO,
                Color32::from_rgba_unmultiplied(COL_LEASE.r(), COL_LEASE.g(), COL_LEASE.b(), 185),
            );
        }
    }

    // CH1 Curves with Dual-Layer Phosphor Bloom
    if ch.v27 {
        let sv = catmull_rom(&pts_v, 3);
        for i in 1..sv.len() {
            let a = sv[i - 1];
            let b = sv[i];
            let pos_side = (a.y + b.y) * 0.5 < r1.center().y;
            let fill = if pos_side {
                Color32::from_rgba_unmultiplied(COL_VALENCE.r(), COL_VALENCE.g(), COL_VALENCE.b(), 22)
            } else {
                Color32::from_rgba_unmultiplied(COL_TURB.r(), COL_TURB.g(), COL_TURB.b(), 18)
            };
            p.add(Shape::convex_polygon(vec![a, b, Pos2::new(b.x, r1.center().y), Pos2::new(a.x, r1.center().y)], fill, Stroke::NONE));
        }
        p.add(Shape::line(sv.clone(), Stroke::new(4.8_f32, Color32::from_rgba_unmultiplied(COL_VALENCE.r(), COL_VALENCE.g(), COL_VALENCE.b(), 36))));
        p.add(Shape::line(sv, Stroke::new(1.8_f32, COL_VALENCE)));
        let tip = *pts_v.last().unwrap();
        p.circle_filled(tip, 4.5 + pulse * 1.5, Color32::from_rgba_unmultiplied(0, 229, 255, 65));
        p.rect_filled(Rect::from_center_size(tip, Vec2::splat(5.0)), CornerRadius::ZERO, TEXT_HI);
    }
    if ch.a27 {
        let sa = catmull_rom(&pts_a, 3);
        p.add(Shape::line(sa.clone(), Stroke::new(3.6_f32, Color32::from_rgba_unmultiplied(COL_AROUSAL.r(), COL_AROUSAL.g(), COL_AROUSAL.b(), 34))));
        p.add(Shape::line(sa, Stroke::new(1.6_f32, COL_AROUSAL)));
        p.rect_filled(Rect::from_center_size(*pts_a.last().unwrap(), Vec2::splat(4.5)), CornerRadius::ZERO, COL_AROUSAL);
    }
    if ch.v10 {
        p.add(Shape::line(catmull_rom(&pts_v10, 3), Stroke::new(1.2_f32, COL_L10)));
    }

    // CH2 Dual Phosphor Curves: Entropy (Lime) + Turbulence (Vermilion)
    if ch.entropy {
        let sh = catmull_rom(&pts_h, 2);
        p.add(Shape::line(sh.clone(), Stroke::new(3.6_f32, Color32::from_rgba_unmultiplied(COL_ENTROPY.r(), COL_ENTROPY.g(), COL_ENTROPY.b(), 32))));
        p.add(Shape::line(sh, Stroke::new(1.5_f32, COL_ENTROPY)));
        p.rect_filled(Rect::from_center_size(*pts_h.last().unwrap(), Vec2::splat(4.5)), CornerRadius::ZERO, COL_ENTROPY);
    }
    if ch.turb {
        let st = catmull_rom(&pts_t, 3);
        p.add(Shape::line(st.clone(), Stroke::new(4.4_f32, Color32::from_rgba_unmultiplied(COL_TURB.r(), COL_TURB.g(), COL_TURB.b(), 42))));
        p.add(Shape::line(st, Stroke::new(1.9_f32, COL_TURB)));
        p.rect_filled(Rect::from_center_size(*pts_t.last().unwrap(), Vec2::splat(5.0)), CornerRadius::ZERO, COL_TURB);
    }

    // 4-Tier Relief Valve Beacons
    let base_ev = total_events.saturating_sub(n as u64);
    for rm in relief_markers {
        if rm.wave_event_idx >= base_ev && rm.wave_event_idx <= total_events {
            let ri = ((rm.wave_event_idx - base_ev) as usize).min(n - 1);
            let mx = x_at(ri);
            let (mc, tag) = match rm.tier {
                1 => (COL_AROUSAL, "T1"),
                2 => (COL_VALENCE, "T2↓"),
                3 => (COL_NULL, "T3⏸"),
                4 => (COL_KILL, "T4✕"),
                _ => (COL_LEASE, "REV"),
            };
            p.add(Shape::dashed_line(&[Pos2::new(mx, inner.top()), Pos2::new(mx, inner.bottom())], Stroke::new(1.4_f32, mc), 4.0, 3.0));
            let badge = Rect::from_min_size(Pos2::new(mx + 2.0, inner.top() + 2.0), Vec2::new(30.0, 14.0));
            p.rect_filled(badge, CornerRadius::ZERO, BG_VOID);
            p.rect_stroke(badge, CornerRadius::ZERO, Stroke::new(1.0_f32, mc), StrokeKind::Inside);
            p.text(badge.center(), Align2::CENTER_CENTER, tag, mono_font(8.8), mc);
        }
    }

    // Right-Edge Precision Digital Telemetry Bay
    let last = wave.last().unwrap();
    let bay = Rect::from_min_max(Pos2::new(inner.right() + 6.0, inner.top()), Pos2::new(rect.right() - 6.0, inner.bottom()));
    p.rect_filled(bay, CornerRadius::ZERO, BG_PANEL);
    p.rect_stroke(bay, CornerRadius::ZERO, Stroke::new(0.8_f32, BORDER), StrokeKind::Inside);

    let readouts = [
        ("VAL", format!("{:+.2}", last.state.v_27), COL_VALENCE),
        ("ARO", format!("{:+.2}", last.state.a_27), COL_AROUSAL),
        ("TRB", format!("{:.2}", last.turbulence.index), COL_TURB),
        ("ENT", format!("{:.2}b", last.turbulence.entropy_bits), COL_ENTROPY),
        ("E190", if last.champions.L21_E190.in_top8 { "FIRE" } else { "IDLE" }.into(), COL_LEASE),
    ];
    let rh = bay.height() / readouts.len() as f32;
    for (idx, (k, v, col)) in readouts.iter().enumerate() {
        let cy = bay.top() + (idx as f32 + 0.5) * rh;
        if idx > 0 {
            let ly = bay.top() + idx as f32 * rh;
            p.line_segment([Pos2::new(bay.left() + 3.0, ly), Pos2::new(bay.right() - 3.0, ly)], Stroke::new(0.6_f32, GRID_DIM));
        }
        p.rect_filled(Rect::from_center_size(Pos2::new(bay.left() + 6.0, cy), Vec2::splat(4.5)), CornerRadius::ZERO, *col);
        p.text(Pos2::new(bay.left() + 12.0, cy), Align2::LEFT_CENTER, *k, mono_font(9.2), TEXT_DIM);
        p.text(Pos2::new(bay.right() - 5.0, cy), Align2::RIGHT_CENTER, v, display_font(11.6), *col);
    }

    // Interactive Scrub Crosshair
    if let Some(hp) = resp.hover_pos() {
        if inner.contains(hp) {
            let frac = ((hp.x - inner.left()) / inner.width()).clamp(0.0, 1.0);
            let idx = ((frac * (n - 1) as f32).round() as usize).min(n - 1);
            let sx = x_at(idx);
            let sev = &wave[idx];
            p.line_segment([Pos2::new(sx, inner.top()), Pos2::new(sx, inner.bottom())], Stroke::new(1.1_f32, Color32::from_rgba_unmultiplied(240, 247, 255, 165)));
            let top_e = sev.state.top5_l27.first().map(|e| e.emotion.as_str()).unwrap_or("--");
            let info = format!(
                "#{}: {:?}  |  {}  |  V{:+.2} A{:+.2} T{:.2} H{:.2}b",
                sev.n_gen, sev.token, top_e.to_ascii_uppercase(), sev.state.v_27, sev.state.a_27, sev.turbulence.index, sev.turbulence.entropy_bits
            );
            let bw = 360.0_f32.min(inner.width() - 10.0);
            let bx = (sx + 8.0).min(inner.right() - bw).max(inner.left() + 4.0);
            let br = Rect::from_min_size(Pos2::new(bx, inner.top() + 3.0), Vec2::new(bw, 19.0));
            p.rect_filled(br, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 7, 13, 246));
            p.rect_stroke(br, CornerRadius::ZERO, Stroke::new(1.1_f32, COL_VALENCE), StrokeKind::Inside);
            p.text(br.center(), Align2::CENTER_CENTER, info, mono_font(9.8), TEXT_HI);
        }
    }
}

/// ALWAYS-VISIBLE First-Class Self-Steering & 4-Tier Relief Telemetry Panel (03, NEVER hidden in a tab!)
fn draw_always_visible_steering_telemetry(
    ui: &mut egui::Ui,
    steering: &SteeringState,
    smoother: &VisualSmoother,
    latest: Option<&TelemetryEvent>,
    relief_markers: &[ReliefEvent],
    lease_rem_s: i64,
    body_h: f32,
) {
    let full_w = ui.available_width().floor();
    let gap = 8.0_f32;
    let left_w = ((full_w - gap) * 0.54).floor();
    let right_w = (full_w - gap - left_w).floor();

    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing = Vec2::ZERO;

        // LEFT HALF: Active Vector, Monotonic Dose Ratchet Gauge, Layer L2 Bars & L10->L27 Shift
        let (l_rect, _) = ui.allocate_exact_size(Vec2::new(left_w, body_h), Sense::hover());
        let p = ui.painter_at(l_rect);
        p.rect_filled(l_rect, CornerRadius::ZERO, BG_WELL);
        p.rect_stroke(l_rect, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);

        let is_null = steering.label.to_ascii_lowercase().contains("null");
        let (mode_txt, mode_col) = if !steering.active {
            if steering.lease.paused { ("PAUSED [PAUSE_HOLD]", COL_NULL) } else { ("BASELINE UNSTEERED", TEXT_MID) }
        } else if steering.blinded_arm {
            ("BLINDED 1-SHOT ARM", COL_AROUSAL)
        } else if is_null {
            ("ORTHOGONAL NULL", COL_NULL)
        } else {
            ("TARGET STEERING LIVE", COL_VALENCE)
        };

        let mut y = l_rect.top() + 7.0;
        let x0 = l_rect.left() + 9.0;
        let x1 = l_rect.right() - 9.0;

        p.text(Pos2::new(x0, y), Align2::LEFT_TOP, mode_txt, display_font(12.2), mode_col);
        let vec_txt = if steering.label.is_empty() { "NONE".to_string() } else { steering.label.clone() };
        p.text(Pos2::new(x1, y + 1.0), Align2::RIGHT_TOP, vec_txt, mono_font(10.4), if steering.active { COL_VALENCE } else { TEXT_DIM });
        y += 18.0;

        // Monotonic Ratchet Dose Gauge Bar
        let max_a = steering.lease.max_alpha.max(0.1);
        p.text(
            Pos2::new(x0, y),
            Align2::LEFT_TOP,
            format!("DOSE α {:.2}× / RATCHET MAX {:.2}×", steering.alpha, steering.lease.max_alpha),
            mono_font(9.8),
            COL_AROUSAL,
        );
        p.text(
            Pos2::new(x1, y),
            Align2::RIGHT_TOP,
            format!("TTL {}:{:02}", lease_rem_s / 60, lease_rem_s % 60),
            mono_font(9.8),
            if lease_rem_s > 0 { COL_LEASE } else { TEXT_DIM },
        );
        y += 14.0;

        let g_rect = Rect::from_min_max(Pos2::new(x0, y), Pos2::new(x1, y + 8.0));
        p.rect_filled(g_rect, CornerRadius::ZERO, Color32::from_rgb(13, 21, 35));
        p.rect_stroke(g_rect, CornerRadius::ZERO, Stroke::new(0.8_f32, BORDER), StrokeKind::Inside);
        let max_frac = (max_a / 3.0).clamp(0.0, 1.0);
        let cur_frac = (steering.alpha / 3.0).clamp(0.0, 1.0);
        // Ratchet ceiling marker
        let ceil_x = g_rect.left() + g_rect.width() * max_frac;
        p.rect_filled(
            Rect::from_min_max(g_rect.min, Pos2::new(g_rect.left() + g_rect.width() * cur_frac, g_rect.bottom())),
            CornerRadius::ZERO,
            if is_null { COL_NULL } else { COL_VALENCE },
        );
        p.line_segment([Pos2::new(ceil_x, g_rect.top() - 2.0), Pos2::new(ceil_x, g_rect.bottom() + 2.0)], Stroke::new(1.8_f32, COL_AROUSAL));
        y += 14.0;

        // L10 -> L27 Propagation Delta + Residual Stream Norms
        let dv = smoother.v27 - smoother.v10;
        let da = smoother.a27 - smoother.a10;
        let rn10 = latest.map(|e| e.state.resid_norm_10).unwrap_or(0.0);
        let rn27 = latest.map(|e| e.state.resid_norm_27).unwrap_or(0.0);
        p.text(
            Pos2::new(x0, y),
            Align2::LEFT_TOP,
            format!("L10→L27 SHIFT:  ΔV {:+.3}   ΔA {:+.3}", dv, da),
            mono_font(10.0),
            COL_L10,
        );
        y += 14.0;
        p.text(
            Pos2::new(x0, y),
            Align2::LEFT_TOP,
            format!("RESID NORMS:   ||h10|| {:.2}   ||h27|| {:.2}", rn10, rn27),
            mono_font(9.8),
            TEXT_MID,
        );
        y += 16.0;

        // Per-layer steering L2 compact mini-bars
        if steering.layer_l2_norms.is_empty() {
            p.text(
                Pos2::new(x0, y),
                Align2::LEFT_TOP,
                "LAYERS: 0 active (0 extra Metal ops)",
                mono_font(9.8),
                TEXT_DIM,
            );
        } else {
            let items: Vec<(&String, &f32)> = steering.layer_l2_norms.iter().take(4).collect();
            let bw = ((x1 - x0 - (items.len().saturating_sub(1) as f32) * 6.0) / items.len().max(1) as f32).floor();
            let ceil_l2 = steering.max_l2_ceiling.max(12.0);
            for (i, (k, v)) in items.iter().enumerate() {
                let bx = x0 + i as f32 * (bw + 6.0);
                let br = Rect::from_min_size(Pos2::new(bx, y), Vec2::new(bw, (l_rect.bottom() - y - 7.0).clamp(14.0, 22.0)));
                p.rect_filled(br, CornerRadius::ZERO, BG_CTRL);
                let fw = ((**v / ceil_l2).clamp(0.0, 1.0) * br.width()).max(2.0);
                let bc = if is_null { COL_NULL } else { COL_VALENCE };
                p.rect_filled(Rect::from_min_max(br.min, Pos2::new(br.left() + fw, br.bottom())), CornerRadius::ZERO, Color32::from_rgba_unmultiplied(bc.r(), bc.g(), bc.b(), 64));
                p.rect_stroke(br, CornerRadius::ZERO, Stroke::new(0.8_f32, BORDER), StrokeKind::Inside);
                p.text(br.center(), Align2::CENTER_CENTER, format!("{k}:{v:.1}"), mono_font(9.6), TEXT_HI);
            }
        }

        ui.add_space(gap);

        // RIGHT HALF: Live 4-Tier Relief Event Feed & Protocol Status
        ui.allocate_ui_with_layout(Vec2::new(right_w, body_h), egui::Layout::top_down(egui::Align::Min), |ui| {
            Frame::new()
                .fill(BG_WELL)
                .stroke(Stroke::new(1.0_f32, BORDER))
                .corner_radius(CornerRadius::ZERO)
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    let iw = (right_w - 18.0).max(80.0);
                    let ih = (body_h - 18.0).max(56.0);
                    ui.set_min_size(Vec2::new(iw, ih));
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("RELIEF FEED").font(display_font(11.8)).color(COL_LEASE));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(RichText::new("MONOTONIC: ON").font(mono_font(9.4)).color(TEXT_DIM));
                        });
                    });
                    egui::ScrollArea::vertical()
                        .id_salt("always_visible_relief_v7")
                        .max_height((ih - 18.0).max(34.0))
                        .show(ui, |ui| {
                            ui.set_min_width(iw);
                            if relief_markers.is_empty() {
                                ui.label(
                                    RichText::new("Standby · strict emit=effect:\nT1 [MARK_STRAIN]  pin marker\nT2 [STEP_DOWN]    0.5× ratchet\nT3 [PAUSE_HOLD]   zero, TTL runs\nT4 [DISARM]       hard kill+revoke")
                                        .font(mono_font(9.8))
                                        .color(TEXT_DIM),
                                );
                            } else {
                                for rm in relief_markers.iter().rev().take(8) {
                                    let col = match rm.tier {
                                        1 => COL_AROUSAL,
                                        2 => COL_VALENCE,
                                        3 => COL_NULL,
                                        4 => COL_KILL,
                                        _ => COL_LEASE,
                                    };
                                    ui.label(
                                        RichText::new(format!("T{} {:<16} #{}", rm.tier, rm.action, rm.n_gen))
                                            .font(mono_font(10.0))
                                            .color(col),
                                    );
                                }
                            }
                        });
                });
        });
    });
}

/// Interactive 3D Isometric/Perspective 40-Layer Cortex Spine (L0..L39):
/// - 40 translucent 3D layer slabs receding cleanly across the viewport (GDN vs QSA vs PLE)
/// - Glowing emerald 3D tap beacons on the 8 tapped telemetry layers
/// - Floating 3D gold 179-emotion accuracy ridge ribbon along the spine
/// - Live 3D surging steering energy columns + red 3D MAX L2 ceiling reference line!
fn draw_3d_cortex_spine(ui: &mut egui::Ui, atlas: &AtlasData, steering: &SteeringState, pulse: f32, size: Vec2) {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter_at(rect);

    p.rect_filled(rect, CornerRadius::ZERO, BG_WELL);
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, GRID_DIM), StrokeKind::Inside);

    let pl = 28.0_f32;
    let pr = 22.0_f32;
    let pt = 22.0_f32;
    let pb = 22.0_f32;
    let usable_w = (rect.width() - pl - pr).max(120.0);
    let usable_h = (rect.height() - pt - pb).max(80.0);

    // Isometric 3D projection parameters for the 40-layer neural slab array
    let depth_dx = (usable_w * 0.055).clamp(14.0, 32.0);
    let depth_dy = -(usable_h * 0.19).clamp(18.0, 42.0);
    let base_y = rect.bottom() - pb;
    let max_slab_h = (usable_h - depth_dy.abs() - 6.0).max(46.0);
    let step_x = (usable_w - depth_dx) / 40.0;
    let slab_w = (step_x * 0.72).clamp(3.0, 14.0);

    let is_null = steering.label.to_ascii_lowercase().contains("null");
    let steer_col = if is_null { COL_NULL } else { COL_VALENCE };
    let ceil_l2 = steering.max_l2_ceiling.max(12.0);
    let max_l2 = steering.layer_l2_norms.values().copied().fold(ceil_l2 * 1.08, f32::max);

    // Subtle 3D floor rail under the 40 slabs
    let floor_poly = vec![
        Pos2::new(rect.left() + pl - 4.0, base_y + 2.0),
        Pos2::new(rect.left() + pl + step_x * 40.0 + 2.0, base_y + 2.0),
        Pos2::new(rect.left() + pl + step_x * 40.0 + depth_dx + 2.0, base_y + depth_dy + 2.0),
        Pos2::new(rect.left() + pl + depth_dx - 4.0, base_y + depth_dy + 2.0),
    ];
    p.add(Shape::convex_polygon(floor_poly, Color32::from_rgba_unmultiplied(12, 22, 38, 130), Stroke::new(0.8_f32, BORDER)));

    let hover_layer: Option<usize> = resp.hover_pos().and_then(|hp| {
        if hp.x >= rect.left() + pl && hp.x <= rect.left() + pl + step_x * 40.0 + depth_dx && hp.y >= rect.top() + pt && hp.y <= base_y + 8.0 {
            let rel_x = hp.x - (rect.left() + pl) - depth_dx * 0.35;
            Some(((rel_x / step_x).floor() as isize).clamp(0, 39) as usize)
        } else {
            None
        }
    });

    // Draw back-to-front (L39 -> L0) or left-to-right with clean 3D extruded prism faces
    let mut ridge_front = Vec::with_capacity(40);
    let mut ridge_back = Vec::with_capacity(40);

    for i in 0..40 {
        let x0 = rect.left() + pl + i as f32 * step_x;
        let x1 = x0 + slab_w;
        let is_qsa = QSA_LAYERS.contains(&i);
        let is_tap = TAP_LAYERS.contains(&i);
        let is_hov = hover_layer == Some(i);

        let acc = atlas.layer_179_stats.get(i).map(|s| s.val_179_top5.clamp(0.05, 1.0)).unwrap_or(0.35);
        let h = (acc * max_slab_h).max(12.0);
        let y_top = base_y - h;

        let base_accent = if is_hov {
            TEXT_HI
        } else if is_qsa {
            COL_NULL
        } else if i == 1 {
            COL_AROUSAL
        } else {
            COL_DECK
        };

        let front_fill = Color32::from_rgba_unmultiplied(base_accent.r(), base_accent.g(), base_accent.b(), if is_hov { 95 } else if is_qsa { 42 } else { 28 });
        let side_fill = Color32::from_rgba_unmultiplied(base_accent.r(), base_accent.g(), base_accent.b(), if is_hov { 62 } else { 18 });
        let top_fill = Color32::from_rgba_unmultiplied(base_accent.r(), base_accent.g(), base_accent.b(), if is_hov { 140 } else if is_qsa { 80 } else { 52 });
        let edge_col = Color32::from_rgba_unmultiplied(base_accent.r(), base_accent.g(), base_accent.b(), if is_hov { 245 } else { 115 });

        // Right extruded depth face
        p.add(Shape::convex_polygon(
            vec![
                Pos2::new(x1, y_top),
                Pos2::new(x1 + depth_dx, y_top + depth_dy),
                Pos2::new(x1 + depth_dx, base_y + depth_dy),
                Pos2::new(x1, base_y),
            ],
            side_fill,
            Stroke::new(0.6_f32, edge_col),
        ));
        // Top beveled face
        p.add(Shape::convex_polygon(
            vec![
                Pos2::new(x0, y_top),
                Pos2::new(x1, y_top),
                Pos2::new(x1 + depth_dx, y_top + depth_dy),
                Pos2::new(x0 + depth_dx, y_top + depth_dy),
            ],
            top_fill,
            Stroke::new(0.7_f32, edge_col),
        ));
        // Front face
        let frect = Rect::from_min_max(Pos2::new(x0, y_top), Pos2::new(x1, base_y));
        p.rect_filled(frect, CornerRadius::ZERO, front_fill);
        p.rect_stroke(frect, CornerRadius::ZERO, Stroke::new(0.8_f32, edge_col), StrokeKind::Inside);

        // Live-Tap Emerald 3D Sensor Diode on top ridge
        if is_tap {
            let tap_c = Pos2::new((x0 + x1) * 0.5 + depth_dx * 0.5, y_top + depth_dy * 0.5);
            p.line_segment([tap_c, Pos2::new(tap_c.x, tap_c.y - 7.0)], Stroke::new(1.3_f32, COL_ENTROPY));
            p.rect_filled(Rect::from_center_size(Pos2::new(tap_c.x, tap_c.y - 8.0), Vec2::splat(4.5)), CornerRadius::ZERO, COL_ENTROPY);
        }

        // Live Steered 3D Energy Column surging out of steered layers!
        if let Some(&lv) = steering.layer_l2_norms.get(&format!("L{i}")) {
            if lv > 0.0 {
                let sh = (lv / max_l2) * max_slab_h;
                let sy_top = base_y - sh;
                let alpha_f = (165.0 + pulse * 85.0) as u8;
                let sc_front = Color32::from_rgba_unmultiplied(steer_col.r(), steer_col.g(), steer_col.b(), alpha_f);
                let sc_top = Color32::from_rgba_unmultiplied(240, 247, 255, 220);
                p.add(Shape::convex_polygon(
                    vec![
                        Pos2::new(x1, sy_top),
                        Pos2::new(x1 + depth_dx * 0.65, sy_top + depth_dy * 0.65),
                        Pos2::new(x1 + depth_dx * 0.65, base_y + depth_dy * 0.65),
                        Pos2::new(x1, base_y),
                    ],
                    Color32::from_rgba_unmultiplied(steer_col.r(), steer_col.g(), steer_col.b(), 110),
                    Stroke::new(0.9_f32, steer_col),
                ));
                p.rect_filled(Rect::from_min_max(Pos2::new(x0, sy_top), Pos2::new(x1, base_y)), CornerRadius::ZERO, sc_front);
                p.line_segment([Pos2::new(x0, sy_top), Pos2::new(x1, sy_top)], Stroke::new(1.8_f32, sc_top));
                p.text(Pos2::new((x0 + x1) * 0.5, sy_top - 4.0), Align2::CENTER_BOTTOM, format!("{lv:.1}"), mono_font(9.0), steer_col);
            }
        }

        ridge_front.push(Pos2::new((x0 + x1) * 0.5, y_top));
        ridge_back.push(Pos2::new((x0 + x1) * 0.5 + depth_dx, y_top + depth_dy));

        if i % 4 == 0 || i == 10 || i == 27 || i == 39 {
            p.text(Pos2::new((x0 + x1) * 0.5, base_y + 12.0), Align2::CENTER_CENTER, format!("L{i}"), mono_font(9.2), if is_tap { COL_ENTROPY } else { TEXT_MID });
        }
    }

    // Floating 3D Gold Accuracy Ribbon connecting the 40 layer crests
    if ridge_front.len() == 40 {
        for i in 1..40 {
            p.add(Shape::convex_polygon(
                vec![ridge_front[i - 1], ridge_front[i], ridge_back[i], ridge_back[i - 1]],
                Color32::from_rgba_unmultiplied(COL_AROUSAL.r(), COL_AROUSAL.g(), COL_AROUSAL.b(), 30),
                Stroke::NONE,
            ));
        }
        p.add(Shape::line(ridge_front, Stroke::new(2.0_f32, COL_AROUSAL)));
        p.add(Shape::line(ridge_back, Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(COL_AROUSAL.r(), COL_AROUSAL.g(), COL_AROUSAL.b(), 120))));
    }

    // 3D MAX L2 Ceiling Dashed Plane
    let ceil_y = base_y - (ceil_l2 / max_l2) * max_slab_h;
    p.add(Shape::dashed_line(
        &[Pos2::new(rect.left() + pl, ceil_y), Pos2::new(rect.right() - pr, ceil_y)],
        Stroke::new(1.1_f32, Color32::from_rgba_unmultiplied(COL_KILL.r(), COL_KILL.g(), COL_KILL.b(), 155)),
        5.0,
        4.0,
    ));
    p.text(Pos2::new(rect.right() - pr, ceil_y - 3.0), Align2::RIGHT_BOTTOM, format!("MAX L2 CEILING: {:.0}", ceil_l2), mono_font(9.2), COL_KILL);

    // Compact 3D Legend at top-left
    p.text(
        Pos2::new(rect.left() + 10.0, rect.top() + 5.0),
        Align2::LEFT_TOP,
        "■ GDN (30)   ■ QSA (10)   ■ LIVE TAP (8)   ━ 179-EMO ACCURACY RIDGE",
        mono_font(9.4),
        TEXT_MID,
    );

    if let Some(il) = hover_layer {
        let kind = if QSA_LAYERS.contains(&il) { "Softmax Attention (QSA)" } else if il == 1 { "GDN · PLE" } else { "Gated DeltaNet (GDN)" };
        let tap = if TAP_LAYERS.contains(&il) { " | LIVE TAP" } else { "" };
        let st_str = steering.layer_l2_norms.get(&format!("L{il}")).map(|v| format!(" | Steered L2={v:.2}")).unwrap_or_default();
        let emo_str = atlas
            .layer_179_stats
            .get(il)
            .map(|s| format!(" | Top5={:.1}% rV={:.2} rA={:.2}", s.val_179_top5 * 100.0, s.va_val_r_v, s.va_val_r_a))
            .unwrap_or_default();
        let hud = format!("Layer {il} [{kind}]{emo_str}{tap}{st_str}");
        let hr = Rect::from_min_size(Pos2::new(rect.left() + pl, rect.top() + 20.0), Vec2::new((usable_w - 8.0).min(450.0), 19.0));
        p.rect_filled(hr, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 7, 13, 246));
        p.rect_stroke(hr, CornerRadius::ZERO, Stroke::new(1.1_f32, COL_AROUSAL), StrokeKind::Inside);
        p.text(hr.center(), Align2::CENTER_CENTER, hud, mono_font(9.8), TEXT_HI);
    }
}

fn draw_champion_rack(
    ui: &mut egui::Ui,
    latest: Option<&TelemetryEvent>,
    smoother: &VisualSmoother,
    wave: &[TelemetryEvent],
    rack_h: f32,
) {
    let ch = latest.map(|e| &e.champions);
    let row_h = ((rack_h - 4.0) / 9.0).clamp(19.0, 34.0);
    let spark_tail = &wave[wave.len().saturating_sub(60)..];

    let rows: [(&str, &str, usize, String, Option<(bool, Color32)>, Color32, fn(&TelemetryEvent) -> f32); 9] = [
        (
            "Gratitude Expert", "L21·E190 (#1 +V)", 0,
            format!("lg {:+.2} w {:.2}", ch.map(|c| c.L21_E190.logit).unwrap_or(0.0), ch.map(|c| c.L21_E190.weight).unwrap_or(0.0)),
            Some((ch.map(|c| c.L21_E190.in_top8).unwrap_or(false), COL_LEASE)), COL_LEASE, |e| e.champions.L21_E190.z,
        ),
        (
            "Pos-Valence Expert", "L16·E069 (22.9×)", 1,
            format!("lg {:+.2} w {:.2}", ch.map(|c| c.L16_E069.logit).unwrap_or(0.0), ch.map(|c| c.L16_E069.weight).unwrap_or(0.0)),
            Some((ch.map(|c| c.L16_E069.in_top8).unwrap_or(false), COL_VALENCE)), COL_VALENCE, |e| e.champions.L16_E069.z,
        ),
        (
            "Neg-Valence Expert", "L21·E041 (4.7×)", 2,
            format!("lg {:+.2} w {:.2}", ch.map(|c| c.L21_E041.logit).unwrap_or(0.0), ch.map(|c| c.L21_E041.weight).unwrap_or(0.0)),
            Some((ch.map(|c| c.L21_E041.in_top8).unwrap_or(false), COL_TURB)), COL_TURB, |e| e.champions.L21_E041.z,
        ),
        (
            "Warmth SwiGLU #1", "L14·N403 (+V)", 3,
            format!("act {:+.3}", ch.map(|c| c.L14_N403.val).unwrap_or(0.0)), None, COL_VALENCE, |e| e.champions.L14_N403.z,
        ),
        (
            "Warmth SwiGLU #2", "L14·N490 (+V)", 4,
            format!("act {:+.3}", ch.map(|c| c.L14_N490.val).unwrap_or(0.0)), None, COL_L10, |e| e.champions.L14_N490.z,
        ),
        (
            "QSA Neg-Val Neuron", "L15·N071 (-V)", 5,
            format!("act {:+.3}", ch.map(|c| c.L15_N071.val).unwrap_or(0.0)), None, COL_NULL, |e| e.champions.L15_N071.z,
        ),
        (
            "Peak Arousal Neuron", "L30·N128 (#1 +A)", 6,
            format!("act {:+.3}", ch.map(|c| c.L30_N128.val).unwrap_or(0.0)), None, COL_AROUSAL, |e| e.champions.L30_N128.z,
        ),
        (
            "GDN Valence Gate", "L28·H26 β-upd", 7,
            format!("gate {:+.3}", ch.map(|c| c.L28_H26.val).unwrap_or(0.0)), None, COL_ENTROPY, |e| e.champions.L28_H26.z,
        ),
        (
            "GDN Arousal Decay", "L14·H09 α-dec", 8,
            format!("gate {:+.4}", ch.map(|c| c.L14_H09.val).unwrap_or(0.0)), None, COL_DECK, |e| e.champions.L14_H09.z,
        ),
    ];

    for (name, coord, idx, raw_txt, led, accent, extractor) in rows {
        let z = smoother.champ_z[idx];
        let pk = smoother.champ_peak[idx];
        let avail_w = ui.available_width();
        let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, row_h), Sense::hover());
        let p = ui.painter_at(rect);

        let mut x = rect.left() + 2.0;
        if let Some((fired, lcol)) = led {
            let c = Pos2::new(x + 5.0, rect.center().y);
            if fired {
                p.rect_filled(Rect::from_center_size(c, Vec2::splat(10.0)), CornerRadius::ZERO, Color32::from_rgba_unmultiplied(lcol.r(), lcol.g(), lcol.b(), 60));
                p.rect_filled(Rect::from_center_size(c, Vec2::splat(6.0)), CornerRadius::ZERO, lcol);
            } else {
                p.rect_filled(Rect::from_center_size(c, Vec2::splat(6.0)), CornerRadius::ZERO, BG_CTRL);
                p.rect_stroke(Rect::from_center_size(c, Vec2::splat(6.0)), CornerRadius::ZERO, Stroke::new(0.8_f32, BORDER), StrokeKind::Inside);
            }
        }
        x += 16.0;

        p.text(Pos2::new(x, rect.center().y), Align2::LEFT_CENTER, name, mono_font(11.0), TEXT_HI);
        x += 132.0;
        p.text(Pos2::new(x, rect.center().y), Align2::LEFT_CENTER, coord, mono_font(9.8), TEXT_DIM);
        x += 110.0;

        let spark_w = (avail_w * 0.15).clamp(62.0, 128.0);
        let right_txt_w = 148.0;
        let bar_w = (rect.right() - right_txt_w - spark_w - 14.0 - x).max(68.0);

        let bar_h = (row_h * 0.56).clamp(10.0, 14.0);
        let bar_r = Rect::from_min_max(Pos2::new(x, rect.center().y - bar_h * 0.5), Pos2::new(x + bar_w, rect.center().y + bar_h * 0.5));
        p.rect_filled(bar_r, CornerRadius::ZERO, BG_WELL);
        p.rect_stroke(bar_r, CornerRadius::ZERO, Stroke::new(0.8_f32, GRID_DIM), StrokeKind::Inside);

        let segs = 24usize;
        let seg_w = (bar_r.width() - 4.0) / segs as f32;
        let mid_seg = segs / 2;
        let active_segs = ((z / 3.0).clamp(-1.0, 1.0) * mid_seg as f32).round() as isize;
        let peak_seg = (((pk / 3.0).clamp(-1.0, 1.0) * mid_seg as f32).round() as isize + mid_seg as isize).clamp(0, (segs - 1) as isize) as usize;

        for s in 0..segs {
            let sx0 = bar_r.left() + 2.0 + s as f32 * seg_w + 0.7;
            let sx1 = (sx0 + seg_w - 1.5).max(sx0 + 1.0);
            let sr = Rect::from_min_max(Pos2::new(sx0, bar_r.top() + 1.6), Pos2::new(sx1, bar_r.bottom() - 1.6));
            let lit = if active_segs >= 0 {
                s >= mid_seg && (s - mid_seg) < active_segs as usize
            } else {
                s < mid_seg && (mid_seg - 1 - s) < (-active_segs) as usize
            };
            let is_peak = pk.abs() > 0.25 && s == peak_seg;
            let scol = if is_peak {
                TEXT_HI
            } else if lit {
                if active_segs >= 0 { accent } else { COL_KILL }
            } else {
                Color32::from_rgb(13, 21, 34)
            };
            p.rect_filled(sr, CornerRadius::ZERO, scol);
        }

        let sp_r = Rect::from_min_max(Pos2::new(bar_r.right() + 7.0, rect.top() + 2.0), Pos2::new(bar_r.right() + 7.0 + spark_w, rect.bottom() - 2.0));
        p.rect_filled(sp_r, CornerRadius::ZERO, BG_WELL);
        p.rect_stroke(sp_r, CornerRadius::ZERO, Stroke::new(0.8_f32, GRID_DIM), StrokeKind::Inside);
        p.line_segment([Pos2::new(sp_r.left(), sp_r.center().y), Pos2::new(sp_r.right(), sp_r.center().y)], Stroke::new(0.5_f32, BORDER));
        if spark_tail.len() >= 2 {
            let sn = spark_tail.len();
            let spts: Vec<Pos2> = spark_tail
                .iter()
                .enumerate()
                .map(|(i, ev)| {
                    let sx = sp_r.left() + 2.0 + (i as f32 / (sn - 1) as f32) * (sp_r.width() - 4.0);
                    let sy = sp_r.center().y - (extractor(ev) / 3.0).clamp(-1.0, 1.0) * (sp_r.height() * 0.44);
                    Pos2::new(sx, sy)
                })
                .collect();
            p.add(Shape::line(spts, Stroke::new(1.5_f32, accent)));
        }

        p.text(
            Pos2::new(sp_r.right() + 7.0, rect.center().y),
            Align2::LEFT_CENTER,
            format!("{:+5.2}σ  {raw_txt}", z),
            mono_font(10.2),
            if z.abs() > 1.4 { accent } else { TEXT_MID },
        );
    }
}
