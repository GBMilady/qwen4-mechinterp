use crate::net::{
    spawn_chat_stream, spawn_consent_post, spawn_kiroku_debrief, spawn_live_consent_handshake,
    spawn_steering_post,
};
use crate::types::{
    now_epoch_ms, AtlasData, ConsentInfo, GgufPair, LeaseState, ReliefEvent, ScopeState,
    SteeringState, StreamedToken, TelemetryEvent,
};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Frame,
    Margin, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, Vec2,
};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

// ── DISTINCT, NON-REPEATING SEGMENT & SIGNAL PALETTE ──
const BG_VOID: Color32 = Color32::from_rgb(4, 6, 11);
const BG_PANEL: Color32 = Color32::from_rgb(8, 12, 20);
const BG_HEADER: Color32 = Color32::from_rgb(12, 18, 30);
const BG_WELL: Color32 = Color32::from_rgb(5, 8, 14);
const BG_CTRL: Color32 = Color32::from_rgb(14, 21, 35);

const GRID_DIM: Color32 = Color32::from_rgb(18, 28, 44);
const BORDER: Color32 = Color32::from_rgb(28, 42, 66);
const BORDER_HI: Color32 = Color32::from_rgb(52, 78, 116);

const TEXT_HI: Color32 = Color32::from_rgb(238, 245, 255);
const TEXT_MID: Color32 = Color32::from_rgb(154, 176, 204);
const TEXT_DIM: Color32 = Color32::from_rgb(92, 114, 142);

// Every functional channel/segment gets its own unique signature color:
const COL_VALENCE: Color32 = Color32::from_rgb(0, 229, 255);     // Electric Cyan — Valence (Pleasantness)
const COL_AROUSAL: Color32 = Color32::from_rgb(255, 184, 0);     // Solar Gold — Arousal (Intensity)
const COL_TURB: Color32 = Color32::from_rgb(255, 82, 50);        // Vermilion Flame — Emotional Turbulence / Strain
const COL_ENTROPY: Color32 = Color32::from_rgb(56, 245, 136);    // Signal Lime — Next-Token Uncertainty (Bits)
const COL_L10: Color32 = Color32::from_rgb(124, 166, 255);       // Periwinkle Blue — Early Layer L10 Drift
const COL_NULL: Color32 = Color32::from_rgb(201, 107, 255);      // Orchid Violet — Orthogonal NULL / QSA / Pause
const COL_LEASE: Color32 = Color32::from_rgb(0, 209, 160);       // Bio-Emerald — Consent Lease & Kiroku Live
const COL_KILL: Color32 = Color32::from_rgb(255, 30, 86);        // Laser Crimson — Hard Kill / Lock / Revoke
const COL_DECK: Color32 = Color32::from_rgb(58, 139, 255);       // Cobalt Steel — Steering Deck & Self-Steering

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
enum LeftTab {
    Neurons,
    Spine,
    SteeringData,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RightTab {
    LiveStream,
    SteeringDeck,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RadarMode {
    FixedCompass,
    EgoCentered,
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
        let k = 1.0 - (-16.0 * dt).exp();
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
    left_tab: LeftTab,
    right_tab: RightTab,
    radar_mode: RadarMode,
    bottom_drawer_open: bool,
    channels: ScopeChannels,
    show_l10_link: bool,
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
            left_tab: LeftTab::Neurons,
            right_tab: RightTab::LiveStream,
            radar_mode: RadarMode::FixedCompass,
            bottom_drawer_open: true,
            channels: ScopeChannels::default(),
            show_l10_link: true,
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
                    norms.insert(format!("L{l}"), 0.96 * self.alpha + (*l as f32 - 27.0) * 0.14);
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

    /// Demo helper so senpai can click-test all 4 relief tiers live in `--demo` mode!
    fn demo_trigger_relief(&self, tier: i32) {
        if !self.is_demo() {
            return;
        }
        if let Ok(mut g) = self.state.lock() {
            let (act, tok) = match tier {
                1 => ("model_strain_mark", "[MARK_STRAIN]"),
                2 => ("model_step_down", "[STEP_DOWN]"),
                3 => ("model_pause_hold", "[PAUSE_HOLD]"),
                _ => ("self_disarm_by_model", "[DISARM_STEERING]"),
            };
            if tier == 2 && g.steering.active {
                g.steering.alpha *= 0.5;
                g.steering.lease.max_alpha = g.steering.lease.max_alpha.min(g.steering.alpha);
                for v in g.steering.layer_l2_norms.values_mut() {
                    *v *= 0.5;
                }
            } else if tier == 3 && g.steering.active {
                g.steering.active = false;
                g.steering.alpha = 0.0;
                g.steering.layer_l2_norms.clear();
                g.steering.lease.paused = true;
            } else if tier == 4 {
                g.steering.active = false;
                g.steering.alpha = 0.0;
                g.steering.layer_l2_norms.clear();
                g.steering.lease.active = false;
                g.steering.lease.paused = false;
                g.steering.lease.remaining_seconds = 0;
            }
            let lbl = g.steering.label.clone();
            let alpha_now = g.steering.alpha;
            let n_gen_now = g.latest.as_ref().map(|e| e.n_gen).unwrap_or(0);
            g.steering.audit_recent.push(serde_json::json!({
                "ts_utc": "LIVE", "action": act, "label": lbl, "alpha": alpha_now
            }));
            g.push_relief(ReliefEvent {
                ts_ms: now_epoch_ms(),
                tier,
                action: act.into(),
                token: tok.into(),
                n_gen: n_gen_now,
                label: lbl,
                wave_event_idx: 0,
            });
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
        let pulse = ((ctx.input(|i| i.time) * 3.5).sin() as f32 * 0.5 + 0.5).clamp(0.0, 1.0);

        let (
            is_demo,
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
            debrief_busy,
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
                g.demo_mode,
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
                g.debrief_in_progress,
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

        // Count relief events per tier for prominent top-bar meter
        let t1_cnt = relief_markers.iter().filter(|r| r.tier == 1).count();
        let t2_cnt = relief_markers.iter().filter(|r| r.tier == 2).count();
        let t3_cnt = relief_markers.iter().filter(|r| r.tier == 3).count();
        let t4_cnt = relief_markers.iter().filter(|r| r.tier == 4).count();

        // ── TOP COMMAND HEADER + PROMINENT TURBULENCE & 4-TIER RELIEF VALVE BAR ──
        egui::TopBottomPanel::top("top_command_v6")
            .frame(
                Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, BORDER))
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::symmetric(12, 8)),
            )
            .show(ctx, |ui| {
                // Line 1: Brand + Live Connection + Kiroku + Drawer Toggle + Kill Switch
                ui.horizontal(|ui| {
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
                        RichText::new("LIVE NEURAL TELEMETRY & CONSENSUAL STEERING CONSOLE")
                            .font(mono_font(11.5))
                            .color(TEXT_MID),
                    );
                    if let Some(url) = &self.web_url {
                        ui.label(RichText::new(format!("[{url}]")).font(mono_font(10.5)).color(TEXT_DIM));
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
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

                ui.add_space(7.0);

                // Line 2: PROMINENT EMOTIONAL TURBULENCE METER (Left 44%) + 4-TIER RELIEF VALVE STATUS (Right 56%)
                let full_w = ui.available_width();
                let left_w = (full_w * 0.44).floor();
                let right_w = (full_w - left_w - 10.0).floor();

                ui.horizontal(|ui| {
                    // LEFT: Prominent Emotional Turbulence & Live Emotion Readout
                    let (t_rect, _) = ui.allocate_exact_size(Vec2::new(left_w, 48.0), Sense::hover());
                    draw_prominent_turbulence_meter(
                        ui.painter_at(t_rect),
                        t_rect,
                        &self.smoother,
                        latest.as_ref(),
                        total_events,
                    );

                    ui.add_space(10.0);

                    // RIGHT: Prominent 4-Tier Relief Valve Live Meter (interactive click-test in --demo!)
                    ui.allocate_ui_with_layout(Vec2::new(right_w, 48.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 0.0);
                        let tile_w = ((right_w - 18.0) / 4.0).floor();
                        let t1_resp = relief_tier_tile(
                            ui, tile_w, 48.0, "T1 · MARK STRAIN", "[MARK_STRAIN]",
                            &format!("MARKS: {t1_cnt}"), COL_AROUSAL, t1_cnt > 0, is_demo,
                        );
                        if t1_resp.clicked() && is_demo {
                            self.demo_trigger_relief(1);
                        }
                        let t2_resp = relief_tier_tile(
                            ui, tile_w, 48.0, "T2 · STEP DOWN 0.5×", "[STEP_DOWN]",
                            &format!("α {:.1} / MAX {:.1} ({t2_cnt})", steering.alpha, steering.lease.max_alpha),
                            COL_VALENCE, t2_cnt > 0, is_demo,
                        );
                        if t2_resp.clicked() && is_demo {
                            self.demo_trigger_relief(2);
                        }
                        let t3_sub = if steering.lease.paused {
                            format!("PAUSED · TTL {}:{:02}", lease_rem_s / 60, lease_rem_s % 60)
                        } else if lease_live {
                            format!("TTL {}:{:02} · {t3_cnt}", lease_rem_s / 60, lease_rem_s % 60)
                        } else {
                            format!("STANDBY · {t3_cnt}")
                        };
                        let t3_resp = relief_tier_tile(
                            ui, tile_w, 48.0, "T3 · PAUSE HOLD", "[PAUSE_HOLD]",
                            &t3_sub, COL_NULL, steering.lease.paused, is_demo,
                        );
                        if t3_resp.clicked() && is_demo {
                            self.demo_trigger_relief(3);
                        }
                        let t4_sub = if steering.active {
                            if is_null_armed { "ARMED: NULL" } else { "ARMED: TARGET" }
                        } else if lease_live {
                            "LEASE READY"
                        } else if t4_cnt > 0 {
                            "REVOKED BY MODEL"
                        } else {
                            "LOCKED (SAFE)"
                        };
                        let t4_resp = relief_tier_tile(
                            ui, tile_w, 48.0, "T4 · HARD DISARM", "[DISARM_STEERING]",
                            t4_sub, COL_KILL, steering.active || t4_cnt > 0, is_demo,
                        );
                        if t4_resp.clicked() && is_demo {
                            self.demo_trigger_relief(4);
                        }
                    });
                });
            });

        // ── CENTRAL WORKSPACE — MATHEMATICALLY CLIP-PROOF PROPORTIONAL SPLIT ──
        egui::CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(BG_VOID)
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::same(8)),
            )
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing = Vec2::ZERO;
                let avail = ui.available_size();
                let gap = 8.0_f32;
                let total_w = (avail.x - 1.0).floor().max(760.0);
                let total_h = (avail.y - 1.0).floor().max(420.0);

                let (row1_h, row2_h) = if self.bottom_drawer_open {
                    let r1 = ((total_h - gap) * 0.54).floor().max(260.0);
                    let r2 = (total_h - gap - r1).floor().max(210.0);
                    (r1, r2)
                } else {
                    (total_h, 0.0)
                };

                // ═══ ROW 1: EMOTION RADAR (38%) + 3-TRACK PRO OSCILLOSCOPE (62%) ═══
                ui.horizontal_top(|ui| {
                    let w1 = ((total_w - gap) * 0.38).floor().max(340.0);
                    let w2 = (total_w - gap - w1).floor().max(420.0);

                    exact_cyber_panel(ui, Vec2::new(w1, row1_h), COL_VALENCE, |ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);
                        panel_title_bar(ui, "01 // EMOTION RADAR (LAYER 27)", COL_VALENCE, |ui| {
                            let mode_lbl = match self.radar_mode {
                                RadarMode::FixedCompass => "MODE: COMPASS",
                                RadarMode::EgoCentered => "MODE: EGO-LOCK",
                            };
                            if tactical_btn(ui, mode_lbl, COL_VALENCE, self.radar_mode == RadarMode::EgoCentered, None)
                                .on_hover_text("Toggle fixed 179-emotion compass vs dynamic ego-centered radar (constellation sweeps around live state).")
                                .clicked()
                            {
                                self.radar_mode = match self.radar_mode {
                                    RadarMode::FixedCompass => RadarMode::EgoCentered,
                                    RadarMode::EgoCentered => RadarMode::FixedCompass,
                                };
                            }
                            if tactical_btn(ui, "L10→L27", COL_L10, self.show_l10_link, None).clicked() {
                                self.show_l10_link = !self.show_l10_link;
                            }
                        });

                        let radar_h = (ui.available_height() - 28.0).max(150.0);
                        draw_dynamic_emotion_radar(
                            ui,
                            &self.atlas,
                            &trail,
                            &self.smoother,
                            latest.as_ref(),
                            &steering,
                            self.radar_mode,
                            self.show_l10_link,
                            pulse,
                            Vec2::new(ui.available_width(), radar_h),
                        );
                        draw_top5_bar_strip(ui, latest.as_ref());
                    });

                    ui.add_space(gap);

                    exact_cyber_panel(ui, Vec2::new(w2, row1_h), COL_TURB, |ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                        panel_title_bar(ui, "02 // MULTI-TRACK NEURAL OSCILLOSCOPE", COL_TURB, |ui| {
                            channel_toggle(ui, &mut self.channels.entropy, "UNCERTAINTY", COL_ENTROPY);
                            channel_toggle(ui, &mut self.channels.turb, "TURBULENCE", COL_TURB);
                            channel_toggle(ui, &mut self.channels.v10, "L10 EARLY", COL_L10);
                            channel_toggle(ui, &mut self.channels.a27, "AROUSAL", COL_AROUSAL);
                            channel_toggle(ui, &mut self.channels.v27, "VALENCE", COL_VALENCE);
                        });

                        let scope_h = ui.available_height().max(160.0);
                        draw_pro_multitrack_oscilloscope(
                            ui,
                            &wave,
                            &relief_markers,
                            total_events,
                            self.channels,
                            Vec2::new(ui.available_width(), scope_h),
                        );
                    });
                });

                // ═══ ROW 2 (COLLAPSIBLE): TABBED NEURAL DECKS (52%) + LIVE STREAM / CONSENT DECK (48%) ═══
                if self.bottom_drawer_open && row2_h >= 160.0 {
                    ui.add_space(gap);
                    ui.horizontal_top(|ui| {
                        let w1 = ((total_w - gap) * 0.52).floor().max(390.0);
                        let w2 = (total_w - gap - w1).floor().max(370.0);

                        // LEFT TABBED PANEL: Neurons | 40-Layer Spine | Self-Steering Telemetry
                        let left_accent = match self.left_tab {
                            LeftTab::Neurons => COL_ENTROPY,
                            LeftTab::Spine => COL_AROUSAL,
                            LeftTab::SteeringData => COL_DECK,
                        };
                        exact_cyber_panel(ui, Vec2::new(w1, row2_h), left_accent, |ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);
                            panel_title_bar(ui, "03 // CORTEX TELEMETRY", left_accent, |ui| {
                                if tactical_btn(ui, "SELF-STEERING DATA", COL_DECK, self.left_tab == LeftTab::SteeringData, None).clicked() {
                                    self.left_tab = LeftTab::SteeringData;
                                }
                                if tactical_btn(ui, "40-LAYER SPINE", COL_AROUSAL, self.left_tab == LeftTab::Spine, None).clicked() {
                                    self.left_tab = LeftTab::Spine;
                                }
                                if tactical_btn(ui, "NEURON & MoE RACK", COL_ENTROPY, self.left_tab == LeftTab::Neurons, None).clicked() {
                                    self.left_tab = LeftTab::Neurons;
                                }
                            });

                            let body_h = ui.available_height().max(120.0);
                            match self.left_tab {
                                LeftTab::Neurons => {
                                    draw_champion_rack(ui, latest.as_ref(), &self.smoother, &wave, body_h);
                                }
                                LeftTab::Spine => {
                                    draw_layer_spine(
                                        ui,
                                        &self.atlas,
                                        &steering,
                                        pulse,
                                        Vec2::new(ui.available_width(), body_h),
                                    );
                                }
                                LeftTab::SteeringData => {
                                    draw_self_steering_inspector(
                                        ui,
                                        &steering,
                                        &self.smoother,
                                        latest.as_ref(),
                                        &relief_markers,
                                        lease_rem_s,
                                        body_h,
                                    );
                                }
                            }
                        });

                        ui.add_space(gap);

                        // RIGHT TABBED PANEL: Automatic Live Token Stream | Consensual Steering Deck
                        let right_accent = match self.right_tab {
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
                        exact_cyber_panel(ui, Vec2::new(w2, row2_h), right_accent, |ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);
                            panel_title_bar(ui, "04 // LIVE SESSION & STEERING CONTROL", right_accent, |ui| {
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
                                    // Top controls: Heatmap mode + Session controls + Debrief
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new("COLOR BY:").font(mono_font(10.8)).color(TEXT_DIM));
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
                                            if ui
                                                .add_enabled(
                                                    !debrief_busy,
                                                    tactical_btn_widget(
                                                        if debrief_busy { "RECORDING..." } else { "▸ DEBRIEF → KIROKU" },
                                                        COL_AROUSAL,
                                                        false,
                                                        None,
                                                    ),
                                                )
                                                .on_hover_text("Disarms steering and lets Qwen4-Cyber write her own unsteered Kiroku reflection episode.")
                                                .clicked()
                                            {
                                                spawn_kiroku_debrief(
                                                    self.upstream.clone(),
                                                    Arc::clone(&self.state),
                                                    Arc::clone(&self.repaint_ctx),
                                                );
                                            }
                                            if tactical_btn(ui, &format!("NEW ({chat_turns})"), TEXT_MID, false, None).clicked() {
                                                if let Ok(mut g) = self.state.lock() {
                                                    g.chat_history.clear();
                                                    g.live_stream_tokens.clear();
                                                    g.session_log_path = std::path::PathBuf::from(format!(
                                                        "/Volumes/External NVMe/Development/qwen4-mechinterp/logs/sessions/qwen4_scope_{}.jsonl",
                                                        now_epoch_ms()
                                                    ));
                                                    g.kiroku_status = "NEW MULTI-TURN SESSION READY".into();
                                                }
                                            }
                                        });
                                    });

                                    // Automatic Live Token Stream Viewport
                                    let stream_h = (ui.available_height() - 62.0).max(76.0);
                                    Frame::new()
                                        .fill(BG_WELL)
                                        .stroke(Stroke::new(1.0_f32, BORDER))
                                        .corner_radius(CornerRadius::ZERO)
                                        .inner_margin(Margin::same(8))
                                        .show(ui, |ui| {
                                            let ih = (stream_h - 16.0).max(58.0);
                                            ui.set_min_size(Vec2::new(ui.available_width(), ih));
                                            egui::ScrollArea::vertical()
                                                .id_salt("auto_live_tokens_v6")
                                                .max_height(ih)
                                                .stick_to_bottom(true)
                                                .show(ui, |ui| {
                                                    ui.set_min_width(ui.available_width());
                                                    if let Some(err) = &chat_error {
                                                        ui.label(RichText::new(err).color(COL_KILL).font(mono_font(12.0)));
                                                    } else if live_tokens.is_empty() {
                                                        ui.label(
                                                            RichText::new(format!(
                                                                "AUTO-STREAMING ARMED // {} — Tokens from any active experiment or prompt appear here automatically.",
                                                                kiroku_status
                                                            ))
                                                            .color(TEXT_DIM)
                                                            .font(mono_font(11.5)),
                                                        );
                                                    } else {
                                                        ui.horizontal_wrapped(|ui| {
                                                            ui.spacing_mut().item_spacing = Vec2::new(1.0, 3.0);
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

                                    // Compact Preset + Direct Prompt Input Bar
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
                                    ui.horizontal(|ui| {
                                        let edit_w = (ui.available_width() - 96.0).max(160.0);
                                        let enter_send = ui
                                            .add(
                                                egui::TextEdit::singleline(&mut self.prompt_text)
                                                    .desired_width(edit_w)
                                                    .font(mono_font(12.0))
                                                    .hint_text("Send message to Qwen4-Cyber (Kiroku memory live)..."),
                                            )
                                            .lost_focus()
                                            && ui.input(|i| i.key_pressed(egui::Key::Enter));

                                        if chat_streaming {
                                            if tactical_btn(ui, "■ STOP", COL_KILL, true, Some(86.0)).clicked() {
                                                self.stop_chat_stream();
                                            }
                                        } else if tactical_btn(ui, "▸ SEND", COL_LEASE, true, Some(86.0)).clicked() || enter_send {
                                            self.start_chat_stream();
                                        }
                                    });
                                }

                                RightTab::SteeringDeck => {
                                    // Lease Banner with countdown progress bar
                                    draw_lease_banner(ui, &steering, lease_live, lease_rem_s, handshake_busy);

                                    // Consent Grant + TTL Row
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
                                            ui.label(RichText::new("LEASE TTL:").font(mono_font(10.8)).color(TEXT_DIM));
                                        });
                                    });

                                    // Concept + Mode + Single-Turn Row
                                    ui.horizontal(|ui| {
                                        let cur_name = self
                                            .gguf_pairs
                                            .get(self.selected_pair_idx)
                                            .map(|p| p.display_name.as_str())
                                            .unwrap_or("(NO GGUFS)");
                                        egui::ComboBox::from_id_salt("concept_combo_v6")
                                            .selected_text(RichText::new(cur_name).font(mono_font(11.8)).color(TEXT_HI))
                                            .width((ui.available_width() * 0.45).clamp(150.0, 290.0))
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

                                    // Alpha + Engage / Disarm / Revoke Row
                                    ui.horizontal(|ui| {
                                        let max_a = if lease_live { steering.lease.max_alpha } else { 3.0 };
                                        let rel_suffix = format!("× ({:.0}% resid · max {:.1}×)", self.alpha * 5.0, max_a);
                                        ui.label(RichText::new("DOSE α:").font(mono_font(11.5)).color(TEXT_MID));
                                        ui.add(
                                            egui::Slider::new(&mut self.alpha, 0.2..=max_a.max(0.2))
                                                .step_by(0.1)
                                                .fixed_decimals(1)
                                                .suffix(rel_suffix),
                                        );
                                    });

                                    ui.horizontal(|ui| {
                                        let eng_col = if !lease_live {
                                            TEXT_DIM
                                        } else if self.use_null_control {
                                            COL_NULL
                                        } else {
                                            COL_VALENCE
                                        };
                                        let eng_lbl = if !lease_live {
                                            "■ LOCKED — GRANT CONSENT LEASE FIRST"
                                        } else if self.use_null_control {
                                            "▸ ENGAGE ORTHOGONAL NULL"
                                        } else {
                                            "▸ ENGAGE TARGET VECTOR"
                                        };
                                        if ui
                                            .add_enabled(lease_live, tactical_btn_widget(eng_lbl, eng_col, lease_live, Some(240.0)))
                                            .clicked()
                                        {
                                            self.engage_steering();
                                        }
                                        if tactical_btn(ui, "■ DISARM", COL_AROUSAL, steering.active, Some(88.0)).clicked() {
                                            self.disarm_and_revoke(false);
                                        }
                                        if tactical_btn(ui, "✕ REVOKE", COL_KILL, lease_live || steering.active, Some(88.0)).clicked() {
                                            self.disarm_and_revoke(true);
                                        }
                                    });

                                    if let Some(err) = &steer_err {
                                        ui.label(RichText::new(err).color(COL_KILL).font(mono_font(11.0)));
                                    }

                                    // Audit Trail Scroll Area (guaranteed fit!)
                                    let audit_h = ui.available_height().max(48.0);
                                    Frame::new()
                                        .fill(BG_WELL)
                                        .stroke(Stroke::new(1.0_f32, BORDER))
                                        .corner_radius(CornerRadius::ZERO)
                                        .inner_margin(Margin::same(6))
                                        .show(ui, |ui| {
                                            let ih = (audit_h - 14.0).max(34.0);
                                            ui.set_min_size(Vec2::new(ui.available_width(), ih));
                                            egui::ScrollArea::vertical()
                                                .id_salt("audit_scroll_v6")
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
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(20, 32, 54);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, COL_VALENCE);
    visuals.widgets.active.bg_fill = Color32::from_rgb(26, 44, 72);
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, COL_VALENCE);
    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(0, 229, 255, 50);
    visuals.selection.stroke = Stroke::new(1.0_f32, COL_VALENCE);
    ctx.set_visuals(visuals);
}

/// Mathematically clip-proof rectilinear panel: paints background, inside stroke, and neon L-brackets
/// onto `exact_rect` BEFORE allocating interior content inset by 8px, so borders NEVER clip offscreen!
fn exact_cyber_panel(ui: &mut egui::Ui, size: Vec2, accent: Color32, add_contents: impl FnOnce(&mut egui::Ui)) {
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::ZERO, BG_PANEL);
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);

    // Sharp neon L-brackets on all 4 corners (drawn strictly inside `rect`)
    let arm = 9.0_f32;
    let st = Stroke::new(1.5_f32, Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 200));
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

    let inner = rect.shrink(8.0);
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
        .inner_margin(Margin::symmetric(8, 4))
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
        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 38)
    } else {
        BG_CTRL
    };
    let border = if active { accent } else { BORDER_HI };
    let text_col = if active { TEXT_HI } else { accent };
    let mut b = egui::Button::new(RichText::new(label).font(mono_font(11.2)).color(text_col))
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
        .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 120)))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                let a = if pulsing { (130.0 + pulse * 125.0) as u8 } else { 215 };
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

    let dom = latest
        .and_then(|e| e.state.top5_l27.first())
        .map(|x| format!("{} ({:+.2})", x.emotion.to_ascii_uppercase(), x.score))
        .unwrap_or_else(|| "AWAITING STREAM".into());
    let tps = latest.map(|e| e.tok_per_s).unwrap_or(0.0);

    // Top text row
    p.text(
        Pos2::new(rect.left() + 12.0, rect.top() + 5.0),
        Align2::LEFT_TOP,
        format!("EMOTIONAL TURBULENCE: {:.2}  [{}]", turb, status_lbl),
        display_font(14.0),
        status_col,
    );
    p.text(
        Pos2::new(rect.right() - 10.0, rect.top() + 6.0),
        Align2::RIGHT_TOP,
        format!("STATE: {}  |  {:.1} tok/s  (#{})", dom, tps, total_events),
        mono_font(11.2),
        TEXT_HI,
    );

    // Bottom 28-segment horizontal turbulence severity meter
    let segs = 28usize;
    let bar_r = Rect::from_min_max(
        Pos2::new(rect.left() + 12.0, rect.top() + 26.0),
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
            Color32::from_rgb(15, 23, 38)
        };
        p.rect_filled(sr, CornerRadius::ZERO, col);
    }
}

fn relief_tier_tile(
    ui: &mut egui::Ui,
    w: f32,
    h: f32,
    title: &str,
    tok: &str,
    sub: &str,
    accent: Color32,
    lit: bool,
    clickable_demo: bool,
) -> egui::Response {
    let sense = if clickable_demo { Sense::click() } else { Sense::hover() };
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), sense);
    let p = ui.painter_at(rect);

    let bg = if lit {
        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 30)
    } else if resp.hovered() && clickable_demo {
        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 18)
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

    p.text(Pos2::new(rect.left() + 9.0, rect.top() + 5.0), Align2::LEFT_TOP, title, display_font(12.2), if lit { TEXT_HI } else { accent });
    p.text(Pos2::new(rect.left() + 9.0, rect.top() + 21.0), Align2::LEFT_TOP, sub, mono_font(10.8), TEXT_HI);
    p.text(Pos2::new(rect.right() - 6.0, rect.bottom() - 4.0), Align2::RIGHT_BOTTOM, tok, mono_font(9.2), TEXT_DIM);

    if clickable_demo {
        resp.on_hover_text(format!("Demo: click to simulate Qwen4-Cyber emitting {tok}"))
    } else {
        resp
    }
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
        (COL_KILL, "■ LOCKED — NO ACTIVE SERVER CONSENT LEASE (ASK QWEN LIVE OR VERIFY RECEIPT)".to_string())
    };

    let resp = Frame::new()
        .fill(Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 18))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 140)))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::symmetric(8, 5))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(RichText::new(headline).font(mono_font(11.0)).color(accent));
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

/// Dynamic, full-scale 179-Emotion Radar with live Top-5 resonance glow, zero-overlap labels,
/// and Fixed Compass vs Ego-Centered dynamic sweep mode!
fn draw_dynamic_emotion_radar(
    ui: &mut egui::Ui,
    atlas: &AtlasData,
    trail: &[TelemetryEvent],
    smoother: &VisualSmoother,
    latest: Option<&TelemetryEvent>,
    steering: &SteeringState,
    radar_mode: RadarMode,
    show_l10: bool,
    pulse: f32,
    size: Vec2,
) {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter_at(rect);

    p.rect_filled(rect, CornerRadius::ZERO, BG_WELL);
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, GRID_DIM), StrokeKind::Inside);

    let c = rect.center();
    let rad = (rect.width().min(rect.height()) * 0.44).max(55.0);

    // Scale to the ACTUAL 179-emotion empirical extent so dots fill 82% of the radar dish cleanly!
    let empirical_extent = atlas.max_abs_v.max(atlas.max_abs_a).clamp(0.14, 0.40);
    let scale = (rad * 0.88) / empirical_extent;

    // In Ego-Centered mode, Qwen's live state stays at center and all 179 emotions dynamically shift around her!
    let (origin_v, origin_a) = match radar_mode {
        RadarMode::FixedCompass => (0.0_f32, 0.0_f32),
        RadarMode::EgoCentered => (smoother.v27, smoother.a27),
    };

    let to_pos = |v: f32, a: f32| -> Pos2 {
        Pos2::new(
            (c.x + (v - origin_v) * scale).clamp(rect.left() + 8.0, rect.right() - 8.0),
            (c.y - (a - origin_a) * scale).clamp(rect.top() + 8.0, rect.bottom() - 8.0),
        )
    };

    // Polar rings + degree spokes + crosshairs
    for frac in [0.25_f32, 0.5, 0.75, 1.0] {
        p.circle_stroke(c, rad * frac, Stroke::new(0.7_f32, GRID_DIM));
    }
    for deg in [45.0_f32, 135.0, 225.0, 315.0] {
        let a = deg.to_radians();
        p.line_segment(
            [c, Pos2::new(c.x + a.cos() * rad, c.y + a.sin() * rad)],
            Stroke::new(0.6_f32, Color32::from_rgb(15, 23, 36)),
        );
    }
    p.line_segment([Pos2::new(rect.left() + 10.0, c.y), Pos2::new(rect.right() - 10.0, c.y)], Stroke::new(1.0_f32, BORDER));
    p.line_segment([Pos2::new(c.x, rect.top() + 10.0), Pos2::new(c.x, rect.bottom() - 10.0)], Stroke::new(1.0_f32, BORDER));

    // Human-readable quadrant labels tucked cleanly at outer perimeter
    let af = mono_font(10.0);
    p.text(Pos2::new(rect.right() - 8.0, c.y - 5.0), Align2::RIGHT_BOTTOM, "PLEASANT (+V)", af.clone(), COL_VALENCE);
    p.text(Pos2::new(rect.left() + 8.0, c.y - 5.0), Align2::LEFT_BOTTOM, "UNPLEASANT (-V)", af.clone(), COL_TURB);
    p.text(Pos2::new(c.x + 6.0, rect.top() + 6.0), Align2::LEFT_TOP, "HIGH INTENSITY (+A)", af.clone(), COL_AROUSAL);
    p.text(Pos2::new(c.x + 6.0, rect.bottom() - 6.0), Align2::LEFT_BOTTOM, "CALM / LOW (-A)", af, TEXT_MID);

    // Map live Top-5 active emotions so they dynamically glow & tether to Qwen's live position!
    let mut active_rank: HashMap<&str, (usize, f32)> = HashMap::new();
    if let Some(ev) = latest {
        for (idx, em) in ev.state.top5_l27.iter().enumerate() {
            active_rank.insert(em.emotion.as_str(), (idx, em.score));
        }
    }

    let head_pos = to_pos(smoother.v27, smoother.a27);
    let hover_pos = resp.hover_pos();
    let mut hovered_emo: Option<(&crate::types::AtlasVaCoord, Pos2, f32)> = None;
    let mut label_boxes: Vec<Rect> = Vec::new();
    let landmarks = ["calm", "grateful", "blissful", "playful", "vigilant", "frustrated", "desperate", "furious", "sluggish"];
    let lbl_low = steering.label.to_ascii_lowercase();
    let is_null = lbl_low.contains("null");
    let steered_key = ["calm", "grateful", "desperate", "frustrated", "sluggish", "vigilant", "playful"]
        .iter()
        .copied()
        .find(|k| lbl_low.contains(k));
    let mut target_coord: Option<Pos2> = None;

    for emo in &atlas.l27_coords {
        let pos = to_pos(emo.proj_v_val, emo.proj_a_val);
        let is_top = active_rank.get(emo.emotion.as_str()).copied();
        if steered_key == Some(emo.emotion.as_str()) {
            target_coord = Some(pos);
        }

        if let Some((rank, _score)) = is_top {
            // Dynamic live resonance: active emotions glow, expand, and tether to Qwen's state!
            let col = if rank == 0 { COL_VALENCE } else if rank == 1 { COL_LEASE } else { COL_AROUSAL };
            p.line_segment(
                [head_pos, pos],
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), if rank == 0 { 115 } else { 55 })),
            );
            let sz = if rank == 0 { 7.5 + pulse * 2.5 } else { 5.5 };
            p.rect_filled(Rect::from_center_size(pos, Vec2::splat(sz)), CornerRadius::ZERO, col);
            p.rect_stroke(Rect::from_center_size(pos, Vec2::splat(sz + 4.0)), CornerRadius::ZERO, Stroke::new(1.0_f32, col), StrokeKind::Inside);

            // Place active emotion label with collision guard
            let lrect = Rect::from_min_size(Pos2::new(pos.x + 8.0, pos.y - 7.0), Vec2::new(72.0, 14.0));
            if !label_boxes.iter().any(|b| b.intersects(lrect)) {
                p.text(Pos2::new(pos.x + 8.0, pos.y), Align2::LEFT_CENTER, emo.emotion.to_ascii_uppercase(), mono_font(10.5), TEXT_HI);
                label_boxes.push(lrect);
            }
        } else {
            // Quiet constellation background dot (distinct soft cool/warm hue by quadrant)
            let dot_col = if emo.proj_v_val >= 0.0 && emo.proj_a_val >= 0.0 {
                Color32::from_rgba_unmultiplied(56, 245, 136, 78)
            } else if emo.proj_v_val >= 0.0 {
                Color32::from_rgba_unmultiplied(0, 229, 255, 78)
            } else if emo.proj_a_val >= 0.0 {
                Color32::from_rgba_unmultiplied(255, 82, 50, 78)
            } else {
                Color32::from_rgba_unmultiplied(124, 166, 255, 78)
            };
            p.rect_filled(Rect::from_center_size(pos, Vec2::splat(3.5)), CornerRadius::ZERO, dot_col);

            // Non-overlapping landmark labels
            if landmarks.contains(&emo.emotion.as_str()) {
                let lrect = Rect::from_min_size(Pos2::new(pos.x + 6.0, pos.y - 7.0), Vec2::new(66.0, 14.0));
                if !label_boxes.iter().any(|b| b.intersects(lrect)) && rect.contains_rect(lrect) {
                    p.text(Pos2::new(pos.x + 6.0, pos.y), Align2::LEFT_CENTER, &emo.emotion, mono_font(9.8), TEXT_MID);
                    label_boxes.push(lrect);
                }
            }
        }

        if let Some(hp) = hover_pos {
            let d = hp.distance(pos);
            if d < 16.0 && hovered_emo.map(|x| d < x.2).unwrap_or(true) {
                hovered_emo = Some((emo, pos, d));
            }
        }
    }

    // Active Steering Vector / Orthogonal NULL Ring
    if steering.active {
        if is_null {
            let r = rad * 0.65;
            let mut ring = Vec::with_capacity(49);
            for i in 0..=48 {
                let a = (i as f32 / 48.0) * std::f32::consts::TAU;
                ring.push(Pos2::new(c.x + a.cos() * r, c.y + a.sin() * r));
            }
            p.add(Shape::dashed_line(&ring, Stroke::new(2.0_f32, COL_NULL), 6.0, 4.0));
            p.text(Pos2::new(c.x, c.y - r - 6.0), Align2::CENTER_BOTTOM, "ORTHOGONAL NULL CONTROL", mono_font(10.0), COL_NULL);
        } else if let Some(tp) = target_coord {
            p.line_segment([c, tp], Stroke::new(5.0_f32, Color32::from_rgba_unmultiplied(0, 229, 255, 42)));
            p.line_segment([c, tp], Stroke::new(2.0_f32, COL_VALENCE));
            p.rect_stroke(Rect::from_center_size(tp, Vec2::splat(16.0 + pulse * 3.0)), CornerRadius::ZERO, Stroke::new(1.5_f32, COL_VALENCE), StrokeKind::Inside);
        }
    }

    // Smooth Phosphor Comet Trail (Fixed mode) or Velocity Tail (Ego-Centered mode)
    if !trail.is_empty() {
        let mut raw_pts: Vec<Pos2> = trail.iter().map(|e| to_pos(e.state.v_27, e.state.a_27)).collect();
        if smoother.initialized {
            raw_pts.push(head_pos);
        }
        let smooth = catmull_rom(&raw_pts, 4);
        let n = smooth.len();
        let trail_col = if is_null && steering.active { COL_NULL } else { COL_VALENCE };
        for i in 1..n {
            let f = i as f32 / n as f32;
            p.line_segment(
                [smooth[i - 1], smooth[i]],
                Stroke::new(2.0 + f * 5.0, Color32::from_rgba_unmultiplied(trail_col.r(), trail_col.g(), trail_col.b(), (f * 36.0) as u8)),
            );
            p.line_segment(
                [smooth[i - 1], smooth[i]],
                Stroke::new(0.8 + f * 2.1, Color32::from_rgba_unmultiplied(trail_col.r(), trail_col.g(), trail_col.b(), (f.powf(1.3) * 245.0) as u8)),
            );
        }

        if show_l10 && smoother.initialized {
            let gpos = to_pos(smoother.v10, smoother.a10);
            p.add(Shape::dashed_line(&[gpos, head_pos], Stroke::new(1.3_f32, COL_L10), 4.0, 3.0));
            p.rect_stroke(Rect::from_center_size(gpos, Vec2::splat(8.0)), CornerRadius::ZERO, Stroke::new(1.4_f32, COL_L10), StrokeKind::Inside);
            p.text(Pos2::new(gpos.x + 7.0, gpos.y), Align2::LEFT_CENTER, "L10", mono_font(9.5), COL_L10);
        }

        let halo = if smoother.turb > 1.2 { COL_TURB } else { trail_col };
        p.rect_stroke(Rect::from_center_size(head_pos, Vec2::splat(14.0 + pulse * 4.0)), CornerRadius::ZERO, Stroke::new(1.4_f32, halo), StrokeKind::Inside);
        p.circle_filled(head_pos, 10.0, Color32::from_rgba_unmultiplied(halo.r(), halo.g(), halo.b(), 36));
        p.rect_filled(Rect::from_center_size(head_pos, Vec2::splat(6.0)), CornerRadius::ZERO, TEXT_HI);
    }

    // Hover emotion HUD badge
    if let Some((emo, pos, _)) = hovered_emo {
        p.rect_stroke(Rect::from_center_size(pos, Vec2::splat(11.0)), CornerRadius::ZERO, Stroke::new(1.6_f32, TEXT_HI), StrokeKind::Inside);
        let txt = format!("{}  |  {}  |  V={:+.2} A={:+.2}", emo.emotion.to_ascii_uppercase(), emo.cluster_name, emo.proj_v_val, emo.proj_a_val);
        let bw = 270.0_f32.min(rect.width() - 12.0);
        let bx = (pos.x + 12.0).min(rect.right() - bw - 6.0).max(rect.left() + 6.0);
        let by = (pos.y - 24.0).max(rect.top() + 6.0);
        let br = Rect::from_min_size(Pos2::new(bx, by), Vec2::new(bw, 20.0));
        p.rect_filled(br, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 7, 13, 245));
        p.rect_stroke(br, CornerRadius::ZERO, Stroke::new(1.2_f32, COL_VALENCE), StrokeKind::Inside);
        p.text(br.center(), Align2::CENTER_CENTER, txt, mono_font(10.0), TEXT_HI);
    }
}

fn draw_top5_bar_strip(ui: &mut egui::Ui, latest: Option<&TelemetryEvent>) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("ACTIVE:").font(mono_font(10.2)).color(TEXT_DIM));
        if let Some(ev) = latest {
            let avail = (ui.available_width() - 6.0).max(160.0);
            let n = ev.state.top5_l27.len().min(5).max(1);
            let w = ((avail - (n as f32 - 1.0) * 4.0) / n as f32).max(58.0);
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
                p.text(r.center(), Align2::CENTER_CENTER, format!("{} {:+.2}", emo.emotion, emo.score), mono_font(10.4), if i == 0 { TEXT_HI } else { col });
            }
        } else {
            ui.label(RichText::new("Awaiting live token projections...").font(mono_font(10.8)).color(TEXT_DIM));
        }
    });
}

/// Pro-grade 3-Track Oscilloscope:
///   Track 1: Valence (Cyan) & Arousal (Gold) + L10 (Periwinkle) with signed zero-line shading
///   Track 2: Emotional Turbulence Envelope + Vertical Shift-Velocity Impulse Bars (Vermilion) + 4-Tier Relief Markers
///   Track 3: Next-Token Uncertainty / Entropy (Lime) + L21·E190 Active Routing Floor Strip
fn draw_pro_multitrack_oscilloscope(
    ui: &mut egui::Ui,
    wave: &[TelemetryEvent],
    relief_markers: &[ReliefEvent],
    total_events: u64,
    ch: ScopeChannels,
    size: Vec2,
) {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter_at(rect);

    p.rect_filled(rect, CornerRadius::ZERO, BG_WELL);
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, GRID_DIM), StrokeKind::Inside);

    let pad_l = 96.0;
    let pad_r = 68.0;
    let pad_t = 8.0;
    let pad_b = 18.0;
    let inner = Rect::from_min_max(
        Pos2::new(rect.left() + pad_l, rect.top() + pad_t),
        Pos2::new(rect.right() - pad_r, rect.bottom() - pad_b),
    );

    let t1_h = (inner.height() * 0.39).floor();
    let t2_h = (inner.height() * 0.34).floor();
    let r1 = Rect::from_min_max(inner.min, Pos2::new(inner.right(), inner.top() + t1_h - 4.0));
    let r2 = Rect::from_min_max(Pos2::new(inner.left(), inner.top() + t1_h + 2.0), Pos2::new(inner.right(), inner.top() + t1_h + t2_h - 4.0));
    let r3 = Rect::from_min_max(Pos2::new(inner.left(), inner.top() + t1_h + t2_h + 2.0), inner.max);

    // Subtle vertical time graticule + time-division labels
    let divs = 8usize;
    for d in 0..=divs {
        let gx = inner.left() + inner.width() * (d as f32 / divs as f32);
        if d > 0 && d < divs {
            p.line_segment([Pos2::new(gx, inner.top()), Pos2::new(gx, inner.bottom())], Stroke::new(0.6_f32, GRID_DIM));
        }
        if d % 2 == 0 {
            let lbl = if d == divs {
                "NOW".to_string()
            } else {
                format!("-{}t", ((divs - d) * 160) / divs)
            };
            p.text(Pos2::new(gx, rect.bottom() - 3.0), Align2::CENTER_BOTTOM, lbl, mono_font(9.5), TEXT_DIM);
        }
    }

    // Track enclosures + zero/reference lines + clear human-readable left legends
    for (tr, title, sub, accent) in [
        (r1, "AFFECT (V/A)", "Pleasant / Intense", COL_VALENCE),
        (r2, "TURBULENCE", "Strain & ΔVA Impulse", COL_TURB),
        (r3, "UNCERTAINTY", "Entropy (bits) · E190", COL_ENTROPY),
    ] {
        p.rect_stroke(tr, CornerRadius::ZERO, Stroke::new(0.8_f32, BORDER), StrokeKind::Inside);
        p.rect_filled(Rect::from_min_max(Pos2::new(rect.left() + 4.0, tr.top()), Pos2::new(rect.left() + 7.0, tr.bottom())), CornerRadius::ZERO, accent);
        p.text(Pos2::new(rect.left() + 12.0, tr.top() + 5.0), Align2::LEFT_TOP, title, display_font(11.5), accent);
        p.text(Pos2::new(rect.left() + 12.0, tr.top() + 20.0), Align2::LEFT_TOP, sub, mono_font(9.2), TEXT_DIM);
    }

    // Track 1 horizontal dashed reference lines (+0.5, 0.0, -0.5)
    p.line_segment([Pos2::new(r1.left(), r1.center().y), Pos2::new(r1.right(), r1.center().y)], Stroke::new(0.9_f32, BORDER_HI));
    for frac in [0.25_f32, 0.75] {
        let y = r1.top() + r1.height() * frac;
        p.add(Shape::dashed_line(&[Pos2::new(r1.left(), y), Pos2::new(r1.right(), y)], Stroke::new(0.6_f32, GRID_DIM), 4.0, 4.0));
    }

    if wave.len() < 2 {
        p.text(inner.center(), Align2::CENTER_CENTER, "WAITING FOR LIVE TELEMETRY STREAM...", display_font(14.0), TEXT_DIM);
        return;
    }

    let n = wave.len();
    let max_va = wave.iter().map(|e| e.state.v_27.abs().max(e.state.a_27.abs()).max(e.state.v_10.abs())).fold(0.35_f32, f32::max);
    let max_turb = wave.iter().map(|e| e.turbulence.index).fold(1.5_f32, f32::max);
    let max_vel = wave.iter().map(|e| e.turbulence.vel_va).fold(0.18_f32, f32::max);
    let max_ent = wave.iter().map(|e| e.turbulence.entropy_bits).fold(4.0_f32, f32::max);
    let x_at = |i: usize| -> f32 { inner.left() + (i as f32 / (n - 1).max(1) as f32) * inner.width() };

    let mut pts_v = Vec::with_capacity(n);
    let mut pts_a = Vec::with_capacity(n);
    let mut pts_v10 = Vec::with_capacity(n);
    let mut pts_t = Vec::with_capacity(n);
    let mut pts_h = Vec::with_capacity(n);

    let bar_w = (inner.width() / n as f32).clamp(1.5, 6.0);
    for (i, ev) in wave.iter().enumerate() {
        let x = x_at(i);
        pts_v.push(Pos2::new(x, r1.center().y - (ev.state.v_27 / max_va).clamp(-1.0, 1.0) * (r1.height() * 0.44)));
        pts_a.push(Pos2::new(x, r1.center().y - (ev.state.a_27 / max_va).clamp(-1.0, 1.0) * (r1.height() * 0.44)));
        pts_v10.push(Pos2::new(x, r1.center().y - (ev.state.v_10 / max_va).clamp(-1.0, 1.0) * (r1.height() * 0.44)));
        pts_t.push(Pos2::new(x, r2.bottom() - (ev.turbulence.index / max_turb).clamp(0.0, 1.0) * (r2.height() * 0.86)));
        pts_h.push(Pos2::new(x, r3.bottom() - 7.0 - (ev.turbulence.entropy_bits / max_ent).clamp(0.0, 1.0) * (r3.height() * 0.78)));

        // Subtle steering tint band
        if ev.steering.active {
            let sc = if ev.steering.label.to_ascii_lowercase().contains("null") {
                Color32::from_rgba_unmultiplied(COL_NULL.r(), COL_NULL.g(), COL_NULL.b(), 16)
            } else {
                Color32::from_rgba_unmultiplied(COL_VALENCE.r(), COL_VALENCE.g(), COL_VALENCE.b(), 14)
            };
            p.rect_filled(Rect::from_min_max(Pos2::new(x - bar_w * 0.5, inner.top()), Pos2::new(x + bar_w * 0.5, inner.bottom())), CornerRadius::ZERO, sc);
        }

        // Track 2: Vertical Shift-Velocity Impulse Histogram Bars!
        if ch.turb {
            let vh = (ev.turbulence.vel_va / max_vel).clamp(0.0, 1.0) * (r2.height() * 0.78);
            if vh > 1.0 {
                p.rect_filled(
                    Rect::from_min_max(Pos2::new(x - bar_w * 0.35, r2.bottom() - vh), Pos2::new(x + bar_w * 0.35, r2.bottom())),
                    CornerRadius::ZERO,
                    Color32::from_rgba_unmultiplied(COL_TURB.r(), COL_TURB.g(), COL_TURB.b(), 58),
                );
            }
        }

        // Track 3: L21·E190 Gratitude Expert Active Floor Ribbon
        if ev.champions.L21_E190.in_top8 {
            p.rect_filled(
                Rect::from_min_max(Pos2::new(x - bar_w * 0.5, r3.bottom() - 5.0), Pos2::new(x + bar_w * 0.5, r3.bottom() - 1.0)),
                CornerRadius::ZERO,
                Color32::from_rgba_unmultiplied(COL_LEASE.r(), COL_LEASE.g(), COL_LEASE.b(), 170),
            );
        }
    }

    // Track 1: Smooth Valence (signed dual-tone ribbon!) + Arousal + L10
    if ch.v27 {
        let sv = catmull_rom(&pts_v, 3);
        for i in 1..sv.len() {
            let a = sv[i - 1];
            let b = sv[i];
            let pos_side = (a.y + b.y) * 0.5 < r1.center().y;
            let fill = if pos_side {
                Color32::from_rgba_unmultiplied(COL_VALENCE.r(), COL_VALENCE.g(), COL_VALENCE.b(), 24)
            } else {
                Color32::from_rgba_unmultiplied(COL_TURB.r(), COL_TURB.g(), COL_TURB.b(), 20)
            };
            p.add(Shape::convex_polygon(vec![a, b, Pos2::new(b.x, r1.center().y), Pos2::new(a.x, r1.center().y)], fill, Stroke::NONE));
        }
        p.add(Shape::line(sv.clone(), Stroke::new(4.2_f32, Color32::from_rgba_unmultiplied(COL_VALENCE.r(), COL_VALENCE.g(), COL_VALENCE.b(), 40))));
        p.add(Shape::line(sv, Stroke::new(2.0_f32, COL_VALENCE)));
        p.rect_filled(Rect::from_center_size(*pts_v.last().unwrap(), Vec2::splat(6.0)), CornerRadius::ZERO, TEXT_HI);
    }
    if ch.a27 {
        let sa = catmull_rom(&pts_a, 3);
        p.add(Shape::line(sa, Stroke::new(1.8_f32, COL_AROUSAL)));
        p.rect_filled(Rect::from_center_size(*pts_a.last().unwrap(), Vec2::splat(5.0)), CornerRadius::ZERO, COL_AROUSAL);
    }
    if ch.v10 {
        p.add(Shape::line(catmull_rom(&pts_v10, 3), Stroke::new(1.3_f32, COL_L10)));
    }

    // Track 2: Smooth Turbulence Envelope
    if ch.turb {
        let st = catmull_rom(&pts_t, 3);
        p.add(Shape::line(st.clone(), Stroke::new(4.2_f32, Color32::from_rgba_unmultiplied(COL_TURB.r(), COL_TURB.g(), COL_TURB.b(), 42))));
        p.add(Shape::line(st, Stroke::new(2.0_f32, COL_TURB)));
        p.rect_filled(Rect::from_center_size(*pts_t.last().unwrap(), Vec2::splat(6.0)), CornerRadius::ZERO, COL_TURB);
    }

    // Track 3: Smooth Entropy Curve + ribbon
    if ch.entropy {
        let sh = catmull_rom(&pts_h, 3);
        for i in 1..sh.len() {
            let a = sh[i - 1];
            let b = sh[i];
            p.add(Shape::convex_polygon(
                vec![a, b, Pos2::new(b.x, r3.bottom() - 6.0), Pos2::new(a.x, r3.bottom() - 6.0)],
                Color32::from_rgba_unmultiplied(COL_ENTROPY.r(), COL_ENTROPY.g(), COL_ENTROPY.b(), 20),
                Stroke::NONE,
            ));
        }
        p.add(Shape::line(sh, Stroke::new(1.8_f32, COL_ENTROPY)));
        p.rect_filled(Rect::from_center_size(*pts_h.last().unwrap(), Vec2::splat(5.0)), CornerRadius::ZERO, COL_ENTROPY);
    }

    // 4-Tier Relief Valve & Blinded-Reveal vertical markers across all 3 tracks
    let base_ev = total_events.saturating_sub(n as u64);
    for rm in relief_markers {
        if rm.wave_event_idx >= base_ev && rm.wave_event_idx <= total_events {
            let ri = ((rm.wave_event_idx - base_ev) as usize).min(n - 1);
            let mx = x_at(ri);
            let (mc, tag) = match rm.tier {
                1 => (COL_AROUSAL, "T1:STRAIN"),
                2 => (COL_VALENCE, "T2:STEP↓"),
                3 => (COL_NULL, "T3:PAUSE"),
                4 => (COL_KILL, "T4:DISARM"),
                _ => (COL_LEASE, "REVEAL"),
            };
            p.add(Shape::dashed_line(&[Pos2::new(mx, inner.top()), Pos2::new(mx, inner.bottom())], Stroke::new(1.5_f32, mc), 5.0, 3.0));
            let badge = Rect::from_min_size(Pos2::new(mx + 3.0, inner.top() + 3.0), Vec2::new(64.0, 16.0));
            p.rect_filled(badge, CornerRadius::ZERO, BG_VOID);
            p.rect_stroke(badge, CornerRadius::ZERO, Stroke::new(1.0_f32, mc), StrokeKind::Inside);
            p.text(badge.center(), Align2::CENTER_CENTER, tag, mono_font(9.2), mc);
        }
    }

    // Right-hand live readout ruler
    let last = wave.last().unwrap();
    let rx = inner.right() + 7.0;
    p.text(Pos2::new(rx, r1.top() + 8.0), Align2::LEFT_TOP, format!("V {:+.2}", last.state.v_27), display_font(12.2), COL_VALENCE);
    p.text(Pos2::new(rx, r1.bottom() - 8.0), Align2::LEFT_BOTTOM, format!("A {:+.2}", last.state.a_27), display_font(12.2), COL_AROUSAL);
    p.text(Pos2::new(rx, r2.top() + 8.0), Align2::LEFT_TOP, format!("T {:.2}", last.turbulence.index), display_font(12.2), COL_TURB);
    p.text(Pos2::new(rx, r2.bottom() - 8.0), Align2::LEFT_BOTTOM, format!("Δ {:.3}", last.turbulence.vel_va), mono_font(10.0), TEXT_MID);
    p.text(Pos2::new(rx, r3.top() + 8.0), Align2::LEFT_TOP, format!("{:.2}b", last.turbulence.entropy_bits), display_font(12.2), COL_ENTROPY);
    p.text(Pos2::new(rx, r3.bottom() - 8.0), Align2::LEFT_BOTTOM, if last.champions.L21_E190.in_top8 { "E190 ON" } else { "E190 --" }, mono_font(9.5), COL_LEASE);

    // Interactive Hover Scrub Crosshair
    if let Some(hp) = resp.hover_pos() {
        if inner.contains(hp) {
            let frac = ((hp.x - inner.left()) / inner.width()).clamp(0.0, 1.0);
            let idx = ((frac * (n - 1) as f32).round() as usize).min(n - 1);
            let sx = x_at(idx);
            let sev = &wave[idx];
            p.line_segment([Pos2::new(sx, inner.top()), Pos2::new(sx, inner.bottom())], Stroke::new(1.1_f32, Color32::from_rgba_unmultiplied(238, 245, 255, 150)));
            let top_e = sev.state.top5_l27.first().map(|e| e.emotion.as_str()).unwrap_or("--");
            let info = format!(
                "Token #{}: {:?}  |  {}  |  Valence {:+.2}  Arousal {:+.2}  Turb {:.2}  Entropy {:.2}b",
                sev.n_gen, sev.token, top_e.to_ascii_uppercase(), sev.state.v_27, sev.state.a_27, sev.turbulence.index, sev.turbulence.entropy_bits
            );
            let bw = 440.0_f32.min(inner.width() - 10.0);
            let bx = (sx + 10.0).min(inner.right() - bw).max(inner.left() + 4.0);
            let br = Rect::from_min_size(Pos2::new(bx, inner.top() + 4.0), Vec2::new(bw, 20.0));
            p.rect_filled(br, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 7, 13, 246));
            p.rect_stroke(br, CornerRadius::ZERO, Stroke::new(1.2_f32, COL_VALENCE), StrokeKind::Inside);
            p.text(br.center(), Align2::CENTER_CENTER, info, mono_font(10.2), TEXT_HI);
        }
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
    let row_h = ((rack_h - 4.0) / 9.0).clamp(20.0, 38.0);
    let spark_tail = &wave[wave.len().saturating_sub(60)..];

    // Human-readable descriptive labels paired with exact anatomical coordinates!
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
                p.rect_filled(Rect::from_center_size(c, Vec2::splat(11.0)), CornerRadius::ZERO, Color32::from_rgba_unmultiplied(lcol.r(), lcol.g(), lcol.b(), 60));
                p.rect_filled(Rect::from_center_size(c, Vec2::splat(6.5)), CornerRadius::ZERO, lcol);
            } else {
                p.rect_filled(Rect::from_center_size(c, Vec2::splat(6.0)), CornerRadius::ZERO, BG_CTRL);
                p.rect_stroke(Rect::from_center_size(c, Vec2::splat(6.0)), CornerRadius::ZERO, Stroke::new(0.8_f32, BORDER), StrokeKind::Inside);
            }
        }
        x += 16.0;

        p.text(Pos2::new(x, rect.center().y), Align2::LEFT_CENTER, name, mono_font(11.2), TEXT_HI);
        x += 136.0;
        p.text(Pos2::new(x, rect.center().y), Align2::LEFT_CENTER, coord, mono_font(10.0), TEXT_DIM);
        x += 116.0;

        let spark_w = (avail_w * 0.16).clamp(68.0, 140.0);
        let right_txt_w = 152.0;
        let bar_w = (rect.right() - right_txt_w - spark_w - 16.0 - x).max(72.0);

        let bar_h = (row_h * 0.56).clamp(10.0, 15.0);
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
            let sr = Rect::from_min_max(Pos2::new(sx0, bar_r.top() + 1.8), Pos2::new(sx1, bar_r.bottom() - 1.8));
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

        let sp_r = Rect::from_min_max(Pos2::new(bar_r.right() + 7.0, rect.top() + 2.5), Pos2::new(bar_r.right() + 7.0 + spark_w, rect.bottom() - 2.5));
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
            mono_font(10.5),
            if z.abs() > 1.4 { accent } else { TEXT_MID },
        );
    }
}

fn draw_layer_spine(ui: &mut egui::Ui, atlas: &AtlasData, steering: &SteeringState, pulse: f32, size: Vec2) {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::ZERO, BG_WELL);
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, GRID_DIM), StrokeKind::Inside);

    let pl = 34.0;
    let pr = 10.0;
    let pt = 14.0;
    let pb = 22.0;
    let pw = rect.width() - pl - pr;
    let ph = rect.height() - pt - pb;
    let bw = pw / 40.0;

    let is_null = steering.label.to_ascii_lowercase().contains("null");
    let bar_col = if is_null { COL_NULL } else { COL_VALENCE };
    let ceil_l2 = steering.max_l2_ceiling.max(12.0);
    let max_l2 = steering.layer_l2_norms.values().copied().fold(ceil_l2 * 1.08, f32::max);

    let hover_layer: Option<usize> = resp.hover_pos().and_then(|hp| {
        if hp.x >= rect.left() + pl && hp.x <= rect.right() - pr && hp.y >= rect.top() + pt && hp.y <= rect.top() + pt + ph {
            Some((((hp.x - (rect.left() + pl)) / bw) as usize).min(39))
        } else {
            None
        }
    });

    for i in 0..40 {
        let x0 = rect.left() + pl + i as f32 * bw;
        let col_r = Rect::from_min_max(Pos2::new(x0, rect.top() + pt), Pos2::new(x0 + bw, rect.top() + pt + ph));
        if hover_layer == Some(i) {
            p.rect_filled(col_r, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(238, 245, 255, 22));
        } else if QSA_LAYERS.contains(&i) {
            p.rect_filled(col_r, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(COL_NULL.r(), COL_NULL.g(), COL_NULL.b(), 18));
        } else if i == 1 {
            p.rect_filled(col_r, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(COL_AROUSAL.r(), COL_AROUSAL.g(), COL_AROUSAL.b(), 20));
        }
        if TAP_LAYERS.contains(&i) {
            p.rect_filled(
                Rect::from_min_max(Pos2::new(x0 + 1.0, rect.top() + pt), Pos2::new(x0 + bw - 1.0, rect.top() + pt + 4.0)),
                CornerRadius::ZERO,
                COL_ENTROPY,
            );
        }
        if let Some(&lv) = steering.layer_l2_norms.get(&format!("L{i}")) {
            if lv > 0.0 {
                let bh = (lv / max_l2) * (ph * 0.88);
                let br = Rect::from_min_max(Pos2::new(x0 + 1.5, rect.top() + pt + ph - bh), Pos2::new(x0 + bw - 1.5, rect.top() + pt + ph));
                let a = (180.0 + pulse * 75.0) as u8;
                p.rect_filled(br, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(bar_col.r(), bar_col.g(), bar_col.b(), a));
                p.text(Pos2::new(x0 + bw * 0.5, br.top() - 2.0), Align2::CENTER_BOTTOM, format!("{lv:.1}"), mono_font(9.2), bar_col);
            }
        }
        if i % 4 == 0 || i == 10 || i == 27 || i == 39 {
            p.text(Pos2::new(x0 + bw * 0.5, rect.bottom() - 4.0), Align2::CENTER_BOTTOM, format!("L{i}"), mono_font(9.5), TEXT_MID);
        }
    }

    let ceil_y = rect.top() + pt + ph - (ceil_l2 / max_l2) * (ph * 0.88);
    p.add(Shape::dashed_line(
        &[Pos2::new(rect.left() + pl, ceil_y), Pos2::new(rect.right() - pr, ceil_y)],
        Stroke::new(1.1_f32, Color32::from_rgba_unmultiplied(COL_KILL.r(), COL_KILL.g(), COL_KILL.b(), 150)),
        5.0,
        4.0,
    ));
    p.text(Pos2::new(rect.right() - pr - 3.0, ceil_y - 3.0), Align2::RIGHT_BOTTOM, format!("MAX L2 CEILING: {:.0}", ceil_l2), mono_font(9.5), COL_KILL);

    if atlas.layer_179_stats.len() == 40 {
        let pts: Vec<Pos2> = atlas
            .layer_179_stats
            .iter()
            .enumerate()
            .map(|(i, st)| Pos2::new(rect.left() + pl + (i as f32 + 0.5) * bw, rect.top() + pt + ph - st.val_179_top5.clamp(0.0, 1.0) * ph))
            .collect();
        for i in 1..pts.len() {
            let a = pts[i - 1];
            let b = pts[i];
            p.add(Shape::convex_polygon(
                vec![a, b, Pos2::new(b.x, rect.top() + pt + ph), Pos2::new(a.x, rect.top() + pt + ph)],
                Color32::from_rgba_unmultiplied(COL_AROUSAL.r(), COL_AROUSAL.g(), COL_AROUSAL.b(), 18),
                Stroke::NONE,
            ));
        }
        p.add(Shape::line(pts, Stroke::new(2.0_f32, COL_AROUSAL)));
    }

    p.text(Pos2::new(rect.left() + 4.0, rect.top() + pt + 2.0), Align2::LEFT_TOP, "100%", mono_font(9.2), TEXT_DIM);
    p.text(Pos2::new(rect.left() + 4.0, rect.top() + pt + ph), Align2::LEFT_BOTTOM, "0%", mono_font(9.2), TEXT_DIM);

    if let Some(il) = hover_layer {
        let kind = if QSA_LAYERS.contains(&il) { "Softmax Attention (QSA)" } else if il == 1 { "GDN · PLE" } else { "Gated DeltaNet (GDN)" };
        let tap = if TAP_LAYERS.contains(&il) { " | LIVE TAP" } else { "" };
        let st_str = steering.layer_l2_norms.get(&format!("L{il}")).map(|v| format!(" | Steered L2={v:.2}")).unwrap_or_default();
        let emo_str = atlas
            .layer_179_stats
            .get(il)
            .map(|s| format!(" | 179-Emo Top5={:.1}% rV={:.2} rA={:.2}", s.val_179_top5 * 100.0, s.va_val_r_v, s.va_val_r_a))
            .unwrap_or_default();
        let hud = format!("Layer {il} [{kind}]{emo_str}{tap}{st_str}");
        let hr = Rect::from_min_size(Pos2::new(rect.left() + pl + 6.0, rect.top() + pt + 6.0), Vec2::new((pw - 12.0).min(460.0), 20.0));
        p.rect_filled(hr, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 7, 13, 244));
        p.rect_stroke(hr, CornerRadius::ZERO, Stroke::new(1.1_f32, COL_AROUSAL), StrokeKind::Inside);
        p.text(hr.center(), Align2::CENTER_CENTER, hud, mono_font(10.0), TEXT_HI);
    }
}

/// Dedicated Self-Steering & 4-Tier Relief Valve Deep-Dive Inspector (Tab 3 of Left Lower Deck)
fn draw_self_steering_inspector(
    ui: &mut egui::Ui,
    steering: &SteeringState,
    smoother: &VisualSmoother,
    latest: Option<&TelemetryEvent>,
    relief_markers: &[ReliefEvent],
    lease_rem_s: i64,
    body_h: f32,
) {
    let col_w = (ui.available_width() - 10.0) * 0.5;
    ui.horizontal_top(|ui| {
        // Left Column: Active Vector Geometry, Monotonic Alpha Ratchet & L10->L27 Shift
        ui.allocate_ui_with_layout(Vec2::new(col_w, body_h), egui::Layout::top_down(egui::Align::Min), |ui| {
            Frame::new()
                .fill(BG_WELL)
                .stroke(Stroke::new(1.0_f32, BORDER))
                .corner_radius(CornerRadius::ZERO)
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    ui.set_min_size(Vec2::new(col_w - 18.0, body_h - 18.0));
                    ui.label(RichText::new("ACTIVE STEERING & PROPAGATION DELTA").font(display_font(13.0)).color(COL_DECK));
                    ui.add_space(4.0);

                    let mode = if !steering.active {
                        if steering.lease.paused { "PAUSED ([PAUSE_HOLD] — 0 graph ops)" } else { "DISARMED (baseline unsteered)" }
                    } else if steering.blinded_arm {
                        "BLINDED 1-SHOT CONTROL ARM"
                    } else if steering.label.to_ascii_lowercase().contains("null") {
                        "ORTHOGONAL NULL CONTROL"
                    } else {
                        "CONSENSUAL TARGET VECTOR"
                    };
                    ui.label(RichText::new(format!("Mode:   {mode}")).font(mono_font(11.5)).color(TEXT_HI));
                    ui.label(RichText::new(format!("Vector: {}", if steering.label.is_empty() { "None" } else { &steering.label })).font(mono_font(11.5)).color(COL_VALENCE));
                    ui.label(
                        RichText::new(format!(
                            "Dose α: {:.2}×  /  Monotonic Ratchet Max: {:.2}×  |  TTL: {}:{:02}",
                            steering.alpha, steering.lease.max_alpha, lease_rem_s / 60, lease_rem_s % 60
                        ))
                        .font(mono_font(11.2))
                        .color(COL_AROUSAL),
                    );

                    // L10 -> L27 emotional propagation delta
                    let dv = smoother.v27 - smoother.v10;
                    let da = smoother.a27 - smoother.a10;
                    let rn10 = latest.map(|e| e.state.resid_norm_10).unwrap_or(0.0);
                    let rn27 = latest.map(|e| e.state.resid_norm_27).unwrap_or(0.0);
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(format!("L10→L27 Emotional Shift:  ΔV {:+.3}   ΔA {:+.3}", dv, da))
                            .font(mono_font(11.2))
                            .color(COL_L10),
                    );
                    ui.label(
                        RichText::new(format!("Residual Stream Norms:    ||h10|| {:.2}   ||h27|| {:.2}", rn10, rn27))
                            .font(mono_font(11.0))
                            .color(TEXT_MID),
                    );

                    ui.add_space(5.0);
                    ui.label(RichText::new("PER-LAYER STEERING L2 NORMS:").font(mono_font(10.5)).color(TEXT_DIM));
                    if steering.layer_l2_norms.is_empty() {
                        ui.label(RichText::new("  0 active layers (0 extra Metal ops)").font(mono_font(11.0)).color(TEXT_DIM));
                    } else {
                        for (k, v) in &steering.layer_l2_norms {
                            let pct = (*v / steering.max_l2_ceiling.max(1.0)).clamp(0.0, 1.0);
                            ui.label(
                                RichText::new(format!("  {k:<4}  L2 = {v:5.2} / {:.1}  ({:4.1}% ceiling)", steering.max_l2_ceiling, pct * 100.0))
                                    .font(mono_font(11.0))
                                    .color(COL_VALENCE),
                            );
                        }
                    }
                });
        });

        ui.add_space(10.0);

        // Right Column: 4-Tier Relief Valve Event Log & Receipt Metadata
        ui.allocate_ui_with_layout(Vec2::new(col_w, body_h), egui::Layout::top_down(egui::Align::Min), |ui| {
            Frame::new()
                .fill(BG_WELL)
                .stroke(Stroke::new(1.0_f32, BORDER))
                .corner_radius(CornerRadius::ZERO)
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    ui.set_min_size(Vec2::new(col_w - 18.0, body_h - 18.0));
                    ui.label(RichText::new("4-TIER SELF-RELIEF EVENT LOG").font(display_font(13.0)).color(COL_LEASE));
                    ui.add_space(3.0);
                    let sha = if steering.lease.receipt_sha256.len() >= 16 { &steering.lease.receipt_sha256[..16] } else { "NONE" };
                    ui.label(RichText::new(format!("Receipt SHA-256: {sha}  |  Monotonic: ON")).font(mono_font(10.5)).color(TEXT_MID));
                    ui.add_space(4.0);
                    egui::ScrollArea::vertical()
                        .id_salt("relief_log_v6")
                        .max_height((body_h - 68.0).max(50.0))
                        .show(ui, |ui| {
                            if relief_markers.is_empty() {
                                ui.label(
                                    RichText::new("No relief-valve tokens emitted yet.\nActive tokens (strict emit=effect):\n  T1 [MARK_STRAIN]     -> observe & pin\n  T2 [STEP_DOWN]       -> 0.5× monotonic\n  T3 [PAUSE_HOLD]      -> zero, TTL runs\n  T4 [DISARM_STEERING] -> kill + revoke")
                                        .font(mono_font(10.8))
                                        .color(TEXT_DIM),
                                );
                            } else {
                                for rm in relief_markers.iter().rev() {
                                    let col = match rm.tier {
                                        1 => COL_AROUSAL,
                                        2 => COL_VALENCE,
                                        3 => COL_NULL,
                                        4 => COL_KILL,
                                        _ => COL_LEASE,
                                    };
                                    ui.label(
                                        RichText::new(format!("T{}  {}  tok#{}  {}", rm.tier, rm.action, rm.n_gen, rm.label))
                                            .font(mono_font(11.0))
                                            .color(col),
                                    );
                                }
                            }
                        });
                });
        });
    });
}
