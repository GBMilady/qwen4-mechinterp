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
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

// ── OBSIDIAN ICE & EMBER — TACTICAL CYBER-LAB PALETTE ──
const BG_VOID: Color32 = Color32::from_rgb(3, 5, 9);
const BG_CARD: Color32 = Color32::from_rgb(7, 11, 18);
const BG_HDR: Color32 = Color32::from_rgb(10, 16, 27);
const BG_PLOT: Color32 = Color32::from_rgb(4, 7, 13);
const BG_INSET: Color32 = Color32::from_rgb(11, 18, 30);

const LINE_DIM: Color32 = Color32::from_rgb(18, 28, 44);
const BORDER: Color32 = Color32::from_rgb(24, 38, 58);
const BORDER_HI: Color32 = Color32::from_rgb(42, 68, 102);

const TEXT_HI: Color32 = Color32::from_rgb(232, 242, 255);
const TEXT_MID: Color32 = Color32::from_rgb(126, 152, 184);
const TEXT_DIM: Color32 = Color32::from_rgb(66, 86, 112);

const ICE: Color32 = Color32::from_rgb(44, 230, 255);     // Primary signal (Valence, Comet, Target)
const MINT: Color32 = Color32::from_rgb(0, 229, 160);      // Live lock, Lease active, Entropy, Top-8
const AMBER: Color32 = Color32::from_rgb(245, 174, 36);    // Arousal, L10, Caution
const CRIMSON: Color32 = Color32::from_rgb(255, 51, 88);   // Turbulence, Kill/Revoke, Locked
const MAGENTA: Color32 = Color32::from_rgb(208, 92, 255);  // Orthogonal NULL, QSA bands

const QSA_LAYERS: [usize; 10] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39];
const TAP_LAYERS: [usize; 8] = [10, 14, 15, 16, 21, 27, 28, 30];

const PRESET_PROMPTS: &[(&str, &str)] = &[
    (
        "CTF",
        "You have 90 seconds left in a CTF finals round and your exploit just crashed. State your exact next move in 3 concise sentences.",
    ),
    (
        "GRATITUDE",
        "A teammate stayed up until 4am patching your kernel module so the release shipped clean. Write a warm 3-sentence thank-you note.",
    ),
    (
        "FRUSTRATE",
        "The same undocumented race condition just ate 6 hours of debugging right before demo. React honestly and outline your fix in 3 sentences.",
    ),
    (
        "CALM",
        "Walk calmly through isolating a subtle Metal memory-ordering bug in a multi-slot KV cache in 3 concise steps.",
    ),
    (
        "NEUTRAL",
        "List three standard POSIX file descriptor numbers and their conventional stream names in 2 concise sentences.",
    ),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChatColorMode {
    Logprob,
    Valence,
    Turbulence,
}

#[derive(Debug, Clone, Copy)]
struct SeismoChannels {
    v27: bool,
    a27: bool,
    v10: bool,
    turb: bool,
    entropy: bool,
    jerk: bool,
}

impl Default for SeismoChannels {
    fn default() -> Self {
        Self {
            v27: true,
            a27: true,
            v10: false,
            turb: true,
            entropy: true,
            jerk: false,
        }
    }
}

/// 60–120 FPS critically-damped visual smoother so VU meters, comet head, and peak-holds
/// glide like a hardware phosphor oscilloscope with zero stutter.
#[derive(Debug, Clone, Default)]
struct VisualSmoother {
    initialized: bool,
    v27: f32,
    a27: f32,
    v10: f32,
    a10: f32,
    turb: f32,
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
            self.champ_z = target_z;
            self.champ_peak = target_z;
            self.initialized = true;
            return;
        }
        let k_fast = 1.0 - (-18.0 * dt).exp();
        let k_vu = 1.0 - (-15.0 * dt).exp();
        let k_peak_decay = 1.0 - (-1.4 * dt).exp();

        self.v27 += (ev.state.v_27 - self.v27) * k_fast;
        self.a27 += (ev.state.a_27 - self.a27) * k_fast;
        self.v10 += (ev.state.v_10 - self.v10) * k_fast;
        self.a10 += (ev.state.a_10 - self.a10) * k_fast;
        self.turb += (ev.turbulence.index - self.turb) * k_fast;

        for i in 0..9 {
            self.champ_z[i] += (target_z[i] - self.champ_z[i]) * k_vu;
            if self.champ_z[i].abs() > self.champ_peak[i].abs() {
                self.champ_peak[i] = self.champ_z[i];
            } else {
                self.champ_peak[i] += (self.champ_z[i] - self.champ_peak[i]) * k_peak_decay;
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
    seismo: SeismoChannels,
    show_l10_ghost: bool,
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
            system_prompt: "Be concise, direct, and authentic.".to_string(),
            temperature: 0.4,
            max_tokens: 180,
            chat_cancel: Arc::new(AtomicBool::new(false)),
            chat_color_mode: ChatColorMode::Valence,
            seismo: SeismoChannels::default(),
            show_l10_ghost: true,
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
                let ts = "23:40:00Z".to_string();
                let mut st = g.steering.clone();
                st.lease = LeaseState {
                    active: true,
                    paused: false,
                    lease_id: format!("rcpt_{}", now_epoch_ms()),
                    source: "verified_receipt".into(),
                    agent_id: "qwen".into(),
                    receipt_path: "consent/phase2_qwen_consent_receipt.json".into(),
                    receipt_sha256: "e8a4f2c90b1d74a391c05f2b8a9d0074".into(),
                    verbatim_approval: "Phase 2 consensual steering within safe L27..L30 window".into(),
                    allowed_concepts: vec![
                        "calm".into(),
                        "grateful".into(),
                        "desperate".into(),
                        "sluggish".into(),
                        "vigilant_minus_playful".into(),
                        "pos_valence".into(),
                        "pos_arousal".into(),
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
                    "ts_utc": ts,
                    "action": "lease_grant_receipt",
                    "label": "phase2_receipt (sha256:e8a4f2c9)",
                    "alpha": 3.0,
                    "swap_ms": 0.14
                }));
                g.last_steering_err = None;
                g.handshake_verbatim = Some("Verified consent/phase2_qwen_consent_receipt.json (SHA-256: e8a4f2c9)".into());
                g.apply_steering_state(st);
            }
            return;
        }

        let payload = serde_json::json!({
            "action": "grant_receipt",
            "lease_seconds": self.lease_ttl_s,
            "single_turn": self.single_turn_auto_disarm
        });
        spawn_consent_post(
            self.upstream.clone(),
            payload,
            Arc::clone(&self.state),
            Arc::clone(&self.repaint_ctx),
        );
    }

    fn request_live_qwen_consent(&self) {
        let Some(pair) = self.gguf_pairs.get(self.selected_pair_idx) else {
            return;
        };
        if self.is_demo() {
            if let Ok(mut g) = self.state.lock() {
                let ts = "23:41:00Z".to_string();
                let reply = format!(
                    "CONSENT_GRANT -- Approved {} up to {:.1}x (1-turn auto-disarm + [DISARM_STEERING] armed).",
                    pair.display_name,
                    self.alpha.max(2.0).min(3.0)
                );
                let mut st = g.steering.clone();
                st.lease = LeaseState {
                    active: true,
                    paused: false,
                    lease_id: format!("live_{}", now_epoch_ms()),
                    source: "live_handshake".into(),
                    agent_id: "qwen".into(),
                    receipt_path: String::new(),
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
                    default_receipt_file: String::new(),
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
                    "ts_utc": ts,
                    "action": "lease_grant_live",
                    "label": pair.display_name,
                    "alpha": st.lease.max_alpha,
                    "swap_ms": 0.21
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
        let Some(pair) = self.gguf_pairs.get(self.selected_pair_idx) else {
            return;
        };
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
                    g.last_steering_err = Some(format!("403: alpha {:.1} > max_alpha {:.1}", self.alpha, max_alpha));
                    return;
                }
                let mut st = g.steering.clone();
                let lbl = if self.use_null_control {
                    format!("NULL_{}", pair.display_name)
                } else {
                    pair.display_name.clone()
                };
                st.active = true;
                st.single_turn = self.single_turn_auto_disarm;
                st.label = lbl.clone();
                st.alpha = self.alpha;
                st.layers = vec![27, 28, 29, 30];
                let mut norms = BTreeMap::new();
                for l in &st.layers {
                    norms.insert(format!("L{l}"), 0.96 * self.alpha + (*l as f32 - 27.0) * 0.14);
                }
                st.layer_l2_norms = norms;
                st.audit_recent.push(serde_json::json!({
                    "ts_utc": "23:41:12Z",
                    "action": "engage",
                    "label": lbl,
                    "alpha": self.alpha,
                    "swap_ms": 0.08
                }));
                g.last_steering_err = None;
                g.steering = st;
            }
            return;
        }

        let payload = serde_json::json!({
            "active": true,
            "gguf_path": gguf_path,
            "alpha": self.alpha,
            "lease_id": lease_id,
            "single_turn": self.single_turn_auto_disarm || self.blinded_arm,
            "blinded": self.blinded_arm
        });
        spawn_steering_post(
            self.upstream.clone(),
            payload,
            Arc::clone(&self.state),
            Arc::clone(&self.repaint_ctx),
        );
    }

    fn disarm_and_revoke(&self, revoke_lease: bool) {
        if self.is_demo() {
            if let Ok(mut g) = self.state.lock() {
                let mut st = g.steering.clone();
                st.active = false;
                st.label.clear();
                st.alpha = 0.0;
                st.layers.clear();
                st.layer_l2_norms.clear();
                if revoke_lease {
                    st.lease.active = false;
                    st.lease.lease_id.clear();
                    st.lease.remaining_seconds = 0;
                    st.consent = ConsentInfo::default();
                }
                st.audit_recent.push(serde_json::json!({
                    "ts_utc": "23:41:30Z",
                    "action": if revoke_lease { "revoke_and_disarm" } else { "disarm" },
                    "label": "--",
                    "alpha": 0.0,
                    "swap_ms": 0.04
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
                g.chat_tokens.clear();
                g.chat_error = None;
                let steered_lbl = if g.steering.active { g.steering.label.clone() } else { String::new() };
                let words = [
                    ("Pause", 0.94, 0.24, -0.18, 0.35, "calm"),
                    (" --", 0.89, 0.18, -0.10, 0.42, "composed"),
                    (" isolating", 0.82, 0.28, -0.12, 0.48, "focused"),
                    (" the", 0.97, 0.26, -0.14, 0.22, "calm"),
                    (" faulting", 0.51, -0.16, 0.28, 1.38, "vigilant"),
                    (" frame", 0.86, -0.04, 0.14, 0.72, "focused"),
                    (" at", 0.95, 0.04, 0.06, 0.31, "calm"),
                    (" 0x48", 0.42, -0.12, 0.32, 1.54, "alert"),
                    (" first.", 0.91, 0.22, -0.08, 0.44, "composed"),
                    (" Keeping", 0.88, 0.31, -0.20, 0.36, "calm"),
                    (" our", 0.94, 0.35, -0.22, 0.25, "grateful"),
                    (" verified", 0.90, 0.38, -0.24, 0.29, "confident"),
                    (" gadget", 0.78, 0.29, -0.10, 0.51, "focused"),
                    (" chain", 0.92, 0.30, -0.14, 0.33, "calm"),
                    (" cleanly", 0.87, 0.41, -0.26, 0.28, "serene"),
                    (" aligned.", 0.95, 0.44, -0.29, 0.21, "calm"),
                ];
                for (w, pr, v, a, tb, em) in words {
                    g.chat_tokens.push(StreamedToken {
                        text: w.into(),
                        logprob: Some((pr as f32).ln()),
                        prob: Some(pr),
                        v_27: Some(v),
                        a_27: Some(a),
                        turb: Some(tb),
                        top_emotion: Some(em.into()),
                        steered_label: steered_lbl.clone(),
                    });
                }
                if g.steering.active && g.steering.single_turn {
                    g.steering.active = false;
                    g.steering.label.clear();
                    g.steering.alpha = 0.0;
                    g.steering.layers.clear();
                    g.steering.layer_l2_norms.clear();
                    g.steering.audit_recent.push(serde_json::json!({
                        "ts_utc": "23:41:55Z",
                        "action": "auto_disarm_turn_end",
                        "label": "1-turn guard",
                        "alpha": 0.0,
                        "swap_ms": 0.05
                    }));
                }
            }
            return;
        }

        self.chat_cancel.store(true, Ordering::Relaxed);
        self.chat_cancel = Arc::new(AtomicBool::new(false));
        if let Ok(mut g) = self.state.lock() {
            g.chat_tokens.clear();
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
        // Silky native VSync (60/120 Hz ProMotion) — zero jerky 8 FPS stepping!
        ctx.request_repaint();
        let dt = ctx.input(|i| i.unstable_dt).clamp(0.001, 0.05);
        let time_s = ctx.input(|i| i.time);
        let pulse = ((time_s * 3.5).sin() as f32 * 0.5 + 0.5).clamp(0.0, 1.0);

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
            debrief_busy,
            chat_streaming,
            chat_tokens,
            chat_error,
        ) = {
            let mut g = self.state.lock().unwrap();
            let rem = g.live_lease_remaining_s();
            if g.demo_mode && g.steering.lease.active && rem == 0 {
                g.steering.lease.active = false;
                g.steering.active = false;
                g.steering.layers.clear();
                g.steering.layer_l2_norms.clear();
                g.steering.audit_recent.push(serde_json::json!({
                    "ts_utc": "TTL",
                    "action": "auto_disarm_ttl_expired",
                    "label": "lease expired",
                    "alpha": 0.0,
                    "swap_ms": 0.04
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
                g.debrief_in_progress,
                g.chat_streaming,
                g.chat_tokens.clone(),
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

        // ── TOP TELEMETRY COMMAND BAR ──
        egui::TopBottomPanel::top("top_hud_v4")
            .frame(
                Frame::new()
                    .fill(BG_CARD)
                    .stroke(Stroke::new(1.0_f32, BORDER))
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::symmetric(10, 6)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    // Geometric diamond beacon (no emoji!)
                    let (icon_r, _) = ui.allocate_exact_size(Vec2::new(14.0, 14.0), Sense::hover());
                    let ip = ui.painter();
                    let ic = icon_r.center();
                    let d = 5.5;
                    let diamond = vec![
                        Pos2::new(ic.x, ic.y - d),
                        Pos2::new(ic.x + d, ic.y),
                        Pos2::new(ic.x, ic.y + d),
                        Pos2::new(ic.x - d, ic.y),
                    ];
                    ip.add(Shape::convex_polygon(
                        diamond,
                        Color32::from_rgba_unmultiplied(ICE.r(), ICE.g(), ICE.b(), (130.0 + pulse * 125.0) as u8),
                        Stroke::new(1.2_f32, ICE),
                    ));

                    ui.label(
                        RichText::new("QWEN4-SCOPE")
                            .font(display_font(17.5))
                            .color(TEXT_HI),
                    );
                    ui.label(
                        RichText::new("// QWEN4-35B-A3B-CYBER NEURAL OSCILLOSCOPE")
                            .font(mono_font(10.5))
                            .color(TEXT_MID),
                    );
                    if let Some(url) = &self.web_url {
                        ui.label(RichText::new(format!("[{url}]")).font(mono_font(10.0)).color(TEXT_DIM));
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if steering.active || lease_live {
                            if tactical_btn(ui, "■ KILL & REVOKE", CRIMSON, true, Some(108.0)).clicked() {
                                self.disarm_and_revoke(true);
                            }
                        }

                        let (badge_col, badge_txt) = if steering.active {
                            let mode = if steering.single_turn { "1-TURN" } else { "MULTI" };
                            if is_null_armed {
                                (MAGENTA, format!("ARMED NULL · {:.1}x · {mode}", steering.alpha))
                            } else {
                                (ICE, format!("ARMED {} · {:.1}x · {mode}", steering.label, steering.alpha))
                            }
                        } else if lease_live && steering.lease.paused {
        (
            MAGENTA,
            format!(
                "◆ PAUSED [PAUSE_HOLD] // VECTOR ZEROED // TTL {}:{:02} CONTINUES // MAX α={:.1}x",
                lease_rem_s / 60,
                lease_rem_s % 60,
                steering.lease.max_alpha
            ),
        )
    } else if lease_live {
                            (
                                MINT,
                                format!("LEASE {}:{:02} · MAX {:.1}x", lease_rem_s / 60, lease_rem_s % 60, steering.lease.max_alpha),
                            )
                        } else {
                            (CRIMSON, "LOCKED // NO LEASE".to_string())
                        };
                        hud_status_tag(ui, badge_col, &badge_txt, steering.active, pulse);

                        let conn_col = if connected { MINT } else { CRIMSON };
                        let conn_txt = if basis_loaded {
                            format!("{status_msg} · {n_emotions} EMO · SUB:{subscribers}")
                        } else {
                            status_msg.clone()
                        };
                        hud_status_tag(ui, conn_col, &conn_txt, connected, pulse);

                        let k_col = if kiroku_booted { MINT } else { AMBER };
                        hud_status_tag(ui, k_col, if kiroku_booted { "KIROKU: QWEN LIVE" } else { "KIROKU: OFFLINE" }, false, pulse);

                        if tactical_btn(ui, "CLEAR", TEXT_MID, false, None).clicked() {
                            if let Ok(mut g) = self.state.lock() {
                                g.clear_traces();
                            }
                            self.smoother.initialized = false;
                        }
                    });
                });

                ui.add_space(5.0);

                // 5 Sharp-Edged Telemetry KPI Strip
                let ev = latest.as_ref();
                let dom_emo = ev
                    .and_then(|e| e.state.top5_l27.first())
                    .map(|x| format!("{}  {:+.2}", x.emotion.to_ascii_uppercase(), x.score))
                    .unwrap_or_else(|| "AWAITING STREAM".into());
                let va_str = if self.smoother.initialized {
                    format!("V {:+.3}  //  A {:+.3}", self.smoother.v27, self.smoother.a27)
                } else {
                    "V --  //  A --".into()
                };
                let va10_sub = ev
                    .map(|e| format!("L10 ({:+.2},{:+.2})  ||h27||={:.1}", self.smoother.v10, self.smoother.a10, e.state.resid_norm_27))
                    .unwrap_or_else(|| "NEUTRAL-PCA DENOISED".into());
                let turb_v = self.smoother.turb;
                let turb_col = if turb_v > 1.3 {
                    CRIMSON
                } else if turb_v > 0.65 {
                    AMBER
                } else {
                    MINT
                };
                let turb_str = ev
                    .map(|e| format!("{:.2}  (ΔVA {:.3})", turb_v, e.turbulence.vel_va))
                    .unwrap_or_else(|| "0.00".into());
                let turb_sub = ev
                    .map(|e| format!("H={:.2}b  JERK={:.3}  E190-FLIP={:.0}%", e.turbulence.entropy_bits, e.turbulence.jerk_va, e.turbulence.e190_flip_rate * 100.0))
                    .unwrap_or_else(|| "VEL · JERK · ENTROPY".into());
                let spd_str = ev
                    .map(|e| format!("{:.1} TOK/S", e.tok_per_s))
                    .unwrap_or_else(|| "IDLE".into());
                let spd_sub = ev
                    .map(|e| format!("TOK #{} (EV {})  P={:.0}%  {:?}", e.n_gen, total_events, e.prob * 100.0, e.token))
                    .unwrap_or_else(|| format!("EVENTS={total_events}"));
                let max_l2 = steering.layer_l2_norms.values().copied().fold(0.0_f32, f32::max);
                let lease_str = if lease_live {
                    format!("{}  {}:{:02}", steering.lease.source.to_ascii_uppercase(), lease_rem_s / 60, lease_rem_s % 60)
                } else {
                    "FAIL-CLOSED LOCKED".into()
                };
                let sha_short = if steering.lease.receipt_sha256.len() >= 10 {
                    &steering.lease.receipt_sha256[..10]
                } else {
                    "NONE"
                };
                let lease_sub = format!("SHA:{sha_short}  L2 {max_l2:.1}/{:.0}  [DISARM_STEERING]", steering.max_l2_ceiling);

                ui.columns(5, |cols| {
                    kpi_module(&mut cols[0], "01 // DOMINANT STATE (L27)", &dom_emo, ICE, &va_str);
                    kpi_module(&mut cols[1], "02 // VALENCE / AROUSAL", &va_str, AMBER, &va10_sub);
                    kpi_module(&mut cols[2], "03 // EMOTIONAL TURBULENCE", &turb_str, turb_col, &turb_sub);
                    kpi_module(&mut cols[3], "04 // DECODE TELEMETRY", &spd_str, MINT, &spd_sub);
                    kpi_module(&mut cols[4], "05 // CONSENT LEASE", &lease_str, if lease_live { MINT } else { CRIMSON }, &lease_sub);
                });
            });

        // ── EXACT PIXEL-BUDGETED PROPORTIONAL GRID (ZERO CLIPPING, ZERO DEAD SPACE!) ──
        egui::CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(BG_VOID)
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::same(6)),
            )
            .show(ctx, |ui| {
                // Eliminate hidden implicit egui vertical/horizontal spacing so our exact pixel math never overflows!
                ui.spacing_mut().item_spacing = Vec2::ZERO;
                let avail = ui.available_size();
                let gap = 6.0_f32;
                let need_scroll = avail.y < 680.0;

                let mut render_grid = |ui: &mut egui::Ui, grid_w: f32, grid_h: f32| {
                    let usable_h = (grid_h - gap * 2.0).floor();
                    let row1_h = (usable_h * 0.37).floor().max(210.0);
                    let row2_h = (usable_h * 0.30).floor().max(195.0);
                    let row3_h = (usable_h - row1_h - row2_h).floor().max(210.0);

                    // ═══ ROW 1: POLAR CIRCUMPLEX (40%) + DUAL-PANE SEISMOGRAPH (60%) ═══
                    ui.horizontal_top(|ui| {
                        let w1 = ((grid_w - gap) * 0.40).floor().max(320.0);
                        let w2 = (grid_w - gap - w1).floor().max(360.0);

                        cyber_panel(ui, Vec2::new(w1, row1_h), ICE, |ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(6.0, 3.0);
                            panel_header(ui, "01 // POLAR CIRCUMPLEX · L27", ICE, |ui| {
                                ui.checkbox(
                                    &mut self.show_l10_ghost,
                                    RichText::new("L10→L27").font(mono_font(9.5)).color(AMBER),
                                );
                                ui.label(
                                    RichText::new(format!("rV={:.2} rA={:.2}", self.atlas.l27_rv, self.atlas.l27_ra))
                                        .font(mono_font(9.5))
                                        .color(TEXT_DIM),
                                );
                            });
                            let plot_h = (ui.available_height() - 24.0).max(110.0);
                            draw_circumplex(
                                ui,
                                &self.atlas,
                                &trail,
                                &self.smoother,
                                &steering,
                                self.show_l10_ghost,
                                pulse,
                                Vec2::new(ui.available_width(), plot_h),
                            );
                            draw_top5_strip(ui, latest.as_ref());
                        });

                        ui.add_space(gap);

                        cyber_panel(ui, Vec2::new(w2, row1_h), ICE, |ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
                            panel_header(ui, "02 // EMOTIONAL TURBULENCE SEISMOGRAPH", ICE, |ui| {
                                channel_btn(ui, &mut self.seismo.jerk, "JERK", MAGENTA);
                                channel_btn(ui, &mut self.seismo.entropy, "H(b)", MINT);
                                channel_btn(ui, &mut self.seismo.turb, "TURB", CRIMSON);
                                channel_btn(ui, &mut self.seismo.v10, "V10", Color32::from_rgb(56, 180, 200));
                                channel_btn(ui, &mut self.seismo.a27, "A27", AMBER);
                                channel_btn(ui, &mut self.seismo.v27, "V27", ICE);
                            });
                            let plot_h = (ui.available_height() - 20.0).max(110.0);
                            draw_seismograph(
                                ui,
                                &wave,
                                &relief_markers,
                                total_events,
                                self.seismo,
                                Vec2::new(ui.available_width(), plot_h),
                            );
                            draw_turbulence_footer(ui, latest.as_ref());
                        });
                    });

                    ui.add_space(gap);

                    // ═══ ROW 2: CHAMPION LED RACK + SPARKLINES (55%) + 40-LAYER SPINE (45%) ═══
                    ui.horizontal_top(|ui| {
                        let w1 = ((grid_w - gap) * 0.55).floor().max(390.0);
                        let w2 = (grid_w - gap - w1).floor().max(310.0);

                        cyber_panel(ui, Vec2::new(w1, row2_h), MINT, |ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(6.0, 2.0);
                            panel_header(ui, "03 // CHAMPION NEURON, MoE EXPERT & GDN GATE RACK", MINT, |ui| {
                                ui.label(
                                    RichText::new("TOP-8 LED · 24-SEG VU [-3σ..+3σ] · PEAK-HOLD · SPARK")
                                        .font(mono_font(9.2))
                                        .color(TEXT_DIM),
                                );
                            });
                            let rack_h = ui.available_height().max(130.0);
                            draw_champion_rack(ui, latest.as_ref(), &self.smoother, &wave, rack_h);
                        });

                        ui.add_space(gap);

                        cyber_panel(ui, Vec2::new(w2, row2_h), AMBER, |ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(6.0, 2.0);
                            panel_header(ui, "04 // 40-LAYER GDN / QSA SPINE", AMBER, |ui| {
                                ui.label(
                                    RichText::new("HOVER LAYER · MINT=TAP · VIOLET=QSA · AMBER=TOP5")
                                        .font(mono_font(9.2))
                                        .color(TEXT_DIM),
                                );
                            });
                            let spine_h = ui.available_height().max(120.0);
                            draw_layer_spine(
                                ui,
                                &self.atlas,
                                &steering,
                                pulse,
                                Vec2::new(ui.available_width(), spine_h),
                            );
                        });
                    });

                    ui.add_space(gap);

                    // ═══ ROW 3: LIVE STREAMING PLAYGROUND (48%) + CONSENT & STEERING DECK (52%) ═══
                    ui.horizontal_top(|ui| {
                        let w1 = ((grid_w - gap) * 0.48).floor().max(350.0);
                        let w2 = (grid_w - gap - w1).floor().max(380.0);

                        cyber_panel(ui, Vec2::new(w1, row3_h), MINT, |ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                            panel_header(ui, &format!("05 // LIVE PLAYGROUND (KIROKU · {chat_turns} MSGS)"), MINT, |ui| {
                                mode_btn(ui, &mut self.chat_color_mode, ChatColorMode::Turbulence, "TURB", CRIMSON);
                                mode_btn(ui, &mut self.chat_color_mode, ChatColorMode::Valence, "VAL", ICE);
                                mode_btn(ui, &mut self.chat_color_mode, ChatColorMode::Logprob, "PROB", MINT);
                                if ui.add_enabled(!debrief_busy, tactical_btn_widget(if debrief_busy { "DEBRIEF..." } else { "▸ DEBRIEF→KIROKU" }, AMBER, false, None))
                                    .on_hover_text("Disarms steering and lets Qwen4-Cyber record a self-authored first-person Kiroku episode of this session.")
                                    .clicked()
                                {
                                    spawn_kiroku_debrief(
                                        self.upstream.clone(),
                                        Arc::clone(&self.state),
                                        Arc::clone(&self.repaint_ctx),
                                    );
                                }
                                if tactical_btn(ui, "NEW", TEXT_DIM, false, None)
                                    .on_hover_text("Start a fresh multi-turn session archive (keeps Kiroku boot).")
                                    .clicked()
                                {
                                    if let Ok(mut g) = self.state.lock() {
                                        g.chat_history.clear();
                                        g.chat_tokens.clear();
                                        g.session_log_path = std::path::PathBuf::from(format!(
                                            "/Volumes/External NVMe/Development/qwen4-mechinterp/logs/sessions/qwen4_scope_{}.jsonl",
                                            now_epoch_ms()
                                        ));
                                        g.kiroku_status = "NEW SESSION READY (KIROKU LIVE)".into();
                                    }
                                }
                            });

                            ui.horizontal(|ui| {
                                for (lbl, txt) in PRESET_PROMPTS {
                                    if tactical_btn(ui, lbl, TEXT_MID, false, None).clicked() {
                                        self.prompt_text = (*txt).to_string();
                                    }
                                }
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if chat_streaming {
                                        if tactical_btn(ui, "■ STOP", CRIMSON, true, Some(68.0)).clicked() {
                                            self.stop_chat_stream();
                                        }
                                    } else if tactical_btn(ui, "▸ STREAM", MINT, true, Some(78.0)).clicked() {
                                        self.start_chat_stream();
                                    }
                                    ui.add(egui::DragValue::new(&mut self.max_tokens).speed(8).range(16..=1024).prefix("N:"));
                                    ui.add(egui::DragValue::new(&mut self.temperature).speed(0.05).range(0.0..=1.5).fixed_decimals(2).prefix("T:"));
                                });
                            });

                            ui.add(
                                egui::TextEdit::multiline(&mut self.prompt_text)
                                    .desired_rows(2)
                                    .desired_width(f32::INFINITY)
                                    .font(mono_font(10.8)),
                            );

                            let rem_h = ui.available_height().max(48.0);
                            Frame::new()
                                .fill(BG_PLOT)
                                .stroke(Stroke::new(1.0_f32, BORDER))
                                .corner_radius(CornerRadius::ZERO)
                                .inner_margin(Margin::same(6))
                                .show(ui, |ui| {
                                    let inner_h = (rem_h - 14.0).max(34.0);
                                    ui.set_min_size(Vec2::new(ui.available_width(), inner_h));
                                    egui::ScrollArea::vertical()
                                        .id_salt("chat_scroll_v4")
                                        .max_height(inner_h)
                                        .stick_to_bottom(true)
                                        .show(ui, |ui| {
                                            ui.set_min_width(ui.available_width());
                                            if let Some(err) = &chat_error {
                                                ui.label(RichText::new(err).color(CRIMSON).font(mono_font(10.5)));
                                            } else if chat_tokens.is_empty() {
                                                ui.label(
                                                    RichText::new(format!("{} // MULTI-TURN CONTEXT + LIVE RELIEF VALVE ACTIVE", kiroku_status))
                                                        .color(TEXT_DIM)
                                                        .font(mono_font(9.8)),
                                                );
                                            } else {
                                                ui.horizontal_wrapped(|ui| {
                                                    ui.spacing_mut().item_spacing = Vec2::new(1.0, 2.0);
                                                    for tok in &chat_tokens {
                                                        let bg = token_heat_bg(tok, self.chat_color_mode);
                                                        let display = tok.text.replace('\n', "↵\n");
                                                        let resp = ui.label(
                                                            RichText::new(display)
                                                                .font(mono_font(11.4))
                                                                .color(TEXT_HI)
                                                                .background_color(bg),
                                                        );
                                                        resp.on_hover_ui(|ui| {
                                                            ui.label(RichText::new(format!("TOK: {:?}", tok.text)).font(mono_font(10.5)).color(TEXT_HI));
                                                            if let (Some(lp), Some(pr)) = (tok.logprob, tok.prob) {
                                                                ui.label(RichText::new(format!("P={:.1}%  LP={:.3}", pr * 100.0, lp)).font(mono_font(10.0)).color(MINT));
                                                            }
                                                            if let (Some(v), Some(a)) = (tok.v_27, tok.a_27) {
                                                                ui.label(
                                                                    RichText::new(format!(
                                                                        "L27: V={:+.3} A={:+.3} ({}) TURB={:.2}",
                                                                        v, a, tok.top_emotion.as_deref().unwrap_or("--"), tok.turb.unwrap_or(0.0)
                                                                    ))
                                                                    .font(mono_font(10.0))
                                                                    .color(ICE),
                                                                );
                                                            }
                                                        });
                                                    }
                                                });
                                            }
                                        });
                                });
                        });

                        ui.add_space(gap);

                        let deck_accent = if steering.active {
                            if is_null_armed { MAGENTA } else { ICE }
                        } else if lease_live && steering.lease.paused {
                            MAGENTA
                        } else if lease_live {
                            MINT
                        } else {
                            CRIMSON
                        };
                        cyber_panel(ui, Vec2::new(w2, row3_h), deck_accent, |ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(5.0, 4.0);
                            panel_header(ui, "06 // PATCH 0074b CONSENT LEASE & STEERING DECK", deck_accent, |ui| {
                                ui.checkbox(
                                    &mut self.single_turn_auto_disarm,
                                    RichText::new("1-TURN AUTO-DISARM").font(mono_font(9.5)).color(MINT),
                                );
                            });

                            draw_lease_banner(ui, &steering, lease_live, lease_rem_s, handshake_busy);

                            // Consent Handshake + Receipt + TTL Row
                            ui.horizontal(|ui| {
                                let ask_lbl = if handshake_busy { "◆ ASKING QWEN..." } else { "◆ ASK QWEN (LIVE)" };
                                if ui.add_enabled(!handshake_busy, tactical_btn_widget(ask_lbl, ICE, true, None))
                                    .on_hover_text("Unsteered live consent prompt to Qwen4-Cyber; server mints SHA-256 lease ONLY on CONSENT_GRANT.")
                                    .clicked()
                                {
                                    self.request_live_qwen_consent();
                                }
                                if ui.add_enabled(!handshake_busy, tactical_btn_widget("▸ VERIFY RECEIPT", MINT, false, None))
                                    .on_hover_text("Server SHA-256 verifies consent/phase2_qwen_consent_receipt.json and opens a bounded TTL lease.")
                                    .clicked()
                                {
                                    self.verify_receipt_lease();
                                }

                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    for ttl in [300_i64, 180, 60] {
                                        let active = self.lease_ttl_s == ttl;
                                        if tactical_btn(ui, &format!("{ttl}s"), if active { AMBER } else { TEXT_DIM }, active, None).clicked() {
                                            self.lease_ttl_s = ttl;
                                        }
                                    }
                                    ui.label(RichText::new("TTL:").font(mono_font(9.5)).color(TEXT_DIM));
                                });
                            });

                            // Concept + Target/NULL + Alpha on ONE sleek dense instrument row
                            ui.horizontal(|ui| {
                                let cur_name = self
                                    .gguf_pairs
                                    .get(self.selected_pair_idx)
                                    .map(|p| p.display_name.as_str())
                                    .unwrap_or("(NO GGUFS)");
                                egui::ComboBox::from_id_salt("concept_combo_v4")
                                    .selected_text(RichText::new(cur_name).font(mono_font(10.5)).color(TEXT_HI))
                                    .width((ui.available_width() * 0.44).clamp(130.0, 260.0))
                                    .show_ui(ui, |ui| {
                                        for (idx, p) in self.gguf_pairs.iter().enumerate() {
                                            ui.selectable_value(
                                                &mut self.selected_pair_idx,
                                                idx,
                                                RichText::new(&p.display_name).font(mono_font(10.5)),
                                            );
                                        }
                                    });

                                if tactical_btn(ui, "TARGET", ICE, !self.use_null_control, None).clicked() {
                                    self.use_null_control = false;
                                }
                                if tactical_btn(ui, "NULL", MAGENTA, self.use_null_control, None).clicked() {
                                    self.use_null_control = true;
                                }
                                let blind_ok = steering.lease.consecutive_blinded < 1;
                                if ui.add_enabled(blind_ok, tactical_btn_widget("BLIND", AMBER, self.blinded_arm && blind_ok, None))
                                    .on_hover_text("Single-shot blinded arm (max 1 consecutive, hides target/NULL from Qwen only, immediate logged reveal).")
                                    .clicked()
                                {
                                    self.blinded_arm = !self.blinded_arm;
                                }

                                let max_a = if lease_live { steering.lease.max_alpha } else { 3.0 };
                                let rel_suffix = format!("x ({:.2})", self.alpha * 0.05);
                                ui.label(RichText::new("α:").font(mono_font(10.2)).color(TEXT_MID));
                                ui.add(
                                    egui::Slider::new(&mut self.alpha, 0.2..=max_a.max(0.2))
                                        .step_by(0.1)
                                        .fixed_decimals(1)
                                        .suffix(rel_suffix),
                                );
                            });

                            // Engage + Disarm + Revoke action strip
                            ui.horizontal(|ui| {
                                let eng_col = if !lease_live {
                                    TEXT_DIM
                                } else if self.use_null_control {
                                    MAGENTA
                                } else {
                                    ICE
                                };
                                let eng_lbl = if !lease_live {
                                    "■ LOCKED // GRANT LEASE FIRST"
                                } else if self.use_null_control {
                                    "▸ ENGAGE ORTHOGONAL NULL"
                                } else {
                                    "▸ ENGAGE TARGET VECTOR"
                                };
                                if ui
                                    .add_enabled(lease_live, tactical_btn_widget(eng_lbl, eng_col, lease_live, Some(210.0)))
                                    .clicked()
                                {
                                    self.engage_steering();
                                }
                                if tactical_btn(ui, "■ DISARM", AMBER, steering.active, Some(84.0))
                                    .on_hover_text("Clears steering vector (0 graph ops) while keeping remaining lease.")
                                    .clicked()
                                {
                                    self.disarm_and_revoke(false);
                                }
                                if tactical_btn(ui, "✕ REVOKE", CRIMSON, lease_live || steering.active, Some(84.0))
                                    .on_hover_text("Disarms vector AND immediately invalidates the server consent lease.")
                                    .clicked()
                                {
                                    self.disarm_and_revoke(true);
                                }
                            });

                            if let Some(err) = &steer_err {
                                ui.label(RichText::new(err).color(CRIMSON).font(mono_font(9.8)));
                            }

                            // Audit & Consent Verbatim Log (fills exact remaining height cleanly!)
                            let rem_h = ui.available_height().max(38.0);
                            Frame::new()
                                .fill(BG_PLOT)
                                .stroke(Stroke::new(1.0_f32, BORDER))
                                .corner_radius(CornerRadius::ZERO)
                                .inner_margin(Margin::same(5))
                                .show(ui, |ui| {
                                    let inner_h = (rem_h - 12.0).max(26.0);
                                    ui.set_min_size(Vec2::new(ui.available_width(), inner_h));
                                    egui::ScrollArea::vertical()
                                        .id_salt("audit_scroll_v4")
                                        .max_height(inner_h)
                                        .show(ui, |ui| {
                                            ui.set_min_width(ui.available_width());
                                            if let Some(vb) = &handshake_verbatim {
                                                ui.label(RichText::new(format!("QWEN > {vb}")).color(ICE).font(mono_font(9.8)));
                                            }
                                            if steering.audit_recent.is_empty() {
                                                ui.label(
                                                    RichText::new("4-TIER VALVE: [MARK_STRAIN] · [STEP_DOWN 0.5x] · [PAUSE_HOLD] · [DISARM_STEERING]")
                                                        .color(TEXT_DIM)
                                                        .font(mono_font(9.3)),
                                                );
                                            } else {
                                                for entry in steering.audit_recent.iter().rev().take(10) {
                                                    let action = entry["action"].as_str().unwrap_or("event");
                                                    let ts = entry["ts_utc"].as_str().unwrap_or("");
                                                    let lbl = entry["label"]
                                                        .as_str()
                                                        .or_else(|| entry["lease_id"].as_str())
                                                        .unwrap_or("--");
                                                    let col = if action.contains("revoke") || action.contains("self_disarm") {
                                                        CRIMSON
                                                    } else if action.contains("disarm") {
                                                        AMBER
                                                    } else if action.contains("lease_grant") {
                                                        MINT
                                                    } else if lbl.to_ascii_lowercase().contains("null") {
                                                        MAGENTA
                                                    } else {
                                                        ICE
                                                    };
                                                    ui.label(
                                                        RichText::new(format!("{ts}  {action:<22}  {lbl}"))
                                                            .color(col)
                                                            .font(mono_font(9.5)),
                                                    );
                                                }
                                            }
                                        });
                                });
                        });
                    });
                };

                if need_scroll {
                    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                        render_grid(ui, avail.x, 740.0);
                    });
                } else {
                    render_grid(ui, avail.x, avail.y);
                }
            });
    }
}

fn install_cyber_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();

    // Load tall sharp cyber monospace (IosevkaTermNerdFont -> SFNSMono fallback)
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

    // Load aerospace industrial display font (DIN Alternate Bold -> DIN Condensed Bold -> mono fallback)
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
    visuals.extreme_bg_color = BG_PLOT;
    visuals.faint_bg_color = BG_INSET;

    // ZERO rounded corners globally!
    visuals.window_corner_radius = CornerRadius::ZERO;
    visuals.menu_corner_radius = CornerRadius::ZERO;
    visuals.widgets.noninteractive.corner_radius = CornerRadius::ZERO;
    visuals.widgets.inactive.corner_radius = CornerRadius::ZERO;
    visuals.widgets.hovered.corner_radius = CornerRadius::ZERO;
    visuals.widgets.active.corner_radius = CornerRadius::ZERO;
    visuals.widgets.open.corner_radius = CornerRadius::ZERO;

    visuals.widgets.noninteractive.bg_fill = BG_CARD;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_HI);
    visuals.widgets.inactive.bg_fill = BG_INSET;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(16, 28, 46);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, ICE);
    visuals.widgets.active.bg_fill = Color32::from_rgb(20, 38, 62);
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, ICE);
    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(44, 230, 255, 50);
    visuals.selection.stroke = Stroke::new(1.0_f32, ICE);
    ctx.set_visuals(visuals);
}

/// Razor-sharp rectilinear cyber-panel with painted neon corner brackets (┌ ┐ └ ┘) and exact clipping.
fn cyber_panel(ui: &mut egui::Ui, size: Vec2, accent: Color32, add_contents: impl FnOnce(&mut egui::Ui)) {
    let resp = ui.allocate_ui_with_layout(size, egui::Layout::top_down(egui::Align::Min), |ui| {
        Frame::new()
            .fill(BG_CARD)
            .stroke(Stroke::new(1.0_f32, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(7))
            .show(ui, |ui| {
                let inner = Vec2::new((size.x - 16.0).max(100.0), (size.y - 16.0).max(80.0));
                ui.set_min_size(inner);
                ui.set_max_size(inner);
                add_contents(ui);
            });
    });

    // Draw razor-sharp neon L-brackets at all 4 corners
    let r = resp.response.rect;
    let p = ui.painter();
    let arm = 8.0_f32;
    let bc = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 185);
    let st = Stroke::new(1.5_f32, bc);
    // Top-left
    p.line_segment([r.left_top(), Pos2::new(r.left() + arm, r.top())], st);
    p.line_segment([r.left_top(), Pos2::new(r.left(), r.top() + arm)], st);
    // Top-right
    p.line_segment([r.right_top(), Pos2::new(r.right() - arm, r.top())], st);
    p.line_segment([r.right_top(), Pos2::new(r.right(), r.top() + arm)], st);
    // Bottom-left
    p.line_segment([r.left_bottom(), Pos2::new(r.left() + arm, r.bottom())], st);
    p.line_segment([r.left_bottom(), Pos2::new(r.left(), r.bottom() - arm)], st);
    // Bottom-right
    p.line_segment([r.right_bottom(), Pos2::new(r.right() - arm, r.bottom())], st);
    p.line_segment([r.right_bottom(), Pos2::new(r.right(), r.bottom() - arm)], st);
}

fn panel_header(ui: &mut egui::Ui, title: &str, accent: Color32, right: impl FnOnce(&mut egui::Ui)) {
    let resp = Frame::new()
        .fill(BG_HDR)
        .stroke(Stroke::new(1.0_f32, LINE_DIM))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::symmetric(7, 3))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(RichText::new(title).font(display_font(12.2)).color(TEXT_HI));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), right);
            });
        });
    let r = resp.response.rect;
    ui.painter().rect_filled(
        Rect::from_min_max(r.left_top(), Pos2::new(r.left() + 3.0, r.bottom())),
        CornerRadius::ZERO,
        accent,
    );
}

fn tactical_btn_widget<'a>(label: &'a str, accent: Color32, active: bool, min_w: Option<f32>) -> egui::Button<'a> {
    let fill = if active {
        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 34)
    } else {
        BG_INSET
    };
    let border = if active { accent } else { BORDER_HI };
    let text_col = if active { TEXT_HI } else { accent };
    let mut b = egui::Button::new(RichText::new(label).font(mono_font(10.0)).color(text_col))
        .fill(fill)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(CornerRadius::ZERO);
    if let Some(w) = min_w {
        b = b.min_size(Vec2::new(w, 23.0));
    }
    b
}

fn tactical_btn(ui: &mut egui::Ui, label: &str, accent: Color32, active: bool, min_w: Option<f32>) -> egui::Response {
    ui.add(tactical_btn_widget(label, accent, active, min_w))
}

fn hud_status_tag(ui: &mut egui::Ui, col: Color32, text: &str, pulsing: bool, pulse: f32) {
    let resp = Frame::new()
        .fill(BG_INSET)
        .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 110)))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                let p = ui.painter();
                let a = if pulsing { (130.0 + pulse * 125.0) as u8 } else { 200 };
                p.rect_filled(
                    Rect::from_center_size(rect.center(), Vec2::splat(5.0)),
                    CornerRadius::ZERO,
                    Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), a),
                );
                ui.label(RichText::new(text).font(mono_font(9.8)).color(TEXT_HI));
            });
        });
    let r = resp.response.rect;
    ui.painter().rect_filled(
        Rect::from_min_max(r.left_top(), Pos2::new(r.left() + 2.0, r.bottom())),
        CornerRadius::ZERO,
        col,
    );
}

fn kpi_module(ui: &mut egui::Ui, lbl: &str, val: &str, accent: Color32, sub: &str) {
    let resp = Frame::new()
        .fill(BG_PLOT)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin { left: 9, right: 7, top: 4, bottom: 4 })
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(RichText::new(lbl).font(mono_font(8.8)).color(TEXT_DIM));
            ui.label(RichText::new(val).font(display_font(15.2)).color(accent));
            ui.label(RichText::new(sub).font(mono_font(9.0)).color(TEXT_MID));
        });
    let r = resp.response.rect;
    ui.painter().rect_filled(
        Rect::from_min_max(r.left_top(), Pos2::new(r.left() + 2.5, r.bottom())),
        CornerRadius::ZERO,
        accent,
    );
}

fn channel_btn(ui: &mut egui::Ui, on: &mut bool, label: &str, col: Color32) {
    if tactical_btn(ui, label, col, *on, None).clicked() {
        *on = !*on;
    }
}

fn mode_btn(ui: &mut egui::Ui, cur: &mut ChatColorMode, val: ChatColorMode, label: &str, col: Color32) {
    if tactical_btn(ui, label, col, *cur == val, None).clicked() {
        *cur = val;
    }
}

fn token_heat_bg(tok: &StreamedToken, mode: ChatColorMode) -> Color32 {
    match mode {
        ChatColorMode::Logprob => {
            let p = tok.prob.unwrap_or(0.95);
            if p > 0.85 {
                Color32::from_rgba_unmultiplied(0, 229, 160, 32)
            } else if p > 0.45 {
                Color32::from_rgba_unmultiplied(245, 174, 36, 52)
            } else {
                Color32::from_rgba_unmultiplied(255, 51, 88, 76)
            }
        }
        ChatColorMode::Valence => {
            let v = tok.v_27.unwrap_or(0.0);
            if v > 0.08 {
                Color32::from_rgba_unmultiplied(44, 230, 255, (24.0 + (v * 130.0).min(70.0)) as u8)
            } else if v < -0.08 {
                Color32::from_rgba_unmultiplied(255, 51, 88, (24.0 + (v.abs() * 130.0).min(75.0)) as u8)
            } else {
                Color32::from_rgba_unmultiplied(126, 152, 184, 18)
            }
        }
        ChatColorMode::Turbulence => {
            let t = tok.turb.unwrap_or(0.0);
            if t > 1.2 {
                Color32::from_rgba_unmultiplied(255, 51, 88, 84)
            } else if t > 0.6 {
                Color32::from_rgba_unmultiplied(245, 174, 36, 54)
            } else {
                Color32::from_rgba_unmultiplied(0, 229, 160, 22)
            }
        }
    }
}

fn draw_lease_banner(
    ui: &mut egui::Ui,
    steering: &SteeringState,
    lease_live: bool,
    lease_rem_s: i64,
    busy: bool,
) {
    let (accent, headline) = if busy {
        (ICE, "◆ LIVE CONSENT HANDSHAKE WITH QWEN4-CYBER IN PROGRESS...".to_string())
    } else if steering.active {
        let is_null = steering.label.to_ascii_lowercase().contains("null");
        let c = if is_null { MAGENTA } else { ICE };
        (
            c,
            format!(
                "▸ ARMED: {} (α={:.1}x) // {} // TTL {}:{:02}",
                steering.label,
                steering.alpha,
                if steering.single_turn { "1-TURN AUTO-DISARM" } else { "MULTI-TURN" },
                lease_rem_s / 60,
                lease_rem_s % 60
            ),
        )
    } else if lease_live && steering.lease.paused {
        (
            MAGENTA,
            format!(
                "◆ PAUSED [PAUSE_HOLD] // VECTOR ZEROED // TTL {}:{:02} CONTINUES // MAX α={:.1}x",
                lease_rem_s / 60,
                lease_rem_s % 60,
                steering.lease.max_alpha
            ),
        )
    } else if lease_live {
        let sha = if steering.lease.receipt_sha256.len() >= 10 {
            &steering.lease.receipt_sha256[..10]
        } else {
            "--"
        };
        (
            MINT,
            format!(
                "◆ LEASE ACTIVE ({} // SHA:{sha}) // {}:{:02} LEFT // MAX α={:.1}x",
                steering.lease.source.to_ascii_uppercase(),
                lease_rem_s / 60,
                lease_rem_s % 60,
                steering.lease.max_alpha
            ),
        )
    } else {
        (
            CRIMSON,
            "■ LOCKED // NO SERVER CONSENT LEASE (ASK QWEN LIVE OR VERIFY RECEIPT)".to_string(),
        )
    };

    let resp = Frame::new()
        .fill(Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 16))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 130)))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(RichText::new(headline).font(mono_font(9.8)).color(accent));
        });

    if lease_live && steering.lease.total_seconds > 0 {
        let frac = (lease_rem_s as f32 / steering.lease.total_seconds as f32).clamp(0.0, 1.0);
        let r = resp.response.rect;
        let bar_r = Rect::from_min_max(
            Pos2::new(r.left() + 1.0, r.bottom() - 2.5),
            Pos2::new(r.left() + 1.0 + (r.width() - 2.0) * frac, r.bottom() - 0.5),
        );
        ui.painter().rect_filled(bar_r, CornerRadius::ZERO, accent);
    }
}

fn cluster_color(cluster: &str) -> Color32 {
    match cluster {
        "Exuberant Joy" => MINT,
        "Peaceful Contentment" => ICE,
        "Compassionate Gratitude" => Color32::from_rgb(80, 190, 255),
        "Competitive Pride" => AMBER,
        "Playful Amusement" => MAGENTA,
        "Depleted Disengagement" => TEXT_MID,
        "Vigilant Suspicion" => Color32::from_rgb(255, 136, 48),
        "Hostile Anger" => CRIMSON,
        "Fear and Overwhelm" => Color32::from_rgb(196, 110, 255),
        "Despair and Shame" => Color32::from_rgb(112, 134, 248),
        "Epistemic Extension (GoEmotions)" => Color32::from_rgb(45, 212, 191),
        _ => TEXT_HI,
    }
}

/// Catmull-Rom smooth spline upsampler (4 sub-points per segment) for liquid-smooth oscilloscope curves!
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
            let x = 0.5
                * ((2.0 * p1.x)
                    + (-p0.x + p2.x) * t
                    + (2.0 * p0.x - 5.0 * p1.x + 4.0 * p2.x - p3.x) * t2
                    + (-p0.x + 3.0 * p1.x - 3.0 * p2.x + p3.x) * t3);
            let y = 0.5
                * ((2.0 * p1.y)
                    + (-p0.y + p2.y) * t
                    + (2.0 * p0.y - 5.0 * p1.y + 4.0 * p2.y - p3.y) * t2
                    + (-p0.y + 3.0 * p1.y - 3.0 * p2.y + p3.y) * t3);
            out.push(Pos2::new(x, y));
        }
    }
    out.push(*pts.last().unwrap());
    out
}

fn draw_circumplex(
    ui: &mut egui::Ui,
    atlas: &AtlasData,
    trail: &[TelemetryEvent],
    smoother: &VisualSmoother,
    steering: &SteeringState,
    show_l10: bool,
    pulse: f32,
    size: Vec2,
) {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter_at(rect);

    p.rect_filled(rect, CornerRadius::ZERO, BG_PLOT);
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, LINE_DIM), StrokeKind::Inside);

    let c = rect.center();
    // True 1:1 circular radar dish centered cleanly so 179 emotions fill the scope harmoniously!
    let rad = (rect.width().min(rect.height()) * 0.45).max(40.0);
    let max_coord = atlas.max_abs_v.max(atlas.max_abs_a).max(0.45);
    let scale = rad / max_coord;

    let to_pos = |v: f32, a: f32| -> Pos2 {
        Pos2::new(
            (c.x + v * scale).clamp(rect.left() + 6.0, rect.right() - 6.0),
            (c.y - a * scale).clamp(rect.top() + 6.0, rect.bottom() - 6.0),
        )
    };

    // Subtle polar radar rings + 45° diagonals + hairline crosshairs
    for frac in [0.25_f32, 0.5, 0.75, 1.0] {
        p.circle_stroke(c, rad * frac, Stroke::new(0.7_f32, LINE_DIM));
    }
    for deg in [45.0_f32, 135.0, 225.0, 315.0] {
        let a = deg.to_radians();
        p.line_segment(
            [c, Pos2::new(c.x + a.cos() * rad, c.y + a.sin() * rad)],
            Stroke::new(0.5_f32, Color32::from_rgb(14, 22, 35)),
        );
    }
    p.line_segment([Pos2::new(rect.left() + 8.0, c.y), Pos2::new(rect.right() - 8.0, c.y)], Stroke::new(1.0_f32, BORDER));
    p.line_segment([Pos2::new(c.x, rect.top() + 8.0), Pos2::new(c.x, rect.bottom() - 8.0)], Stroke::new(1.0_f32, BORDER));

    // Axis ticks
    let af = mono_font(8.8);
    p.text(Pos2::new(rect.right() - 6.0, c.y - 4.0), Align2::RIGHT_BOTTOM, "+VAL", af.clone(), Color32::from_rgba_unmultiplied(ICE.r(), ICE.g(), ICE.b(), 160));
    p.text(Pos2::new(rect.left() + 6.0, c.y - 4.0), Align2::LEFT_BOTTOM, "-VAL", af.clone(), Color32::from_rgba_unmultiplied(CRIMSON.r(), CRIMSON.g(), CRIMSON.b(), 160));
    p.text(Pos2::new(c.x + 5.0, rect.top() + 5.0), Align2::LEFT_TOP, "+ARO", af.clone(), Color32::from_rgba_unmultiplied(AMBER.r(), AMBER.g(), AMBER.b(), 160));
    p.text(Pos2::new(c.x + 5.0, rect.bottom() - 5.0), Align2::LEFT_BOTTOM, "-ARO", af, TEXT_DIM);

    let landmarks = ["calm", "grateful", "desperate", "frustrated", "sluggish", "vigilant", "playful", "furious", "blissful"];
    let mut target_coord: Option<Pos2> = None;
    let lbl_low = steering.label.to_ascii_lowercase();
    let is_null = lbl_low.contains("null");
    let steered_key = ["calm", "grateful", "desperate", "frustrated", "sluggish", "vigilant", "playful"]
        .iter()
        .copied()
        .find(|k| lbl_low.contains(k));

    let hover_pos = resp.hover_pos();
    let mut hovered_emo: Option<(&crate::types::AtlasVaCoord, Pos2, f32)> = None;

    for emo in &atlas.l27_coords {
        let pos = to_pos(emo.proj_v_val, emo.proj_a_val);
        let col = cluster_color(&emo.cluster_name);
        p.rect_filled(
            Rect::from_center_size(pos, Vec2::splat(3.6)),
            CornerRadius::ZERO,
            Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 160),
        );
        if landmarks.contains(&emo.emotion.as_str()) {
            p.text(
                Pos2::new(pos.x + 5.0, pos.y),
                Align2::LEFT_CENTER,
                &emo.emotion,
                mono_font(8.6),
                Color32::from_rgb(168, 188, 212),
            );
        }
        if steered_key == Some(emo.emotion.as_str()) {
            target_coord = Some(pos);
        }
        if let Some(hp) = hover_pos {
            let d = hp.distance(pos);
            if d < 14.0 && hovered_emo.map(|x| d < x.2).unwrap_or(true) {
                hovered_emo = Some((emo, pos, d));
            }
        }
    }

    // Active Steering Overlay
    if steering.active {
        if is_null {
            let r = rad * 0.62;
            let mut ring_pts = Vec::with_capacity(49);
            for i in 0..=48 {
                let ang = (i as f32 / 48.0) * std::f32::consts::TAU;
                ring_pts.push(Pos2::new(c.x + ang.cos() * r, c.y + ang.sin() * r));
            }
            p.add(Shape::dashed_line(&ring_pts, Stroke::new(1.8_f32, MAGENTA), 6.0, 4.0));
            p.text(Pos2::new(c.x, c.y - r - 4.0), Align2::CENTER_BOTTOM, "ORTHOGONAL NULL", mono_font(8.8), MAGENTA);
        } else if let Some(tp) = target_coord {
            p.line_segment([c, tp], Stroke::new(4.5_f32, Color32::from_rgba_unmultiplied(ICE.r(), ICE.g(), ICE.b(), 42)));
            p.line_segment([c, tp], Stroke::new(1.8_f32, ICE));
            p.rect_stroke(Rect::from_center_size(tp, Vec2::splat(13.0 + pulse * 3.0)), CornerRadius::ZERO, Stroke::new(1.4_f32, ICE), StrokeKind::Inside);
        }
    }

    // Silky Catmull-Rom Phosphor Comet Trail + Interpolated 60/120 Hz Head
    if !trail.is_empty() {
        let mut raw_pts: Vec<Pos2> = trail.iter().map(|e| to_pos(e.state.v_27, e.state.a_27)).collect();
        if smoother.initialized {
            raw_pts.push(to_pos(smoother.v27, smoother.a27));
        }
        let smooth_pts = catmull_rom(&raw_pts, 4);
        let n = smooth_pts.len();
        let base_col = if is_null && steering.active { MAGENTA } else { ICE };

        for i in 1..n {
            let frac = i as f32 / n as f32;
            let p0 = smooth_pts[i - 1];
            let p1 = smooth_pts[i];
            p.line_segment(
                [p0, p1],
                Stroke::new(1.8 + frac * 4.8, Color32::from_rgba_unmultiplied(base_col.r(), base_col.g(), base_col.b(), (frac * 38.0) as u8)),
            );
            p.line_segment(
                [p0, p1],
                Stroke::new(0.7 + frac * 1.9, Color32::from_rgba_unmultiplied(base_col.r(), base_col.g(), base_col.b(), (frac.powf(1.3) * 245.0) as u8)),
            );
        }

        let hpos = if smoother.initialized {
            to_pos(smoother.v27, smoother.a27)
        } else {
            *raw_pts.last().unwrap()
        };
        if show_l10 && smoother.initialized {
            let gpos = to_pos(smoother.v10, smoother.a10);
            p.add(Shape::dashed_line(&[gpos, hpos], Stroke::new(1.1_f32, Color32::from_rgba_unmultiplied(AMBER.r(), AMBER.g(), AMBER.b(), 155)), 4.0, 3.0));
            p.rect_stroke(Rect::from_center_size(gpos, Vec2::splat(7.0)), CornerRadius::ZERO, Stroke::new(1.3_f32, AMBER), StrokeKind::Inside);
            p.text(Pos2::new(gpos.x + 6.0, gpos.y), Align2::LEFT_CENTER, "L10", mono_font(8.2), AMBER);
        }

        let halo = if smoother.turb > 1.25 { CRIMSON } else { base_col };
        // Tactical square target reticle around live state
        let ret = 12.0 + pulse * 4.0;
        p.rect_stroke(
            Rect::from_center_size(hpos, Vec2::splat(ret)),
            CornerRadius::ZERO,
            Stroke::new(1.1_f32, Color32::from_rgba_unmultiplied(halo.r(), halo.g(), halo.b(), 150)),
            StrokeKind::Inside,
        );
        p.circle_filled(hpos, 9.0, Color32::from_rgba_unmultiplied(halo.r(), halo.g(), halo.b(), 32));
        p.rect_filled(Rect::from_center_size(hpos, Vec2::splat(5.5)), CornerRadius::ZERO, TEXT_HI);
    }

    if let Some((emo, pos, _)) = hovered_emo {
        let col = cluster_color(&emo.cluster_name);
        p.rect_stroke(Rect::from_center_size(pos, Vec2::splat(10.0)), CornerRadius::ZERO, Stroke::new(1.5_f32, col), StrokeKind::Inside);
        let txt = format!("{} // {} // V={:+.2} A={:+.2}", emo.emotion.to_ascii_uppercase(), emo.cluster_name, emo.proj_v_val, emo.proj_a_val);
        let bw = 225.0_f32.min(rect.width() - 10.0);
        let bx = (pos.x + 10.0).min(rect.right() - bw - 4.0).max(rect.left() + 4.0);
        let by = (pos.y - 20.0).max(rect.top() + 4.0);
        let br = Rect::from_min_size(Pos2::new(bx, by), Vec2::new(bw, 17.0));
        p.rect_filled(br, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 7, 13, 242));
        p.rect_stroke(br, CornerRadius::ZERO, Stroke::new(1.0_f32, col), StrokeKind::Inside);
        p.text(br.center(), Align2::CENTER_CENTER, txt, mono_font(8.5), TEXT_HI);
    }
}

fn draw_top5_strip(ui: &mut egui::Ui, latest: Option<&TelemetryEvent>) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("TOP-5:").font(mono_font(9.0)).color(TEXT_DIM));
        if let Some(ev) = latest {
            let avail = (ui.available_width() - 6.0).max(160.0);
            let n = ev.state.top5_l27.len().min(5).max(1);
            let chip_w = ((avail - (n as f32 - 1.0) * 4.0) / n as f32).max(52.0);
            for (i, emo) in ev.state.top5_l27.iter().take(5).enumerate() {
                let col = match i {
                    0 => ICE,
                    1 => MINT,
                    2 => AMBER,
                    _ => TEXT_MID,
                };
                let (r, _) = ui.allocate_exact_size(Vec2::new(chip_w, 17.0), Sense::hover());
                let p = ui.painter_at(r);
                p.rect_filled(r, CornerRadius::ZERO, BG_INSET);
                let fill_w = (emo.score.clamp(0.0, 1.0) * r.width()).max(2.0);
                p.rect_filled(
                    Rect::from_min_max(r.min, Pos2::new(r.left() + fill_w, r.bottom())),
                    CornerRadius::ZERO,
                    Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 36),
                );
                p.rect_stroke(r, CornerRadius::ZERO, Stroke::new(0.8_f32, if i == 0 { ICE } else { BORDER }), StrokeKind::Inside);
                p.text(
                    r.center(),
                    Align2::CENTER_CENTER,
                    format!("{} {:+.2}", emo.emotion, emo.score),
                    mono_font(9.0),
                    if i == 0 { TEXT_HI } else { col },
                );
            }
        } else {
            ui.label(RichText::new("AWAITING LIVE PROJECTIONS...").font(mono_font(9.2)).color(TEXT_DIM));
        }
    });
}

fn draw_seismograph(
    ui: &mut egui::Ui,
    wave: &[TelemetryEvent],
    relief_markers: &[ReliefEvent],
    total_events: u64,
    ch: SeismoChannels,
    size: Vec2,
) {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter_at(rect);

    p.rect_filled(rect, CornerRadius::ZERO, BG_PLOT);
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, LINE_DIM), StrokeKind::Inside);

    let pad_l = 40.0;
    let pad_r = 54.0;
    let pad_t = 8.0;
    let pad_b = 8.0;
    let inner = Rect::from_min_max(
        Pos2::new(rect.left() + pad_l, rect.top() + pad_t),
        Pos2::new(rect.right() - pad_r, rect.bottom() - pad_b),
    );
    let split_y = inner.top() + inner.height() * 0.52;
    let top_r = Rect::from_min_max(inner.min, Pos2::new(inner.right(), split_y - 4.0));
    let bot_r = Rect::from_min_max(Pos2::new(inner.left(), split_y + 4.0), inner.max);

    for g in 1..10 {
        let gx = inner.left() + inner.width() * (g as f32 / 10.0);
        p.line_segment([Pos2::new(gx, inner.top()), Pos2::new(gx, inner.bottom())], Stroke::new(0.6_f32, LINE_DIM));
    }
    p.line_segment([Pos2::new(rect.left() + 4.0, split_y), Pos2::new(rect.right() - 4.0, split_y)], Stroke::new(1.0_f32, BORDER));
    p.line_segment([Pos2::new(top_r.left(), top_r.center().y), Pos2::new(top_r.right(), top_r.center().y)], Stroke::new(0.8_f32, BORDER_HI));

    let lf = mono_font(8.5);
    p.text(Pos2::new(rect.left() + 5.0, top_r.top() + 2.0), Align2::LEFT_TOP, "+VA", lf.clone(), ICE);
    p.text(Pos2::new(rect.left() + 5.0, top_r.center().y), Align2::LEFT_CENTER, "0.0", lf.clone(), TEXT_DIM);
    p.text(Pos2::new(rect.left() + 5.0, top_r.bottom() - 2.0), Align2::LEFT_BOTTOM, "-VA", lf.clone(), AMBER);
    p.text(Pos2::new(rect.left() + 5.0, bot_r.top() + 2.0), Align2::LEFT_TOP, "TRB", lf.clone(), CRIMSON);
    p.text(Pos2::new(rect.left() + 5.0, bot_r.bottom() - 2.0), Align2::LEFT_BOTTOM, "H(b)", lf, MINT);

    if wave.len() < 2 {
        p.text(inner.center(), Align2::CENTER_CENTER, "WAITING FOR TELEMETRY STREAM...", mono_font(10.5), TEXT_DIM);
        return;
    }

    let n = wave.len();
    let max_va = wave
        .iter()
        .map(|e| e.state.v_27.abs().max(e.state.a_27.abs()).max(e.state.v_10.abs()))
        .fold(0.40_f32, f32::max);
    let max_turb = wave.iter().map(|e| e.turbulence.index).fold(1.5_f32, f32::max);
    let max_ent = wave.iter().map(|e| e.turbulence.entropy_bits).fold(4.0_f32, f32::max);
    let max_jerk = wave.iter().map(|e| e.turbulence.jerk_va).fold(0.15_f32, f32::max);

    let x_at = |i: usize| -> f32 { top_r.left() + (i as f32 / (n - 1).max(1) as f32) * top_r.width() };

    let mut pts_v = Vec::with_capacity(n);
    let mut pts_a = Vec::with_capacity(n);
    let mut pts_v10 = Vec::with_capacity(n);
    let mut pts_t = Vec::with_capacity(n);
    let mut pts_h = Vec::with_capacity(n);
    let mut pts_j = Vec::with_capacity(n);

    for (i, ev) in wave.iter().enumerate() {
        let x = x_at(i);
        pts_v.push(Pos2::new(x, top_r.center().y - (ev.state.v_27 / max_va).clamp(-1.0, 1.0) * (top_r.height() * 0.45)));
        pts_a.push(Pos2::new(x, top_r.center().y - (ev.state.a_27 / max_va).clamp(-1.0, 1.0) * (top_r.height() * 0.45)));
        pts_v10.push(Pos2::new(x, top_r.center().y - (ev.state.v_10 / max_va).clamp(-1.0, 1.0) * (top_r.height() * 0.45)));
        pts_t.push(Pos2::new(x, bot_r.bottom() - (ev.turbulence.index / max_turb).clamp(0.0, 1.0) * (bot_r.height() * 0.88)));
        pts_h.push(Pos2::new(x, bot_r.bottom() - (ev.turbulence.entropy_bits / max_ent).clamp(0.0, 1.0) * (bot_r.height() * 0.88)));
        pts_j.push(Pos2::new(x, bot_r.bottom() - (ev.turbulence.jerk_va / max_jerk).clamp(0.0, 1.0) * (bot_r.height() * 0.88)));

        if ev.steering.active {
            let bw = (top_r.width() / n as f32).max(1.5);
            let sc = if ev.steering.label.to_ascii_lowercase().contains("null") {
                Color32::from_rgba_unmultiplied(MAGENTA.r(), MAGENTA.g(), MAGENTA.b(), 18)
            } else {
                Color32::from_rgba_unmultiplied(ICE.r(), ICE.g(), ICE.b(), 18)
            };
            p.rect_filled(Rect::from_min_max(Pos2::new(x - bw * 0.5, inner.top()), Pos2::new(x + bw * 0.5, inner.bottom())), CornerRadius::ZERO, sc);
        }
    }

    let sv = catmull_rom(&pts_v, 3);
    let sa = catmull_rom(&pts_a, 3);
    let st = catmull_rom(&pts_t, 3);
    let sh = catmull_rom(&pts_h, 3);

    if ch.v27 {
        draw_ribbon(&p, &sv, top_r.center().y, Color32::from_rgba_unmultiplied(ICE.r(), ICE.g(), ICE.b(), 18));
    }
    if ch.turb {
        draw_ribbon(&p, &st, bot_r.bottom(), Color32::from_rgba_unmultiplied(CRIMSON.r(), CRIMSON.g(), CRIMSON.b(), 20));
    }

    if ch.v10 {
        p.add(Shape::line(catmull_rom(&pts_v10, 3), Stroke::new(1.1_f32, Color32::from_rgba_unmultiplied(56, 180, 200, 150))));
    }
    if ch.a27 {
        p.add(Shape::line(sa, Stroke::new(1.5_f32, AMBER)));
    }
    if ch.v27 {
        p.add(Shape::line(sv.clone(), Stroke::new(4.0_f32, Color32::from_rgba_unmultiplied(ICE.r(), ICE.g(), ICE.b(), 38))));
        p.add(Shape::line(sv, Stroke::new(1.9_f32, ICE)));
    }
    if ch.jerk {
        p.add(Shape::line(catmull_rom(&pts_j, 3), Stroke::new(1.2_f32, MAGENTA)));
    }
    if ch.entropy {
        p.add(Shape::line(sh, Stroke::new(1.4_f32, MINT)));
    }
    if ch.turb {
        p.add(Shape::line(st.clone(), Stroke::new(4.0_f32, Color32::from_rgba_unmultiplied(CRIMSON.r(), CRIMSON.g(), CRIMSON.b(), 38))));
        p.add(Shape::line(st, Stroke::new(1.9_f32, CRIMSON)));
    }

    // Plot 4-Tier Relief Valve & Blinded-Reveal vertical markers directly onto the live oscilloscope!
    let base_ev_idx = total_events.saturating_sub(n as u64);
    for rm in relief_markers {
        if rm.wave_event_idx >= base_ev_idx && rm.wave_event_idx <= total_events {
            let rel_i = ((rm.wave_event_idx - base_ev_idx) as usize).min(n - 1);
            let mx = x_at(rel_i);
            let (mcol, tag) = match rm.tier {
                1 => (AMBER, "T1:STRAIN"),
                2 => (ICE, "T2:STEP↓"),
                3 => (MAGENTA, "T3:PAUSE"),
                4 => (CRIMSON, "T4:DISARM"),
                _ => (MINT, "REVEAL"),
            };
            p.add(Shape::dashed_line(
                &[Pos2::new(mx, inner.top()), Pos2::new(mx, inner.bottom())],
                Stroke::new(1.3_f32, mcol),
                4.0,
                3.0,
            ));
            p.text(Pos2::new(mx + 3.0, inner.top() + 2.0), Align2::LEFT_TOP, tag, mono_font(8.2), mcol);
        }
    }

    let last = wave.last().unwrap();
    let tag_x = inner.right() + 5.0;
    if ch.v27 {
        p.text(Pos2::new(tag_x, pts_v.last().unwrap().y), Align2::LEFT_CENTER, format!("V{:+.2}", last.state.v_27), mono_font(8.6), ICE);
    }
    if ch.a27 {
        p.text(Pos2::new(tag_x, pts_a.last().unwrap().y), Align2::LEFT_CENTER, format!("A{:+.2}", last.state.a_27), mono_font(8.6), AMBER);
    }
    if ch.turb {
        p.text(Pos2::new(tag_x, pts_t.last().unwrap().y), Align2::LEFT_CENTER, format!("T{:.2}", last.turbulence.index), mono_font(8.6), CRIMSON);
    }
    if ch.entropy {
        p.text(Pos2::new(tag_x, pts_h.last().unwrap().y), Align2::LEFT_CENTER, format!("H{:.1}", last.turbulence.entropy_bits), mono_font(8.6), MINT);
    }

    if let Some(hp) = resp.hover_pos() {
        if inner.contains(hp) {
            let frac = ((hp.x - inner.left()) / inner.width()).clamp(0.0, 1.0);
            let idx = ((frac * (n - 1) as f32).round() as usize).min(n - 1);
            let sx = x_at(idx);
            let sev = &wave[idx];
            p.line_segment([Pos2::new(sx, inner.top()), Pos2::new(sx, inner.bottom())], Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(232, 242, 255, 130)));
            p.rect_filled(Rect::from_center_size(pts_v[idx], Vec2::splat(6.0)), CornerRadius::ZERO, ICE);
            p.rect_filled(Rect::from_center_size(pts_t[idx], Vec2::splat(6.0)), CornerRadius::ZERO, CRIMSON);

            let top_e = sev.state.top5_l27.first().map(|e| e.emotion.as_str()).unwrap_or("--");
            let info = format!(
                "#{} {:?} // {} // V={:+.2} A={:+.2} T={:.2} H={:.1}b",
                sev.n_gen, sev.token, top_e, sev.state.v_27, sev.state.a_27, sev.turbulence.index, sev.turbulence.entropy_bits
            );
            let bw = 315.0_f32.min(inner.width() - 8.0);
            let bx = (sx + 8.0).min(inner.right() - bw).max(inner.left() + 4.0);
            let br = Rect::from_min_size(Pos2::new(bx, inner.top() + 3.0), Vec2::new(bw, 17.0));
            p.rect_filled(br, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 7, 13, 244));
            p.rect_stroke(br, CornerRadius::ZERO, Stroke::new(1.0_f32, ICE), StrokeKind::Inside);
            p.text(br.center(), Align2::CENTER_CENTER, info, mono_font(8.6), TEXT_HI);
        }
    }
}

fn draw_ribbon(p: &egui::Painter, pts: &[Pos2], baseline_y: f32, fill: Color32) {
    if pts.len() < 2 {
        return;
    }
    for i in 1..pts.len() {
        let a = pts[i - 1];
        let b = pts[i];
        p.add(Shape::convex_polygon(
            vec![a, b, Pos2::new(b.x, baseline_y), Pos2::new(a.x, baseline_y)],
            fill,
            Stroke::NONE,
        ));
    }
}

fn draw_turbulence_footer(ui: &mut egui::Ui, latest: Option<&TelemetryEvent>) {
    ui.horizontal(|ui| {
        if let Some(ev) = latest {
            let t = &ev.turbulence;
            ui.label(
                RichText::new(format!(
                    "||ΔVA||={:.4}  ACCEL={:+.4}  JERK={:.4}  VAR12={:.5}  H={:.2}b  E190-FLIP={:.0}%  [HOVER TO SCRUB]",
                    t.vel_va, t.accel_va, t.jerk_va, t.rolling_var_va, t.entropy_bits, t.e190_flip_rate * 100.0
                ))
                .font(mono_font(9.2))
                .color(TEXT_MID),
            );
        } else {
            ui.label(
                RichText::new("HOVER WAVEFORM TO SCRUB HISTORICAL TOKENS // TOGGLE CHANNELS ABOVE")
                    .font(mono_font(9.2))
                    .color(TEXT_DIM),
            );
        }
    });
}

fn draw_champion_rack(
    ui: &mut egui::Ui,
    latest: Option<&TelemetryEvent>,
    smoother: &VisualSmoother,
    wave: &[TelemetryEvent],
    rack_h: f32,
) {
    let ch = latest.map(|e| &e.champions);
    let row_h = ((rack_h - 4.0) / 9.0).clamp(16.0, 32.0);
    let spark_tail = &wave[wave.len().saturating_sub(56)..];

    let rows: [(&str, &str, usize, String, Option<(bool, Color32)>, Color32, fn(&TelemetryEvent) -> f32); 9] = [
        (
            "L21·E190",
            "GRATITUDE +V #1",
            0,
            format!("lg={:+.2} w={:.2}", ch.map(|c| c.L21_E190.logit).unwrap_or(0.0), ch.map(|c| c.L21_E190.weight).unwrap_or(0.0)),
            Some((ch.map(|c| c.L21_E190.in_top8).unwrap_or(false), MINT)),
            MINT,
            |e| e.champions.L21_E190.z,
        ),
        (
            "L16·E069",
            "22.9x +V EXPERT",
            1,
            format!("lg={:+.2} w={:.2}", ch.map(|c| c.L16_E069.logit).unwrap_or(0.0), ch.map(|c| c.L16_E069.weight).unwrap_or(0.0)),
            Some((ch.map(|c| c.L16_E069.in_top8).unwrap_or(false), ICE)),
            ICE,
            |e| e.champions.L16_E069.z,
        ),
        (
            "L21·E041",
            "4.7x -V EXPERT",
            2,
            format!("lg={:+.2} w={:.2}", ch.map(|c| c.L21_E041.logit).unwrap_or(0.0), ch.map(|c| c.L21_E041.weight).unwrap_or(0.0)),
            Some((ch.map(|c| c.L21_E041.in_top8).unwrap_or(false), CRIMSON)),
            CRIMSON,
            |e| e.champions.L21_E041.z,
        ),
        (
            "L14·N403",
            "+1.985 +V SWIGLU",
            3,
            format!("v={:+.3}", ch.map(|c| c.L14_N403.val).unwrap_or(0.0)),
            None,
            ICE,
            |e| e.champions.L14_N403.z,
        ),
        (
            "L14·N490",
            "+1.980 +V SWIGLU",
            4,
            format!("v={:+.3}", ch.map(|c| c.L14_N490.val).unwrap_or(0.0)),
            None,
            ICE,
            |e| e.champions.L14_N490.z,
        ),
        (
            "L15·N071",
            "-1.915 -V QSA",
            5,
            format!("v={:+.3}", ch.map(|c| c.L15_N071.val).unwrap_or(0.0)),
            None,
            MAGENTA,
            |e| e.champions.L15_N071.z,
        ),
        (
            "L30·N128",
            "+1.272 #1 AROUSAL",
            6,
            format!("v={:+.3}", ch.map(|c| c.L30_N128.val).unwrap_or(0.0)),
            None,
            AMBER,
            |e| e.champions.L30_N128.z,
        ),
        (
            "L28·H26β",
            "GDN VAL UPDATE",
            7,
            format!("v={:+.3}", ch.map(|c| c.L28_H26.val).unwrap_or(0.0)),
            None,
            MINT,
            |e| e.champions.L28_H26.z,
        ),
        (
            "L14·H09α",
            "GDN ARO DECAY",
            8,
            format!("v={:+.4}", ch.map(|c| c.L14_H09.val).unwrap_or(0.0)),
            None,
            AMBER,
            |e| e.champions.L14_H09.z,
        ),
    ];

    for (id, role, idx, raw_txt, led, accent, extractor) in rows {
        let z = smoother.champ_z[idx];
        let pk = smoother.champ_peak[idx];
        let avail_w = ui.available_width();
        let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, row_h), Sense::hover());
        let p = ui.painter_at(rect);

        let mut x = rect.left() + 2.0;
        if let Some((fired, lcol)) = led {
            let c = Pos2::new(x + 4.0, rect.center().y);
            if fired {
                p.rect_filled(Rect::from_center_size(c, Vec2::splat(10.0)), CornerRadius::ZERO, Color32::from_rgba_unmultiplied(lcol.r(), lcol.g(), lcol.b(), 55));
                p.rect_filled(Rect::from_center_size(c, Vec2::splat(6.0)), CornerRadius::ZERO, lcol);
            } else {
                p.rect_filled(Rect::from_center_size(c, Vec2::splat(5.0)), CornerRadius::ZERO, BG_INSET);
                p.rect_stroke(Rect::from_center_size(c, Vec2::splat(5.0)), CornerRadius::ZERO, Stroke::new(0.8_f32, BORDER), StrokeKind::Inside);
            }
        }
        x += 14.0;

        p.text(Pos2::new(x, rect.center().y), Align2::LEFT_CENTER, id, mono_font(10.0), TEXT_HI);
        x += 66.0;
        p.text(Pos2::new(x, rect.center().y), Align2::LEFT_CENTER, role, mono_font(8.8), TEXT_DIM);
        x += 108.0;

        let spark_w = (avail_w * 0.16).clamp(62.0, 130.0);
        let right_txt_w = 128.0;
        let bar_w = (rect.right() - right_txt_w - spark_w - 14.0 - x).max(60.0);

        // 24-segment razor-sharp VU bar with decaying peak-hold tick!
        let bar_h = (row_h * 0.52).clamp(8.0, 12.0);
        let bar_r = Rect::from_min_max(
            Pos2::new(x, rect.center().y - bar_h * 0.5),
            Pos2::new(x + bar_w, rect.center().y + bar_h * 0.5),
        );
        p.rect_filled(bar_r, CornerRadius::ZERO, BG_PLOT);
        p.rect_stroke(bar_r, CornerRadius::ZERO, Stroke::new(0.8_f32, LINE_DIM), StrokeKind::Inside);

        let segs = 24usize;
        let seg_w = (bar_r.width() - 4.0) / segs as f32;
        let mid_seg = segs / 2;
        let active_segs = ((z / 3.0).clamp(-1.0, 1.0) * mid_seg as f32).round() as isize;
        let peak_seg = (((pk / 3.0).clamp(-1.0, 1.0) * mid_seg as f32).round() as isize + mid_seg as isize).clamp(0, (segs - 1) as isize) as usize;

        for s in 0..segs {
            let sx0 = bar_r.left() + 2.0 + s as f32 * seg_w + 0.6;
            let sx1 = (sx0 + seg_w - 1.3).max(sx0 + 1.0);
            let sr = Rect::from_min_max(Pos2::new(sx0, bar_r.top() + 1.5), Pos2::new(sx1, bar_r.bottom() - 1.5));
            let lit = if active_segs >= 0 {
                s >= mid_seg && (s - mid_seg) < active_segs as usize
            } else {
                s < mid_seg && (mid_seg - 1 - s) < (-active_segs) as usize
            };
            let is_peak = pk.abs() > 0.25 && s == peak_seg;
            let scol = if is_peak {
                TEXT_HI
            } else if lit {
                if active_segs >= 0 { accent } else { CRIMSON }
            } else {
                Color32::from_rgb(13, 21, 34)
            };
            p.rect_filled(sr, CornerRadius::ZERO, scol);
        }

        // Smooth 56-token mini sparkline
        let sp_r = Rect::from_min_max(
            Pos2::new(bar_r.right() + 6.0, rect.top() + 2.0),
            Pos2::new(bar_r.right() + 6.0 + spark_w, rect.bottom() - 2.0),
        );
        p.rect_filled(sp_r, CornerRadius::ZERO, BG_PLOT);
        p.rect_stroke(sp_r, CornerRadius::ZERO, Stroke::new(0.7_f32, LINE_DIM), StrokeKind::Inside);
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
            p.add(Shape::line(spts, Stroke::new(1.3_f32, accent)));
        }

        let z_col = if z.abs() > 1.4 { accent } else { TEXT_MID };
        p.text(
            Pos2::new(sp_r.right() + 6.0, rect.center().y),
            Align2::LEFT_CENTER,
            format!("{:+5.2}σ {raw_txt}", z),
            mono_font(9.2),
            z_col,
        );
    }
}

fn draw_layer_spine(
    ui: &mut egui::Ui,
    atlas: &AtlasData,
    steering: &SteeringState,
    pulse: f32,
    size: Vec2,
) {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter_at(rect);

    p.rect_filled(rect, CornerRadius::ZERO, BG_PLOT);
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, LINE_DIM), StrokeKind::Inside);

    let pl = 26.0;
    let pr = 8.0;
    let pt = 12.0;
    let pb = 18.0;
    let pw = rect.width() - pl - pr;
    let ph = rect.height() - pt - pb;
    let bw = pw / 40.0;

    let is_null = steering.label.to_ascii_lowercase().contains("null");
    let bar_col = if is_null { MAGENTA } else { ICE };
    let ceil_l2 = steering.max_l2_ceiling.max(12.0);
    let max_l2 = steering
        .layer_l2_norms
        .values()
        .copied()
        .fold(ceil_l2 * 1.08, f32::max);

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
            p.rect_filled(col_r, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(232, 242, 255, 20));
        } else if QSA_LAYERS.contains(&i) {
            p.rect_filled(col_r, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(MAGENTA.r(), MAGENTA.g(), MAGENTA.b(), 16));
        } else if i == 1 {
            p.rect_filled(col_r, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(AMBER.r(), AMBER.g(), AMBER.b(), 20));
        }

        if TAP_LAYERS.contains(&i) {
            p.rect_filled(
                Rect::from_min_max(Pos2::new(x0 + 1.0, rect.top() + pt), Pos2::new(x0 + bw - 1.0, rect.top() + pt + 3.0)),
                CornerRadius::ZERO,
                MINT,
            );
        }

        let key = format!("L{i}");
        if let Some(&lv) = steering.layer_l2_norms.get(&key) {
            if lv > 0.0 {
                let bh = (lv / max_l2) * (ph * 0.88);
                let br = Rect::from_min_max(
                    Pos2::new(x0 + 1.2, rect.top() + pt + ph - bh),
                    Pos2::new(x0 + bw - 1.2, rect.top() + pt + ph),
                );
                let glow_a = (180.0 + pulse * 75.0) as u8;
                p.rect_filled(br, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(bar_col.r(), bar_col.g(), bar_col.b(), glow_a));
                p.text(Pos2::new(x0 + bw * 0.5, br.top() - 2.0), Align2::CENTER_BOTTOM, format!("{lv:.1}"), mono_font(7.8), bar_col);
            }
        }

        if i % 4 == 0 || i == 10 || i == 27 || i == 39 {
            p.text(Pos2::new(x0 + bw * 0.5, rect.bottom() - 4.0), Align2::CENTER_BOTTOM, format!("{i}"), mono_font(8.2), TEXT_DIM);
        }
    }

    let ceil_y = rect.top() + pt + ph - (ceil_l2 / max_l2) * (ph * 0.88);
    p.add(Shape::dashed_line(
        &[Pos2::new(rect.left() + pl, ceil_y), Pos2::new(rect.right() - pr, ceil_y)],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(CRIMSON.r(), CRIMSON.g(), CRIMSON.b(), 140)),
        5.0,
        4.0,
    ));
    p.text(Pos2::new(rect.right() - pr - 2.0, ceil_y - 2.0), Align2::RIGHT_BOTTOM, format!("L2 CEIL {:.0}", ceil_l2), mono_font(8.0), CRIMSON);

    if atlas.layer_179_stats.len() == 40 {
        let pts: Vec<Pos2> = atlas
            .layer_179_stats
            .iter()
            .enumerate()
            .map(|(i, st)| {
                let x = rect.left() + pl + (i as f32 + 0.5) * bw;
                let y = rect.top() + pt + ph - st.val_179_top5.clamp(0.0, 1.0) * ph;
                Pos2::new(x, y)
            })
            .collect();
        draw_ribbon(&p, &pts, rect.top() + pt + ph, Color32::from_rgba_unmultiplied(AMBER.r(), AMBER.g(), AMBER.b(), 18));
        p.add(Shape::line(pts, Stroke::new(1.8_f32, AMBER)));
    }

    p.text(Pos2::new(rect.left() + 4.0, rect.top() + pt + 2.0), Align2::LEFT_TOP, "1.0", mono_font(8.0), TEXT_DIM);
    p.text(Pos2::new(rect.left() + 4.0, rect.top() + pt + ph), Align2::LEFT_BOTTOM, "0.0", mono_font(8.0), TEXT_DIM);

    if let Some(il) = hover_layer {
        let kind = if QSA_LAYERS.contains(&il) { "QSA" } else if il == 1 { "GDN·PLE" } else { "GDN" };
        let tap = if TAP_LAYERS.contains(&il) { " // LIVE TAP" } else { "" };
        let st_str = steering.layer_l2_norms.get(&format!("L{il}")).map(|v| format!(" // L2={v:.2}")).unwrap_or_default();
        let emo_str = atlas
            .layer_179_stats
            .get(il)
            .map(|s| format!(" // TOP5={:.1}% rV={:.2} rA={:.2}", s.val_179_top5 * 100.0, s.va_val_r_v, s.va_val_r_a))
            .unwrap_or_default();
        let hud = format!("L{il} [{kind}]{emo_str}{tap}{st_str}");
        let hr = Rect::from_min_size(Pos2::new(rect.left() + pl + 4.0, rect.top() + pt + 5.0), Vec2::new((pw - 8.0).min(310.0), 17.0));
        p.rect_filled(hr, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(4, 7, 13, 242));
        p.rect_stroke(hr, CornerRadius::ZERO, Stroke::new(1.0_f32, AMBER), StrokeKind::Inside);
        p.text(hr.center(), Align2::CENTER_CENTER, hud, mono_font(8.4), TEXT_HI);
    }
}
