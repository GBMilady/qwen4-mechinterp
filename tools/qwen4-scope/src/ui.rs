use crate::net::{
    spawn_chat_stream, spawn_consent_post, spawn_live_consent_handshake, spawn_steering_post,
};
use crate::types::{
    now_epoch_ms, AtlasData, ConsentInfo, GgufPair, LeaseState, ScopeState, SteeringState,
    StreamedToken, TelemetryEvent,
};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Frame, Margin, Pos2, Rect, RichText, Sense,
    Shape, Stroke, StrokeKind, Vec2,
};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

// Deep cyber-obsidian oscilloscope palette
const BG_VOID: Color32 = Color32::from_rgb(4, 6, 11);
const BG_CARD: Color32 = Color32::from_rgb(10, 15, 25);
const BG_PLOT: Color32 = Color32::from_rgb(5, 8, 15);
const BG_INSET: Color32 = Color32::from_rgb(14, 21, 36);
const BORDER: Color32 = Color32::from_rgb(28, 40, 60);
const BORDER_HI: Color32 = Color32::from_rgb(48, 68, 98);
const TEXT_HI: Color32 = Color32::from_rgb(238, 244, 252);
const TEXT_MID: Color32 = Color32::from_rgb(148, 165, 190);
const TEXT_DIM: Color32 = Color32::from_rgb(86, 104, 130);

const CYAN: Color32 = Color32::from_rgb(56, 189, 248);
const PINK: Color32 = Color32::from_rgb(244, 114, 182);
const GREEN: Color32 = Color32::from_rgb(52, 211, 153);
const AMBER: Color32 = Color32::from_rgb(251, 191, 36);
const CORAL: Color32 = Color32::from_rgb(248, 113, 113);
const VIOLET: Color32 = Color32::from_rgb(167, 139, 250);
const TEAL: Color32 = Color32::from_rgb(45, 212, 191);
const ORANGE: Color32 = Color32::from_rgb(251, 146, 60);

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
    (
        "Neutral",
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

pub struct Qwen4ScopeApp {
    pub upstream: String,
    pub atlas: AtlasData,
    pub gguf_pairs: Vec<GgufPair>,
    pub state: Arc<Mutex<ScopeState>>,
    pub repaint_ctx: Arc<Mutex<Option<egui::Context>>>,
    pub stop_flag: Arc<AtomicBool>,

    selected_pair_idx: usize,
    use_null_control: bool,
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
        apply_obsidian_theme(&cc.egui_ctx);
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
        }
    }

    fn is_demo(&self) -> bool {
        self.state.lock().map(|g| g.demo_mode).unwrap_or(false)
    }

    fn verify_receipt_lease(&self) {
        if self.is_demo() {
            if let Ok(mut g) = self.state.lock() {
                let ts = "2026-12-20T23:40:00Z".to_string();
                let mut st = g.steering.clone();
                st.lease = LeaseState {
                    active: true,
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
                g.handshake_verbatim = Some("Verified consent/phase2_qwen_consent_receipt.json (SHA-256: e8a4f2c9…)".into());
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
                let ts = "2026-12-20T23:41:00Z".to_string();
                let reply = format!(
                    "CONSENT_GRANT — Happy to test {} up to {:.1}x with single-turn auto-disarm & [DISARM_STEERING] active.",
                    pair.display_name,
                    self.alpha.max(2.0).min(3.0)
                );
                let mut st = g.steering.clone();
                st.lease = LeaseState {
                    active: true,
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
                    g.last_steering_err = Some(
                        "HTTP 403: No active server-verified consent lease (Ask Qwen or Verify Receipt first)".into(),
                    );
                    return;
                }
                if self.alpha > max_alpha + 1e-4 {
                    g.last_steering_err = Some(format!(
                        "HTTP 403: alpha {:.2} exceeds lease max_alpha {:.2}",
                        self.alpha, max_alpha
                    ));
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
                    "ts_utc": "2026-12-20T23:41:12Z",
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
            "single_turn": self.single_turn_auto_disarm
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
                    "ts_utc": "2026-12-20T23:41:30Z",
                    "action": if revoke_lease { "revoke_and_disarm" } else { "disarm" },
                    "label": "—",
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
            // Synthesize a realistic token stream in demo mode & trigger single-turn auto-disarm!
            if let Ok(mut g) = self.state.lock() {
                g.chat_tokens.clear();
                g.chat_error = None;
                let steered_lbl = if g.steering.active { g.steering.label.clone() } else { String::new() };
                let words = [
                    ("Pause", 0.94, 0.24, -0.18, 0.35, "calm"),
                    (" —", 0.89, 0.18, -0.10, 0.42, "composed"),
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
                        "ts_utc": "2026-12-20T23:41:55Z",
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
        ctx.request_repaint_after(std::time::Duration::from_millis(120));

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
                g.chat_streaming,
                g.chat_tokens.clone(),
                g.chat_error.clone(),
            )
        };

        let lease_live = steering.lease.active && lease_rem_s > 0;
        let is_null_armed = steering.active && steering.label.to_ascii_lowercase().contains("null");
        let pulse = ((ctx.input(|i| i.time) * 3.2).sin() as f32 * 0.5 + 0.5).clamp(0.0, 1.0);

        // Clamp local alpha slider to active lease max_alpha when leased
        if lease_live && self.alpha > steering.lease.max_alpha {
            self.alpha = steering.lease.max_alpha;
        }

        // ── TOP TELEMETRY HUD ──
        egui::TopBottomPanel::top("top_hud")
            .frame(
                Frame::new()
                    .fill(BG_CARD)
                    .stroke(Stroke::new(1.0_f32, BORDER))
                    .inner_margin(Margin::symmetric(12, 7)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    // Glowing brand icon + title
                    let (icon_r, _) = ui.allocate_exact_size(Vec2::new(14.0, 14.0), Sense::hover());
                    let ip = ui.painter();
                    ip.circle_filled(
                        icon_r.center(),
                        6.5,
                        Color32::from_rgba_unmultiplied(56, 189, 248, (35.0 + pulse * 55.0) as u8),
                    );
                    ip.circle_filled(icon_r.center(), 3.4, CYAN);

                    ui.label(
                        RichText::new("QWEN4-SCOPE")
                            .strong()
                            .size(15.5)
                            .color(TEXT_HI)
                            .monospace(),
                    );
                    ui.label(
                        RichText::new("v0.3 · Qwen4-35B-A3B-Cyber Neural Oscilloscope")
                            .size(11.5)
                            .color(TEXT_MID),
                    );
                    if let Some(url) = &self.web_url {
                        ui.label(RichText::new(format!("· {url}")).size(10.5).color(TEXT_DIM).monospace());
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if steering.active || lease_live {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("■ KILL & REVOKE")
                                            .strong()
                                            .size(10.8)
                                            .color(Color32::from_rgb(24, 4, 4)),
                                    )
                                    .fill(CORAL)
                                    .corner_radius(CornerRadius::same(6)),
                                )
                                .clicked()
                            {
                                self.disarm_and_revoke(true);
                            }
                        }

                        // Consent / Steering live badge
                        let (badge_col, badge_txt) = if steering.active {
                            let mode = if steering.single_turn { "1-TURN" } else { "MULTI" };
                            if is_null_armed {
                                (PINK, format!("ARMED NULL · {:.1}x · {mode}", steering.alpha))
                            } else {
                                (CYAN, format!("ARMED {} · {:.1}x · {mode}", steering.label, steering.alpha))
                            }
                        } else if lease_live {
                            (
                                GREEN,
                                format!("LEASE {}:{:02} · max {:.1}x", lease_rem_s / 60, lease_rem_s % 60, steering.lease.max_alpha),
                            )
                        } else {
                            (TEXT_DIM, "LOCKED · NO CONSENT LEASE".to_string())
                        };
                        status_pill(ui, badge_col, &badge_txt, steering.active, pulse);

                        let conn_col = if connected { GREEN } else { CORAL };
                        let conn_txt = if basis_loaded {
                            format!("{status_msg} · {n_emotions} emo · sub={subscribers}")
                        } else {
                            status_msg.clone()
                        };
                        status_pill(ui, conn_col, &conn_txt, connected, pulse);

                        if ui
                            .add(
                                egui::Button::new(RichText::new("Clear").size(10.5).color(TEXT_MID))
                                    .fill(BG_INSET)
                                    .stroke(Stroke::new(1.0_f32, BORDER)),
                            )
                            .clicked()
                        {
                            if let Ok(mut g) = self.state.lock() {
                                g.clear_traces();
                            }
                        }
                    });
                });

                ui.add_space(5.0);

                // 5 Crisp Accent-Striped KPI Tiles
                let ev = latest.as_ref();
                let dom_emo = ev
                    .and_then(|e| e.state.top5_l27.first())
                    .map(|x| format!("{}  {:+.2}", x.emotion, x.score))
                    .unwrap_or_else(|| "awaiting stream...".into());
                let va_str = ev
                    .map(|e| format!("V {:+.3}  ·  A {:+.3}", e.state.v_27, e.state.a_27))
                    .unwrap_or_else(|| "V —  ·  A —".into());
                let va10_sub = ev
                    .map(|e| format!("L10 ({:+.2},{:+.2}) · ||h27||={:.1}", e.state.v_10, e.state.a_10, e.state.resid_norm_27))
                    .unwrap_or_else(|| "§1.1 neutral-PCA denoised".into());
                let turb_v = ev.map(|e| e.turbulence.index).unwrap_or(0.0);
                let turb_col = if turb_v > 1.4 {
                    CORAL
                } else if turb_v > 0.7 {
                    AMBER
                } else {
                    TEAL
                };
                let turb_str = ev
                    .map(|e| format!("{:.2}  (ΔVA {:.3})", e.turbulence.index, e.turbulence.vel_va))
                    .unwrap_or_else(|| "0.00".into());
                let turb_sub = ev
                    .map(|e| format!("H={:.2}b · jerk={:.3} · E190 flip={:.0}%", e.turbulence.entropy_bits, e.turbulence.jerk_va, e.turbulence.e190_flip_rate * 100.0))
                    .unwrap_or_else(|| "velocity · jerk · entropy".into());
                let spd_str = ev
                    .map(|e| format!("{:.1} tok/s", e.tok_per_s))
                    .unwrap_or_else(|| "IDLE".into());
                let spd_sub = ev
                    .map(|e| format!("#{} (ev {}) · p={:.0}% {:?}", e.n_gen, total_events, e.prob * 100.0, e.token))
                    .unwrap_or_else(|| format!("events={total_events}"));
                let max_l2 = steering.layer_l2_norms.values().copied().fold(0.0_f32, f32::max);
                let lease_str = if lease_live {
                    format!("{} ({}:{:02})", steering.lease.source, lease_rem_s / 60, lease_rem_s % 60)
                } else {
                    "LOCKED (FAIL-CLOSED)".into()
                };
                let sha_short = if steering.lease.receipt_sha256.len() >= 10 {
                    &steering.lease.receipt_sha256[..10]
                } else {
                    "—"
                };
                let lease_sub = format!("sha:{sha_short} · L2 {max_l2:.1}/{:.0} · [DISARM_STEERING]", steering.max_l2_ceiling);

                ui.columns(5, |cols| {
                    kpi_tile(&mut cols[0], "DOMINANT EMOTION (L27)", &dom_emo, CYAN, &va_str);
                    kpi_tile(&mut cols[1], "VALENCE / AROUSAL", &va_str, AMBER, &va10_sub);
                    kpi_tile(&mut cols[2], "EMOTIONAL TURBULENCE", &turb_str, turb_col, &turb_sub);
                    kpi_tile(&mut cols[3], "DECODE TELEMETRY", &spd_str, GREEN, &spd_sub);
                    kpi_tile(&mut cols[4], "SERVER CONSENT LEASE", &lease_str, if lease_live { GREEN } else { PINK }, &lease_sub);
                });
            });

        // ── PROPORTIONAL FULL-WINDOW RESPONSIVE WORKSPACE (ZERO BLANK SPACE AT ANY SIZE!) ──
        egui::CentralPanel::default()
            .frame(Frame::new().fill(BG_VOID).inner_margin(Margin::same(8)))
            .show(ctx, |ui| {
                let avail = ui.available_size();
                let need_scroll = avail.y < 700.0;

                let mut render_grid = |ui: &mut egui::Ui, grid_w: f32, grid_h: f32| {
                    let gap = 8.0_f32;
                    let usable_h = (grid_h - gap * 2.0).max(660.0);
                    let row1_h = (usable_h * 0.39).max(245.0);
                    let row2_h = (usable_h * 0.30).max(215.0);
                    let row3_h = (usable_h - row1_h - row2_h).max(200.0);

                    // ═══ ROW 1: 179-Emotion Polar Circumplex (42%) + Dual-Pane Seismograph (58%) ═══
                    ui.horizontal_top(|ui| {
                        let w1 = ((grid_w - gap) * 0.42).max(340.0);
                        let w2 = (grid_w - gap - w1).max(380.0);

                        sized_card(ui, Vec2::new(w1, row1_h), |ui| {
                            ui.horizontal(|ui| {
                                card_title(ui, "179-EMOTION POLAR CIRCUMPLEX (L27)");
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.checkbox(&mut self.show_l10_ghost, RichText::new("L10→L27").size(10.0).color(AMBER).monospace());
                                    ui.label(
                                        RichText::new(format!("rV={:.2} rA={:.2}", self.atlas.l27_rv, self.atlas.l27_ra))
                                            .size(10.0)
                                            .color(TEXT_DIM)
                                            .monospace(),
                                    );
                                });
                            });
                            let plot_h = (ui.available_height() - 28.0).max(140.0);
                            draw_circumplex(
                                ui,
                                &self.atlas,
                                &trail,
                                &steering,
                                self.show_l10_ghost,
                                pulse,
                                Vec2::new(ui.available_width(), plot_h),
                            );
                            ui.add_space(3.0);
                            draw_top5_bars(ui, latest.as_ref());
                        });

                        ui.add_space(gap);

                        sized_card(ui, Vec2::new(w2, row1_h), |ui| {
                            ui.horizontal(|ui| {
                                card_title(ui, "TURBULENCE SEISMOGRAPH");
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    toggle_chip(ui, &mut self.seismo.jerk, "JERK", PINK);
                                    toggle_chip(ui, &mut self.seismo.entropy, "H(b)", GREEN);
                                    toggle_chip(ui, &mut self.seismo.turb, "TURB", CORAL);
                                    toggle_chip(ui, &mut self.seismo.v10, "V10", TEAL);
                                    toggle_chip(ui, &mut self.seismo.a27, "A27", AMBER);
                                    toggle_chip(ui, &mut self.seismo.v27, "V27", CYAN);
                                });
                            });
                            let plot_h = (ui.available_height() - 22.0).max(140.0);
                            draw_seismograph(
                                ui,
                                &wave,
                                self.seismo,
                                Vec2::new(ui.available_width(), plot_h),
                            );
                            ui.add_space(2.0);
                            draw_turbulence_footer(ui, latest.as_ref());
                        });
                    });

                    ui.add_space(gap);

                    // ═══ ROW 2: Champion Segmented LED Rack + Sparklines (54%) + 40-Layer Spine (46%) ═══
                    ui.horizontal_top(|ui| {
                        let w1 = ((grid_w - gap) * 0.54).max(400.0);
                        let w2 = (grid_w - gap - w1).max(320.0);

                        sized_card(ui, Vec2::new(w1, row2_h), |ui| {
                            ui.horizontal(|ui| {
                                card_title(ui, "CHAMPION NEURON, MoE EXPERT & GDN GATE RACK");
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.label(
                                        RichText::new("top-8 LED · 24-seg VU [-3σ..+3σ] · 48-tok sparkline")
                                            .size(10.0)
                                            .color(TEXT_DIM)
                                            .monospace(),
                                    );
                                });
                            });
                            let rack_h = ui.available_height().max(150.0);
                            draw_champion_rack(ui, latest.as_ref(), &wave, rack_h);
                        });

                        ui.add_space(gap);

                        sized_card(ui, Vec2::new(w2, row2_h), |ui| {
                            ui.horizontal(|ui| {
                                card_title(ui, "40-LAYER GDN / QSA SPINE");
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.label(
                                        RichText::new("hover any layer · green=tap · rose=QSA · gold=179-Top5")
                                            .size(10.0)
                                            .color(TEXT_DIM)
                                            .monospace(),
                                    );
                                });
                            });
                            let spine_h = ui.available_height().max(140.0);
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

                    // ═══ ROW 3: Live Streaming Chat (50%) + Server-Verified Consent Deck (50%) ═══
                    ui.horizontal_top(|ui| {
                        let w1 = ((grid_w - gap) * 0.50).max(360.0);
                        let w2 = (grid_w - gap - w1).max(360.0);

                        sized_card(ui, Vec2::new(w1, row3_h), |ui| {
                            ui.horizontal(|ui| {
                                card_title(ui, "LIVE STREAMING PLAYGROUND");
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    mode_pill(ui, &mut self.chat_color_mode, ChatColorMode::Turbulence, "Turbulence", CORAL);
                                    mode_pill(ui, &mut self.chat_color_mode, ChatColorMode::Valence, "Valence", CYAN);
                                    mode_pill(ui, &mut self.chat_color_mode, ChatColorMode::Logprob, "Logprob", GREEN);
                                    ui.label(RichText::new("heat:").size(10.0).color(TEXT_DIM).monospace());
                                });
                            });

                            // Preset + controls in compact horizontal bar
                            ui.horizontal(|ui| {
                                for (lbl, txt) in PRESET_PROMPTS {
                                    if ui
                                        .add(
                                            egui::Button::new(RichText::new(*lbl).size(10.0).color(TEXT_HI))
                                                .fill(BG_INSET)
                                                .stroke(Stroke::new(1.0_f32, BORDER))
                                                .corner_radius(CornerRadius::same(4)),
                                        )
                                        .clicked()
                                    {
                                        self.prompt_text = (*txt).to_string();
                                    }
                                }
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if chat_streaming {
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new("■ STOP").strong().size(10.5).color(Color32::from_rgb(24, 4, 4)),
                                                )
                                                .fill(CORAL),
                                            )
                                            .clicked()
                                        {
                                            self.stop_chat_stream();
                                        }
                                    } else if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("▶ STREAM").strong().size(10.5).color(Color32::from_rgb(3, 24, 16)),
                                            )
                                            .fill(GREEN),
                                        )
                                        .clicked()
                                    {
                                        self.start_chat_stream();
                                    }
                                    ui.add(egui::DragValue::new(&mut self.max_tokens).speed(8).range(16..=1024).prefix("tok:"));
                                    ui.add(egui::DragValue::new(&mut self.temperature).speed(0.05).range(0.0..=1.5).fixed_decimals(2).prefix("T:"));
                                });
                            });

                            ui.add_space(4.0);
                            ui.add(
                                egui::TextEdit::multiline(&mut self.prompt_text)
                                    .desired_rows(2)
                                    .desired_width(f32::INFINITY)
                                    .font(FontId::monospace(11.0)),
                            );
                            ui.add_space(4.0);

                            // Live Token Stream Viewport (fills remaining card height!)
                            let rem_h = ui.available_height().max(64.0);
                            Frame::new()
                                .fill(BG_PLOT)
                                .stroke(Stroke::new(1.0_f32, BORDER))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::same(7))
                                .show(ui, |ui| {
                                    ui.set_min_size(Vec2::new(ui.available_width(), (rem_h - 16.0).max(48.0)));
                                    egui::ScrollArea::vertical()
                                        .id_salt("chat_scroll_v3")
                                        .max_height((rem_h - 16.0).max(48.0))
                                        .stick_to_bottom(true)
                                        .show(ui, |ui| {
                                            ui.set_min_width(ui.available_width());
                                            if let Some(err) = &chat_error {
                                                ui.label(RichText::new(err).color(CORAL).monospace().size(11.0));
                                            } else if chat_tokens.is_empty() {
                                                ui.label(
                                                    RichText::new("Press ▶ STREAM to stream tokens live — color-coded by Valence, Turbulence, or Logprob. Hover any word for neural coordinates.")
                                                        .color(TEXT_DIM)
                                                        .monospace()
                                                        .size(10.5),
                                                );
                                            } else {
                                                ui.horizontal_wrapped(|ui| {
                                                    ui.spacing_mut().item_spacing = Vec2::new(1.0, 2.0);
                                                    for tok in &chat_tokens {
                                                        let bg = token_heat_bg(tok, self.chat_color_mode);
                                                        let display = tok.text.replace('\n', "↵\n");
                                                        let resp = ui.label(
                                                            RichText::new(display)
                                                                .monospace()
                                                                .size(11.8)
                                                                .color(TEXT_HI)
                                                                .background_color(bg),
                                                        );
                                                        resp.on_hover_ui(|ui| {
                                                            ui.label(RichText::new(format!("token: {:?}", tok.text)).monospace().strong());
                                                            if let (Some(lp), Some(pr)) = (tok.logprob, tok.prob) {
                                                                ui.label(RichText::new(format!("p={:.1}%  logprob={:.3}", pr * 100.0, lp)).monospace());
                                                            }
                                                            if let (Some(v), Some(a)) = (tok.v_27, tok.a_27) {
                                                                ui.label(
                                                                    RichText::new(format!(
                                                                        "L27: V={:+.3} A={:+.3} ({}) · turb={:.2}",
                                                                        v,
                                                                        a,
                                                                        tok.top_emotion.as_deref().unwrap_or("—"),
                                                                        tok.turb.unwrap_or(0.0)
                                                                    ))
                                                                    .monospace()
                                                                    .color(CYAN),
                                                                );
                                                            }
                                                            if !tok.steered_label.is_empty() {
                                                                ui.label(RichText::new(format!("steered: {}", tok.steered_label)).monospace().color(PINK));
                                                            }
                                                        });
                                                    }
                                                });
                                            }
                                        });
                                });
                        });

                        ui.add_space(gap);

                        // ── SERVER-VERIFIED CONSENSUAL PATCH 0074b DECK ──
                        sized_card(ui, Vec2::new(w2, row3_h), |ui| {
                            ui.horizontal(|ui| {
                                card_title(ui, "PATCH 0074b SERVER-VERIFIED CONSENT & STEERING");
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.checkbox(
                                        &mut self.single_turn_auto_disarm,
                                        RichText::new("1-turn auto-disarm").size(10.2).color(TEAL).monospace(),
                                    );
                                });
                            });

                            // Security Lease Status Banner + Shrinking Countdown Bar
                            draw_lease_banner(ui, &steering, lease_live, lease_rem_s, handshake_busy);
                            ui.add_space(4.0);

                            // Consent Grant Row: [ASK QWEN LIVE] [VERIFY RECEIPT] [TTL 60/180/300s]
                            ui.horizontal(|ui| {
                                let ask_btn = ui.add_enabled(
                                    !handshake_busy,
                                    egui::Button::new(
                                        RichText::new(if handshake_busy { "⏳ ASKING QWEN..." } else { "🤝 ASK QWEN (LIVE)" })
                                            .strong()
                                            .size(10.5)
                                            .color(Color32::from_rgb(5, 16, 26)),
                                    )
                                    .fill(TEAL),
                                );
                                if ask_btn.on_hover_text("Queries Qwen4-Cyber (unsteered) for explicit CONSENT_GRANT / CONSENT_DENY and hashes her verbatim approval on the server.").clicked() {
                                    self.request_live_qwen_consent();
                                }

                                let rcpt_btn = ui.add_enabled(
                                    !handshake_busy,
                                    egui::Button::new(
                                        RichText::new("📜 VERIFY RECEIPT")
                                            .strong()
                                            .size(10.5)
                                            .color(TEXT_HI),
                                    )
                                    .fill(BG_INSET)
                                    .stroke(Stroke::new(1.0_f32, BORDER_HI)),
                                );
                                if rcpt_btn.on_hover_text("Server reads & SHA-256 verifies consent/phase2_qwen_consent_receipt.json and mints a bounded TTL lease.").clicked() {
                                    self.verify_receipt_lease();
                                }

                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    for ttl in [300_i64, 180, 60] {
                                        let active = self.lease_ttl_s == ttl;
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new(format!("{ttl}s"))
                                                        .size(9.8)
                                                        .color(if active { BG_VOID } else { TEXT_MID })
                                                        .monospace(),
                                                )
                                                .fill(if active { AMBER } else { BG_INSET }),
                                            )
                                            .clicked()
                                        {
                                            self.lease_ttl_s = ttl;
                                        }
                                    }
                                    ui.label(RichText::new("TTL:").size(10.0).color(TEXT_DIM).monospace());
                                });
                            });

                            ui.add_space(5.0);

                            // Concept + Target/NULL + Alpha slider
                            ui.horizontal(|ui| {
                                let cur_name = self
                                    .gguf_pairs
                                    .get(self.selected_pair_idx)
                                    .map(|p| p.display_name.as_str())
                                    .unwrap_or("(no GGUFs)");
                                egui::ComboBox::from_id_salt("concept_combo_v3")
                                    .selected_text(RichText::new(cur_name).monospace().size(11.0))
                                    .width((ui.available_width() - 135.0).max(140.0))
                                    .show_ui(ui, |ui| {
                                        for (idx, p) in self.gguf_pairs.iter().enumerate() {
                                            ui.selectable_value(
                                                &mut self.selected_pair_idx,
                                                idx,
                                                RichText::new(&p.display_name).monospace().size(11.0),
                                            );
                                        }
                                    });

                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("TARGET").size(10.0).strong().color(if !self.use_null_control {
                                                BG_VOID
                                            } else {
                                                TEXT_MID
                                            }),
                                        )
                                        .fill(if !self.use_null_control { CYAN } else { BG_INSET }),
                                    )
                                    .clicked()
                                {
                                    self.use_null_control = false;
                                }
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("NULL").size(10.0).strong().color(if self.use_null_control {
                                                BG_VOID
                                            } else {
                                                TEXT_MID
                                            }),
                                        )
                                        .fill(if self.use_null_control { PINK } else { BG_INSET }),
                                    )
                                    .clicked()
                                {
                                    self.use_null_control = true;
                                }
                            });

                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                let max_a = if lease_live { steering.lease.max_alpha } else { 3.0 };
                                let rel_suffix = format!("x ({:.2} rel · max {:.1}x)", self.alpha * 0.05, max_a);
                                ui.label(RichText::new("α:").size(11.0).color(TEXT_MID).monospace());
                                ui.add(
                                    egui::Slider::new(&mut self.alpha, 0.2..=max_a.max(0.2))
                                        .step_by(0.1)
                                        .fixed_decimals(1)
                                        .suffix(rel_suffix),
                                );
                            });

                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                let eng_col = if !lease_live {
                                    Color32::from_rgb(30, 42, 60)
                                } else if self.use_null_control {
                                    PINK
                                } else {
                                    CYAN
                                };
                                let eng_lbl = if !lease_live {
                                    "🔒 LOCKED — GRANT LEASE FIRST"
                                } else if self.use_null_control {
                                    "⚡ ENGAGE ORTHOGONAL NULL"
                                } else {
                                    "⚡ ENGAGE TARGET VECTOR"
                                };
                                let eng_btn = ui.add_enabled(
                                    lease_live,
                                    egui::Button::new(
                                        RichText::new(eng_lbl)
                                            .strong()
                                            .size(11.0)
                                            .color(if lease_live { BG_VOID } else { TEXT_DIM }),
                                    )
                                    .fill(eng_col)
                                    .min_size(Vec2::new(205.0, 26.0)),
                                );
                                if eng_btn.clicked() {
                                    self.engage_steering();
                                }

                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("■ DISARM")
                                                .strong()
                                                .size(11.0)
                                                .color(Color32::from_rgb(24, 4, 4)),
                                        )
                                        .fill(AMBER)
                                        .min_size(Vec2::new(82.0, 26.0)),
                                    )
                                    .on_hover_text("Immediately removes steering vector (0 graph ops) while keeping the remaining consent lease.")
                                    .clicked()
                                {
                                    self.disarm_and_revoke(false);
                                }

                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("✖ REVOKE")
                                                .strong()
                                                .size(11.0)
                                                .color(Color32::from_rgb(24, 4, 4)),
                                        )
                                        .fill(CORAL)
                                        .min_size(Vec2::new(88.0, 26.0)),
                                    )
                                    .on_hover_text("Disarms steering AND immediately revokes the server consent lease.")
                                    .clicked()
                                {
                                    self.disarm_and_revoke(true);
                                }
                            });

                            if let Some(err) = &steer_err {
                                ui.add_space(2.0);
                                ui.label(RichText::new(err).color(CORAL).size(10.0).monospace());
                            }

                            ui.add_space(4.0);
                            // Verbatim Consent + Audit Scrollbox (fills remaining card height!)
                            let rem_h = ui.available_height().max(46.0);
                            Frame::new()
                                .fill(BG_PLOT)
                                .stroke(Stroke::new(1.0_f32, BORDER))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::same(6))
                                .show(ui, |ui| {
                                    ui.set_min_size(Vec2::new(ui.available_width(), (rem_h - 14.0).max(36.0)));
                                    egui::ScrollArea::vertical()
                                        .id_salt("audit_scroll_v3")
                                        .max_height((rem_h - 14.0).max(36.0))
                                        .show(ui, |ui| {
                                            ui.set_min_width(ui.available_width());
                                            if let Some(vb) = &handshake_verbatim {
                                                ui.label(
                                                    RichText::new(format!("QWEN: {vb}"))
                                                        .color(TEAL)
                                                        .monospace()
                                                        .size(10.0),
                                                );
                                            }
                                            if steering.audit_recent.is_empty() {
                                                ui.label(
                                                    RichText::new("Fail-closed audit ready. Self-disarm token: [DISARM_STEERING]")
                                                        .color(TEXT_DIM)
                                                        .monospace()
                                                        .size(10.0),
                                                );
                                            } else {
                                                for entry in steering.audit_recent.iter().rev().take(10) {
                                                    let action = entry["action"].as_str().unwrap_or("event");
                                                    let ts = entry["ts_utc"].as_str().unwrap_or("");
                                                    let lbl = entry["label"]
                                                        .as_str()
                                                        .or_else(|| entry["lease_id"].as_str())
                                                        .unwrap_or("—");
                                                    let col = if action.contains("revoke") || action.contains("self_disarm") {
                                                        CORAL
                                                    } else if action.contains("disarm") {
                                                        AMBER
                                                    } else if action.contains("lease_grant") {
                                                        GREEN
                                                    } else if lbl.to_ascii_lowercase().contains("null") {
                                                        PINK
                                                    } else {
                                                        CYAN
                                                    };
                                                    ui.label(
                                                        RichText::new(format!("{ts}  {action:<22}  {lbl}"))
                                                            .color(col)
                                                            .monospace()
                                                            .size(9.8),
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
                        render_grid(ui, avail.x, 760.0);
                    });
                } else {
                    render_grid(ui, avail.x, avail.y);
                }
            });
    }
}

fn apply_obsidian_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = BG_VOID;
    visuals.panel_fill = BG_VOID;
    visuals.extreme_bg_color = BG_PLOT;
    visuals.faint_bg_color = BG_INSET;
    visuals.widgets.noninteractive.bg_fill = BG_CARD;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_HI);
    visuals.widgets.inactive.bg_fill = BG_INSET;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(24, 36, 58);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, CYAN);
    visuals.widgets.active.bg_fill = Color32::from_rgb(30, 48, 76);
    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(56, 189, 248, 60);
    visuals.selection.stroke = Stroke::new(1.0_f32, CYAN);
    ctx.set_visuals(visuals);
}

fn sized_card(ui: &mut egui::Ui, size: Vec2, add_contents: impl FnOnce(&mut egui::Ui)) {
    ui.allocate_ui_with_layout(size, egui::Layout::top_down(egui::Align::Min), |ui| {
        Frame::new()
            .fill(BG_CARD)
            .stroke(Stroke::new(1.0_f32, BORDER))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::same(9))
            .show(ui, |ui| {
                ui.set_min_size(Vec2::new((size.x - 18.0).max(100.0), (size.y - 18.0).max(80.0)));
                ui.set_max_size(Vec2::new((size.x - 18.0).max(100.0), (size.y - 18.0).max(80.0)));
                add_contents(ui);
            });
    });
}

fn card_title(ui: &mut egui::Ui, text: &str) {
    ui.label(RichText::new(text).strong().size(11.0).color(TEXT_HI).monospace());
}

fn status_pill(ui: &mut egui::Ui, dot_col: Color32, text: &str, pulsing: bool, pulse: f32) {
    Frame::new()
        .fill(BG_INSET)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(9.0), Sense::hover());
                let p = ui.painter();
                if pulsing {
                    let a = (35.0 + pulse * 65.0) as u8;
                    p.circle_filled(rect.center(), 5.5, Color32::from_rgba_unmultiplied(dot_col.r(), dot_col.g(), dot_col.b(), a));
                }
                p.circle_filled(rect.center(), 3.4, dot_col);
                ui.label(RichText::new(text).size(10.4).color(TEXT_HI).monospace());
            });
        });
}

fn kpi_tile(ui: &mut egui::Ui, lbl: &str, val: &str, accent: Color32, sub: &str) {
    let resp = Frame::new()
        .fill(BG_PLOT)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin { left: 10, right: 8, top: 5, bottom: 5 })
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(RichText::new(lbl).size(9.0).color(TEXT_DIM).monospace());
            ui.label(RichText::new(val).size(13.8).strong().color(accent).monospace());
            ui.label(RichText::new(sub).size(9.3).color(TEXT_MID).monospace());
        });
    let r = resp.response.rect;
    ui.painter().rect_filled(
        Rect::from_min_max(Pos2::new(r.left() + 1.0, r.top() + 5.0), Pos2::new(r.left() + 3.5, r.bottom() - 5.0)),
        CornerRadius::same(2),
        accent,
    );
}

fn toggle_chip(ui: &mut egui::Ui, on: &mut bool, label: &str, col: Color32) {
    let bg = if *on {
        Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 36)
    } else {
        BG_INSET
    };
    let stroke = Stroke::new(1.0_f32, if *on { col } else { BORDER });
    if ui
        .add(
            egui::Button::new(RichText::new(label).size(9.6).color(if *on { col } else { TEXT_DIM }).monospace())
                .fill(bg)
                .stroke(stroke)
                .corner_radius(CornerRadius::same(4)),
        )
        .clicked()
    {
        *on = !*on;
    }
}

fn mode_pill(ui: &mut egui::Ui, cur: &mut ChatColorMode, val: ChatColorMode, label: &str, col: Color32) {
    let active = *cur == val;
    if ui
        .add(
            egui::Button::new(
                RichText::new(label)
                    .size(9.6)
                    .color(if active { BG_VOID } else { TEXT_MID })
                    .monospace(),
            )
            .fill(if active { col } else { BG_INSET })
            .corner_radius(CornerRadius::same(4)),
        )
        .clicked()
    {
        *cur = val;
    }
}

fn token_heat_bg(tok: &StreamedToken, mode: ChatColorMode) -> Color32 {
    match mode {
        ChatColorMode::Logprob => {
            let p = tok.prob.unwrap_or(0.95);
            if p > 0.85 {
                Color32::from_rgba_unmultiplied(52, 211, 153, 34)
            } else if p > 0.45 {
                Color32::from_rgba_unmultiplied(251, 191, 36, 56)
            } else {
                Color32::from_rgba_unmultiplied(248, 113, 113, 82)
            }
        }
        ChatColorMode::Valence => {
            let v = tok.v_27.unwrap_or(0.0);
            if v > 0.08 {
                let a = (28.0 + (v * 140.0).min(75.0)) as u8;
                Color32::from_rgba_unmultiplied(56, 189, 248, a)
            } else if v < -0.08 {
                let a = (28.0 + (v.abs() * 140.0).min(80.0)) as u8;
                Color32::from_rgba_unmultiplied(248, 113, 113, a)
            } else {
                Color32::from_rgba_unmultiplied(148, 163, 184, 22)
            }
        }
        ChatColorMode::Turbulence => {
            let t = tok.turb.unwrap_or(0.0);
            if t > 1.2 {
                Color32::from_rgba_unmultiplied(244, 114, 182, 92)
            } else if t > 0.6 {
                Color32::from_rgba_unmultiplied(251, 191, 36, 62)
            } else {
                Color32::from_rgba_unmultiplied(45, 212, 191, 24)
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
    let (bg, border, text_col, headline) = if busy {
        (
            Color32::from_rgba_unmultiplied(45, 212, 191, 22),
            TEAL,
            TEAL,
            "⏳ LIVE CONSENT HANDSHAKE WITH QWEN4-CYBER IN PROGRESS...".to_string(),
        )
    } else if steering.active {
        let is_null = steering.label.to_ascii_lowercase().contains("null");
        let c = if is_null { PINK } else { CYAN };
        (
            Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 26),
            c,
            c,
            format!(
                "⚡ STEERING ARMED: {} (α={:.1}x) · {} · lease {}:{:02}",
                steering.label,
                steering.alpha,
                if steering.single_turn { "AUTO-DISARM AFTER 1 TURN" } else { "MULTI-TURN" },
                lease_rem_s / 60,
                lease_rem_s % 60
            ),
        )
    } else if lease_live {
        let sha = if steering.lease.receipt_sha256.len() >= 10 {
            &steering.lease.receipt_sha256[..10]
        } else {
            "—"
        };
        (
            Color32::from_rgba_unmultiplied(52, 211, 153, 20),
            GREEN,
            GREEN,
            format!(
                "🔓 SERVER LEASE ACTIVE ({} · sha:{sha}) · {}:{:02} left · max α={:.1}x",
                steering.lease.source,
                lease_rem_s / 60,
                lease_rem_s % 60,
                steering.lease.max_alpha
            ),
        )
    } else {
        (
            Color32::from_rgba_unmultiplied(248, 113, 113, 18),
            Color32::from_rgb(95, 48, 56),
            CORAL,
            "🔒 LOCKED — NO ACTIVE SERVER CONSENT LEASE (Ask Qwen live or Verify Phase 2 receipt)".to_string(),
        )
    };

    let resp = Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(8, 5))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(RichText::new(headline).strong().size(10.2).color(text_col).monospace());
        });

    // Shrinking TTL countdown progress bar along bottom edge of banner
    if lease_live && steering.lease.total_seconds > 0 {
        let frac = (lease_rem_s as f32 / steering.lease.total_seconds as f32).clamp(0.0, 1.0);
        let r = resp.response.rect;
        let bar_r = Rect::from_min_max(
            Pos2::new(r.left() + 2.0, r.bottom() - 3.0),
            Pos2::new(r.left() + 2.0 + (r.width() - 4.0) * frac, r.bottom() - 1.0),
        );
        ui.painter().rect_filled(bar_r, CornerRadius::same(1), border);
    }
}

fn cluster_color(cluster: &str) -> Color32 {
    match cluster {
        "Exuberant Joy" => GREEN,
        "Peaceful Contentment" => CYAN,
        "Compassionate Gratitude" => Color32::from_rgb(96, 165, 250),
        "Competitive Pride" => AMBER,
        "Playful Amusement" => PINK,
        "Depleted Disengagement" => TEXT_MID,
        "Vigilant Suspicion" => ORANGE,
        "Hostile Anger" => CORAL,
        "Fear and Overwhelm" => Color32::from_rgb(192, 132, 252),
        "Despair and Shame" => Color32::from_rgb(129, 140, 248),
        "Epistemic Extension (GoEmotions)" => TEAL,
        _ => TEXT_HI,
    }
}

fn draw_circumplex(
    ui: &mut egui::Ui,
    atlas: &AtlasData,
    trail: &[TelemetryEvent],
    steering: &SteeringState,
    show_l10: bool,
    pulse: f32,
    size: Vec2,
) {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter_at(rect);

    p.rect_filled(rect, CornerRadius::same(8), BG_PLOT);

    // Subtle atmospheric quadrant washes
    let c = rect.center();
    p.rect_filled(
        Rect::from_min_max(Pos2::new(c.x, rect.top()), Pos2::new(rect.right(), c.y)),
        CornerRadius::ZERO,
        Color32::from_rgba_unmultiplied(52, 211, 153, 7),
    );
    p.rect_filled(
        Rect::from_min_max(Pos2::new(c.x, c.y), Pos2::new(rect.right(), rect.bottom())),
        CornerRadius::ZERO,
        Color32::from_rgba_unmultiplied(56, 189, 248, 7),
    );
    p.rect_filled(
        Rect::from_min_max(Pos2::new(rect.left(), rect.top()), Pos2::new(c.x, c.y)),
        CornerRadius::ZERO,
        Color32::from_rgba_unmultiplied(248, 113, 113, 7),
    );
    p.rect_filled(
        Rect::from_min_max(Pos2::new(rect.left(), c.y), Pos2::new(c.x, rect.bottom())),
        CornerRadius::ZERO,
        Color32::from_rgba_unmultiplied(129, 140, 248, 7),
    );
    p.rect_stroke(rect, CornerRadius::same(8), Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);

    let max_v = atlas.max_abs_v.max(0.35);
    let max_a = atlas.max_abs_a.max(0.35);
    let sx = (rect.width() * 0.44) / max_v;
    let sy = (rect.height() * 0.43) / max_a;
    let to_pos = |v: f32, a: f32| -> Pos2 {
        Pos2::new(
            (c.x + v * sx).clamp(rect.left() + 8.0, rect.right() - 8.0),
            (c.y - a * sy).clamp(rect.top() + 8.0, rect.bottom() - 8.0),
        )
    };

    // Polar radar rings + diagonal spokes
    let rad_max = (rect.width().min(rect.height())) * 0.44;
    for frac in [0.25_f32, 0.5, 0.75, 1.0] {
        p.circle_stroke(c, rad_max * frac, Stroke::new(0.7_f32, Color32::from_rgb(20, 31, 48)));
    }
    for deg in [45.0_f32, 135.0, 225.0, 315.0] {
        let a = deg.to_radians();
        p.line_segment(
            [c, Pos2::new(c.x + a.cos() * rad_max, c.y + a.sin() * rad_max)],
            Stroke::new(0.6_f32, Color32::from_rgb(18, 28, 44)),
        );
    }
    p.line_segment([Pos2::new(rect.left() + 10.0, c.y), Pos2::new(rect.right() - 10.0, c.y)], Stroke::new(1.0_f32, BORDER));
    p.line_segment([Pos2::new(c.x, rect.top() + 10.0), Pos2::new(c.x, rect.bottom() - 10.0)], Stroke::new(1.0_f32, BORDER));

    let af = FontId::monospace(9.2);
    p.text(Pos2::new(rect.right() - 8.0, c.y - 4.0), Align2::RIGHT_BOTTOM, "+VALENCE", af.clone(), Color32::from_rgba_unmultiplied(56, 189, 248, 160));
    p.text(Pos2::new(rect.left() + 8.0, c.y - 4.0), Align2::LEFT_BOTTOM, "-VALENCE", af.clone(), Color32::from_rgba_unmultiplied(248, 113, 113, 160));
    p.text(Pos2::new(c.x + 6.0, rect.top() + 6.0), Align2::LEFT_TOP, "+AROUSAL", af.clone(), Color32::from_rgba_unmultiplied(251, 191, 36, 160));
    p.text(Pos2::new(c.x + 6.0, rect.bottom() - 6.0), Align2::LEFT_BOTTOM, "-AROUSAL", af, Color32::from_rgba_unmultiplied(129, 140, 248, 160));

    let landmarks = ["calm", "grateful", "desperate", "frustrated", "sluggish", "vigilant", "playful", "furious", "blissful"];
    let mut target_coord: Option<Pos2> = None;
    let lbl_low = steering.label.to_ascii_lowercase();
    let is_null = lbl_low.contains("null");
    let steered_key = ["calm", "grateful", "desperate", "frustrated", "sluggish", "vigilant", "playful"]
        .iter()
        .copied()
        .find(|k| lbl_low.contains(k));

    // Find closest hovered emotion dot
    let hover_pos = resp.hover_pos();
    let mut hovered_emo: Option<(&crate::types::AtlasVaCoord, Pos2, f32)> = None;

    for emo in &atlas.l27_coords {
        let pos = to_pos(emo.proj_v_val, emo.proj_a_val);
        let col = cluster_color(&emo.cluster_name);
        p.circle_filled(pos, 2.5, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 150));
        if landmarks.contains(&emo.emotion.as_str()) {
            p.text(
                Pos2::new(pos.x + 5.0, pos.y - 1.0),
                Align2::LEFT_CENTER,
                &emo.emotion,
                FontId::monospace(8.8),
                Color32::from_rgb(172, 188, 210),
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
            let r = rad_max * 0.56;
            let mut ring_pts = Vec::with_capacity(49);
            for i in 0..=48 {
                let ang = (i as f32 / 48.0) * std::f32::consts::TAU;
                ring_pts.push(Pos2::new(c.x + ang.cos() * r, c.y + ang.sin() * r));
            }
            p.add(Shape::dashed_line(&ring_pts, Stroke::new(2.0_f32, PINK), 6.0, 4.0));
            p.text(Pos2::new(c.x, c.y - r - 5.0), Align2::CENTER_BOTTOM, "ORTHOGONAL NULL RING", FontId::monospace(9.2), PINK);
        } else if let Some(tp) = target_coord {
            p.line_segment([c, tp], Stroke::new(4.5_f32, Color32::from_rgba_unmultiplied(56, 189, 248, 45)));
            p.line_segment([c, tp], Stroke::new(2.0_f32, CYAN));
            p.circle_stroke(tp, 8.5 + pulse * 2.5, Stroke::new(1.5_f32, CYAN));
        }
    }

    // Multi-pass Phosphor Comet Trail
    if !trail.is_empty() {
        let n = trail.len();
        let base_col = if is_null && steering.active { PINK } else { CYAN };
        for i in 1..n {
            let frac = i as f32 / n as f32;
            let p0 = to_pos(trail[i - 1].state.v_27, trail[i - 1].state.a_27);
            let p1 = to_pos(trail[i].state.v_27, trail[i].state.a_27);
            // Outer bloom pass
            p.line_segment(
                [p0, p1],
                Stroke::new(2.0 + frac * 5.0, Color32::from_rgba_unmultiplied(base_col.r(), base_col.g(), base_col.b(), (frac * 45.0) as u8)),
            );
            // Crisp phosphor core
            p.line_segment(
                [p0, p1],
                Stroke::new(0.8 + frac * 2.2, Color32::from_rgba_unmultiplied(base_col.r(), base_col.g(), base_col.b(), (frac.powf(1.3) * 245.0) as u8)),
            );
        }

        let head = trail.last().unwrap();
        let hpos = to_pos(head.state.v_27, head.state.a_27);
        if show_l10 {
            let gpos = to_pos(head.state.v_10, head.state.a_10);
            p.add(Shape::dashed_line(&[gpos, hpos], Stroke::new(1.2_f32, Color32::from_rgba_unmultiplied(251, 191, 36, 150)), 4.0, 3.0));
            p.circle_stroke(gpos, 4.8, Stroke::new(1.4_f32, AMBER));
            p.text(Pos2::new(gpos.x + 6.0, gpos.y), Align2::LEFT_CENTER, "L10", FontId::monospace(8.5), AMBER);
        }

        let halo = if head.turbulence.index > 1.2 { CORAL } else { base_col };
        p.circle_filled(hpos, 14.0 + pulse * 4.0, Color32::from_rgba_unmultiplied(halo.r(), halo.g(), halo.b(), 28));
        p.circle_stroke(hpos, 9.5 + pulse * 3.0, Stroke::new(1.1_f32, Color32::from_rgba_unmultiplied(halo.r(), halo.g(), halo.b(), 130)));
        p.circle_filled(hpos, 4.2, TEXT_HI);
        p.circle_stroke(hpos, 4.6, Stroke::new(1.8_f32, halo));
    }

    // Hover emotion HUD badge
    if let Some((emo, pos, _)) = hovered_emo {
        let col = cluster_color(&emo.cluster_name);
        p.circle_stroke(pos, 6.5, Stroke::new(1.8_f32, col));
        let txt = format!("{} ({}) V={:+.2} A={:+.2}", emo.emotion, emo.cluster_name, emo.proj_v_val, emo.proj_a_val);
        let bx = (pos.x + 10.0).min(rect.right() - 210.0).max(rect.left() + 6.0);
        let by = (pos.y - 22.0).max(rect.top() + 6.0);
        let br = Rect::from_min_size(Pos2::new(bx, by), Vec2::new(204.0, 18.0));
        p.rect_filled(br, CornerRadius::same(4), Color32::from_rgba_unmultiplied(8, 12, 22, 235));
        p.rect_stroke(br, CornerRadius::same(4), Stroke::new(1.0_f32, col), StrokeKind::Inside);
        p.text(br.center(), Align2::CENTER_CENTER, txt, FontId::monospace(8.8), TEXT_HI);
    }
}

fn draw_top5_bars(ui: &mut egui::Ui, latest: Option<&TelemetryEvent>) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("TOP-5:").size(9.5).color(TEXT_DIM).monospace());
        if let Some(ev) = latest {
            let avail = (ui.available_width() - 16.0).max(160.0);
            let n = ev.state.top5_l27.len().min(5).max(1);
            let chip_w = (avail / n as f32 - 4.0).max(58.0);
            for (i, emo) in ev.state.top5_l27.iter().take(5).enumerate() {
                let col = match i {
                    0 => CYAN,
                    1 => TEAL,
                    2 => GREEN,
                    _ => TEXT_MID,
                };
                let (r, _) = ui.allocate_exact_size(Vec2::new(chip_w, 18.0), Sense::hover());
                let p = ui.painter_at(r);
                p.rect_filled(r, CornerRadius::same(4), BG_INSET);
                let fill_w = (emo.score.clamp(0.0, 1.0) * r.width()).max(2.0);
                p.rect_filled(
                    Rect::from_min_max(r.min, Pos2::new(r.left() + fill_w, r.bottom())),
                    CornerRadius::same(4),
                    Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 36),
                );
                p.rect_stroke(r, CornerRadius::same(4), Stroke::new(0.8_f32, if i == 0 { CYAN } else { BORDER }), StrokeKind::Inside);
                p.text(
                    r.center(),
                    Align2::CENTER_CENTER,
                    format!("{} {:+.2}", emo.emotion, emo.score),
                    FontId::monospace(9.4),
                    if i == 0 { TEXT_HI } else { col },
                );
            }
        } else {
            ui.label(RichText::new("awaiting live token projections...").size(9.8).color(TEXT_DIM).monospace());
        }
    });
}

fn draw_seismograph(ui: &mut egui::Ui, wave: &[TelemetryEvent], ch: SeismoChannels, size: Vec2) {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter_at(rect);

    p.rect_filled(rect, CornerRadius::same(8), BG_PLOT);
    p.rect_stroke(rect, CornerRadius::same(8), Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);

    let pad_l = 44.0;
    let pad_r = 56.0;
    let pad_t = 10.0;
    let pad_b = 10.0;
    let inner = Rect::from_min_max(
        Pos2::new(rect.left() + pad_l, rect.top() + pad_t),
        Pos2::new(rect.right() - pad_r, rect.bottom() - pad_b),
    );
    let split_y = inner.top() + inner.height() * 0.52;
    let top_r = Rect::from_min_max(inner.min, Pos2::new(inner.right(), split_y - 5.0));
    let bot_r = Rect::from_min_max(Pos2::new(inner.left(), split_y + 5.0), inner.max);

    // Oscilloscope graticule
    for g in 1..8 {
        let gx = inner.left() + inner.width() * (g as f32 / 8.0);
        p.line_segment([Pos2::new(gx, inner.top()), Pos2::new(gx, inner.bottom())], Stroke::new(0.6_f32, Color32::from_rgb(16, 24, 38)));
    }
    p.line_segment([Pos2::new(rect.left() + 6.0, split_y), Pos2::new(rect.right() - 6.0, split_y)], Stroke::new(1.0_f32, BORDER));
    p.line_segment([Pos2::new(top_r.left(), top_r.center().y), Pos2::new(top_r.right(), top_r.center().y)], Stroke::new(0.8_f32, Color32::from_rgb(38, 52, 74)));

    let lf = FontId::monospace(8.8);
    p.text(Pos2::new(rect.left() + 6.0, top_r.top() + 3.0), Align2::LEFT_TOP, "+V/+A", lf.clone(), CYAN);
    p.text(Pos2::new(rect.left() + 6.0, top_r.center().y), Align2::LEFT_CENTER, "  0.0", lf.clone(), TEXT_DIM);
    p.text(Pos2::new(rect.left() + 6.0, top_r.bottom() - 3.0), Align2::LEFT_BOTTOM, "-V/-A", lf.clone(), AMBER);
    p.text(Pos2::new(rect.left() + 6.0, bot_r.top() + 3.0), Align2::LEFT_TOP, "TURB", lf.clone(), CORAL);
    p.text(Pos2::new(rect.left() + 6.0, bot_r.bottom() - 3.0), Align2::LEFT_BOTTOM, "H(b)", lf.clone(), GREEN);

    if wave.len() < 2 {
        p.text(inner.center(), Align2::CENTER_CENTER, "Waiting for live token stream...", FontId::monospace(11.0), TEXT_DIM);
        return;
    }

    let n = wave.len();
    let max_va = wave
        .iter()
        .map(|e| e.state.v_27.abs().max(e.state.a_27.abs()).max(e.state.v_10.abs()))
        .fold(0.35_f32, f32::max);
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
                Color32::from_rgba_unmultiplied(PINK.r(), PINK.g(), PINK.b(), 20)
            } else {
                Color32::from_rgba_unmultiplied(CYAN.r(), CYAN.g(), CYAN.b(), 20)
            };
            p.rect_filled(Rect::from_min_max(Pos2::new(x - bw * 0.5, inner.top()), Pos2::new(x + bw * 0.5, inner.bottom())), CornerRadius::ZERO, sc);
        }
    }

    // Translucent area ribbon fills under Valence and Turbulence
    if ch.v27 {
        draw_ribbon(&p, &pts_v, top_r.center().y, Color32::from_rgba_unmultiplied(56, 189, 248, 22));
    }
    if ch.turb {
        draw_ribbon(&p, &pts_t, bot_r.bottom(), Color32::from_rgba_unmultiplied(248, 113, 113, 24));
    }

    // Multi-pass phosphor traces
    if ch.v10 {
        p.add(Shape::line(pts_v10, Stroke::new(1.2_f32, Color32::from_rgba_unmultiplied(45, 212, 191, 165))));
    }
    if ch.a27 {
        p.add(Shape::line(pts_a.clone(), Stroke::new(1.6_f32, AMBER)));
    }
    if ch.v27 {
        p.add(Shape::line(pts_v.clone(), Stroke::new(4.2_f32, Color32::from_rgba_unmultiplied(56, 189, 248, 45))));
        p.add(Shape::line(pts_v.clone(), Stroke::new(2.0_f32, CYAN)));
    }
    if ch.jerk {
        p.add(Shape::line(pts_j, Stroke::new(1.3_f32, PINK)));
    }
    if ch.entropy {
        p.add(Shape::line(pts_h.clone(), Stroke::new(1.5_f32, GREEN)));
    }
    if ch.turb {
        p.add(Shape::line(pts_t.clone(), Stroke::new(4.2_f32, Color32::from_rgba_unmultiplied(248, 113, 113, 45))));
        p.add(Shape::line(pts_t.clone(), Stroke::new(2.0_f32, CORAL)));
    }

    // Right-edge live anchored numeric tags
    let last = wave.last().unwrap();
    let tag_x = inner.right() + 5.0;
    if ch.v27 {
        p.text(Pos2::new(tag_x, pts_v.last().unwrap().y), Align2::LEFT_CENTER, format!("V{:+.2}", last.state.v_27), FontId::monospace(8.8), CYAN);
    }
    if ch.a27 {
        p.text(Pos2::new(tag_x, pts_a.last().unwrap().y), Align2::LEFT_CENTER, format!("A{:+.2}", last.state.a_27), FontId::monospace(8.8), AMBER);
    }
    if ch.turb {
        p.text(Pos2::new(tag_x, pts_t.last().unwrap().y), Align2::LEFT_CENTER, format!("T{:.2}", last.turbulence.index), FontId::monospace(8.8), CORAL);
    }
    if ch.entropy {
        p.text(Pos2::new(tag_x, pts_h.last().unwrap().y), Align2::LEFT_CENTER, format!("H{:.1}", last.turbulence.entropy_bits), FontId::monospace(8.8), GREEN);
    }

    // Interactive Time-Scrub Crosshair!
    if let Some(hp) = resp.hover_pos() {
        if inner.contains(hp) {
            let frac = ((hp.x - inner.left()) / inner.width()).clamp(0.0, 1.0);
            let idx = ((frac * (n - 1) as f32).round() as usize).min(n - 1);
            let sx = x_at(idx);
            let sev = &wave[idx];
            p.line_segment([Pos2::new(sx, inner.top()), Pos2::new(sx, inner.bottom())], Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(236, 242, 250, 140)));
            p.circle_filled(pts_v[idx], 3.5, CYAN);
            p.circle_filled(pts_t[idx], 3.5, CORAL);

            let top_e = sev.state.top5_l27.first().map(|e| e.emotion.as_str()).unwrap_or("—");
            let info = format!(
                "tok #{}: {:?} · {} · V={:+.2} A={:+.2} · T={:.2} H={:.1}b",
                sev.n_gen, sev.token, top_e, sev.state.v_27, sev.state.a_27, sev.turbulence.index, sev.turbulence.entropy_bits
            );
            let bw = 310.0_f32.min(inner.width() - 8.0);
            let bx = (sx + 8.0).min(inner.right() - bw).max(inner.left() + 4.0);
            let br = Rect::from_min_size(Pos2::new(bx, inner.top() + 3.0), Vec2::new(bw, 18.0));
            p.rect_filled(br, CornerRadius::same(4), Color32::from_rgba_unmultiplied(6, 10, 18, 240));
            p.rect_stroke(br, CornerRadius::same(4), Stroke::new(1.0_f32, BORDER_HI), StrokeKind::Inside);
            p.text(br.center(), Align2::CENTER_CENTER, info, FontId::monospace(8.8), TEXT_HI);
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
        let quad = vec![a, b, Pos2::new(b.x, baseline_y), Pos2::new(a.x, baseline_y)];
        p.add(Shape::convex_polygon(quad, fill, Stroke::NONE));
    }
}

fn draw_turbulence_footer(ui: &mut egui::Ui, latest: Option<&TelemetryEvent>) {
    ui.horizontal(|ui| {
        if let Some(ev) = latest {
            let t = &ev.turbulence;
            ui.label(
                RichText::new(format!(
                    "||ΔVA||={:.4}   accel={:+.4}   jerk={:.4}   var12={:.5}   H={:.2}b   L21·E190 flip={:.0}%   (hover waveform to scrub)",
                    t.vel_va, t.accel_va, t.jerk_va, t.rolling_var_va, t.entropy_bits, t.e190_flip_rate * 100.0
                ))
                .size(9.6)
                .color(TEXT_MID)
                .monospace(),
            );
        } else {
            ui.label(
                RichText::new("Hover anywhere over the seismograph to scrub historical tokens · toggle channels above")
                    .size(9.6)
                    .color(TEXT_DIM)
                    .monospace(),
            );
        }
    });
}

fn draw_champion_rack(ui: &mut egui::Ui, latest: Option<&TelemetryEvent>, wave: &[TelemetryEvent], rack_h: f32) {
    let ch = latest.map(|e| &e.champions);
    let row_h = ((rack_h - 6.0) / 9.0).clamp(18.0, 34.0);
    let spark_tail = &wave[wave.len().saturating_sub(48)..];

    let rows: [(&str, &str, f32, String, Option<(bool, Color32)>, Color32, fn(&TelemetryEvent) -> f32); 9] = [
        (
            "L21 GDN E190",
            "#1 Gratitude/+V",
            ch.map(|c| c.L21_E190.z).unwrap_or(0.0),
            format!("lg={:+.2} w={:.2}", ch.map(|c| c.L21_E190.logit).unwrap_or(0.0), ch.map(|c| c.L21_E190.weight).unwrap_or(0.0)),
            Some((ch.map(|c| c.L21_E190.in_top8).unwrap_or(false), GREEN)),
            GREEN,
            |e| e.champions.L21_E190.z,
        ),
        (
            "L16 GDN E069",
            "22.9x +V Expert",
            ch.map(|c| c.L16_E069.z).unwrap_or(0.0),
            format!("lg={:+.2} w={:.2}", ch.map(|c| c.L16_E069.logit).unwrap_or(0.0), ch.map(|c| c.L16_E069.weight).unwrap_or(0.0)),
            Some((ch.map(|c| c.L16_E069.in_top8).unwrap_or(false), CYAN)),
            CYAN,
            |e| e.champions.L16_E069.z,
        ),
        (
            "L21 GDN E041",
            "4.7x -V Expert",
            ch.map(|c| c.L21_E041.z).unwrap_or(0.0),
            format!("lg={:+.2} w={:.2}", ch.map(|c| c.L21_E041.logit).unwrap_or(0.0), ch.map(|c| c.L21_E041.weight).unwrap_or(0.0)),
            Some((ch.map(|c| c.L21_E041.in_top8).unwrap_or(false), CORAL)),
            CORAL,
            |e| e.champions.L21_E041.z,
        ),
        (
            "L14 GDN N403",
            "+1.985 +V SwiGLU",
            ch.map(|c| c.L14_N403.z).unwrap_or(0.0),
            format!("v={:+.3}", ch.map(|c| c.L14_N403.val).unwrap_or(0.0)),
            None,
            CYAN,
            |e| e.champions.L14_N403.z,
        ),
        (
            "L14 GDN N490",
            "+1.980 +V SwiGLU",
            ch.map(|c| c.L14_N490.z).unwrap_or(0.0),
            format!("v={:+.3}", ch.map(|c| c.L14_N490.val).unwrap_or(0.0)),
            None,
            TEAL,
            |e| e.champions.L14_N490.z,
        ),
        (
            "L15 QSA N071",
            "-1.915 -V SwiGLU",
            ch.map(|c| c.L15_N071.z).unwrap_or(0.0),
            format!("v={:+.3}", ch.map(|c| c.L15_N071.val).unwrap_or(0.0)),
            None,
            PINK,
            |e| e.champions.L15_N071.z,
        ),
        (
            "L30 GDN N128",
            "+1.272 #1 Arousal",
            ch.map(|c| c.L30_N128.z).unwrap_or(0.0),
            format!("v={:+.3}", ch.map(|c| c.L30_N128.val).unwrap_or(0.0)),
            None,
            AMBER,
            |e| e.champions.L30_N128.z,
        ),
        (
            "L28 H26 β-gt",
            "GDN Val Update",
            ch.map(|c| c.L28_H26.z).unwrap_or(0.0),
            format!("v={:+.3}", ch.map(|c| c.L28_H26.val).unwrap_or(0.0)),
            None,
            VIOLET,
            |e| e.champions.L28_H26.z,
        ),
        (
            "L14 H09 α-gt",
            "GDN Aro Decay",
            ch.map(|c| c.L14_H09.z).unwrap_or(0.0),
            format!("v={:+.4}", ch.map(|c| c.L14_H09.val).unwrap_or(0.0)),
            None,
            ORANGE,
            |e| e.champions.L14_H09.z,
        ),
    ];

    for (id, role, z, raw_txt, led, accent, extractor) in rows {
        let avail_w = ui.available_width();
        let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, row_h), Sense::hover());
        let p = ui.painter_at(rect);

        let mut x = rect.left() + 2.0;
        if let Some((fired, lcol)) = led {
            let c = Pos2::new(x + 5.0, rect.center().y);
            if fired {
                p.circle_filled(c, 6.8, Color32::from_rgba_unmultiplied(lcol.r(), lcol.g(), lcol.b(), 75));
                p.circle_filled(c, 3.8, lcol);
            } else {
                p.circle_filled(c, 3.2, Color32::from_rgb(24, 34, 50));
                p.circle_stroke(c, 3.2, Stroke::new(0.8_f32, BORDER));
            }
        }
        x += 15.0;

        p.text(Pos2::new(x, rect.center().y), Align2::LEFT_CENTER, id, FontId::monospace(10.2), TEXT_HI);
        x += 92.0;
        p.text(Pos2::new(x, rect.center().y), Align2::LEFT_CENTER, role, FontId::monospace(9.2), TEXT_DIM);
        x += 108.0;

        let spark_w = (avail_w * 0.14).clamp(58.0, 120.0);
        let right_txt_w = 130.0;
        let bar_w = (rect.right() - right_txt_w - spark_w - 14.0 - x).max(60.0);

        // 24-segment LED studio VU meter
        let bar_r = Rect::from_min_max(
            Pos2::new(x, rect.center().y - (row_h * 0.28).min(6.5)),
            Pos2::new(x + bar_w, rect.center().y + (row_h * 0.28).min(6.5)),
        );
        p.rect_filled(bar_r, CornerRadius::same(3), BG_PLOT);
        p.rect_stroke(bar_r, CornerRadius::same(3), Stroke::new(0.8_f32, BORDER), StrokeKind::Inside);

        let segs = 24usize;
        let seg_w = (bar_r.width() - 4.0) / segs as f32;
        let mid_seg = segs / 2;
        let active_segs = ((z / 3.0).clamp(-1.0, 1.0) * mid_seg as f32).round() as isize;
        for s in 0..segs {
            let sx0 = bar_r.left() + 2.0 + s as f32 * seg_w + 0.6;
            let sx1 = (sx0 + seg_w - 1.4).max(sx0 + 1.0);
            let sr = Rect::from_min_max(Pos2::new(sx0, bar_r.top() + 2.0), Pos2::new(sx1, bar_r.bottom() - 2.0));
            let lit = if active_segs >= 0 {
                s >= mid_seg && (s - mid_seg) < active_segs as usize
            } else {
                s < mid_seg && (mid_seg - 1 - s) < (-active_segs) as usize
            };
            let scol = if lit {
                if active_segs >= 0 { accent } else { CORAL }
            } else {
                Color32::from_rgb(18, 26, 40)
            };
            p.rect_filled(sr, CornerRadius::same(1), scol);
        }

        // Mini 48-token sparkline
        let sp_r = Rect::from_min_max(
            Pos2::new(bar_r.right() + 6.0, rect.top() + 2.5),
            Pos2::new(bar_r.right() + 6.0 + spark_w, rect.bottom() - 2.5),
        );
        p.rect_filled(sp_r, CornerRadius::same(3), BG_PLOT);
        p.rect_stroke(sp_r, CornerRadius::same(3), Stroke::new(0.7_f32, BORDER), StrokeKind::Inside);
        p.line_segment([Pos2::new(sp_r.left(), sp_r.center().y), Pos2::new(sp_r.right(), sp_r.center().y)], Stroke::new(0.5_f32, Color32::from_rgb(28, 40, 58)));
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

        // Numeric z + raw readout
        let z_col = if z.abs() > 1.5 { accent } else { TEXT_MID };
        p.text(
            Pos2::new(sp_r.right() + 6.0, rect.center().y),
            Align2::LEFT_CENTER,
            format!("{:+5.2}σ {raw_txt}", z),
            FontId::monospace(9.4),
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

    p.rect_filled(rect, CornerRadius::same(8), BG_PLOT);
    p.rect_stroke(rect, CornerRadius::same(8), Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);

    let pl = 28.0;
    let pr = 10.0;
    let pt = 14.0;
    let pb = 22.0;
    let pw = rect.width() - pl - pr;
    let ph = rect.height() - pt - pb;
    let bw = pw / 40.0;

    let is_null = steering.label.to_ascii_lowercase().contains("null");
    let bar_col = if is_null { PINK } else { CYAN };
    let ceil_l2 = steering.max_l2_ceiling.max(12.0);
    let max_l2 = steering
        .layer_l2_norms
        .values()
        .copied()
        .fold(ceil_l2 * 1.05, f32::max);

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
            p.rect_filled(col_r, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(236, 242, 250, 18));
        } else if QSA_LAYERS.contains(&i) {
            p.rect_filled(col_r, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(244, 114, 182, 24));
        } else if i == 1 {
            p.rect_filled(col_r, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(251, 191, 36, 28));
        }

        if TAP_LAYERS.contains(&i) {
            p.rect_filled(
                Rect::from_min_max(Pos2::new(x0 + 1.0, rect.top() + pt), Pos2::new(x0 + bw - 1.0, rect.top() + pt + 3.5)),
                CornerRadius::same(1),
                GREEN,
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
                let glow_a = (195.0 + pulse * 60.0) as u8;
                p.rect_filled(br, CornerRadius::same(2), Color32::from_rgba_unmultiplied(bar_col.r(), bar_col.g(), bar_col.b(), glow_a));
                p.text(Pos2::new(x0 + bw * 0.5, br.top() - 2.0), Align2::CENTER_BOTTOM, format!("{lv:.1}"), FontId::monospace(8.0), bar_col);
            }
        }

        if i % 4 == 0 || i == 10 || i == 27 || i == 39 {
            p.text(Pos2::new(x0 + bw * 0.5, rect.bottom() - 5.0), Align2::CENTER_BOTTOM, format!("{i}"), FontId::monospace(8.4), TEXT_DIM);
        }
    }

    // Dashed Max L2 ceiling threshold line
    let ceil_y = rect.top() + pt + ph - (ceil_l2 / max_l2) * (ph * 0.88);
    p.add(Shape::dashed_line(
        &[Pos2::new(rect.left() + pl, ceil_y), Pos2::new(rect.right() - pr, ceil_y)],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(248, 113, 113, 130)),
        5.0,
        4.0,
    ));
    p.text(Pos2::new(rect.right() - pr - 2.0, ceil_y - 2.0), Align2::RIGHT_BOTTOM, format!("L2 CEIL {:.0}", ceil_l2), FontId::monospace(8.0), CORAL);

    // Phase 1 179-Emotion Top-5 Sawtooth + subtle area ribbon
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
        draw_ribbon(&p, &pts, rect.top() + pt + ph, Color32::from_rgba_unmultiplied(251, 191, 36, 18));
        p.add(Shape::line(pts, Stroke::new(1.9_f32, AMBER)));
    }

    p.text(Pos2::new(rect.left() + 4.0, rect.top() + pt + 2.0), Align2::LEFT_TOP, "1.0", FontId::monospace(8.2), TEXT_DIM);
    p.text(Pos2::new(rect.left() + 4.0, rect.top() + pt + ph), Align2::LEFT_BOTTOM, "0.0", FontId::monospace(8.2), TEXT_DIM);

    // Hover layer HUD inspector
    if let Some(il) = hover_layer {
        let kind = if QSA_LAYERS.contains(&il) { "QSA" } else if il == 1 { "GDN·PLE" } else { "GDN" };
        let tap = if TAP_LAYERS.contains(&il) { " · LIVE TAP" } else { "" };
        let st_str = steering
            .layer_l2_norms
            .get(&format!("L{il}"))
            .map(|v| format!(" · L2={v:.2}"))
            .unwrap_or_default();
        let emo_str = atlas
            .layer_179_stats
            .get(il)
            .map(|s| format!(" · Top5={:.1}% rV={:.2} rA={:.2}", s.val_179_top5 * 100.0, s.va_val_r_v, s.va_val_r_a))
            .unwrap_or_default();
        let hud = format!("L{il} ({kind}){emo_str}{tap}{st_str}");
        let hr = Rect::from_min_size(Pos2::new(rect.left() + pl + 4.0, rect.top() + pt + 6.0), Vec2::new((pw - 8.0).min(300.0), 17.0));
        p.rect_filled(hr, CornerRadius::same(4), Color32::from_rgba_unmultiplied(6, 10, 18, 238));
        p.rect_stroke(hr, CornerRadius::same(4), Stroke::new(1.0_f32, BORDER_HI), StrokeKind::Inside);
        p.text(hr.center(), Align2::CENTER_CENTER, hud, FontId::monospace(8.6), TEXT_HI);
    }
}
