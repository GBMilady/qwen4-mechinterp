use crate::net::{spawn_chat_stream, spawn_steering_post};
use crate::types::{AtlasData, GgufPair, ScopeState, TelemetryEvent};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Frame, Margin, Pos2, Rect, RichText, Sense,
    Shape, Stroke, StrokeKind, Vec2,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

// Dark-obsidian palette
const BG_VOID: Color32 = Color32::from_rgb(5, 7, 12);
const BG_CARD: Color32 = Color32::from_rgb(11, 16, 27);
const BG_PLOT: Color32 = Color32::from_rgb(6, 9, 16);
const BORDER: Color32 = Color32::from_rgb(30, 41, 59);
const TEXT_HI: Color32 = Color32::from_rgb(236, 242, 250);
const TEXT_MID: Color32 = Color32::from_rgb(148, 163, 184);
const TEXT_DIM: Color32 = Color32::from_rgb(90, 106, 128);

const CYAN: Color32 = Color32::from_rgb(56, 189, 248);
const PINK: Color32 = Color32::from_rgb(244, 114, 182);
const GREEN: Color32 = Color32::from_rgb(52, 211, 153);
const AMBER: Color32 = Color32::from_rgb(251, 191, 36);
const CORAL: Color32 = Color32::from_rgb(248, 113, 113);
const VIOLET: Color32 = Color32::from_rgb(167, 139, 250);
const TEAL: Color32 = Color32::from_rgb(45, 212, 191);

const QSA_LAYERS: [usize; 10] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39];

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

pub struct Qwen4ScopeApp {
    pub upstream: String,
    pub atlas: AtlasData,
    pub gguf_pairs: Vec<GgufPair>,
    pub state: Arc<Mutex<ScopeState>>,
    pub repaint_ctx: Arc<Mutex<Option<egui::Context>>>,
    pub stop_flag: Arc<AtomicBool>,

    // UI local controls
    selected_pair_idx: usize,
    use_null_control: bool,
    alpha: f32,
    consent_opt_in: bool,
    prompt_text: String,
    system_prompt: String,
    temperature: f32,
    max_tokens: u32,
    chat_cancel: Arc<AtomicBool>,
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

        // Default to calm_L27_L28_L29_L30 if present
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
            consent_opt_in: true,
            prompt_text: PRESET_PROMPTS[0].1.to_string(),
            system_prompt: "Be concise, direct, and authentic.".to_string(),
            temperature: 0.4,
            max_tokens: 180,
            chat_cancel: Arc::new(AtomicBool::new(false)),
            show_l10_ghost: true,
            web_url,
        }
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

        let payload = serde_json::json!({
            "active": true,
            "gguf_path": gguf_path,
            "alpha": self.alpha,
            "consent": {
                "agent_id": "qwen",
                "opt_in": self.consent_opt_in,
                "mode": "qwen4_scope_native_live"
            }
        });
        spawn_steering_post(
            self.upstream.clone(),
            payload,
            Arc::clone(&self.state),
            Arc::clone(&self.repaint_ctx),
        );
    }

    fn disarm_steering(&self) {
        let payload = serde_json::json!({
            "active": false,
            "consent": { "agent_id": "qwen", "opt_in": true, "mode": "qwen4_scope_disarm" }
        });
        spawn_steering_post(
            self.upstream.clone(),
            payload,
            Arc::clone(&self.state),
            Arc::clone(&self.repaint_ctx),
        );
    }

    fn start_chat_stream(&mut self) {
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
        // Gentle periodic repaint for subtle pulsing indicator even while idle
        ctx.request_repaint_after(std::time::Duration::from_millis(250));

        // Snapshot minimal data needed for rendering so we never hold mutex across UI calls
        let (
            connected,
            status_msg,
            basis_loaded,
            n_emotions,
            subscribers,
            total_events,
            steering,
            steer_err,
            latest,
            trail,
            wave,
            chat_streaming,
            chat_tokens,
            chat_error,
        ) = {
            let g = self.state.lock().unwrap();
            (
                g.upstream_connected,
                g.status_msg.clone(),
                g.basis_loaded,
                g.n_emotions,
                g.subscribers,
                g.total_events,
                g.steering.clone(),
                g.last_steering_err.clone(),
                g.latest.clone(),
                g.trail.iter().cloned().collect::<Vec<_>>(),
                g.wave.iter().cloned().collect::<Vec<_>>(),
                g.chat_streaming,
                g.chat_tokens.clone(),
                g.chat_error.clone(),
            )
        };

        let is_null_armed = steering.active && steering.label.to_ascii_lowercase().contains("null");

        // ── TOP STATUS & KPI BAR ──
        egui::TopBottomPanel::top("top_bar")
            .frame(
                Frame::new()
                    .fill(BG_CARD)
                    .stroke(Stroke::new(1.0_f32, BORDER))
                    .inner_margin(Margin::symmetric(14, 8)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("QWEN4-SCOPE")
                            .strong()
                            .size(16.0)
                            .color(TEXT_HI)
                            .monospace(),
                    );
                    ui.label(
                        RichText::new("Qwen4-35B-A3B-Cyber · Live Neural Oscilloscope")
                            .size(12.5)
                            .color(TEXT_MID),
                    );
                    if let Some(url) = &self.web_url {
                        ui.label(RichText::new(format!("· web: {url}")).size(11.0).color(TEXT_DIM).monospace());
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // Instant top-bar DISARM button when armed
                        if steering.active {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("■ DISARM").strong().color(Color32::from_rgb(20, 4, 4)),
                                    )
                                    .fill(CORAL)
                                    .corner_radius(CornerRadius::same(6)),
                                )
                                .clicked()
                            {
                                self.disarm_steering();
                            }
                        }

                        // Steering pill
                        let (st_col, st_txt) = if steering.active {
                            if is_null_armed {
                                (PINK, format!("ARMED NULL · {:.2}x", steering.alpha))
                            } else {
                                (CYAN, format!("ARMED · {} ({:.2}x)", steering.label, steering.alpha))
                            }
                        } else {
                            (TEXT_DIM, "DISARMED · 0 extra ops".to_string())
                        };
                        status_pill(ui, st_col, &st_txt);

                        // Connection pill
                        let conn_col = if connected { GREEN } else { CORAL };
                        let basis_txt = if basis_loaded {
                            format!("{status_msg} · {n_emotions} emo · sub={subscribers}")
                        } else {
                            status_msg.clone()
                        };
                        status_pill(ui, conn_col, &basis_txt);

                        if ui.small_button("Clear Traces").clicked() {
                            if let Ok(mut g) = self.state.lock() {
                                g.clear_traces();
                            }
                        }
                    });
                });

                ui.add_space(6.0);

                // KPI Strip (5 cards)
                let ev = latest.as_ref();
                let dom_emo = ev
                    .and_then(|e| e.state.top5_l27.first())
                    .map(|x| format!("{} ({:+.2})", x.emotion, x.score))
                    .unwrap_or_else(|| "awaiting tokens...".to_string());
                let va_str = ev
                    .map(|e| format!("V {:+.3} · A {:+.3}", e.state.v_27, e.state.a_27))
                    .unwrap_or_else(|| "V — · A —".to_string());
                let va10_sub = ev
                    .map(|e| format!("L10: V {:+.3} A {:+.3} · ||h27||={:.1}", e.state.v_10, e.state.a_10, e.state.resid_norm_27))
                    .unwrap_or_else(|| "L10/L27 neutral-PCA denoised".to_string());
                let turb_val = ev.map(|e| e.turbulence.index).unwrap_or(0.0);
                let turb_col = if turb_val > 1.4 {
                    CORAL
                } else if turb_val > 0.7 {
                    AMBER
                } else {
                    TEAL
                };
                let turb_str = ev
                    .map(|e| format!("{:.2}  (v={:.3})", e.turbulence.index, e.turbulence.vel_va))
                    .unwrap_or_else(|| "0.00".to_string());
                let turb_sub = ev
                    .map(|e| {
                        format!(
                            "H={:.2}b · jerk={:.3} · E190 flip={:.0}%",
                            e.turbulence.entropy_bits,
                            e.turbulence.jerk_va,
                            e.turbulence.e190_flip_rate * 100.0
                        )
                    })
                    .unwrap_or_else(|| "velocity · jerk · entropy · flip".to_string());
                let spd_str = ev
                    .map(|e| format!("{:.1} tok/s", e.tok_per_s))
                    .unwrap_or_else(|| "IDLE".to_string());
                let spd_sub = ev
                    .map(|e| {
                        format!(
                            "tok #{}/ev #{} · p={:.1}% {:?}",
                            e.n_gen,
                            total_events,
                            e.prob * 100.0,
                            e.token
                        )
                    })
                    .unwrap_or_else(|| format!("events={total_events}"));
                let max_l2 = steering
                    .layer_l2_norms
                    .values()
                    .copied()
                    .fold(0.0_f32, f32::max);
                let consent_str = if steering.consent.opt_in {
                    format!("opt_in: TRUE ({})", steering.consent.agent_id)
                } else if steering.active {
                    "opt_in: OFFLINE_EVAL".to_string()
                } else {
                    "Fail-Closed Guard ARMED".to_string()
                };
                let consent_sub = format!(
                    "max L2={:.2}/{:.0} · layers={:?}",
                    max_l2, steering.max_l2_ceiling, steering.layers
                );

                ui.columns(5, |cols| {
                    kpi_box(&mut cols[0], "DOMINANT STATE (L27)", &dom_emo, CYAN, &va_str);
                    kpi_box(&mut cols[1], "VALENCE / AROUSAL", &va_str, AMBER, &va10_sub);
                    kpi_box(&mut cols[2], "EMOTIONAL TURBULENCE", &turb_str, turb_col, &turb_sub);
                    kpi_box(&mut cols[3], "DECODE TELEMETRY", &spd_str, GREEN, &spd_sub);
                    kpi_box(&mut cols[4], "CONSENT & PATCH 0074", &consent_str, PINK, &consent_sub);
                });
            });

        // ── MAIN WORKSPACE ──
        egui::CentralPanel::default()
            .frame(Frame::new().fill(BG_VOID).inner_margin(Margin::same(10)))
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                    // ROW 1: Circumplex (Left 44%) + Seismograph (Right 56%)
                    let avail_w = ui.available_width();
                    ui.horizontal_top(|ui| {
                        let left_w = (avail_w * 0.44).max(360.0);
                        let right_w = (avail_w - left_w - 10.0).max(380.0);

                        ui.allocate_ui_with_layout(
                            Vec2::new(left_w, 338.0),
                            egui::Layout::top_down(egui::Align::Min),
                            |ui| {
                                card_frame(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        card_title(ui, "179-EMOTION CIRCUMPLEX (L27) · LIVE COMET");
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                ui.checkbox(&mut self.show_l10_ghost, RichText::new("L10 ghost").size(10.5).color(TEXT_MID));
                                                ui.label(
                                                    RichText::new(format!(
                                                        "rV={:.2} rA={:.2}",
                                                        self.atlas.l27_rv, self.atlas.l27_ra
                                                    ))
                                                    .size(10.5)
                                                    .color(TEXT_DIM)
                                                    .monospace(),
                                                );
                                            },
                                        );
                                    });
                                    draw_circumplex(
                                        ui,
                                        &self.atlas,
                                        &trail,
                                        &steering,
                                        self.show_l10_ghost,
                                        Vec2::new(ui.available_width(), 242.0),
                                    );
                                    ui.add_space(4.0);
                                    draw_top5_strip(ui, latest.as_ref());
                                });
                            },
                        );

                        ui.add_space(8.0);

                        ui.allocate_ui_with_layout(
                            Vec2::new(right_w, 338.0),
                            egui::Layout::top_down(egui::Align::Min),
                            |ui| {
                                card_frame(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        card_title(ui, "EMOTIONAL TURBULENCE SEISMOGRAPH");
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                ui.label(
                                                    RichText::new("cyan=V  amber=A  coral=Turb  green=Entropy")
                                                        .size(10.5)
                                                        .color(TEXT_DIM)
                                                        .monospace(),
                                                );
                                            },
                                        );
                                    });
                                    draw_seismograph(
                                        ui,
                                        &wave,
                                        Vec2::new(ui.available_width(), 242.0),
                                    );
                                    ui.add_space(4.0);
                                    draw_turbulence_footer(ui, latest.as_ref());
                                });
                            },
                        );
                    });

                    ui.add_space(10.0);

                    // ROW 2: Champion Neurons & MoE Experts (Left 52%) + 40-Layer GDN/QSA Spine (Right 48%)
                    ui.horizontal_top(|ui| {
                        let left_w = (avail_w * 0.52).max(400.0);
                        let right_w = (avail_w - left_w - 10.0).max(340.0);

                        ui.allocate_ui_with_layout(
                            Vec2::new(left_w, 272.0),
                            egui::Layout::top_down(egui::Align::Min),
                            |ui| {
                                card_frame(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        card_title(ui, "LIVE CHAMPION NEURON, MoE EXPERT & GDN GATE METERS");
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                ui.label(
                                                    RichText::new("z-score [-3σ..+3σ] · top-8 LED")
                                                        .size(10.5)
                                                        .color(TEXT_DIM)
                                                        .monospace(),
                                                );
                                            },
                                        );
                                    });
                                    draw_champion_meters(ui, latest.as_ref());
                                });
                            },
                        );

                        ui.add_space(8.0);

                        ui.allocate_ui_with_layout(
                            Vec2::new(right_w, 272.0),
                            egui::Layout::top_down(egui::Align::Min),
                            |ui| {
                                card_frame(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        card_title(ui, "40-LAYER GDN / QSA SPINE");
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                ui.label(
                                                    RichText::new("rose=QSA · gold=179-Top5 · bar=live L2")
                                                        .size(10.5)
                                                        .color(TEXT_DIM)
                                                        .monospace(),
                                                );
                                            },
                                        );
                                    });
                                    draw_layer_spine(
                                        ui,
                                        &self.atlas,
                                        &steering,
                                        Vec2::new(ui.available_width(), 228.0),
                                    );
                                });
                            },
                        );
                    });

                    ui.add_space(10.0);

                    // ROW 3: Live Streaming Chat Playground (Left 54%) + Consensual Patch 0074 Deck (Right 46%)
                    ui.horizontal_top(|ui| {
                        let left_w = (avail_w * 0.54).max(400.0);
                        let right_w = (avail_w - left_w - 10.0).max(340.0);

                        ui.allocate_ui_with_layout(
                            Vec2::new(left_w, 290.0),
                            egui::Layout::top_down(egui::Align::Min),
                            |ui| {
                                card_frame(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        card_title(ui, "LIVE STREAMING CHAT PLAYGROUND");
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                ui.label(
                                                    RichText::new("logprob heat: green>85% amber>45% coral<45%")
                                                        .size(10.0)
                                                        .color(TEXT_DIM)
                                                        .monospace(),
                                                );
                                            },
                                        );
                                    });

                                    // Preset buttons
                                    ui.horizontal_wrapped(|ui| {
                                        for (label, text) in PRESET_PROMPTS {
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new(*label).size(10.5).color(TEXT_HI),
                                                    )
                                                    .fill(Color32::from_rgb(19, 28, 45))
                                                    .stroke(Stroke::new(1.0_f32, BORDER))
                                                    .corner_radius(CornerRadius::same(4)),
                                                )
                                                .clicked()
                                            {
                                                self.prompt_text = (*text).to_string();
                                            }
                                        }
                                    });
                                    ui.add_space(4.0);

                                    // Prompt input
                                    ui.add(
                                        egui::TextEdit::multiline(&mut self.prompt_text)
                                            .desired_rows(2)
                                            .desired_width(f32::INFINITY)
                                            .font(FontId::monospace(11.5)),
                                    );
                                    ui.add_space(4.0);

                                    // Controls row
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new("temp:").size(11.0).color(TEXT_MID).monospace());
                                        ui.add(
                                            egui::DragValue::new(&mut self.temperature)
                                                .speed(0.05)
                                                .range(0.0..=1.5)
                                                .fixed_decimals(2),
                                        );
                                        ui.label(RichText::new("max_tok:").size(11.0).color(TEXT_MID).monospace());
                                        ui.add(
                                            egui::DragValue::new(&mut self.max_tokens)
                                                .speed(8)
                                                .range(16..=1024),
                                        );

                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            if chat_streaming {
                                                if ui
                                                    .add(
                                                        egui::Button::new(
                                                            RichText::new("■ STOP")
                                                                .strong()
                                                                .color(Color32::from_rgb(20, 4, 4)),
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
                                                        RichText::new("▶ STREAM LIVE")
                                                            .strong()
                                                            .color(Color32::from_rgb(3, 24, 16)),
                                                    )
                                                    .fill(GREEN),
                                                )
                                                .clicked()
                                            {
                                                self.start_chat_stream();
                                            }
                                        });
                                    });

                                    ui.add_space(6.0);

                                    // Token heatmap output
                                    Frame::new()
                                        .fill(BG_PLOT)
                                        .stroke(Stroke::new(1.0_f32, BORDER))
                                        .corner_radius(CornerRadius::same(6))
                                        .inner_margin(Margin::same(8))
                                        .show(ui, |ui| {
                                            egui::ScrollArea::vertical()
                                                .id_salt("chat_scroll")
                                                .max_height(132.0)
                                                .stick_to_bottom(true)
                                                .show(ui, |ui| {
                                                    ui.set_min_width(ui.available_width());
                                                    if let Some(err) = &chat_error {
                                                        ui.label(RichText::new(err).color(CORAL).monospace().size(11.5));
                                                    } else if chat_tokens.is_empty() {
                                                        ui.label(
                                                            RichText::new("Click ▶ STREAM LIVE to stream tokens from Qwen4-35B-A3B-Cyber while toggling Patch 0074 steering sliders live...")
                                                                .color(TEXT_DIM)
                                                                .monospace()
                                                                .size(11.0),
                                                        );
                                                    } else {
                                                        ui.horizontal_wrapped(|ui| {
                                                            ui.spacing_mut().item_spacing = Vec2::new(1.0, 2.0);
                                                            for tok in &chat_tokens {
                                                                let p = tok.prob.unwrap_or(0.95);
                                                                let bg = if p > 0.85 {
                                                                    Color32::from_rgba_unmultiplied(52, 211, 153, 34)
                                                                } else if p > 0.45 {
                                                                    Color32::from_rgba_unmultiplied(251, 191, 36, 54)
                                                                } else {
                                                                    Color32::from_rgba_unmultiplied(248, 113, 113, 76)
                                                                };
                                                                let display = tok.text.replace('\n', "↵\n");
                                                                let resp = ui.label(
                                                                    RichText::new(display)
                                                                        .monospace()
                                                                        .size(12.0)
                                                                        .color(TEXT_HI)
                                                                        .background_color(bg),
                                                                );
                                                                resp.on_hover_ui(|ui| {
                                                                    ui.label(
                                                                        RichText::new(format!("token: {:?}", tok.text))
                                                                            .monospace()
                                                                            .strong(),
                                                                    );
                                                                    if let (Some(lp), Some(pr)) = (tok.logprob, tok.prob) {
                                                                        ui.label(
                                                                            RichText::new(format!(
                                                                                "p={:.1}%  logprob={:.3}",
                                                                                pr * 100.0,
                                                                                lp
                                                                            ))
                                                                            .monospace(),
                                                                        );
                                                                    }
                                                                    if let (Some(v), Some(a)) = (tok.v_27, tok.a_27) {
                                                                        ui.label(
                                                                            RichText::new(format!(
                                                                                "L27: V={:+.3} A={:+.3} ({})",
                                                                                v,
                                                                                a,
                                                                                tok.top_emotion.as_deref().unwrap_or("—")
                                                                            ))
                                                                            .monospace()
                                                                            .color(CYAN),
                                                                        );
                                                                    }
                                                                    if !tok.steered_label.is_empty() {
                                                                        ui.label(
                                                                            RichText::new(format!("steered: {}", tok.steered_label))
                                                                                .monospace()
                                                                                .color(PINK),
                                                                        );
                                                                    }
                                                                });
                                                            }
                                                        });
                                                    }
                                                });
                                        });
                                });
                            },
                        );

                        ui.add_space(8.0);

                        ui.allocate_ui_with_layout(
                            Vec2::new(right_w, 290.0),
                            egui::Layout::top_down(egui::Align::Min),
                            |ui| {
                                card_frame(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        card_title(ui, "CONSENSUAL PATCH 0074 STEERING DECK");
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                ui.checkbox(
                                                    &mut self.consent_opt_in,
                                                    RichText::new("qwen opt_in").size(11.0).color(PINK).monospace(),
                                                );
                                            },
                                        );
                                    });

                                    // Concept dropdown + Target/NULL toggle
                                    ui.horizontal(|ui| {
                                        let cur_name = self
                                            .gguf_pairs
                                            .get(self.selected_pair_idx)
                                            .map(|p| p.display_name.as_str())
                                            .unwrap_or("(no GGUFs found)");
                                        egui::ComboBox::from_id_salt("concept_combo")
                                            .selected_text(RichText::new(cur_name).monospace().size(11.5))
                                            .width((ui.available_width() - 155.0).max(140.0))
                                            .show_ui(ui, |ui| {
                                                for (idx, p) in self.gguf_pairs.iter().enumerate() {
                                                    ui.selectable_value(
                                                        &mut self.selected_pair_idx,
                                                        idx,
                                                        RichText::new(&p.display_name).monospace().size(11.5),
                                                    );
                                                }
                                            });

                                        let tgt_btn = ui.add(
                                            egui::Button::new(
                                                RichText::new("TARGET").size(10.5).strong().color(if !self.use_null_control {
                                                    Color32::from_rgb(4, 16, 28)
                                                } else {
                                                    TEXT_MID
                                                }),
                                            )
                                            .fill(if !self.use_null_control { CYAN } else { Color32::from_rgb(18, 26, 40) }),
                                        );
                                        if tgt_btn.clicked() {
                                            self.use_null_control = false;
                                        }

                                        let null_btn = ui.add(
                                            egui::Button::new(
                                                RichText::new("NULL").size(10.5).strong().color(if self.use_null_control {
                                                    Color32::from_rgb(24, 4, 16)
                                                } else {
                                                    TEXT_MID
                                                }),
                                            )
                                            .fill(if self.use_null_control { PINK } else { Color32::from_rgb(18, 26, 40) }),
                                        );
                                        if null_btn.clicked() {
                                            self.use_null_control = true;
                                        }
                                    });

                                    ui.add_space(6.0);

                                    // Alpha slider + ENGAGE + DISARM
                                    ui.horizontal(|ui| {
                                        let rel_suffix = format!("x ({:.2} rel)", self.alpha * 0.05);
                                        ui.label(RichText::new("alpha:").size(11.5).color(TEXT_MID).monospace());
                                        ui.add(
                                            egui::Slider::new(&mut self.alpha, 0.2..=5.0)
                                                .step_by(0.1)
                                                .fixed_decimals(1)
                                                .suffix(rel_suffix),
                                        );
                                    });
                                    ui.add_space(4.0);
                                    ui.horizontal(|ui| {
                                        let eng_col = if self.use_null_control { PINK } else { CYAN };
                                        let eng_lbl = if self.use_null_control {
                                            "⚡ ENGAGE ORTHOGONAL NULL"
                                        } else {
                                            "⚡ ENGAGE TARGET VECTOR"
                                        };
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new(eng_lbl)
                                                        .strong()
                                                        .size(11.5)
                                                        .color(Color32::from_rgb(5, 14, 24)),
                                                )
                                                .fill(eng_col)
                                                .min_size(Vec2::new(190.0, 28.0)),
                                            )
                                            .clicked()
                                        {
                                            self.engage_steering();
                                        }

                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new("■ DISARM KILL-SWITCH")
                                                        .strong()
                                                        .size(11.5)
                                                        .color(Color32::from_rgb(24, 4, 4)),
                                                )
                                                .fill(CORAL)
                                                .min_size(Vec2::new(160.0, 28.0)),
                                            )
                                            .clicked()
                                        {
                                            self.disarm_steering();
                                        }
                                    });

                                    if let Some(err) = &steer_err {
                                        ui.add_space(4.0);
                                        ui.label(
                                            RichText::new(format!("Guard Rejected: {err}"))
                                                .color(CORAL)
                                                .size(10.5)
                                                .monospace(),
                                        );
                                    }

                                    ui.add_space(6.0);
                                    ui.label(
                                        RichText::new("LIVE PATCH 0074 AUDIT TRAIL")
                                            .size(10.0)
                                            .color(TEXT_DIM)
                                            .monospace(),
                                    );
                                    Frame::new()
                                        .fill(BG_PLOT)
                                        .stroke(Stroke::new(1.0_f32, BORDER))
                                        .corner_radius(CornerRadius::same(6))
                                        .inner_margin(Margin::same(7))
                                        .show(ui, |ui| {
                                            egui::ScrollArea::vertical()
                                                .id_salt("audit_scroll")
                                                .max_height(106.0)
                                                .show(ui, |ui| {
                                                    ui.set_min_width(ui.available_width());
                                                    if steering.audit_recent.is_empty() {
                                                        ui.label(
                                                            RichText::new("No Patch 0074 swaps recorded yet.")
                                                                .color(TEXT_DIM)
                                                                .monospace()
                                                                .size(10.5),
                                                        );
                                                    } else {
                                                        for entry in steering.audit_recent.iter().rev().take(8) {
                                                            let action = entry["action"].as_str().unwrap_or("event");
                                                            let ts = entry["ts_utc"].as_str().unwrap_or("");
                                                            let lbl = entry["label"].as_str().unwrap_or("—");
                                                            let alpha_v = entry["alpha"].as_f64().unwrap_or(0.0);
                                                            let ms = entry["swap_ms"].as_f64().unwrap_or(0.0);
                                                            let col = match action {
                                                                "disarm" => CORAL,
                                                                _ if lbl.to_ascii_lowercase().contains("null") => PINK,
                                                                _ => CYAN,
                                                            };
                                                            ui.label(
                                                                RichText::new(format!(
                                                                    "{ts}  {action:<6}  {lbl}  α={alpha_v:.2}  ({ms:.2}ms)"
                                                                ))
                                                                .color(col)
                                                                .monospace()
                                                                .size(10.2),
                                                            );
                                                        }
                                                    }
                                                });
                                        });
                                });
                            },
                        );
                    });
                });
            });
    }
}

fn apply_obsidian_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = BG_VOID;
    visuals.panel_fill = BG_VOID;
    visuals.extreme_bg_color = BG_PLOT;
    visuals.faint_bg_color = Color32::from_rgb(15, 22, 36);
    visuals.widgets.noninteractive.bg_fill = BG_CARD;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_HI);
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(18, 26, 42);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(26, 38, 60);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, CYAN);
    visuals.widgets.active.bg_fill = Color32::from_rgb(32, 48, 76);
    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(56, 189, 248, 60);
    visuals.selection.stroke = Stroke::new(1.0_f32, CYAN);
    ctx.set_visuals(visuals);
}

fn card_frame(ui: &mut egui::Ui, add_contents: impl FnOnce(&mut egui::Ui)) {
    Frame::new()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            add_contents(ui);
        });
}

fn card_title(ui: &mut egui::Ui, text: &str) {
    ui.label(
        RichText::new(text)
            .strong()
            .size(11.5)
            .color(TEXT_HI)
            .monospace(),
    );
}

fn status_pill(ui: &mut egui::Ui, dot_col: Color32, text: &str) {
    Frame::new()
        .fill(Color32::from_rgb(15, 23, 42))
        .stroke(Stroke::new(1.0_f32, BORDER))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(9, 3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                ui.painter().circle_filled(rect.center(), 4.0, dot_col);
                ui.label(RichText::new(text).size(10.8).color(TEXT_HI).monospace());
            });
        });
}

fn kpi_box(ui: &mut egui::Ui, lbl: &str, val: &str, col: Color32, sub: &str) {
    Frame::new()
        .fill(BG_PLOT)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(RichText::new(lbl).size(9.5).color(TEXT_DIM).monospace());
            ui.label(RichText::new(val).size(14.5).strong().color(col).monospace());
            ui.label(RichText::new(sub).size(9.8).color(TEXT_MID).monospace());
        });
}

fn cluster_color(cluster: &str) -> Color32 {
    match cluster {
        "Exuberant Joy" => GREEN,
        "Peaceful Contentment" => CYAN,
        "Compassionate Gratitude" => Color32::from_rgb(96, 165, 250),
        "Competitive Pride" => AMBER,
        "Playful Amusement" => PINK,
        "Depleted Disengagement" => TEXT_MID,
        "Vigilant Suspicion" => Color32::from_rgb(251, 146, 60),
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
    steering: &crate::types::SteeringState,
    show_l10: bool,
    size: Vec2,
) {
    let (rect, _resp) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter_at(rect);

    p.rect_filled(rect, CornerRadius::same(8), BG_PLOT);
    p.rect_stroke(rect, CornerRadius::same(8), Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);

    let center = rect.center();
    let max_v = atlas.max_abs_v.max(0.35);
    let max_a = atlas.max_abs_a.max(0.35);
    let sx = (rect.width() * 0.43) / max_v;
    let sy = (rect.height() * 0.42) / max_a;
    let to_pos = |v: f32, a: f32| -> Pos2 {
        Pos2::new(
            (center.x + v * sx).clamp(rect.left() + 8.0, rect.right() - 8.0),
            (center.y - a * sy).clamp(rect.top() + 8.0, rect.bottom() - 8.0),
        )
    };

    // Subtle concentric rings + axes
    for frac in [0.33_f32, 0.66, 1.0] {
        let r = (rect.height() * 0.42) * frac;
        p.circle_stroke(center, r, Stroke::new(0.6_f32, Color32::from_rgb(22, 32, 48)));
    }
    p.line_segment(
        [Pos2::new(rect.left() + 12.0, center.y), Pos2::new(rect.right() - 12.0, center.y)],
        Stroke::new(1.0_f32, BORDER),
    );
    p.line_segment(
        [Pos2::new(center.x, rect.top() + 12.0), Pos2::new(center.x, rect.bottom() - 12.0)],
        Stroke::new(1.0_f32, BORDER),
    );

    let ax_font = FontId::monospace(9.5);
    p.text(Pos2::new(rect.right() - 8.0, center.y - 6.0), Align2::RIGHT_BOTTOM, "+Val", ax_font.clone(), TEXT_DIM);
    p.text(Pos2::new(rect.left() + 8.0, center.y - 6.0), Align2::LEFT_BOTTOM, "-Val", ax_font.clone(), TEXT_DIM);
    p.text(Pos2::new(center.x + 5.0, rect.top() + 6.0), Align2::LEFT_TOP, "+Aro", ax_font.clone(), TEXT_DIM);
    p.text(Pos2::new(center.x + 5.0, rect.bottom() - 6.0), Align2::LEFT_BOTTOM, "-Aro", ax_font.clone(), TEXT_DIM);

    // 179 emotion cloud
    let landmarks = [
        "calm", "grateful", "desperate", "frustrated", "sluggish", "vigilant", "playful",
        "furious", "blissful",
    ];
    let mut target_coord: Option<Pos2> = None;
    let lbl_low = steering.label.to_ascii_lowercase();
    let is_null = lbl_low.contains("null");
    let steered_key = [
        "calm", "grateful", "desperate", "frustrated", "sluggish", "vigilant", "playful",
    ]
    .iter()
    .copied()
    .find(|k| lbl_low.contains(k));

    for c in &atlas.l27_coords {
        let pos = to_pos(c.proj_v_val, c.proj_a_val);
        let col = cluster_color(&c.cluster_name);
        let faint = Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 145);
        p.circle_filled(pos, 2.5, faint);
        if landmarks.contains(&c.emotion.as_str()) {
            p.text(
                Pos2::new(pos.x + 4.0, pos.y - 2.0),
                Align2::LEFT_CENTER,
                &c.emotion,
                FontId::monospace(9.0),
                Color32::from_rgb(175, 190, 210),
            );
        }
        if steered_key == Some(c.emotion.as_str()) {
            target_coord = Some(pos);
        }
    }

    // Active Patch 0074 steering overlay
    if steering.active {
        if is_null {
            let r = 52.0;
            let mut ring_pts = Vec::with_capacity(49);
            for i in 0..=48 {
                let ang = (i as f32 / 48.0) * std::f32::consts::TAU;
                ring_pts.push(Pos2::new(center.x + ang.cos() * r, center.y + ang.sin() * r));
            }
            p.add(Shape::dashed_line(&ring_pts, Stroke::new(1.8_f32, PINK), 6.0, 4.0));
            p.text(
                Pos2::new(center.x, center.y - r - 6.0),
                Align2::CENTER_BOTTOM,
                "ORTHOGONAL NULL CONTROL",
                FontId::monospace(9.5),
                PINK,
            );
        } else if let Some(tp) = target_coord {
            p.line_segment([center, tp], Stroke::new(2.2_f32, CYAN));
            p.circle_stroke(tp, 8.0, Stroke::new(1.8_f32, CYAN));
        } else if lbl_low.contains("pos_valence") {
            let tp = Pos2::new(center.x + rect.width() * 0.34, center.y);
            p.line_segment([center, tp], Stroke::new(2.2_f32, CYAN));
            p.circle_stroke(tp, 7.0, Stroke::new(1.8_f32, CYAN));
        } else if lbl_low.contains("pos_arousal") {
            let tp = Pos2::new(center.x, center.y - rect.height() * 0.34);
            p.line_segment([center, tp], Stroke::new(2.2_f32, AMBER));
            p.circle_stroke(tp, 7.0, Stroke::new(1.8_f32, AMBER));
        }
    }

    // Glowing Comet Trail of Qwen4-Cyber's live (V_27, A_27) state
    if !trail.is_empty() {
        let n = trail.len();
        for i in 1..n {
            let frac = i as f32 / n as f32;
            let p0 = to_pos(trail[i - 1].state.v_27, trail[i - 1].state.a_27);
            let p1 = to_pos(trail[i].state.v_27, trail[i].state.a_27);
            let alpha = (frac.powf(1.5) * 235.0) as u8;
            let width = 0.8 + frac * 2.6;
            let col = if is_null && steering.active {
                Color32::from_rgba_unmultiplied(PINK.r(), PINK.g(), PINK.b(), alpha)
            } else {
                Color32::from_rgba_unmultiplied(CYAN.r(), CYAN.g(), CYAN.b(), alpha)
            };
            p.line_segment([p0, p1], Stroke::new(width, col));
        }

        let head = trail.last().unwrap();
        if show_l10 {
            let gpos = to_pos(head.state.v_10, head.state.a_10);
            p.circle_stroke(gpos, 5.5, Stroke::new(1.4_f32, Color32::from_rgba_unmultiplied(251, 191, 36, 175)));
            p.text(
                Pos2::new(gpos.x + 7.0, gpos.y),
                Align2::LEFT_CENTER,
                "L10",
                FontId::monospace(8.5),
                AMBER,
            );
        }

        let hpos = to_pos(head.state.v_27, head.state.a_27);
        let halo_col = if head.turbulence.index > 1.2 { CORAL } else { CYAN };
        p.circle_filled(
            hpos,
            12.0,
            Color32::from_rgba_unmultiplied(halo_col.r(), halo_col.g(), halo_col.b(), 36),
        );
        p.circle_filled(
            hpos,
            7.0,
            Color32::from_rgba_unmultiplied(halo_col.r(), halo_col.g(), halo_col.b(), 88),
        );
        p.circle_filled(hpos, 4.0, TEXT_HI);
        p.circle_stroke(hpos, 4.5, Stroke::new(1.6_f32, halo_col));
    }
}

fn draw_top5_strip(ui: &mut egui::Ui, latest: Option<&TelemetryEvent>) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("TOP-5:").size(10.0).color(TEXT_DIM).monospace());
        if let Some(ev) = latest {
            for (i, emo) in ev.state.top5_l27.iter().take(5).enumerate() {
                let col = if i == 0 { CYAN } else if i == 1 { TEAL } else { TEXT_MID };
                Frame::new()
                    .fill(Color32::from_rgb(14, 21, 35))
                    .stroke(Stroke::new(0.8_f32, if i == 0 { CYAN } else { BORDER }))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(Margin::symmetric(6, 2))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(format!("{} {:+.2}", emo.emotion, emo.score))
                                .size(10.2)
                                .color(col)
                                .monospace(),
                        );
                    });
            }
        } else {
            ui.label(RichText::new("awaiting live tokens...").size(10.2).color(TEXT_DIM).monospace());
        }
    });
}

fn draw_seismograph(ui: &mut egui::Ui, wave: &[TelemetryEvent], size: Vec2) {
    let (rect, _resp) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter_at(rect);

    p.rect_filled(rect, CornerRadius::same(8), BG_PLOT);
    p.rect_stroke(rect, CornerRadius::same(8), Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);

    let pad_l = 42.0;
    let pad_r = 10.0;
    let pad_t = 10.0;
    let pad_b = 10.0;
    let inner = Rect::from_min_max(
        Pos2::new(rect.left() + pad_l, rect.top() + pad_t),
        Pos2::new(rect.right() - pad_r, rect.bottom() - pad_b),
    );

    // Split into 2 stacked oscilloscope panes:
    // Top 52%: Valence (cyan) & Arousal (amber) centered at 0
    // Bottom 48%: Turbulence Index (coral/pink) & Entropy bits (emerald)
    let split_y = inner.top() + inner.height() * 0.52;
    let top_r = Rect::from_min_max(inner.min, Pos2::new(inner.right(), split_y - 4.0));
    let bot_r = Rect::from_min_max(Pos2::new(inner.left(), split_y + 4.0), inner.max);

    // Divider & zero line
    p.line_segment(
        [Pos2::new(rect.left() + 6.0, split_y), Pos2::new(rect.right() - 6.0, split_y)],
        Stroke::new(1.0_f32, BORDER),
    );
    p.line_segment(
        [Pos2::new(top_r.left(), top_r.center().y), Pos2::new(top_r.right(), top_r.center().y)],
        Stroke::new(0.8_f32, Color32::from_rgb(35, 48, 68)),
    );

    // Labels
    let lf = FontId::monospace(9.0);
    p.text(Pos2::new(rect.left() + 6.0, top_r.top() + 4.0), Align2::LEFT_TOP, "+V/+A", lf.clone(), CYAN);
    p.text(Pos2::new(rect.left() + 6.0, top_r.center().y), Align2::LEFT_CENTER, " 0.0", lf.clone(), TEXT_DIM);
    p.text(Pos2::new(rect.left() + 6.0, top_r.bottom() - 4.0), Align2::LEFT_BOTTOM, "-V/-A", lf.clone(), AMBER);

    p.text(Pos2::new(rect.left() + 6.0, bot_r.top() + 4.0), Align2::LEFT_TOP, "TURB", lf.clone(), CORAL);
    p.text(Pos2::new(rect.left() + 6.0, bot_r.bottom() - 4.0), Align2::LEFT_BOTTOM, "H(b)", lf.clone(), GREEN);

    // Vertical time gridlines
    for g in 1..6 {
        let gx = inner.left() + inner.width() * (g as f32 / 6.0);
        p.line_segment(
            [Pos2::new(gx, inner.top()), Pos2::new(gx, inner.bottom())],
            Stroke::new(0.6_f32, Color32::from_rgb(18, 26, 40)),
        );
    }

    if wave.len() < 2 {
        p.text(
            inner.center(),
            Align2::CENTER_CENTER,
            "Waiting for live token stream...",
            FontId::monospace(11.5),
            TEXT_DIM,
        );
        return;
    }

    let n = wave.len();
    let max_va = wave
        .iter()
        .map(|e| e.state.v_27.abs().max(e.state.a_27.abs()))
        .fold(0.35_f32, f32::max);
    let max_turb = wave
        .iter()
        .map(|e| e.turbulence.index)
        .fold(1.5_f32, f32::max);
    let max_ent = wave
        .iter()
        .map(|e| e.turbulence.entropy_bits)
        .fold(4.0_f32, f32::max);

    let x_at = |i: usize| -> f32 {
        top_r.left() + (i as f32 / (n - 1).max(1) as f32) * top_r.width()
    };

    let mut pts_v = Vec::with_capacity(n);
    let mut pts_a = Vec::with_capacity(n);
    let mut pts_t = Vec::with_capacity(n);
    let mut pts_h = Vec::with_capacity(n);

    for (i, ev) in wave.iter().enumerate() {
        let x = x_at(i);
        let yv = top_r.center().y - (ev.state.v_27 / max_va).clamp(-1.0, 1.0) * (top_r.height() * 0.46);
        let ya = top_r.center().y - (ev.state.a_27 / max_va).clamp(-1.0, 1.0) * (top_r.height() * 0.46);
        let yt = bot_r.bottom() - (ev.turbulence.index / max_turb).clamp(0.0, 1.0) * (bot_r.height() * 0.90);
        let yh = bot_r.bottom() - (ev.turbulence.entropy_bits / max_ent).clamp(0.0, 1.0) * (bot_r.height() * 0.90);

        pts_v.push(Pos2::new(x, yv));
        pts_a.push(Pos2::new(x, ya));
        pts_t.push(Pos2::new(x, yt));
        pts_h.push(Pos2::new(x, yh));

        // Subtle steering band tint whenever steering was active on that token
        if ev.steering.active {
            let bw = (top_r.width() / n as f32).max(1.5);
            let sc = if ev.steering.label.to_ascii_lowercase().contains("null") {
                Color32::from_rgba_unmultiplied(PINK.r(), PINK.g(), PINK.b(), 16)
            } else {
                Color32::from_rgba_unmultiplied(CYAN.r(), CYAN.g(), CYAN.b(), 16)
            };
            p.rect_filled(
                Rect::from_min_max(Pos2::new(x - bw * 0.5, inner.top()), Pos2::new(x + bw * 0.5, inner.bottom())),
                CornerRadius::ZERO,
                sc,
            );
        }
    }

    p.add(Shape::line(pts_a, Stroke::new(1.6_f32, AMBER)));
    p.add(Shape::line(pts_v, Stroke::new(2.0_f32, CYAN)));
    p.add(Shape::line(pts_h, Stroke::new(1.5_f32, GREEN)));
    p.add(Shape::line(pts_t, Stroke::new(2.0_f32, CORAL)));
}

fn draw_turbulence_footer(ui: &mut egui::Ui, latest: Option<&TelemetryEvent>) {
    ui.horizontal(|ui| {
        if let Some(ev) = latest {
            let t = &ev.turbulence;
            ui.label(
                RichText::new(format!(
                    "||ΔVA||={:.4}   accel={:+.4}   jerk={:.4}   var12={:.5}   H={:.2} bits   L21·E190 flip={:.0}%",
                    t.vel_va,
                    t.accel_va,
                    t.jerk_va,
                    t.rolling_var_va,
                    t.entropy_bits,
                    t.e190_flip_rate * 100.0
                ))
                .size(10.3)
                .color(TEXT_MID)
                .monospace(),
            );
        } else {
            ui.label(
                RichText::new("vel_va · accel_va · jerk_va · rolling_var_va · entropy_bits · e190_flip_rate")
                    .size(10.3)
                    .color(TEXT_DIM)
                    .monospace(),
            );
        }
    });
}

fn draw_champion_meters(ui: &mut egui::Ui, latest: Option<&TelemetryEvent>) {
    let ch = latest.map(|e| &e.champions);

    let experts = [
        ("L21 GDN E190", "#1 Gratitude/+V", ch.map(|c| &c.L21_E190), GREEN),
        ("L16 GDN E069", "22.9x +V Expert", ch.map(|c| &c.L16_E069), CYAN),
        ("L21 GDN E041", "4.7x -V Expert", ch.map(|c| &c.L21_E041), CORAL),
    ];

    for (id, role, sample, accent) in experts {
        let (logit, z, fired, wt) = sample
            .map(|s| (s.logit, s.z, s.in_top8, s.weight))
            .unwrap_or((0.0, 0.0, false, 0.0));
        draw_vu_row(
            ui,
            id,
            role,
            z,
            &format!("lg={:+.2} w={:.2}", logit, wt),
            Some((fired, accent)),
            accent,
        );
    }

    ui.add_space(3.0);

    let neurons = [
        ("L14 GDN N403", "+1.985 +V SwiGLU", ch.map(|c| &c.L14_N403), CYAN),
        ("L14 GDN N490", "+1.980 +V SwiGLU", ch.map(|c| &c.L14_N490), TEAL),
        ("L15 QSA N071", "-1.915 -V SwiGLU", ch.map(|c| &c.L15_N071), PINK),
        ("L30 GDN N128", "+1.272 #1 Arousal", ch.map(|c| &c.L30_N128), AMBER),
        ("L28 H26 β-gt", "GDN Val Update", ch.map(|c| &c.L28_H26), VIOLET),
        ("L14 H09 α-gt", "GDN Aro Decay", ch.map(|c| &c.L14_H09), Color32::from_rgb(251, 146, 60)),
    ];

    for (id, role, sample, accent) in neurons {
        let (val, z) = sample.map(|s| (s.val, s.z)).unwrap_or((0.0, 0.0));
        draw_vu_row(ui, id, role, z, &format!("v={:+.3}", val), None, accent);
    }
}

fn draw_vu_row(
    ui: &mut egui::Ui,
    id: &str,
    role: &str,
    z: f32,
    raw_txt: &str,
    led: Option<(bool, Color32)>,
    accent: Color32,
) {
    let row_h = 20.5;
    let avail_w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, row_h), Sense::hover());
    let p = ui.painter_at(rect);

    // Optional top-8 firing LED
    let mut x = rect.left() + 2.0;
    if let Some((fired, lcol)) = led {
        let c = Pos2::new(x + 5.0, rect.center().y);
        if fired {
            p.circle_filled(c, 6.5, Color32::from_rgba_unmultiplied(lcol.r(), lcol.g(), lcol.b(), 65));
            p.circle_filled(c, 3.8, lcol);
        } else {
            p.circle_filled(c, 3.4, Color32::from_rgb(28, 38, 54));
            p.circle_stroke(c, 3.4, Stroke::new(0.8_f32, BORDER));
        }
    }
    x += 15.0;

    p.text(Pos2::new(x, rect.center().y), Align2::LEFT_CENTER, id, FontId::monospace(10.5), TEXT_HI);
    x += 98.0;
    p.text(Pos2::new(x, rect.center().y), Align2::LEFT_CENTER, role, FontId::monospace(9.5), TEXT_DIM);
    x += 116.0;

    // Bidirectional z-bar [-3..+3]
    let right_txt_w = 138.0;
    let bar_w = (rect.right() - right_txt_w - x).max(70.0);
    let bar_r = Rect::from_min_max(
        Pos2::new(x, rect.top() + 4.5),
        Pos2::new(x + bar_w, rect.bottom() - 4.5),
    );
    p.rect_filled(bar_r, CornerRadius::same(3), BG_PLOT);
    p.rect_stroke(bar_r, CornerRadius::same(3), Stroke::new(0.8_f32, BORDER), StrokeKind::Inside);

    let mid_x = bar_r.center().x;
    p.line_segment(
        [Pos2::new(mid_x, bar_r.top()), Pos2::new(mid_x, bar_r.bottom())],
        Stroke::new(1.0_f32, Color32::from_rgb(55, 70, 92)),
    );

    let norm = (z / 3.0).clamp(-1.0, 1.0);
    if norm.abs() > 0.01 {
        let fill_col = if norm >= 0.0 { accent } else { CORAL };
        let (x0, x1) = if norm >= 0.0 {
            (mid_x, mid_x + norm * (bar_r.width() * 0.49))
        } else {
            (mid_x + norm * (bar_r.width() * 0.49), mid_x)
        };
        p.rect_filled(
            Rect::from_min_max(Pos2::new(x0, bar_r.top() + 1.5), Pos2::new(x1, bar_r.bottom() - 1.5)),
            CornerRadius::same(2),
            fill_col,
        );
    }

    // Numeric z + raw readout
    let z_col = if z.abs() > 1.5 { accent } else { TEXT_MID };
    p.text(
        Pos2::new(bar_r.right() + 6.0, rect.center().y),
        Align2::LEFT_CENTER,
        format!("{:+5.2}σ  {raw_txt}", z),
        FontId::monospace(9.8),
        z_col,
    );
}

fn draw_layer_spine(
    ui: &mut egui::Ui,
    atlas: &AtlasData,
    steering: &crate::types::SteeringState,
    size: Vec2,
) {
    let (rect, _resp) = ui.allocate_exact_size(size, Sense::hover());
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
    let max_l2 = steering
        .layer_l2_norms
        .values()
        .copied()
        .fold(8.0_f32, f32::max);

    for i in 0..40 {
        let x0 = rect.left() + pl + i as f32 * bw;
        let col_r = Rect::from_min_max(
            Pos2::new(x0, rect.top() + pt),
            Pos2::new(x0 + bw, rect.top() + pt + ph),
        );

        if QSA_LAYERS.contains(&i) {
            p.rect_filled(col_r, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(244, 114, 182, 24));
        } else if i == 1 {
            p.rect_filled(col_r, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(251, 191, 36, 26));
        }

        // Highlight telemetry tap layers subtly along top edge
        if matches!(i, 10 | 14 | 15 | 16 | 21 | 27 | 28 | 30) {
            p.rect_filled(
                Rect::from_min_max(Pos2::new(x0 + 1.0, rect.top() + pt), Pos2::new(x0 + bw - 1.0, rect.top() + pt + 3.0)),
                CornerRadius::ZERO,
                Color32::from_rgba_unmultiplied(52, 211, 153, 180),
            );
        }

        let key = format!("L{i}");
        if let Some(&lv) = steering.layer_l2_norms.get(&key) {
            if lv > 0.0 {
                let bh = (lv / max_l2) * (ph * 0.85);
                let br = Rect::from_min_max(
                    Pos2::new(x0 + 1.5, rect.top() + pt + ph - bh),
                    Pos2::new(x0 + bw - 1.5, rect.top() + pt + ph),
                );
                p.rect_filled(br, CornerRadius::same(2), bar_col);
                p.text(
                    Pos2::new(x0 + bw * 0.5, br.top() - 3.0),
                    Align2::CENTER_BOTTOM,
                    format!("{lv:.1}"),
                    FontId::monospace(8.2),
                    bar_col,
                );
            }
        }

        if i % 4 == 0 || i == 10 || i == 27 || i == 39 {
            p.text(
                Pos2::new(x0 + bw * 0.5, rect.bottom() - 6.0),
                Align2::CENTER_BOTTOM,
                format!("{i}"),
                FontId::monospace(8.5),
                TEXT_DIM,
            );
        }
    }

    // Phase 1 179-emotion top-5 sawtooth polyline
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
        p.add(Shape::line(pts, Stroke::new(1.8_f32, AMBER)));
    }

    p.text(
        Pos2::new(rect.left() + 4.0, rect.top() + pt + 2.0),
        Align2::LEFT_TOP,
        "1.0",
        FontId::monospace(8.5),
        TEXT_DIM,
    );
    p.text(
        Pos2::new(rect.left() + 4.0, rect.top() + pt + ph),
        Align2::LEFT_BOTTOM,
        "0.0",
        FontId::monospace(8.5),
        TEXT_DIM,
    );
}
