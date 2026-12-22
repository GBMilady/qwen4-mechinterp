use crate::dock::{build_cyber_dock_style, ScopePane, WorkspacePreset, WorkspaceTab};
use crate::net::{
    spawn_chat_stream, spawn_consent_post, spawn_live_consent_handshake, spawn_steering_post,
};
use crate::replay::{JumpFilter, ReplayController, ReplayMarkerKind, ReplaySession};
use crate::shadow::{
    format_short_time, scan_archived_sessions, SandboxManifest, ShadowEntry, ShadowEventKind,
    ShadowState,
};
use crate::types::{
    effective_in_think, lock_state, now_epoch_ms, AtlasData, AtlasVaCoord, CoherentThought,
    GgufPair, LeaseState, ReliefEvent, ScopeState, SteeringState, StreamedToken, TelemetryEvent,
    MAX_TRAIL_POINTS,
};
use eframe::egui::{
    self, style::HandleShape, text::LayoutJob, Align2, Color32, CornerRadius, FontData,
    FontDefinitions, FontFamily, FontId, Frame, Id, Margin, Pos2, Rect, RichText, Sense, Shape,
    Stroke, StrokeKind, TextFormat, Vec2, ViewportBuilder, ViewportCommand, ViewportId, WidgetText,
};
use egui_dock::{DockArea, NodeIndex, SurfaceIndex, TabStyle, TabViewer};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

// ── KIROKU DESKTOP LIFTED GUNMETAL-OBSIDIAN SURFACE LADDER (ZERO CRUSHED-BLACK MUD) ──
const BG_VOID: Color32 = Color32::from_rgb(14, 18, 26);          // #0e121a — primary canvas
const BG_PANEL: Color32 = Color32::from_rgb(21, 27, 38);         // #151b26 — elevated panel surface
const BG_WELL: Color32 = Color32::from_rgb(17, 22, 33);          // #111621 — recessed chart/scope well
const BG_CTRL: Color32 = Color32::from_rgb(28, 36, 51);          // #1c2433 — crisp control surface
const BG_HOVER: Color32 = Color32::from_rgb(36, 46, 66);         // #242e42 — tactile hover lift

const BG_ACTIVE: Color32 = Color32::from_rgb(18, 48, 62);        // cyan-soft over control — pressed

const GRID_DIM: Color32 = Color32::from_rgb(29, 38, 56);         // #1d2638 — subtle hairline tactical grid
const BORDER: Color32 = Color32::from_rgb(44, 55, 76);           // #2c374c — 1px structural hairline
const BORDER_HI: Color32 = Color32::from_rgb(70, 87, 120);       // #465778 — crisp focus/interactive border

// Crisp cool-white typography + signature inverted pills (#f4f7fc on #0b0e14)
const TEXT_HI: Color32 = Color32::from_rgb(243, 246, 252);       // #f3f6fc
const TEXT_MID: Color32 = Color32::from_rgb(180, 192, 214);      // #b4c0d6
const TEXT_DIM: Color32 = Color32::from_rgb(127, 143, 169);      // #7f8fa9
const INV_BG: Color32 = Color32::from_rgb(244, 247, 252);        // #f4f7fc
const INV_FG: Color32 = Color32::from_rgb(11, 14, 20);           // #0b0e14

// Restrained surgical semantic accents (exact Kiroku Desktop chroma — color ONLY carries meaning!)
const COL_VALENCE: Color32 = Color32::from_rgb(24, 236, 255);    // #18ecff Electric Cyan — Valence / Primary Focus
const COL_AROUSAL: Color32 = Color32::from_rgb(255, 190, 59);    // #ffbe3b Tactical Amber — Arousal / Intensity
const COL_TURB: Color32 = Color32::from_rgb(255, 107, 71);       // #ff6b47 Hazard Coral — Turbulence / Strain
const COL_ENTROPY: Color32 = Color32::from_rgb(181, 242, 68);    // #b5f244 Tactical Lime — Entropy / Uncertainty
const COL_L10: Color32 = Color32::from_rgb(82, 200, 255);        // #52c8ff Sky Blue — Early Layer L10 / <think>
const COL_THINK_TEXT: Color32 = Color32::from_rgb(168, 204, 236); // #a8ccec L10 sky, desaturated for body copy
const COL_NULL: Color32 = Color32::from_rgb(192, 132, 252);      // #c084fc Orchid — Orthogonal NULL / QSA / Lens
const COL_LEASE: Color32 = Color32::from_rgb(62, 232, 168);      // #3ee8a8 Bio-Emerald — Healthy / Lease / Kiroku
const COL_KILL: Color32 = Color32::from_rgb(255, 51, 102);       // #ff3366 Laser Crimson — Hard Kill / T4 / 409
const COL_DECK: Color32 = Color32::from_rgb(127, 162, 216);      // #7fa2d8 Muted Steel — Utility / Secondary Chrome
const COL_CONSENT: Color32 = Color32::from_rgb(255, 152, 76);    // #ff984c Warm Amber — Steering & Consent Controls
const COL_RPE: Color32 = Color32::from_rgb(234, 94, 255);        // #ea5eff Signal Magenta — Dopamine / Value RPE (L18)
const COL_INERTIA: Color32 = Color32::from_rgb(45, 212, 191);    // #2dd4bf Chrono Teal — GDN Mood Inertia (τ½)
const COL_SHADOW: Color32 = Color32::from_rgb(240, 232, 120);    // #f0e878 Radar Phosphor — Black-Box Shadowing

/// Zero-panic tail slice helper: NEVER panics even when `slice.len() < min_vis` (fixes P0 CLEAR/idle crash!).
pub fn vis_tail<T>(slice: &[T], want: usize, min_vis: usize) -> &[T] {
    let n = want.max(min_vis).min(slice.len());
    &slice[slice.len() - n..]
}

/// Floors lease max_alpha to the nearest 0.05 step so egui's Slider::step_by(0.05) can NEVER round above max_alpha!
pub fn slider_max_alpha(max_alpha: f32) -> f32 {
    ((max_alpha.max(0.0) * 20.0 + 1e-5).floor() / 20.0).max(0.0)
}

/// Strictly clamps a dose alpha to valid server bounds `[0.0, floor_0.05(max_alpha)]`.
pub fn clamp_dose_alpha(alpha: f32, max_alpha: f32) -> f32 {
    let hi = slider_max_alpha(max_alpha);
    if hi < 0.05 {
        0.0
    } else {
        let snapped = ((alpha * 20.0).round() / 20.0).clamp(0.05, hi);
        snapped.min(hi)
    }
}

/// Log10 scale for GDN half-lives tau_{1/2} (empirical dynamic range spans 0.6 -> 4.35M tokens).
pub fn tau_log_frac(tau: f32) -> f32 {
    let t = tau.max(0.5);
    let lo = 0.5_f32.log10();
    let hi = 50_000.0_f32.log10();
    ((t.log10() - lo) / (hi - lo)).clamp(0.02, 1.0)
}

/// Collision-proof left/right painted text pair: measures exact RHS width, then truncates LHS cleanly
/// into the remaining pixels with `…` so painted headers NEVER overlap at any window width!
fn text_pair(
    p: &egui::Painter,
    x0: f32,
    x1: f32,
    y: f32,
    lhs: &str,
    lhs_font: FontId,
    lhs_col: Color32,
    rhs: &str,
    rhs_font: FontId,
    rhs_col: Color32,
) {
    let avail = (x1 - x0).max(16.0);
    let rhs_gal = p.layout_no_wrap(rhs.to_string(), rhs_font, rhs_col);
    let rhs_w = rhs_gal.size().x;
    let draw_rhs = rhs_w + 28.0 < avail;
    let lhs_max_w = if draw_rhs {
        (avail - rhs_w - 8.0).max(20.0)
    } else {
        avail
    };

    let mut job = LayoutJob::single_section(
        lhs.to_string(),
        TextFormat {
            font_id: lhs_font,
            color: lhs_col,
            ..Default::default()
        },
    );
    job.wrap.max_width = lhs_max_w;
    job.wrap.max_rows = 1;
    job.wrap.break_anywhere = true;
    job.wrap.overflow_character = Some('…');
    let lhs_gal = p.layout_job(job);
    p.galley(Pos2::new(x0, y), lhs_gal, lhs_col);
    if draw_rhs {
        p.galley(Pos2::new(x1 - rhs_w, y), rhs_gal, rhs_col);
    }
}

/// Accent wash at `a`/255 with CSS-equivalent weight. `Color32::from_rgba_unmultiplied` premultiplies in
/// linear space, which renders a 14% wash two to three times brighter than the Kiroku Desktop spec.
fn tint(c: Color32, a: u8) -> Color32 {
    c.gamma_multiply_u8(a)
}

/// Single-row painted text, ellipsised to `max_w` (never hard-clipped mid-glyph).
fn text_fit(p: &egui::Painter, pos: Pos2, align: Align2, text: &str, font: FontId, col: Color32, max_w: f32) -> Rect {
    let mut job = LayoutJob::single_section(text.to_string(), TextFormat { font_id: font, color: col, ..Default::default() });
    job.wrap.max_width = max_w.max(8.0);
    job.wrap.max_rows = 1;
    job.wrap.break_anywhere = true;
    job.wrap.overflow_character = Some('…');
    let gal = p.layout_job(job);
    let r = align.anchor_size(pos, gal.size());
    p.galley(r.min, gal, col);
    r
}

/// Chart caption: title on the left, colour-keyed legend on the right. The legend yields first when space is tight.
fn chart_caption(p: &egui::Painter, x0: f32, x1: f32, y: f32, title: &str, legend: &[(Color32, &str)]) {
    let gals: Vec<_> = legend.iter().map(|(_, l)| p.layout_no_wrap(l.to_string(), mono_font(10.0), TEXT_DIM)).collect();
    let leg_w: f32 = gals.iter().map(|g| g.size().x + 20.0).sum();
    let title_w = p.layout_no_wrap(title.to_string(), mono_font(10.4), TEXT_MID).size().x;
    let show = title_w + leg_w + 8.0 <= x1 - x0;
    text_fit(p, Pos2::new(x0, y), Align2::LEFT_TOP, title, mono_font(10.4), TEXT_MID, if show { title_w + 1.0 } else { x1 - x0 });
    if show {
        let mut x = x1 - leg_w + 10.0;
        for ((col, _), gal) in legend.iter().zip(gals) {
            p.rect_filled(Rect::from_min_size(Pos2::new(x, y + 5.0), Vec2::new(6.0, 2.0)), CornerRadius::ZERO, *col);
            let w = gal.size().x;
            p.galley(Pos2::new(x + 10.0, y), gal, TEXT_DIM);
            x += w + 20.0;
        }
    }
}

/// Zero-centred meter: fill grows from the midline, positive in `pos`, negative in coral. Crimson stays reserved for alarms.
fn bipolar_bar(p: &egui::Painter, r: Rect, frac: f32, pos: Color32) {
    p.rect_filled(r, CornerRadius::ZERO, BG_CTRL);
    let mid = r.center().x;
    let dx = frac.clamp(-1.0, 1.0) * (r.width() * 0.5 - 1.0);
    if dx.abs() > 0.5 {
        let fill = Rect::from_x_y_ranges(mid.min(mid + dx)..=mid.max(mid + dx), r.top() + 1.0..=r.bottom() - 1.0);
        p.rect_filled(fill, CornerRadius::ZERO, if dx >= 0.0 { pos } else { COL_TURB });
    }
    p.line_segment([Pos2::new(mid, r.top() - 1.0), Pos2::new(mid, r.bottom() + 1.0)], Stroke::new(1.0_f32, TEXT_DIM));
}

/// Two-well pane split; wells stack vertically once the pane is narrower than `stack_below`.
fn well_split(ui: &mut egui::Ui, frac: f32, stack_below: f32) -> (f32, f32, bool) {
    let full = ui.available_width().floor();
    if full < stack_below {
        return (full, full, true);
    }
    let left = ((full - WELL_GAP) * frac).floor();
    (left, (full - WELL_GAP - left).floor(), false)
}

fn wells(ui: &mut egui::Ui, stacked: bool, add: impl FnOnce(&mut egui::Ui)) {
    if stacked {
        ui.vertical(add);
    } else {
        ui.horizontal_top(add);
    }
}

/// Fixed-height row laid out right-to-left, so trailing controls claim their space before the leading text truncates.
fn row_rtl(ui: &mut egui::Ui, h: f32, add: impl FnOnce(&mut egui::Ui)) {
    ui.allocate_ui_with_layout(Vec2::new(ui.available_width(), h), egui::Layout::right_to_left(egui::Align::Center), add);
}

const WELL_GAP: f32 = 8.0;
const QSA_LAYERS: [usize; 10] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39];
const TAP_LAYERS: [usize; 22] = [3, 7, 8, 10, 11, 12, 13, 14, 15, 16, 18, 20, 21, 22, 23, 24, 27, 28, 30, 32, 36, 39];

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
enum ShadowTab {
    All,
    ShellTools,
    HttpWire,
    Audit409,
    Manifest,
}

/// Dual scientific naming convention (inspired by gpt6.3-astra epistemic critique):
/// - Measurement: strict empirical signal / coordinate only
/// - Interpretation: explicit candidate / hypothesis label
/// - Dual: both side-by-side so intuitive readability never masquerades as proved mechanism!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NamingMode {
    Dual,
    Measurement,
    Interpretation,
}

#[derive(Debug, Clone, Copy)]
struct ScopeChannels {
    v27: bool,
    a27: bool,
    v10: bool,
    turb: bool,
    entropy: bool,
    rpe: bool,
}

impl Default for ScopeChannels {
    fn default() -> Self {
        Self {
            v27: true,
            a27: true,
            v10: false,
            turb: true,
            entropy: true,
            rpe: true,
        }
    }
}

#[derive(Debug, Clone)]
struct LabelVisState {
    alpha: f32,
    elev: f32,
    pos: Option<Pos2>,
    side_idx: usize,
    hold_grace_s: f32,
    last_col: Color32,
    last_hi: bool,
    last_text: String,
    last_is_landmark: bool,
}

impl Default for LabelVisState {
    fn default() -> Self {
        Self {
            alpha: 0.0,
            elev: 0.0,
            pos: None,
            side_idx: 0,
            hold_grace_s: 0.0,
            last_col: TEXT_MID,
            last_hi: false,
            last_text: String::new(),
            last_is_landmark: false,
        }
    }
}

/// Smooth cinematic label & stem compositor for the 3D Emotion Manifold:
/// - High-precision f64 frame clock (immune to 120Hz mouse-move & multi-pass egui frame jitter!)
/// - Smoothly fades labels IN (~180ms) and OUT (~480ms) with transient-occlusion grace hysteresis
/// - Deterministic landmark priority order (never swaps slots on tiny camera depth changes!)
/// - Motion attenuation reacts ONLY to real drag/zoom or rapid comet sprints — never passive mouse hover!
#[derive(Debug, Clone, Default)]
struct ManifoldLabelAnimator {
    states: HashMap<String, LabelVisState>,
    motion_calm: f32,
    prev_head: Option<(f32, f32)>,
    last_time_s: f64,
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

fn project_3d(pt: Vec3, yaw: f32, pitch: f32, cam_dist: f32, focal: f32, center: Pos2) -> Option<(Pos2, f32, f32)> {
    let cy = yaw.cos();
    let sy = yaw.sin();
    let cp = pitch.cos();
    let sp = pitch.sin();

    let x1 = pt.x * cy - pt.z * sy;
    let z1 = pt.x * sy + pt.z * cy;
    let y1 = pt.y;

    let y2 = y1 * cp - z1 * sp;
    let z2 = y1 * sp + z1 * cp;

    let depth = cam_dist - z2;
    if depth <= 0.18 {
        return None;
    }
    let scale = focal / depth;
    Some((Pos2::new(center.x + x1 * scale, center.y - y2 * scale), depth, scale))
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
    supp_gap: f32,
    aro_damp: f32,
    val_shift: f32,
    l21_coh: f32,
    l39_coh: f32,
    rpe_val: f32,
    rpe_delta: f32,
    s2_z: [f32; 5],
    s2_qsa: [f32; 3],
    think_switch: f32,
    tau: [f32; 5], // [L10_H13, L08_H30, L24_H19, L20_H30, L12_H16]
    champ_z: [f32; 17],
    champ_peak: [f32; 17],
}

impl VisualSmoother {
    fn step(&mut self, ev: &TelemetryEvent, dt: f32) {
        // Normalize compact v4 logits (centered around typical router baseline ~ -4.9) to z-like display scale
        let e155_z = if ev.whole_brain_v4.L22_E155.logit.abs() > 1e-4 {
            ((ev.whole_brain_v4.L22_E155.logit + 4.95) * 1.45).clamp(-3.0, 3.0)
        } else {
            0.0
        };
        let e152_z = if ev.whole_brain_v4.L07_E152.logit.abs() > 1e-4 {
            ((ev.whole_brain_v4.L07_E152.logit + 4.85) * 1.45).clamp(-3.0, 3.0)
        } else {
            0.0
        };
        let target_z = [
            ev.champions.L21_E190.z,
            ev.champions.L16_E069.z,
            ev.champions.L21_E041.z,
            e155_z,
            e152_z,
            ev.champions.L27_E048.z,
            ev.champions.L27_E101.z,
            ev.champions.L15_E212.z,
            ev.champions.L14_N403.z,
            ev.champions.L14_N490.z,
            ev.champions.L15_N071.z,
            ev.champions.L30_N128.z,
            ev.champions.L28_H26.z,
            ev.champions.L14_H09.z,
            ev.champions.L13_N321.z,
            ev.champions.L32_N423.z,
            ev.champions.L10_N277.z,
        ];
        let target_tau = [
            ev.whole_brain_v4.mood_inertia_tau_toks.L10_H13_vigilance,
            ev.whole_brain_v4.mood_inertia_tau_toks.L08_H30_gratitude,
            ev.whole_brain_v4.mood_inertia_tau_toks.L24_H19_joy_aro,
            ev.whole_brain_v4.mood_inertia_tau_toks.L20_H30_calm,
            ev.whole_brain_v4.mood_inertia_tau_toks.L12_H16_val_mod,
        ];
        let target_s2_z = [
            ev.stage2.L16_Z2133,
            ev.stage2.L20_Z3871,
            ev.stage2.L21_Z1530,
            ev.stage2.L36_Z2640,
            ev.stage2.L21_Z1333,
        ];
        let target_s2_qsa = [
            ev.stage2.L07_H13,
            ev.stage2.L11_H06,
            ev.stage2.L23_H06,
        ];
        if !self.initialized {
            self.v27 = ev.state.v_27;
            self.a27 = ev.state.a_27;
            self.v10 = ev.state.v_10;
            self.a10 = ev.state.a_10;
            self.turb = ev.turbulence.index;
            self.ent = ev.turbulence.entropy_bits;
            self.supp_gap = ev.inner_thought.suppression_gap;
            self.aro_damp = ev.inner_thought.arousal_damping;
            self.val_shift = ev.inner_thought.valence_shift;
            self.l21_coh = ev.workspace.l21_coherence;
            self.l39_coh = ev.workspace.l39_coherence;
            self.rpe_val = ev.rpe.value;
            self.rpe_delta = ev.rpe.delta;
            self.s2_z = target_s2_z;
            self.s2_qsa = target_s2_qsa;
            self.think_switch = ev.whole_brain_v4.L39_N189_think_switch;
            self.tau = target_tau;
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
        self.supp_gap += (ev.inner_thought.suppression_gap - self.supp_gap) * k;
        self.aro_damp += (ev.inner_thought.arousal_damping - self.aro_damp) * k;
        self.val_shift += (ev.inner_thought.valence_shift - self.val_shift) * k;
        self.l21_coh += (ev.workspace.l21_coherence - self.l21_coh) * k;
        self.l39_coh += (ev.workspace.l39_coherence - self.l39_coh) * k;
        self.rpe_val += (ev.rpe.value - self.rpe_val) * k;
        self.rpe_delta += (ev.rpe.delta - self.rpe_delta) * k;
        self.think_switch += (ev.whole_brain_v4.L39_N189_think_switch - self.think_switch) * k;
        for i in 0..5 {
            self.s2_z[i] += (target_s2_z[i] - self.s2_z[i]) * k;
            self.tau[i] += (target_tau[i] - self.tau[i]) * k;
        }
        for i in 0..3 {
            self.s2_qsa[i] += (target_s2_qsa[i] - self.s2_qsa[i]) * k;
        }
        for i in 0..17 {
            self.champ_z[i] += (target_z[i] - self.champ_z[i]) * k;
            if self.champ_z[i].abs() > self.champ_peak[i].abs() {
                self.champ_peak[i] = self.champ_z[i];
            } else {
                self.champ_peak[i] += (self.champ_z[i] - self.champ_peak[i]) * k_pk;
            }
        }
    }
}

struct FrameSnapshot {
    demo_mode: bool,
    connected: bool,
    status_msg: String,
    basis_loaded: bool,
    n_emotions: u32,
    subscribers: i32,
    total_events: u64,
    steering: SteeringState,
    lease_rem_s: i64,
    lease_live: bool,
    is_null_armed: bool,
    steer_err: Option<String>,
    kill_pending: bool,
    handshake_busy: bool,
    handshake_verbatim: Option<String>,
    latest: Option<Arc<TelemetryEvent>>,
    wave: Vec<Arc<TelemetryEvent>>,
    relief_markers: Vec<ReliefEvent>,
    relief_counts: [u64; 5],
    current_lease_t4_revoked: bool,
    think_ignition_events: Vec<u64>,
    last_ignition_l21_coh: f32,
    coherent_thoughts: Vec<CoherentThought>,
    kiroku_booted: bool,
    kiroku_status: String,
    chat_turns: usize,
    chat_streaming: bool,
    live_tokens: Vec<StreamedToken>,
    chat_tokens: Vec<StreamedToken>,
    chat_error: Option<String>,
    pulse: f32,
    time_s: f32,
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
    pub shadow_state: Arc<Mutex<ShadowState>>,
    pub repaint_ctx: Arc<Mutex<Option<egui::Context>>>,
    pub stop_flag: Arc<AtomicBool>,

    selected_pair_idx: usize,
    use_null_control: bool,
    blinded_arm: bool,
    alpha: f32,
    lease_ttl_s: i64,
    single_turn_auto_disarm: bool,
    prompt_text: String,
    temperature: f32,
    max_tokens: u32,
    chat_cancel: Arc<AtomicBool>,

    chat_color_mode: ChatColorMode,
    read_only: bool,
    naming_mode: NamingMode,
    shadow_tab: ShadowTab,
    shadow_expanded_ids: BTreeSet<u64>,
    shadow_selected_id: Option<u64>,
    shadow_highlight_ts_ms: Option<i64>,
    shadow_hover_ts_ms: Option<i64>,
    scope_window: usize,
    scope_hold_locked: bool,
    scope_hover_held: bool,
    scope_frozen_wave: Vec<Arc<TelemetryEvent>>,
    scope_frozen_total: u64,
    scope_frozen_ignitions: Vec<u64>,
    scope_frozen_relief: Vec<ReliefEvent>,
    windows_menu_open: bool,
    add_pane_menu_open: bool,
    thoughts_tray_open: bool,
    token_log_open: bool,
    workspaces: Vec<WorkspaceTab>,
    active_workspace: usize,
    next_workspace_id: u64,
    detached_panes: BTreeSet<ScopePane>,
    channels: ScopeChannels,
    show_l10_link: bool,
    cam: Camera3D,
    label_anim: ManifoldLabelAnimator,
    smoother: VisualSmoother,
    replay: ReplayController,

    cached_snap: Option<FrameSnapshot>,
    cached_rev: u64,
    cached_lease_rem_s: i64,
    last_frame_time_s: f64,
}

impl Qwen4ScopeApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        upstream: String,
        read_only: bool,
        atlas: AtlasData,
        gguf_pairs: Vec<GgufPair>,
        state: Arc<Mutex<ScopeState>>,
        shadow_state: Arc<Mutex<ShadowState>>,
        repaint_ctx: Arc<Mutex<Option<egui::Context>>>,
        stop_flag: Arc<AtomicBool>,
        replay_path: Option<PathBuf>,
    ) -> Self {
        install_cyber_fonts(&cc.egui_ctx);
        apply_tactical_theme(&cc.egui_ctx);
        {
            let mut g = lock_state(&repaint_ctx);
            *g = Some(cc.egui_ctx.clone());
        }

        let default_idx = gguf_pairs
            .iter()
            .position(|p| p.concept_key.contains("calm_L27_L28_L29_L30"))
            .unwrap_or(0);

        let mut replay = ReplayController::default();
        let has_replay = replay_path.is_some();
        if let Some(rp) = replay_path {
            replay.load_path(&rp, false, &state, &shadow_state);
        }

        Self {
            upstream,
            atlas,
            gguf_pairs,
            state,
            shadow_state,
            repaint_ctx,
            stop_flag,
            selected_pair_idx: default_idx,
            use_null_control: false,
            blinded_arm: false,
            alpha: 1.0,
            lease_ttl_s: 180,
            single_turn_auto_disarm: true,
            prompt_text: PRESET_PROMPTS[0].1.to_string(),
            temperature: 0.4,
            max_tokens: 180,
            chat_cancel: Arc::new(AtomicBool::new(false)),
            chat_color_mode: ChatColorMode::Valence,
            read_only,
            naming_mode: NamingMode::Dual,
            shadow_tab: ShadowTab::All,
            shadow_expanded_ids: BTreeSet::new(),
            shadow_selected_id: None,
            shadow_highlight_ts_ms: None,
            shadow_hover_ts_ms: None,
            scope_window: 160,
            scope_hold_locked: false,
            scope_hover_held: false,
            scope_frozen_wave: Vec::new(),
            scope_frozen_total: 0,
            scope_frozen_ignitions: Vec::new(),
            scope_frozen_relief: Vec::new(),
            windows_menu_open: false,
            add_pane_menu_open: false,
            thoughts_tray_open: true,
            token_log_open: true,
            workspaces: vec![
                WorkspaceTab::from_preset(1, "CORE LAB", WorkspacePreset::CoreLab, false, read_only),
                WorkspaceTab::from_preset(2, "INNER MIND", WorkspacePreset::InnerMind, false, read_only),
                WorkspaceTab::from_preset(3, "CIRCUITRY", WorkspacePreset::Circuitry, false, read_only),
                WorkspaceTab::from_preset(4, "SHADOW", WorkspacePreset::Shadow, false, read_only),
                WorkspaceTab::from_preset(5, "REPLAY", WorkspacePreset::Replay, false, read_only),
            ],
            active_workspace: if has_replay { 4 } else { 0 },
            next_workspace_id: 6,
            detached_panes: BTreeSet::new(),
            channels: ScopeChannels::default(),
            show_l10_link: true,
            cam: Camera3D::default(),
            label_anim: ManifoldLabelAnimator { motion_calm: 1.0, ..Default::default() },
            smoother: VisualSmoother::default(),
            replay,
            cached_snap: None,
            cached_rev: u64::MAX,
            cached_lease_rem_s: -1,
            last_frame_time_s: 0.0,
        }
    }

    fn is_demo(&self) -> bool {
        lock_state(&self.state).demo_mode
    }

    fn verify_receipt_lease(&self) {
        if self.read_only {
            return;
        }
        if self.is_demo() {
            let mut g = lock_state(&self.state);
            let ts = "DEMO".to_string();
            let mut st = g.steering.clone();
            st.lease = LeaseState {
                active: true,
                paused: false,
                lease_id: format!("demo_rcpt_{}", now_epoch_ms()),
                source: "SYNTHETIC_DEMO".into(),
                agent_id: "qwen".into(),
                receipt_path: "SYNTHETIC DEMO — NOT VERIFIED".into(),
                receipt_sha256: "SYNTHETIC_DEMO_UNVERIFIED".into(),
                verbatim_approval: "SYNTHETIC DEMO LEASE — offline UI preview only (no real server receipt checked).".into(),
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
            st.consent = serde_json::json!({
                "agent_id": "qwen",
                "opt_in": true,
                "mode": "SYNTHETIC_DEMO",
                "lease_id": st.lease.lease_id,
            });
            st.audit_recent.push(serde_json::json!({
                "ts_utc": ts, "action": "demo_synthetic_lease",
                "label": "SYNTHETIC DEMO (unverified)", "alpha": 3.0
            }));
            g.last_steering_err = None;
            g.handshake_verbatim = Some("SYNTHETIC DEMO LEASE — offline preview only (live mode hashes server receipt v3).".into());
            g.apply_steering_state(st);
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
        if self.read_only {
            return;
        }
        let Some(pair) = self.gguf_pairs.get(self.selected_pair_idx) else { return };
        let req_max_alpha = self.alpha.clamp(0.2, 3.0);
        if self.is_demo() {
            let mut g = lock_state(&self.state);
            let ts = "DEMO".to_string();
            let reply = format!(
                "CONSENT_GRANT [SYNTHETIC DEMO] — Previewing {} up to {:.1}x with 4 relief tiers.",
                pair.display_name, req_max_alpha
            );
            let mut st = g.steering.clone();
            st.lease = LeaseState {
                active: true,
                paused: false,
                lease_id: format!("demo_live_{}", now_epoch_ms()),
                source: "SYNTHETIC_DEMO".into(),
                agent_id: "qwen".into(),
                receipt_sha256: "SYNTHETIC_DEMO_UNVERIFIED".into(),
                verbatim_approval: reply.clone(),
                allowed_concepts: vec![pair.concept_key.split("_L").next().unwrap_or("calm").into()],
                max_alpha: req_max_alpha,
                max_l2_ceiling: 12.0,
                single_turn_required: self.single_turn_auto_disarm,
                self_disarm_token: "[DISARM_STEERING]".into(),
                granted_at_utc: ts.clone(),
                remaining_seconds: self.lease_ttl_s,
                total_seconds: self.lease_ttl_s,
                ..Default::default()
            };
            st.consent = serde_json::json!({
                "agent_id": "qwen",
                "opt_in": true,
                "mode": "SYNTHETIC_DEMO",
                "lease_id": st.lease.lease_id,
            });
            st.audit_recent.push(serde_json::json!({
                "ts_utc": ts, "action": "demo_live_handshake",
                "label": pair.display_name, "alpha": st.lease.max_alpha
            }));
            g.last_steering_err = None;
            g.handshake_verbatim = Some(reply);
            g.apply_steering_state(st);
            return;
        }
        spawn_live_consent_handshake(
            self.upstream.clone(),
            pair.display_name.clone(),
            pair.concept_key.clone(),
            req_max_alpha,
            self.lease_ttl_s,
            self.single_turn_auto_disarm,
            Arc::clone(&self.state),
            Arc::clone(&self.repaint_ctx),
        );
    }

    fn engage_steering(&mut self) {
        if self.read_only {
            return;
        }
        let Some(pair) = self.gguf_pairs.get(self.selected_pair_idx) else { return };
        // Hard error if requested TARGET or NULL GGUF is missing — NEVER silently swap TARGET <-> NULL!
        let gguf_path = if self.use_null_control {
            match pair.null_path.as_ref() {
                Some(p) => p.clone(),
                None => {
                    let mut g = lock_state(&self.state);
                    g.last_steering_err = Some(format!("Missing orthogonal NULL GGUF for '{}'", pair.display_name));
                    g.bump_rev();
                    return;
                }
            }
        } else {
            match pair.target_path.as_ref() {
                Some(p) => p.clone(),
                None => {
                    let mut g = lock_state(&self.state);
                    g.last_steering_err = Some(format!("Missing TARGET GGUF for '{}'", pair.display_name));
                    g.bump_rev();
                    return;
                }
            }
        };

        let (lease_id, lease_active, max_alpha, blind_ok) = {
            let g = lock_state(&self.state);
            (
                g.steering.lease.lease_id.clone(),
                g.steering.lease.active && g.live_lease_remaining_s() > 0,
                g.steering.lease.max_alpha,
                g.steering.lease.consecutive_blinded < 1,
            )
        };

        // Clamp strictly to floored 0.05 ceiling & synchronize blinded_arm with blind_ok!
        let effective_blind = self.blinded_arm && blind_ok;
        if !blind_ok {
            self.blinded_arm = false;
        }
        let safe_alpha = clamp_dose_alpha(self.alpha, max_alpha);
        if safe_alpha < 0.05 {
            let mut g = lock_state(&self.state);
            g.last_steering_err = Some(format!("Lease max_alpha ({max_alpha:.2}×) is below minimum engage dose 0.05×."));
            g.bump_rev();
            return;
        }
        self.alpha = safe_alpha;

        if self.is_demo() {
            let mut g = lock_state(&self.state);
            if !lease_active {
                g.last_steering_err = Some("403: NO ACTIVE SERVER CONSENT LEASE".into());
                g.bump_rev();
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
            st.blinded_arm = effective_blind;
            if effective_blind {
                st.lease.consecutive_blinded += 1;
            } else {
                st.lease.consecutive_blinded = 0;
            }
            st.single_turn = self.single_turn_auto_disarm || effective_blind;
            st.label = lbl.clone();
            st.alpha = safe_alpha;
            st.layers = vec![27, 28, 29, 30];
            let mut norms = BTreeMap::new();
            for l in &st.layers {
                norms.insert(format!("L{l}"), 1.15 * safe_alpha + (*l as f32 - 27.0) * 0.22);
            }
            st.layer_l2_norms = norms;
            st.audit_recent.push(serde_json::json!({
                "ts_utc": "DEMO", "action": "demo_engage",
                "label": lbl, "alpha": safe_alpha
            }));
            g.last_steering_err = None;
            g.steering = st;
            g.bump_rev();
            return;
        }
        spawn_steering_post(
            self.upstream.clone(),
            serde_json::json!({
                "active": true,
                "gguf_path": gguf_path,
                "alpha": safe_alpha,
                "lease_id": lease_id,
                "single_turn": self.single_turn_auto_disarm || effective_blind,
                "blinded": effective_blind
            }),
            Arc::clone(&self.state),
            Arc::clone(&self.repaint_ctx),
        );
    }

    fn disarm_and_revoke(&self, revoke_lease: bool) {
        if self.read_only {
            return;
        }
        if self.is_demo() {
            let mut g = lock_state(&self.state);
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
                st.lease.consecutive_blinded = 0;
                st.consent = serde_json::Value::Null;
            }
            st.audit_recent.push(serde_json::json!({
                "ts_utc": "DEMO",
                "action": if revoke_lease { "revoke_and_disarm" } else { "disarm" },
                "label": "--", "alpha": 0.0
            }));
            g.last_steering_err = None;
            g.kill_pending = false;
            g.steering = st;
            g.bump_rev();
            return;
        }
        {
            let mut g = lock_state(&self.state);
            g.kill_pending = true;
            g.bump_rev();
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
        let prompt = self.prompt_text.trim().to_string();
        if prompt.is_empty() {
            return;
        }
        if self.is_demo() {
            let mut g = lock_state(&self.state);
            g.chat_error = None;
            g.live_stream_tokens.clear();
            let steered_lbl = if g.steering.active { g.steering.label.clone() } else { String::new() };
            let p_low = prompt.to_ascii_lowercase();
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
            for (idx, &(w, pr, v, a, tb, em)) in words.iter().enumerate() {
                g.live_stream_tokens.push_back(StreamedToken {
                    text: w.into(),
                    logprob: Some(pr.ln()),
                    prob: Some(pr),
                    v_27: Some(v),
                    a_27: Some(a),
                    turb: Some(tb),
                    top_emotion: Some(em.into()),
                    steered_label: steered_lbl.clone(),
                    n_gen: (idx as u64) + 1,
                    in_think: false,
                });
            }
            g.bump_rev();
            return;
        }
        self.chat_cancel.store(true, Ordering::Relaxed);
        self.chat_cancel = Arc::new(AtomicBool::new(false));
        {
            let mut g = lock_state(&self.state);
            g.chat_error = None;
            g.chat_streaming = true;
            g.bump_rev();
        }
        spawn_chat_stream(
            self.upstream.clone(),
            prompt,
            self.temperature,
            self.max_tokens,
            Arc::clone(&self.state),
            Arc::clone(&self.chat_cancel),
            Arc::clone(&self.repaint_ctx),
        );
        self.prompt_text.clear();
    }

    fn stop_chat_stream(&self) {
        self.chat_cancel.store(true, Ordering::Relaxed);
    }

    fn toggle_or_focus_external(&mut self, ctx: &egui::Context, pane: ScopePane, is_external: bool) {
        if is_external {
            self.detached_panes.remove(&pane);
        } else if self.detached_panes.contains(&pane) {
            let vp_id = ViewportId::from_hash_of(format!("qwen4_vp_{pane:?}"));
            ctx.send_viewport_cmd_to(vp_id, ViewportCommand::Focus);
        } else {
            self.detached_panes.insert(pane);
        }
    }

    /// Pop-out / dock toggle: one glyph, always the rightmost control of a pane header.
    fn popout_btn(&mut self, ui: &mut egui::Ui, pane: ScopePane, is_external: bool) {
        let detached = self.detached_panes.contains(&pane);
        let (glyph, tip) = if is_external {
            ("↙ DOCK", "Close this window and return the pane to the dock")
        } else if detached {
            ("↗", "Focus this pane's window")
        } else {
            ("↗", "Pop out to its own window")
        };
        if tactical_btn(ui, glyph, COL_VALENCE, detached && !is_external, None).on_hover_text(tip).clicked() {
            let ctx = ui.ctx().clone();
            self.toggle_or_focus_external(&ctx, pane, is_external);
        }
    }

    // ── UNIFIED 11-PANE RENDERER (WORKS IDENTICALLY INSIDE COMPOSABLE DOCK OR NATIVE OS WINDOW!) ──
    fn render_pane_contents(&mut self, ui: &mut egui::Ui, pane: ScopePane, snap: &FrameSnapshot, is_external: bool, id_suffix: &str) {
        ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
        // Panes whose own first row hosts the pop-out toggle draw it themselves; the rest share this header.
        let hosts_own_header = matches!(
            pane,
            ScopePane::Manifold3D
                | ScopePane::Oscilloscope
                | ScopePane::InnerThought
                | ScopePane::LiveStream
                | ScopePane::SteeringDeck
                | ScopePane::ShadowStream
                | ScopePane::ShadowShell
                | ScopePane::ShadowHttp
                | ScopePane::ShadowAudit
                | ScopePane::ShadowManifest
                | ScopePane::ReplayTimeline
        );
        if !hosts_own_header {
            // Left slot carries what the pane body cannot say for itself: provenance, scale, or bar key.
            let (key, key_col) = match pane {
                ScopePane::SteeringTelemetry if snap.steering.lease.receipt_sha256.len() >= 10 => {
                    (format!("RECEIPT {}", &snap.steering.lease.receipt_sha256[..10]), if snap.lease_live { COL_LEASE } else { TEXT_DIM })
                }
                ScopePane::SteeringTelemetry => ("NO LEASE".to_string(), TEXT_DIM),
                ScopePane::CortexSpine3D => ("179-EMOTION TOP-5 PROBE ACCURACY BY LAYER".to_string(), TEXT_DIM),
                ScopePane::WorkspaceRpe => ("HC STREAMS C0–C3".to_string(), TEXT_DIM),
                ScopePane::MoodInertia => ("BAR = LIVE τ½, LOG · TICK = ATLAS BASELINE".to_string(), TEXT_DIM),
                ScopePane::Stage2Gates => ("GATES ±2.2 · HEADS 0–3.2".to_string(), TEXT_DIM),
                ScopePane::ChampionRack => ("BAR ±3σ · WHITE = PEAK HOLD".to_string(), TEXT_DIM),
                _ => (String::new(), TEXT_DIM),
            };
            row_rtl(ui, 22.0, |ui| {
                self.popout_btn(ui, pane, is_external);
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    ui.add(egui::Label::new(RichText::new(key).font(mono_font(10.4)).color(key_col)).truncate());
                });
            });
        }

        match pane {
            ScopePane::Manifold3D => {
                let corr_lbl = format!("L27 PROBE r · V {:.2} · A {:.2}", self.atlas.l27_rv, self.atlas.l27_ra);
                row_rtl(ui, 22.0, |ui| {
                    self.popout_btn(ui, pane, is_external);
                    if tactical_btn(ui, "RESET", TEXT_MID, false, None).on_hover_text("Reset camera").clicked() {
                        self.cam = Camera3D::default();
                    }
                    let view_lbl = if self.cam.top_down { "3D" } else { "TOP" };
                    if tactical_btn(ui, view_lbl, COL_VALENCE, self.cam.top_down, None).on_hover_text("Toggle top-down valence × arousal plane").clicked() {
                        self.cam.top_down = !self.cam.top_down;
                    }
                    if tactical_btn(ui, "ORBIT", COL_VALENCE, self.cam.auto_orbit && !self.cam.top_down, None)
                        .on_hover_text("Auto-orbit. Drag the canvas to orbit by hand, scroll to zoom.\nStem height = emotion score; head height = turbulence.")
                        .clicked()
                    {
                        self.cam.auto_orbit = !self.cam.auto_orbit;
                        if self.cam.auto_orbit { self.cam.top_down = false; }
                    }
                    if tactical_btn(ui, "L10→L27", COL_L10, self.show_l10_link, None).on_hover_text("Link the early L10 projection to the L27 head").clicked() {
                        self.show_l10_link = !self.show_l10_link;
                    }
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        ui.add(egui::Label::new(RichText::new(corr_lbl).font(mono_font(10.4)).color(TEXT_DIM)).truncate());
                    });
                });
                let canvas_h = (ui.available_height() - 28.0).max(90.0);
                let trail = vis_tail(&snap.wave, MAX_TRAIL_POINTS, MAX_TRAIL_POINTS);
                draw_3d_emotion_manifold(
                    ui,
                    &self.atlas,
                    trail,
                    &self.smoother,
                    snap.latest.as_deref(),
                    &snap.steering,
                    &mut self.cam,
                    &mut self.label_anim,
                    self.show_l10_link,
                    snap.pulse,
                    snap.time_s,
                    Vec2::new(ui.available_width(), canvas_h),
                );
                draw_top5_bar_strip(ui, snap.latest.as_deref());
            }
            ScopePane::Oscilloscope => {
                let is_held = self.scope_hold_locked || self.scope_hover_held;
                let pending_new = if is_held {
                    snap.total_events.saturating_sub(self.scope_frozen_total)
                } else {
                    0
                };
                let narrow = ui.available_width() < 560.0;
                row_rtl(ui, 22.0, |ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(if narrow { 3.0 } else { 4.0 }, 0.0);
                    if narrow {
                        ui.spacing_mut().button_padding.x = 4.0;
                    }
                    self.popout_btn(ui, pane, is_external);
                    let hold_lbl = match (self.scope_hold_locked, narrow) {
                        (true, true) => "▶".to_string(),
                        (true, false) => format!("▶ LIVE +{pending_new}"),
                        (false, true) => "⏸".to_string(),
                        (false, false) => "⏸ HOLD".to_string(),
                    };
                    if tactical_btn(ui, &hold_lbl, COL_AROUSAL, self.scope_hold_locked, None)
                        .on_hover_text("Lock or resume the trace. Hovering the plot holds it; clicking the plot locks it.")
                        .clicked()
                    {
                        self.scope_hold_locked = !self.scope_hold_locked;
                        if self.scope_hold_locked && self.scope_frozen_wave.is_empty() {
                            self.scope_frozen_wave = snap.wave.clone();
                            self.scope_frozen_total = snap.total_events;
                            self.scope_frozen_ignitions = snap.think_ignition_events.clone();
                            self.scope_frozen_relief = snap.relief_markers.clone();
                        } else if !self.scope_hold_locked {
                            self.scope_hover_held = false;
                        }
                    }
                    for &win in &[1024usize, 400, 160, 64] {
                        if tactical_btn(ui, &win.to_string(), COL_VALENCE, self.scope_window == win, None)
                            .on_hover_text(format!("Show the last {win} tokens"))
                            .clicked()
                        {
                            self.scope_window = win;
                        }
                    }
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        channel_toggle(ui, &mut self.channels.v27, "VAL", COL_VALENCE);
                        channel_toggle(ui, &mut self.channels.a27, "ARO", COL_AROUSAL);
                        channel_toggle(ui, &mut self.channels.v10, "L10", COL_L10);
                        channel_toggle(ui, &mut self.channels.turb, "TURB", COL_TURB);
                        channel_toggle(ui, &mut self.channels.entropy, "BITS", COL_ENTROPY);
                        channel_toggle(ui, &mut self.channels.rpe, "RPE", COL_RPE);
                    });
                });
                // Snapshot frozen buffer whenever entering HOLD or hover-hold; resume smoothly when released!
                let active_hold = self.scope_hold_locked || self.scope_hover_held;
                if !active_hold {
                    self.scope_frozen_wave.clear();
                } else if self.scope_frozen_wave.is_empty() {
                    self.scope_frozen_wave = snap.wave.clone();
                    self.scope_frozen_total = snap.total_events;
                    self.scope_frozen_ignitions = snap.think_ignition_events.clone();
                    self.scope_frozen_relief = snap.relief_markers.clone();
                }
                let disp_wave: &[Arc<TelemetryEvent>] = if active_hold && !self.scope_frozen_wave.is_empty() {
                    &self.scope_frozen_wave
                } else {
                    &snap.wave
                };
                let disp_total = if active_hold && !self.scope_frozen_wave.is_empty() {
                    self.scope_frozen_total
                } else {
                    snap.total_events
                };
                let disp_igs: &[u64] = if active_hold && !self.scope_frozen_wave.is_empty() {
                    &self.scope_frozen_ignitions
                } else {
                    &snap.think_ignition_events
                };
                let disp_rel: &[ReliefEvent] = if active_hold && !self.scope_frozen_wave.is_empty() {
                    &self.scope_frozen_relief
                } else {
                    &snap.relief_markers
                };
                let scope_h = ui.available_height().max(84.0);
                let sync_ts = self.shadow_hover_ts_ms.or(self.shadow_highlight_ts_ms);
                let (hovered_plot, clicked_plot) = draw_compact_future_oscilloscope(
                    ui,
                    vis_tail(disp_wave, self.scope_window, self.scope_window),
                    disp_rel,
                    disp_igs,
                    disp_total,
                    self.scope_window,
                    active_hold,
                    sync_ts,
                    self.naming_mode,
                    self.channels,
                    snap.pulse,
                    Vec2::new(ui.available_width(), scope_h),
                );
                if clicked_plot {
                    self.scope_hold_locked = !self.scope_hold_locked;
                    if self.scope_hold_locked && self.scope_frozen_wave.is_empty() {
                        self.scope_frozen_wave = snap.wave.clone();
                        self.scope_frozen_total = snap.total_events;
                        self.scope_frozen_ignitions = snap.think_ignition_events.clone();
                        self.scope_frozen_relief = snap.relief_markers.clone();
                    }
                }
                if hovered_plot && !self.scope_hover_held && !self.scope_hold_locked {
                    self.scope_hover_held = true;
                    self.scope_frozen_wave = snap.wave.clone();
                    self.scope_frozen_total = snap.total_events;
                    self.scope_frozen_ignitions = snap.think_ignition_events.clone();
                    self.scope_frozen_relief = snap.relief_markers.clone();
                } else if !hovered_plot && self.scope_hover_held {
                    self.scope_hover_held = false;
                }
            }
            ScopePane::SteeringTelemetry => {
                let avail_h = ui.available_height();
                let min_h = 62.0_f32;
                egui::ScrollArea::vertical()
                    .id_salt(format!("steer_tel_scroll_{id_suffix}"))
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        draw_always_visible_steering_telemetry(
                            ui,
                            &snap.steering,
                            &self.smoother,
                            snap.latest.as_deref(),
                            &snap.relief_markers,
                            snap.lease_rem_s,
                            is_external,
                            avail_h.max(min_h),
                        );
                    });
            }
            ScopePane::CortexSpine3D => {
                let bh = ui.available_height().max(120.0);
                draw_3d_cortex_spine(ui, &self.atlas, &snap.steering, snap.pulse, Vec2::new(ui.available_width(), bh));
            }
            ScopePane::InnerThought => {
                let explicit = snap.latest.as_deref().map(|e| e.inner_thought.in_think).unwrap_or(false);
                let neural = snap.latest.as_deref().map(effective_in_think).unwrap_or(false);
                row_rtl(ui, 22.0, |ui| {
                    self.popout_btn(ui, pane, is_external);
                    if tactical_btn(ui, &format!("<THINK> {}", snap.coherent_thoughts.len()), COL_L10, self.thoughts_tray_open, None)
                        .on_hover_text("Reasoning traces: genuine <think>…</think> blocks only, never spoken output")
                        .clicked()
                    {
                        self.thoughts_tray_open = !self.thoughts_tray_open;
                    }
                    if tactical_btn(ui, "LAYER DIFFS", COL_VALENCE, self.token_log_open, None)
                        .on_hover_text("Per-token L10 → L20 → L39 activation shifts. Continuous hidden state, not words.")
                        .clicked()
                    {
                        self.token_log_open = !self.token_log_open;
                    }
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        let (lbl, col) = if explicit {
                            ("<THINK> SCRATCHPAD", COL_L10)
                        } else if neural {
                            ("<THINK> NEURAL", COL_L10)
                        } else if snap.latest.is_some() {
                            ("SPEAKING", COL_LEASE)
                        } else {
                            ("STANDBY", TEXT_DIM)
                        };
                        hud_tag(ui, col, lbl, explicit || neural, snap.pulse);
                    });
                });
                let avail_h = ui.available_height();
                let min_h = 330.0_f32;
                egui::ScrollArea::vertical()
                    .id_salt(format!("inner_pane_scroll_{id_suffix}"))
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        draw_inner_thought_panel(
                            ui,
                            snap.latest.as_deref(),
                            &self.smoother,
                            &snap.wave,
                            &snap.coherent_thoughts,
                            &snap.think_ignition_events,
                            snap.total_events,
                            snap.demo_mode,
                            self.naming_mode,
                            self.thoughts_tray_open,
                            self.token_log_open,
                            avail_h.max(min_h),
                            id_suffix,
                        );
                    });
            }
            ScopePane::WorkspaceRpe => {
                let avail_h = ui.available_height();
                let min_h = 210.0_f32;
                egui::ScrollArea::vertical()
                    .id_salt(format!("ws_pane_scroll_{id_suffix}"))
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        draw_global_workspace_panel(ui, snap.latest.as_deref(), &self.smoother, &snap.wave, self.naming_mode, avail_h.max(min_h));
                    });
            }
            ScopePane::MoodInertia => {
                let avail_h = ui.available_height();
                let min_h = 310.0_f32;
                egui::ScrollArea::vertical()
                    .id_salt(format!("mood_pane_scroll_{id_suffix}"))
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        draw_mood_inertia_and_circuit_panel(
                            ui,
                            &self.atlas,
                            snap.latest.as_deref(),
                            &self.smoother,
                            &snap.wave,
                            &snap.think_ignition_events,
                            snap.total_events,
                            snap.last_ignition_l21_coh,
                            self.naming_mode,
                            snap.pulse,
                            avail_h.max(min_h),
                        );
                    });
            }
            ScopePane::Stage2Gates => {
                let avail_h = ui.available_height();
                let min_h = 176.0_f32;
                egui::ScrollArea::vertical()
                    .id_salt(format!("s2_pane_scroll_{id_suffix}"))
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        draw_stage2_gates_panel(ui, &self.smoother, &snap.wave, self.naming_mode, avail_h.max(min_h));
                    });
            }
            ScopePane::ChampionRack => {
                let bh = ui.available_height().max(120.0);
                draw_champion_rack(ui, &self.atlas, snap.latest.as_deref(), &self.smoother, &snap.wave, self.naming_mode, bh, id_suffix);
            }
            ScopePane::LiveStream => {
                self.render_live_stream_body(ui, snap, is_external, id_suffix);
            }
            ScopePane::SteeringDeck => {
                egui::ScrollArea::vertical()
                    .id_salt(format!("deck_pane_scroll_{id_suffix}"))
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        self.render_steering_deck_body(ui, snap, is_external, id_suffix);
                    });
            }
            ScopePane::ShadowStream => {
                self.render_shadow_stream_body(ui, snap, None, pane, is_external, id_suffix);
            }
            ScopePane::ShadowShell => {
                self.render_shadow_stream_body(ui, snap, Some(ShadowTab::ShellTools), pane, is_external, id_suffix);
            }
            ScopePane::ShadowHttp => {
                self.render_shadow_stream_body(ui, snap, Some(ShadowTab::HttpWire), pane, is_external, id_suffix);
            }
            ScopePane::ShadowAudit => {
                self.render_shadow_stream_body(ui, snap, Some(ShadowTab::Audit409), pane, is_external, id_suffix);
            }
            ScopePane::ShadowManifest => {
                self.render_shadow_stream_body(ui, snap, Some(ShadowTab::Manifest), pane, is_external, id_suffix);
            }
            ScopePane::ReplayTimeline => {
                self.render_replay_timeline_body(ui, snap, is_external, id_suffix);
            }
        }
    }

    /// `06` unified shadow feed (`locked_tab == None`) and its four discrete `06A–06D` monitors.
    fn render_shadow_stream_body(&mut self, ui: &mut egui::Ui, snap: &FrameSnapshot, locked_tab: Option<ShadowTab>, pane: ScopePane, is_external: bool, id_suffix: &str) {
        let active_tab = locked_tab.unwrap_or(self.shadow_tab);
        let (
            sh_status,
            sh_source,
            mut auto_follow,
            sel_dir,
            sh_sid,
            sh_tier,
            sh_entries,
            sh_manifest,
            avail_sessions,
            cnt_409,
        ) = {
            let g = lock_state(&self.shadow_state);
            (
                g.status.clone(),
                g.source_mode.clone(),
                g.auto_follow,
                g.selected_archive_dir.clone(),
                g.session_id.clone(),
                g.storage_tier.clone(),
                g.entries.iter().cloned().collect::<Vec<ShadowEntry>>(),
                g.manifest.clone(),
                g.available_sessions.clone(),
                g.count_409,
            )
        };

        // Every count describes the rows its filter lists, taken from the same buffer the feed renders.
        let count = |f: &dyn Fn(&ShadowEntry) -> bool| sh_entries.iter().filter(|e| f(e)).count();
        let cnt_sh = count(&|e| e.kind == ShadowEventKind::ShellTool);
        let cnt_http = count(&|e| e.kind == ShadowEventKind::HttpWire);
        let cnt_aud = count(&|e| e.kind == ShadowEventKind::SteeringAudit || e.is_409);
        let events = |n: usize| format!("{n} EVENT{} · {sh_source}", if n == 1 { "" } else { "S" });

        // Row 1: Full session controls on unified 06 pane; ultra-compact status header on discrete 06A–06D monitors!
        if locked_tab.is_none() {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                let (st_col, st_lbl) = match sh_status.as_str() {
                    "active" => (COL_SHADOW, "LIVE"),
                    "closed" => (TEXT_DIM, "CLOSED"),
                    "archive" | "replay" => (COL_L10, "ARCHIVE"),
                    _ => (TEXT_DIM, "IDLE"),
                };
                hud_tag(ui, st_col, st_lbl, sh_status == "active", snap.pulse).on_hover_text(format!("Ingest: {sh_source}"));

                let stage_lbl = sh_manifest
                    .as_ref()
                    .map(|m| {
                        if m.stage.contains("stage2") {
                            "STAGE 2 CoW"
                        } else if m.stage.contains("stage1") {
                            "STAGE 1 DOCKER"
                        } else if !m.stage.is_empty() {
                            m.stage.as_str()
                        } else {
                            "PROXY"
                        }
                    })
                    .unwrap_or(if sh_source == "SSE PROXY" { "WIRE PROXY" } else { "PASSIVE" });
                hud_tag(ui, COL_DECK, stage_lbl, false, snap.pulse);

                let scope_lbl = sh_manifest
                    .as_ref()
                    .filter(|m| !m.tool_scope.is_empty())
                    .map(|m| m.tool_scope.as_str())
                    .unwrap_or_else(|| {
                        if snap.steering.lease.tool_scope.is_empty() {
                            "read_only"
                        } else {
                            snap.steering.lease.tool_scope.as_str()
                        }
                    });
                let scope_col = match scope_lbl {
                    "read_only" => COL_LEASE,
                    "none" => TEXT_DIM,
                    "narrow_sandbox" | "mock_ephemeral" => COL_AROUSAL,
                    _ => COL_VALENCE,
                };
                hud_tag(ui, scope_col, &format!("SCOPE {scope_lbl}"), false, snap.pulse);

                if !sh_tier.is_empty() {
                    let tier_lbl = if sh_tier.contains("lacie") { "LaCie exFAT" } else { "NVMe Spool" };
                    hud_tag(ui, COL_DECK, tier_lbl, false, snap.pulse);
                }

                if tactical_btn(ui, if auto_follow { "● FOLLOW" } else { "○ FOLLOW" }, COL_SHADOW, auto_follow, None)
                    .on_hover_text("On: follow logs/active_session.json and the proxy SSE.\nOff: stay locked on the selected archive.")
                    .clicked()
                {
                    auto_follow = !auto_follow;
                    let mut g = lock_state(&self.shadow_state);
                    g.auto_follow = auto_follow;
                    if auto_follow {
                        g.selected_archive_dir = None;
                    }
                    g.bump_rev();
                }

                let cur_pick_lbl = if auto_follow {
                    if sh_sid.is_empty() {
                        "Waiting for session".to_string()
                    } else {
                        sh_sid.clone()
                    }
                } else if let Some(d) = &sel_dir {
                    d.file_name().and_then(|s| s.to_str()).unwrap_or("archive").to_string()
                } else {
                    "Pick archive".to_string()
                };
                // A ComboBox does not wrap on its own; push it to the next row instead of overflowing the pane.
                if ui.available_size_before_wrap().x < 180.0 {
                    ui.end_row();
                }
                egui::ComboBox::from_id_salt(format!("shadow_session_pick_{id_suffix}_{active_tab:?}"))
                    .selected_text(RichText::new(cur_pick_lbl).font(mono_font(10.6)).color(TEXT_HI))
                    .width((ui.available_size_before_wrap().x - 30.0).clamp(135.0, 210.0))
                    .show_ui(ui, |ui| {
                        if ui.selectable_label(auto_follow, RichText::new("● Follow active session").font(mono_font(10.8)).color(COL_SHADOW)).clicked() {
                            let mut g = lock_state(&self.shadow_state);
                            g.auto_follow = true;
                            g.selected_archive_dir = None;
                            g.bump_rev();
                        }
                        ui.separator();
                        if avail_sessions.is_empty() {
                            ui.label(RichText::new("No archives yet").font(mono_font(10.4)).color(TEXT_DIM));
                        } else {
                            for sref in &avail_sessions {
                                let is_sel = !auto_follow && sel_dir.as_ref() == Some(&sref.archive_dir);
                                if ui.selectable_label(is_sel, RichText::new(sref.label()).font(mono_font(10.4))).clicked() {
                                    let mut g = lock_state(&self.shadow_state);
                                    g.auto_follow = false;
                                    g.selected_archive_dir = Some(sref.archive_dir.clone());
                                    g.bump_rev();
                                }
                            }
                        }
                    });

                if let Some(d) = sel_dir.clone() {
                    if !auto_follow
                        && tactical_btn(ui, "▶ REPLAY", COL_VALENCE, false, None)
                            .on_hover_text("Open this archive in 07 · REPLAY TIMELINE")
                            .clicked()
                    {
                        self.replay.load_path(&d, false, &self.state, &self.shadow_state);
                        if let Some(r_idx) = self.workspaces.iter().position(|w| w.preset == WorkspacePreset::Replay) {
                            self.active_workspace = r_idx;
                        }
                    }
                }
            });
        }

        // Row 2: filter tabs on the unified pane; discrete monitors show their own event count and ingest source.
        row_rtl(ui, 22.0, |ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 0.0);
            self.popout_btn(ui, pane, is_external);
            if locked_tab.is_none()
                && ui.available_width() >= 460.0
                && tactical_btn(ui, "↗ ALL", COL_SHADOW, false, None)
                    .on_hover_text("Open Shell, HTTP wire, Audit & 409 and Manifest as four separate windows")
                    .clicked()
            {
                for p in [ScopePane::ShadowShell, ScopePane::ShadowHttp, ScopePane::ShadowAudit, ScopePane::ShadowManifest] {
                    self.detached_panes.insert(p);
                }
            }
            if self.shadow_highlight_ts_ms.is_some()
                && tactical_btn(ui, "× SYNC", COL_SHADOW, true, None).on_hover_text("Unpin the oscilloscope time-sync marker").clicked()
            {
                self.shadow_selected_id = None;
                self.shadow_highlight_ts_ms = None;
            }
            // Docked panes sit under the top bar's 409 badge; a detached window has to carry its own.
            if is_external && cnt_409 > 0 && active_tab != ShadowTab::Manifest {
                hud_tag(ui, COL_KILL, &format!("409 ×{cnt_409}"), true, snap.pulse);
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                if locked_tab.is_none() {
                    for (tab, lbl, n) in [
                        (ShadowTab::All, "ALL", Some(sh_entries.len())),
                        (ShadowTab::ShellTools, "SHELL", Some(cnt_sh)),
                        (ShadowTab::HttpWire, "HTTP", Some(cnt_http)),
                        (ShadowTab::Audit409, "AUDIT", Some(cnt_aud)),
                        (ShadowTab::Manifest, "MANIFEST", None),
                    ] {
                        let txt = n.map(|n| format!("{lbl} {n}")).unwrap_or_else(|| lbl.to_string());
                        if tactical_btn(ui, &txt, COL_VALENCE, self.shadow_tab == tab, None).clicked() {
                            self.shadow_tab = tab;
                        }
                    }
                } else {
                    let txt = match active_tab {
                        ShadowTab::ShellTools => events(cnt_sh),
                        ShadowTab::HttpWire => events(cnt_http),
                        ShadowTab::Audit409 => events(cnt_aud),
                        ShadowTab::Manifest | ShadowTab::All => sh_source.clone(),
                    };
                    ui.add(egui::Label::new(RichText::new(txt).font(mono_font(10.4)).color(TEXT_DIM)).truncate());
                }
            });
        });

        // Body: Manifest View OR Unified/Filtered Live Shadow Feed
        let body_h = ui.available_height().max(90.0);
        Frame::new()
            .fill(BG_WELL)
            .stroke(Stroke::new(1.0_f32, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(8))
            .show(ui, |ui| {
                let ih = (body_h - 18.0).max(60.0);
                ui.set_min_size(Vec2::new(ui.available_width(), ih));
                if active_tab == ShadowTab::Manifest {
                    render_sandbox_manifest_view(ui, sh_manifest.as_ref(), ih, &format!("{id_suffix}_{active_tab:?}"));
                } else {
                    let filtered: Vec<&ShadowEntry> = sh_entries
                        .iter()
                        .rev()
                        .filter(|e| match active_tab {
                            ShadowTab::All => true,
                            ShadowTab::ShellTools => e.kind == ShadowEventKind::ShellTool,
                            ShadowTab::HttpWire => e.kind == ShadowEventKind::HttpWire,
                            ShadowTab::Audit409 => e.kind == ShadowEventKind::SteeringAudit || e.is_409,
                            ShadowTab::Manifest => false,
                        })
                        .collect();

                    egui::ScrollArea::vertical()
                        .id_salt(format!("shadow_feed_scroll_{id_suffix}_{active_tab:?}"))
                        .max_height(ih)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            if filtered.is_empty() {
                                ui.label(RichText::new("NO EVENTS").font(mono_font(11.0)).color(TEXT_DIM)).on_hover_text(
                                    "Watching logs/active_session.json, /Volumes/LaCie/qwen4-mechinterp-logs/ and shadow_wire_proxy (/shadow/stream).",
                                );
                            } else {
                                for entry in filtered {
                                    let is_exp = self.shadow_expanded_ids.contains(&entry.id);
                                    let is_sel = self.shadow_selected_id == Some(entry.id);
                                    let accent = shadow_accent(entry);
                                    let resp = Frame::new()
                                        .fill(if is_sel {
                                            tint(COL_SHADOW, 20)
                                        } else {
                                            BG_PANEL
                                        })
                                        .stroke(Stroke::new(
                                            1.0_f32,
                                            if is_sel { COL_SHADOW } else if entry.is_409 || entry.is_alarm { COL_KILL } else { BORDER },
                                        ))
                                        .corner_radius(CornerRadius::ZERO)
                                        .inner_margin(Margin::symmetric(8, 5))
                                        .show(ui, |ui| {
                                            ui.set_min_width(ui.available_width());
                                            row_rtl(ui, 17.0, |ui| {
                                                ui.spacing_mut().item_spacing = Vec2::new(8.0, 0.0);
                                                let bcol = match entry.status_ok {
                                                    _ if entry.is_409 || entry.is_alarm => COL_KILL,
                                                    Some(true) => TEXT_MID,
                                                    Some(false) => COL_KILL,
                                                    None => TEXT_DIM,
                                                };
                                                ui.label(RichText::new(&entry.status_badge).font(mono_font(10.6)).color(bcol));
                                                if let Some(ms) = entry.duration_ms {
                                                    ui.label(RichText::new(format!("{ms:.1}ms")).font(mono_font(10.2)).color(TEXT_DIM));
                                                }
                                                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                                                    ui.label(RichText::new(if is_exp { "▾" } else { "▸" }).font(mono_font(10.8)).color(TEXT_DIM));
                                                    ui.label(RichText::new(format_short_time(&entry.ts_utc)).font(mono_font(10.2)).color(TEXT_DIM));
                                                    // Fixed-width kind column keeps headlines on one left edge down the feed.
                                                    ui.label(RichText::new(format!("{:<5}", entry.kind.tag())).font(mono_font(10.6)).color(accent));
                                                    ui.add(egui::Label::new(RichText::new(&entry.headline).font(mono_font(11.2)).color(TEXT_HI)).truncate());
                                                });
                                            });
                                            if !entry.subline.is_empty() || !entry.turn_id.is_empty() {
                                                let meta_line = if !entry.turn_id.is_empty() && !entry.subline.is_empty() {
                                                    format!("{}  ·  {}", entry.turn_id, entry.subline)
                                                } else if !entry.turn_id.is_empty() {
                                                    entry.turn_id.clone()
                                                } else {
                                                    entry.subline.clone()
                                                };
                                                ui.add(egui::Label::new(RichText::new(meta_line).font(mono_font(10.0)).color(TEXT_MID)).truncate());
                                            }
                                            if is_exp {
                                                ui.add_space(4.0);
                                                Frame::new()
                                                    .fill(BG_VOID)
                                                    .stroke(Stroke::new(0.8_f32, GRID_DIM))
                                                    .corner_radius(CornerRadius::ZERO)
                                                    .inner_margin(Margin::same(6))
                                                    .show(ui, |ui| {
                                                        ui.set_min_width(ui.available_width());
                                                        if !entry.cwd.is_empty() {
                                                            ui.label(RichText::new(format!("CWD: {}", entry.cwd)).font(mono_font(10.0)).color(TEXT_DIM));
                                                        }
                                                        if !entry.git_status.is_empty() {
                                                            ui.label(RichText::new(format!("GIT STATUS:\n{}", entry.git_status)).font(mono_font(10.0)).color(TEXT_MID));
                                                        }
                                                        if !entry.stdout.is_empty() {
                                                            let preview: String = entry.stdout.chars().take(1200).collect();
                                                            ui.label(RichText::new(format!("STDOUT (redacted):\n{preview}")).font(mono_font(10.0)).color(TEXT_HI));
                                                        }
                                                        if !entry.stderr.is_empty() {
                                                            let preview: String = entry.stderr.chars().take(1200).collect();
                                                            ui.label(RichText::new(format!("STDERR (redacted):\n{preview}")).font(mono_font(10.0)).color(COL_TURB));
                                                        }
                                                        if entry.stdout.is_empty() && entry.stderr.is_empty() && !entry.detail_text.is_empty() {
                                                            let preview: String = entry.detail_text.chars().take(1400).collect();
                                                            ui.label(RichText::new(preview).font(mono_font(9.8)).color(TEXT_MID));
                                                        }
                                                    });
                                            }
                                        })
                                        .response
                                        .interact(Sense::click());

                                    if resp.hovered() {
                                        if !is_sel {
                                            ui.painter().rect_stroke(resp.rect, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER_HI), StrokeKind::Inside);
                                        }
                                        self.shadow_hover_ts_ms = entry.ts_ms;
                                    }
                                    if resp.clicked() {
                                        if is_exp {
                                            self.shadow_expanded_ids.remove(&entry.id);
                                        } else {
                                            self.shadow_expanded_ids.insert(entry.id);
                                        }
                                        if is_sel {
                                            self.shadow_selected_id = None;
                                            self.shadow_highlight_ts_ms = None;
                                        } else {
                                            self.shadow_selected_id = Some(entry.id);
                                            self.shadow_highlight_ts_ms = entry.ts_ms;
                                        }
                                    }
                                    ui.add_space(3.0);
                                }
                            }
                        });
                }
            });
    }

    fn render_compact_replay_strip(&mut self, ui: &mut egui::Ui) {
        let Some(sess) = self.replay.session.clone() else {
            return;
        };
        let n = sess.tokens.len();
        let cur = self.replay.cursor.min(n.saturating_sub(1));
        let cur_t = sess.tokens.get(cur).map(|t| t.t_s).unwrap_or(0.0);

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 0.0);
            if tactical_btn(
                ui,
                if self.replay.playing { "❚❚ PAUSE" } else { "▶ PLAY" },
                if self.replay.playing { COL_AROUSAL } else { COL_LEASE },
                self.replay.playing,
                None,
            )
            .clicked()
            {
                self.replay.playing = !self.replay.playing;
            }
            if tactical_btn(ui, "◂", TEXT_MID, false, None).clicked() {
                self.replay.step_by(-1, &self.state, &self.shadow_state);
            }
            if tactical_btn(ui, "▸", TEXT_MID, false, None).clicked() {
                self.replay.step_by(1, &self.state, &self.shadow_state);
            }
            for &spd in &[0.5_f32, 1.0, 2.0, 4.0] {
                let lbl = if spd < 1.0 { format!("{spd:.1}×") } else { format!("{spd:.0}×") };
                if tactical_btn(ui, &lbl, COL_VALENCE, (self.replay.speed - spd).abs() < 0.01, None).clicked() {
                    self.replay.speed = spd;
                }
            }
            ui.label(
                RichText::new(format!("TOK {}/{} · {:.2}s/{:.2}s", cur + 1, n.max(1), cur_t, sess.duration_s))
                    .font(mono_font(10.8))
                    .color(TEXT_HI),
            );

            // Mini scrub slider filling remaining width
            let right_w = 92.0_f32;
            let bar_w = (ui.available_width() - right_w).max(60.0);
            let (bar_r, bar_resp) = ui.allocate_exact_size(Vec2::new(bar_w, 18.0), Sense::click_and_drag());
            let bp = ui.painter_at(bar_r);
            bp.rect_filled(bar_r, CornerRadius::ZERO, BG_WELL);
            bp.rect_stroke(bar_r, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);
            if n > 1 {
                let frac = cur as f32 / (n - 1) as f32;
                let fill_r = Rect::from_min_max(bar_r.min, Pos2::new(bar_r.left() + bar_r.width() * frac, bar_r.bottom()));
                bp.rect_filled(fill_r, CornerRadius::ZERO, tint(COL_VALENCE, 52));
                let px = bar_r.left() + bar_r.width() * frac;
                bp.line_segment([Pos2::new(px, bar_r.top()), Pos2::new(px, bar_r.bottom())], Stroke::new(2.0_f32, COL_VALENCE));
                if (bar_resp.clicked() || bar_resp.dragged()) && bar_resp.interact_pointer_pos().is_some() {
                    let pos = bar_resp.interact_pointer_pos().unwrap();
                    let f = ((pos.x - bar_r.left()) / bar_r.width().max(1.0)).clamp(0.0, 1.0);
                    let target = (f * (n - 1) as f32).round() as usize;
                    self.replay.playing = false;
                    self.replay.seek_to(target, &self.state, &self.shadow_state);
                }
            }

            if tactical_btn(ui, "TIMELINE", COL_VALENCE, false, None).clicked() {
                if let Some(r_idx) = self.workspaces.iter().position(|w| w.preset == WorkspacePreset::Replay) {
                    self.active_workspace = r_idx;
                }
            }
        });
    }

    fn render_replay_timeline_body(&mut self, ui: &mut egui::Ui, snap: &FrameSnapshot, is_external: bool, id_suffix: &str) {
        let avail_sessions = {
            let g = lock_state(&self.shadow_state);
            if !g.available_sessions.is_empty() {
                g.available_sessions.clone()
            } else {
                scan_archived_sessions()
            }
        };

        // Row 1: Session Loader + Transport Controls + Speed + Timecode
        // The pop-out toggle holds the top-right corner; everything else wraps in the space left of it.
        let row = ui.available_rect_before_wrap();
        let split = row.right() - if is_external { 62.0 } else { 26.0 };
        ui.scope_builder(
            egui::UiBuilder::new()
                .max_rect(Rect::from_min_max(Pos2::new(split, row.top()), Pos2::new(row.right(), row.top() + 22.0)))
                .layout(egui::Layout::right_to_left(egui::Align::Center)),
            |ui| self.popout_btn(ui, ScopePane::ReplayTimeline, is_external),
        );
        let transport = Rect::from_min_max(row.min, Pos2::new(split - 6.0, row.top() + 22.0));
        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(transport).layout(egui::Layout::left_to_right(egui::Align::Center).with_main_wrap(true)), |ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 4.0);
            let cur_sid = self
                .replay
                .session
                .as_ref()
                .map(|s| s.session_id.as_str())
                .unwrap_or("Pick archive");

            egui::ComboBox::from_id_salt(format!("replay_session_pick_{id_suffix}"))
                .selected_text(RichText::new(cur_sid).font(mono_font(10.6)).color(TEXT_HI))
                .width(ui.available_width().clamp(150.0, 235.0))
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_label(false, RichText::new("◆ Synthetic demo").font(mono_font(10.6)).color(COL_VALENCE))
                        .clicked()
                    {
                        let demo_sess = ReplaySession::build_synthetic_demo(&self.atlas.l27_coords);
                        self.replay.load_session(demo_sess, false, &self.state, &self.shadow_state);
                    }
                    ui.separator();
                    if avail_sessions.is_empty() {
                        ui.label(RichText::new("No archives in LaCie or logs/spool").font(mono_font(10.3)).color(TEXT_DIM));
                    } else {
                        for sref in &avail_sessions {
                            let is_cur = self
                                .replay
                                .session
                                .as_ref()
                                .map(|s| s.archive_dir == sref.archive_dir)
                                .unwrap_or(false);
                            if ui.selectable_label(is_cur, RichText::new(sref.label()).font(mono_font(10.4))).clicked() {
                                self.replay.load_path(&sref.archive_dir, false, &self.state, &self.shadow_state);
                            }
                        }
                    }
                });

            if !self.replay.is_active() {
                if tactical_btn(ui, "▶ DEMO", COL_VALENCE, false, None)
                    .on_hover_text("Load a 160-token synthetic session with steering, a loop alarm, shadow events and a lens lane")
                    .clicked()
                {
                    let demo_sess = ReplaySession::build_synthetic_demo(&self.atlas.l27_coords);
                    self.replay.load_session(demo_sess, false, &self.state, &self.shadow_state);
                }
            }

            if let Some(sess) = self.replay.session.clone() {
                let n = sess.tokens.len();
                let cur = self.replay.cursor.min(n.saturating_sub(1));
                let cur_t = sess.tokens.get(cur).map(|t| t.t_s).unwrap_or(0.0);

                if tactical_btn(
                    ui,
                    if self.replay.playing { "❚❚ PAUSE" } else { "▶ PLAY" },
                    if self.replay.playing { COL_AROUSAL } else { COL_LEASE },
                    self.replay.playing,
                    None,
                )
                .on_hover_text("Space")
                .clicked()
                {
                    self.replay.playing = !self.replay.playing;
                }
                if tactical_btn(ui, "◂", TEXT_MID, false, None).on_hover_text("Back 1 token · ←   Back 10 · Shift+←").clicked() {
                    self.replay.step_by(-1, &self.state, &self.shadow_state);
                }
                if tactical_btn(ui, "▸", TEXT_MID, false, None).on_hover_text("Forward 1 token · →   Forward 10 · Shift+→").clicked() {
                    self.replay.step_by(1, &self.state, &self.shadow_state);
                }

                for &spd in &[0.25_f32, 0.5, 1.0, 2.0, 4.0] {
                    let lbl = if spd < 0.5 {
                        "0.25×".to_string()
                    } else if spd < 1.0 {
                        "0.5×".to_string()
                    } else {
                        format!("{spd:.0}×")
                    };
                    if tactical_btn(ui, &lbl, COL_VALENCE, (self.replay.speed - spd).abs() < 0.01, None).clicked() {
                        self.replay.speed = spd;
                    }
                }

                ui.label(
                    RichText::new(format!("{:>4}/{}  {:.2}s / {:.2}s", cur + 1, n.max(1), cur_t, sess.duration_s))
                        .font(mono_font(11.2))
                        .color(TEXT_HI),
                );
            }
        });

        if let Some(err) = &self.replay.load_error {
            ui.label(RichText::new(err).font(mono_font(11.0)).color(COL_KILL));
        }

        let Some(sess) = self.replay.session.clone() else {
            Frame::new()
                .fill(BG_WELL)
                .stroke(Stroke::new(1.0_f32, BORDER))
                .corner_radius(CornerRadius::ZERO)
                .inner_margin(Margin::same(12))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.label(
                        RichText::new("NO SESSION LOADED")
                            .font(mono_font(11.4))
                            .color(TEXT_DIM),
                    )
                    .on_hover_text("Pick an archive above, load the demo, or launch with --replay <session_dir>.");
                });
            return;
        };

        // Row 2: Jump-to-Event Buttons
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
            for (filter, lbl, col) in [
                (JumpFilter::Steering, "STEER", COL_CONSENT),
                (JumpFilter::ReliefAlarm, "RELIEF", COL_KILL),
                (JumpFilter::ShadowAction, "SHADOW", COL_SHADOW),
                (JumpFilter::HighGap, "GAP", COL_AROUSAL),
            ] {
                let cnt = sess.count_jump_targets(filter);
                let mut jump = |fwd: bool| {
                    if let Some(sid) = self.replay.jump_event(filter, fwd, &self.state, &self.shadow_state).and_then(|m| m.shadow_id) {
                        self.shadow_selected_id = Some(sid);
                    }
                };
                ui.add_enabled_ui(cnt > 0, |ui| {
                    if tactical_btn(ui, "‹", col, false, None).on_hover_text(format!("Previous {lbl} event")).clicked() {
                        jump(false);
                    }
                    if tactical_btn(ui, &format!("{lbl} {cnt} ›"), col, false, None).on_hover_text(format!("Next {lbl} event")).clicked() {
                        jump(true);
                    }
                });
                ui.add_space(4.0);
            }
            if sess.shard_count > 1 {
                hud_tag(ui, COL_DECK, &format!("{} SHARDS", sess.shard_count), false, snap.pulse);
            }
            if let Some(dig) = &sess.digest {
                hud_tag(
                    ui,
                    COL_DECK,
                    &format!("{} turns · {} steered · {} mcp", dig.total_turns, dig.steered_turns, dig.mcp_call_count),
                    false,
                    snap.pulse,
                );
            }
        });

        let has_lens = sess.has_logit_lens();
        let avail_h = ui.available_height().max(170.0);

        egui::ScrollArea::vertical()
            .id_salt(format!("replay_timeline_scroll_{id_suffix}"))
            .auto_shrink([false, false])
            .max_height(avail_h)
            .show(ui, |ui| {
                let n = sess.tokens.len();
                let cur = self.replay.cursor.min(n.saturating_sub(1));
                let canvas_w = ui.available_width().max(320.0);

                // Synchronized Multi-Track DAW Scrubber Canvas (3 lanes: Neural, Steering/Relief, Shadow Actions)
                let hdr_h = 22.0_f32;
                let lane1_h = 66.0_f32; // Neural (VA, L21, RPE, N423 + <think> shading)
                let lane2_h = 34.0_f32; // Steering & Relief Pins
                let lane3_h = 36.0_f32; // Shadow Actions (clickable pills)
                let total_h = hdr_h + lane1_h + lane2_h + lane3_h + 6.0;
                let label_col_w = 104.0_f32;

                let (rect, resp) = ui.allocate_exact_size(Vec2::new(canvas_w, total_h), Sense::click_and_drag());
                let p = ui.painter_at(rect);
                p.rect_filled(rect, CornerRadius::ZERO, BG_WELL);
                p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);

                let track_x0 = rect.left() + label_col_w;
                let track_x1 = rect.right() - 8.0;
                let track_w = (track_x1 - track_x0).max(60.0);
                let idx_to_x = |idx: usize| -> f32 {
                    if n <= 1 {
                        track_x0
                    } else {
                        track_x0 + (idx.min(n - 1) as f32 / (n - 1) as f32) * track_w
                    }
                };
                let x_to_idx = |x: f32| -> usize {
                    if n <= 1 {
                        0
                    } else {
                        let f = ((x - track_x0) / track_w).clamp(0.0, 1.0);
                        (f * (n - 1) as f32).round() as usize
                    }
                };

                // Lane label gutter background
                p.rect_filled(
                    Rect::from_min_max(rect.min, Pos2::new(track_x0, rect.bottom())),
                    CornerRadius::ZERO,
                    BG_VOID,
                );
                p.line_segment(
                    [Pos2::new(track_x0, rect.top()), Pos2::new(track_x0, rect.bottom())],
                    Stroke::new(1.0_f32, BORDER),
                );

                // Ruler Header
                let y_l1 = rect.top() + hdr_h;
                let y_l2 = y_l1 + lane1_h;
                let y_l3 = y_l2 + lane2_h;
                for tick_i in 0..=4 {
                    let frac = tick_i as f32 / 4.0;
                    let tx = track_x0 + frac * track_w;
                    let t_val = sess.duration_s * frac as f64;
                    p.line_segment(
                        [Pos2::new(tx, rect.top() + 4.0), Pos2::new(tx, rect.bottom())],
                        Stroke::new(0.6_f32, GRID_DIM),
                    );
                    let align = if tick_i == 4 { Align2::RIGHT_CENTER } else { Align2::LEFT_CENTER };
                    p.text(
                        Pos2::new(if tick_i == 4 { tx - 2.0 } else { tx + 3.0 }, rect.top() + hdr_h * 0.5),
                        align,
                        format!("{t_val:.1}s"),
                        mono_font(9.5),
                        TEXT_DIM,
                    );
                }
                for sep_y in [y_l1, y_l2, y_l3] {
                    p.line_segment([Pos2::new(rect.left(), sep_y), Pos2::new(rect.right(), sep_y)], Stroke::new(1.0_f32, BORDER));
                }

                // ── LANE 1: NEURAL (L27 VA · L21 Sync · L18 RPE · L32 N423 + <think> shading) ──
                let lane_lbl = |y: f32, txt: &str| {
                    p.text(Pos2::new(rect.left() + 9.0, y), Align2::LEFT_CENTER, txt, mono_font(10.4), TEXT_MID);
                };
                lane_lbl(y_l1 + 12.0, "NEURAL");
                for (i, (col, lbl)) in [(COL_VALENCE, "VAL"), (COL_AROUSAL, "L21"), (COL_RPE, "RPE"), (COL_TURB, "N423"), (COL_L10, "<think>")].into_iter().enumerate() {
                    let (cx, cy) = (rect.left() + 9.0 + (i % 2) as f32 * 40.0, y_l1 + 27.0 + (i / 2) as f32 * 13.0);
                    // Traces key as a line; the <think> band keys as a block.
                    let key_h = if i == 4 { 7.0 } else { 2.0 };
                    p.rect_filled(Rect::from_center_size(Pos2::new(cx + 3.0, cy), Vec2::new(6.0, key_h)), CornerRadius::ZERO, if i == 4 { tint(col, 120) } else { col });
                    p.text(Pos2::new(cx + 10.0, cy), Align2::LEFT_CENTER, lbl, mono_font(9.4), TEXT_DIM);
                }

                if n >= 2 {
                    // <think> phase background shading
                    let mut i = 0;
                    while i < n {
                        if sess.tokens[i].in_think {
                            let start_i = i;
                            while i < n && sess.tokens[i].in_think {
                                i += 1;
                            }
                            let x0 = idx_to_x(start_i);
                            let x1 = idx_to_x(i.saturating_sub(1)).max(x0 + 2.0);
                            p.rect_filled(
                                Rect::from_min_max(Pos2::new(x0, y_l1 + 1.0), Pos2::new(x1, y_l2 - 1.0)),
                                CornerRadius::ZERO,
                                tint(COL_L10, 26),
                            );
                        } else {
                            i += 1;
                        }
                    }

                    // Downsample cleanly to <= 320 points for fast 60fps polyline rendering
                    let step = (n / 320).max(1);
                    let mut pts_v = Vec::new();
                    let mut pts_rpe = Vec::new();
                    let mut pts_l21 = Vec::new();
                    let mut pts_n423 = Vec::new();
                    let mid_y = y_l1 + lane1_h * 0.5;
                    for ti in (0..n).step_by(step) {
                        let x = idx_to_x(ti);
                        let ev = &sess.tokens[ti].event;
                        let vy = (mid_y - (ev.state.v_27 / 0.14).clamp(-1.0, 1.0) * (lane1_h * 0.40)).clamp(y_l1 + 3.0, y_l2 - 3.0);
                        let ry = (mid_y - (ev.rpe.value / 1.5).clamp(-1.0, 1.0) * (lane1_h * 0.36)).clamp(y_l1 + 3.0, y_l2 - 3.0);
                        let ly = (y_l2 - 4.0 - (ev.workspace.l21_coherence / 0.45).clamp(0.0, 1.0) * (lane1_h - 10.0)).clamp(y_l1 + 3.0, y_l2 - 3.0);
                        let ny = (mid_y - (ev.champions.L32_N423.val / 0.30).clamp(-1.0, 1.0) * (lane1_h * 0.34)).clamp(y_l1 + 3.0, y_l2 - 3.0);
                        pts_v.push(Pos2::new(x, vy));
                        pts_rpe.push(Pos2::new(x, ry));
                        pts_l21.push(Pos2::new(x, ly));
                        pts_n423.push(Pos2::new(x, ny));
                    }
                    p.add(Shape::line(pts_l21, Stroke::new(1.0_f32, tint(COL_AROUSAL, 150))));
                    p.add(Shape::line(pts_rpe, Stroke::new(1.1_f32, tint(COL_RPE, 175))));
                    p.add(Shape::line(pts_n423, Stroke::new(1.0_f32, tint(COL_TURB, 155))));
                    p.add(Shape::line(pts_v, Stroke::new(1.6_f32, COL_VALENCE)));
                }

                // ── LANE 2: STEERING & RELIEF PINS ──
                lane_lbl(y_l2 + lane2_h * 0.5, "RELIEF");
                let mut clicked_pin_idx: Option<(usize, Option<u64>)> = None;
                let mut hover_tip: Option<String> = None;
                let pointer_pos = resp.hover_pos();
                let was_clicked = resp.clicked();

                let is_lane2 = |m: &crate::replay::ReplayMarker| {
                    matches!(
                        m.kind,
                        ReplayMarkerKind::SteeringEngage
                            | ReplayMarkerKind::SteeringDisarm
                            | ReplayMarkerKind::ReliefStepDown
                            | ReplayMarkerKind::ReliefPause
                            | ReplayMarkerKind::LoopAlarm
                            | ReplayMarkerKind::Conflict409
                            | ReplayMarkerKind::HighSuppressionGap
                    )
                };
                let pins: Vec<_> = sess.markers.iter().filter(|m| is_lane2(m)).collect();
                for (pi, m) in pins.iter().enumerate() {
                    let mx = idx_to_x(m.token_idx);
                    let col = match m.kind {
                        ReplayMarkerKind::SteeringEngage => COL_LEASE,
                        ReplayMarkerKind::SteeringDisarm => COL_KILL,
                        ReplayMarkerKind::ReliefStepDown => COL_VALENCE,
                        ReplayMarkerKind::ReliefPause => COL_NULL,
                        ReplayMarkerKind::LoopAlarm | ReplayMarkerKind::Conflict409 => COL_KILL,
                        ReplayMarkerKind::HighSuppressionGap => COL_AROUSAL,
                        _ => TEXT_MID,
                    };
                    p.line_segment([Pos2::new(mx, y_l2 + 3.0), Pos2::new(mx, y_l3 - 3.0)], Stroke::new(1.4_f32, col));
                    let cy = y_l2 + lane2_h * 0.5;
                    let d = 4.2_f32;
                    p.add(Shape::convex_polygon(
                        vec![Pos2::new(mx, cy - d), Pos2::new(mx + d, cy), Pos2::new(mx, cy + d), Pos2::new(mx - d, cy)],
                        col,
                        Stroke::NONE,
                    ));
                    // A label may run up to the next pin; below ~4 glyphs the pin stands alone and the tooltip names it.
                    let room = pins.get(pi + 1).map(|nx| idx_to_x(nx.token_idx)).unwrap_or(track_x1) - mx - 14.0;
                    if room >= 28.0 {
                        text_fit(&p, Pos2::new(mx + 8.0, cy), Align2::LEFT_CENTER, &m.label, mono_font(9.6), TEXT_MID, room);
                    }
                    if let Some(hp) = pointer_pos {
                        if hp.y >= y_l2 && hp.y <= y_l3 && (hp.x - mx).abs() <= 7.0 {
                            hover_tip = Some(format!("{} @ {:.2}s (tok #{}) — {}", m.label, m.t_s, m.token_idx + 1, m.detail));
                            if was_clicked {
                                clicked_pin_idx = Some((m.token_idx, m.shadow_id));
                            }
                        }
                    }
                }

                // ── LANE 3: SHADOW ACTIONS (CLICKABLE SHELL / HTTP PILLS) ──
                lane_lbl(y_l3 + lane3_h * 0.5, "SHADOW");
                for (ti, ts, entry) in &sess.shadow_entries {
                    let sx = idx_to_x(*ti);
                    let col = shadow_accent(entry);
                    let is_sel = self.replay.selected_shadow_id == Some(entry.id);
                    let pill_w = 54.0_f32;
                    let px0 = (sx - 4.0).clamp(track_x0 + 2.0, (track_x1 - pill_w).max(track_x0 + 2.0));
                    let pr = Rect::from_min_size(Pos2::new(px0, y_l3 + 7.0), Vec2::new(pill_w, lane3_h - 14.0));
                    p.rect_filled(
                        pr,
                        CornerRadius::ZERO,
                        tint(col, if is_sel { 78 } else { 32 }),
                    );
                    p.rect_stroke(pr, CornerRadius::ZERO, Stroke::new(if is_sel { 1.6_f32 } else { 1.0_f32 }, col), StrokeKind::Inside);
                    p.with_clip_rect(pr).text(pr.center(), Align2::CENTER_CENTER, entry.kind.tag(), mono_font(9.2), TEXT_HI);

                    if let Some(hp) = pointer_pos {
                        if pr.contains(hp) {
                            hover_tip = Some(format!("[{}] {} @ {:.2}s — {}", entry.status_badge, entry.headline, ts, entry.subline));
                            if was_clicked {
                                clicked_pin_idx = Some((*ti, Some(entry.id)));
                            }
                        }
                    }
                }

                // ── FULL-HEIGHT PLAYHEAD ──
                let ph_x = idx_to_x(cur);
                p.line_segment([Pos2::new(ph_x, rect.top()), Pos2::new(ph_x, rect.bottom())], Stroke::new(2.0_f32, COL_VALENCE));
                p.add(Shape::convex_polygon(
                    vec![
                        Pos2::new(ph_x - 5.0, rect.top() + 1.0),
                        Pos2::new(ph_x + 5.0, rect.top() + 1.0),
                        Pos2::new(ph_x, rect.top() + 9.0),
                    ],
                    COL_VALENCE,
                    Stroke::NONE,
                ));

                // Click/drag interaction
                if let Some((pin_tok, pin_sid)) = clicked_pin_idx {
                    self.replay.playing = false;
                    self.replay.selected_shadow_id = pin_sid;
                    self.replay.seek_to(pin_tok, &self.state, &self.shadow_state);
                    if let Some(sid) = pin_sid {
                        self.shadow_selected_id = Some(sid);
                        if let Some((_, _, se)) = sess.shadow_entries.iter().find(|(_, _, e)| e.id == sid) {
                            self.shadow_highlight_ts_ms = se.ts_ms;
                        }
                    }
                } else if (resp.dragged() || resp.clicked()) && resp.interact_pointer_pos().is_some() {
                    let pos = resp.interact_pointer_pos().unwrap();
                    if pos.x >= track_x0 {
                        let target = x_to_idx(pos.x);
                        self.replay.playing = false;
                        self.replay.seek_to(target, &self.state, &self.shadow_state);
                    }
                }

                if let Some(tip) = hover_tip {
                    egui::show_tooltip_at_pointer(ui.ctx(), ui.layer_id(), Id::new(format!("replay_pin_tip_{id_suffix}")), |ui| {
                        ui.label(RichText::new(tip).font(mono_font(11.0)).color(TEXT_HI));
                    });
                }

                ui.add_space(6.0);

                // ── LANE 4 (CONDITIONAL!): OPTIONAL `logit_lens_replay.jsonl` TRACK ──
                if has_lens {
                    Frame::new()
                        .fill(BG_WELL)
                        .stroke(Stroke::new(1.0_f32, BORDER))
                        .corner_radius(CornerRadius::ZERO)
                        .inner_margin(Margin::symmetric(10, 7))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            let spoken_tok = sess
                                .logit_lens_by_token
                                .get(&cur)
                                .filter(|f| !f.spoken_token.is_empty())
                                .map(|f| f.spoken_token.as_str())
                                .or_else(|| sess.tokens.get(cur).map(|t| t.event.token.as_str()))
                                .unwrap_or("");
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new(format!("LENS · {}", sess.lens_type)).font(mono_font(10.4)).color(COL_NULL))
                                    .on_hover_text("Intermediate vocabulary projection: candidate pre-surface lexical tendency.\nComputed offline; adds no live cost.");
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    hud_tag(ui, COL_LEASE, &format!("SPOKEN {:?}", spoken_tok), false, snap.pulse);
                                });
                            });
                            if let Some(frame) = sess.logit_lens_by_token.get(&cur) {
                                ui.add_space(3.0);
                                for layer_name in &sess.lens_layers {
                                    if let Some(cands) = frame.layers.get(layer_name) {
                                        ui.horizontal_wrapped(|ui| {
                                            ui.spacing_mut().item_spacing = Vec2::new(6.0, 2.0);
                                            ui.label(RichText::new(format!("{layer_name:<4}")).font(mono_font(10.8)).color(TEXT_DIM));
                                            for (ci, cand) in cands.iter().take(5).enumerate() {
                                                let col = if ci == 0 { COL_NULL } else { BORDER_HI };
                                                hud_tag(
                                                    ui,
                                                    col,
                                                    &format!("{:?} {:.0}%", cand.tok, (cand.p * 100.0).clamp(0.0, 100.0)),
                                                    false,
                                                    0.4,
                                                );
                                            }
                                        });
                                    }
                                }
                            } else {
                                ui.label(
                                    RichText::new("NO LENS FRAME AT THIS TOKEN")
                                        .font(mono_font(10.4))
                                        .color(TEXT_DIM),
                                );
                            }
                        });
                    ui.add_space(6.0);
                }

                // ── INLINE SELECTED SHADOW ACTION INSPECTOR ──
                let active_shadow = self
                    .replay
                    .selected_shadow_id
                    .and_then(|sid| sess.shadow_entries.iter().find(|(_, _, e)| e.id == sid))
                    .or_else(|| sess.shadow_entries.iter().rev().find(|(ti, _, _)| *ti <= cur));

                if let Some((ti, ts, entry)) = active_shadow {
                    let col = shadow_accent(entry);
                    Frame::new()
                        .fill(BG_WELL)
                        .stroke(Stroke::new(1.0_f32, BORDER))
                        .corner_radius(CornerRadius::ZERO)
                        .inner_margin(Margin::symmetric(10, 6))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                hud_tag(ui, col, &format!("{} · {}", entry.kind.tag(), entry.status_badge), false, snap.pulse);
                                ui.label(RichText::new(&entry.headline).font(mono_font(11.2)).color(TEXT_HI));
                                ui.label(
                                    RichText::new(format!("@ {:.2}s (tok #{})", ts, ti + 1))
                                        .font(mono_font(10.2))
                                        .color(TEXT_DIM),
                                );
                            });
                            if !entry.cwd.is_empty() || !entry.git_status.is_empty() {
                                ui.label(
                                    RichText::new(format!(
                                        "cwd: {}  |  git: {}  |  {}",
                                        if entry.cwd.is_empty() { "--" } else { &entry.cwd },
                                        if entry.git_status.is_empty() { "clean" } else { &entry.git_status },
                                        entry.subline
                                    ))
                                    .font(mono_font(10.2))
                                    .color(TEXT_MID),
                                );
                            }
                            if !entry.stdout.is_empty() {
                                ui.label(RichText::new(format!("stdout: {}", entry.stdout.chars().take(240).collect::<String>())).font(mono_font(10.2)).color(TEXT_HI));
                            }
                            if !entry.stderr.is_empty() {
                                ui.label(RichText::new(format!("stderr: {}", entry.stderr.chars().take(240).collect::<String>())).font(mono_font(10.2)).color(COL_KILL));
                            }
                        });
                }
            });
    }

    fn render_live_stream_body(&mut self, ui: &mut egui::Ui, snap: &FrameSnapshot, is_external: bool, id_suffix: &str) {
        // Reserve bottom space for presets + prompt input only in interactive lab mode (zero redundant read-only footer!)
        let controls_h = if self.read_only { 0.0_f32 } else { 74.0_f32 };
        row_rtl(ui, 22.0, |ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 0.0);
            self.popout_btn(ui, ScopePane::LiveStream, is_external);
            if tactical_btn(ui, &format!("NEW ({})", snap.chat_turns), TEXT_MID, false, None).on_hover_text("Start a new multi-turn session").clicked() {
                let mut g = lock_state(&self.state);
                g.chat_history.clear();
                g.archived_msg_count = 0;
                g.live_stream_tokens.clear();
                g.chat_tokens.clear();
                g.chat_error = None;
                g.session_log_path = crate::resolve_default_path(&format!(
                    "logs/sessions/qwen4_scope_{}.jsonl",
                    now_epoch_ms()
                ));
                g.kiroku_status = "NEW MULTI-TURN SESSION".into();
                g.bump_rev();
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                for (lbl, col, mode, tip) in [
                    ("VALENCE", COL_VALENCE, ChatColorMode::Valence, "Tint tokens by L27 valence: cyan pleasant, coral unpleasant"),
                    ("TURB", COL_TURB, ChatColorMode::Turbulence, "Tint tokens by turbulence: coral elevated, crimson high"),
                    ("CONF", COL_AROUSAL, ChatColorMode::Confidence, "Tint uncertain tokens: amber p ≤ 0.85, crimson p ≤ 0.45"),
                ] {
                    if tactical_btn(ui, lbl, col, self.chat_color_mode == mode, None).on_hover_text(tip).clicked() {
                        self.chat_color_mode = mode;
                    }
                }
            });
        });

        // Persistent chat error banner ABOVE the token stream (never hides tokens!)
        if let Some(err) = &snap.chat_error {
            Frame::new()
                .fill(tint(COL_KILL, 26))
                .stroke(Stroke::new(1.0_f32, COL_KILL))
                .corner_radius(CornerRadius::ZERO)
                .inner_margin(Margin::symmetric(8, 4))
                .show(ui, |ui| {
                    row_rtl(ui, 20.0, |ui| {
                        if tactical_btn(ui, "×", COL_KILL, false, None).clicked() {
                            let mut g = lock_state(&self.state);
                            g.chat_error = None;
                            g.bump_rev();
                        }
                        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                            ui.add(egui::Label::new(RichText::new(err).color(TEXT_HI).font(mono_font(11.2))).truncate()).on_hover_text(err);
                        });
                    });
                });
        }

        let stream_h = (ui.available_height() - controls_h).max(40.0);
        let tokens_to_show = if !snap.live_tokens.is_empty() {
            &snap.live_tokens
        } else {
            &snap.chat_tokens
        };
        Frame::new()
            .fill(BG_WELL)
            .stroke(Stroke::new(1.0_f32, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                let ih = (stream_h - 22.0).max(18.0);
                ui.set_min_size(Vec2::new(ui.available_width(), ih));
                egui::ScrollArea::vertical()
                    .id_salt(format!("auto_live_tokens_{id_suffix}"))
                    .max_height(ih)
                    .min_scrolled_height(ih) // the 64px default would push SEND off a short pane
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        if tokens_to_show.is_empty() {
                            ui.label(
                                RichText::new("AWAITING TOKENS")
                                .color(TEXT_DIM)
                                .font(mono_font(12.0)),
                            );
                        } else {
                            // Unified LayoutJob renderer: exact left-margin alignment on every `\n`,
                            // uniform 19px line height (zero baseline bobbing from kaomoji/symbols),
                            // word-boundary wrapping (zero 2px BPE subword cracks!), and exact per-token hover!
                            let wrap_w = (ui.available_width() - 12.0).max(80.0);
                            let (job, token_spans) = build_live_stream_layout_job(
                                tokens_to_show,
                                wrap_w,
                            );
                            let galley = ui.fonts(|f| f.layout_job(job));
                            let (text_rect, text_resp) = ui.allocate_exact_size(
                                Vec2::new(wrap_w, galley.size().y.max(24.0)),
                                Sense::hover(),
                            );
                            paint_token_heat(ui.painter(), text_rect.min, &galley, &token_spans, |ti| {
                                tokens_to_show.get(ti).map(|t| token_heat_bg(t, self.chat_color_mode, snap.demo_mode)).unwrap_or_default()
                            });
                            ui.painter().galley(text_rect.min, galley.clone(), TEXT_HI);

                            if let Some(hover_pos) = text_resp.hover_pos() {
                                if text_rect.contains(hover_pos) {
                                    let rel = hover_pos - text_rect.min;
                                    let cursor = galley.cursor_from_pos(rel);
                                    let cursor_rect = galley.pos_from_cursor(&cursor);
                                    if rel.x <= cursor_rect.max.x + 14.0
                                        && rel.y >= cursor_rect.min.y - 2.0
                                        && rel.y <= cursor_rect.max.y + 2.0
                                    {
                                        if let Some((cs, ce, tok_idx)) = lookup_token_span(&token_spans, cursor.ccursor.index) {
                                            if let Some(tok) = tokens_to_show.get(tok_idx) {
                                                // Draw crisp 1px focus underline under the hovered token's exact glyphs
                                                let r0 = galley.pos_from_ccursor(egui::text::CCursor::new(cs));
                                                let r1 = galley.pos_from_ccursor(egui::text::CCursor::new(ce));
                                                if (r0.min.y - r1.min.y).abs() < 2.0 && r1.max.x > r0.min.x {
                                                    let hl = Rect::from_min_max(
                                                        text_rect.min + Vec2::new(r0.min.x, r0.min.y + 1.0),
                                                        text_rect.min + Vec2::new(r1.max.x, r0.max.y - 1.0),
                                                    );
                                                    ui.painter().rect_stroke(
                                                        hl,
                                                        CornerRadius::ZERO,
                                                        Stroke::new(1.0_f32, COL_VALENCE),
                                                        StrokeKind::Inside,
                                                    );
                                                }
                                                egui::show_tooltip_at_pointer(
                                                    ui.ctx(),
                                                    ui.layer_id(),
                                                    Id::new(format!("live_tok_tip_{id_suffix}")),
                                                    |ui| {
                                                        let mode_tag = if tok.in_think { "  [<think>]" } else { "" };
                                                        let gen_tag = if tok.n_gen > 0 { format!("  (#{})", tok.n_gen) } else { String::new() };
                                                        ui.label(
                                                            RichText::new(format!("Token: {:?}{gen_tag}{mode_tag}", tok.text))
                                                                .font(mono_font(12.0))
                                                                .color(TEXT_HI),
                                                        );
                                                        if let (Some(lp), Some(pr)) = (tok.logprob, tok.prob) {
                                                            ui.label(
                                                                RichText::new(format!("Confidence: {:.1}% (logprob {:.3})", pr * 100.0, lp))
                                                                    .font(mono_font(11.5))
                                                                    .color(COL_ENTROPY),
                                                            );
                                                        }
                                                        if let (Some(v), Some(a)) = (tok.v_27, tok.a_27) {
                                                            ui.label(
                                                                RichText::new(format!(
                                                                    "Emotion: {}  |  Valence {:+.3}  Arousal {:+.3}  Turbulence {:.2}",
                                                                    tok.top_emotion.as_deref().unwrap_or("--"),
                                                                    v,
                                                                    a,
                                                                    tok.turb.unwrap_or(0.0)
                                                                ))
                                                                .font(mono_font(11.5))
                                                                .color(COL_VALENCE),
                                                            );
                                                        }
                                                    },
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    });
            });

        if self.read_only {
            return;
        }

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 0.0);
            for (lbl, txt) in PRESET_PROMPTS {
                if tactical_btn(ui, lbl, TEXT_MID, false, None).clicked() {
                    self.prompt_text = (*txt).to_string();
                }
            }
            if ui.available_width() >= 150.0 {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add(egui::DragValue::new(&mut self.max_tokens).speed(8).range(16..=1024).prefix("MAX "));
                    ui.add(egui::DragValue::new(&mut self.temperature).speed(0.05).range(0.0..=1.5).fixed_decimals(2).prefix("TEMP "));
                });
            }
        });

        let row_w = ui.available_width().floor();
        let btn_w = 88.0_f32;
        let igap = 8.0_f32;
        let edit_w = (row_w - btn_w - igap).max(120.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = Vec2::ZERO;
            let edit_resp = ui.add_sized(
                Vec2::new(edit_w, 28.0),
                egui::TextEdit::singleline(&mut self.prompt_text)
                    .font(mono_font(12.2))
                    .margin(Margin::symmetric(8, 5))
                    .hint_text("Message Qwen4-Cyber"),
            );
            let enter_send = edit_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));

            ui.add_space(igap);

            if snap.chat_streaming {
                if tactical_btn(ui, "■ STOP", COL_KILL, true, Some(btn_w)).clicked() {
                    self.stop_chat_stream();
                }
            } else if tactical_btn(ui, "▸ SEND", COL_LEASE, true, Some(btn_w)).clicked() || enter_send {
                self.start_chat_stream();
                if enter_send {
                    edit_resp.request_focus();
                }
            }
        });
    }

    fn render_steering_deck_body(&mut self, ui: &mut egui::Ui, snap: &FrameSnapshot, is_external: bool, id_suffix: &str) {
        row_rtl(ui, 22.0, |ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 0.0);
            self.popout_btn(ui, ScopePane::SteeringDeck, is_external);
            ui.add_space(4.0);
            for ttl in [300_i64, 180, 60] {
                if tactical_btn(ui, &format!("{ttl}s"), COL_VALENCE, self.lease_ttl_s == ttl, None).on_hover_text("Requested lease lifetime").clicked() {
                    self.lease_ttl_s = ttl;
                }
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                let ask_lbl = if snap.handshake_busy { "◆ ASKING QWEN..." } else { "◆ ASK QWEN (LIVE)" };
                if ui
                    .add_enabled(!self.read_only && !snap.handshake_busy, tactical_btn_widget(ask_lbl, COL_VALENCE, !self.read_only, None))
                    .clicked()
                {
                    self.request_live_qwen_consent();
                }
                if ui
                    .add_enabled(!self.read_only && !snap.handshake_busy, tactical_btn_widget("▸ VERIFY RECEIPT v3", COL_LEASE, false, None))
                    .clicked()
                {
                    self.verify_receipt_lease();
                }
            });
        });
        draw_lease_banner(ui, &snap.steering, snap.lease_live, snap.lease_rem_s, snap.handshake_busy);

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 0.0);
            let cur_name = self
                .gguf_pairs
                .get(self.selected_pair_idx)
                .map(|p| p.display_name.as_str())
                .unwrap_or("(NO GGUFS)");
            egui::ComboBox::from_id_salt(format!("concept_combo_{id_suffix}"))
                .selected_text(RichText::new(cur_name).font(mono_font(12.0)).color(TEXT_HI))
                .width((ui.available_width() * 0.44).clamp(145.0, 290.0))
                .show_ui(ui, |ui| {
                    for (idx, p) in self.gguf_pairs.iter().enumerate() {
                        ui.selectable_value(
                            &mut self.selected_pair_idx,
                            idx,
                            RichText::new(&p.display_name).font(mono_font(12.0)),
                        );
                    }
                });
            if tactical_btn(ui, "TARGET", COL_VALENCE, !self.use_null_control, None).clicked() {
                self.use_null_control = false;
            }
            if tactical_btn(ui, "NULL", COL_NULL, self.use_null_control, None).clicked() {
                self.use_null_control = true;
            }
            let blind_ok = snap.steering.lease.consecutive_blinded < 1;
            if !blind_ok {
                self.blinded_arm = false;
            }
            if ui
                .add_enabled(blind_ok, tactical_btn_widget("BLIND", COL_AROUSAL, self.blinded_arm && blind_ok, None))
                .clicked()
            {
                self.blinded_arm = !self.blinded_arm;
            }
            ui.checkbox(
                &mut self.single_turn_auto_disarm,
                RichText::new("1-Turn").font(mono_font(11.5)).color(COL_LEASE),
            );
        });

        let raw_max_a = if snap.lease_live { snap.steering.lease.max_alpha } else { 3.0 };
        let slider_hi = slider_max_alpha(raw_max_a);
        let can_engage_dose = slider_hi >= 0.05;
        if can_engage_dose {
            self.alpha = clamp_dose_alpha(self.alpha, raw_max_a);
        }
        ui.horizontal(|ui| {
            let rel_suffix = format!("× ({:.2}% resid · cap {:.2}×)", self.alpha * 5.0, raw_max_a);
            ui.label(RichText::new("DOSE α:").font(mono_font(12.0)).color(TEXT_MID));
            ui.add_enabled(
                can_engage_dose,
                egui::Slider::new(&mut self.alpha, 0.05..=slider_hi.max(0.05))
                    .step_by(0.05)
                    .fixed_decimals(2)
                    .suffix(rel_suffix),
            );
            if can_engage_dose {
                self.alpha = clamp_dose_alpha(self.alpha, raw_max_a);
            }
        });

        let act_w = ui.available_width().floor();
        let bgap = 7.0_f32;
        let side_w = 94.0_f32;
        let eng_w = (act_w - side_w * 2.0 - bgap * 2.0).max(160.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = Vec2::ZERO;
            let can_engage = !self.read_only && snap.lease_live && can_engage_dose;
            let eng_col = if !can_engage {
                TEXT_DIM
            } else if self.use_null_control {
                COL_NULL
            } else {
                COL_VALENCE
            };
            let eng_lbl = if self.read_only {
                "■ READ-ONLY"
            } else if !snap.lease_live {
                "■ LOCKED — GRANT LEASE FIRST"
            } else if !can_engage_dose {
                "■ DOSE BELOW 0.05× FLOOR"
            } else if self.use_null_control {
                "▸ ENGAGE ORTHOGONAL NULL"
            } else {
                "▸ ENGAGE TARGET VECTOR"
            };
            if ui
                .add_enabled(can_engage, tactical_btn_widget(eng_lbl, eng_col, can_engage, Some(eng_w)))
                .clicked()
            {
                self.engage_steering();
            }
            ui.add_space(bgap);
            if ui
                .add_enabled(!self.read_only, tactical_btn_widget("■ DISARM", COL_AROUSAL, !self.read_only && snap.steering.active, Some(side_w)))
                .clicked()
            {
                self.disarm_and_revoke(false);
            }
            ui.add_space(bgap);
            if ui
                .add_enabled(!self.read_only, tactical_btn_widget("× REVOKE", COL_KILL, !self.read_only && (snap.lease_live || snap.steering.active), Some(side_w)))
                .clicked()
            {
                self.disarm_and_revoke(true);
            }
        });

        if let Some(err) = &snap.steer_err {
            ui.label(RichText::new(err).color(COL_KILL).font(mono_font(11.5)));
        }

        let audit_h = ui.available_height().max(48.0);
        Frame::new()
            .fill(BG_WELL)
            .stroke(Stroke::new(1.0_f32, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(9))
            .show(ui, |ui| {
                let ih = (audit_h - 20.0).max(30.0);
                ui.set_min_size(Vec2::new(ui.available_width(), ih));
                egui::ScrollArea::vertical()
                    .id_salt(format!("audit_scroll_{id_suffix}"))
                    .max_height(ih)
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        if let Some(vb) = &snap.handshake_verbatim {
                            ui.label(RichText::new(format!("QWEN > {vb}")).color(COL_VALENCE).font(mono_font(11.5)));
                        }
                        if snap.steering.audit_recent.is_empty() {
                            ui.label(
                                RichText::new("NO AUDIT EVENTS")
                                    .color(TEXT_DIM)
                                    .font(mono_font(11.5)),
                            );
                        } else {
                            for entry in snap.steering.audit_recent.iter().rev().take(16) {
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
                                        .font(mono_font(11.4)),
                                );
                            }
                        }
                    });
            });
    }

    // ── SPAWN & RENDER DETACHED NATIVE OS VIEWPORTS FOR ANY OF THE 10 PANES! ──
    fn render_detached_viewports(&mut self, ctx: &egui::Context, snap: &FrameSnapshot) {
        let open_panes: Vec<ScopePane> = self.detached_panes.iter().copied().collect();
        for pane in open_panes {
            let mut keep = true;
            let [w, h] = pane.default_window_size();
            let vp_id = ViewportId::from_hash_of(format!("qwen4_vp_{pane:?}"));
            let id_sfx = format!("ext_{pane:?}");
            ctx.show_viewport_immediate(
                vp_id,
                ViewportBuilder::default()
                    .with_title(pane.window_title())
                    .with_inner_size([w, h])
                    .with_min_inner_size([520.0, 300.0]),
                |vctx, _| {
                    if vctx.input(|i| i.viewport().close_requested()) {
                        keep = false;
                    }
                    egui::CentralPanel::default()
                        .frame(Frame::new().fill(BG_VOID).corner_radius(CornerRadius::ZERO).inner_margin(Margin::same(10)))
                        .show(vctx, |ui| {
                            let sz = ui.available_size();
                            exact_cyber_panel(ui, sz, COL_VALENCE, |ui| {
                                self.render_pane_contents(ui, pane, snap, true, &id_sfx);
                            });
                        });
                },
            );
            if !keep {
                self.detached_panes.remove(&pane);
            }
        }
    }
}

struct ScopeTabViewer<'a> {
    app: &'a mut Qwen4ScopeApp,
    snap: &'a FrameSnapshot,
    ws_id: u64,
    pending_adds: &'a mut Vec<(SurfaceIndex, NodeIndex, ScopePane)>,
}

impl<'a> TabViewer for ScopeTabViewer<'a> {
    type Tab = ScopePane;

    fn title(&mut self, tab: &mut Self::Tab) -> WidgetText {
        // Restrained monochrome chrome tabs — active highlight carries semantic cyan, never rainbow soup!
        RichText::new(tab.tab_title())
            .font(mono_font(11.4))
            .into()
    }

    fn id(&mut self, tab: &mut Self::Tab) -> Id {
        Id::new(("qwen4_dock_tab", self.ws_id, *tab))
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab) {
        let sfx = format!("ws{}_{tab:?}", self.ws_id);
        self.app.render_pane_contents(ui, *tab, self.snap, false, &sfx);
    }

    fn context_menu(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab, _surface: SurfaceIndex, _node: NodeIndex) {
        let pane = *tab;
        let is_ext = self.app.detached_panes.contains(&pane);
        let lbl = if is_ext { "↙ Close External Window" } else { "↗ Pop Out to Native macOS Window" };
        if ui.button(RichText::new(lbl).font(mono_font(11.5)).color(COL_VALENCE)).clicked() {
            if is_ext {
                self.app.detached_panes.remove(&pane);
            } else {
                self.app.detached_panes.insert(pane);
            }
            ui.close_menu();
        }
    }

    fn add_popup(&mut self, ui: &mut egui::Ui, surface: SurfaceIndex, node: NodeIndex) {
        ui.set_min_width(210.0);
        ui.label(RichText::new("ADD PANE").font(mono_font(10.4)).color(TEXT_DIM));
        ui.separator();
        for pane in ScopePane::ALL {
            if ui
                .button(RichText::new(pane.tab_title()).font(mono_font(11.4)).color(TEXT_MID))
                .clicked()
            {
                self.pending_adds.push((surface, node, pane));
                ui.close_menu();
            }
        }
    }

    fn tab_style_override(&self, _tab: &Self::Tab, global_style: &TabStyle) -> Option<TabStyle> {
        // Kiroku Desktop discipline: calm monochrome gunmetal tabs; active focus glows crisp cyan
        let mut st = global_style.clone();
        st.active.outline_color = BORDER_HI;
        st.active.text_color = TEXT_HI;
        st.focused.outline_color = COL_VALENCE;
        st.focused.text_color = TEXT_HI;
        st.hovered.outline_color = BORDER_HI;
        st.hovered.text_color = TEXT_HI;
        Some(st)
    }

    fn allowed_in_windows(&self, _tab: &mut Self::Tab) -> bool {
        false
    }

    fn scroll_bars(&self, _tab: &Self::Tab) -> [bool; 2] {
        [false, false]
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
        self.render_frame(ctx);
    }
}

impl Qwen4ScopeApp {
    fn render_frame(&mut self, ctx: &egui::Context) {
        let now_s = ctx.input(|i| i.time);
        let dt = if self.last_frame_time_s > 0.0 && now_s > self.last_frame_time_s {
            ((now_s - self.last_frame_time_s) as f32).clamp(0.0, 0.05)
        } else if self.last_frame_time_s == 0.0 {
            0.016
        } else {
            0.0
        };
        self.last_frame_time_s = now_s;
        let time_s = now_s as f32;
        let pulse = ((time_s * 3.2).sin() * 0.5 + 0.5).clamp(0.0, 1.0);

        if dt > 0.0 && self.cam.auto_orbit && !self.cam.top_down {
            self.cam.yaw += dt * 0.085;
        }

        // Interactive Flight-Recorder Keyboard Transport (Space = Play/Pause, ←/→ = ±1 tok, Shift+←/→ = ±10 tok)
        if self.replay.is_active() && !ctx.wants_keyboard_input() {
            let (space_p, left_p, right_p, shift_h) = ctx.input(|i| {
                (
                    i.key_pressed(egui::Key::Space),
                    i.key_pressed(egui::Key::ArrowLeft),
                    i.key_pressed(egui::Key::ArrowRight),
                    i.modifiers.shift,
                )
            });
            if space_p {
                self.replay.playing = !self.replay.playing;
                self.replay.last_wall_s = now_s;
            }
            let step = if shift_h { 10 } else { 1 };
            if left_p {
                self.replay.step_by(-step, &self.state, &self.shadow_state);
            } else if right_p {
                self.replay.step_by(step, &self.state, &self.shadow_state);
            }
        }
        let replay_advanced = self.replay.tick(now_s, &self.state, &self.shadow_state);

        // Rebuild FrameSnapshot ONLY when ScopeState revision or lease second changes (0-alloc Arc reuse!).
        {
            let mut g = lock_state(&self.state);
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
                g.bump_rev();
            }
            let need_rebuild = self.cached_snap.is_none()
                || g.revision != self.cached_rev
                || rem != self.cached_lease_rem_s;
            if need_rebuild {
                let lease_live = g.steering.lease.active && rem > 0;
                let is_null_armed = g.steering.active && g.steering.label.to_ascii_lowercase().contains("null");
                self.cached_rev = g.revision;
                self.cached_lease_rem_s = rem;
                self.cached_snap = Some(FrameSnapshot {
                    demo_mode: g.demo_mode,
                    connected: g.upstream_connected,
                    status_msg: g.status_msg.clone(),
                    basis_loaded: g.basis_loaded,
                    n_emotions: g.n_emotions,
                    subscribers: g.subscribers,
                    total_events: g.total_events,
                    steering: g.steering.clone(),
                    lease_rem_s: rem,
                    lease_live,
                    is_null_armed,
                    steer_err: g.last_steering_err.clone(),
                    kill_pending: g.kill_pending,
                    handshake_busy: g.handshake_in_progress,
                    handshake_verbatim: g.handshake_verbatim.clone(),
                    latest: g.latest.clone(),
                    wave: g.wave.iter().cloned().collect(),
                    relief_markers: g.relief_markers.iter().cloned().collect(),
                    relief_counts: g.relief_counts,
                    current_lease_t4_revoked: g.current_lease_t4_revoked,
                    think_ignition_events: g.think_ignition_events.iter().copied().collect(),
                    last_ignition_l21_coh: g.last_ignition_l21_coh,
                    coherent_thoughts: g.coherent_thoughts.iter().cloned().collect(),
                    kiroku_booted: g.kiroku_booted,
                    kiroku_status: g.kiroku_status.clone(),
                    chat_turns: g.chat_history.len(),
                    chat_streaming: g.chat_streaming,
                    live_tokens: g.live_stream_tokens.iter().cloned().collect(),
                    chat_tokens: g.chat_tokens.clone(),
                    chat_error: g.chat_error.clone(),
                    pulse,
                    time_s,
                });
            }
        }

        let mut snap = self.cached_snap.take().unwrap();
        snap.pulse = pulse;
        snap.time_s = time_s;
        self.shadow_hover_ts_ms = None;

        // Smart repaint cadence: ~60fps when replaying, ~30fps when animating/streaming, 1 Hz when lease ticks, idle when quiet!
        if self.replay.playing || replay_advanced {
            ctx.request_repaint_after(Duration::from_millis(16));
        } else if (self.cam.auto_orbit && !self.cam.top_down)
            || snap.chat_streaming
            || snap.steering.active
            || snap.handshake_busy
            || snap.kill_pending
            || snap.demo_mode
        {
            ctx.request_repaint_after(Duration::from_millis(33));
        } else if snap.lease_live {
            ctx.request_repaint_after(Duration::from_secs(1));
        }

        if let Some(ev) = snap.latest.as_deref() {
            self.smoother.step(ev, dt);
        }
        if snap.lease_live {
            self.alpha = clamp_dose_alpha(self.alpha, snap.steering.lease.max_alpha);
            if snap.steering.lease.consecutive_blinded >= 1 {
                self.blinded_arm = false;
            }
        }
        if self.active_workspace >= self.workspaces.len() {
            self.active_workspace = 0;
        }

        let t1_cnt = snap.relief_counts[1];
        let t2_cnt = snap.relief_counts[2];
        let t3_cnt = snap.relief_counts[3];
        let t4_cnt = snap.relief_counts[4];
        let ext_cnt = self.detached_panes.len();

        // ── TOP COMMAND HEADER + MAIN APP WORKSPACE TABS + TURBULENCE & 4-TIER ANNUNCIATOR ──
        egui::TopBottomPanel::top("top_command_v12")
            .frame(
                Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, BORDER))
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::symmetric(14, 9)),
            )
            .show(ctx, |ui| {
                // Row 1: Kiroku Desktop Brand Mark + Single-Source Status Seals (Law 1: One fact, one pixel home!)
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 0.0);
                    inv_pill(ui, "Q4");
                    ui.label(RichText::new("QWEN4-SCOPE").font(display_font(19.0)).color(TEXT_HI));
                    let cursor_col = if (snap.time_s * 1.9).sin() > -0.1 { COL_VALENCE } else { tint(COL_VALENCE, 42) };
                    ui.label(RichText::new("_").font(display_font(19.0)).color(cursor_col));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 0.0);
                        // Single authoritative mode/kill seal on the right (never repeated across 3 places!)
                        if self.read_only {
                            inv_pill(ui, if self.replay.is_active() { "REPLAY" } else { "READ-ONLY" });
                        } else {
                            let can_kill = snap.steering.active || snap.lease_live || snap.kill_pending;
                            let kill_lbl = if snap.kill_pending {
                                "◆ KILL PENDING..."
                            } else if can_kill {
                                "■ KILL & REVOKE"
                            } else {
                                "■ SAFE"
                            };
                            if ui
                                .add_enabled(
                                    can_kill,
                                    tactical_btn_widget(kill_lbl, if can_kill { COL_KILL } else { TEXT_DIM }, can_kill, Some(122.0)),
                                )
                                .clicked()
                            {
                                self.disarm_and_revoke(true);
                            }
                        }
                        let win_lbl = if ext_cnt > 0 {
                            format!("⊞ WIN ({ext_cnt})")
                        } else {
                            "⊞ WIN".to_string()
                        };
                        if tactical_btn(ui, &win_lbl, COL_VALENCE, self.windows_menu_open || ext_cnt > 0, None).clicked() {
                            self.windows_menu_open = !self.windows_menu_open;
                            self.add_pane_menu_open = false; // one launcher strip at a time: two swallow a short window
                        }
                        if tactical_btn(ui, "CLEAR", TEXT_MID, false, None).clicked() {
                            {
                                let mut g = lock_state(&self.state);
                                g.clear_traces();
                            }
                            self.smoother.initialized = false;
                        }
                        // Blocked calls outrank connection state, which outranks archive state, when width runs short.
                        let (sh_st, sh_409) = {
                            let g = lock_state(&self.shadow_state);
                            (g.status.clone(), g.count_409)
                        };
                        if sh_409 > 0 {
                            hud_tag(ui, COL_KILL, &format!("409 ×{sh_409}"), true, pulse).on_hover_text("HTTP 409 conflicts recorded in the shadow log");
                        } else if sh_st == "active" {
                            hud_tag(ui, COL_SHADOW, "SHADOW LIVE", true, pulse);
                        }
                        // The REPLAY seal and the 07 transport already carry session and timecode.
                        if !(self.replay.is_active() && self.read_only) {
                            let (status_col, status_txt) = if self.replay.is_active() {
                                (COL_VALENCE, "REPLAY")
                            } else if snap.demo_mode {
                                (COL_AROUSAL, "DEMO")
                            } else if snap.connected {
                                (COL_LEASE, snap.status_msg.as_str())
                            } else {
                                (COL_KILL, snap.status_msg.as_str())
                            };
                            hud_tag(ui, status_col, status_txt, !snap.connected && !snap.demo_mode, pulse)
                                .on_hover_text(format!(
                                    "{}\nbasis_loaded: {} · {} emotions · {} SSE subscriber(s)",
                                    snap.status_msg, snap.basis_loaded, snap.n_emotions, snap.subscribers
                                ));
                        }
                        hud_tag(
                            ui,
                            if snap.kiroku_booted { COL_LEASE } else { COL_AROUSAL },
                            if snap.kiroku_booted { "KIROKU" } else { "KIROKU OFF" },
                            false,
                            pulse,
                        )
                        .on_hover_text(&snap.kiroku_status);
                    });
                });

                // Persistent top-bar safety error strip whenever a steering/kill/revoke error occurred!
                if let Some(err) = &snap.steer_err {
                    ui.add_space(5.0);
                    Frame::new()
                        .fill(tint(COL_KILL, 30))
                        .stroke(Stroke::new(1.0_f32, COL_KILL))
                        .corner_radius(CornerRadius::ZERO)
                        .inner_margin(Margin::symmetric(10, 4))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            row_rtl(ui, 22.0, |ui| {
                                if tactical_btn(ui, "DISMISS", TEXT_MID, false, None).clicked() {
                                    let mut g = lock_state(&self.state);
                                    g.last_steering_err = None;
                                    g.bump_rev();
                                }
                                if tactical_btn(ui, "↺ RETRY KILL", COL_KILL, true, None).clicked() {
                                    self.disarm_and_revoke(true);
                                }
                                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                                    ui.add(egui::Label::new(RichText::new(format!("⚠ {err}")).font(mono_font(11.2)).color(TEXT_HI)).truncate())
                                        .on_hover_text(err);
                                });
                            });
                        });
                }

                ui.add_space(7.0);

                // Row 2: Self-evident Workspace Tabs (zero redundant "WORKSPACES:" / "LABELS:" filler!)
                let mut close_ws_idx: Option<usize> = None;
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(5.0, 0.0);
                    for idx in 0..self.workspaces.len() {
                        let is_act = idx == self.active_workspace;
                        let name = self.workspaces[idx].name.clone();
                        let closeable = self.workspaces[idx].closeable;
                        if tactical_btn(ui, &name, COL_VALENCE, is_act, None).clicked() {
                            self.active_workspace = idx;
                        }
                        if closeable && tactical_btn(ui, "×", COL_KILL, false, None).clicked() {
                            close_ws_idx = Some(idx);
                        }
                    }
                    if tactical_btn(ui, "+", COL_VALENCE, false, None)
                        .on_hover_text("Create a new custom composable workspace tab.")
                        .clicked()
                    {
                        let id = self.next_workspace_id;
                        self.next_workspace_id += 1;
                        self.workspaces.push(WorkspaceTab::from_preset(
                            id,
                            format!("CUSTOM {id}"),
                            WorkspacePreset::Custom,
                            true,
                            self.read_only,
                        ));
                        self.active_workspace = self.workspaces.len() - 1;
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(5.0, 0.0);
                        if tactical_btn(ui, "↺ RESET", TEXT_MID, false, None)
                            .on_hover_text("Reset the active workspace tab back to its default layout.")
                            .clicked()
                        {
                            self.workspaces[self.active_workspace].reset_layout(self.read_only);
                        }
                        if tactical_btn(ui, "+ PANE", COL_VALENCE, self.add_pane_menu_open, None)
                            .on_hover_text("Add or focus any telemetry pane inside the active workspace.")
                            .clicked()
                        {
                            self.add_pane_menu_open = !self.add_pane_menu_open;
                            self.windows_menu_open = false;
                        }
                        ui.add_space(4.0);
                        if tactical_btn(ui, "HYP", COL_AROUSAL, self.naming_mode == NamingMode::Interpretation, None)
                            .on_hover_text("Candidate functional interpretations only.")
                            .clicked()
                        {
                            self.naming_mode = NamingMode::Interpretation;
                        }
                        if tactical_btn(ui, "MEAS", COL_INERTIA, self.naming_mode == NamingMode::Measurement, None)
                            .on_hover_text("Strict empirical measurements & coordinates only.")
                            .clicked()
                        {
                            self.naming_mode = NamingMode::Measurement;
                        }
                        if tactical_btn(ui, "DUAL", COL_VALENCE, self.naming_mode == NamingMode::Dual, None)
                            .on_hover_text("Empirical measurement + candidate interpretation side-by-side.")
                            .clicked()
                        {
                            self.naming_mode = NamingMode::Dual;
                        }
                    });
                });
                if let Some(ci) = close_ws_idx {
                    if self.workspaces.len() > 1 {
                        self.workspaces.remove(ci);
                        if ci < self.active_workspace {
                            self.active_workspace -= 1;
                        } else if self.active_workspace >= self.workspaces.len() {
                            self.active_workspace = self.workspaces.len() - 1;
                        }
                    }
                }

                // Quick "+ ADD PANE" strip for the active composable workspace
                if self.add_pane_menu_open {
                    ui.add_space(6.0);
                    Frame::new()
                        .fill(BG_WELL)
                        .stroke(Stroke::new(1.0_f32, BORDER_HI))
                        .corner_radius(CornerRadius::ZERO)
                        .inner_margin(Margin::symmetric(10, 5))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);
                                ui.label(RichText::new("ADD TO TAB").font(mono_font(10.4)).color(TEXT_DIM));
                                for pane in ScopePane::ALL {
                                    if self.read_only && pane == ScopePane::SteeringDeck {
                                        continue;
                                    }
                                    let present = self.workspaces[self.active_workspace].contains_pane(pane);
                                    let txt = if present { format!("● {}", pane.tab_title()) } else { format!("+ {}", pane.tab_title()) };
                                    if tactical_btn(ui, &txt, COL_VALENCE, present, None).clicked() {
                                        self.workspaces[self.active_workspace].focus_or_push(pane);
                                    }
                                }
                            });
                        });
                }

                // Multi-Window External OS Viewport Launcher Strip
                if self.windows_menu_open {
                    ui.add_space(6.0);
                    Frame::new()
                        .fill(BG_WELL)
                        .stroke(Stroke::new(1.0_f32, BORDER_HI))
                        .corner_radius(CornerRadius::ZERO)
                        .inner_margin(Margin::symmetric(10, 5))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);
                                ui.label(RichText::new("WINDOWS").font(mono_font(10.4)).color(TEXT_DIM));
                                for pane in ScopePane::ALL {
                                    if self.read_only && pane == ScopePane::SteeringDeck {
                                        continue;
                                    }
                                    let is_ext = self.detached_panes.contains(&pane);
                                    let txt = if is_ext {
                                        format!("↙ {}", pane.tab_title())
                                    } else {
                                        format!("↗ {}", pane.tab_title())
                                    };
                                    if tactical_btn(ui, &txt, COL_VALENCE, is_ext, None).clicked() {
                                        if is_ext {
                                            self.detached_panes.remove(&pane);
                                        } else {
                                            self.detached_panes.insert(pane);
                                        }
                                    }
                                }
                                if ext_cnt > 0 && tactical_btn(ui, "CLOSE ALL", COL_KILL, true, None).clicked() {
                                    self.detached_panes.clear();
                                }
                            });
                        });
                }

                ui.add_space(7.0);

                // Row 3: PROMINENT TURBULENCE METER + READ-ONLY 4-TIER RELIEF ANNUNCIATORS
                let full_w = ui.available_width().floor();
                let split_gap = 10.0_f32;
                let left_w = ((full_w - split_gap) * 0.42).floor();
                let right_w = (full_w - split_gap - left_w).floor();
                let bar_h = 48.0_f32;

                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::ZERO;

                    let (t_rect, _) = ui.allocate_exact_size(Vec2::new(left_w, bar_h), Sense::hover());
                    draw_prominent_turbulence_meter(
                        ui.painter_at(t_rect),
                        t_rect,
                        &self.smoother,
                        snap.latest.as_deref(),
                        snap.total_events,
                    );

                    ui.add_space(split_gap);

                    let tgap = 6.0_f32;
                    let tw = ((right_w - tgap * 3.0) / 4.0).floor();
                    let tw_last = (right_w - tgap * 3.0 - tw * 3.0).floor().max(tw);

                    relief_status_tile(
                        ui, tw, bar_h, "T1 · MARK STRAIN", "[MARK_STRAIN]: pins a strain marker",
                        &t1_cnt.to_string(), COL_AROUSAL, t1_cnt > 0, pulse,
                    );
                    ui.add_space(tgap);
                    let t2_sub = if snap.lease_live {
                        format!("α {:.2} / MAX {:.2} · {t2_cnt}", snap.steering.alpha, snap.steering.lease.max_alpha)
                    } else if t2_cnt > 0 {
                        format!("NO LEASE · {t2_cnt}")
                    } else {
                        "NO LEASE".to_string()
                    };
                    relief_status_tile(
                        ui, tw, bar_h, "T2 · STEP DOWN", "[STEP_DOWN]: 0.5× ratchet on α and its ceiling",
                        &t2_sub,
                        COL_VALENCE, t2_cnt > 0, pulse,
                    );
                    ui.add_space(tgap);
                    let loop_alarm_active = snap.steering.lease.paused
                        && snap
                            .relief_markers
                            .iter()
                            .rev()
                            .find(|m| m.tier == 3)
                            .map(|m| m.is_loop_alarm())
                            .unwrap_or(false);
                    let t3_sub = if loop_alarm_active {
                        format!("LOOP ALARM · {}:{:02}", snap.lease_rem_s / 60, snap.lease_rem_s % 60)
                    } else if snap.steering.lease.paused {
                        format!("PAUSED · {}:{:02}", snap.lease_rem_s / 60, snap.lease_rem_s % 60)
                    } else if snap.lease_live {
                        format!("TTL {}:{:02} · {t3_cnt}", snap.lease_rem_s / 60, snap.lease_rem_s % 60)
                    } else {
                        t3_cnt.to_string()
                    };
                    relief_status_tile(
                        ui, tw, bar_h,
                        if loop_alarm_active { "T3 · AUTO LOOP ALARM" } else { "T3 · PAUSE HOLD" },
                        if loop_alarm_active { "a repetition loop (two-clocks auto pause): vector zeroed, TTL keeps running" } else { "[PAUSE_HOLD]: vector zeroed, TTL keeps running" },
                        &t3_sub,
                        if loop_alarm_active { COL_TURB } else { COL_NULL },
                        snap.steering.lease.paused,
                        pulse,
                    );
                    ui.add_space(tgap);
                    let t4_latched = snap.steering.session_latched_tier4 || snap.current_lease_t4_revoked;
                    let t4_sub = if snap.steering.session_latched_tier4 {
                        format!("SESSION LATCHED ({t4_cnt})")
                    } else if snap.current_lease_t4_revoked {
                        format!("MODEL REVOKED ({t4_cnt})")
                    } else if snap.steering.steering_mutation_enabled == Some(false) {
                        "MUTATIONS LOCKED".to_string()
                    } else if snap.steering.active {
                        if snap.is_null_armed { "ARMED: NULL" } else { "ARMED: TARGET" }.to_string()
                    } else if snap.steering.lease.paused && snap.lease_live {
                        "LEASE PAUSED".to_string()
                    } else if snap.lease_live {
                        "LEASE READY".to_string()
                    } else {
                        "LOCKED (SAFE)".to_string()
                    };
                    relief_status_tile(
                        ui, tw_last, bar_h, "T4 · HARD DISARM", "[DISARM_STEERING]: hard kill and lease revoke",
                        &t4_sub, COL_KILL, t4_latched, pulse,
                    );
                });
            });

        // ── COMPACT GLOBAL REPLAY TRANSPORT STRIP (when replay is active on a non-Replay workspace!) ──
        let ws_has_replay_pane = self.workspaces[self.active_workspace].contains_pane(ScopePane::ReplayTimeline);
        if self.replay.is_active() && !ws_has_replay_pane {
            egui::TopBottomPanel::bottom("qwen4_global_replay_bar")
                .exact_height(36.0)
                .frame(
                    Frame::new()
                        .fill(BG_PANEL)
                        .stroke(Stroke::new(1.0_f32, BORDER))
                        .corner_radius(CornerRadius::ZERO)
                        .inner_margin(Margin::symmetric(10, 5)),
                )
                .show(ctx, |ui| {
                    self.render_compact_replay_strip(ui);
                });
        }

        // ── CENTRAL COMPOSABLE DOCKING CANVAS (DRAG, SPLIT, RESIZE, STACK FREELY!) ──
        let dock_style = build_cyber_dock_style(ctx);
        let ws_idx = self.active_workspace;
        let ws_id = self.workspaces[ws_idx].id;
        let mut active_dock = std::mem::replace(
            &mut self.workspaces[ws_idx].dock,
            egui_dock::DockState::new(vec![]),
        );
        let mut pending_adds: Vec<(SurfaceIndex, NodeIndex, ScopePane)> = Vec::new();

        egui::CentralPanel::default()
            .frame(Frame::new().fill(BG_VOID).corner_radius(CornerRadius::ZERO).inner_margin(Margin::ZERO))
            .show(ctx, |ui| {
                let mut viewer = ScopeTabViewer {
                    app: self,
                    snap: &snap,
                    ws_id,
                    pending_adds: &mut pending_adds,
                };
                DockArea::new(&mut active_dock)
                    .id(Id::new(("qwen4_dock_area", ws_id)))
                    .style(dock_style)
                    .show_add_buttons(true)
                    .show_add_popup(true)
                    .show_close_buttons(true)
                    .show_leaf_close_all_buttons(false)
                    .show_leaf_collapse_buttons(false)
                    .draggable_tabs(true)
                    .tab_context_menus(true)
                    .show_inside(ui, &mut viewer);
            });

        for (surface, node, pane) in pending_adds {
            if let Some(loc) = active_dock.find_tab(&pane) {
                active_dock.set_active_tab(loc);
            } else {
                active_dock.set_focused_node_and_surface((surface, node));
                active_dock.push_to_focused_leaf(pane);
            }
        }
        self.workspaces[ws_idx].dock = active_dock;

        // Render all active external native macOS windows!
        self.render_detached_viewports(ctx, &snap);

        // Return cached snapshot to avoid reallocating next frame when idle!
        self.cached_snap = Some(snap);
    }
}

fn install_cyber_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    // Exact Kiroku Desktop typography discipline: SF Mono FIRST for razor-sharp macOS tabular telemetry!
    let mono_candidates = [
        "/System/Library/Fonts/SFNSMono.ttf",
        "/Users/kirtaner/Library/Fonts/IosevkaTermNerdFont-Medium.ttf",
        "/Users/kirtaner/Library/Fonts/IosevkaTermNerdFont-Regular.ttf",
    ];
    let mut loaded_mono = false;
    for p in mono_candidates {
        if let Ok(bytes) = std::fs::read(p) {
            fonts.font_data.insert("cyber_mono".into(), Arc::new(FontData::from_owned(bytes)));
            fonts.families.entry(FontFamily::Monospace).or_default().insert(0, "cyber_mono".into());
            loaded_mono = true;
            break;
        }
    }
    // Crisp system sans for readable labels/prose (paired with SF Mono for numbers/telemetry!)
    let sans_candidates = [
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ];
    let mut loaded_sans = false;
    for p in sans_candidates {
        if let Ok(bytes) = std::fs::read(p) {
            fonts.font_data.insert("cyber_sans".into(), Arc::new(FontData::from_owned(bytes)));
            fonts.families.entry(FontFamily::Proportional).or_default().insert(0, "cyber_sans".into());
            loaded_sans = true;
            break;
        }
    }
    if !loaded_sans && loaded_mono {
        fonts.families.entry(FontFamily::Proportional).or_default().insert(0, "cyber_mono".into());
    }
    let display_candidates = [
        "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
        "/System/Library/Fonts/SFNSMono.ttf",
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
    visuals.window_fill = BG_PANEL;
    visuals.panel_fill = BG_VOID;
    visuals.extreme_bg_color = BG_WELL;
    visuals.faint_bg_color = BG_CTRL;

    visuals.window_corner_radius = CornerRadius::ZERO;
    visuals.menu_corner_radius = CornerRadius::ZERO;
    visuals.handle_shape = HandleShape::Rect { aspect_ratio: 0.5 };
    visuals.widgets.noninteractive.corner_radius = CornerRadius::ZERO;
    visuals.widgets.inactive.corner_radius = CornerRadius::ZERO;
    visuals.widgets.hovered.corner_radius = CornerRadius::ZERO;
    visuals.widgets.active.corner_radius = CornerRadius::ZERO;
    visuals.widgets.open.corner_radius = CornerRadius::ZERO;

    visuals.widgets.noninteractive.expansion = 0.0;
    visuals.widgets.inactive.expansion = 0.0;
    visuals.widgets.hovered.expansion = 0.0;
    visuals.widgets.active.expansion = 0.0;
    visuals.widgets.open.expansion = 0.0;

    visuals.widgets.noninteractive.bg_fill = BG_PANEL;
    visuals.widgets.noninteractive.weak_bg_fill = BG_CTRL;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_HI);
    visuals.widgets.inactive.bg_fill = BG_CTRL;
    visuals.widgets.inactive.weak_bg_fill = BG_CTRL;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_MID);
    visuals.widgets.hovered.bg_fill = BG_HOVER;
    visuals.widgets.hovered.weak_bg_fill = BG_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, BORDER_HI);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, TEXT_HI);
    visuals.widgets.active.bg_fill = BG_ACTIVE;
    visuals.widgets.active.weak_bg_fill = BG_ACTIVE;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, COL_VALENCE);
    visuals.widgets.open.bg_fill = BG_CTRL;
    visuals.widgets.open.weak_bg_fill = BG_CTRL;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, COL_VALENCE);
    visuals.selection.bg_fill = tint(COL_VALENCE, 42);
    visuals.selection.stroke = Stroke::new(1.0_f32, COL_VALENCE);
    visuals.window_stroke = Stroke::new(1.0_f32, BORDER_HI);
    visuals.popup_shadow = egui::Shadow::NONE;
    visuals.window_shadow = egui::Shadow::NONE;
    ctx.set_visuals(visuals);
    ctx.style_mut(|s| {
        // Slider values and drag fields are telemetry too: keep every numeral tabular.
        s.drag_value_text_style = egui::TextStyle::Monospace;
        s.text_styles.insert(egui::TextStyle::Monospace, mono_font(11.2));
        s.text_styles.insert(egui::TextStyle::Button, mono_font(11.2));
        s.spacing.button_padding = Vec2::new(6.0, 3.0);
        s.spacing.scroll.bar_width = 6.0;
        s.spacing.scroll.floating_width = 3.0;
    });
}

/// Kiroku Desktop signature: razor-sharp 10px L-bracket HUD corners (`┌ ┐ └ ┘`) with soft subtle outer bloom.
fn paint_hud_corners(p: &egui::Painter, rect: Rect, col: Color32, arm: f32) {
    let glow = Stroke::new(3.2_f32, tint(col, 36));
    let crisp = Stroke::new(1.8_f32, tint(col, 235));
    let tl = rect.left_top() + Vec2::new(0.5, 0.5);
    let tr = rect.right_top() + Vec2::new(-0.5, 0.5);
    let bl = rect.left_bottom() + Vec2::new(0.5, -0.5);
    let br = rect.right_bottom() + Vec2::new(-0.5, -0.5);
    for st in [glow, crisp] {
        p.line_segment([tl, tl + Vec2::new(arm, 0.0)], st);
        p.line_segment([tl, tl + Vec2::new(0.0, arm)], st);
        p.line_segment([tr, tr + Vec2::new(-arm, 0.0)], st);
        p.line_segment([tr, tr + Vec2::new(0.0, arm)], st);
        p.line_segment([bl, bl + Vec2::new(arm, 0.0)], st);
        p.line_segment([bl, bl + Vec2::new(0.0, -arm)], st);
        p.line_segment([br, br + Vec2::new(-arm, 0.0)], st);
        p.line_segment([br, br + Vec2::new(0.0, -arm)], st);
    }
}

/// Kiroku Desktop signature: crisp inverted high-contrast pill (`#f4f7fc` fill, `#0b0e14` text).
fn inv_pill(ui: &mut egui::Ui, text: &str) {
    let gal = ui.painter().layout_no_wrap(text.to_string(), display_font(11.0), INV_FG);
    let w = (gal.size().x + 14.0).ceil();
    let h = 22.0_f32;
    let (r, _) = ui.allocate_exact_size(Vec2::new(w, h), Sense::hover());
    let p = ui.painter_at(r);
    p.rect_filled(r, CornerRadius::ZERO, INV_BG);
    p.galley(Pos2::new(r.center().x - gal.size().x * 0.5, r.center().y - gal.size().y * 0.5), gal, INV_FG);
}

/// Kiroku Desktop signature: 45-degree diagonal-hatch tactical proportion track with crisp active fill.
fn paint_diagonal_hatch_bar(p: &egui::Painter, rect: Rect, frac: f32, fill_col: Color32) {
    let cp = p.with_clip_rect(rect);
    cp.rect_filled(rect, CornerRadius::ZERO, BG_VOID);
    // Subtle 45° tactical diagonal hatching across the empty track
    let hatch_col = tint(TEXT_HI, 28);
    let step = 7.0_f32;
    let h = rect.height();
    let mut x = rect.left() - h;
    while x < rect.right() + h {
        cp.line_segment(
            [Pos2::new(x, rect.bottom()), Pos2::new(x + h, rect.top())],
            Stroke::new(1.2_f32, hatch_col),
        );
        x += step;
    }
    let f = frac.clamp(0.0, 1.0);
    if f > 0.002 {
        let fw = (rect.width() - 2.0) * f;
        let fr = Rect::from_min_size(Pos2::new(rect.left() + 1.0, rect.top() + 1.0), Vec2::new(fw.max(2.0), (h - 2.0).max(2.0)));
        cp.rect_filled(fr, CornerRadius::ZERO, fill_col);
        // Subtle crisp bright leading edge tick
        cp.line_segment(
            [Pos2::new(fr.right(), fr.top()), Pos2::new(fr.right(), fr.bottom())],
            Stroke::new(1.5_f32, TEXT_HI),
        );
    }
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER_HI), StrokeKind::Inside);
}

fn exact_cyber_panel(ui: &mut egui::Ui, size: Vec2, accent: Color32, add_contents: impl FnOnce(&mut egui::Ui)) {
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::ZERO, BG_PANEL);
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);
    paint_hud_corners(p, rect, accent, 10.0);

    let inner = rect.shrink(11.0);
    let mut child = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(inner)
            .layout(egui::Layout::top_down(egui::Align::Min)),
    );
    child.set_clip_rect(inner);
    add_contents(&mut child);
}

fn tactical_btn_widget<'a>(label: &'a str, accent: Color32, active: bool, min_w: Option<f32>) -> egui::Button<'a> {
    // Kiroku Desktop monochrome-first discipline: calm gunmetal when idle; surgical accent pop ONLY when active!
    let fill = if active {
        tint(accent, 36)
    } else {
        BG_CTRL
    };
    let border = if active { accent } else { BORDER };
    let text_col = if active { TEXT_HI } else { TEXT_MID };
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
    let resp = ui.add(tactical_btn_widget(label, accent, active, min_w));
    // Crisp zero-expansion hover/press visual feedback (gunmetal lift -> accent border, zero layout shift!)
    if resp.is_pointer_button_down_on() {
        ui.painter().rect_filled(
            resp.rect,
            CornerRadius::ZERO,
            tint(accent, 44),
        );
        ui.painter().rect_stroke(resp.rect, CornerRadius::ZERO, Stroke::new(1.2_f32, TEXT_HI), StrokeKind::Inside);
    } else if resp.hovered() {
        ui.painter().rect_filled(
            resp.rect,
            CornerRadius::ZERO,
            tint(accent, 18),
        );
        ui.painter().rect_stroke(resp.rect, CornerRadius::ZERO, Stroke::new(1.0_f32, if active { TEXT_HI } else { accent }), StrokeKind::Inside);
    }
    resp
}

fn channel_toggle(ui: &mut egui::Ui, on: &mut bool, label: &str, col: Color32) {
    if tactical_btn(ui, label, col, *on, None).clicked() {
        *on = !*on;
    }
}

/// One colour per shadow record kind, shared by the 06 feeds, the 06 filter tabs and the 07 shadow lane.
fn shadow_accent(entry: &ShadowEntry) -> Color32 {
    if entry.is_409 || entry.is_alarm || entry.status_ok == Some(false) {
        COL_KILL
    } else {
        match entry.kind {
            ShadowEventKind::ShellTool => COL_LEASE,
            ShadowEventKind::HttpWire => COL_VALENCE,
            ShadowEventKind::SteeringAudit => COL_CONSENT,
        }
    }
}

fn hud_tag(ui: &mut egui::Ui, col: Color32, text: &str, pulsing: bool, pulse: f32) -> egui::Response {
    // Kiroku Desktop restrained telemetry pill: monochrome gunmetal frame + crisp 6px semantic square indicator
    let mut job = LayoutJob::single_section(text.to_string(), TextFormat { font_id: mono_font(10.8), color: TEXT_HI, ..Default::default() });
    let room = if ui.layout().main_wrap { ui.max_rect().width() } else { ui.available_width() };
    job.wrap = egui::text::TextWrapping::truncate_at_width((room - 26.0).max(24.0));
    let gal = ui.fonts(|f| f.layout_job(job));
    let w = (gal.size().x + 26.0).ceil();
    let h = 20.0_f32; // matches tactical_btn, so mixed rows share one baseline
    let (r, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::hover());
    let p = ui.painter_at(r);
    p.rect_filled(r, CornerRadius::ZERO, BG_CTRL);
    p.rect_stroke(r, CornerRadius::ZERO, Stroke::new(1.0_f32, if pulsing { tint(col, 170) } else { BORDER }), StrokeKind::Inside);
    let a = if pulsing { (145.0 + pulse * 110.0) as u8 } else { 235 };
    let sq_c = Pos2::new(r.left() + 10.0, r.center().y);
    if pulsing {
        p.rect_filled(
            Rect::from_center_size(sq_c, Vec2::splat(10.0)),
            CornerRadius::ZERO,
            tint(col, (42.0 + pulse * 36.0) as u8),
        );
    }
    p.rect_filled(
        Rect::from_center_size(sq_c, Vec2::splat(6.0)),
        CornerRadius::ZERO,
        tint(col, a),
    );
    p.galley(Pos2::new(r.left() + 19.0, r.center().y - gal.size().y * 0.5), gal, TEXT_HI);
    resp
}

fn draw_prominent_turbulence_meter(
    p: egui::Painter,
    rect: Rect,
    smoother: &VisualSmoother,
    latest: Option<&TelemetryEvent>,
    total_events: u64,
) {
    // Kiroku Desktop focal KPI hero: lifted gunmetal well + crisp L-bracket HUD corners + 45° diagonal-hatch bar!
    p.rect_filled(rect, CornerRadius::ZERO, BG_WELL);
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);

    let turb = smoother.turb;
    let (status_lbl, status_col) = if turb > 1.5 {
        ("CRITICAL", COL_KILL)
    } else if turb > 0.95 {
        ("HIGH", COL_TURB)
    } else if turb > 0.45 {
        ("ELEVATED", COL_AROUSAL)
    } else {
        ("STABLE", COL_LEASE)
    };

    paint_hud_corners(&p, rect, status_col, 8.0);

    let top_emo = latest
        .and_then(|e| e.state.top5_l27.first())
        .map(|e| e.emotion.to_ascii_uppercase())
        .unwrap_or_else(|| "STANDBY".into());
    let tps = latest.map(|e| e.tok_per_s).unwrap_or(0.0);

    let sq_r = Rect::from_min_size(Pos2::new(rect.left() + 12.0, rect.top() + 10.0), Vec2::splat(7.0));
    p.rect_filled(sq_r, CornerRadius::ZERO, status_col);
    text_pair(
        &p,
        rect.left() + 25.0,
        rect.right() - 12.0,
        rect.top() + 6.0,
        &format!("TURBULENCE  {turb:.2}  {status_lbl}"),
        display_font(15.0),
        TEXT_HI,
        &format!("L27 {top_emo} · {tps:.0} t/s · #{total_events}"),
        mono_font(10.8),
        TEXT_MID,
    );

    let bar_r = Rect::from_min_max(
        Pos2::new(rect.left() + 12.0, rect.top() + 28.0),
        Pos2::new(rect.right() - 12.0, rect.bottom() - 8.0),
    );
    paint_diagonal_hatch_bar(&p, bar_r, (turb / 2.2).clamp(0.0, 1.0), status_col);
}

/// Kiroku Desktop `.kpi-cell` discipline: calm monochrome gunmetal when standby; 2px top-edge semantic glow ONLY when lit!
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
        tint(accent, 26)
    } else if resp.hovered() {
        BG_CTRL
    } else {
        BG_WELL
    };
    let border = if lit { accent } else if resp.hovered() { BORDER_HI } else { BORDER };

    p.rect_filled(rect, CornerRadius::ZERO, bg);
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, border), StrokeKind::Inside);

    if lit || resp.hovered() {
        p.rect_filled(
            Rect::from_min_max(rect.left_top(), Pos2::new(rect.right(), rect.top() + 2.0)),
            CornerRadius::ZERO,
            accent,
        );
    }

    let sq_a = if lit { (165.0 + pulse * 90.0) as u8 } else { 185 };
    p.rect_filled(
        Rect::from_min_size(Pos2::new(rect.left() + 10.0, rect.top() + 9.0), Vec2::splat(6.0)),
        CornerRadius::ZERO,
        tint(accent, sq_a),
    );

    text_fit(
        &p,
        Pos2::new(rect.left() + 21.0, rect.top() + 6.0),
        Align2::LEFT_TOP,
        title,
        mono_font(10.2),
        if lit { TEXT_HI } else { TEXT_DIM },
        w - 27.0,
    );
    text_fit(
        &p,
        Pos2::new(rect.left() + 10.0, rect.bottom() - 7.0),
        Align2::LEFT_BOTTOM,
        sub,
        display_font(14.0),
        if lit { accent } else { TEXT_HI },
        w - 18.0,
    );

    resp.on_hover_text(format!("Read-only annunciator. Lights on {tok}."));
}

fn token_heat_bg(tok: &StreamedToken, mode: ChatColorMode, demo_mode: bool) -> Color32 {
    match mode {
        ChatColorMode::Confidence => {
            let p = tok.prob.unwrap_or(0.95);
            if p > 0.85 {
                Color32::TRANSPARENT
            } else if p > 0.45 {
                tint(COL_AROUSAL, 52)
            } else {
                tint(COL_KILL, 92)
            }
        }
        ChatColorMode::Valence => {
            let v = tok.v_27.unwrap_or(0.0);
            let th = if demo_mode { 0.06 } else { 0.022 };
            let gain = if demo_mode { 135.0 } else { 520.0 };
            // Five discrete steps: neighbouring tokens of similar valence merge into one calm band.
            let a = 32 + 18 * (((v.abs() - th) * gain) / 18.0).clamp(0.0, 4.0) as u8;
            if v > th {
                tint(COL_VALENCE, a)
            } else if v < -th {
                tint(COL_TURB, a)
            } else {
                Color32::TRANSPARENT
            }
        }
        ChatColorMode::Turbulence => {
            let t = tok.turb.unwrap_or(0.0);
            let (hi, mid) = if demo_mode { (1.1, 0.55) } else { (0.65, 0.28) };
            if t > hi {
                tint(COL_KILL, 92)
            } else if t > mid {
                tint(COL_TURB, 60)
            } else {
                Color32::TRANSPARENT
            }
        }
    }
}

/// Builds a single unified monospace LayoutJob for `05A · LIVE STREAM` with exact line alignment,
/// uniform 19px line height, clean turn dividers, zero colored slivers on newlines, and per-token char spans.
fn build_live_stream_layout_job(
    tokens: &[StreamedToken],
    wrap_w: f32,
) -> (LayoutJob, Vec<(usize, usize, usize)>) {
    const LINE_H: f32 = 19.0;
    let mut job = LayoutJob::default();
    job.wrap.max_width = wrap_w.max(60.0);
    job.wrap.break_anywhere = false;

    let mut spans: Vec<(usize, usize, usize)> = Vec::with_capacity(tokens.len());
    let mut char_cursor: usize = 0;
    let mut seen_visible = false;
    let mut trailing_newlines: usize = 0;
    let mut prev_n_gen: u64 = 0;

    let nl_fmt = TextFormat {
        font_id: mono_font(13.0),
        color: TEXT_HI,
        background: Color32::TRANSPARENT,
        line_height: Some(LINE_H),
        valign: egui::Align::Center,
        ..Default::default()
    };
    let div_fmt = TextFormat {
        font_id: mono_font(10.5),
        color: TEXT_DIM,
        background: Color32::TRANSPARENT,
        line_height: Some(LINE_H),
        valign: egui::Align::Center,
        ..Default::default()
    };

    for (idx, tok) in tokens.iter().enumerate() {
        // Insert a clean horizontal divider when a new generation turn starts (`n_gen == 1`) after prior output
        if seen_visible && tok.n_gen == 1 && prev_n_gen > 1 {
            let prefix = if trailing_newlines == 0 { "\n" } else { "" };
            let div = format!("{prefix}──────────────────── NEW TURN ────────────────────\n");
            let div_chars = div.chars().count();
            job.append(&div, 0.0, div_fmt.clone());
            char_cursor += div_chars;
            trailing_newlines = 1;
        }
        if tok.n_gen > 0 {
            prev_n_gen = tok.n_gen;
        }

        let norm = tok.text.replace("\r\n", "\n").replace('\r', "\n").replace('\t', "  ");
        let text_col = if tok.in_think {
            COL_THINK_TEXT
        } else {
            TEXT_HI
        };
        let tok_fmt = TextFormat {
            font_id: mono_font(13.0),
            color: text_col,
            background: Color32::TRANSPARENT, // heat is painted separately by `paint_token_heat`
            line_height: Some(LINE_H),
            valign: egui::Align::Center,
            ..Default::default()
        };

        let mut parts = norm.split('\n').peekable();
        while let Some(seg) = parts.next() {
            let has_nl_after = parts.peek().is_some();

            if !seg.is_empty() {
                // Skip leading blank lines, but keep normal spaces once text has begun
                if !seen_visible && seg.trim().is_empty() {
                    if has_nl_after {
                        continue;
                    }
                } else {
                    let clean_seg = if !seen_visible {
                        seg.trim_start_matches(' ')
                    } else {
                        seg
                    };
                    if !clean_seg.is_empty() {
                        seen_visible = true;
                        trailing_newlines = 0;
                        let n_chars = clean_seg.chars().count();
                        let start = char_cursor;
                        job.append(clean_seg, 0.0, tok_fmt.clone());
                        char_cursor += n_chars;
                        spans.push((start, char_cursor, idx));
                    }
                }
            }

            if has_nl_after && seen_visible && trailing_newlines < 2 {
                job.append("\n", 0.0, nl_fmt.clone());
                char_cursor += 1;
                trailing_newlines += 1;
            }
        }
    }

    (job, spans)
}

/// Paints per-token heat behind the stream galley as merged same-colour runs with a 1px gutter between lines.
/// (`TextFormat::background` bleeds 1px past every run, which double-blends into bright seams at token joints.)
fn paint_token_heat(p: &egui::Painter, origin: Pos2, galley: &egui::Galley, spans: &[(usize, usize, usize)], heat: impl Fn(usize) -> Color32) {
    let (mut ci, mut si) = (0usize, 0usize);
    for row in &galley.rows {
        let mut run: Option<(Color32, f32, f32)> = None;
        let flush = |run: Option<(Color32, f32, f32)>| {
            if let Some((c, x0, x1)) = run.filter(|r| r.0 != Color32::TRANSPARENT) {
                let band = Rect::from_min_max(Pos2::new(x0, row.rect.top() + 1.0), Pos2::new(x1, row.rect.bottom() - 1.0));
                p.rect_filled(band.translate(origin.to_vec2()), CornerRadius::ZERO, c);
            }
        };
        for g in &row.glyphs {
            while si < spans.len() && spans[si].1 <= ci {
                si += 1;
            }
            let col = spans.get(si).filter(|s| ci >= s.0).map(|s| heat(s.2)).unwrap_or(Color32::TRANSPARENT);
            let (x0, x1) = (g.pos.x, g.pos.x + g.advance_width);
            run = match run {
                Some((c, start, _)) if c == col => Some((c, start, x1)),
                prev => {
                    flush(prev);
                    Some((col, x0, x1))
                }
            };
            ci += 1;
        }
        flush(run);
        ci += row.ends_with_newline as usize;
    }
}

fn lookup_token_span(spans: &[(usize, usize, usize)], char_idx: usize) -> Option<(usize, usize, usize)> {
    let pos = spans.partition_point(|&(_, end, _)| end <= char_idx);
    if let Some(&(s, e, idx)) = spans.get(pos) {
        if char_idx >= s && char_idx < e {
            return Some((s, e, idx));
        }
    }
    if pos > 0 {
        let &(s, e, idx) = &spans[pos - 1];
        if char_idx == e {
            return Some((s, e, idx));
        }
    }
    None
}

fn draw_lease_banner(ui: &mut egui::Ui, steering: &SteeringState, lease_live: bool, lease_rem_s: i64, busy: bool) {
    let scope_tag = if steering.lease.tool_scope.is_empty() {
        "read_only"
    } else {
        steering.lease.tool_scope.as_str()
    };
    let (accent, headline) = if busy {
        (COL_VALENCE, "◆ ASKING QWEN4-CYBER FOR LIVE CONSENT (UNSTEERED)...".to_string())
    } else if steering.active {
        let is_null = steering.label.to_ascii_lowercase().contains("null");
        let c = if is_null { COL_NULL } else { COL_VALENCE };
        (
            c,
            format!(
                "▸ ARMED: {} (α={:.2}×)  |  SCOPE: {}  |  {}  |  TTL {}:{:02}",
                steering.label,
                steering.alpha,
                scope_tag,
                if steering.single_turn { "1-TURN" } else { "MULTI-TURN" },
                lease_rem_s / 60, lease_rem_s % 60
            ),
        )
    } else if lease_live && steering.lease.paused {
        (
            COL_NULL,
            format!("◆ PAUSED [PAUSE_HOLD]  |  SCOPE: {scope_tag}  |  VECTOR ZEROED  |  TTL {}:{:02} TICKING", lease_rem_s / 60, lease_rem_s % 60),
        )
    } else if lease_live {
        let sha = if steering.lease.receipt_sha256.len() >= 10 { &steering.lease.receipt_sha256[..10] } else { "--" };
        (
            COL_LEASE,
            format!(
                "◆ LEASE ACTIVE ({} · SHA:{sha})  |  SCOPE: {scope_tag}  |  {}:{:02} LEFT  |  MAX α={:.2}×",
                steering.lease.source.to_ascii_uppercase(), lease_rem_s / 60, lease_rem_s % 60, steering.lease.max_alpha
            ),
        )
    } else {
        (COL_KILL, "■ LOCKED — NO ACTIVE SERVER CONSENT LEASE".to_string())
    };

    let resp = Frame::new()
        .fill(tint(accent, 22))
        .stroke(Stroke::new(1.0_f32, tint(accent, 165)))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::symmetric(9, 7))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.add(egui::Label::new(RichText::new(headline).font(mono_font(11.6)).color(accent)).wrap());
        });

    if lease_live && steering.lease.total_seconds > 0 {
        let frac = (lease_rem_s as f32 / steering.lease.total_seconds as f32).clamp(0.0, 1.0);
        let r = resp.response.rect;
        ui.painter().rect_filled(
            Rect::from_min_max(
                Pos2::new(r.left() + 1.0, r.bottom() - 3.5),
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
    if let Some(&last) = pts.last() {
        out.push(last);
    }
    out
}

/// Interactive 3D Holographic Emotion Manifold with High-Legibility Pill Labels & Dark Cardinal Beacons.
#[allow(clippy::too_many_arguments)]
fn draw_3d_emotion_manifold(
    ui: &mut egui::Ui,
    atlas: &AtlasData,
    trail: &[Arc<TelemetryEvent>],
    smoother: &VisualSmoother,
    latest: Option<&TelemetryEvent>,
    steering: &SteeringState,
    cam: &mut Camera3D,
    label_anim: &mut ManifoldLabelAnimator,
    show_l10: bool,
    pulse: f32,
    time_s: f32,
    size: Vec2,
) {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::drag());
    let p = ui.painter_at(rect);

    let mut manual_cam_delta = 0.0_f32;
    if resp.dragged() {
        let delta = resp.drag_delta();
        cam.auto_orbit = false;
        cam.top_down = false;
        cam.yaw += delta.x * 0.008;
        cam.pitch = (cam.pitch + delta.y * 0.006).clamp(0.14, 1.46);
        manual_cam_delta += (delta.x.abs() * 0.008) + (delta.y.abs() * 0.006);
    }
    if resp.hovered() {
        let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll_y.abs() > 0.1 {
            let dz = scroll_y * 0.0018;
            cam.zoom = (cam.zoom + dz).clamp(0.70, 1.85);
            manual_cam_delta += dz.abs();
        }
    }

    // High-precision f64 frame delta — completely immune to 120Hz cursor-move bursts & 2-pass egui layouts!
    let now_s: f64 = ui.input(|i| i.time);
    let step_dt: f32 = if label_anim.last_time_s == 0.0 {
        label_anim.last_time_s = now_s;
        0.016
    } else if now_s > label_anim.last_time_s {
        let raw_d = (now_s - label_anim.last_time_s) as f32;
        label_anim.last_time_s = now_s;
        raw_d.clamp(0.0, 0.05)
    } else {
        0.0
    };

    p.rect_filled(rect, CornerRadius::ZERO, BG_WELL);
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);
    paint_hud_corners(&p, rect, COL_VALENCE, 10.0);

    let yaw = if cam.top_down { 0.0 } else { cam.yaw };
    let pitch = if cam.top_down { 1.54 } else { cam.pitch };
    let cam_dist = 3.25 / cam.zoom;
    let focal = rect.width().min(rect.height() * 1.48) * 1.24;
    let center = Pos2::new(rect.center().x, rect.center().y + rect.height() * if cam.top_down { 0.0 } else { 0.10 });

    let proj = |v: Vec3| project_3d(v, yaw, pitch, cam_dist, focal, center);

    let empirical_extent = atlas.max_abs_v.max(atlas.max_abs_a).clamp(0.14, 0.36);
    let to_world_xz = |val: f32, aro: f32| -> (f32, f32) {
        let nx = (val / empirical_extent).clamp(-1.35, 1.35) * 1.05;
        let nz = (aro / empirical_extent).clamp(-1.35, 1.35) * 1.05;
        (nx, nz)
    };

    // Motion attenuation ONLY responds to real drag/zoom or rapid comet sprints (NEVER passive mouse hover!)
    if step_dt > 0.0005 {
        let head_speed = label_anim
            .prev_head
            .map(|(pv, pa)| ((smoother.v27 - pv).powi(2) + (smoother.a27 - pa).powi(2)).sqrt() / step_dt.max(0.008))
            .unwrap_or(0.0);
        label_anim.prev_head = Some((smoother.v27, smoother.a27));

        let drag_speed = manual_cam_delta / step_dt.max(0.008);
        let drag_excess = (drag_speed - 0.35).max(0.0);
        let head_excess = (head_speed - 0.35).max(0.0);
        let motion_load = (head_excess * 1.10 + drag_excess * 0.90).clamp(0.0, 1.0);
        let target_calm = 1.0 - motion_load * 0.72;
        let k_m = if target_calm < label_anim.motion_calm {
            1.0 - (-7.5 * step_dt).exp()
        } else {
            1.0 - (-2.6 * step_dt).exp()
        };
        if label_anim.motion_calm <= 0.001 {
            label_anim.motion_calm = 1.0;
        }
        label_anim.motion_calm += (target_calm - label_anim.motion_calm) * k_m;
    }
    let motion_calm = label_anim.motion_calm.clamp(0.28, 1.0);

    // 1. 3D Holographic Floor Deck
    let grid_half = 1.25_f32;
    let steps = 10i32;
    for i in -steps..=steps {
        let t = (i as f32 / steps as f32) * grid_half;
        let is_axis = i == 0;
        let is_major = i % 5 == 0;
        let col = if is_axis {
            BORDER_HI
        } else if is_major {
            BORDER
        } else {
            GRID_DIM
        };
        let sw = if is_axis { 1.25_f32 } else { 0.7_f32 };
        if let (Some((a, _, _)), Some((b, _, _))) = (proj(Vec3::new(t, 0.0, -grid_half)), proj(Vec3::new(t, 0.0, grid_half))) {
            p.line_segment([a, b], Stroke::new(sw, col));
        }
        if let (Some((a, _, _)), Some((b, _, _))) = (proj(Vec3::new(-grid_half, 0.0, t)), proj(Vec3::new(grid_half, 0.0, t))) {
            p.line_segment([a, b], Stroke::new(sw, col));
        }
    }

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
                Stroke::new(0.85_f32, tint(COL_VALENCE, if r > 1.1 { 64 } else { 32 })),
            ));
        }
    }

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

    let k_elev_up = if step_dt > 0.0 { 1.0 - (-8.5 * step_dt).exp() } else { 0.0 };
    let k_elev_dn = if step_dt > 0.0 { 1.0 - (-3.6 * step_dt).exp() } else { 0.0 };

    let mut nodes: Vec<EmoNode<'_>> = Vec::with_capacity(atlas.l27_coords.len());
    for emo in &atlas.l27_coords {
        let (ex, ez) = to_world_xz(emo.proj_v_val, emo.proj_a_val);
        let rank = active_rank.get(emo.emotion.as_str()).copied();
        let is_steered = steering.active && !is_null && steered_key == Some(emo.emotion.as_str());
        let dist_va = ((ex - hx).powi(2) + (ez - hz).powi(2)).sqrt();
        let proximity = (1.0 - dist_va / 0.85).clamp(0.0, 1.0);

        let target_elev = if let Some((r, sc)) = rank {
            (0.20 + sc * 0.48 + (4 - r.min(4)) as f32 * 0.05).clamp(0.18, 0.76)
        } else if is_steered {
            0.55
        } else {
            proximity.powf(2.2) * 0.22
        };

        // Smoothly damp 3D stem height so active emotions rise & sink gracefully instead of violently popping!
        let st = label_anim.states.entry(emo.emotion.clone()).or_default();
        if step_dt > 0.0 {
            let ke = if target_elev > st.elev { k_elev_up } else { k_elev_dn };
            st.elev += (target_elev - st.elev) * ke;
        }
        let elev = st.elev;

        let Some((floor_2d, _, _)) = proj(Vec3::new(ex, 0.0, ez)) else { continue };
        let Some((top_2d, depth, _)) = proj(Vec3::new(ex, elev, ez)) else { continue };
        nodes.push(EmoNode { emo, floor_2d, top_2d, depth, elev, rank, is_steered, proximity });
    }
    nodes.sort_by(|a, b| b.depth.partial_cmp(&a.depth).unwrap_or(std::cmp::Ordering::Equal));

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
                Stroke::new(1.3_f32, tint(trail_col, 72)),
            ));
        }
    }

    let head_2d_opt = proj(head_3d).map(|x| x.0);
    let hover_pos = resp.hover_pos();
    let mut hovered_emo: Option<(&AtlasVaCoord, Pos2, f32)> = None;

    let mut occupied: Vec<Rect> = Vec::with_capacity(64);
    if let Some(h2) = head_2d_opt {
        occupied.push(Rect::from_center_size(h2, Vec2::splat(28.0)));
    }

    // Reserve Cardinal Axis Beacon pills FIRST so no emotion label collides with them!
    for (pt, lbl, col) in [
        (Vec3::new(grid_half + 0.14, 0.05, 0.0), "+V PLEASANT", COL_VALENCE),
        (Vec3::new(-grid_half - 0.14, 0.05, 0.0), "-V UNPLEASANT", COL_TURB),
        (Vec3::new(0.0, 0.05, grid_half + 0.14), "+A INTENSE", COL_AROUSAL),
        (Vec3::new(0.0, 0.05, -grid_half - 0.14), "-A CALM", TEXT_MID),
    ] {
        if let Some((sp, _, _)) = proj(pt) {
            let bw = (lbl.len() as f32 * 7.2 + 12.0).max(74.0);
            let bh = 18.0_f32;
            let cx = sp.x.clamp(rect.left() + bw * 0.5 + 8.0, rect.right() - bw * 0.5 - 8.0);
            let cy = sp.y.clamp(rect.top() + bh * 0.5 + 8.0, rect.bottom() - bh * 0.5 - 8.0);
            let br = Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(bw, bh));
            p.rect_filled(br, CornerRadius::ZERO, tint(BG_WELL, 225));
            p.text(br.center(), Align2::CENTER_CENTER, lbl, mono_font(10.8), col);
            occupied.push(br.expand(4.0));
        }
    }

    for n in &nodes {
        let depth_fade = (1.15 - (n.depth - 1.6) * 0.20).clamp(0.42, 1.0);
        if let Some((rank, _)) = n.rank {
            let col = if rank == 0 { COL_VALENCE } else { TEXT_MID };
            p.line_segment(
                [n.floor_2d, n.top_2d],
                Stroke::new(1.5_f32, tint(col, 165)),
            );
            p.rect_filled(Rect::from_center_size(n.floor_2d, Vec2::splat(4.0)), CornerRadius::ZERO, tint(col, 135));

            if let Some(h2) = head_2d_opt {
                p.line_segment(
                    [h2, n.top_2d],
                    Stroke::new(if rank == 0 { 1.5_f32 } else { 0.9_f32 }, tint(col, if rank == 0 { 155 } else { 72 })),
                );
            }

            let d = if rank == 0 { 7.0 + pulse * 1.8 } else { 5.4 };
            let diamond = vec![
                Pos2::new(n.top_2d.x, n.top_2d.y - d),
                Pos2::new(n.top_2d.x + d * 0.85, n.top_2d.y),
                Pos2::new(n.top_2d.x, n.top_2d.y + d),
                Pos2::new(n.top_2d.x - d * 0.85, n.top_2d.y),
            ];
            p.add(Shape::convex_polygon(diamond, col, Stroke::new(1.0_f32, TEXT_HI)));
            // Fixed footprint: a pulsing one evicts the marker's own label on every beat.
            occupied.push(Rect::from_center_size(n.top_2d, Vec2::splat(18.0)));
        } else if n.is_steered {
            p.line_segment([n.floor_2d, n.top_2d], Stroke::new(4.8_f32, tint(COL_VALENCE, 70)));
            p.line_segment([n.floor_2d, n.top_2d], Stroke::new(2.0_f32, COL_VALENCE));
            p.rect_stroke(Rect::from_center_size(n.top_2d, Vec2::splat(15.0 + pulse * 3.0)), CornerRadius::ZERO, Stroke::new(1.6_f32, COL_VALENCE), StrokeKind::Inside);
            occupied.push(Rect::from_center_size(n.top_2d, Vec2::splat(22.0)));
        } else {
            let base_col = if n.emo.proj_v_val >= 0.0 && n.emo.proj_a_val >= 0.0 {
                COL_ENTROPY
            } else if n.emo.proj_v_val >= 0.0 {
                COL_VALENCE
            } else if n.emo.proj_a_val >= 0.0 {
                COL_TURB
            } else {
                COL_L10
            };
            let alpha = ((64.0 + n.proximity * 150.0) * depth_fade).clamp(36.0, 230.0) as u8;
            let c = tint(base_col, alpha);
            if n.elev > 0.03 {
                p.line_segment(
                    [n.floor_2d, n.top_2d],
                    Stroke::new(0.85_f32, tint(base_col, alpha / 2)),
                );
            }
            let sz = (2.8 + n.proximity * 2.5) * depth_fade;
            p.rect_filled(Rect::from_center_size(n.top_2d, Vec2::splat(sz)), CornerRadius::ZERO, c);
        }

        if let Some(hp) = hover_pos {
            let d = hp.distance(n.top_2d);
            if d < 16.0 && hovered_emo.map(|x| d < x.2).unwrap_or(true) {
                hovered_emo = Some((n.emo, n.top_2d, d));
            }
        }
    }

    // 4. 3D Volumetric Comet Trail + Floor Drop Hairlines + L10->L27 Arc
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
                            Stroke::new(0.65_f32, tint(trail_col, 42)),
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
                    Stroke::new(2.2 + f * 5.2, tint(trail_col, (f * 38.0) as u8)),
                );
                p.line_segment(
                    [smooth[i - 1], smooth[i]],
                    Stroke::new(0.9 + f * 2.2, tint(trail_col, (f.powf(1.25) * 250.0) as u8)),
                );
            }
        }

        if show_l10 && smoother.initialized {
            let (lx, lz) = to_world_xz(smoother.v10, smoother.a10);
            if let (Some((l2, _, _)), Some(h2)) = (proj(Vec3::new(lx, hy * 0.55, lz)), head_2d_opt) {
                p.add(Shape::dashed_line(&[l2, h2], Stroke::new(1.4_f32, COL_L10), 4.0, 3.0));
                p.rect_stroke(Rect::from_center_size(l2, Vec2::splat(9.0)), CornerRadius::ZERO, Stroke::new(1.5_f32, COL_L10), StrokeKind::Inside);
                occupied.push(Rect::from_center_size(l2, Vec2::splat(16.0)));
                let lr = Rect::from_min_size(Pos2::new(l2.x + 9.0, l2.y - 7.5), Vec2::new(30.0, 15.0));
                if !occupied.iter().any(|b| b.intersects(lr)) {
                    p.rect_filled(lr, CornerRadius::ZERO, tint(BG_VOID, 210));
                    p.text(lr.center(), Align2::CENTER_CENTER, "L10", mono_font(10.5), COL_L10);
                    occupied.push(lr);
                }
            }
        }

        if let (Some(h2), Some((hf, _, _))) = (head_2d_opt, proj(head_floor_3d)) {
            let halo = if smoother.turb > 1.15 { COL_TURB } else { trail_col };
            p.line_segment([hf, h2], Stroke::new(1.6_f32, tint(halo, 150)));
            p.rect_stroke(Rect::from_center_size(hf, Vec2::splat(8.5)), CornerRadius::ZERO, Stroke::new(1.1_f32, halo), StrokeKind::Inside);
            p.rect_filled(Rect::from_center_size(h2, Vec2::splat(22.0)), CornerRadius::ZERO, tint(halo, 36));
            p.rect_stroke(Rect::from_center_size(h2, Vec2::splat(15.0 + pulse * 4.0)), CornerRadius::ZERO, Stroke::new(1.6_f32, halo), StrokeKind::Inside);
            p.rect_filled(Rect::from_center_size(h2, Vec2::splat(7.0)), CornerRadius::ZERO, TEXT_HI);
        }
    }

    // 5. Smooth Alpha-Fading Zero-Flicker Label Engine (sticky side hysteresis + motion attenuation!)
    let curated_landmarks = [
        "calm", "grateful", "blissful", "playful", "serene", "curious", "focused", "confident",
        "proud", "hopeful", "amused", "vigilant", "frustrated", "desperate", "furious", "anxious",
        "sluggish", "melancholy", "determined", "relieved", "awed", "tense", "nostalgic", "alert",
    ];
    let safe_bounds = Rect::from_min_max(
        Pos2::new(rect.left() + 10.0, rect.top() + 10.0),
        Pos2::new(rect.right() - 10.0, rect.bottom() - 10.0),
    );

    // Collect desired label placements in strict priority order: #1..#5 active -> steered target -> landmarks
    struct DesiredLabel {
        key: String,
        pos: Pos2,
        text: String,
        col: Color32,
        hi_border: bool,
        is_landmark: bool,
        target_alpha: f32,
    }
    let mut desired: Vec<DesiredLabel> = Vec::with_capacity(32);

    let mut ranked_nodes: Vec<&EmoNode<'_>> = nodes.iter().filter(|n| n.rank.is_some()).collect();
    ranked_nodes.sort_by_key(|n| n.rank.map(|(r, _)| r).unwrap_or(99));
    for n in ranked_nodes {
        if let Some((rank, _)) = n.rank {
            let col = if rank == 0 { COL_VALENCE } else { TEXT_MID };
            // Primary #1 emotion stays crisp during rapid motion; ranks #2..#5 soften gracefully!
            let ta = match rank {
                0 => 1.0,
                1 => 0.72 + 0.28 * motion_calm,
                _ => 0.42 + 0.58 * motion_calm,
            };
            desired.push(DesiredLabel {
                key: n.emo.emotion.clone(),
                pos: n.top_2d,
                text: n.emo.emotion.to_ascii_uppercase(),
                col,
                hi_border: true,
                is_landmark: false,
                target_alpha: ta,
            });
        }
    }
    for n in &nodes {
        if n.rank.is_none() && n.is_steered {
            desired.push(DesiredLabel {
                key: n.emo.emotion.clone(),
                pos: n.top_2d,
                text: format!("TARGET: {}", n.emo.emotion.to_ascii_uppercase()),
                col: COL_VALENCE,
                hi_border: true,
                is_landmark: false,
                target_alpha: 1.0,
            });
        }
    }
    // Deterministic landmark priority order (by curated_landmarks index, NOT fluctuating 3D camera Z-depth!)
    for &lm in &curated_landmarks {
        if let Some(n) = nodes.iter().find(|n| n.rank.is_none() && !n.is_steered && n.emo.emotion == lm) {
            desired.push(DesiredLabel {
                key: n.emo.emotion.clone(),
                pos: n.top_2d,
                text: n.emo.emotion.clone(),
                col: TEXT_MID,
                hi_border: false,
                is_landmark: true,
                target_alpha: (0.28 + 0.72 * motion_calm).clamp(0.28, 1.0),
            });
        }
    }

    let k_in = if step_dt > 0.0 { 1.0 - (-6.5 * step_dt).exp() } else { 0.0 };
    let k_out = if step_dt > 0.0 { 1.0 - (-3.8 * step_dt).exp() } else { 0.0 };
    let k_pos = if step_dt > 0.0 { 1.0 - (-12.0 * step_dt).exp() } else { 0.0 };

    let mut placed_keys: BTreeSet<String> = BTreeSet::new();
    let mut draw_queue: Vec<(Rect, String, FontId, Color32, bool, f32)> = Vec::with_capacity(40);

    for dl in desired {
        let approx_w = (dl.text.len() as f32 * 6.9 + 12.0).clamp(42.0, 138.0);
        let approx_h = 17.0_f32;
        // A side label slides up to half its height along the plot edge rather than vanishing next to it.
        let beside = dl.pos.y - approx_h * 0.5;
        let beside = beside + (beside.clamp(safe_bounds.top(), (safe_bounds.bottom() - approx_h).max(safe_bounds.top())) - beside).clamp(-approx_h * 0.5, approx_h * 0.5);
        let candidates = [
            Pos2::new(dl.pos.x + 10.0, beside),
            Pos2::new(dl.pos.x - approx_w - 10.0, beside),
            Pos2::new(dl.pos.x - approx_w * 0.5, dl.pos.y - approx_h - 9.0),
            Pos2::new(dl.pos.x - approx_w * 0.5, dl.pos.y + 9.0),
        ];

        let st = label_anim.states.entry(dl.key.clone()).or_default();
        // Sticky side preference: test previously used side FIRST so labels don't jitter side-to-side!
        let mut chosen: Option<(usize, Pos2)> = None;
        let mut snap_to: Option<(usize, Pos2)> = None;
        for step_off in 0..4 {
            let si = (st.side_idx + step_off) % 4;
            let tl = candidates[si];
            let r = Rect::from_min_size(tl, Vec2::new(approx_w, approx_h));
            // The label is drawn at its eased position, so that rect has to be free as well as the target.
            let eased = match st.pos {
                Some(prev) if step_dt == 0.0 => prev,
                Some(prev) if prev.distance(tl) < 120.0 => prev + (tl - prev) * k_pos,
                _ => tl,
            };
            let er = Rect::from_min_size(eased, r.size());
            if safe_bounds.contains_rect(r) && !occupied.iter().any(|b| b.intersects(r)) {
                if !occupied.iter().any(|b| b.intersects(er)) {
                    chosen = Some((si, tl));
                    break;
                }
                snap_to = snap_to.or(Some((si, tl)));
            }
        }
        // Every glide path is blocked but a slot is free: jump there. Waiting would strand the label for good,
        // because its position only advances while it is placed.
        if chosen.is_none() && snap_to.is_some() {
            chosen = snap_to;
            st.pos = None;
        }

        if let Some((si, target_tl)) = chosen {
            placed_keys.insert(dl.key.clone());
            st.side_idx = si;
            st.hold_grace_s = 0.16;
            st.last_col = dl.col;
            st.last_hi = dl.hi_border;
            st.last_text = dl.text.clone();
            st.last_is_landmark = dl.is_landmark;
            let cur_tl = match st.pos {
                // On zero-dt 2-pass frames, KEEP previous position verbatim (never teleport!)
                Some(prev) if step_dt == 0.0 => prev,
                Some(prev) if prev.distance(target_tl) < 120.0 => {
                    Pos2::new(prev.x + (target_tl.x - prev.x) * k_pos, prev.y + (target_tl.y - prev.y) * k_pos)
                }
                _ => target_tl,
            };
            st.pos = Some(cur_tl);
            if step_dt > 0.0 {
                let ka = if dl.target_alpha > st.alpha { k_in } else { k_out };
                st.alpha += (dl.target_alpha - st.alpha) * ka;
            } else if st.alpha <= 0.001 {
                st.alpha = dl.target_alpha;
            }
            let r = Rect::from_min_size(cur_tl, Vec2::new(approx_w, approx_h));
            occupied.push(r.expand(2.5));
            if st.alpha > 0.04 {
                let font = mono_font(if dl.hi_border { 11.2 } else { 10.8 });
                draw_queue.push((r, dl.text, font, dl.col, dl.hi_border, st.alpha));
            }
        }
    }

    // Smooth fade-out pass with 160ms transient-occlusion grace hysteresis (eliminates micro-flicker!)
    for (key, st) in label_anim.states.iter_mut() {
        if placed_keys.contains(key) {
            continue;
        }
        if step_dt > 0.0 {
            if st.hold_grace_s > 0.0 {
                st.hold_grace_s = (st.hold_grace_s - step_dt).max(0.0);
            } else {
                st.alpha += (0.0 - st.alpha) * k_out;
                if st.alpha < 0.02 {
                    st.alpha = 0.0;
                }
            }
        }
        if st.alpha > 0.04 && !st.last_text.is_empty() {
            if let Some(tl) = st.pos {
                let approx_w = (st.last_text.len() as f32 * 6.9 + 12.0).clamp(42.0, 138.0);
                let r = Rect::from_min_size(tl, Vec2::new(approx_w, 17.0));
                if occupied.iter().any(|b| b.intersects(r)) {
                    // Another label has taken this spot: yield at once rather than ghosting underneath it.
                    st.alpha = 0.0;
                } else if safe_bounds.contains_rect(r) {
                    occupied.push(r);
                    let font = mono_font(if st.last_hi { 11.2 } else { 10.8 });
                    let eff_a = st.alpha * if st.last_is_landmark { 0.8 } else { 0.9 };
                    draw_queue.insert(0, (r, st.last_text.clone(), font, st.last_col, st.last_hi, eff_a));
                }
            }
        }
    }

    // Paint all labels with smooth per-label alpha easing!
    for (r, text, font, col, hi_border, a) in draw_queue {
        let ease = a * a * (3.0 - 2.0 * a); // smoothstep easing curve!
        let bg_a = ((if hi_border { 226.0 } else { 184.0 }) * ease).clamp(0.0, 240.0) as u8;
        let brd_a = (165.0 * ease).clamp(0.0, 220.0) as u8;
        let txt_a = (255.0 * ease).clamp(0.0, 255.0) as u8;
        p.rect_filled(r, CornerRadius::ZERO, tint(BG_VOID, bg_a));
        if hi_border && brd_a > 6 {
            p.rect_stroke(
                r,
                CornerRadius::ZERO,
                Stroke::new(0.9_f32, tint(col, brd_a)),
                StrokeKind::Inside,
            );
        }
        p.text(
            r.center(),
            Align2::CENTER_CENTER,
            text,
            font,
            tint(col, txt_a),
        );
    }

    if let Some((emo, pos, _)) = hovered_emo {
        p.rect_stroke(Rect::from_center_size(pos, Vec2::splat(13.0)), CornerRadius::ZERO, Stroke::new(1.7_f32, TEXT_HI), StrokeKind::Inside);
        let txt = format!("{}  |  {}  |  V={:+.2} A={:+.2}", emo.emotion.to_ascii_uppercase(), emo.cluster_name, emo.proj_v_val, emo.proj_a_val);
        let gal = p.layout_no_wrap(txt, mono_font(11.0), TEXT_HI);
        let bw = gal.size().x + 16.0;
        let bx = (pos.x + 12.0).min(rect.right() - bw - 6.0).max(rect.left() + 6.0);
        let by = (pos.y - 26.0).max(rect.top() + 6.0);
        let br = Rect::from_min_size(Pos2::new(bx, by), Vec2::new(bw, 22.0));
        p.rect_filled(br, CornerRadius::ZERO, BG_VOID);
        p.rect_stroke(br, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER_HI), StrokeKind::Inside);
        p.galley(Pos2::new(br.left() + 8.0, br.center().y - gal.size().y * 0.5), gal, TEXT_HI);
    }
}

/// Ranked L27 emotions: score as fill, name left, value right. Only rank 1 takes the accent.
fn draw_top5_bar_strip(ui: &mut egui::Ui, latest: Option<&TelemetryEvent>) {
    let full = ui.available_width().floor();
    let (strip, _) = ui.allocate_exact_size(Vec2::new(full, 22.0), Sense::hover());
    let p = ui.painter_at(strip);
    let top = latest.map(|e| e.state.top5_l27.as_slice()).unwrap_or_default();
    // Below ~84px a chip cannot hold name + score, so show fewer ranks instead of five illegible ones.
    let n = top.len().min(5).min((full / 84.0) as usize);
    let gap = 4.0_f32;
    let w = (full - gap * (n.max(1) - 1) as f32) / n.max(1) as f32;
    for (i, emo) in top.iter().take(n).enumerate() {
        let r = Rect::from_min_size(Pos2::new(strip.left() + i as f32 * (w + gap), strip.top()), Vec2::new(w, 22.0));
        let col = if i == 0 { COL_VALENCE } else { TEXT_MID };
        p.rect_filled(r, CornerRadius::ZERO, BG_WELL);
        let fill = Rect::from_min_size(r.min, Vec2::new((emo.score.clamp(0.0, 1.0) * w).max(2.0), 22.0));
        p.rect_filled(fill, CornerRadius::ZERO, tint(col, if i == 0 { 44 } else { 24 }));
        p.rect_stroke(r, CornerRadius::ZERO, Stroke::new(1.0_f32, if i == 0 { tint(col, 170) } else { BORDER }), StrokeKind::Inside);
        text_pair(&p, r.left() + 7.0, r.right() - 7.0, r.top() + 4.0, &emo.emotion, mono_font(10.8), if i == 0 { TEXT_HI } else { TEXT_MID }, &format!("{:.2}", emo.score), mono_font(10.8), if i == 0 { COL_VALENCE } else { TEXT_DIM });
    }
}

/// Tektronix-Grade Precision Oscilloscope with Left Y-Axis Numeric Scales, Dedicated Stationary
/// Top Status / Flicker-Free [HOLD] Hover Inspector Rail, Top-Rail Event Ticks (Zero Moving Blur!),
/// Time-Synced Shadow Cross-Highlight, and Dual Measurement/Interpretation Channel Titles.
#[allow(clippy::too_many_arguments)]
fn draw_compact_future_oscilloscope(
    ui: &mut egui::Ui,
    wave: &[Arc<TelemetryEvent>],
    relief_markers: &[ReliefEvent],
    think_ignition_events: &[u64],
    total_events: u64,
    window_toks: usize,
    is_held: bool,
    shadow_sync_ts_ms: Option<i64>,
    naming: NamingMode,
    ch: ScopeChannels,
    pulse: f32,
    size: Vec2,
) -> (bool, bool) {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let p = ui.painter_at(rect);

    p.rect_filled(rect, CornerRadius::ZERO, BG_WELL);
    p.rect_stroke(
        rect,
        CornerRadius::ZERO,
        Stroke::new(1.0_f32, if is_held { COL_AROUSAL } else { BORDER }),
        StrokeKind::Inside,
    );
    paint_hud_corners(&p, rect, if is_held { COL_AROUSAL } else { COL_VALENCE }, 9.0);

    let pad_l = 44.0_f32;
    let pad_r = 112.0_f32;
    let pad_t = 22.0_f32;
    let pad_b = 20.0_f32;
    let inner = Rect::from_min_max(
        Pos2::new(rect.left() + pad_l, rect.top() + pad_t),
        Pos2::new(rect.right() - pad_r, rect.bottom() - pad_b),
    );
    let top_rail = Rect::from_min_max(
        Pos2::new(inner.left(), rect.top() + 2.0),
        Pos2::new(inner.right(), inner.top() - 2.0),
    );

    let hovered_plot = resp.hover_pos().map(|hp| inner.contains(hp)).unwrap_or(false);
    let clicked_plot = resp.clicked() && hovered_plot;

    let (r1, r2, r3_opt) = if ch.rpe {
        let b1_h = (inner.height() * 0.37).floor();
        let b2_h = (inner.height() * 0.33).floor();
        let r1 = Rect::from_min_max(inner.min, Pos2::new(inner.right(), inner.top() + b1_h - 2.0));
        let r2 = Rect::from_min_max(
            Pos2::new(inner.left(), inner.top() + b1_h + 2.0),
            Pos2::new(inner.right(), inner.top() + b1_h + b2_h - 2.0),
        );
        let r3 = Rect::from_min_max(Pos2::new(inner.left(), inner.top() + b1_h + b2_h + 2.0), inner.max);
        (r1, r2, Some(r3))
    } else {
        let b1_h = (inner.height() * 0.52).floor();
        let r1 = Rect::from_min_max(inner.min, Pos2::new(inner.right(), inner.top() + b1_h - 3.0));
        let r2 = Rect::from_min_max(Pos2::new(inner.left(), inner.top() + b1_h + 3.0), inner.max);
        (r1, r2, None)
    };

    let divs = 10usize;
    let span_toks = wave.len().saturating_sub(1);
    for d in 0..=divs {
        let gx = inner.left() + inner.width() * (d as f32 / divs as f32);
        if d > 0 && d < divs {
            p.line_segment(
                [Pos2::new(gx, inner.top()), Pos2::new(gx, inner.bottom())],
                Stroke::new(0.65_f32, if d % 2 == 0 { BORDER } else { GRID_DIM }),
            );
        }
        if d % 2 == 0 {
            let lbl = if d == divs {
                "NOW".to_string()
            } else {
                format!("-{}t", ((divs - d) * span_toks) / divs)
            };
            let align = if d == 0 {
                Align2::LEFT_BOTTOM
            } else if d == divs {
                Align2::RIGHT_BOTTOM
            } else {
                Align2::CENTER_BOTTOM
            };
            p.text(Pos2::new(gx, rect.bottom() - 3.0), align, lbl, mono_font(10.2), TEXT_DIM);
        }
    }

    for tr in [Some(r1), Some(r2), r3_opt].into_iter().flatten() {
        p.rect_stroke(tr, CornerRadius::ZERO, Stroke::new(0.95_f32, BORDER), StrokeKind::Inside);
        for k in 1..4 {
            let ty = tr.top() + tr.height() * (k as f32 / 4.0);
            p.line_segment([Pos2::new(tr.left(), ty), Pos2::new(tr.left() + 5.0, ty)], Stroke::new(1.0_f32, BORDER_HI));
            p.line_segment([Pos2::new(tr.right() - 5.0, ty), Pos2::new(tr.right(), ty)], Stroke::new(1.0_f32, BORDER_HI));
        }
    }
    // Bands tall enough for a caption reserve a lane for it, so titles never sit on top of the traces.
    let bands = (r1, r2, r3_opt);
    let cap = |f: Rect| Rect::from_min_max(Pos2::new(f.left(), f.top() + if f.height() >= 52.0 { 15.0 } else { 0.0 }), f.max);
    let (r1, r2, r3_opt) = (cap(r1), cap(r2), r3_opt.map(cap));
    p.line_segment([Pos2::new(r1.left(), r1.center().y), Pos2::new(r1.right(), r1.center().y)], Stroke::new(1.0_f32, BORDER_HI));
    if let Some(r3) = r3_opt {
        p.line_segment([Pos2::new(r3.left(), r3.center().y), Pos2::new(r3.right(), r3.center().y)], Stroke::new(0.9_f32, BORDER_HI));
    }

    if wave.len() < 2 {
        p.text(inner.center(), Align2::CENTER_CENTER, "NO SIGNAL", mono_font(11.0), TEXT_DIM);
        return (hovered_plot, clicked_plot);
    }

    let n = wave.len();
    let max_va = wave.iter().map(|e| e.state.v_27.abs().max(e.state.a_27.abs()).max(e.state.v_10.abs())).fold(0.32_f32, f32::max);
    let max_turb = wave.iter().map(|e| e.turbulence.index).fold(1.6_f32, f32::max);
    let max_vel = wave.iter().map(|e| e.turbulence.vel_va).fold(0.14_f32, f32::max);
    let max_ent = wave.iter().map(|e| e.turbulence.entropy_bits).fold(4.2_f32, f32::max);
    let max_rpe_v = wave.iter().map(|e| e.rpe.value.abs()).fold(0.45_f32, f32::max);
    let max_rpe_d = wave.iter().map(|e| e.rpe.delta.abs()).fold(0.22_f32, f32::max);
    let x_at = |i: usize| -> f32 { inner.left() + (i as f32 / (n - 1).max(1) as f32) * inner.width() };

    // Left-side Y-axis numeric scales for every active band (zero ambiguity!)
    let yx = inner.left() - 4.0;
    let y_axis = |r: Rect, hi: String, mid: String, lo: String| {
        let f = mono_font(9.2);
        p.text(Pos2::new(yx, r.top()), Align2::RIGHT_TOP, hi, f.clone(), TEXT_DIM);
        if r.height() >= 38.0 {
            p.text(Pos2::new(yx, r.center().y), Align2::RIGHT_CENTER, mid, f.clone(), TEXT_DIM);
        }
        if r.height() >= 24.0 {
            p.text(Pos2::new(yx, r.bottom()), Align2::RIGHT_BOTTOM, lo, f, TEXT_DIM);
        }
    };
    y_axis(r1, format!("+{max_va:.2}"), "0".into(), format!("-{max_va:.2}"));
    y_axis(r2, format!("{max_turb:.1}"), format!("{:.1}", max_turb * 0.5), "0".into());
    if let Some(r3) = r3_opt {
        y_axis(r3, format!("+{max_rpe_v:.2}"), "0".into(), format!("-{max_rpe_v:.2}"));
    }

    let mut pts_v = Vec::with_capacity(n);
    let mut pts_a = Vec::with_capacity(n);
    let mut pts_v10 = Vec::with_capacity(n);
    let mut pts_t = Vec::with_capacity(n);
    let mut pts_h = Vec::with_capacity(n);
    let mut pts_rpe = Vec::with_capacity(n);

    let bar_w = (inner.width() / n as f32).clamp(1.0, 4.8);
    for (i, ev) in wave.iter().enumerate() {
        let x = x_at(i);
        pts_v.push(Pos2::new(x, r1.center().y - (ev.state.v_27 / max_va).clamp(-1.0, 1.0) * (r1.height() * 0.42)));
        pts_a.push(Pos2::new(x, r1.center().y - (ev.state.a_27 / max_va).clamp(-1.0, 1.0) * (r1.height() * 0.42)));
        pts_v10.push(Pos2::new(x, r1.center().y - (ev.state.v_10 / max_va).clamp(-1.0, 1.0) * (r1.height() * 0.42)));
        pts_t.push(Pos2::new(x, r2.bottom() - 6.0 - (ev.turbulence.index / max_turb).clamp(0.0, 1.0) * (r2.height() * 0.76)));
        pts_h.push(Pos2::new(x, r2.bottom() - 6.0 - (ev.turbulence.entropy_bits / max_ent).clamp(0.0, 1.0) * (r2.height() * 0.76)));

        if let Some(r3) = r3_opt {
            pts_rpe.push(Pos2::new(x, r3.center().y - (ev.rpe.value / max_rpe_v).clamp(-1.0, 1.0) * (r3.height() * 0.40)));
            let dh = (ev.rpe.delta / max_rpe_d).clamp(-1.0, 1.0) * (r3.height() * 0.44);
            if dh.abs() > 0.8 {
                let dcol = if dh >= 0.0 {
                    tint(COL_ENTROPY, 120)
                } else {
                    tint(COL_TURB, 130)
                };
                let (y0, y1) = if dh >= 0.0 { (r3.center().y - dh, r3.center().y) } else { (r3.center().y, r3.center().y - dh) };
                p.rect_filled(Rect::from_min_max(Pos2::new(x - bar_w * 0.34, y0), Pos2::new(x + bar_w * 0.34, y1)), CornerRadius::ZERO, dcol);
            }
        }

        if ch.turb {
            let vh = (ev.turbulence.vel_va / max_vel).clamp(0.0, 1.0) * (r2.height() * 0.62);
            if vh > 1.0 {
                p.rect_filled(
                    Rect::from_min_max(Pos2::new(x - bar_w * 0.34, r2.bottom() - 5.0 - vh), Pos2::new(x + bar_w * 0.34, r2.bottom() - 5.0)),
                    CornerRadius::ZERO,
                    tint(COL_TURB, 56),
                );
            }
        }

    }
    // Steered spans and E190 firings paint as continuous runs (per-token slivers alias into a comb).
    let runs = |key: &dyn Fn(&TelemetryEvent) -> u8, paint: &dyn Fn(u8, f32, f32)| {
        let half = inner.width() / (n - 1).max(1) as f32 * 0.5;
        let mut i = 0;
        while i < n {
            let k = key(&wave[i]);
            let start = i;
            while i < n && key(&wave[i]) == k {
                i += 1;
            }
            if k > 0 {
                paint(k, (x_at(start) - half).max(inner.left()), (x_at(i - 1) + half).min(inner.right()));
            }
        }
    };
    runs(
        &|e| if !e.steering.active { 0 } else if e.steering.label.to_ascii_lowercase().contains("null") { 2 } else { 1 },
        &|k, x0, x1| {
            let col = if k == 2 { COL_NULL } else { COL_VALENCE };
            p.rect_filled(Rect::from_x_y_ranges(x0..=x1, inner.top()..=inner.bottom()), CornerRadius::ZERO, tint(col, 16));
            p.rect_filled(Rect::from_x_y_ranges(x0..=x1, inner.top()..=inner.top() + 2.0), CornerRadius::ZERO, tint(col, 130));
        },
    );
    runs(&|e| e.champions.L21_E190.in_top8 as u8, &|_, x0, x1| {
        p.rect_filled(Rect::from_x_y_ranges(x0..=x1, r2.bottom() - 3.5..=r2.bottom() - 1.0), CornerRadius::ZERO, tint(COL_LEASE, 195));
    });

    let smooth_steps = if n <= 220 { 3 } else { 1 };
    if ch.v27 {
        let sv = if smooth_steps > 1 { catmull_rom(&pts_v, smooth_steps) } else { pts_v.clone() };
        for i in 1..sv.len() {
            let a = sv[i - 1];
            let b = sv[i];
            let pos_side = (a.y + b.y) * 0.5 < r1.center().y;
            let fill = if pos_side {
                tint(COL_VALENCE, 22)
            } else {
                tint(COL_TURB, 18)
            };
            p.add(Shape::convex_polygon(vec![a, b, Pos2::new(b.x, r1.center().y), Pos2::new(a.x, r1.center().y)], fill, Stroke::NONE));
        }
        p.add(Shape::line(sv.clone(), Stroke::new(4.4_f32, tint(COL_VALENCE, 36))));
        p.add(Shape::line(sv, Stroke::new(1.9_f32, COL_VALENCE)));
        if let Some(&tip) = pts_v.last() {
            p.rect_filled(Rect::from_center_size(tip, Vec2::splat(8.5 + pulse * 2.2)), CornerRadius::ZERO, tint(COL_VALENCE, 60));
            p.rect_filled(Rect::from_center_size(tip, Vec2::splat(5.0)), CornerRadius::ZERO, TEXT_HI);
        }
    }
    if ch.a27 {
        let sa = if smooth_steps > 1 { catmull_rom(&pts_a, smooth_steps) } else { pts_a.clone() };
        p.add(Shape::line(sa.clone(), Stroke::new(3.6_f32, tint(COL_AROUSAL, 34))));
        p.add(Shape::line(sa, Stroke::new(1.7_f32, COL_AROUSAL)));
        if let Some(&tip) = pts_a.last() {
            p.rect_filled(Rect::from_center_size(tip, Vec2::splat(4.8)), CornerRadius::ZERO, COL_AROUSAL);
        }
    }
    if ch.v10 {
        let s10 = if smooth_steps > 1 { catmull_rom(&pts_v10, smooth_steps) } else { pts_v10 };
        p.add(Shape::line(s10, Stroke::new(1.25_f32, COL_L10)));
    }

    if ch.entropy {
        let sh = if smooth_steps > 1 { catmull_rom(&pts_h, 2) } else { pts_h.clone() };
        p.add(Shape::line(sh.clone(), Stroke::new(3.6_f32, tint(COL_ENTROPY, 32))));
        p.add(Shape::line(sh, Stroke::new(1.55_f32, COL_ENTROPY)));
        if let Some(&tip) = pts_h.last() {
            p.rect_filled(Rect::from_center_size(tip, Vec2::splat(4.8)), CornerRadius::ZERO, COL_ENTROPY);
        }
    }
    if ch.turb {
        let st = if smooth_steps > 1 { catmull_rom(&pts_t, smooth_steps) } else { pts_t.clone() };
        p.add(Shape::line(st.clone(), Stroke::new(4.2_f32, tint(COL_TURB, 40))));
        p.add(Shape::line(st, Stroke::new(1.9_f32, COL_TURB)));
        if let Some(&tip) = pts_t.last() {
            p.rect_filled(Rect::from_center_size(tip, Vec2::splat(5.0)), CornerRadius::ZERO, COL_TURB);
        }
    }
    if r3_opt.is_some() && pts_rpe.len() >= 2 {
        let sr = if smooth_steps > 1 { catmull_rom(&pts_rpe, 2) } else { pts_rpe.clone() };
        p.add(Shape::line(sr.clone(), Stroke::new(3.6_f32, tint(COL_RPE, 38))));
        p.add(Shape::line(sr, Stroke::new(1.65_f32, COL_RPE)));
        if let Some(&tip) = pts_rpe.last() {
            p.rect_filled(Rect::from_center_size(tip, Vec2::splat(4.8)), CornerRadius::ZERO, COL_RPE);
        }
    }

    let titles = match naming {
        NamingMode::Measurement => ["L27 · L10 PROJECTION", "VELOCITY ‖Δ‖ · ENTROPY · L21·E190", "L18 SPARSE VALUE · δ"],
        NamingMode::Interpretation => ["CANDIDATE AFFECT", "TURBULENCE · UNCERTAINTY · GRATITUDE", "DOPAMINE / REWARD PREDICTION · δ"],
        NamingMode::Dual => ["L27 PROJECTION · AFFECT", "TURBULENCE · ENTROPY · L21·E190", "L18 VALUE · DOPAMINE · δ"],
    };
    for (f, title) in [Some(bands.0), Some(bands.1), bands.2].into_iter().zip(titles) {
        if let Some(f) = f.filter(|f| f.height() >= 52.0) {
            text_fit(&p, Pos2::new(f.left() + 8.0, f.top() + 3.0), Align2::LEFT_TOP, title, mono_font(9.8), TEXT_DIM, f.width() - 16.0);
        }
    }

    // Crisp NON-BLURRING event markers: dashed hairline + 6px top-rail diamond/triangle tick (zero flying text boxes!)
    let base_ev = total_events.saturating_sub(n as u64);
    let mut visible_ig_indices: Vec<usize> = Vec::new();
    for &ig_ev in think_ignition_events {
        if ig_ev > base_ev && ig_ev <= total_events {
            let ri = ((ig_ev - base_ev - 1) as usize).min(n - 1);
            visible_ig_indices.push(ri);
            let mx = x_at(ri);
            p.add(Shape::dashed_line(
                &[Pos2::new(mx, inner.top()), Pos2::new(mx, inner.bottom())],
                Stroke::new(1.25_f32, tint(COL_INERTIA, 185)),
                3.0,
                3.0,
            ));
            // Top-rail diamond tick (crisp even at 60 tok/s!)
            let cy = inner.top();
            p.add(Shape::convex_polygon(
                vec![
                    Pos2::new(mx, cy - 4.0),
                    Pos2::new(mx + 4.0, cy),
                    Pos2::new(mx, cy + 4.0),
                    Pos2::new(mx - 4.0, cy),
                ],
                COL_INERTIA,
                Stroke::new(0.8_f32, BG_VOID),
            ));
        }
    }
    let mut visible_relief: Vec<(usize, &ReliefEvent)> = Vec::new();
    for rm in relief_markers {
        if rm.wave_event_idx > base_ev && rm.wave_event_idx <= total_events {
            let ri = ((rm.wave_event_idx - base_ev - 1) as usize).min(n - 1);
            visible_relief.push((ri, rm));
            let mx = x_at(ri);
            let mc = match rm.tier {
                1 => COL_AROUSAL,
                2 => COL_VALENCE,
                3 => COL_NULL,
                4 => COL_KILL,
                _ => COL_LEASE,
            };
            p.add(Shape::dashed_line(&[Pos2::new(mx, inner.top()), Pos2::new(mx, inner.bottom())], Stroke::new(1.4_f32, mc), 4.0, 3.0));
            let cy = inner.top();
            p.add(Shape::convex_polygon(
                vec![
                    Pos2::new(mx - 4.5, cy - 4.0),
                    Pos2::new(mx + 4.5, cy - 4.0),
                    Pos2::new(mx, cy + 4.5),
                ],
                mc,
                Stroke::new(0.8_f32, BG_VOID),
            ));
        }
    }

    // Right Digital Telemetry Bay (104px)
    if let Some(last) = wave.last() {
        let bay = Rect::from_min_max(Pos2::new(inner.right() + 7.0, inner.top()), Pos2::new(rect.right() - 6.0, inner.bottom()));
        p.rect_filled(bay, CornerRadius::ZERO, BG_PANEL);
        p.rect_stroke(bay, CornerRadius::ZERO, Stroke::new(0.9_f32, BORDER), StrokeKind::Inside);

        let mut readouts: Vec<(&str, String, Color32)> = Vec::with_capacity(7);
        for (on, k, v, col) in [
            (ch.v27, "VAL", format!("{:+.2}", last.state.v_27), COL_VALENCE),
            (ch.a27, "ARO", format!("{:+.2}", last.state.a_27), COL_AROUSAL),
            (ch.v10, "L10", format!("{:+.2}", last.state.v_10), COL_L10),
            (ch.turb, "TURB", format!("{:.2}", last.turbulence.index), COL_TURB),
            (ch.entropy, "BITS", format!("{:.2}", last.turbulence.entropy_bits), COL_ENTROPY),
            (ch.rpe, "RPE δ", format!("{:+.2}", last.rpe.delta), COL_RPE),
            (true, "E190", if last.champions.L21_E190.in_top8 { "FIRE" } else { "idle" }.to_string(), COL_LEASE),
        ] {
            if on {
                readouts.push((k, v, col));
            }
        }
        // Rows never compress below legibility: a short scope lists the leading channels only.
        let shown = readouts.len().min((bay.height() / 14.0) as usize).max(1);
        let rh = bay.height() / shown as f32;
        for (idx, (k, v, col)) in readouts.iter().take(shown).enumerate() {
            let cy = bay.top() + (idx as f32 + 0.5) * rh;
            if idx > 0 {
                let ly = bay.top() + idx as f32 * rh;
                p.line_segment([Pos2::new(bay.left() + 1.0, ly), Pos2::new(bay.right() - 1.0, ly)], Stroke::new(1.0_f32, GRID_DIM));
            }
            p.rect_filled(Rect::from_center_size(Pos2::new(bay.left() + 8.0, cy), Vec2::splat(5.0)), CornerRadius::ZERO, *col);
            p.text(Pos2::new(bay.left() + 16.0, cy), Align2::LEFT_CENTER, *k, mono_font(10.2), TEXT_DIM);
            p.text(Pos2::new(bay.right() - 7.0, cy), Align2::RIGHT_CENTER, v, mono_font(11.2), TEXT_HI);
        }
    }

    // Time-Synced Cross-Highlight from 06 · SHADOW STREAM onto the exact neural token timestamp!
    let mut synced_ev_idx: Option<usize> = None;
    if let Some(hts) = shadow_sync_ts_ms {
        let first_ts = wave.first().map(|e| e.ts_ms).unwrap_or(0);
        let last_ts = wave.last().map(|e| e.ts_ms).unwrap_or(0);
        if first_ts > 0 && last_ts > 0 && hts >= first_ts - 15_000 && hts <= last_ts + 15_000 {
            if let Some((best_i, _)) = wave
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| (e.ts_ms - hts).abs())
            {
                synced_ev_idx = Some(best_i);
                let sx = x_at(best_i);
                p.line_segment(
                    [Pos2::new(sx, inner.top()), Pos2::new(sx, inner.bottom())],
                    Stroke::new(4.5_f32, tint(COL_SHADOW, 44)),
                );
                p.line_segment([Pos2::new(sx, inner.top()), Pos2::new(sx, inner.bottom())], Stroke::new(1.6_f32, COL_SHADOW));
                let cy = inner.top();
                p.add(Shape::convex_polygon(
                    vec![
                        Pos2::new(sx, cy - 5.0),
                        Pos2::new(sx + 5.0, cy),
                        Pos2::new(sx, cy + 5.0),
                        Pos2::new(sx - 5.0, cy),
                    ],
                    COL_SHADOW,
                    Stroke::new(0.9_f32, BG_VOID),
                ));
            }
        }
    }

    // Dedicated Stationary Top Status Rail OR Flicker-Free [HOLD] Hover Inspector!
    if hovered_plot {
        if let Some(hp) = resp.hover_pos() {
            let frac = ((hp.x - inner.left()) / inner.width()).clamp(0.0, 1.0);
            let idx = ((frac * (n - 1) as f32).round() as usize).min(n - 1);
            let sx = x_at(idx);
            let sev = &wave[idx];
            p.line_segment([Pos2::new(sx, inner.top()), Pos2::new(sx, inner.bottom())], Stroke::new(1.3_f32, tint(TEXT_HI, 210)));

            // Highlight exact marker if cursor is within ±2 tokens of an ignition or relief event
            let mut ev_note = String::new();
            if visible_ig_indices.iter().any(|&ri| ri.abs_diff(idx) <= 2) {
                ev_note.push_str(" · ◆ </think>");
            }
            if let Some((_, rm)) = visible_relief.iter().find(|(ri, _)| ri.abs_diff(idx) <= 2) {
                ev_note.push_str(&format!(" · T{} {}", rm.tier, rm.short_summary()));
            }
            let top_e = sev.state.top5_l27.first().map(|e| e.emotion.as_str()).unwrap_or("--");
            let tok_clean = sev.token.replace('\n', "↵");
            let info = format!(
                "#{} {:?} · {} · V{:+.2} A{:+.2} T{:.2} H{:.2}b RPE{:+.2} δ{:+.2}{}",
                sev.n_gen, tok_clean, top_e.to_ascii_uppercase(), sev.state.v_27, sev.state.a_27, sev.turbulence.index, sev.turbulence.entropy_bits, sev.rpe.value, sev.rpe.delta, ev_note
            );
            p.rect_filled(top_rail, CornerRadius::ZERO, BG_VOID);
            p.rect_stroke(top_rail, CornerRadius::ZERO, Stroke::new(1.0_f32, COL_VALENCE), StrokeKind::Inside);
            let rp = p.with_clip_rect(top_rail);
            text_fit(&rp, Pos2::new(top_rail.left() + 6.0, top_rail.center().y), Align2::LEFT_CENTER, &info, mono_font(10.3), TEXT_HI, top_rail.width() - 12.0);
        }
    } else if let Some(sidx) = synced_ev_idx {
        let sev = &wave[sidx];
        let top_e = sev.state.top5_l27.first().map(|e| e.emotion.as_str()).unwrap_or("--");
        let tok_clean = sev.token.replace('\n', "↵");
        let info = format!(
            "SYNC #{} {:?} · {} · V{:+.2} A{:+.2} T{:.2} H{:.2}b RPE{:+.2} δ{:+.2} · E190 {}",
            sev.n_gen,
            tok_clean,
            top_e.to_ascii_uppercase(),
            sev.state.v_27,
            sev.state.a_27,
            sev.turbulence.index,
            sev.turbulence.entropy_bits,
            sev.rpe.value,
            sev.rpe.delta,
            if sev.champions.L21_E190.in_top8 { "FIRE" } else { "idle" }
        );
        p.rect_filled(top_rail, CornerRadius::ZERO, BG_VOID);
        p.rect_stroke(top_rail, CornerRadius::ZERO, Stroke::new(1.0_f32, COL_SHADOW), StrokeKind::Inside);
        let rp = p.with_clip_rect(top_rail);
        text_fit(&rp, Pos2::new(top_rail.left() + 6.0, top_rail.center().y), Align2::LEFT_CENTER, &info, mono_font(10.2), TEXT_HI, top_rail.width() - 12.0);
    } else {
        let lhs = format!(
            "{} {n}/{window_toks} · ◆ </think> {} · ▼ RELIEF {}",
            if is_held { "⏸ LOCKED" } else { "● LIVE" },
            visible_ig_indices.len(),
            visible_relief.len(),
        );
        let rhs = think_ignition_events
            .last()
            .map(|&ig| format!("LAST </think> −{}", total_events.saturating_sub(ig)))
            .unwrap_or_default();
        text_pair(
            &p,
            top_rail.left() + 5.0,
            top_rail.right() - 5.0,
            top_rail.top() + 2.5,
            &lhs,
            mono_font(9.8),
            if is_held { COL_AROUSAL } else { TEXT_MID },
            &rhs,
            mono_font(9.6),
            TEXT_DIM,
        );
    }

    (hovered_plot, clicked_plot)
}

/// ALWAYS-VISIBLE First-Class Self-Steering & 4-Tier Relief Telemetry Panel (03, High-Legibility Pass).
fn draw_always_visible_steering_telemetry(
    ui: &mut egui::Ui,
    steering: &SteeringState,
    smoother: &VisualSmoother,
    latest: Option<&TelemetryEvent>,
    relief_markers: &[ReliefEvent],
    lease_rem_s: i64,
    is_external: bool,
    body_h: f32,
) {
    let (left_w, right_w, stacked) = well_split(ui, if is_external { 0.66 } else { 0.58 }, 460.0);
    let body_h = if stacked { 118.0 } else { body_h };

    wells(ui, stacked, |ui| {
        ui.spacing_mut().item_spacing = Vec2::ZERO;

        let (l_rect, _) = ui.allocate_exact_size(Vec2::new(left_w, body_h), Sense::hover());
        let p = ui.painter_at(l_rect);
        p.rect_filled(l_rect, CornerRadius::ZERO, BG_WELL);
        p.rect_stroke(l_rect, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);

        let is_null = steering.label.to_ascii_lowercase().contains("null");
        let (mode_txt, mode_col) = if !steering.active {
            if steering.lease.paused { ("PAUSED", COL_NULL) } else { ("UNSTEERED", TEXT_MID) }
        } else if steering.blinded_arm {
            ("BLINDED ARM", COL_AROUSAL)
        } else if is_null {
            ("ORTHOGONAL NULL", COL_NULL)
        } else {
            ("STEERING", COL_VALENCE)
        };

        let mut y = l_rect.top() + 8.0;
        let x0 = l_rect.left() + 10.0;
        let x1 = l_rect.right() - 10.0;

        text_pair(&p, x0, x1, y, mode_txt, display_font(13.0), mode_col, &steering.label, mono_font(11.0), TEXT_HI);
        y += 20.0;

        let scope_str = if steering.lease.tool_scope.is_empty() { "read_only" } else { steering.lease.tool_scope.as_str() };
        let mut ctx_line = format!("SCOPE {scope_str}");
        if steering.steering_epoch > 0 {
            ctx_line.push_str(&format!(" · epoch {}", steering.steering_epoch));
        }
        if steering.steering_mutation_enabled == Some(false) {
            ctx_line.push_str(" · MUTATIONS OFF");
        }
        // Dose ceiling and TTL live in the T2/T3 tiles; a detached window has no tiles, so it carries them itself.
        let max_a = steering.lease.max_alpha;
        let domain = [0.3_f32, 1.0, 3.0].into_iter().find(|d| max_a.max(steering.alpha) <= *d).unwrap_or(3.0);
        let dose = if is_external {
            format!("α {:.2} / {:.2} · TTL {}:{:02}", steering.alpha, max_a, lease_rem_s / 60, lease_rem_s % 60)
        } else {
            format!("α 0–{domain}")
        };
        text_pair(&p, x0, x1, y, &ctx_line, mono_font(10.4), TEXT_MID, &dose, mono_font(10.4), if is_external { TEXT_HI } else { TEXT_DIM });
        y += 18.0;

        // Dose gauge: fill = α, amber tick = lease ceiling.
        let g_rect = Rect::from_min_max(Pos2::new(x0, y), Pos2::new(x1, y + 8.0));
        p.rect_filled(g_rect, CornerRadius::ZERO, BG_CTRL);
        let at = |a: f32| g_rect.left() + g_rect.width() * (a / domain).clamp(0.0, 1.0);
        p.rect_filled(Rect::from_min_max(g_rect.min, Pos2::new(at(steering.alpha), g_rect.bottom())), CornerRadius::ZERO, if is_null { COL_NULL } else { COL_VALENCE });
        if max_a > 0.0 {
            p.line_segment([Pos2::new(at(max_a), g_rect.top() - 2.0), Pos2::new(at(max_a), g_rect.bottom() + 2.0)], Stroke::new(2.0_f32, COL_AROUSAL));
        }
        y += 17.0;

        let cells = [
            ("ΔV 10→27", format!("{:+.3}", smoother.v27 - smoother.v10)),
            ("ΔA 10→27", format!("{:+.3}", smoother.a27 - smoother.a10)),
            ("‖h10‖", format!("{:.1}", latest.map(|e| e.state.resid_norm_10).unwrap_or(0.0))),
            ("‖h27‖", format!("{:.1}", latest.map(|e| e.state.resid_norm_27).unwrap_or(0.0))),
        ];
        // Short panes keep mode, scope and dose; the shift cells and per-layer L2 bars need the extra height.
        let show_cells = y + 28.0 <= l_rect.bottom();
        let cw = (x1 - x0) / cells.len() as f32;
        for (i, (k, v)) in cells.iter().enumerate().take(if show_cells { 4 } else { 0 }) {
            let cx = x0 + i as f32 * cw;
            text_fit(&p, Pos2::new(cx, y), Align2::LEFT_TOP, k, mono_font(9.4), TEXT_DIM, cw - 6.0);
            text_fit(&p, Pos2::new(cx, y + 12.0), Align2::LEFT_TOP, v, mono_font(12.0), TEXT_HI, cw - 6.0);
        }
        y += 34.0;

        let bar_h = (l_rect.bottom() - y - 7.0).min(18.0);
        if bar_h >= 14.0 && !steering.layer_l2_norms.is_empty() {
            let items: Vec<(&String, &f32)> = steering.layer_l2_norms.iter().take(4).collect();
            let bw = ((x1 - x0 - (items.len() - 1) as f32 * 6.0) / items.len() as f32).floor();
            let ceil_l2 = steering.max_l2_ceiling.max(12.0);
            for (i, (k, v)) in items.iter().enumerate() {
                let br = Rect::from_min_size(Pos2::new(x0 + i as f32 * (bw + 6.0), y), Vec2::new(bw, bar_h));
                p.rect_filled(br, CornerRadius::ZERO, BG_CTRL);
                let fw = ((**v / ceil_l2).clamp(0.0, 1.0) * br.width()).max(2.0);
                p.rect_filled(Rect::from_min_size(br.min, Vec2::new(fw, bar_h)), CornerRadius::ZERO, tint(if is_null { COL_NULL } else { COL_VALENCE }, 70));
                text_pair(&p, br.left() + 6.0, br.right() - 6.0, br.center().y - 6.5, k, mono_font(10.2), TEXT_MID, &format!("L2 {v:.1}"), mono_font(10.2), TEXT_HI);
            }
        }

        ui.add_space(WELL_GAP);

        ui.allocate_ui_with_layout(Vec2::new(right_w, body_h), egui::Layout::top_down(egui::Align::Min), |ui| {
            Frame::new()
                .fill(BG_WELL)
                .stroke(Stroke::new(1.0_f32, BORDER))
                .corner_radius(CornerRadius::ZERO)
                .inner_margin(Margin::same(9))
                .show(ui, |ui| {
                    let iw = (right_w - 20.0).max(80.0);
                    let ih = (body_h - 20.0).max(56.0);
                    ui.spacing_mut().item_spacing.y = 3.0;
                    ui.set_min_size(Vec2::new(iw, ih));
                    ui.label(RichText::new("RELIEF FEED").font(mono_font(10.4)).color(TEXT_MID));
                    egui::ScrollArea::vertical()
                        .id_salt("always_visible_relief_v8")
                        .max_height((ih - 20.0).max(36.0))
                        .show(ui, |ui| {
                            ui.set_min_width(iw);
                            if relief_markers.is_empty() {
                                ui.label(RichText::new("NO EVENTS").font(mono_font(10.8)).color(TEXT_DIM));
                            } else {
                                for rm in relief_markers.iter().rev().take(10) {
                                    let col = if rm.is_loop_alarm() {
                                        COL_TURB
                                    } else {
                                        match rm.tier {
                                            1 => COL_AROUSAL,
                                            2 => COL_VALENCE,
                                            3 => COL_NULL,
                                            4 => COL_KILL,
                                            _ => COL_LEASE,
                                        }
                                    };
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 8.0;
                                        ui.label(RichText::new(format!("T{}", rm.tier)).font(mono_font(10.8)).color(col));
                                        ui.add(egui::Label::new(RichText::new(rm.short_summary()).font(mono_font(10.8)).color(TEXT_HI)).truncate())
                                            .on_hover_text(rm.short_summary());
                                    });
                                }
                            }
                        });
                });
        });
    });
}

/// Sleek 2-Zone Hybrid Neural Architecture Profiler:
/// Top Zone: Smooth Glowing Area Ridge Plot (179-Emotion Probe Accuracy across L00–L39 + QSA Phase Bands + Active Steered L2 Laser Needles)
/// Bottom Zone: 10-Block Hybrid Hardware Bus (`10 × [3×GDN + 1×QSA]`) with Live-Tap LEDs & Instant Hover Telemetry!
fn draw_3d_cortex_spine(ui: &mut egui::Ui, atlas: &AtlasData, steering: &SteeringState, pulse: f32, size: Vec2) {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter_at(rect);

    p.rect_filled(rect, CornerRadius::ZERO, BG_WELL);
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);
    paint_hud_corners(&p, rect, COL_VALENCE, 10.0);

    let pl = 44.0_f32;
    let pr = 44.0_f32;
    let pt = 28.0_f32;
    let bus_h = (rect.height() * 0.28).clamp(44.0, 68.0);
    let pb = bus_h + 16.0;
    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + pl, rect.top() + pt),
        Pos2::new(rect.right() - pr, (rect.bottom() - pb).max(rect.top() + pt + 56.0)),
    );
    if plot.width() < 100.0 || plot.height() < 48.0 {
        return;
    }

    let step_x = plot.width() / 39.0;
    let x_for = |i: usize| -> f32 { plot.left() + i as f32 * step_x };
    let is_null = steering.label.to_ascii_lowercase().contains("null");
    let steer_col = if is_null { COL_NULL } else { COL_VALENCE };
    let ceil_l2 = steering.max_l2_ceiling.max(12.0);
    let max_l2 = steering.layer_l2_norms.values().copied().fold(ceil_l2 * 1.12, f32::max);

    let hover_layer: Option<usize> = resp.hover_pos().and_then(|hp| {
        if hp.x >= plot.left() - 6.0 && hp.x <= plot.right() + 6.0 && hp.y >= plot.top() && hp.y <= rect.bottom() - 4.0 {
            Some((((hp.x - plot.left()) / step_x).round() as isize).clamp(0, 39) as usize)
        } else {
            None
        }
    });

    // Subtle vertical QSA Softmax Attention phase bands (L03, L07, ..., L39) so the 4-layer heartbeat reads effortlessly!
    for &ql in &QSA_LAYERS {
        let qx = x_for(ql);
        let bw = (step_x * 0.92).max(4.0);
        let qr = Rect::from_min_max(
            Pos2::new((qx - bw * 0.5).max(plot.left()), plot.top()),
            Pos2::new((qx + bw * 0.5).min(plot.right()), plot.bottom()),
        );
        p.rect_filled(qr, CornerRadius::ZERO, tint(COL_NULL, 20));
        p.line_segment(
            [Pos2::new(qx, plot.top()), Pos2::new(qx, plot.bottom())],
            Stroke::new(0.6_f32, tint(COL_NULL, 65)),
        );
    }

    // The right-hand L2 scale and ceiling only mean something while a vector is loaded.
    let l2_live = !steering.layer_l2_norms.is_empty();
    // Horizontal reference gridlines + Left Y-axis (0%..100%) + Right Y-axis (Steered L2)
    for k in 0..=4 {
        let frac = k as f32 / 4.0;
        let gy = plot.bottom() - frac * plot.height();
        p.line_segment(
            [Pos2::new(plot.left(), gy), Pos2::new(plot.right(), gy)],
            Stroke::new(if k == 0 { 1.0_f32 } else { 0.6_f32 }, if k == 0 { BORDER_HI } else { GRID_DIM }),
        );
        p.text(
            Pos2::new(plot.left() - 6.0, gy),
            Align2::RIGHT_CENTER,
            format!("{}%", k * 25),
            mono_font(9.5),
            TEXT_DIM,
        );
        if l2_live && (k == 0 || k == 2 || k == 4) {
            p.text(
                Pos2::new(plot.right() + 6.0, gy),
                Align2::LEFT_CENTER,
                format!("{:.0}", max_l2 * frac),
                mono_font(9.5),
                steer_col,
            );
        }
    }
    p.rect_stroke(plot, CornerRadius::ZERO, Stroke::new(0.95_f32, BORDER), StrokeKind::Inside);

    // Build smooth 40-layer accuracy curve & layered glowing area fill (zero boxy bar jungle!)
    let mut raw_pts = Vec::with_capacity(40);
    for i in 0..40 {
        let acc = atlas.layer_179_stats.get(i).map(|s| s.val_179_top5.clamp(0.02, 1.0)).unwrap_or(0.35);
        raw_pts.push(Pos2::new(x_for(i), plot.bottom() - acc * plot.height()));
    }
    let smooth = catmull_rom(&raw_pts, 4);
    if smooth.len() >= 2 {
        // Multi-band translucent gradient fill under smooth curve
        for i in 1..smooth.len() {
            let a = smooth[i - 1];
            let b = smooth[i];
            let mid_y = (a.y + b.y) * 0.5;
            let h_frac = ((plot.bottom() - mid_y) / plot.height()).clamp(0.0, 1.0);
            let top_c = tint(COL_VALENCE, (10.0 + h_frac * 44.0) as u8);
            p.add(Shape::convex_polygon(
                vec![a, b, Pos2::new(b.x, plot.bottom()), Pos2::new(a.x, plot.bottom())],
                top_c,
                Stroke::NONE,
            ));
        }
        p.add(Shape::line(
            smooth.clone(),
            Stroke::new(5.5_f32, tint(COL_VALENCE, 34)),
        ));
        p.add(Shape::line(smooth, Stroke::new(2.0_f32, COL_VALENCE)));
    }

    // Crisp node markers on QSA checkpoints & peak highlight layers
    for i in 0..40 {
        let pt = raw_pts[i];
        let is_qsa = QSA_LAYERS.contains(&i);
        let is_hov = hover_layer == Some(i);
        if is_hov {
            p.line_segment([Pos2::new(pt.x, plot.top()), Pos2::new(pt.x, plot.bottom())], Stroke::new(1.1_f32, tint(TEXT_HI, 165)));
            p.rect_filled(Rect::from_center_size(pt, Vec2::splat(10.0)), CornerRadius::ZERO, tint(COL_VALENCE, 70));
            p.rect_filled(Rect::from_center_size(pt, Vec2::splat(6.0)), CornerRadius::ZERO, TEXT_HI);
        } else if is_qsa {
            p.add(Shape::convex_polygon(
                vec![Pos2::new(pt.x, pt.y - 3.8), Pos2::new(pt.x + 3.8, pt.y), Pos2::new(pt.x, pt.y + 3.8), Pos2::new(pt.x - 3.8, pt.y)],
                COL_NULL,
                Stroke::new(0.8_f32, BG_VOID),
            ));
        } else if i == 10 || i == 21 || i == 27 {
            p.rect_filled(Rect::from_center_size(pt, Vec2::splat(4.5)), CornerRadius::ZERO, COL_AROUSAL);
        }
    }

    // Active Steered L2 Laser Needles (rendered ONLY on actively steered layers so intervention pops instantly!)
    for i in 0..40 {
        if let Some(&lv) = steering.layer_l2_norms.get(&format!("L{i}")) {
            if lv > 0.0 {
                let lx = x_for(i);
                let sy = plot.bottom() - (lv / max_l2).clamp(0.0, 1.0) * plot.height();
                let nw = (step_x * 0.42).clamp(4.0, 10.0);
                let nr = Rect::from_min_max(Pos2::new(lx - nw * 0.5, sy), Pos2::new(lx + nw * 0.5, plot.bottom()));
                p.rect_filled(
                    nr,
                    CornerRadius::ZERO,
                    tint(steer_col, (155.0 + pulse * 85.0) as u8),
                );
                p.rect_stroke(nr, CornerRadius::ZERO, Stroke::new(1.0_f32, steer_col), StrokeKind::Inside);
                p.line_segment([Pos2::new(nr.left() - 2.0, sy), Pos2::new(nr.right() + 2.0, sy)], Stroke::new(2.2_f32, TEXT_HI));
                let gal = p.layout_no_wrap(format!("{lv:.1}"), mono_font(9.8), TEXT_HI);
                let lr = Align2::CENTER_BOTTOM.anchor_size(Pos2::new(lx, sy - 5.0), gal.size() + Vec2::new(6.0, 0.0));
                p.rect_filled(lr, CornerRadius::ZERO, tint(BG_WELL, 225));
                p.galley(Pos2::new(lr.left() + 3.0, lr.top()), gal, TEXT_HI);
            }
        }
    }

    // Steered MAX L2 Ceiling dashed hairline
    if l2_live {
        let ceil_y = plot.bottom() - (ceil_l2 / max_l2).clamp(0.0, 1.0) * plot.height();
        p.add(Shape::dashed_line(
            &[Pos2::new(plot.left(), ceil_y), Pos2::new(plot.right(), ceil_y)],
            Stroke::new(1.0_f32, tint(COL_KILL, 145)),
            5.0,
            4.0,
        ));
        p.text(Pos2::new(plot.right() - 5.0, ceil_y - 3.0), Align2::RIGHT_BOTTOM, format!("L2 MAX {ceil_l2:.0}"), mono_font(9.2), COL_KILL);
    }

    // ── BOTTOM ZONE: 10-BLOCK HYBRID HARDWARE BUS (10 × [GDN · GDN · GDN · QSA]) ──
    let bus_top = plot.bottom() + 8.0;
    let bus_bot = rect.bottom() - 8.0;
    let bus_rect = Rect::from_min_max(Pos2::new(plot.left(), bus_top), Pos2::new(plot.right(), bus_bot));
    let blk_gap = 4.0_f32;
    let blk_w = ((bus_rect.width() - blk_gap * 9.0) / 10.0).max(20.0);

    for blk in 0..10 {
        let bx0 = bus_rect.left() + blk as f32 * (blk_w + blk_gap);
        let bx1 = if blk == 9 { bus_rect.right() } else { bx0 + blk_w };
        let br = Rect::from_min_max(Pos2::new(bx0, bus_rect.top()), Pos2::new(bx1, bus_rect.bottom()));
        p.rect_filled(br, CornerRadius::ZERO, BG_PANEL);
        p.rect_stroke(br, CornerRadius::ZERO, Stroke::new(0.85_f32, BORDER), StrokeKind::Inside);

        let hdr_h = 13.0_f32;
        p.text(
            Pos2::new(br.center().x, br.top() + hdr_h * 0.5 + 0.5),
            Align2::CENTER_CENTER,
            if blk_w >= 44.0 { format!("L{:02}–{:02}", blk * 4, blk * 4 + 3) } else { format!("{:02}", blk * 4) },
            mono_font(9.0),
            TEXT_DIM,
        );

        let tile_gap = 2.0_f32;
        let tw = ((br.width() - 6.0 - tile_gap * 3.0) / 4.0).max(3.0);
        let tile_top = br.top() + hdr_h + 2.0;
        let tile_bot = (br.bottom() - 4.0).max(tile_top + 10.0);

        for slot in 0..4 {
            let li = blk * 4 + slot;
            let tx0 = br.left() + 3.0 + slot as f32 * (tw + tile_gap);
            let tx1 = if slot == 3 { br.right() - 3.0 } else { tx0 + tw };
            let tr = Rect::from_min_max(Pos2::new(tx0, tile_top), Pos2::new(tx1, tile_bot));

            let is_qsa = slot == 3;
            let is_tap = TAP_LAYERS.contains(&li);
            let is_hov = hover_layer == Some(li);
            let is_steered = steering.layer_l2_norms.get(&format!("L{li}")).copied().unwrap_or(0.0) > 0.0;

            let base_col = if is_steered {
                steer_col
            } else if is_qsa {
                COL_NULL
            } else {
                COL_DECK
            };
            let alpha = if is_hov {
                195
            } else if is_steered {
                (140.0 + pulse * 70.0) as u8
            } else if is_qsa {
                76
            } else {
                38
            };
            p.rect_filled(tr, CornerRadius::ZERO, tint(base_col, alpha));
            p.rect_stroke(
                tr,
                CornerRadius::ZERO,
                Stroke::new(if is_hov || is_steered { 1.2_f32 } else { 0.7_f32 }, if is_hov { TEXT_HI } else { base_col }),
                StrokeKind::Inside,
            );
            if is_tap {
                let pip = (tw * 0.42).clamp(3.0, 5.0);
                p.rect_filled(Rect::from_center_size(Pos2::new(tr.center().x, tr.top() + 5.0), Vec2::splat(pip)), CornerRadius::ZERO, COL_ENTROPY);
            }
            if tr.height() >= 22.0 && tw >= 16.0 {
                p.text(
                    Pos2::new(tr.center().x, tr.bottom() - 6.0),
                    Align2::CENTER_CENTER,
                    format!("{li}"),
                    mono_font(8.4),
                    if is_hov || is_steered { TEXT_HI } else { TEXT_MID },
                );
            }
        }
    }

    // Top rail: legend at rest, layer readout while hovering (one slot, so the two can never collide).
    let ly = rect.top() + 14.0;
    if let Some(il) = hover_layer {
        let kind = if QSA_LAYERS.contains(&il) { "QSA softmax attention" } else if il == 1 { "GDN gated delta-net + PLE" } else { "GDN gated delta-net" };
        let mut info = format!("L{il:02} {kind}");
        if let Some(s) = atlas.layer_179_stats.get(il) {
            info.push_str(&format!(" · top-5 {:.1}% · rV {:.2} rA {:.2}", s.val_179_top5 * 100.0, s.va_val_r_v, s.va_val_r_a));
        }
        if TAP_LAYERS.contains(&il) {
            info.push_str(" · live tap");
        }
        if let Some(v) = steering.layer_l2_norms.get(&format!("L{il}")) {
            info.push_str(&format!(" · steered L2 {v:.2}"));
        }
        text_fit(&p, Pos2::new(plot.left(), ly), Align2::LEFT_CENTER, &info, mono_font(10.4), TEXT_HI, plot.width());
    } else {
        let mut lx = plot.left();
        for (col, lbl) in [(COL_DECK, "GDN ×30"), (COL_NULL, "QSA ×10"), (COL_ENTROPY, "LIVE TAP ×22")] {
            let gal = p.layout_no_wrap(lbl.to_string(), mono_font(10.0), TEXT_DIM);
            let w = gal.size().x + 24.0;
            if lx + w > plot.right() {
                break;
            }
            p.rect_filled(Rect::from_center_size(Pos2::new(lx + 3.0, ly), Vec2::splat(6.0)), CornerRadius::ZERO, col);
            p.galley(Pos2::new(lx + 10.0, ly - gal.size().y * 0.5), gal, TEXT_DIM);
            lx += w;
        }
    }
}

/// Unspoken Inner-Thought Panel — Empirically Calibrated Live Narration + Expandable Formed Thoughts Tray + Running Token Log
#[allow(clippy::too_many_arguments)]
fn draw_inner_thought_panel(
    ui: &mut egui::Ui,
    latest: Option<&TelemetryEvent>,
    smoother: &VisualSmoother,
    wave: &[Arc<TelemetryEvent>],
    coherent_thoughts: &[CoherentThought],
    think_ignition_events: &[u64],
    total_events: u64,
    demo_mode: bool,
    naming: NamingMode,
    thoughts_tray_open: bool,
    token_log_open: bool,
    body_h: f32,
    id_suffix: &str,
) {
    let (left_w, right_w, stacked) = well_split(ui, 0.56, 600.0);
    let body_h = if stacked { 330.0 } else { body_h };

    let top_l10 = latest.and_then(|e| e.state.top5_l10.first()).map(|x| (x.emotion.as_str(), x.score));
    let top_l10_2 = latest.and_then(|e| e.state.top5_l10.get(1)).map(|x| (x.emotion.as_str(), x.score));
    let top_l20 = latest.and_then(|e| e.state.top3_l20.first()).map(|x| (x.emotion.as_str(), x.score));
    let top_l20_2 = latest.and_then(|e| e.state.top3_l20.get(1)).map(|x| (x.emotion.as_str(), x.score));
    let top_l39 = latest.and_then(|e| e.state.top3_l39.first()).map(|x| (x.emotion.as_str(), x.score));
    let top_l39_2 = latest.and_then(|e| e.state.top3_l39.get(1)).map(|x| (x.emotion.as_str(), x.score));

    // Empirically calibrated thresholds: real live cosine projections sit in [-0.12, +0.12], demo in [-0.45, +0.45]
    let smooth_th = if demo_mode { 0.22 } else { 0.038 };
    let filter_th = if demo_mode { 0.42 } else { 0.075 };
    let bar_scale = if demo_mode {
        0.70_f32
    } else {
        wave.iter()
            .rev()
            .take(120)
            .map(|e| e.inner_thought.suppression_gap)
            .fold(0.12_f32, f32::max)
            * 1.15
    };

    wells(ui, stacked, |ui| {
        ui.spacing_mut().item_spacing = Vec2::ZERO;

        // LEFT: 3-Depth Non-Output Hidden Activations (L10 -> L20 -> L39) + Holding-Back Meter + Activation Diff Log & Strict <think> Tray
        ui.allocate_ui_with_layout(Vec2::new(left_w, body_h), egui::Layout::top_down(egui::Align::Min), |ui| {
            Frame::new()
                .fill(BG_WELL)
                .stroke(Stroke::new(1.0_f32, BORDER))
                .corner_radius(CornerRadius::ZERO)
                .inner_margin(Margin::same(10))
                .show(ui, |ui| {
                    let iw = (left_w - 22.0).max(120.0);
                    let ih = (body_h - 22.0).max(140.0);
                    ui.set_min_size(Vec2::new(iw, ih));

                    // Top Painted Block: 3-Depth Non-Output Activation Cards (L10 -> L20 -> L39) + Holding-Back Bar
                    let top_h = 110.0_f32;
                    let (t_rect, _) = ui.allocate_exact_size(Vec2::new(iw, top_h), Sense::hover());
                    let p = ui.painter_at(t_rect);

                    let x0 = t_rect.left();
                    let x1 = t_rect.right();
                    let mut y = t_rect.top();

                    let card_gap = 6.0;
                    let st_ev = latest.map(|e| &e.state);
                    let cw = ((x1 - x0 - card_gap * 2.0) / 3.0).floor().max(64.0);
                    let ch = 72.0_f32;
                    let va = |f: fn(&crate::types::NeuralState) -> (f32, f32)| st_ev.map(f).unwrap_or((0.0, 0.0));
                    let cards = [
                        ("L10 EARLY", top_l10, top_l10_2, va(|s| (s.v_10, s.a_10)), COL_L10),
                        ("L20 MID", top_l20, top_l20_2, va(|s| (s.v_20, s.a_20)), COL_DECK),
                        ("L39 SURFACE", top_l39, top_l39_2, va(|s| (s.v_39, s.a_39)), COL_LEASE),
                    ];
                    let pct = |s: f32| format!("{:.0}%", (s * 100.0).clamp(0.0, 99.0));
                    for (i, (hdr, e1, e2, (v, a), accent)) in cards.into_iter().enumerate() {
                        let cx = x0 + i as f32 * (cw + card_gap);
                        let cr = Rect::from_min_max(Pos2::new(cx, y), Pos2::new(if i == 2 { x1 } else { cx + cw }, y + ch));
                        p.rect_filled(cr, CornerRadius::ZERO, BG_PANEL);
                        p.rect_stroke(cr, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);
                        p.rect_filled(Rect::from_min_max(cr.left_top(), Pos2::new(cr.left() + 2.0, cr.bottom())), CornerRadius::ZERO, accent);
                        let (l, rt) = (cr.left() + 9.0, cr.right() - 7.0);
                        text_pair(&p, l, rt, cr.top() + 5.0, hdr, mono_font(9.6), TEXT_DIM, &e1.map(|x| pct(x.1)).unwrap_or_default(), mono_font(9.6), TEXT_MID);
                        let name = e1.map(|x| x.0.to_ascii_uppercase()).unwrap_or_else(|| "—".into());
                        text_fit(&p, Pos2::new(l, cr.top() + 19.0), Align2::LEFT_TOP, &name, display_font(12.4), TEXT_HI, rt - l);
                        if let Some((n2, s2)) = e2 {
                            text_pair(&p, l, rt, cr.top() + 36.0, n2, mono_font(9.6), TEXT_DIM, &pct(s2), mono_font(9.6), TEXT_DIM);
                        }
                        text_pair(&p, l, rt, cr.bottom() - 17.0, &format!("V{v:+.2}"), mono_font(9.8), TEXT_MID, &format!("A{a:+.2}"), mono_font(9.8), TEXT_MID);
                    }
                    y += ch + 8.0;

                    let gap_val = smoother.supp_gap;
                    let (gap_lbl, gap_col) = if latest.is_none() {
                        ("", TEXT_DIM)
                    } else if gap_val > filter_th {
                        ("FILTERED", COL_TURB)
                    } else if gap_val > smooth_th {
                        ("SMOOTHED", COL_AROUSAL)
                    } else {
                        ("OPEN", COL_LEASE)
                    };
                    text_pair(
                        &p,
                        x0,
                        x1,
                        y,
                        &format!("HOLDING BACK {gap_val:.3}  {gap_lbl}"),
                        mono_font(10.8),
                        gap_col,
                        &format!("ΔA {:+.3} · ΔV {:+.3}", smoother.aro_damp, smoother.val_shift),
                        mono_font(10.4),
                        TEXT_DIM,
                    );
                    y += 18.0;

                    let bar_r = Rect::from_min_max(Pos2::new(x0, y), Pos2::new(x1, (y + 12.0).min(t_rect.bottom())));
                    paint_diagonal_hatch_bar(&p, bar_r, (gap_val / bar_scale.max(0.08)).clamp(0.0, 1.0), gap_col);

                    ui.add_space(6.0);
                    let rem_h = (ui.available_height() - 4.0).max(52.0);
                    let (log_h, tray_h) = match (token_log_open, thoughts_tray_open) {
                        (true, true) => {
                            let lh = (rem_h * 0.62).floor().max(72.0);
                            (lh, (rem_h - lh - 6.0).floor().max(48.0))
                        }
                        (true, false) => (rem_h, 0.0),
                        (false, true) => (0.0, rem_h),
                        (false, false) => (0.0, 0.0),
                    };

                    // 1) PRIMARY: NON-OUTPUT HIDDEN LAYER ACTIVATION DIFFS (L10 -> L20 -> L39 + Silent L10·N277!)
                    if token_log_open && log_h >= 40.0 {
                        Frame::new()
                            .fill(BG_PANEL)
                            .stroke(Stroke::new(1.0_f32, BORDER))
                            .corner_radius(CornerRadius::ZERO)
                            .inner_margin(Margin::symmetric(8, 6))
                            .show(ui, |ui| {
                                let fih = (log_h - 14.0).max(26.0);
                                ui.set_min_size(Vec2::new(ui.available_width(), fih));
                                egui::ScrollArea::vertical()
                                    .id_salt(format!("inner_thought_running_feed_{id_suffix}"))
                                    .max_height(fih)
                                    .show(ui, |ui| {
                                        ui.set_min_width(ui.available_width());
                                        // Prioritize tokens where hidden L10/L20 state diverged from L39 surface OR silent N277 fired!
                                        let mut feed_items: Vec<&Arc<TelemetryEvent>> = wave
                                            .iter()
                                            .rev()
                                            .filter(|e| {
                                                let e10 = e.state.top5_l10.first().map(|x| x.emotion.as_str());
                                                let e20 = e.state.top3_l20.first().map(|x| x.emotion.as_str());
                                                let e39 = e.state.top3_l39.first().map(|x| x.emotion.as_str());
                                                e.inner_thought.suppression_gap > smooth_th
                                                    || e.champions.L10_N277.z.abs() > 1.2
                                                    || (e20.is_some() && e39.is_some() && e20 != e39)
                                                    || (e10.is_some() && e39.is_some() && e10 != e39)
                                            })
                                            .take(120)
                                            .collect();
                                        if feed_items.is_empty() && !wave.is_empty() {
                                            feed_items = wave.iter().rev().take(48).collect();
                                        }

                                        if feed_items.is_empty() {
                                            ui.label(
                                                RichText::new("NO TOKENS")
                                                    .font(mono_font(10.8))
                                                    .color(TEXT_DIM),
                                            );
                                        } else {
                                            let wide_mode = iw > 620.0;
                                            for ev in feed_items {
                                                let e10 = ev.state.top5_l10.first().map(|x| x.emotion.as_str()).unwrap_or("--");
                                                let e20 = ev.state.top3_l20.first().map(|x| x.emotion.as_str()).unwrap_or("--");
                                                let e39 = ev.state.top3_l39.first().map(|x| x.emotion.as_str()).unwrap_or("--");
                                                let n277 = ev.champions.L10_N277.z;
                                                let (tag, col) = if ev.inner_thought.suppression_gap > filter_th {
                                                    ("FILTER", COL_TURB)
                                                } else if ev.inner_thought.suppression_gap > smooth_th {
                                                    ("SHIFT ", COL_AROUSAL)
                                                } else if n277.abs() > 1.2 {
                                                    ("SILENT", COL_NULL)
                                                } else {
                                                    ("DEPTH ", COL_L10)
                                                };
                                                // Tag carries the colour; the depth path stays monochrome and column-aligned.
                                                let up = str::to_ascii_uppercase;
                                                let path = if wide_mode {
                                                    format!(
                                                        "{:<14} → {:<14} → {:<14} gap {:.3}  ΔV {:+.3}  N277 {:+.1}σ",
                                                        up(e10), up(e20), up(e39), ev.inner_thought.suppression_gap, ev.inner_thought.valence_shift, n277,
                                                    )
                                                } else {
                                                    format!("{:.3}  {} → {} → {}", ev.inner_thought.suppression_gap, up(e10), up(e20), up(e39))
                                                };
                                                let mut job = LayoutJob::default();
                                                for (txt, c) in [(format!("{:>4} ", ev.n_gen), TEXT_DIM), (format!("{tag} "), col), (path, TEXT_MID)] {
                                                    job.append(&txt, 0.0, TextFormat { font_id: mono_font(10.4), color: c, ..Default::default() });
                                                }
                                                ui.add(egui::Label::new(job).truncate());
                                            }
                                        }
                                    });
                            });
                    }

                    // 2) SECONDARY: STRICT <THINK> REASONING TRACES (only actual <think> blocks, NEVER spoken output!)
                    if thoughts_tray_open && tray_h >= 44.0 {
                        ui.add_space(if token_log_open { 6.0 } else { 0.0 });
                        Frame::new()
                            .fill(BG_PANEL)
                            .stroke(Stroke::new(1.0_f32, BORDER))
                            .corner_radius(CornerRadius::ZERO)
                            .inner_margin(Margin::symmetric(9, 7))
                            .show(ui, |ui| {
                                let tih = (tray_h - 16.0).max(32.0);
                                ui.set_min_size(Vec2::new(ui.available_width(), tih));
                                egui::ScrollArea::vertical()
                                    .id_salt(format!("formed_thoughts_tray_{id_suffix}"))
                                    .max_height(tih)
                                    .show(ui, |ui| {
                                        ui.set_min_width(ui.available_width());
                                        if coherent_thoughts.is_empty() {
                                            ui.label(
                                                RichText::new("NO <THINK> BLOCKS")
                                                    .font(mono_font(10.6))
                                                    .color(TEXT_DIM),
                                            );
                                        } else {
                                            for th in coherent_thoughts.iter().rev() {
                                                                                                let resp = Frame::new()
                                                    .fill(BG_WELL)
                                                    .stroke(Stroke::new(0.85_f32, BORDER))
                                                    .corner_radius(CornerRadius::ZERO)
                                                    .inner_margin(Margin::symmetric(10, 7))
                                                    .show(ui, |ui| {
                                                        ui.set_min_width(ui.available_width());
                                                        let live_sfx = if th.in_progress { " · forming" } else { "" };
                                                        let title_txt = format!("#{} · {}{}", th.id, th.kind, live_sfx);
                                                        ui.add(
                                                            egui::Label::new(
                                                                RichText::new(title_txt)
                                                                    .font(mono_font(10.4))
                                                                    .color(COL_L10),
                                                            )
                                                            .truncate(),
                                                        );
                                                        ui.add(
                                                            egui::Label::new(
                                                                RichText::new(format!(
                                                                    "L20 {} → L39 {} · peak gap {:.3} · {} tok",
                                                                    th.dominant_internal,
                                                                    th.dominant_surface,
                                                                    th.peak_gap,
                                                                    th.token_count,
                                                                ))
                                                                .font(mono_font(10.0))
                                                                .color(TEXT_DIM),
                                                            )
                                                            .truncate(),
                                                        );
                                                        ui.add_space(3.0);
                                                        let body_txt = if th.in_progress {
                                                            format!("{}▍", th.text)
                                                        } else {
                                                            th.text.clone()
                                                        };
                                                        ui.add(
                                                            egui::Label::new(
                                                                RichText::new(body_txt)
                                                                    .font(mono_font(11.8))
                                                                    .color(TEXT_HI),
                                                            )
                                                            .wrap(),
                                                        );
                                                    });
                                                let r = resp.response.rect;
                                                ui.painter().rect_filled(
                                                    Rect::from_min_max(r.left_top(), Pos2::new(r.left() + 2.0, r.bottom())),
                                                    CornerRadius::ZERO,
                                                    COL_L10,
                                                );
                                                ui.add_space(5.0);
                                            }
                                        }
                                    });
                            });
                    }
                });
        });

        ui.add_space(WELL_GAP);

        // RIGHT: Emotional Brakes & Private Feeling Neurons (Plain-English Names + What Each Does!)
        let (r_rect, _) = ui.allocate_exact_size(Vec2::new(right_w, body_h), Sense::hover());
        let rp = ui.painter_at(r_rect);
        rp.rect_filled(r_rect, CornerRadius::ZERO, BG_WELL);
        rp.rect_stroke(r_rect, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);

        let rx0 = r_rect.left() + 12.0;
        let rx1 = r_rect.right() - 12.0;
        let mut ry = r_rect.top() + 10.0;

        // Compact <think> vs SPOKEN Master Switch + Ignition Strip (Whole-Brain v4 verified!)
        let v4 = latest.map(|e| &e.whole_brain_v4);
        let sw_val = smoother.think_switch;
        let think_exp = v4.map(|x| x.L12_E076_think_expert).unwrap_or(false);
        let spoke_exp = v4.map(|x| x.L03_E158_spoken_expert).unwrap_or(false);
        let recent_ig = think_ignition_events
            .last()
            .map(|&ev_i| total_events.saturating_sub(ev_i) <= 6)
            .unwrap_or(false);

        let sw_box = Rect::from_min_max(Pos2::new(rx0, ry), Pos2::new(rx1, ry + 54.0));
        rp.rect_filled(sw_box, CornerRadius::ZERO, BG_PANEL);
        rp.rect_stroke(
            sw_box,
            CornerRadius::ZERO,
            Stroke::new(1.0_f32, if recent_ig { COL_INERTIA } else { BORDER }),
            StrokeKind::Inside,
        );
        let sx0 = sw_box.left() + 8.0;
        let sx1 = sw_box.right() - 8.0;
        // Principled empirical midpoint between <think> mean (+2.304) and SPOKEN mean (-0.492) is +0.91!
        let in_think_sw = sw_val > 0.91;
        let sw_badge_txt = if recent_ig {
            "◆ </think>"
        } else if in_think_sw {
            "<THINK>"
        } else {
            "SPOKEN"
        };
        let sw_badge_col = if recent_ig { COL_INERTIA } else if in_think_sw { COL_L10 } else { COL_LEASE };
        let sw_hdr = match naming {
            NamingMode::Measurement => "L39·N189 ACTIVATION SWITCH",
            NamingMode::Interpretation => "THINK → SPEAK SWITCH",
            NamingMode::Dual => "L39·N189 THINK → SPEAK SWITCH",
        };
        text_pair(
            &rp,
            sx0,
            sx1,
            sw_box.top() + 6.0,
            sw_hdr,
            mono_font(10.8),
            TEXT_HI,
            &format!("{sw_badge_txt} {sw_val:+.2}"),
            mono_font(10.4),
            sw_badge_col,
        );
        // Bipolar switch gauge (-1.5 spoken ... +3.2 think)
        let sbar = Rect::from_min_max(Pos2::new(sx0, sw_box.top() + 23.0), Pos2::new(sx1, sw_box.top() + 32.0));
        rp.rect_filled(sbar, CornerRadius::ZERO, BG_CTRL);
        rp.rect_stroke(sbar, CornerRadius::ZERO, Stroke::new(0.8_f32, BORDER), StrokeKind::Inside);
        let zero_x = sbar.left() + sbar.width() * 0.34;
        rp.line_segment([Pos2::new(zero_x, sbar.top()), Pos2::new(zero_x, sbar.bottom())], Stroke::new(1.1_f32, BORDER_HI));
        let sw_pos = ((sw_val + 1.5) / 4.7).clamp(0.0, 1.0);
        let tip_x = sbar.left() + sbar.width() * sw_pos;
        let (fx0, fx1) = if tip_x >= zero_x { (zero_x, tip_x) } else { (tip_x, zero_x) };
        rp.rect_filled(
            Rect::from_min_max(Pos2::new(fx0, sbar.top() + 1.5), Pos2::new(fx1, sbar.bottom() - 1.5)),
            CornerRadius::ZERO,
            if in_think_sw { COL_L10 } else { COL_LEASE },
        );
        // Bottom expert LEDs: measured text_pair so L12 & L03 NEVER collide even at 1080px!
        let led_y = sw_box.bottom() - 15.0;
        rp.rect_filled(
            Rect::from_center_size(Pos2::new(sx0 + 4.0, led_y + 5.5), Vec2::splat(6.0)),
            CornerRadius::ZERO,
            if think_exp { COL_L10 } else { BG_CTRL },
        );
        text_pair(
            &rp,
            sx0 + 11.0,
            sx1,
            led_y,
            &format!("L12·E076 think {}", if think_exp { "ON" } else { "idle" }),
            mono_font(10.1),
            if think_exp { COL_L10 } else { TEXT_DIM },
            &format!("L03·E158 speak {}", if spoke_exp { "ON" } else { "idle" }),
            mono_font(10.1),
            if spoke_exp { COL_LEASE } else { TEXT_DIM },
        );
        ry = sw_box.bottom() + 9.0;

        let brk_hdr = match naming {
            NamingMode::Measurement => "DAMPENER & SILENT NEURONS",
            NamingMode::Interpretation => "EMOTIONAL BRAKES & PRIVATE",
            NamingMode::Dual => "BRAKES & PRIVATE NEURONS",
        };
        text_pair(
            &rp,
            rx0,
            rx1,
            ry,
            brk_hdr,
            mono_font(10.4),
            TEXT_MID,
            "±3σ",
            mono_font(10.0),
            TEXT_DIM,
        );
        ry += 19.0;

        let meters: [(&str, &str, &str, &str, usize); 4] = [
            ("L13·N321", "GDN FFN (opp-write)", "primary calm brake", "Pushes back against strong internal emotion before output", 14),
            ("L15·N071", "QSA FFN (opp-write)", "attention stress brake", "Softens negative tension during attention mixing", 10),
            ("L32·N423", "GDN FFN (opp-write)", "final tone smoother", "Spikes at the </think> exit to dampen raw energy before speech", 15),
            ("L10·N277", "GDN FFN (~0 write)", "private feeling neuron", "Fires strongly inside but almost never leaks into words", 16),
        ];
        let avail_m_h = (r_rect.bottom() - ry - 10.0).max(110.0);
        let row_step = (avail_m_h / 4.0).clamp(28.0, 34.0);
        for (coord, meas_sub, role, note, z_idx) in meters {
            let z = smoother.champ_z[z_idx];
            let strong = z.abs() > 0.7;
            let row_lbl = match naming {
                NamingMode::Measurement => format!("{coord}  {meas_sub}"),
                NamingMode::Interpretation => role.to_string(),
                NamingMode::Dual => format!("{coord}  {role}"),
            };
            text_pair(&rp, rx0, rx1, ry, &row_lbl, mono_font(10.6), if strong { TEXT_HI } else { TEXT_MID }, &format!("{z:+.2}σ"), mono_font(10.6), if strong { TEXT_HI } else { TEXT_DIM });
            bipolar_bar(&rp, Rect::from_min_max(Pos2::new(rx0, ry + 16.0), Pos2::new(rx1, ry + 23.0)), z / 3.0, COL_VALENCE);
            ui.interact(Rect::from_min_max(Pos2::new(rx0, ry), Pos2::new(rx1, ry + row_step)), ui.id().with((id_suffix, coord)), Sense::hover())
                .on_hover_text(format!("{coord} ({meas_sub}) — {note}"));
            ry += row_step;
        }

        // RESPONSIVE DATA EXPANSION: When resized taller, unlock live Emotional Filter History Timeline!
        if r_rect.bottom() - ry >= 74.0 {
            ry += 4.0;
            chart_caption(&rp, rx0, rx1, ry, "HOLDING BACK", &[(COL_AROUSAL, "gap"), (COL_L10, "ΔA damping")]);
            ry += 18.0;

            let chart_r = Rect::from_min_max(Pos2::new(rx0, ry), Pos2::new(rx1, r_rect.bottom() - 10.0));
            rp.rect_filled(chart_r, CornerRadius::ZERO, BG_PANEL);
            rp.rect_stroke(chart_r, CornerRadius::ZERO, Stroke::new(0.85_f32, GRID_DIM), StrokeKind::Inside);
            let tail = vis_tail(wave, (chart_r.width() / 3.5) as usize, 40);
            if tail.len() >= 2 {
                let tn = tail.len();
                let max_gap = tail.iter().map(|e| e.inner_thought.suppression_gap).fold(if demo_mode { 0.70_f32 } else { 0.12_f32 }, f32::max);
                let max_damp = tail.iter().map(|e| e.inner_thought.arousal_damping.abs()).fold(if demo_mode { 0.45_f32 } else { 0.08_f32 }, f32::max);
                let mut gpts = Vec::with_capacity(tn);
                let mut dpts = Vec::with_capacity(tn);
                let (mut think_from, mut think_bands) = (None::<f32>, Vec::<(f32, f32)>::new());
                for (i, ev) in tail.iter().enumerate() {
                    let sx = chart_r.left() + 4.0 + (i as f32 / (tn - 1) as f32) * (chart_r.width() - 8.0);
                    let gy = chart_r.bottom() - 4.0 - (ev.inner_thought.suppression_gap / max_gap).clamp(0.0, 1.0) * (chart_r.height() - 10.0);
                    let dy = chart_r.center().y - (ev.inner_thought.arousal_damping / max_damp).clamp(-1.0, 1.0) * (chart_r.height() * 0.42);
                    gpts.push(Pos2::new(sx, gy));
                    dpts.push(Pos2::new(sx, dy));
                    // Extend one shared band per <think> block instead of stacking per-token slivers.
                    match (effective_in_think(ev), think_from) {
                        (true, None) => think_from = Some(sx),
                        (false, Some(x)) => {
                            think_bands.push((x, sx));
                            think_from = None;
                        }
                        _ => {}
                    }
                }
                if let Some(x) = think_from {
                    think_bands.push((x, chart_r.right() - 4.0));
                }
                for (bx0, bx1) in think_bands {
                    rp.rect_filled(Rect::from_x_y_ranges(bx0..=bx1, chart_r.top() + 1.0..=chart_r.bottom() - 1.0), CornerRadius::ZERO, tint(COL_L10, 24));
                }
                rp.add(Shape::line(dpts, Stroke::new(1.4_f32, COL_L10)));
                rp.add(Shape::line(gpts, Stroke::new(1.6_f32, COL_AROUSAL)));
            }
        }
    });
}

/// Thought Broadcast Channels (Global Workspace 4-Stream HC) & L18 Sparse Value / Candidate RPE Monitor
fn draw_global_workspace_panel(
    ui: &mut egui::Ui,
    latest: Option<&TelemetryEvent>,
    smoother: &VisualSmoother,
    wave: &[Arc<TelemetryEvent>],
    naming: NamingMode,
    body_h: f32,
) {
    let (left_w, right_w, stacked) = well_split(ui, 0.50, 560.0);
    let body_h = if stacked { 250.0 } else { body_h };

    let ws = latest.map(|e| &e.workspace);
    let rpe = latest.map(|e| &e.rpe);

    wells(ui, stacked, |ui| {
        ui.spacing_mut().item_spacing = Vec2::ZERO;

        // LEFT: 4 Parallel Thought Highways (C0..C3) + Plain-English Sync & Ignition Narration
        let (l_rect, _) = ui.allocate_exact_size(Vec2::new(left_w, body_h), Sense::hover());
        let p = ui.painter_at(l_rect);
        p.rect_filled(l_rect, CornerRadius::ZERO, BG_WELL);
        p.rect_stroke(l_rect, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);

        let x0 = l_rect.left() + 12.0;
        let x1 = l_rect.right() - 12.0;
        let mut y = l_rect.top() + 10.0;

        let l21_ig = ws.map(|w| w.l21_ignition).unwrap_or(0.0);
        let ignited = l21_ig > 1.08;
        let ws_hdr = match naming {
            NamingMode::Measurement => "4-STREAM HC (C0–C3)",
            NamingMode::Interpretation => "THOUGHT HIGHWAYS",
            NamingMode::Dual => "HC C0–C3 · WORKSPACE",
        };
        text_pair(
            &p,
            x0,
            x1,
            y,
            ws_hdr,
            mono_font(10.8),
            TEXT_HI,
            &format!("{} {l21_ig:.2}×", if ignited { "◆ L21 IGNITION" } else { "L21 STEADY" }),
            mono_font(10.4),
            if ignited { COL_AROUSAL } else { TEXT_DIM },
        );
        y += 21.0;

        let l21_norms = ws.map(|w| w.l21_norms).unwrap_or([0.0; 4]);
        let l39_norms = ws.map(|w| w.l39_norms).unwrap_or([0.0; 4]);
        let c1_share = ws.map(|w| w.c1_share_l39).unwrap_or(0.25);

        let col_gap = 14.0;
        let cw = ((x1 - x0 - col_gap) * 0.5).floor();
        let stream_lbls = ["C0", "C1★", "C2", "C3"];

        // Cap bar height at crisp 24px so resizing taller unlocks the live Stream Sync & Ignition Timeline!
        let reserve_bottom = if body_h >= 230.0 { 72.0 } else { 8.0 };
        let bh = ((l_rect.bottom() - y - reserve_bottom - 20.0) / 4.0).clamp(18.0, 25.0);

        for (col_idx, (hdr, norms, coh, max_n)) in [
            ("L21 HUB".to_string(), l21_norms, smoother.l21_coh, 28.0_f32),
            (format!("L39 OUT · C1 {:.0}%", c1_share * 100.0), l39_norms, smoother.l39_coh, 150.0_f32),
        ]
        .into_iter()
        .enumerate()
        {
            let cx0 = x0 + col_idx as f32 * (cw + col_gap);
            let cx1 = cx0 + cw;
            let mut cy = y;
            text_pair(
                &p,
                cx0,
                cx1,
                cy,
                &hdr,
                mono_font(10.4),
                TEXT_MID,
                &format!("sync {:.0}%", (coh * 100.0).clamp(0.0, 100.0)),
                mono_font(10.4),
                TEXT_HI,
            );
            cy += 19.0;

            for s in 0..4 {
                let lbl_w = 28.0;
                let val_w = 40.0;
                let br = Rect::from_min_size(Pos2::new(cx0 + lbl_w, cy), Vec2::new((cw - lbl_w - val_w - 6.0).max(36.0), bh - 5.0));
                p.text(Pos2::new(cx0, br.center().y), Align2::LEFT_CENTER, stream_lbls[s], mono_font(10.4), if s == 1 { TEXT_HI } else { TEXT_DIM });
                p.rect_filled(br, CornerRadius::ZERO, BG_CTRL);
                let fw = ((norms[s] / max_n).clamp(0.0, 1.0) * br.width()).max(2.0);
                p.rect_filled(Rect::from_min_max(br.min, Pos2::new(br.left() + fw, br.bottom())), CornerRadius::ZERO, if s == 1 { COL_VALENCE } else { COL_DECK });
                p.text(Pos2::new(cx1, br.center().y), Align2::RIGHT_CENTER, format!("{:5.1}", norms[s]), mono_font(10.4), TEXT_HI);
                cy += bh;
            }
        }

        // Taller panes unlock the sync timeline below the meters.
        let cursor_y = y + 19.0 + bh * 4.0 + 6.0;
        if l_rect.bottom() - 10.0 - cursor_y >= 52.0 {
            chart_caption(&p, x0, x1, cursor_y, "STREAM SYNC", &[(COL_AROUSAL, "L21"), (COL_NULL, "L39")]);
            let tr = Rect::from_min_max(Pos2::new(x0, cursor_y + 17.0), Pos2::new(x1, l_rect.bottom() - 10.0));
            p.rect_filled(tr, CornerRadius::ZERO, BG_PANEL);
            p.rect_stroke(tr, CornerRadius::ZERO, Stroke::new(0.85_f32, GRID_DIM), StrokeKind::Inside);
            let tail = vis_tail(wave, (tr.width() / 3.5) as usize, 40);
            if tail.len() >= 2 {
                let tn = tail.len();
                let mut p21 = Vec::with_capacity(tn);
                let mut p39 = Vec::with_capacity(tn);
                for (i, ev) in tail.iter().enumerate() {
                    let sx = tr.left() + 4.0 + (i as f32 / (tn - 1) as f32) * (tr.width() - 8.0);
                    let y21 = tr.bottom() - 4.0 - (ev.workspace.l21_coherence / 0.72).clamp(0.0, 1.0) * (tr.height() - 10.0);
                    let y39 = tr.bottom() - 4.0 - (ev.workspace.l39_coherence / 0.72).clamp(0.0, 1.0) * (tr.height() - 10.0);
                    p21.push(Pos2::new(sx, y21));
                    p39.push(Pos2::new(sx, y39));
                }
                p.add(Shape::line(p39, Stroke::new(1.8_f32, COL_NULL)));
                p.add(Shape::line(p21, Stroke::new(1.8_f32, COL_AROUSAL)));
            }
        }

        ui.add_space(WELL_GAP);

        // RIGHT: Live Reward & Surprise Monitor ("Dopamine" Signal · Layer 18, 29 Sparse Neurons)
        let (r_rect, _) = ui.allocate_exact_size(Vec2::new(right_w, body_h), Sense::hover());
        let rp = ui.painter_at(r_rect);
        rp.rect_filled(r_rect, CornerRadius::ZERO, BG_WELL);
        rp.rect_stroke(r_rect, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);

        let rx0 = r_rect.left() + 12.0;
        let rx1 = r_rect.right() - 12.0;
        let mut ry = r_rect.top() + 10.0;

        let nnz = rpe.map(|x| x.nnz).unwrap_or(29);
        let rlayer = rpe.map(|x| x.layer).unwrap_or(18);
        let rpe_hdr = match naming {
            NamingMode::Measurement => format!("L{rlayer} SPARSE VALUE PROBE"),
            NamingMode::Interpretation => format!("DOPAMINE / REWARD PREDICTION (L{rlayer})"),
            NamingMode::Dual => format!("L{rlayer} SPARSE VALUE · DOPAMINE / RPE"),
        };
        text_pair(&rp, rx0, rx1, ry, &rpe_hdr, mono_font(10.8), TEXT_HI, &format!("{nnz} coords"), mono_font(10.0), TEXT_DIM);
        ui.interact(Rect::from_min_max(Pos2::new(rx0, ry), Pos2::new(rx1, ry + 40.0)), ui.id().with("rpe_note"), Sense::hover()).on_hover_text(
            "Sparse linear value read-out at L18. The dopamine / reward-prediction reading is a candidate interpretation, not a proven mechanism.",
        );
        ry += 20.0;

        let val_v = smoother.rpe_val;
        let del_v = smoother.rpe_delta;
        let (surp_lbl, del_col) = if del_v > 0.045 {
            ("▲ ABOVE EXPECTED", COL_ENTROPY)
        } else if del_v < -0.045 {
            ("▼ BELOW EXPECTED", COL_TURB)
        } else {
            ("STEADY", TEXT_DIM)
        };

        text_pair(
            &rp,
            rx0,
            rx1,
            ry,
            &format!("VALUE {val_v:+.2}"),
            display_font(13.2),
            TEXT_HI,
            &format!("{surp_lbl}  δ {del_v:+.2}"),
            mono_font(10.6),
            del_col,
        );
        ry += 22.0;

        bipolar_bar(&rp, Rect::from_min_max(Pos2::new(rx0, ry), Pos2::new(rx1, ry + 8.0)), del_v / 0.45, COL_ENTROPY);
        ry += 17.0;

        // Waveform history scales with width; tall panes also list the largest recent spikes.
        let floor_y = r_rect.bottom() - 10.0;
        let show_spikes_log = floor_y - ry >= 190.0;
        let spike_log_h = if show_spikes_log { ((floor_y - ry) * 0.38).clamp(80.0, 180.0) } else { 0.0 };
        let sp_bottom = if show_spikes_log { floor_y - spike_log_h - 25.0 } else { floor_y };
        let tail = vis_tail(wave, ((rx1 - rx0) / 4.2) as usize, 48);
        chart_caption(&rp, rx0, rx1, ry, &format!("LAST {} TOK", tail.len()), &[(COL_RPE, "value"), (COL_ENTROPY, "δ+"), (COL_TURB, "δ−")]);
        ry += 17.0;
        let sp_r = Rect::from_min_max(Pos2::new(rx0, ry), Pos2::new(rx1, sp_bottom.max(ry + 30.0)));
        rp.rect_filled(sp_r, CornerRadius::ZERO, BG_PANEL);
        rp.rect_stroke(sp_r, CornerRadius::ZERO, Stroke::new(0.85_f32, GRID_DIM), StrokeKind::Inside);
        rp.line_segment([Pos2::new(sp_r.left(), sp_r.center().y), Pos2::new(sp_r.right(), sp_r.center().y)], Stroke::new(0.75_f32, BORDER));

        if tail.len() >= 2 {
            let tn = tail.len();
            let mv = tail.iter().map(|e| e.rpe.value.abs()).fold(0.45_f32, f32::max);
            let md = tail.iter().map(|e| e.rpe.delta.abs()).fold(0.22_f32, f32::max);
            let mut vpts = Vec::with_capacity(tn);
            for (i, ev) in tail.iter().enumerate() {
                let sx = sp_r.left() + 4.0 + (i as f32 / (tn - 1) as f32) * (sp_r.width() - 8.0);
                let sy = sp_r.center().y - (ev.rpe.value / mv).clamp(-1.0, 1.0) * (sp_r.height() * 0.42);
                vpts.push(Pos2::new(sx, sy));
                let dh = (ev.rpe.delta / md).clamp(-1.0, 1.0) * (sp_r.height() * 0.42);
                let dc = if dh >= 0.0 {
                    tint(COL_ENTROPY, 125)
                } else {
                    tint(COL_TURB, 140)
                };
                rp.line_segment([Pos2::new(sx, sp_r.center().y), Pos2::new(sx, sp_r.center().y - dh)], Stroke::new(1.6_f32, dc));
            }
            rp.add(Shape::line(vpts, Stroke::new(2.0_f32, COL_RPE)));
        }

        if show_spikes_log {
            let log_top = sp_r.bottom() + 8.0;
            chart_caption(&rp, rx0, rx1, log_top, "SPIKES |δ| ≥ 0.08", &[]);
            let lr = Rect::from_min_max(Pos2::new(rx0, log_top + 17.0), Pos2::new(rx1, floor_y));
            rp.rect_filled(lr, CornerRadius::ZERO, BG_PANEL);
            rp.rect_stroke(lr, CornerRadius::ZERO, Stroke::new(0.85_f32, GRID_DIM), StrokeKind::Inside);
            let max_rows = ((lr.height() - 10.0) / 16.0).floor().max(1.0) as usize;
            let mut sy = lr.top() + 5.0;
            let mut shown = 0usize;
            for ev in wave.iter().rev() {
                if ev.rpe.delta.abs() < 0.08 {
                    continue;
                }
                let tok = ev.token.trim().replace('\n', " ");
                let tok_disp = if tok.is_empty() { "·".to_string() } else { format!("\"{tok}\"") };
                let (sym, col) = if ev.rpe.delta >= 0.0 { ("▲", COL_ENTROPY) } else { ("▼", COL_TURB) };
                let emo = ev.state.top5_l27.first().map(|x| x.emotion.as_str()).unwrap_or("--");
                let head = text_fit(&rp, Pos2::new(lr.left() + 8.0, sy), Align2::LEFT_TOP, &format!("{sym} {:+.2}", ev.rpe.delta), mono_font(10.4), col, 80.0);
                let line = format!("{:<14} value {:+.2}  {emo}", tok_disp, ev.rpe.value);
                text_pair(&rp, head.right() + 10.0, lr.right() - 8.0, sy, &line, mono_font(10.4), TEXT_MID, &format!("#{}", ev.n_gen), mono_font(10.4), TEXT_DIM);
                sy += 16.0;
                shown += 1;
                if shown >= max_rows {
                    break;
                }
            }
            if shown == 0 {
                rp.text(Pos2::new(lr.left() + 8.0, sy), Align2::LEFT_TOP, "NONE", mono_font(10.4), TEXT_DIM);
            }
        }
    });
}

/// Stage 2 Verified Memory Refresh Gates (GDN z-gates) & Spotlight Attention Heads (QSA)
/// Plain-English descriptions + Responsive Data-Expansion Timeline when resized taller!
fn draw_stage2_gates_panel(
    ui: &mut egui::Ui,
    smoother: &VisualSmoother,
    wave: &[Arc<TelemetryEvent>],
    naming: NamingMode,
    body_h: f32,
) {
    let (left_w, right_w, stacked) = well_split(ui, 0.54, 560.0);
    let body_h = if stacked { 200.0 } else { body_h };

    wells(ui, stacked, |ui| {
        ui.spacing_mut().item_spacing = Vec2::ZERO;

        // LEFT: 5 Verified GDN Memory Refresh Gates (post-QSA GDN+0 refresh hubs + pure arousal gates)
        let (l_rect, _) = ui.allocate_exact_size(Vec2::new(left_w, body_h), Sense::hover());
        let p = ui.painter_at(l_rect);
        p.rect_filled(l_rect, CornerRadius::ZERO, BG_WELL);
        p.rect_stroke(l_rect, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);

        let x0 = l_rect.left() + 12.0;
        let x1 = l_rect.right() - 12.0;
        let mut y = l_rect.top() + 10.0;

        let z_hdr = match naming {
            NamingMode::Measurement => "GDN Z-GATE CHANNELS",
            NamingMode::Interpretation => "MEMORY-REFRESH GATES",
            NamingMode::Dual => "GDN Z-GATES · REFRESH",
        };
        text_pair(&p, x0, x1, y, z_hdr, mono_font(10.8), TEXT_HI, "87K FDR", mono_font(10.0), TEXT_DIM);
        y += 20.0;

        // (coordinate, meas_stat, short role, hover note, smoother slot)
        let z_rows: [(&str, &str, &str, &str, usize); 5] = [
            ("L16·Z2133", "sel_v +0.57", "warmth · +V #1", "Refreshes pleasant mood right after QSA L15", 0),
            ("L20·Z3871", "sel_v −0.55", "tension · −V #1", "Carries stress / negative valence after QSA L19", 1),
            ("L21·Z1530", "sel_v +0.51", "mood hub · +V", "Positive valence boost at the L21 ignition hub", 2),
            ("L36·Z2640", "sel_a +0.37", "energy · pure +A", "Tracks pure arousal with ~0 mood bias", 3),
            ("L21·Z1333", "sel_a −0.33", "quiet · pure −A", "Tracks pure calm with ~0 mood bias", 4),
        ];
        let row_step = ((l_rect.bottom() - y - 6.0) / 5.0).clamp(28.0, 36.0);
        for (coord, meas_stat, role, note, idx) in z_rows {
            let val = smoother.s2_z[idx];
            let lbl = match naming {
                NamingMode::Measurement => format!("{coord}  {meas_stat}"),
                NamingMode::Interpretation => role.to_string(),
                NamingMode::Dual => format!("{coord}  {role}"),
            };
            text_pair(&p, x0, x1, y, &lbl, mono_font(10.6), TEXT_MID, &format!("{val:+.2}"), mono_font(10.8), TEXT_HI);
            bipolar_bar(&p, Rect::from_min_max(Pos2::new(x0, y + 16.0), Pos2::new(x1, y + 23.0)), val / 2.2, COL_VALENCE);
            ui.interact(Rect::from_min_max(Pos2::new(x0, y), Pos2::new(x1, y + row_step)), ui.id().with(coord), Sense::hover())
                .on_hover_text(format!("{coord} ({meas_stat}) — {note}"));
            y += row_step;
        }

        // Taller panes unlock the gate timeline.
        if l_rect.bottom() - y >= 72.0 {
            y += 2.0;
            chart_caption(&p, x0, x1, y, "GATE TRACE", &[(COL_VALENCE, "Z2133 warmth"), (COL_AROUSAL, "Z2640 energy")]);
            y += 17.0;
            let tr = Rect::from_min_max(Pos2::new(x0, y), Pos2::new(x1, l_rect.bottom() - 10.0));
            p.rect_filled(tr, CornerRadius::ZERO, BG_PANEL);
            p.rect_stroke(tr, CornerRadius::ZERO, Stroke::new(0.85_f32, GRID_DIM), StrokeKind::Inside);
            p.line_segment([Pos2::new(tr.left(), tr.center().y), Pos2::new(tr.right(), tr.center().y)], Stroke::new(0.7_f32, BORDER));
            let tail = vis_tail(wave, (tr.width() / 3.5) as usize, 40);
            if tail.len() >= 2 {
                let tn = tail.len();
                let mut pv = Vec::with_capacity(tn);
                let mut pa = Vec::with_capacity(tn);
                for (i, ev) in tail.iter().enumerate() {
                    let sx = tr.left() + 4.0 + (i as f32 / (tn - 1) as f32) * (tr.width() - 8.0);
                    pv.push(Pos2::new(sx, tr.center().y - (ev.stage2.L16_Z2133 / 2.2).clamp(-1.0, 1.0) * (tr.height() * 0.42)));
                    pa.push(Pos2::new(sx, tr.center().y - (ev.stage2.L36_Z2640 / 2.2).clamp(-1.0, 1.0) * (tr.height() * 0.42)));
                }
                p.add(Shape::line(pa, Stroke::new(1.7_f32, COL_AROUSAL)));
                p.add(Shape::line(pv, Stroke::new(1.9_f32, COL_VALENCE)));
            }
        }

        ui.add_space(WELL_GAP);

        // RIGHT: 3 Headline Spotlight Attention Heads (QSA) + Responsive Attention History Chart
        let (r_rect, _) = ui.allocate_exact_size(Vec2::new(right_w, body_h), Sense::hover());
        let rp = ui.painter_at(r_rect);
        rp.rect_filled(r_rect, CornerRadius::ZERO, BG_WELL);
        rp.rect_stroke(r_rect, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);

        let rx0 = r_rect.left() + 12.0;
        let rx1 = r_rect.right() - 12.0;
        let mut ry = r_rect.top() + 10.0;

        let q_hdr = match naming {
            NamingMode::Measurement => "QSA SPARSE-ATTN HEADS",
            NamingMode::Interpretation => "SPOTLIGHT ATTENTION HEADS",
            NamingMode::Dual => "QSA SPOTLIGHT HEADS",
        };
        text_pair(&rp, rx0, rx1, ry, q_hdr, mono_font(10.8), TEXT_HI, "V 128/160 · A 34/160", mono_font(10.0), TEXT_DIM);
        ui.interact(Rect::from_min_max(Pos2::new(rx0, ry), Pos2::new(rx1, ry + 16.0)), ui.id().with("qsa_note"), Sense::hover()).on_hover_text(
            "Stage 2, 62,911 content tokens. QSA heads spotlight context; GDN+0 z-gates refresh mood.",
        );
        ry += 20.0;

        let q_rows: [(&str, &str, &str, &str, usize, Color32); 3] = [
            ("L07·H13", "sel_v −0.17", "stress · −V #1", "Early head scanning for tension and friction", 0, COL_TURB),
            ("L11·H06", "sel_a +0.10", "energy · pure +A", "Tracks urgency / intensity with zero mood bias", 1, COL_AROUSAL),
            ("L23·H06", "sel_v +0.14", "warmth · +V #1", "Late positive-valence broadcast head", 2, COL_LEASE),
        ];
        let q_step = ((r_rect.bottom() - ry - 6.0) / 3.0).clamp(28.0, 36.0);
        for (coord, meas_stat, role, note, idx, accent) in q_rows {
            let norm = smoother.s2_qsa[idx];
            let lbl = match naming {
                NamingMode::Measurement => format!("{coord}  {meas_stat}"),
                NamingMode::Interpretation => role.to_string(),
                NamingMode::Dual => format!("{coord}  {role}"),
            };
            text_pair(&rp, rx0, rx1, ry, &lbl, mono_font(10.6), TEXT_MID, &format!("{norm:.2}"), mono_font(10.8), TEXT_HI);
            let mr = Rect::from_min_max(Pos2::new(rx0, ry + 16.0), Pos2::new(rx1, ry + 23.0));
            rp.rect_filled(mr, CornerRadius::ZERO, BG_CTRL);
            let fw = ((norm / 3.2).clamp(0.0, 1.0) * mr.width()).max(2.0);
            rp.rect_filled(Rect::from_min_size(mr.min, Vec2::new(fw, mr.height())), CornerRadius::ZERO, accent);
            ui.interact(Rect::from_min_max(Pos2::new(rx0, ry), Pos2::new(rx1, ry + q_step)), ui.id().with(coord), Sense::hover())
                .on_hover_text(format!("{coord} ({meas_stat}) — {note}"));
            ry += q_step;
        }

        if r_rect.bottom() - ry >= 66.0 {
            chart_caption(&rp, rx0, rx1, ry + 2.0, "HEAD TRACE", &[(COL_TURB, "L07"), (COL_AROUSAL, "L11"), (COL_LEASE, "L23")]);
            let cr = Rect::from_min_max(Pos2::new(rx0, ry + 19.0), Pos2::new(rx1, r_rect.bottom() - 10.0));
            rp.rect_filled(cr, CornerRadius::ZERO, BG_PANEL);
            rp.rect_stroke(cr, CornerRadius::ZERO, Stroke::new(0.85_f32, GRID_DIM), StrokeKind::Inside);
            let tail = vis_tail(wave, (cr.width() / 3.5) as usize, 40);
            if tail.len() >= 2 {
                let tn = tail.len();
                let mut p7 = Vec::with_capacity(tn);
                let mut p11 = Vec::with_capacity(tn);
                let mut p23 = Vec::with_capacity(tn);
                for (i, ev) in tail.iter().enumerate() {
                    let sx = cr.left() + 4.0 + (i as f32 / (tn - 1) as f32) * (cr.width() - 8.0);
                    p7.push(Pos2::new(sx, cr.bottom() - 4.0 - (ev.stage2.L07_H13 / 3.2).clamp(0.0, 1.0) * (cr.height() - 10.0)));
                    p11.push(Pos2::new(sx, cr.bottom() - 4.0 - (ev.stage2.L11_H06 / 3.2).clamp(0.0, 1.0) * (cr.height() - 10.0)));
                    p23.push(Pos2::new(sx, cr.bottom() - 4.0 - (ev.stage2.L23_H06 / 3.2).clamp(0.0, 1.0) * (cr.height() - 10.0)));
                }
                rp.add(Shape::line(p7, Stroke::new(1.6_f32, COL_TURB)));
                rp.add(Shape::line(p11, Stroke::new(1.6_f32, COL_AROUSAL)));
                rp.add(Shape::line(p23, Stroke::new(1.8_f32, COL_LEASE)));
            }
        }

    });
}

/// Renders a standardized Dual-Naming epistemic evidence hover card pulled from `telemetry_champions_v4.json`.
fn render_instrument_hover(
    ui: &mut egui::Ui,
    atlas: &AtlasData,
    reg_id: &str,
    fallback_meas: &str,
    fallback_interp: &str,
    fallback_ev: &str,
) {
    ui.set_max_width(420.0);
    if let Some(meta) = atlas.instruments.get(reg_id) {
        let status_col = if meta.epistemic_status.contains("causal") {
            COL_LEASE
        } else if meta.epistemic_status.contains("fdr") || meta.epistemic_status.contains("verified") {
            COL_VALENCE
        } else {
            COL_AROUSAL
        };
        ui.horizontal(|ui| {
            ui.label(RichText::new(&meta.id).font(display_font(12.2)).color(TEXT_HI));
            ui.label(RichText::new(format!("[{}]", meta.epistemic_status)).font(mono_font(10.2)).color(status_col));
        });
        if !meta.sse_path.is_empty() {
            ui.label(RichText::new(format!("SSE KEY: {}", meta.sse_path)).font(mono_font(9.8)).color(TEXT_DIM));
        }
        ui.separator();
        ui.label(RichText::new(format!("MEASUREMENT:    {}", meta.measurement_label)).font(mono_font(11.0)).color(COL_VALENCE));
        ui.label(RichText::new(format!("INTERPRETATION: {}", meta.interpretation_label)).font(mono_font(11.0)).color(COL_AROUSAL));
        if !meta.evidence_summary.is_empty() {
            ui.add_space(4.0);
            ui.label(RichText::new(format!("EVIDENCE: {}", meta.evidence_summary)).font(mono_font(10.5)).color(TEXT_MID));
        }
    } else {
        ui.label(RichText::new(reg_id).font(display_font(12.0)).color(TEXT_HI));
        ui.separator();
        ui.label(RichText::new(format!("MEASUREMENT:    {fallback_meas}")).font(mono_font(11.0)).color(COL_VALENCE));
        ui.label(RichText::new(format!("INTERPRETATION: {fallback_interp}")).font(mono_font(11.0)).color(COL_AROUSAL));
        if !fallback_ev.is_empty() {
            ui.add_space(4.0);
            ui.label(RichText::new(format!("EVIDENCE: {fallback_ev}")).font(mono_font(10.5)).color(TEXT_MID));
        }
    }
}

/// Whole-Brain v4: GDN Recurrent Half-Life (τ½, log10) + Live Directed 11-Layer Causal Signal-Flow Diagram
/// & `</think>` Phase-Transition Dual Oscillograph (Co-Test #2 Verified!).
#[allow(clippy::too_many_arguments)]
fn draw_mood_inertia_and_circuit_panel(
    ui: &mut egui::Ui,
    atlas: &AtlasData,
    latest: Option<&TelemetryEvent>,
    smoother: &VisualSmoother,
    wave: &[Arc<TelemetryEvent>],
    think_ignition_events: &[u64],
    total_events: u64,
    last_ignition_l21_coh: f32,
    naming: NamingMode,
    pulse: f32,
    body_h: f32,
) {
    let (left_w, right_w, stacked) = well_split(ui, 0.44, 620.0);
    let body_h = if stacked { 310.0 } else { body_h };

    wells(ui, stacked, |ui| {
        ui.spacing_mut().item_spacing = Vec2::ZERO;

        // ── LEFT: GDN RECURRENT HALF-LIFE (LOG10 τ½ IN TOKENS) ──
        let (l_rect, l_resp) = ui.allocate_exact_size(Vec2::new(left_w, body_h), Sense::hover());
        let p = ui.painter_at(l_rect);
        p.rect_filled(l_rect, CornerRadius::ZERO, BG_WELL);
        p.rect_stroke(l_rect, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);

        let x0 = l_rect.left() + 12.0;
        let x1 = l_rect.right() - 12.0;
        let mut y = l_rect.top() + 10.0;
        let lw = x1 - x0;

        let lh_hdr = match naming {
            NamingMode::Measurement => "GDN RECURRENT τ½",
            NamingMode::Interpretation => "MOOD MEMORY PERSISTENCE",
            NamingMode::Dual => "GDN τ½ · CAND. MOOD INERTIA",
        };
        text_pair(&p, x0, x1, y, lh_hdr, mono_font(10.8), TEXT_HI, "tokens · × baseline", mono_font(10.0), TEXT_DIM);
        ui.interact(Rect::from_min_max(Pos2::new(x0, y), Pos2::new(x1, y + 16.0)), ui.id().with("tau_law"), Sense::hover()).on_hover_text(
            "τ½ = tokens to 50% decay.\nHead-count ratios: 3.25× lengthen under +V (338 vs 104, 442 FDR); 2.84× shorten under +A (88 vs 31).",
        );
        y += 20.0;

        let heads: [(&str, &str, &str, f32, usize); 5] = [
            ("L10_H13_TAU", "L10·H13 GDN τ½", "Vigilant Suspicion", 901.3, 0),
            ("L08_H30_TAU", "L08·H30 GDN τ½", "Compassionate Gratitude", 566.4, 1),
            ("L24_H19_TAU", "L24·H19 GDN τ½", "Joy / Arousal Alert", 422.3, 2),
            ("L20_H30_TAU", "L20·H30 GDN τ½", "Peaceful Contentment", 242.2, 3),
            ("L12_H16_TAU", "L12·H16 GDN τ½", "#1 Valence τ½ Modulator", 6.2, 4),
        ];

        let avail_h = (l_rect.bottom() - y - 10.0).max(120.0);
        let row_step = (avail_h / 5.0).clamp(28.0, 42.0);
        let mut hovered_head: Option<(&str, &str, &str)> = None;
        for (reg_id, meas, interp, base_tau, idx) in heads {
            let row_rect = Rect::from_min_size(Pos2::new(x0, y), Vec2::new(lw, row_step));
            if l_resp.hover_pos().map(|hp| row_rect.contains(hp)).unwrap_or(false) {
                hovered_head = Some((reg_id, meas, interp));
                p.rect_filled(row_rect.expand2(Vec2::new(4.0, 0.0)), CornerRadius::ZERO, BG_CTRL);
            }
            let cur_tau = smoother.tau[idx].max(0.0);
            let ratio = if base_tau > 0.01 && cur_tau > 0.01 { cur_tau / base_tau } else { 1.0 };
            let tau_str = if cur_tau >= 1000.0 {
                format!("{:.1}k  {:.2}×", cur_tau / 1000.0, ratio)
            } else {
                format!("{:.1}  {:.2}×", cur_tau, ratio)
            };
            let head_coord = meas.split(' ').next().unwrap_or(meas);
            let lbl = match naming {
                NamingMode::Measurement => meas.to_string(),
                NamingMode::Interpretation => format!("{interp} ({head_coord})"),
                NamingMode::Dual => format!("{head_coord} · {interp}"),
            };
            text_pair(
                &p,
                x0,
                x1,
                y,
                &lbl,
                mono_font(10.6),
                TEXT_HI,
                &tau_str,
                mono_font(10.3),
                if ratio > 1.2 { COL_LEASE } else if ratio < 0.78 { COL_TURB } else { TEXT_MID },
            );
            let br = Rect::from_min_max(Pos2::new(x0, y + 16.0), Pos2::new(x1, y + 23.0));
            p.rect_filled(br, CornerRadius::ZERO, BG_CTRL);
            let fw = (tau_log_frac(cur_tau) * br.width()).max(2.0);
            p.rect_filled(Rect::from_min_max(br.min, Pos2::new(br.left() + fw, br.bottom())), CornerRadius::ZERO, COL_INERTIA);
            let bx = br.left() + (tau_log_frac(base_tau) * br.width());
            p.line_segment([Pos2::new(bx, br.top() - 1.5), Pos2::new(bx, br.bottom() + 1.5)], Stroke::new(1.4_f32, TEXT_HI));
            y += row_step;
        }
        if let Some((rid, m, interp)) = hovered_head {
            l_resp.on_hover_ui(|ui| render_instrument_hover(ui, atlas, rid, m, interp, ""));
        }

        // RESPONSIVE DATA EXPANSION: Unlock live Mood Inertia Half-Life Timeline with tight auto-ranged log y-axis!
        if l_rect.bottom() - y >= 72.0 {
            y += 4.0;
            chart_caption(&p, x0, x1, y, "τ½ TRACE · AUTO-LOG", &[(COL_TURB, "L10"), (COL_LEASE, "L08"), (COL_AROUSAL, "L24")]);
            y += 16.0;
            let tr = Rect::from_min_max(Pos2::new(x0, y), Pos2::new(x1, l_rect.bottom() - 10.0));
            p.rect_filled(tr, CornerRadius::ZERO, BG_PANEL);
            p.rect_stroke(tr, CornerRadius::ZERO, Stroke::new(0.85_f32, GRID_DIM), StrokeKind::Inside);

            let axis_w = 38.0_f32;
            let plot_r = Rect::from_min_max(Pos2::new(tr.left() + axis_w, tr.top() + 3.0), Pos2::new(tr.right() - 4.0, tr.bottom() - 3.0));
            p.line_segment([Pos2::new(plot_r.left(), tr.top()), Pos2::new(plot_r.left(), tr.bottom())], Stroke::new(0.8_f32, BORDER));
            p.line_segment([Pos2::new(plot_r.left(), plot_r.center().y), Pos2::new(plot_r.right(), plot_r.center().y)], Stroke::new(0.6_f32, GRID_DIM));

            let tail = vis_tail(wave, (plot_r.width() / 3.5) as usize, 40);
            let mut log_lo = f32::INFINITY;
            let mut log_hi = f32::NEG_INFINITY;
            for ev in tail {
                let m = &ev.whole_brain_v4.mood_inertia_tau_toks;
                for v in [m.L10_H13_vigilance, m.L08_H30_gratitude, m.L24_H19_joy_aro] {
                    if v > 0.0 {
                        let lv = v.max(1.0).log10();
                        log_lo = log_lo.min(lv);
                        log_hi = log_hi.max(lv);
                    }
                }
            }
            if !log_lo.is_finite() || !log_hi.is_finite() {
                log_lo = 1.5;
                log_hi = 3.5;
            } else {
                let mid = (log_lo + log_hi) * 0.5;
                let half_span = ((log_hi - log_lo) * 0.62).max(0.45);
                log_lo = (mid - half_span).max(0.0);
                log_hi = mid + half_span;
            }
            let fmt_tok = |val: f32| -> String {
                if val >= 10_000.0 {
                    format!("{:.0}k", val / 1000.0)
                } else if val >= 1_000.0 {
                    format!("{:.1}k", val / 1000.0)
                } else {
                    format!("{:.0}", val)
                }
            };
            let hi_lbl = fmt_tok(10.0_f32.powf(log_hi));
            let lo_lbl = fmt_tok(10.0_f32.powf(log_lo));
            text_fit(&p, Pos2::new(tr.left() + 3.0, plot_r.top()), Align2::LEFT_TOP, &hi_lbl, mono_font(9.0), TEXT_DIM, axis_w - 5.0);
            text_fit(&p, Pos2::new(tr.left() + 3.0, plot_r.bottom()), Align2::LEFT_BOTTOM, &lo_lbl, mono_font(9.0), TEXT_DIM, axis_w - 5.0);

            if tail.len() >= 2 && plot_r.width() > 8.0 {
                let tn = tail.len();
                let log_span = (log_hi - log_lo).max(0.5);
                let map_y = |tau: f32| -> f32 {
                    let frac = ((tau.max(1.0).log10() - log_lo) / log_span).clamp(0.0, 1.0);
                    plot_r.bottom() - frac * plot_r.height()
                };
                let mut pv = Vec::with_capacity(tn);
                let mut pg = Vec::with_capacity(tn);
                let mut pj = Vec::with_capacity(tn);
                for (i, ev) in tail.iter().enumerate() {
                    let sx = plot_r.left() + 2.0 + (i as f32 / (tn - 1) as f32) * (plot_r.width() - 4.0);
                    let m = &ev.whole_brain_v4.mood_inertia_tau_toks;
                    pv.push(Pos2::new(sx, map_y(m.L10_H13_vigilance)));
                    pg.push(Pos2::new(sx, map_y(m.L08_H30_gratitude)));
                    pj.push(Pos2::new(sx, map_y(m.L24_H19_joy_aro)));
                }
                p.add(Shape::line(pv, Stroke::new(1.5_f32, COL_TURB)));
                p.add(Shape::line(pg, Stroke::new(1.8_f32, COL_LEASE)));
                p.add(Shape::line(pj, Stroke::new(1.5_f32, COL_AROUSAL)));
            }
        }

        ui.add_space(WELL_GAP);

        // ── RIGHT: LIVE DIRECTED SIGNAL-FLOW CIRCUIT + </think> PHASE-TRANSITION DUAL OSCILLOGRAPH ──
        let (r_rect, r_resp) = ui.allocate_exact_size(Vec2::new(right_w, body_h), Sense::hover());
        let rp = ui.painter_at(r_rect);
        rp.rect_filled(r_rect, CornerRadius::ZERO, BG_WELL);
        rp.rect_stroke(r_rect, CornerRadius::ZERO, Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);

        let rx0 = r_rect.left() + 12.0;
        let rx1 = r_rect.right() - 12.0;
        let rw = rx1 - rx0;
        let mut ry = r_rect.top() + 10.0;

        let rh_hdr = match naming {
            NamingMode::Measurement => "11-LAYER CAUSAL SIGNAL FLOW",
            NamingMode::Interpretation => "11-LAYER CANDIDATE AFFECT CIRCUIT",
            NamingMode::Dual => "11-LAYER CAUSAL CIRCUIT",
        };
        text_pair(&rp, rx0, rx1, ry, rh_hdr, mono_font(10.8), TEXT_HI, "Co-Test #2 ✓", mono_font(10.0), TEXT_DIM);
        ui.interact(Rect::from_min_max(Pos2::new(rx0, ry), Pos2::new(rx1, ry + 16.0)), ui.id().with("cotest"), Sense::hover()).on_hover_text(
            "Co-Test #2: L20 +0.10 → E190 4.17% (sat 3.70% @ 0.15); L16+L20 +0.10 → 5.56% (6.0× vs 0.93% base/NULL); E041 & E155 opposite.",
        );
        ry += 20.0;

        let ch = latest.map(|e| &e.champions);
        let v4 = latest.map(|e| &e.whole_brain_v4);
        let rpe_v = smoother.rpe_val;
        let e190_on = ch.map(|c| c.L21_E190.in_top8).unwrap_or(false);
        let e041_on = ch.map(|c| c.L21_E041.in_top8).unwrap_or(false);
        let e155_on = v4.map(|x| x.L22_E155.in_top8).unwrap_or(false);
        let e101_on = ch.map(|c| c.L27_E101.in_top8).unwrap_or(false);
        let e152_on = v4.map(|x| x.L07_E152.in_top8).unwrap_or(false);

        let e190_lg = ch.map(|c| c.L21_E190.logit).unwrap_or(0.0);
        let e041_lg = ch.map(|c| c.L21_E041.logit).unwrap_or(0.0);
        let e155_lg = v4.map(|x| x.L22_E155.logit).unwrap_or(0.0);
        let e101_lg = ch.map(|c| c.L27_E101.logit).unwrap_or(0.0);
        let e152_lg = v4.map(|x| x.L07_E152.logit).unwrap_or(0.0);

        // Clean Orthogonal 2-Lane Valence Pipeline (NO diagonal spaghetti!) + Dedicated Parallel Arousal Hub Strip
        let bus_gap = 22.0_f32;
        let v_gap = 18.0_f32;
        let nw = ((rw - bus_gap * 2.0) / 3.0).floor().max(68.0);
        let nh = ((body_h * 0.175).clamp(49.0, 56.0)).floor();

        let col_x = [rx0, rx0 + nw + bus_gap, rx0 + (nw + bus_gap) * 2.0];
        let col2_w = (rx1 - col_x[2]).max(56.0);
        let y_top = ry;
        let y_bot = ry + nh + v_gap;
        // L18 sits vertically centered between the +Valence top lane and -Valence bottom lane!
        let r_l18 = Rect::from_min_size(Pos2::new(col_x[0], (y_top + y_bot) * 0.5), Vec2::new(nw, nh));
        let r_e190 = Rect::from_min_size(Pos2::new(col_x[1], y_top), Vec2::new(nw, nh));
        let r_e101 = Rect::from_min_size(Pos2::new(col_x[2], y_top), Vec2::new(col2_w, nh));
        let r_e041 = Rect::from_min_size(Pos2::new(col_x[1], y_bot), Vec2::new(nw, nh));
        let r_e155 = Rect::from_min_size(Pos2::new(col_x[2], y_bot), Vec2::new(col2_w, nh));

        // Orthogonal signal-flow bus routing (clean right-angle T-junction from L18 -> +V / -V lanes!)
        let draw_h_arrow = |a: Pos2, b: Pos2, col: Color32, hot: bool| {
            let stroke = Stroke::new(if hot { 2.0_f32 } else { 1.1_f32 }, if hot { col } else { tint(col, 105) });
            rp.line_segment([a, b], stroke);
            rp.add(Shape::convex_polygon(
                vec![b, Pos2::new(b.x - 5.5, b.y - 3.5), Pos2::new(b.x - 5.5, b.y + 3.5)],
                if hot { col } else { tint(col, 145) },
                Stroke::NONE,
            ));
        };
        let split_x = r_l18.right() + bus_gap * 0.45;
        let l18_mid_y = r_l18.center().y;
        let trunk_hot = rpe_v.abs() > 0.08;
        rp.line_segment(
            [Pos2::new(r_l18.right(), l18_mid_y), Pos2::new(split_x, l18_mid_y)],
            Stroke::new(if trunk_hot { 2.0_f32 } else { 1.1_f32 }, if trunk_hot { COL_RPE } else { BORDER_HI }),
        );
        // Up branch to +Valence lane (L21·E190)
        let pos_hot = rpe_v > 0.08 || e190_on;
        let pos_col = if pos_hot { COL_LEASE } else { tint(COL_LEASE, 105) };
        rp.line_segment([Pos2::new(split_x, l18_mid_y), Pos2::new(split_x, r_e190.center().y)], Stroke::new(if pos_hot { 1.8_f32 } else { 1.1_f32 }, pos_col));
        draw_h_arrow(Pos2::new(split_x, r_e190.center().y), Pos2::new(r_e190.left() - 1.0, r_e190.center().y), COL_LEASE, pos_hot);
        // Down branch to -Valence lane (L21·E041)
        let neg_hot = rpe_v < -0.08 || e041_on;
        let neg_col = if neg_hot { COL_TURB } else { tint(COL_TURB, 105) };
        rp.line_segment([Pos2::new(split_x, l18_mid_y), Pos2::new(split_x, r_e041.center().y)], Stroke::new(if neg_hot { 1.8_f32 } else { 1.1_f32 }, neg_col));
        draw_h_arrow(Pos2::new(split_x, r_e041.center().y), Pos2::new(r_e041.left() - 1.0, r_e041.center().y), COL_TURB, neg_hot);
        // Downstream lane arrows
        draw_h_arrow(Pos2::new(r_e190.right(), r_e190.center().y), Pos2::new(r_e101.left() - 1.0, r_e101.center().y), COL_ENTROPY, e190_on || e101_on);
        draw_h_arrow(Pos2::new(r_e041.right(), r_e041.center().y), Pos2::new(r_e155.left() - 1.0, r_e155.center().y), COL_TURB, e041_on || e155_on);
        // Vertical bipolar push-pull link: L21·E190 <==> L21·E041
        let bip_x = r_e190.center().x;
        let bip_hot = e190_on ^ e041_on;
        let bip_col = if e190_on { COL_LEASE } else if e041_on { COL_TURB } else { BORDER_HI };
        rp.line_segment([Pos2::new(bip_x, r_e190.bottom()), Pos2::new(bip_x, r_e041.top())], Stroke::new(if bip_hot { 2.0_f32 } else { 1.1_f32 }, bip_col));
        rp.add(Shape::convex_polygon(vec![Pos2::new(bip_x, r_e190.bottom() + 1.0), Pos2::new(bip_x - 3.5, r_e190.bottom() + 5.5), Pos2::new(bip_x + 3.5, r_e190.bottom() + 5.5)], COL_LEASE, Stroke::NONE));
        rp.add(Shape::convex_polygon(vec![Pos2::new(bip_x, r_e041.top() - 1.0), Pos2::new(bip_x - 3.5, r_e041.top() - 5.5), Pos2::new(bip_x + 3.5, r_e041.top() - 5.5)], COL_TURB, Stroke::NONE));
        text_fit(&rp, Pos2::new(bip_x + 8.0, (r_e190.bottom() + r_e041.top()) * 0.5), Align2::LEFT_CENTER, "BIPOLAR", mono_font(9.0), TEXT_DIM, rx1 - bip_x - 8.0);

        let state = |on: bool, lg: f32| (if on { "FIRE" } else { "idle" }.to_string(), format!("{lg:+.2}"));
        let nodes: [(Rect, &str, &str, &str, (String, String), f32, bool, Color32); 5] = [
            (r_l18, "L18_RPE", "L18 Sparse Value (29d)", "Dopamine / Reward Value", (format!("V{rpe_v:+.2}"), format!("δ{:+.2}", smoother.rpe_delta)), (rpe_v.abs() / 0.8).clamp(0.05, 1.0), rpe_v.abs() > 0.15, COL_RPE),
            (r_e190, "L21_E190", "L21·E190 MoE Router", "Gratitude (+Valence)", state(e190_on, e190_lg), ((e190_lg + 5.5) / 3.0).clamp(0.05, 1.0), e190_on, COL_LEASE),
            (r_e101, "L27_E101", "L27·E101 QSA Router", "+Valence Amplifier (29×)", state(e101_on, e101_lg), ((e101_lg + 5.5) / 3.0).clamp(0.05, 1.0), e101_on, COL_ENTROPY),
            (r_e041, "L21_E041", "L21·E041 MoE Router", "−Valence Bipolar Mirror", state(e041_on, e041_lg), ((e041_lg + 5.5) / 3.0).clamp(0.05, 1.0), e041_on, COL_TURB),
            (r_e155, "L22_E155", "L22·E155 MoE Router", "−Valence Primary Expert", state(e155_on, e155_lg), ((e155_lg + 5.5) / 3.0).clamp(0.05, 1.0), e155_on, COL_CONSENT),
        ];

        let mut hovered_node: Option<(&str, &str, &str)> = None;
        for (nr, reg_id, meas, interp, metric, fill_frac, active, col) in nodes {
            let is_hov = r_resp.hover_pos().map(|hp| nr.contains(hp)).unwrap_or(false);
            if is_hov {
                hovered_node = Some((reg_id, meas, interp));
            }
            let np = rp.with_clip_rect(nr);
            let bg = if active {
                tint(col, (24.0 + pulse * 18.0) as u8)
            } else {
                BG_PANEL
            };
            np.rect_filled(nr, CornerRadius::ZERO, bg);
            np.rect_stroke(
                nr,
                CornerRadius::ZERO,
                Stroke::new(if is_hov || active { 1.35_f32 } else { 0.9_f32 }, if is_hov { TEXT_HI } else if active { col } else { BORDER }),
                StrokeKind::Inside,
            );
            np.rect_filled(Rect::from_min_max(nr.left_top(), Pos2::new(nr.left() + 3.0, nr.bottom())), CornerRadius::ZERO, col);
            let led_r = Rect::from_min_size(Pos2::new(nr.right() - 11.0, nr.top() + 7.0), Vec2::splat(5.0));
            np.rect_filled(led_r, CornerRadius::ZERO, if active { col } else { BORDER });

            // Coordinate leads; the hover card carries the full measurement and interpretation labels.
            let coord = meas.split(' ').next().unwrap_or(meas);
            let (line1, line2) = match naming {
                NamingMode::Measurement => (coord, meas[coord.len()..].trim_start()),
                NamingMode::Interpretation => (interp, coord),
                NamingMode::Dual => (coord, interp),
            };
            let (nx0, nx1) = (nr.left() + 9.0, nr.right() - 7.0);
            text_fit(&np, Pos2::new(nx0, nr.top() + 4.0), Align2::LEFT_TOP, line1, mono_font(10.6), TEXT_HI, nx1 - nx0 - 8.0);
            text_fit(&np, Pos2::new(nx0, nr.top() + 18.0), Align2::LEFT_TOP, line2, mono_font(9.4), TEXT_DIM, nx1 - nx0);
            text_pair(&np, nx0, nx1, nr.bottom() - 17.0, &metric.0, mono_font(9.6), if active { col } else { TEXT_DIM }, &metric.1, mono_font(9.6), if active { TEXT_HI } else { TEXT_MID });

            let mbar = Rect::from_min_max(Pos2::new(nr.left() + 3.0, nr.bottom() - 3.5), Pos2::new(nr.right() - 1.0, nr.bottom() - 1.0));
            np.rect_filled(mbar, CornerRadius::ZERO, BG_WELL);
            np.rect_filled(
                Rect::from_min_max(mbar.min, Pos2::new(mbar.left() + mbar.width() * fill_frac, mbar.bottom())),
                CornerRadius::ZERO,
                col,
            );
        }

        // Dedicated Parallel Arousal Strip (clearly separate from the valence pipeline!)
        ry = y_bot + nh + 8.0;
        let aro_r = Rect::from_min_size(Pos2::new(rx0, ry), Vec2::new(rw, 24.0));
        let aro_hov = r_resp.hover_pos().map(|hp| aro_r.contains(hp)).unwrap_or(false);
        if aro_hov {
            hovered_node = Some(("L07_E152", "L07·E152 QSA Router", "Independent Arousal Hub"));
        }
        rp.rect_filled(
            aro_r,
            CornerRadius::ZERO,
            if e152_on { tint(COL_AROUSAL, (24.0 + pulse * 18.0) as u8) } else { BG_PANEL },
        );
        rp.rect_stroke(aro_r, CornerRadius::ZERO, Stroke::new(if aro_hov || e152_on { 1.2_f32 } else { 0.85_f32 }, if aro_hov { TEXT_HI } else if e152_on { COL_AROUSAL } else { BORDER }), StrokeKind::Inside);
        rp.rect_filled(Rect::from_min_max(aro_r.left_top(), Pos2::new(aro_r.left() + 3.0, aro_r.bottom())), CornerRadius::ZERO, COL_AROUSAL);
        let aro_lbl = match naming {
            NamingMode::Measurement => "L07·E152 PARALLEL QSA ROUTER",
            NamingMode::Interpretation => "PARALLEL AROUSAL HUB",
            NamingMode::Dual => "L07·E152 PARALLEL AROUSAL HUB",
        };
        text_pair(
            &rp,
            aro_r.left() + 9.0,
            aro_r.right() - 8.0,
            aro_r.top() + 5.0,
            aro_lbl,
            mono_font(10.2),
            TEXT_HI,
            &format!("{} {:+.2}", if e152_on { "FIRE" } else { "idle" }, e152_lg),
            mono_font(9.8),
            if e152_on { COL_AROUSAL } else { TEXT_DIM },
        );

        if let Some((rid, m, interp)) = hovered_node {
            r_resp.on_hover_ui(|ui| render_instrument_hover(ui, atlas, rid, m, interp, ""));
        }

        ry = aro_r.bottom() + 8.0;

        // ── BOTTOM SECTION: LIVE </think> PHASE-TRANSITION DUAL OSCILLOGRAPH + EMPIRICAL CO-TEST #2 FOOTER ──
        let ig_count = think_ignition_events.len();
        let recent_ig = think_ignition_events
            .last()
            .map(|&ev_i| total_events.saturating_sub(ev_i) <= 6)
            .unwrap_or(false);
        let box_h = (r_rect.bottom() - ry - 10.0).max(72.0);
        let info_r = Rect::from_min_size(Pos2::new(rx0, ry), Vec2::new(rw, box_h));
        rp.rect_filled(info_r, CornerRadius::ZERO, BG_PANEL);
        rp.rect_stroke(info_r, CornerRadius::ZERO, Stroke::new(0.95_f32, if recent_ig { COL_INERTIA } else { GRID_DIM }), StrokeKind::Inside);

        let ip = rp.with_clip_rect(info_r);
        let ig_ratio = smoother.l21_coh / 0.232;
        let ig_hdr = if recent_ig {
            format!("◆ </think> IGNITION {ig_ratio:.2}×")
        } else {
            format!("</think> EXITS {ig_count} · LAST {:.2}×", last_ignition_l21_coh / 0.232)
        };
        chart_caption(&ip, info_r.left() + 8.0, info_r.right() - 8.0, info_r.top() + 5.0, &ig_hdr, &[(COL_AROUSAL, "L21 sync"), (COL_TURB, "|L32·N423|")]);

        let osc_r = Rect::from_min_max(Pos2::new(info_r.left() + 8.0, info_r.top() + 22.0), info_r.max - Vec2::splat(8.0));
        ip.rect_filled(osc_r, CornerRadius::ZERO, BG_WELL);
        ip.rect_stroke(osc_r, CornerRadius::ZERO, Stroke::new(0.8_f32, GRID_DIM), StrokeKind::Inside);
        ip.line_segment([Pos2::new(osc_r.left(), osc_r.center().y), Pos2::new(osc_r.right(), osc_r.center().y)], Stroke::new(0.6_f32, BORDER));

        let tail = vis_tail(wave, (osc_r.width() / 3.0) as usize, 40);
        if tail.len() >= 2 {
            let tn = tail.len();
            let base_ev = total_events.saturating_sub(tn as u64);
            let max_coh = tail.iter().map(|e| e.workspace.l21_coherence).fold(0.32_f32, f32::max);
            let max_dmp = tail.iter().map(|e| e.champions.L32_N423.z.abs()).fold(1.8_f32, f32::max);
            let mut p_coh = Vec::with_capacity(tn);
            let mut p_damp = Vec::with_capacity(tn);
            for (i, ev) in tail.iter().enumerate() {
                let sx = osc_r.left() + 4.0 + (i as f32 / (tn - 1) as f32) * (osc_r.width() - 8.0);
                let cy_coh = osc_r.bottom() - 4.0 - (ev.workspace.l21_coherence / max_coh).clamp(0.0, 1.0) * (osc_r.height() - 10.0);
                let cy_dmp = osc_r.bottom() - 4.0 - (ev.champions.L32_N423.z.abs() / max_dmp).clamp(0.0, 1.0) * (osc_r.height() - 10.0);
                p_coh.push(Pos2::new(sx, cy_coh));
                p_damp.push(Pos2::new(sx, cy_dmp));
            }
            for &ig_ev in think_ignition_events {
                if ig_ev > base_ev && ig_ev <= total_events {
                    let ri = ((ig_ev - base_ev - 1) as usize).min(tn - 1);
                    let mx = osc_r.left() + 4.0 + (ri as f32 / (tn - 1) as f32) * (osc_r.width() - 8.0);
                    ip.add(Shape::dashed_line(
                        &[Pos2::new(mx, osc_r.top()), Pos2::new(mx, osc_r.bottom())],
                        Stroke::new(1.1_f32, COL_INERTIA),
                        2.5,
                        2.5,
                    ));
                    ip.add(Shape::convex_polygon(
                        vec![Pos2::new(mx, osc_r.top()), Pos2::new(mx + 3.5, osc_r.top() + 3.5), Pos2::new(mx, osc_r.top() + 7.0), Pos2::new(mx - 3.5, osc_r.top() + 3.5)],
                        COL_INERTIA,
                        Stroke::NONE,
                    ));
                }
            }
            // Subtle area fills so both waveforms are vividly readable!
            for i in 1..p_coh.len() {
                let a = p_coh[i - 1];
                let b = p_coh[i];
                ip.add(Shape::convex_polygon(
                    vec![a, b, Pos2::new(b.x, osc_r.bottom() - 1.0), Pos2::new(a.x, osc_r.bottom() - 1.0)],
                    tint(COL_AROUSAL, 26),
                    Stroke::NONE,
                ));
            }
            ip.add(Shape::line(p_damp, Stroke::new(1.6_f32, COL_TURB)));
            ip.add(Shape::line(p_coh, Stroke::new(1.9_f32, COL_AROUSAL)));
        }

    });
}

#[allow(clippy::too_many_arguments)]
fn draw_champion_rack(
    ui: &mut egui::Ui,
    atlas: &AtlasData,
    latest: Option<&TelemetryEvent>,
    smoother: &VisualSmoother,
    wave: &[Arc<TelemetryEvent>],
    naming: NamingMode,
    rack_h: f32,
    id_suffix: &str,
) {
    let ch = latest.map(|e| &e.champions);
    let v4 = latest.map(|e| &e.whole_brain_v4);

    // tuple: (reg_id, meas_short, interp_short, idx, raw_txt, led, is_v4_logit_only, extractor)
    let rows: [(&str, &str, &str, usize, String, Option<(bool, Color32)>, bool, fn(&TelemetryEvent) -> f32); 17] = [
        (
            "L21_E190", "L21·E190 MoE", "Gratitude (+Valence)", 0,
            format!("lg {:+.2} w {:.2}", ch.map(|c| c.L21_E190.logit).unwrap_or(0.0), ch.map(|c| c.L21_E190.weight).unwrap_or(0.0)),
            Some((ch.map(|c| c.L21_E190.in_top8).unwrap_or(false), COL_LEASE)), false, |e| e.champions.L21_E190.z,
        ),
        (
            "L16_E069", "L16·E069 MoE", "+Valence Expert (24.4×)", 1,
            format!("lg {:+.2} w {:.2}", ch.map(|c| c.L16_E069.logit).unwrap_or(0.0), ch.map(|c| c.L16_E069.weight).unwrap_or(0.0)),
            Some((ch.map(|c| c.L16_E069.in_top8).unwrap_or(false), COL_VALENCE)), false, |e| e.champions.L16_E069.z,
        ),
        (
            "L21_E041", "L21·E041 MoE", "−Valence Mirror (5.4×)", 2,
            format!("lg {:+.2} w {:.2}", ch.map(|c| c.L21_E041.logit).unwrap_or(0.0), ch.map(|c| c.L21_E041.weight).unwrap_or(0.0)),
            Some((ch.map(|c| c.L21_E041.in_top8).unwrap_or(false), COL_TURB)), false, |e| e.champions.L21_E041.z,
        ),
        (
            "L22_E155", "L22·E155 MoE", "−Valence Primary #1", 3,
            String::new(),
            Some((v4.map(|x| x.L22_E155.in_top8).unwrap_or(false), COL_CONSENT)), true,
            |e| if e.whole_brain_v4.L22_E155.logit.abs() > 1e-6 { ((e.whole_brain_v4.L22_E155.logit + 4.95) * 1.45).clamp(-3.0, 3.0) } else { 0.0 },
        ),
        (
            "L07_E152", "L07·E152 QSA", "Arousal Primary Hub #1", 4,
            String::new(),
            Some((v4.map(|x| x.L07_E152.in_top8).unwrap_or(false), COL_INERTIA)), true,
            |e| if e.whole_brain_v4.L07_E152.logit.abs() > 1e-6 { ((e.whole_brain_v4.L07_E152.logit + 4.85) * 1.45).clamp(-3.0, 3.0) } else { 0.0 },
        ),
        (
            "L27_E048", "L27·E048 QSA", "Arousal Hub (Top-6 A)", 5,
            format!("lg {:+.2} w {:.2}", ch.map(|c| c.L27_E048.logit).unwrap_or(0.0), ch.map(|c| c.L27_E048.weight).unwrap_or(0.0)),
            Some((ch.map(|c| c.L27_E048.in_top8).unwrap_or(false), COL_AROUSAL)), false, |e| e.champions.L27_E048.z,
        ),
        (
            "L27_E101", "L27·E101 QSA", "+Valence Amplifier (29×)", 6,
            format!("lg {:+.2} w {:.2}", ch.map(|c| c.L27_E101.logit).unwrap_or(0.0), ch.map(|c| c.L27_E101.weight).unwrap_or(0.0)),
            Some((ch.map(|c| c.L27_E101.in_top8).unwrap_or(false), COL_ENTROPY)), false, |e| e.champions.L27_E101.z,
        ),
        (
            "L15_E212", "L15·E212 QSA", "Pure −Valence Router", 7,
            format!("lg {:+.2} w {:.2}", ch.map(|c| c.L15_E212.logit).unwrap_or(0.0), ch.map(|c| c.L15_E212.weight).unwrap_or(0.0)),
            Some((ch.map(|c| c.L15_E212.in_top8).unwrap_or(false), COL_RPE)), false, |e| e.champions.L15_E212.z,
        ),
        (
            "L14_N403", "L14·N403 FFN", "+Valence Warmth #1", 8,
            format!("act {:+.3}", ch.map(|c| c.L14_N403.val).unwrap_or(0.0)), None, false, |e| e.champions.L14_N403.z,
        ),
        (
            "L14_N490", "L14·N490 FFN", "+Valence Warmth #2", 9,
            format!("act {:+.3}", ch.map(|c| c.L14_N490.val).unwrap_or(0.0)), None, false, |e| e.champions.L14_N490.z,
        ),
        (
            "L15_N071", "L15·N071 QSA", "QSA Mood Dampener", 10,
            format!("act {:+.3}", ch.map(|c| c.L15_N071.val).unwrap_or(0.0)), None, false, |e| e.champions.L15_N071.z,
        ),
        (
            "L30_N128", "L30·N128 FFN", "Peak Arousal Neuron #1", 11,
            format!("act {:+.3}", ch.map(|c| c.L30_N128.val).unwrap_or(0.0)), None, false, |e| e.champions.L30_N128.z,
        ),
        (
            "L28_H26", "L28·H26 β-gate", "GDN Valence Update Gate", 12,
            format!("gate {:+.3}", ch.map(|c| c.L28_H26.val).unwrap_or(0.0)), None, false, |e| e.champions.L28_H26.z,
        ),
        (
            "L14_H09", "L14·H09 α-gate", "GDN Arousal Decay Gate", 13,
            format!("gate {:+.4}", ch.map(|c| c.L14_H09.val).unwrap_or(0.0)), None, false, |e| e.champions.L14_H09.z,
        ),
        (
            "L13_N321", "L13·N321 FFN", "Homeostatic Dampener #1", 14,
            format!("act {:+.3}", ch.map(|c| c.L13_N321.val).unwrap_or(0.0)), None, false, |e| e.champions.L13_N321.z,
        ),
        (
            "L32_N423", "L32·N423 FFN", "Late Output Dampener", 15,
            format!("act {:+.3}", ch.map(|c| c.L32_N423.val).unwrap_or(0.0)), None, false, |e| e.champions.L32_N423.z,
        ),
        (
            "L10_N277", "L10·N277 FFN", "Silent Internal Neuron #1", 16,
            format!("act {:+.3}", ch.map(|c| c.L10_N277.val).unwrap_or(0.0)), None, false, |e| e.champions.L10_N277.z,
        ),
    ];

    // FIXED ROW HEIGHT (25px) so resizing taller reveals MORE rows cleanly — never stretches rows!
    let row_h = 25.0_f32;
    egui::ScrollArea::vertical()
        .id_salt(format!("champ_rack_{id_suffix}"))
        .max_height(rack_h)
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            for (reg_id, meas_short, interp_short, idx, raw_txt, led, is_v4_logit_only, extractor) in rows {
                let z = smoother.champ_z[idx];
                let pk = smoother.champ_peak[idx];
                let avail_w = ui.available_width();
                let (rect, resp) = ui.allocate_exact_size(Vec2::new(avail_w, row_h), Sense::hover());
                let p = ui.painter_at(rect);

                if resp.hovered() {
                    p.rect_filled(rect, CornerRadius::ZERO, BG_CTRL);
                }

                let show_sec = avail_w >= 540.0;
                let show_spark = avail_w >= 460.0;
                let show_raw = avail_w >= 650.0;

                let mut x = rect.left() + 2.0;
                if let Some((fired, lcol)) = led {
                    let c = Pos2::new(x + 5.5, rect.center().y);
                    if fired {
                        p.rect_filled(Rect::from_center_size(c, Vec2::splat(11.0)), CornerRadius::ZERO, tint(lcol, 65));
                        p.rect_filled(Rect::from_center_size(c, Vec2::splat(6.5)), CornerRadius::ZERO, lcol);
                    } else {
                        p.rect_filled(Rect::from_center_size(c, Vec2::splat(6.5)), CornerRadius::ZERO, BG_CTRL);
                        p.rect_stroke(Rect::from_center_size(c, Vec2::splat(6.5)), CornerRadius::ZERO, Stroke::new(0.85_f32, BORDER), StrokeKind::Inside);
                    }
                }
                x += 18.0;

                let (col1, col2, col1_c, col2_c) = match naming {
                    NamingMode::Measurement => (meas_short, reg_id, TEXT_HI, TEXT_DIM),
                    NamingMode::Interpretation => (interp_short, meas_short, TEXT_HI, TEXT_DIM),
                    NamingMode::Dual => (meas_short, interp_short, TEXT_HI, TEXT_MID),
                };
                let col1_w = if naming == NamingMode::Interpretation { 174.0 } else { 118.0 };
                let c1r = Rect::from_min_size(Pos2::new(x, rect.top()), Vec2::new(col1_w, rect.height()));
                text_fit(&p, Pos2::new(x, rect.center().y), Align2::LEFT_CENTER, col1, mono_font(11.0), col1_c, c1r.width());
                x += col1_w + 4.0;
                if show_sec {
                    let sec_w = if naming == NamingMode::Measurement { 94.0 } else if naming == NamingMode::Interpretation { 112.0 } else { 168.0 };
                    let sr = Rect::from_min_size(Pos2::new(x, rect.top()), Vec2::new(sec_w, rect.height()));
                    text_fit(&p, Pos2::new(x, rect.center().y), Align2::LEFT_CENTER, col2, mono_font(10.3), col2_c, sr.width());
                    x += sec_w + 4.0;
                }

                let spark_w = if show_spark { (avail_w * 0.14).clamp(64.0, 148.0) } else { 0.0 };
                let right_txt_w = if show_raw { 164.0 } else { 66.0 };
                let gap_extra = if show_spark { 16.0 } else { 8.0 };
                let bar_w = (rect.right() - right_txt_w - spark_w - gap_extra - x).max(48.0);

                let bar_h = 14.0_f32;
                let bar_r = Rect::from_min_max(Pos2::new(x, rect.center().y - bar_h * 0.5), Pos2::new(x + bar_w, rect.center().y + bar_h * 0.5));
                p.rect_filled(bar_r, CornerRadius::ZERO, BG_WELL);
                p.rect_stroke(bar_r, CornerRadius::ZERO, Stroke::new(0.85_f32, GRID_DIM), StrokeKind::Inside);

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
                        if active_segs >= 0 { COL_VALENCE } else { COL_TURB }
                    } else {
                        BG_CTRL
                    };
                    p.rect_filled(sr, CornerRadius::ZERO, scol);
                }

                let mut rx = bar_r.right() + 8.0;
                if show_spark {
                    let sp_r = Rect::from_min_max(Pos2::new(rx, rect.top() + 2.5), Pos2::new(rx + spark_w, rect.bottom() - 2.5));
                    p.rect_filled(sp_r, CornerRadius::ZERO, BG_WELL);
                    p.rect_stroke(sp_r, CornerRadius::ZERO, Stroke::new(0.85_f32, GRID_DIM), StrokeKind::Inside);
                    p.line_segment([Pos2::new(sp_r.left(), sp_r.center().y), Pos2::new(sp_r.right(), sp_r.center().y)], Stroke::new(0.55_f32, BORDER));
                    let sp_slice = vis_tail(wave, (spark_w / 2.2) as usize, 40);
                    if sp_slice.len() >= 2 {
                        let sn = sp_slice.len();
                        let spts: Vec<Pos2> = sp_slice
                            .iter()
                            .enumerate()
                            .map(|(i, ev)| {
                                let sx = sp_r.left() + 2.0 + (i as f32 / (sn - 1) as f32) * (sp_r.width() - 4.0);
                                let sy = sp_r.center().y - (extractor(ev) / 3.0).clamp(-1.0, 1.0) * (sp_r.height() * 0.44);
                                Pos2::new(sx, sy)
                            })
                            .collect();
                        p.add(Shape::line(spts, Stroke::new(1.3_f32, if z.abs() > 1.4 { TEXT_HI } else { COL_DECK })));
                    }
                    rx = sp_r.right() + 8.0;
                }

                // Scientific honesty: v4 experts (L22·E155, L07·E152) display real raw logit, NEVER a fabricated σ!
                let readout = if is_v4_logit_only {
                    let lg = if idx == 3 {
                        v4.map(|x| x.L22_E155.logit).unwrap_or(0.0)
                    } else {
                        v4.map(|x| x.L07_E152.logit).unwrap_or(0.0)
                    };
                    format!("lg {lg:+.2}")
                } else if show_raw {
                    format!("{:+5.2}σ  {raw_txt}", z)
                } else {
                    format!("{:+5.2}σ", z)
                };
                p.text(
                    Pos2::new(rx, rect.center().y),
                    Align2::LEFT_CENTER,
                    readout,
                    mono_font(10.8),
                    if z.abs() > 1.4 { TEXT_HI } else { TEXT_MID },
                );

                // Standardized epistemic evidence hover card directly from telemetry_champions_v4.json!
                resp.on_hover_ui(|ui| render_instrument_hover(ui, atlas, reg_id, meas_short, interp_short, &raw_txt));
            }
        });
}

/// Two-column manifest record: dim key gutter, bright value that wraps inside its own column.
fn manifest_row(ui: &mut egui::Ui, key: &str, val: &str) {
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        ui.label(RichText::new(format!("{key:<14}")).font(mono_font(10.4)).color(TEXT_DIM));
        ui.add(egui::Label::new(RichText::new(val).font(mono_font(10.4)).color(TEXT_HI)).wrap());
    });
}

fn render_sandbox_manifest_view(ui: &mut egui::Ui, manifest: Option<&SandboxManifest>, max_h: f32, id_suffix: &str) {
    egui::ScrollArea::vertical()
        .id_salt(format!("shadow_manifest_scroll_{id_suffix}"))
        .max_height(max_h)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            let Some(m) = manifest else {
                ui.label(
                    RichText::new("NO MANIFEST")
                        .font(mono_font(11.0))
                        .color(TEXT_DIM),
                )
                .on_hover_text("sandbox_manifest.json appears on Stage 1 Docker and Stage 2 APFS CoW sandbox runs.");
                return;
            };

            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(10.0, 4.0);
                let clean_lbl = match m.cow_cleaned {
                    Some(true) => ("✓ CoW CLEANED", COL_LEASE),
                    Some(false) => ("⚠ CoW ACTIVE", COL_KILL),
                    None => ("CoW: N/A", TEXT_DIM),
                };
                ui.label(RichText::new(clean_lbl.0).font(display_font(12.0)).color(clean_lbl.1));
                if let Some(ms) = m.cow_clone_ms {
                    ui.label(RichText::new(format!("CLONE {ms:.1} ms")).font(mono_font(10.8)).color(TEXT_MID));
                }
                if let Some(n) = m.secret_denylist_count {
                    ui.label(RichText::new(format!("DENYLIST {n} rules")).font(mono_font(10.8)).color(TEXT_MID));
                }
                if let Some(rc) = m.exit_code {
                    ui.label(RichText::new(format!("EXIT {rc}")).font(mono_font(10.8)).color(if rc == 0 { COL_LEASE } else { COL_KILL }));
                }
                if let Some(sec) = m.elapsed_sec {
                    ui.label(RichText::new(format!("{sec:.2} s")).font(mono_font(10.8)).color(TEXT_MID));
                }
            });
            ui.add_space(4.0);
            for (k, v) in [
                ("STAGE", m.stage.as_str()),
                ("TOOL SCOPE", m.tool_scope.as_str()),
                ("STORAGE TIER", m.storage_tier.as_str()),
                ("SOURCE DIR", m.source_dir.as_str()),
                ("CoW SANDBOX", m.cow_dir.as_str()),
                ("ARCHIVE DIR", m.archive_dir.as_str()),
                ("DOCKER IMAGE", m.image.as_str()),
            ] {
                if !v.is_empty() {
                    manifest_row(ui, k, v);
                }
            }
            if let Some(loc) = m.allow_localhost {
                manifest_row(ui, "NETWORK", if loc { "external DENIED · localhost ALLOWED (:18440 / Kiroku)" } else { "external DENIED · localhost DENIED" });
            }

            if !m.post_git_status.is_empty() || !m.post_git_diff.is_empty() {
                ui.add_space(6.0);
                ui.label(RichText::new("POST-RUN GIT DIFF").font(mono_font(10.4)).color(TEXT_DIM));
                Frame::new()
                    .fill(BG_VOID)
                    .stroke(Stroke::new(0.85_f32, GRID_DIM))
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::same(6))
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        if !m.post_git_status.is_empty() {
                            ui.label(RichText::new(m.post_git_status.trim_end()).font(mono_font(10.2)).color(TEXT_MID));
                        }
                        if !m.post_git_diff.is_empty() {
                            let diff_preview: String = m.post_git_diff.chars().take(4000).collect();
                            ui.label(RichText::new(diff_preview).font(mono_font(9.8)).color(TEXT_HI));
                        }
                    });
            }
            if !m.stdout_preview.is_empty() {
                ui.add_space(6.0);
                ui.label(RichText::new("STDOUT").font(mono_font(10.4)).color(TEXT_DIM));
                ui.label(RichText::new(m.stdout_preview.trim_end()).font(mono_font(10.0)).color(TEXT_MID));
            }
            if !m.stderr_preview.is_empty() {
                ui.add_space(4.0);
                ui.label(RichText::new("STDERR").font(mono_font(10.4)).color(TEXT_DIM));
                ui.label(RichText::new(m.stderr_preview.trim_end()).font(mono_font(10.0)).color(COL_TURB));
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_app(ctx: &egui::Context, state: &Arc<Mutex<ScopeState>>, atlas: AtlasData) -> Qwen4ScopeApp {
        Qwen4ScopeApp {
            upstream: "127.0.0.1:18449".into(),
            atlas,
            gguf_pairs: Vec::new(),
            state: Arc::clone(state),
            shadow_state: Arc::new(Mutex::new(ShadowState::default())),
            repaint_ctx: Arc::new(Mutex::new(Some(ctx.clone()))),
            stop_flag: Arc::new(AtomicBool::new(false)),
            selected_pair_idx: 0,
            use_null_control: false,
            blinded_arm: false,
            alpha: 1.0,
            lease_ttl_s: 180,
            single_turn_auto_disarm: true,
            prompt_text: String::new(),
            temperature: 0.4,
            max_tokens: 180,
            chat_cancel: Arc::new(AtomicBool::new(false)),
            chat_color_mode: ChatColorMode::Valence,
            read_only: false,
            naming_mode: NamingMode::Dual,
            shadow_tab: ShadowTab::All,
            shadow_expanded_ids: BTreeSet::new(),
            shadow_selected_id: None,
            shadow_highlight_ts_ms: None,
            shadow_hover_ts_ms: None,
            scope_window: 160,
            scope_hold_locked: false,
            scope_hover_held: false,
            scope_frozen_wave: Vec::new(),
            scope_frozen_total: 0,
            scope_frozen_ignitions: Vec::new(),
            scope_frozen_relief: Vec::new(),
            windows_menu_open: false,
            add_pane_menu_open: false,
            thoughts_tray_open: true,
            token_log_open: true,
            workspaces: vec![
                WorkspaceTab::from_preset(1, "CORE LAB", WorkspacePreset::CoreLab, false, false),
                WorkspaceTab::from_preset(2, "INNER MIND", WorkspacePreset::InnerMind, false, false),
                WorkspaceTab::from_preset(3, "CIRCUITRY", WorkspacePreset::Circuitry, false, false),
                WorkspaceTab::from_preset(4, "SHADOW", WorkspacePreset::Shadow, false, false),
                WorkspaceTab::from_preset(5, "REPLAY", WorkspacePreset::Replay, false, false),
            ],
            active_workspace: 0,
            next_workspace_id: 6,
            detached_panes: BTreeSet::new(),
            channels: ScopeChannels::default(),
            show_l10_link: true,
            cam: Camera3D::default(),
            label_anim: ManifoldLabelAnimator { motion_calm: 1.0, ..Default::default() },
            smoother: VisualSmoother::default(),
            replay: ReplayController::default(),
            cached_snap: None,
            cached_rev: u64::MAX,
            cached_lease_rem_s: -1,
            last_frame_time_s: 0.0,
        }
    }

    // ── HEADLESS LAYOUT LINT ──────────────────────────────────────────────────────────────────
    // Renders real frames through egui, then walks the emitted text shapes looking for collisions and
    // clipped strings. `QWEN4_SCOPE_SHOTS=<dir>` additionally software-rasterises every case to a PPM.

    /// One painted text row: visible rect, full ink rect, the clip it was painted under, and its string.
    struct TextRow {
        vis: Rect,
        ink: Rect,
        clip: Rect,
        text: String,
    }

    fn collect_rows(shape: &Shape, clip: Rect, out: &mut Vec<TextRow>) {
        match shape {
            Shape::Vec(v) => v.iter().for_each(|s| collect_rows(s, clip, out)),
            // An opaque fill hides whatever was painted beneath it.
            Shape::Rect(r) if r.fill.a() == 255 => {
                let cover = r.rect.intersect(clip).expand(1.0);
                out.retain(|t| !cover.contains_rect(t.vis));
            }
            Shape::Text(t) if t.opacity_factor > 0.05 => {
                for row in &t.galley.rows {
                    let txt: String = row.glyphs.iter().map(|g| g.chr).collect();
                    if txt.trim().is_empty() || !row.visuals.mesh_bounds.is_positive() {
                        continue;
                    }
                    let ink = row.visuals.mesh_bounds.translate(t.pos.to_vec2());
                    out.push(TextRow { vis: ink.intersect(clip), ink, clip, text: txt });
                }
            }
            _ => {}
        }
    }

    fn missing_glyphs(fonts: &egui::text::Fonts, shape: &Shape, out: &mut BTreeSet<String>) {
        match shape {
            Shape::Vec(v) => v.iter().for_each(|s| missing_glyphs(fonts, s, out)),
            Shape::Text(t) => {
                for s in &t.galley.job.sections {
                    let txt = &t.galley.job.text[s.byte_range.clone()];
                    for c in txt.chars().filter(|c| !c.is_whitespace() && !fonts.has_glyph(&s.format.font_id, *c)) {
                        out.insert(format!("{c:?} in {txt:?}"));
                    }
                }
            }
            _ => {}
        }
    }

    /// Returns `(collisions, horizontal clips, vertical clips)` as printable findings.
    fn lint_text(shapes: &[egui::epaint::ClippedShape]) -> (Vec<String>, Vec<String>, Vec<String>) {
        let mut rows = Vec::new();
        for cs in shapes {
            collect_rows(&cs.shape, cs.clip_rect, &mut rows);
        }
        let shown = |t: &TextRow| t.vis.is_positive() && t.vis.width() > 1.0 && t.vis.height() > 2.0;
        let (mut hit, mut hclip, mut vclip) = (Vec::new(), Vec::new(), Vec::new());
        for (i, a) in rows.iter().enumerate() {
            if !shown(a) {
                if a.clip.is_positive() {
                    vclip.push(format!("hidden  {:?} @ {:.0},{:.0}", a.text, a.ink.left(), a.ink.top()));
                }
                continue;
            }
            // Dock tab bars scroll sideways by design.
            let is_tab = ScopePane::ALL.iter().any(|p| p.tab_title() == a.text);
            if !is_tab && (a.ink.right() > a.clip.right() + 1.5 || a.ink.left() < a.clip.left() - 1.5) {
                hclip.push(format!("{:?} loses {:.0}px @ {:.0},{:.0}", a.text, a.ink.width() - a.vis.width(), a.ink.left(), a.ink.top()));
            } else if a.ink.bottom() > a.clip.bottom() + 1.5 || a.ink.top() < a.clip.top() - 1.5 {
                vclip.push(format!("cut     {:?} @ {:.0},{:.0}", a.text, a.ink.left(), a.ink.top()));
            }
            for b in rows.iter().skip(i + 1).filter(|b| shown(b)) {
                let x = a.vis.intersect(b.vis);
                if x.width() > 1.0 && x.height() > 3.0 {
                    hit.push(format!("{:?} × {:?} by {:.0}×{:.0}px @ {:.0},{:.0}", a.text, b.text, x.width(), x.height(), x.left(), x.top()));
                }
            }
        }
        (hit, hclip, vclip)
    }

    /// Minimal software rasteriser for egui meshes (premultiplied gamma-space blending, bilinear font atlas).
    struct Shooter {
        ctx: egui::Context,
        font: (usize, usize, Vec<Color32>),
        time: f64,
    }

    impl Shooter {
        fn new() -> Self {
            let ctx = egui::Context::default();
            install_cyber_fonts(&ctx);
            apply_tactical_theme(&ctx);
            Self { ctx, font: (0, 0, Vec::new()), time: 1.0 }
        }

        fn absorb(&mut self, delta: &egui::TexturesDelta) {
            for (_, d) in &delta.set {
                let [w, h] = d.image.size();
                let px: Vec<Color32> = match &d.image {
                    egui::ImageData::Font(f) => f.srgba_pixels(None).collect(),
                    egui::ImageData::Color(c) => c.pixels.clone(),
                };
                match d.pos {
                    None => self.font = (w, h, px),
                    Some([x0, y0]) => {
                        for y in 0..h {
                            let dst = (y0 + y) * self.font.0 + x0;
                            self.font.2[dst..dst + w].copy_from_slice(&px[y * w..(y + 1) * w]);
                        }
                    }
                }
            }
        }

        /// Runs `frames` settled frames (pointer optionally parked at `hover`) and returns the last frame's shapes.
        fn run(&mut self, size: Vec2, hover: Option<Pos2>, frames: usize, mut f: impl FnMut(&egui::Context)) -> Vec<egui::epaint::ClippedShape> {
            let mut last = Vec::new();
            for _ in 0..frames {
                self.time += 0.05;
                let raw = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                    time: Some(self.time),
                    events: vec![hover.map(egui::Event::PointerMoved).unwrap_or(egui::Event::PointerGone)],
                    ..Default::default()
                };
                let out = self.ctx.run(raw, |c| f(c));
                self.absorb(&out.textures_delta);
                last = out.shapes;
            }
            last
        }

        fn shoot(&self, shapes: Vec<egui::epaint::ClippedShape>, size: Vec2, path: &std::path::Path) {
            let ppp = self.ctx.pixels_per_point();
            let (w, h) = ((size.x * ppp) as usize, (size.y * ppp) as usize);
            let mut buf = vec![[0.0_f32; 3]; w * h];
            let (tw, th, tex) = &self.font;
            for prim in self.ctx.tessellate(shapes, ppp) {
                let egui::epaint::Primitive::Mesh(m) = prim.primitive else { continue };
                let c = prim.clip_rect;
                let (cx0, cy0) = ((c.left() * ppp).round().max(0.0), (c.top() * ppp).round().max(0.0));
                let (cx1, cy1) = ((c.right() * ppp).round().min(w as f32), (c.bottom() * ppp).round().min(h as f32));
                for tri in m.indices.chunks_exact(3) {
                    let v = [0, 1, 2].map(|k| m.vertices[tri[k] as usize]);
                    let q = v.map(|v| (v.pos.x * ppp, v.pos.y * ppp));
                    let area = (q[1].0 - q[0].0) * (q[2].1 - q[0].1) - (q[2].0 - q[0].0) * (q[1].1 - q[0].1);
                    if area.abs() < 1e-6 {
                        continue;
                    }
                    let lo = |i: fn(&(f32, f32)) -> f32| q.iter().map(i).fold(f32::MAX, f32::min);
                    let hi = |i: fn(&(f32, f32)) -> f32| q.iter().map(i).fold(f32::MIN, f32::max);
                    let (x0, x1) = (lo(|p| p.0).floor().max(cx0) as usize, hi(|p| p.0).ceil().min(cx1).max(0.0) as usize);
                    let (y0, y1) = (lo(|p| p.1).floor().max(cy0) as usize, hi(|p| p.1).ceil().min(cy1).max(0.0) as usize);
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                            let w1 = ((px - q[0].0) * (q[2].1 - q[0].1) - (q[2].0 - q[0].0) * (py - q[0].1)) / area;
                            let w2 = ((q[1].0 - q[0].0) * (py - q[0].1) - (px - q[0].0) * (q[1].1 - q[0].1)) / area;
                            let w0 = 1.0 - w1 - w2;
                            // Half-open edge rule keeps shared edges of translucent quads from double-blending.
                            if w0 < 0.0 || w1 < 0.0 || w2 <= 0.0 && w2 < -1e-6 {
                                continue;
                            }
                            let bw = [w0, w1, w2];
                            let mix = |g: fn(&egui::epaint::Vertex) -> f32| (0..3).map(|k| bw[k] * g(&v[k])).sum::<f32>();
                            let (u, t) = (mix(|v| v.uv.x) * *tw as f32 - 0.5, mix(|v| v.uv.y) * *th as f32 - 0.5);
                            let (iu, it) = (u.max(0.0).floor(), t.max(0.0).floor());
                            let (fu, ft) = ((u - iu).clamp(0.0, 1.0), (t - it).clamp(0.0, 1.0));
                            let s = |dx: usize, dy: usize| tex[(it as usize + dy).min(th - 1) * tw + (iu as usize + dx).min(tw - 1)];
                            let bil = |g: fn(Color32) -> u8| {
                                (g(s(0, 0)) as f32 * (1.0 - fu) + g(s(1, 0)) as f32 * fu) * (1.0 - ft)
                                    + (g(s(0, 1)) as f32 * (1.0 - fu) + g(s(1, 1)) as f32 * fu) * ft
                            };
                            let a = mix(|v| v.color.a() as f32) * bil(|c| c.a()) / 65025.0;
                            let src = [
                                mix(|v| v.color.r() as f32) * bil(|c| c.r()) / 255.0,
                                mix(|v| v.color.g() as f32) * bil(|c| c.g()) / 255.0,
                                mix(|v| v.color.b() as f32) * bil(|c| c.b()) / 255.0,
                            ];
                            let d = &mut buf[y * w + x];
                            for k in 0..3 {
                                d[k] = src[k] + d[k] * (1.0 - a);
                            }
                        }
                    }
                }
            }
            let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
            ppm.extend(buf.iter().flat_map(|p| p.map(|c| c.round().clamp(0.0, 255.0) as u8)));
            std::fs::write(path, ppm).expect("write screenshot");
        }
    }

    #[test]
    fn layout_lint_detects_planted_faults() {
        // Control: the lint only means something if each class of fault actually trips it.
        let mut sh = Shooter::new();
        let shapes = sh.run(Vec2::new(300.0, 200.0), None, 2, |c| {
            egui::CentralPanel::default().show(c, |ui| {
                let p = ui.painter();
                let put = |x: f32, y: f32, t: &str| p.text(Pos2::new(x, y), Align2::LEFT_TOP, t, mono_font(11.0), TEXT_HI);
                put(20.0, 20.0, "alpha");
                put(30.0, 22.0, "beta");
                put(280.0, 60.0, "runs off the edge");
                put(20.0, 100.0, "\u{E0FF}");
            });
        });
        let (hit, hclip, _) = lint_text(&shapes);
        assert_eq!((hit.len(), hclip.len()), (1, 1), "{hit:?} {hclip:?}");
        let mut tofu = BTreeSet::new();
        sh.ctx.fonts(|f| shapes.iter().for_each(|s| missing_glyphs(f, &s.shape, &mut tofu)));
        assert_eq!(tofu.len(), 1, "{tofu:?}");
    }

    /// Fully populated session: every metric, list and lane carries plausible non-zero data.
    fn rich_session(coords: &[AtlasVaCoord]) -> ReplaySession {
        let mut sess = ReplaySession::build_synthetic_demo(coords);
        let emo = |i: usize, n: usize| -> Vec<crate::types::EmotionScore> {
            let names = ["compassionate", "vigilant", "grateful", "overwhelmed", "determined", "calm", "frustrated"];
            (0..n)
                .map(|k| crate::types::EmotionScore { emotion: names[(i / 9 + k) % names.len()].into(), score: 0.62 - k as f32 * 0.09 })
                .collect()
        };
        for (i, t) in sess.tokens.iter_mut().enumerate() {
            let w = |f: f32, ph: f32| (i as f32 * f + ph).sin();
            let ev = &mut t.event;
            ev.state.top5_l27 = emo(i, 5);
            ev.state.top5_l10 = emo(i + 9, 5);
            ev.state.top3_l20 = emo(i + 18, 3);
            ev.state.top3_l39 = emo(i + 27, 3);
            ev.state.resid_norm_10 = 41.7;
            ev.state.resid_norm_27 = 118.3;
            ev.turbulence.vel_va = 0.05 + 0.04 * w(0.5, 0.0).abs();
            ev.inner_thought.arousal_damping = 0.05 * w(0.2, 1.0);
            ev.inner_thought.valence_shift = -0.031;
            ev.workspace.l21_norms = [11.2, 24.8, 9.1, 14.4];
            ev.workspace.l39_norms = [62.0, 131.5, 48.2, 77.7];
            ev.workspace.l21_ignition = if i % 32 == 21 { 1.4 } else { 0.92 };
            ev.workspace.l39_coherence = 0.5 + 0.12 * w(0.17, 0.0);
            ev.workspace.c1_share_l39 = 0.41;
            ev.rpe.layer = 18;
            ev.rpe.nnz = 29;
            ev.rpe.delta = 0.21 * w(0.31, 0.4);
            let s2 = &mut ev.stage2;
            (s2.L16_Z2133, s2.L20_Z3871, s2.L21_Z1530) = (1.3 * w(0.1, 0.0), 0.8 * w(0.13, 1.0), 1.1 * w(0.09, 2.0));
            (s2.L21_Z1333, s2.L36_Z2640) = (0.7 * w(0.12, 3.0), 1.5 * w(0.08, 1.5));
            (s2.L07_H13, s2.L11_H06, s2.L23_H06) = (1.4 + w(0.1, 0.0), 1.7 + w(0.14, 1.0), 2.0 + w(0.07, 2.0));
            let tau = &mut ev.whole_brain_v4.mood_inertia_tau_toks;
            (tau.L08_H30_gratitude, tau.L10_H13_vigilance) = (612.4 + 90.0 * w(0.1, 0.0), 1240.9 + 300.0 * w(0.07, 0.0));
            (tau.L12_H16_val_mod, tau.L20_H30_calm, tau.L24_H19_joy_aro) = (7.4, 188.1, 301.5 + 80.0 * w(0.11, 0.0));
            ev.whole_brain_v4.L22_E155.logit = -4.6 + 0.8 * w(0.2, 0.0);
            ev.whole_brain_v4.L07_E152.logit = -4.2 + 0.9 * w(0.16, 0.0);
            ev.whole_brain_v4.L07_E152.in_top8 = i % 11 < 4;
            let c = &mut ev.champions;
            for (k, x) in [&mut c.L21_E190, &mut c.L16_E069, &mut c.L21_E041, &mut c.L27_E048, &mut c.L27_E101, &mut c.L15_E212].into_iter().enumerate() {
                x.z = 2.1 * w(0.12, k as f32);
                x.logit = -4.4 + 0.6 * x.z;
                x.weight = 0.12;
                x.in_top8 = x.z > 0.9;
            }
            for (k, x) in [&mut c.L14_N403, &mut c.L14_N490, &mut c.L15_N071, &mut c.L30_N128, &mut c.L28_H26, &mut c.L14_H09, &mut c.L13_N321].into_iter().enumerate() {
                x.z = 1.9 * w(0.15, k as f32 + 0.5);
                x.val = x.z * 0.21;
            }
            if ev.steering.active {
                ev.steering.layer_l2_norms = [("L16".to_string(), 6.4), ("L20".to_string(), 8.9)].into();
                ev.steering.layers = vec![16, 20];
            }
        }
        for (_, st) in sess.steering_timeline.iter_mut() {
            st.max_l2_ceiling = 12.0;
            st.steering_epoch = 7;
            st.lease.source = "live_handshake".into();
            st.lease.lease_id = "lease_7".into();
            st.lease.receipt_sha256 = "9f2c41d07be5aa31".into();
            st.lease.max_alpha = 0.15;
            st.lease.remaining_seconds = 262;
            st.lease.total_seconds = 300;
        }
        sess
    }

    /// Lints every workspace (3 window sizes) and every pane (default + minimum pop-out size) for one scene.
    /// `cursor` is the replay token to park on; `replaying` keeps the session attached so 07 is populated.
    fn lint_scene(scene: &str, cursor: usize, read_only: bool, replaying: bool) {
        let shots = std::env::var_os("QWEN4_SCOPE_SHOTS").map(PathBuf::from);
        let only = std::env::var("QWEN4_SCOPE_ONLY").unwrap_or_default();
        let atlas_path = crate::resolve_default_path("results/phase1_v1_m3pro/phase1_dynamic_atlas.json");
        let mut atlas = if atlas_path.exists() { AtlasData::load_from_path(&atlas_path) } else { AtlasData::default() };
        if atlas.l27_coords.is_empty() {
            atlas.l27_coords = [("calm", 0.1, -0.1), ("grateful", 0.2, 0.05), ("vigilant", -0.1, 0.15), ("frustrated", -0.2, 0.1)]
                .map(|(e, v, a)| AtlasVaCoord { emotion: e.into(), cluster_name: "test".into(), proj_v_val: v, proj_a_val: a })
                .to_vec();
        }

        let mut sh = Shooter::new();
        if shots.is_some() {
            sh.ctx.set_pixels_per_point(1.5);
        }
        let mut problems: Vec<String> = Vec::new();
        let mut cases = 0usize;

        let state = Arc::new(Mutex::new(ScopeState { upstream_connected: true, basis_loaded: true, kiroku_booted: true, ..ScopeState::default() }));
        let mut app = test_app(&sh.ctx, &state, atlas.clone());
        app.read_only = read_only;
        app.gguf_pairs = vec![GgufPair { concept_key: "k".into(), display_name: "gratitude_L16_L20".into(), target_path: None, null_path: None }];
        if scene != "idle" {
            app.replay.load_session(rich_session(&app.atlas.l27_coords), false, &app.state, &app.shadow_state);
            app.replay.seek_to(cursor, &app.state, &app.shadow_state);
            // Two full shadow rows of every kind, one of them unreasonably long.
            let mut g = lock_state(&app.shadow_state);
            for k in 0..3 {
                let mut e = g.entries.front().cloned().expect("demo shadow entry");
                e.kind = [ShadowEventKind::SteeringAudit, ShadowEventKind::ShellTool, ShadowEventKind::HttpWire][k];
                e.ts_utc = format!("2026-12-21T04:00:1{k}Z");
                e.headline = "python3 scripts/very_long_probe_name.py --layers 16,20 --alpha 0.10 --null-control --seeds 3 --out results/x.json".into();
                g.push_entry(e);
            }
        }
        if !replaying {
            app.replay = ReplayController::default();
            lock_state(&state).status_msg = "LIVE SSE 127.0.0.1:18449".into();
        }

        app.naming_mode = match scene {
            "measurement" => NamingMode::Measurement,
            "interpretation" => NamingMode::Interpretation,
            _ => NamingMode::Dual,
        };
        if scene == "faults" {
            // Every banner, strip and latched state at once, with the longest strings the net layer produces.
            app.shadow_expanded_ids.extend(0..8);
            let mut g = lock_state(&state);
            g.upstream_connected = false;
            g.status_msg = "OFFLINE 127.0.0.1:18449 (retry in 12.8s)".into();
            g.last_steering_err = Some("Pre-handshake disarm failed (HTTP 503): upstream connect error or disconnect/reset before headers, retried 3 times".into());
            g.chat_error = Some("HTTP 409 CONFLICT_ERROR: Active steering lease tool_scope blocks tool definitions (Patch 0074d fail-closed guard)".into());
            g.kiroku_booted = false;
            g.kill_pending = true;
            g.handshake_in_progress = true;
            g.handshake_verbatim = Some("CONSENT_GRANT: yes, at or below the stated ceiling, for this one turn.".into());
            g.steering.session_latched_tier4 = true;
            g.steering.audit_recent = vec![serde_json::json!({"ts_utc": "2026-12-21T04:00:09Z", "action": "self_disarm_tier4_revoke", "label": "gratitude_L16_L20_target"})];
            g.bump_rev();
        }

        let mut targets: Vec<(String, Option<ScopePane>, bool, Vec2)> = Vec::new();
        for (w, h) in [(1080.0, 680.0), (1280.0, 800.0), (1660.0, 1020.0)] {
            for ws in 0..app.workspaces.len() {
                targets.push((format!("{scene}_ws{ws}_{w}x{h}"), None, false, Vec2::new(w, h)));
            }
        }
        for pane in ScopePane::ALL {
            let [w, h] = pane.default_window_size();
            targets.push((format!("{scene}_{pane:?}_win"), Some(pane), true, Vec2::new(w, h)));
            targets.push((format!("{scene}_{pane:?}_min"), Some(pane), true, Vec2::new(520.0, 300.0)));
                // These two swap in an inline readout while the pointer is over the plot.
                if matches!(pane, ScopePane::Oscilloscope | ScopePane::CortexSpine3D) {
                    targets.push((format!("{scene}_{pane:?}_hover"), Some(pane), true, Vec2::new(520.0, 300.0)));
                }
        }

        for (name, pane, ext, size) in targets {
            if !name.contains(&only) {
                continue;
            }
            cases += 1;
            if let (None, Some(d)) = (pane, name.split("_ws").nth(1)) {
                app.active_workspace = d[..1].parse().unwrap();
                if scene == "faults" {
                    app.windows_menu_open = app.active_workspace % 2 == 0;
                    app.add_pane_menu_open = !app.windows_menu_open;
                }
            }
            let shapes = match pane {
                None => sh.run(size, None, 14, |c| app.render_frame(c)),
                Some(p) => {
                    // Refresh the snapshot, then draw the pane exactly as a detached OS window does.
                    let _ = sh.run(Vec2::new(1280.0, 800.0), None, 1, |c| app.render_frame(c));
                    let snap = app.cached_snap.take().expect("snapshot");
                    let hover = name.ends_with("_hover").then(|| Pos2::new(size.x * 0.4, size.y * 0.55));
                    let out = sh.run(size, hover, 14, |c| {
                        if let Some(ev) = snap.latest.as_deref() {
                            app.smoother.step(ev, 0.05);
                        }
                        egui::CentralPanel::default().frame(Frame::new().fill(BG_VOID).inner_margin(Margin::same(10))).show(c, |ui| {
                            let sz = ui.available_size();
                            exact_cyber_panel(ui, sz, COL_VALENCE, |ui| app.render_pane_contents(ui, p, &snap, ext, "lint"));
                        });
                    });
                    app.cached_snap = Some(snap);
                    out
                }
            };
            let (hit, hclip, vclip) = lint_text(&shapes);
            if name.starts_with("replay_ReplayTimeline") {
                let mut rows = Vec::new();
                shapes.iter().for_each(|s| collect_rows(&s.shape, s.clip_rect, &mut rows));
                if !rows.iter().any(|t| t.text == "NEURAL" && t.vis.height() > 6.0) {
                    problems.push(format!("[{name}] OFFSCREEN timeline lanes"));
                }
            }
            // The #1 marker keeps its name through every resize, wherever the previous layout left the label.
            // (An open launcher strip at the minimum window leaves a ~95px plot whose four slots are all taken;
            // the ranked strip below still names #1 there.)
            let no_room = scene == "faults" && size.y < 700.0;
            if pane.is_none() && cursor == 112 && matches!(app.active_workspace, 0 | 1 | 4) && !no_room {
                let mut rows = Vec::new();
                shapes.iter().for_each(|s| collect_rows(&s.shape, s.clip_rect, &mut rows));
                if !rows.iter().any(|t| t.text == "CALM") {
                    problems.push(format!("[{name}] MISSING #1 manifold label"));
                }
            }
            // Primary controls and axes must be fully on screen, not merely free of collisions.
            const PINNED: [&str; 5] = ["▸ SEND", "NOW", "NEURAL", "SHADOW", "STEERING"];
            // (An open launcher strip is transient and may push the dock down, so the faults scene skips this one.)
            problems.extend(vclip.iter().filter(|_| scene != "faults").filter(|m| PINNED.iter().any(|k| m.contains(&format!("{k:?}")))).map(|m| format!("[{name}] OFFSCREEN {m}")));
            let mut tofu = BTreeSet::new();
            sh.ctx.fonts(|f| shapes.iter().for_each(|s| missing_glyphs(f, &s.shape, &mut tofu)));
            problems.extend(tofu.iter().map(|m| format!("[{name}] MISSING GLYPH {m}")));
            problems.extend(hit.iter().map(|m| format!("[{name}] OVERLAP {m}")));
            problems.extend(hclip.iter().map(|m| format!("[{name}] CLIPPED {m}")));
            if std::env::var_os("QWEN4_SCOPE_VCLIP").is_some() {
                vclip.iter().for_each(|m| println!("[{name}] vclip {m}"));
            }
            if let Some(dir) = &shots {
                sh.shoot(shapes, size, &dir.join(format!("{name}.ppm")));
            }
        }
        assert!(problems.is_empty(), "{} layout problems over {cases} cases:\n{}", problems.len(), problems.join("\n"));
    }

    #[test]
    fn layout_lint_steered_lab() {
        lint_scene("steered", 112, false, false);
    }

    #[test]
    fn layout_lint_measurement_names() {
        lint_scene("measurement", 112, false, false);
    }

    #[test]
    fn layout_lint_interpretation_names() {
        lint_scene("interpretation", 112, false, false);
    }

    #[test]
    fn layout_lint_faults_and_open_menus() {
        lint_scene("faults", 112, false, false);
    }

    #[test]
    fn layout_lint_loop_alarm() {
        lint_scene("alarm", 159, false, false);
    }

    #[test]
    fn layout_lint_read_only_observer() {
        lint_scene("observer", 30, true, false);
    }

    #[test]
    fn layout_lint_replay() {
        lint_scene("replay", 112, true, true);
    }

    #[test]
    fn layout_lint_idle_engine() {
        lint_scene("idle", 0, true, false);
    }

    #[test]
    fn vis_tail_never_panics_on_empty_or_short_wave() {
        // Regression test for P0-1 (CLEAR / idle server panic when wave.len() < 40 or < 48)!
        for len in [0usize, 1, 2, 19, 39, 40, 47, 48, 160] {
            let v: Vec<usize> = (0..len).collect();
            for (want, min_v) in [(10, 40), (60, 40), (20, 48), (120, 48)] {
                let tail = vis_tail(&v, want, min_v);
                assert_eq!(tail.len(), want.max(min_v).min(len));
                if !tail.is_empty() {
                    assert_eq!(*tail.last().unwrap(), len - 1);
                }
            }
        }
    }

    #[test]
    fn dose_slider_never_rounds_above_monotonic_step_down_ceiling() {
        // Regression test for P1-5 with finer 0.05 steps (can select 0.05 under a 0.15 cap, never rounds above max_alpha!)
        assert!((slider_max_alpha(0.55) - 0.55).abs() < 1e-6);
        assert!((slider_max_alpha(0.87) - 0.85).abs() < 1e-6);
        assert!((slider_max_alpha(0.15) - 0.15).abs() < 1e-6);
        assert!((slider_max_alpha(0.075) - 0.05).abs() < 1e-6);
        assert!((slider_max_alpha(0.05) - 0.05).abs() < 1e-6);
        assert!((slider_max_alpha(0.04) - 0.0).abs() < 1e-6);
        assert!((clamp_dose_alpha(1.0, 0.55) - 0.55).abs() < 1e-6);
        assert!((clamp_dose_alpha(0.05, 0.15) - 0.05).abs() < 1e-6);
        assert!((clamp_dose_alpha(0.2, 0.15) - 0.15).abs() < 1e-6);
        assert!((clamp_dose_alpha(0.2, 0.075) - 0.05).abs() < 1e-6);
        assert!((clamp_dose_alpha(0.2, 0.04) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn tau_log_scale_is_monotonic_across_empirical_range() {
        let a = tau_log_frac(0.6);
        let b = tau_log_frac(6.2);
        let c = tau_log_frac(566.4);
        let d = tau_log_frac(901.3);
        let e = tau_log_frac(45_000.0);
        assert!(a < b && b < c && c < d && d < e);
        assert!(e <= 1.0 && a >= 0.02);
    }

    #[test]
    fn headless_render_survives_clear_empty_and_short_waves_across_all_workspaces() {
        let ctx = egui::Context::default();
        install_cyber_fonts(&ctx);
        apply_tactical_theme(&ctx);
        let state = Arc::new(Mutex::new(ScopeState {
            demo_mode: true,
            upstream_connected: true,
            status_msg: "TEST".into(),
            ..ScopeState::default()
        }));
        let mut app = test_app(&ctx, &state, AtlasData::default());

        // Test 0, 1, 19, 39, 47 tokens + CLEAR across all workspaces and both 1080x680 & 1660x1020!
        for target_len in [0usize, 1, 19, 39, 47] {
            {
                let mut g = lock_state(&state);
                g.clear_traces();
                for i in 0..target_len {
                    let mut ev = TelemetryEvent::default();
                    ev.n_gen = (i + 1) as i32;
                    ev.token = format!("tok{i}");
                    ev.inner_thought.in_think = i % 5 < 2;
                    ev.inner_thought.suppression_gap = 0.35;
                    g.push_event(ev);
                }
            }
            for ws_idx in 0..5 {
                app.active_workspace = ws_idx;
                for (w, h) in [(1080.0_f32, 680.0_f32), (1660.0_f32, 1020.0_f32)] {
                    let raw = egui::RawInput {
                        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(w, h))),
                        ..Default::default()
                    };
                    let _ = ctx.run(raw, |c| app.render_frame(c));
                }
            }
        }

        // Verify CLEAR + all 3 NamingModes + scope_hold_locked + read_only render cleanly with zero panics!
        lock_state(&state).clear_traces();
        for mode in [NamingMode::Dual, NamingMode::Measurement, NamingMode::Interpretation] {
            app.naming_mode = mode;
            app.scope_hold_locked = mode == NamingMode::Measurement;
            app.read_only = mode == NamingMode::Interpretation;
            for ws_idx in 0..3 {
                app.active_workspace = ws_idx;
                let raw = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1660.0, 1020.0))),
                    ..Default::default()
                };
                let _ = ctx.run(raw, |c| app.render_frame(c));
            }
        }
    }

    #[test]
    fn loads_full_v4_dual_naming_instrument_registry() {
        let atlas_path = crate::resolve_default_path("results/phase1_v1_m3pro/phase1_dynamic_atlas.json");
        if atlas_path.exists() {
            let atlas = AtlasData::load_from_path(&atlas_path);
            assert!(
                atlas.instruments.len() >= 22,
                "Expected >= 22 instruments from telemetry_champions_v4.json, got {}",
                atlas.instruments.len()
            );
            let e190 = atlas.instruments.get("L21_E190").expect("L21_E190 must be in instrument_registry");
            assert!(!e190.measurement_label.is_empty());
            assert!(!e190.interpretation_label.is_empty());
            assert!(!e190.evidence_summary.is_empty());
        }
    }

    #[test]
    fn patch_0074d_tool_scope_and_loop_alarm_sse_parse_cleanly() {
        let lease_json = r#"{"active":true,"tool_scope":"narrow_sandbox","max_alpha":0.15}"#;
        let lease: LeaseState = serde_json::from_str(lease_json).expect("LeaseState parse");
        assert_eq!(lease.tool_scope, "narrow_sandbox");

        let default_lease: LeaseState = serde_json::from_str(r#"{"active":false}"#).expect("default tool_scope");
        assert_eq!(default_lease.tool_scope, "read_only");

        let alarm_json = r#"{"type":"relief","tier":3,"action":"auto_loop_alarm_pause","rep_ratio":0.934,"max_motif":16,"mean_entropy_bits":0.12,"detected_period":4,"next_turn_notice":"loop paused"}"#;
        let alarm: ReliefEvent = serde_json::from_str(alarm_json).expect("ReliefEvent parse");
        assert!(alarm.is_loop_alarm());
        assert_eq!(alarm.detected_period, Some(4));
        assert_eq!(alarm.next_turn_notice, "loop paused");
        assert!(alarm.short_summary().contains("93%"));
        assert!(alarm.short_summary().contains("P=4"));
        assert!(alarm.short_summary().contains("16×"));
        assert!(alarm.short_summary().contains("0.12b"));

        let st_json = r#"{"active":false,"steering_mutation_enabled":false,"session_latched_tier4":true,"steering_epoch":7,"last_relief_event":{"tier":3,"action":"auto_loop_alarm_pause","detected_period":4}}"#;
        let parsed_st: SteeringState = serde_json::from_str(st_json).expect("Patch 0074e SteeringState parse");
        assert_eq!(parsed_st.steering_mutation_enabled, Some(false));
        assert!(parsed_st.session_latched_tier4);
        assert_eq!(parsed_st.steering_epoch, 7);
        assert_eq!(parsed_st.last_relief_event.as_ref().and_then(|r| r.detected_period), Some(4));

        let mut st = ScopeState::default();
        st.steering.active = true;
        st.push_relief(alarm);
        assert!(st.steering.lease.paused);
        assert!(!st.steering.active);
        assert_eq!(st.relief_counts[3], 1);
        st.apply_steering_state(parsed_st);
        assert!(st.current_lease_t4_revoked);
    }

    #[test]
    fn live_stream_layout_job_preserves_multiline_alignment_and_spans() {
        let mk = |t: &str, n_gen: u64| StreamedToken {
            text: t.to_string(),
            logprob: Some(-0.1),
            prob: Some(0.9),
            v_27: Some(0.05),
            a_27: Some(0.01),
            turb: Some(0.2),
            top_emotion: Some("grateful".into()),
            steered_label: String::new(),
            n_gen,
            in_think: false,
        };
        let toks = vec![
            mk("\n\n", 1),
            mk("Two", 2),
            mk(" audits,\n", 3),
            mk("- item 1\n", 4),
            mk("- item 2 (✧▽✧)♡", 5),
            mk("Next turn!", 1),
        ];
        let (job, spans) = build_live_stream_layout_job(&toks, 420.0);
        assert!(!job.text.starts_with('\n'), "leading blank newlines must be trimmed");
        assert!(!job.text.contains('↵'), "must not inject stray ↵ symbols");
        assert!(job.text.contains("Two audits,\n- item 1\n- item 2 (✧▽✧)♡"));
        assert!(job.text.contains("NEW TURN"));
        assert_eq!(lookup_token_span(&spans, 0).map(|x| x.2), Some(1));

        let ctx = egui::Context::default();
        let mut row_count = 0usize;
        let _ = ctx.run(Default::default(), |c| {
            let galley = c.fonts(|f| f.layout_job(job.clone()));
            row_count = galley.rows.len();
        });
        // `paint_token_heat` walks glyphs + newlines in step with `job.text`; wrapping must not break that count.
        let narrow = build_live_stream_layout_job(&toks, 70.0).0;
        let _ = ctx.run(Default::default(), |c| {
            let g = c.fonts(|f| f.layout_job(narrow.clone()));
            let walked: usize = g.rows.iter().map(|r| r.glyphs.len() + r.ends_with_newline as usize).sum();
            assert_eq!(walked, narrow.text.chars().count());
        });
        assert!(row_count >= 5, "expected clean multiline rows + turn divider, got {row_count}");
    }
}
