use eframe::egui::{self, Color32, CornerRadius, Margin, Stroke};
use egui_dock::{DockState, NodeIndex, OverlayType, Style, TabAddAlign};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScopePane {
    Manifold3D,
    Oscilloscope,
    SteeringTelemetry,
    CortexSpine3D,
    InnerThought,
    WorkspaceRpe,
    Stage2Gates,
    MoodInertia,
    ChampionRack,
    LiveStream,
    SteeringDeck,
    ShadowStream,
    ShadowShell,
    ShadowHttp,
    ShadowAudit,
    ShadowManifest,
    ReplayTimeline,
}

impl ScopePane {
    pub const ALL: [ScopePane; 17] = [
        ScopePane::Manifold3D,
        ScopePane::Oscilloscope,
        ScopePane::SteeringTelemetry,
        ScopePane::CortexSpine3D,
        ScopePane::InnerThought,
        ScopePane::WorkspaceRpe,
        ScopePane::MoodInertia,
        ScopePane::Stage2Gates,
        ScopePane::ChampionRack,
        ScopePane::LiveStream,
        ScopePane::SteeringDeck,
        ScopePane::ShadowStream,
        ScopePane::ShadowShell,
        ScopePane::ShadowHttp,
        ScopePane::ShadowAudit,
        ScopePane::ShadowManifest,
        ScopePane::ReplayTimeline,
    ];

    pub fn tab_title(self) -> &'static str {
        match self {
            Self::Manifold3D => "01 · 3D MANIFOLD",
            Self::Oscilloscope => "02 · OSCILLOSCOPE",
            Self::SteeringTelemetry => "03 · SELF-STEERING",
            Self::CortexSpine3D => "04A · 3D SPINE",
            Self::InnerThought => "04B · INNER THOUGHTS",
            Self::WorkspaceRpe => "04C · WORKSPACE & RPE",
            Self::ChampionRack => "04D · 15+2 CHAMPIONS",
            Self::Stage2Gates => "04E · Z-GATES & QSA",
            Self::MoodInertia => "04F · MOOD INERTIA",
            Self::LiveStream => "05A · LIVE STREAM",
            Self::SteeringDeck => "05B · CONSENT DECK",
            Self::ShadowStream => "06 · SHADOW STREAM",
            Self::ShadowShell => "06A · SHELL & TOOLS",
            Self::ShadowHttp => "06B · HTTP WIRE",
            Self::ShadowAudit => "06C · AUDIT & 409",
            Self::ShadowManifest => "06D · MANIFEST",
            Self::ReplayTimeline => "07 · REPLAY TIMELINE",
        }
    }

    pub fn window_title(self) -> &'static str {
        match self {
            Self::Manifold3D => "QWEN4-SCOPE // 01 · 3D Holographic Emotion Manifold (L27)",
            Self::Oscilloscope => "QWEN4-SCOPE // 02 · Precision Neural Oscilloscope",
            Self::SteeringTelemetry => "QWEN4-SCOPE // 03 · Self-Steering & 4-Tier Relief Telemetry",
            Self::CortexSpine3D => "QWEN4-SCOPE // 04A · 40-Layer Cortex Architecture Profiler",
            Self::InnerThought => "QWEN4-SCOPE // 04B · Inner Thoughts, <think> Switch & Emotional Brakes",
            Self::WorkspaceRpe => "QWEN4-SCOPE // 04C · Thought Broadcast Channels & Dopamine / Reward Monitor",
            Self::ChampionRack => "QWEN4-SCOPE // 04D · 17 Verified Telemetry Instruments",
            Self::Stage2Gates => "QWEN4-SCOPE // 04E · Memory Refresh Gates (GDN z) & Spotlight Heads (QSA)",
            Self::MoodInertia => "QWEN4-SCOPE // 04F · GDN Mood Inertia (τ½) & 11-Layer Causal Circuit",
            Self::LiveStream => "QWEN4-SCOPE // 05A · Live Token Stream & Kiroku Session",
            Self::SteeringDeck => "QWEN4-SCOPE // 05B · Patch 0074d Consent Lease & Steering Deck",
            Self::ShadowStream => "QWEN4-SCOPE // 06 · Unified Black-Box Shadow Stream",
            Self::ShadowShell => "QWEN4-SCOPE // 06A · Shell & Tool Shadow Monitor",
            Self::ShadowHttp => "QWEN4-SCOPE // 06B · HTTP Wire Tap Monitor",
            Self::ShadowAudit => "QWEN4-SCOPE // 06C · Steering Audit, 409 & Loop Alarm Monitor",
            Self::ShadowManifest => "QWEN4-SCOPE // 06D · Sandbox Manifest & Git Diff Monitor",
            Self::ReplayTimeline => "QWEN4-SCOPE // 07 · Interactive Multi-Track Flight-Recorder Timeline",
        }
    }

    pub fn accent(self) -> Color32 {
        match self {
            Self::Manifold3D => Color32::from_rgb(0, 232, 255),
            Self::Oscilloscope => Color32::from_rgb(255, 92, 58),
            Self::SteeringTelemetry => Color32::from_rgb(76, 154, 255),
            Self::CortexSpine3D => Color32::from_rgb(255, 192, 24),
            Self::InnerThought => Color32::from_rgb(136, 178, 255),
            Self::WorkspaceRpe => Color32::from_rgb(255, 104, 200),
            Self::MoodInertia => Color32::from_rgb(48, 224, 208),
            Self::Stage2Gates => Color32::from_rgb(208, 120, 255),
            Self::ChampionRack => Color32::from_rgb(64, 248, 142),
            Self::LiveStream => Color32::from_rgb(0, 220, 168),
            Self::SteeringDeck => Color32::from_rgb(255, 148, 72),
            Self::ShadowStream => Color32::from_rgb(240, 232, 120),
            Self::ShadowShell => Color32::from_rgb(0, 220, 168),
            Self::ShadowHttp => Color32::from_rgb(0, 232, 255),
            Self::ShadowAudit => Color32::from_rgb(255, 148, 72),
            Self::ShadowManifest => Color32::from_rgb(208, 120, 255),
            Self::ReplayTimeline => Color32::from_rgb(0, 212, 255),
        }
    }

    pub fn default_window_size(self) -> [f32; 2] {
        match self {
            Self::Manifold3D => [960.0, 680.0],
            Self::Oscilloscope => [980.0, 440.0],
            Self::SteeringTelemetry => [800.0, 360.0],
            Self::CortexSpine3D => [1020.0, 440.0],
            Self::InnerThought => [980.0, 520.0],
            Self::WorkspaceRpe => [960.0, 480.0],
            Self::MoodInertia => [1020.0, 500.0],
            Self::Stage2Gates => [960.0, 460.0],
            Self::ChampionRack => [960.0, 520.0],
            Self::LiveStream => [820.0, 540.0],
            Self::SteeringDeck => [760.0, 520.0],
            Self::ShadowStream => [980.0, 560.0],
            Self::ShadowShell => [860.0, 480.0],
            Self::ShadowHttp => [860.0, 480.0],
            Self::ShadowAudit => [820.0, 440.0],
            Self::ShadowManifest => [860.0, 520.0],
            Self::ReplayTimeline => [1240.0, 460.0],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspacePreset {
    CoreLab,
    InnerMind,
    Circuitry,
    Shadow,
    Replay,
    Custom,
}

pub struct WorkspaceTab {
    pub id: u64,
    pub name: String,
    pub preset: WorkspacePreset,
    pub dock: DockState<ScopePane>,
    pub closeable: bool,
}

impl WorkspaceTab {
    pub fn from_preset(id: u64, name: impl Into<String>, preset: WorkspacePreset, closeable: bool, read_only: bool) -> Self {
        Self {
            id,
            name: name.into(),
            preset,
            dock: build_preset_dock(preset, read_only),
            closeable,
        }
    }

    pub fn reset_layout(&mut self, read_only: bool) {
        self.dock = build_preset_dock(self.preset, read_only);
    }

    pub fn contains_pane(&self, pane: ScopePane) -> bool {
        self.dock.find_tab(&pane).is_some()
    }

    pub fn focus_or_push(&mut self, pane: ScopePane) {
        if let Some(loc) = self.dock.find_tab(&pane) {
            self.dock.set_active_tab(loc);
        } else {
            self.dock.push_to_focused_leaf(pane);
        }
    }
}

pub fn build_preset_dock(preset: WorkspacePreset, read_only: bool) -> DockState<ScopePane> {
    let session_tabs = if read_only {
        vec![ScopePane::LiveStream, ScopePane::ShadowStream]
    } else {
        vec![ScopePane::LiveStream, ScopePane::ShadowStream, ScopePane::SteeringDeck]
    };
    match preset {
        WorkspacePreset::CoreLab => {
            // Left: 3D Manifold (top) / Cortex Tabs (bottom)
            // Right: Oscilloscope (top) / Self-Steering (mid) / Live Stream + Shadow Stream (+ Consent Deck in lab mode)
            let mut dock = DockState::new(vec![ScopePane::Manifold3D]);
            let surface = dock.main_surface_mut();
            let [left, right] = surface.split_right(NodeIndex::root(), 0.52, vec![ScopePane::Oscilloscope]);
            let [_top_left, _bot_left] = surface.split_below(
                left,
                0.57,
                vec![
                    ScopePane::CortexSpine3D,
                    ScopePane::InnerThought,
                    ScopePane::MoodInertia,
                    ScopePane::WorkspaceRpe,
                    ScopePane::Stage2Gates,
                    ScopePane::ChampionRack,
                ],
            );
            let [_scope, right_lower] = surface.split_below(right, 0.34, vec![ScopePane::SteeringTelemetry]);
            let [_steer, _session] = surface.split_below(
                right_lower,
                0.38,
                session_tabs,
            );
            dock
        }
        WorkspacePreset::InnerMind => {
            // Introspection workspace: Inner Thoughts (large left) + Mood Inertia / Workspace & 3D Manifold / Live Stream (right)
            let mut dock = DockState::new(vec![ScopePane::InnerThought]);
            let surface = dock.main_surface_mut();
            let [left, right] = surface.split_right(NodeIndex::root(), 0.52, vec![ScopePane::Manifold3D]);
            let [_it, _ws] = surface.split_below(left, 0.54, vec![ScopePane::MoodInertia, ScopePane::WorkspaceRpe]);
            let [_man, _stream] = surface.split_below(right, 0.54, session_tabs);
            dock
        }
        WorkspacePreset::Circuitry => {
            // Mechanistic telemetry workspace: Wide Oscilloscope (top) + Mood Inertia (bot-left) & Champions/Stage2/3D Spine (bot-right)
            let mut dock = DockState::new(vec![ScopePane::Oscilloscope]);
            let surface = dock.main_surface_mut();
            let [_top, bot] = surface.split_below(NodeIndex::root(), 0.36, vec![ScopePane::MoodInertia]);
            let [_left, _right] = surface.split_right(bot, 0.50, vec![ScopePane::ChampionRack, ScopePane::Stage2Gates, ScopePane::CortexSpine3D]);
            dock
        }
        WorkspacePreset::Shadow => {
            // Dedicated Live Shadowing Quad-Monitor Flight Recorder:
            // Top: Time-Synced 02 Oscilloscope
            // Bottom 2x2 Quad: ALL 4 discrete shadow streams render simultaneously (each pop-outable!)
            let mut dock = DockState::new(vec![ScopePane::Oscilloscope]);
            let surface = dock.main_surface_mut();
            let [_top, bot] = surface.split_below(NodeIndex::root(), 0.30, vec![ScopePane::ShadowShell]);
            let [bot_l, bot_r] = surface.split_right(bot, 0.50, vec![ScopePane::ShadowAudit]);
            let [_shell, _http] = surface.split_below(bot_l, 0.50, vec![ScopePane::ShadowHttp]);
            let [_audit, _manifest] = surface.split_below(
                bot_r,
                0.50,
                vec![ScopePane::ShadowManifest, ScopePane::ShadowStream, ScopePane::SteeringTelemetry],
            );
            dock
        }
        WorkspacePreset::Replay => {
            // Interactive Flight-Recorder DAW:
            // Top Left: 01 3D Manifold / 04B Inner Thoughts / 02 Oscilloscope
            // Top Right: 05A Live Stream / 06 Shadow Stream / 04F Mood Inertia
            // Bottom Full-Width: 07 Interactive Multi-Track Replay Timeline
            let mut dock = DockState::new(vec![
                ScopePane::Manifold3D,
                ScopePane::InnerThought,
                ScopePane::Oscilloscope,
            ]);
            let surface = dock.main_surface_mut();
            let [top, _bot] = surface.split_below(NodeIndex::root(), 0.56, vec![ScopePane::ReplayTimeline]);
            let [_tl, _tr] = surface.split_right(
                top,
                0.50,
                vec![ScopePane::LiveStream, ScopePane::ShadowStream, ScopePane::MoodInertia],
            );
            dock
        }
        WorkspacePreset::Custom => {
            let mut dock = DockState::new(vec![ScopePane::Manifold3D, ScopePane::Oscilloscope]);
            let surface = dock.main_surface_mut();
            let [_l, _r] = surface.split_right(NodeIndex::root(), 0.50, vec![ScopePane::LiveStream, ScopePane::ShadowStream, ScopePane::InnerThought]);
            dock
        }
    }
}

pub fn build_cyber_dock_style(ctx: &egui::Context) -> Style {
    let mut style = Style::from_egui(ctx.style().as_ref());

    // Exact Kiroku Desktop lifted gunmetal-obsidian surface ladder (zero crushed-black mud!)
    const BG_VOID: Color32 = Color32::from_rgb(14, 18, 26);       // #0e121a
    const BG_PANEL: Color32 = Color32::from_rgb(21, 27, 38);      // #151b26
    const BG_HEADER: Color32 = Color32::from_rgb(17, 22, 33);     // #111621
    const BG_TAB_IDLE: Color32 = Color32::from_rgb(21, 27, 38);   // #151b26
    const BG_TAB_ACT: Color32 = Color32::from_rgb(28, 36, 51);    // #1c2433
    const BG_TAB_HOV: Color32 = Color32::from_rgb(36, 46, 66);    // #242e42
    const BORDER: Color32 = Color32::from_rgb(44, 55, 76);        // #2c374c
    const BORDER_HI: Color32 = Color32::from_rgb(70, 87, 120);    // #465778
    const COL_CYAN: Color32 = Color32::from_rgb(24, 236, 255);    // #18ecff
    const TEXT_HI: Color32 = Color32::from_rgb(243, 246, 252);    // #f3f6fc
    const TEXT_DIM: Color32 = Color32::from_rgb(180, 192, 214);   // #b4c0d6
    const TEXT_MUTED: Color32 = Color32::from_rgb(127, 143, 169); // #7f8fa9

    style.dock_area_padding = Some(Margin::same(6));
    style.main_surface_border_stroke = Stroke::new(1.0_f32, BORDER);
    style.main_surface_border_rounding = CornerRadius::ZERO;

    // Crisp hairline splitters
    style.separator.width = 4.0;
    style.separator.extra_interact_width = 6.0;
    style.separator.color_idle = BG_VOID;
    style.separator.color_hovered = COL_CYAN;
    style.separator.color_dragged = TEXT_HI;

    // Zero rounded corners on monochrome gunmetal tab bar
    style.tab_bar.bg_fill = BG_HEADER;
    style.tab_bar.height = 30.0;
    style.tab_bar.corner_radius = CornerRadius::ZERO;
    style.tab_bar.hline_color = BORDER;
    style.tab_bar.fill_tab_bar = false;

    // Restrained monochrome chrome tabs (zero rainbow border spam!)
    for t in [
        &mut style.tab.active,
        &mut style.tab.inactive,
        &mut style.tab.focused,
        &mut style.tab.hovered,
        &mut style.tab.inactive_with_kb_focus,
        &mut style.tab.active_with_kb_focus,
        &mut style.tab.focused_with_kb_focus,
    ] {
        t.corner_radius = CornerRadius::ZERO;
        t.outline_color = BORDER;
        t.bg_fill = BG_TAB_IDLE;
        t.text_color = TEXT_MUTED;
    }
    style.tab.hovered.bg_fill = BG_TAB_HOV;
    style.tab.hovered.outline_color = BORDER_HI;
    style.tab.hovered.text_color = TEXT_DIM;
    style.tab.active.bg_fill = BG_TAB_ACT;
    style.tab.active.outline_color = BORDER_HI;
    style.tab.active.text_color = TEXT_HI;
    style.tab.focused.bg_fill = BG_TAB_ACT;
    style.tab.focused.outline_color = COL_CYAN;
    style.tab.focused.text_color = TEXT_HI;
    style.tab.hovered.bg_fill = Color32::from_rgb(22, 36, 62);
    style.tab.hovered.outline_color = COL_CYAN;
    style.tab.hovered.text_color = TEXT_HI;

    style.tab.hline_below_active_tab_name = false;
    style.tab.tab_body.corner_radius = CornerRadius::ZERO;
    style.tab.tab_body.bg_fill = BG_PANEL;
    style.tab.tab_body.stroke = Stroke::new(1.0_f32, BORDER);
    style.tab.tab_body.inner_margin = Margin::same(9);

    // Tab bar buttons (+ add pane, × close)
    style.buttons.add_tab_align = TabAddAlign::Right;
    style.buttons.add_tab_color = COL_CYAN;
    style.buttons.add_tab_active_color = TEXT_HI;
    style.buttons.add_tab_bg_fill = BG_TAB_IDLE;
    style.buttons.add_tab_border_color = BORDER;
    style.buttons.close_tab_color = TEXT_DIM;
    style.buttons.close_tab_active_color = Color32::from_rgb(255, 42, 96);
    style.buttons.close_tab_bg_fill = BG_TAB_ACT;

    style.overlay.overlay_type = OverlayType::HighlightedAreas;
    style.overlay.selection_color = Color32::from_rgba_unmultiplied(0, 232, 255, 42);
    style.overlay.selection_stroke_width = 1.5;

    style
}
