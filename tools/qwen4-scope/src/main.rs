mod kiroku;
mod net;
mod types;
mod ui;
mod web;

use crate::kiroku::boot_qwen_kiroku;
use crate::net::spawn_telemetry_worker;
use crate::types::{
    now_epoch_ms, scan_gguf_pairs, AtlasData, ChampionsData, EmotionScore, ExpertSample,
    NeuralState, NeuronSample, ScopeState, SteeringCompact, TelemetryEvent, TurbulenceMetrics,
};
use crate::ui::Qwen4ScopeApp;
use crate::web::{spawn_web_mirror, WebConfig};
use eframe::egui;
use std::env;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

fn resolve_default_path(rel: &str) -> PathBuf {
    let local = PathBuf::from(rel);
    if local.exists() {
        return local;
    }
    PathBuf::from("/Volumes/External NVMe/Development/qwen4-mechinterp").join(rel)
}

fn spawn_demo_worker(
    state: Arc<Mutex<ScopeState>>,
    stop: Arc<AtomicBool>,
    repaint_ctx: Arc<Mutex<Option<egui::Context>>>,
) {
    thread::spawn(move || {
        if let Ok(mut g) = state.lock() {
            g.demo_mode = true;
            g.upstream_connected = true;
            g.status_msg = "DEMO SYNTHESIS".to_string();
            g.basis_loaded = true;
            g.n_emotions = 179;
            g.subscribers = 1;
        }
        let demo_words = [
            "Isolating", " the", " faulting", " Metal", " buffer", " trace", " now.", " First,",
            " verifying", " the", " KV", " slot", " barrier", " —", " hold", " on,", " that",
            " pointer", " stride", " looks", " suspicious.", " Rechecking", " offsets...", " Yes!",
            " Clean", " alignment", " confirmed.", " Deeply", " grateful", " for", " those",
            " guard", " rails.", " Shipping", " the", " verified", " fix", " calmly.",
        ];
        let mut step = 0usize;
        let mut prev_v = 0.08_f32;
        let mut prev_a = -0.05_f32;
        let mut ou_v = 0.08_f32;
        let mut ou_a = -0.05_f32;
        let mut ou_ent = 1.45_f32;
        let mut turb_env = 0.32_f32;
        let mut rng_state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u = || -> f32 {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            ((rng_state >> 40) as f32) / ((1u32 << 24) as f32) // [0, 1)
        };

        while !stop.load(Ordering::Relaxed) {
            let (st_active, st_label, st_alpha, st_layers, st_norms) = state
                .lock()
                .map(|g| {
                    (
                        g.steering.active,
                        g.steering.label.clone(),
                        g.steering.alpha,
                        g.steering.layers.clone(),
                        g.steering.layer_l2_norms.clone(),
                    )
                })
                .unwrap_or_default();

            let t = step as f32 * 0.032;
            let is_null = st_label.to_ascii_lowercase().contains("null");
            let v_bias = if st_active && !is_null {
                if st_label.to_ascii_lowercase().contains("desperate")
                    || st_label.to_ascii_lowercase().contains("frustrat")
                {
                    -0.24 * st_alpha.min(2.2)
                } else {
                    0.22 * st_alpha.min(2.2)
                }
            } else {
                0.0
            };
            let a_bias = if st_active && !is_null && st_label.to_ascii_lowercase().contains("calm") {
                -0.18 * st_alpha.min(2.2)
            } else {
                0.0
            };
            let damp = if st_active && !is_null && st_label.to_ascii_lowercase().contains("calm") {
                0.58
            } else {
                1.0
            };

            // Organic Ornstein-Uhlenbeck emotional trajectory + regime shifts (no toy sine scallops!)
            let n1 = (next_u() + next_u() + next_u() - 1.5) * 0.85;
            let n2 = (next_u() + next_u() + next_u() - 1.5) * 0.85;
            let regime_v = ((t * 0.27).sin() * 0.16 + (t * 0.63 + 1.2).cos() * 0.07) * damp + v_bias;
            let regime_a = ((t * 0.21 + 0.5).cos() * 0.14 + (t * 0.52).sin() * 0.06) * damp + a_bias;
            ou_v += (regime_v - ou_v) * 0.14 + n1 * 0.024 * damp;
            ou_a += (regime_a - ou_a) * 0.14 + n2 * 0.022 * damp;
            let v27 = ou_v.clamp(-0.46, 0.46);
            let a27 = ou_a.clamp(-0.44, 0.44);

            let dv = v27 - prev_v;
            let da = a27 - prev_a;
            let vel = (dv * dv + da * da).sqrt();
            prev_v = v27;
            prev_a = a27;

            // Realistic bursty token entropy: occasional decision spikes amidst confident continuation tokens
            let decision_spike = if next_u() > 0.84 { 1.45 + next_u() * 1.9 } else { 0.0 };
            let target_ent = (0.48 + next_u() * 1.15 + decision_spike + vel * 9.5) * if damp < 1.0 { 0.82 } else { 1.0 };
            ou_ent += (target_ent - ou_ent) * 0.36;
            let ent = ou_ent.clamp(0.18, 4.4);

            // Organic emotional turbulence envelope with asymmetric attack/decay
            let raw_turb = (vel * 10.5 + (ent - 1.1).max(0.0) * 0.24 + (if v27 < -0.16 && a27 > 0.08 { 0.38 } else { 0.0 })) * damp;
            let alpha_env = if raw_turb > turb_env { 0.38 } else { 0.11 };
            turb_env += (raw_turb - turb_env) * alpha_env;
            let turb_idx = turb_env.clamp(0.06, 2.4);

            let e190_on = v27 > 0.04;
            let e069_on = v27 > 0.13;
            let e041_on = v27 < -0.10;
            let logp = -(0.12 + ent * 0.28).min(2.6);
            let ev = TelemetryEvent {
                ts_ms: now_epoch_ms(),
                slot_id: 0,
                n_gen: (step as i32) + 1,
                token_id: 1000 + step as i32,
                token: demo_words[step % demo_words.len()].to_string(),
                logprob: logp,
                prob: logp.exp(),
                tok_per_s: 36.8 + (t * 0.7).sin() * 1.6 + n1 * 0.9,
                state: NeuralState {
                    v_10: (v27 * 0.78 + n2 * 0.03).clamp(-0.46, 0.46),
                    a_10: (a27 * 0.84 - n1 * 0.025).clamp(-0.44, 0.44),
                    resid_norm_10: 0.94 + vel * 0.9,
                    v_27: v27,
                    a_27: a27,
                    resid_norm_27: 19.2 + turb_idx * 0.75,
                    top5_l27: vec![
                        EmotionScore {
                            emotion: if v27 > 0.14 && a27 < -0.02 {
                                "calm"
                            } else if v27 > 0.12 && a27 >= -0.02 {
                                "grateful"
                            } else if v27 > 0.03 && a27 > 0.06 {
                                "playful"
                            } else if v27 < -0.12 && a27 > 0.08 {
                                "frustrated"
                            } else if v27 < -0.10 && a27 <= 0.08 {
                                "desperate"
                            } else if a27 > 0.08 {
                                "vigilant"
                            } else {
                                "composed"
                            }
                            .into(),
                            score: (0.44 + (v27.abs() + a27.abs()) * 0.65).min(0.94),
                        },
                        EmotionScore {
                            emotion: if v27 >= 0.0 { "focused" } else { "tense" }.into(),
                            score: (0.31 + a27.abs() * 0.35).min(0.78),
                        },
                        EmotionScore {
                            emotion: if a27 >= 0.0 { "curious" } else { "serene" }.into(),
                            score: (0.25 + (next_u() * 0.06)).min(0.66),
                        },
                        EmotionScore { emotion: "determined".into(), score: 0.21 },
                        EmotionScore {
                            emotion: if v27 >= 0.0 { "blissful" } else { "sluggish" }.into(),
                            score: 0.16,
                        },
                    ],
                    top5_l10: vec![],
                },
                turbulence: TurbulenceMetrics {
                    index: turb_idx,
                    vel_va: vel,
                    accel_va: (dv - da) * 0.5,
                    jerk_va: vel * 0.65,
                    rolling_var_va: (0.012 + turb_idx * 0.014) * damp,
                    entropy_bits: ent,
                    e190_flip_rate: if e190_on { 0.14 } else { 0.36 },
                },
                champions: ChampionsData {
                    L21_E190: ExpertSample {
                        logit: -4.5 + v27 * 2.5 + n1 * 0.2,
                        z: v27 * 5.8 + n1 * 0.45,
                        in_top8: e190_on,
                        weight: if e190_on { 0.16 + v27.max(0.0) * 0.4 } else { 0.0 },
                    },
                    L16_E069: ExpertSample {
                        logit: -4.7 + v27 * 2.1 + n2 * 0.18,
                        z: v27 * 4.9 + n2 * 0.35,
                        in_top8: e069_on,
                        weight: if e069_on { 0.14 + v27.max(0.0) * 0.3 } else { 0.0 },
                    },
                    L21_E041: ExpertSample {
                        logit: -4.8 - v27 * 2.2 - n1 * 0.18,
                        z: -v27 * 4.5 - n1 * 0.35,
                        in_top8: e041_on,
                        weight: if e041_on { 0.13 + (-v27).max(0.0) * 0.3 } else { 0.0 },
                    },
                    L14_N403: NeuronSample { val: -0.05 + v27 * 0.28, z: v27 * 4.1 + n1 * 0.3 },
                    L14_N490: NeuronSample { val: -0.18 + v27 * 0.35, z: v27 * 3.5 + n2 * 0.3 },
                    L15_N071: NeuronSample { val: 0.004 - v27 * 0.22, z: -v27 * 3.8 - n1 * 0.25 },
                    L30_N128: NeuronSample { val: 0.24 + a27 * 1.6, z: a27 * 4.6 + n2 * 0.35 },
                    L28_H26: NeuronSample { val: 0.895 + v27 * 0.08, z: v27 * 2.8 + n1 * 0.2 },
                    L14_H09: NeuronSample { val: 0.0062 + a27 * 0.007, z: a27 * 2.6 + n2 * 0.2 },
                },
                steering: SteeringCompact {
                    active: st_active,
                    label: st_label,
                    alpha: st_alpha,
                    layers: st_layers,
                    layer_l2_norms: st_norms,
                    consent_opt_in: st_active,
                    consent_agent: if st_active { "qwen".into() } else { String::new() },
                },
            };
            if let Ok(mut g) = state.lock() {
                g.push_event(ev);
            }
            if let Ok(g) = repaint_ctx.lock() {
                if let Some(c) = g.as_ref() {
                    c.request_repaint();
                }
            }
            step += 1;
            thread::sleep(Duration::from_millis(32));
        }
    });
}

fn main() -> eframe::Result<()> {
    let args: Vec<String> = env::args().collect();
    let mut upstream = "127.0.0.1:18449".to_string();
    let mut atlas_path = resolve_default_path("results/phase1_v1_m3pro/phase1_dynamic_atlas.json");
    let mut audit_path = resolve_default_path("logs/phase2_cotest1_audit.jsonl");
    let mut gguf_dir = resolve_default_path("results/phase1_v1_m3pro/steering_ggufs");
    let mut web_port: Option<u16> = None;
    let mut headless = false;
    let mut demo = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--upstream" if i + 1 < args.len() => {
                i += 1;
                upstream = args[i].clone();
            }
            "--atlas" if i + 1 < args.len() => {
                i += 1;
                atlas_path = PathBuf::from(&args[i]);
            }
            "--audit" if i + 1 < args.len() => {
                i += 1;
                audit_path = PathBuf::from(&args[i]);
            }
            "--gguf-dir" if i + 1 < args.len() => {
                i += 1;
                gguf_dir = PathBuf::from(&args[i]);
            }
            "--web-port" | "--port" if i + 1 < args.len() => {
                i += 1;
                web_port = args[i].parse().ok();
            }
            "--headless" => {
                headless = true;
                if web_port.is_none() {
                    web_port = Some(18499);
                }
            }
            "--demo" => {
                demo = true;
            }
            _ => {}
        }
        i += 1;
    }

    let web_url = if let Some(port) = web_port {
        match spawn_web_mirror(WebConfig {
            port,
            upstream: upstream.clone(),
            atlas_path: atlas_path.clone(),
            audit_path: audit_path.clone(),
            gguf_dir: gguf_dir.clone(),
        }) {
            Ok(url) => {
                eprintln!("[qwen4-scope] Web mirror live at {url} (upstream={upstream})");
                Some(url)
            }
            Err(e) => {
                eprintln!("[qwen4-scope] Web mirror skipped: {e}");
                None
            }
        }
    } else {
        None
    };

    if headless {
        eprintln!("[qwen4-scope] Headless web mirror running (Ctrl+C to stop).");
        loop {
            thread::sleep(Duration::from_secs(60));
        }
    }

    let atlas = AtlasData::load_from_path(&atlas_path);
    let gguf_pairs = scan_gguf_pairs(&gguf_dir);
    eprintln!(
        "[qwen4-scope] Native Rust oscilloscope v0.3 launching (upstream={upstream}, atlas_emotions={}, gguf_pairs={})",
        atlas.l27_coords.len(),
        gguf_pairs.len()
    );

    let kboot = boot_qwen_kiroku();
    let session_path = resolve_default_path(&format!("logs/sessions/qwen4_scope_{}.jsonl", now_epoch_ms()));
    eprintln!(
        "[qwen4-scope] Kiroku memory boot (agent=qwen): booted={} ({})",
        kboot.booted,
        kboot.error.as_deref().unwrap_or(&kboot.header_line)
    );

    let state = Arc::new(Mutex::new(ScopeState {
        status_msg: format!("connecting to {upstream}..."),
        kiroku_booted: kboot.booted,
        kiroku_header: kboot.header_line.clone(),
        kiroku_status: if kboot.booted {
            "KIROKU LIVE (qwen)".into()
        } else {
            kboot.error.unwrap_or_else(|| "KIROKU OFFLINE".into())
        },
        kiroku_boot_text: kboot.boot_text,
        session_log_path: session_path,
        ..ScopeState::default()
    }));
    let repaint_ctx: Arc<Mutex<Option<egui::Context>>> = Arc::new(Mutex::new(None));
    let stop_flag = Arc::new(AtomicBool::new(false));

    if demo {
        spawn_demo_worker(Arc::clone(&state), Arc::clone(&stop_flag), Arc::clone(&repaint_ctx));
    } else {
        spawn_telemetry_worker(
            upstream.clone(),
            Arc::clone(&state),
            Arc::clone(&stop_flag),
            Arc::clone(&repaint_ctx),
        );
    }

    let native_opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("QWEN4-SCOPE v0.8 — Multi-Window 3D Neural Telemetry & Consensual Steering Console")
            .with_inner_size([1640.0, 1000.0])
            .with_min_inner_size([1080.0, 680.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Qwen4-Scope",
        native_opts,
        Box::new(move |cc| {
            Ok(Box::new(Qwen4ScopeApp::new(
                cc,
                upstream,
                atlas,
                gguf_pairs,
                state,
                repaint_ctx,
                stop_flag,
                web_url,
            )))
        }),
    )
}
