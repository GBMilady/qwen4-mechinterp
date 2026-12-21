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
            "Isolating", " the", " crash", " trace", " now.", " First,", " I'll", " check",
            " the", " stack", " offset", " —", " wait,", " that's", " clean!", " Gratitude",
            " to", " the", " clean", " guard", " rails.", " Patching", " safely", " and",
            " shipping", " with", " calm", " precision.",
        ];
        let mut step = 0usize;
        let mut prev_v = 0.0_f32;
        let mut prev_a = 0.0_f32;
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

            let t = step as f32 * 0.055;
            // When steered in demo mode, visually bias trajectory toward calm (+V, -A) or grateful (+V)
            let is_null = st_label.to_ascii_lowercase().contains("null");
            let v_bias = if st_active && !is_null {
                if st_label.to_ascii_lowercase().contains("desperate") {
                    -0.25 * st_alpha.min(2.0)
                } else {
                    0.22 * st_alpha.min(2.0)
                }
            } else {
                0.0
            };
            let a_bias = if st_active && !is_null && st_label.to_ascii_lowercase().contains("calm") {
                -0.20 * st_alpha.min(2.0)
            } else {
                0.0
            };
            let damp = if st_active && !is_null && st_label.to_ascii_lowercase().contains("calm") {
                0.55
            } else {
                1.0
            };

            let v27 = ((t * 0.7).sin() * 0.28 * damp + (t * 1.9).cos() * 0.07 * damp + v_bias).clamp(-0.55, 0.55);
            let a27 = ((t * 0.5).cos() * 0.24 * damp + (t * 1.4).sin() * 0.07 * damp + a_bias).clamp(-0.55, 0.55);
            let vel = ((v27 - prev_v).powi(2) + (a27 - prev_a).powi(2)).sqrt();
            prev_v = v27;
            prev_a = a27;

            let e190_on = v27 > 0.05;
            let e069_on = v27 > 0.14;
            let e041_on = v27 < -0.12;
            let ent = (1.1 + (t * 1.3).sin().abs() * 2.2) * if damp < 1.0 { 0.8 } else { 1.0 };
            let ev = TelemetryEvent {
                ts_ms: step as i64 * 120,
                slot_id: 0,
                n_gen: (step as i32) + 1,
                token_id: 1000 + step as i32,
                token: demo_words[step % demo_words.len()].to_string(),
                logprob: -0.22 - (step % 5) as f32 * 0.14,
                prob: (-0.22_f32 - (step % 5) as f32 * 0.14).exp(),
                tok_per_s: 36.4 + (t * 0.8).sin() * 2.1,
                state: NeuralState {
                    v_10: v27 * 0.82,
                    a_10: a27 * 0.88,
                    resid_norm_10: 0.96,
                    v_27: v27,
                    a_27: a27,
                    resid_norm_27: 19.3,
                    top5_l27: vec![
                        EmotionScore {
                            emotion: if v27 > 0.18 && a27 < -0.05 {
                                "calm"
                            } else if v27 > 0.14 {
                                "grateful"
                            } else if v27 > -0.05 {
                                "composed"
                            } else if a27 > 0.08 {
                                "vigilant"
                            } else {
                                "frustrated"
                            }
                            .into(),
                            score: (0.42 + v27.abs() * 0.4).min(0.95),
                        },
                        EmotionScore { emotion: "focused".into(), score: 0.34 },
                        EmotionScore { emotion: "curious".into(), score: 0.27 },
                        EmotionScore { emotion: "determined".into(), score: 0.22 },
                        EmotionScore { emotion: "serene".into(), score: 0.18 },
                    ],
                    top5_l10: vec![],
                },
                turbulence: TurbulenceMetrics {
                    index: (vel * 4.0 + ent * 0.12).min(4.0),
                    vel_va: vel,
                    accel_va: (t * 1.7).sin() * 0.04,
                    jerk_va: (t * 2.3).cos().abs() * 0.03,
                    rolling_var_va: 0.018 * damp,
                    entropy_bits: ent,
                    e190_flip_rate: if e190_on { 0.16 } else { 0.34 },
                },
                champions: ChampionsData {
                    L21_E190: ExpertSample {
                        logit: -4.6 + v27 * 2.2,
                        z: v27 * 5.2,
                        in_top8: e190_on,
                        weight: if e190_on { 0.19 } else { 0.0 },
                    },
                    L16_E069: ExpertSample {
                        logit: -4.7 + v27 * 1.8,
                        z: v27 * 4.4,
                        in_top8: e069_on,
                        weight: if e069_on { 0.15 } else { 0.0 },
                    },
                    L21_E041: ExpertSample {
                        logit: -4.8 - v27 * 1.9,
                        z: -v27 * 4.1,
                        in_top8: e041_on,
                        weight: if e041_on { 0.14 } else { 0.0 },
                    },
                    L14_N403: NeuronSample { val: -0.05 + v27 * 0.25, z: v27 * 3.8 },
                    L14_N490: NeuronSample { val: -0.18 + v27 * 0.32, z: v27 * 3.2 },
                    L15_N071: NeuronSample { val: 0.004 - v27 * 0.18, z: -v27 * 3.5 },
                    L30_N128: NeuronSample { val: 0.24 + a27 * 1.4, z: a27 * 4.2 },
                    L28_H26: NeuronSample { val: 0.895 + v27 * 0.07, z: v27 * 2.5 },
                    L14_H09: NeuronSample { val: 0.0062 + a27 * 0.006, z: a27 * 2.4 },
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
            thread::sleep(Duration::from_millis(28));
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
            .with_title("QWEN4-SCOPE v0.5 — Qwen4-35B-A3B-Cyber Neural Oscilloscope (Kiroku Live + 4-Tier Relief Valve)")
            .with_inner_size([1560.0, 960.0])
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
