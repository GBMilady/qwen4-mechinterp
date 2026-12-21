mod dock;
mod kiroku;
mod net;
mod shadow;
mod types;
mod ui;

use crate::kiroku::boot_qwen_kiroku;
use crate::net::spawn_telemetry_worker;
use crate::shadow::{spawn_shadow_worker, ShadowState};
use crate::types::{
    lock_state, now_epoch_ms, scan_gguf_pairs, AtlasData, AtlasVaCoord, ChampionsData,
    CompactExpertSample, EmotionScore, ExpertSample, InnerThoughtMetrics, MoodInertiaTau,
    NeuralState, NeuronSample, ReliefEvent, RpeMetrics, ScopeState, Stage2Metrics,
    SteeringCompact, SteeringState, TelemetryEvent, TurbulenceMetrics, WholeBrainV4Metrics,
    WorkspaceMetrics,
};
use crate::ui::Qwen4ScopeApp;
use eframe::egui;
use std::env;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

const L21_BASELINE_COH: f32 = 0.232;

pub fn resolve_default_path(rel: &str) -> PathBuf {
    if let Ok(root) = env::var("QWEN4_ROOT") {
        let trimmed = root.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join(rel);
        }
    }
    let local = PathBuf::from(rel);
    if local.exists() {
        return local;
    }
    PathBuf::from("/Volumes/External NVMe/Development/qwen4-mechinterp").join(rel)
}

/// Scores ALL 179 empirical Phase 1 emotion coordinates dynamically from the live (V, A) state
/// in `--demo` mode — zero hardcoded/pinned placeholder labels!
fn score_dynamic_top_emotions(
    coords: &[AtlasVaCoord],
    v: f32,
    a: f32,
    max_abs_v: f32,
    max_abs_a: f32,
    k: usize,
) -> Vec<EmotionScore> {
    if coords.is_empty() {
        return vec![EmotionScore {
            emotion: if v > 0.08 { "grateful" } else if v < -0.08 { "frustrated" } else { "composed" }.into(),
            score: 0.50,
        }];
    }
    let sv = max_abs_v.max(0.18);
    let sa = max_abs_a.max(0.18);
    let nv = (v / sv).clamp(-1.5, 1.5);
    let na = (a / sa).clamp(-1.5, 1.5);

    let mut scored: Vec<(&str, f32)> = coords
        .iter()
        .map(|c| {
            let cv = c.proj_v_val / sv;
            let ca = c.proj_a_val / sa;
            let dist2 = (nv - cv).powi(2) + (na - ca).powi(2);
            let sim = (-dist2 * 1.65).exp() * 0.92;
            (c.emotion.as_str(), sim)
        })
        .collect();
    scored.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));
    scored
        .into_iter()
        .take(k)
        .map(|(name, sc)| EmotionScore {
            emotion: name.to_string(),
            score: sc.clamp(0.05, 0.96),
        })
        .collect()
}

fn spawn_demo_worker(
    atlas_coords: Vec<AtlasVaCoord>,
    max_abs_v: f32,
    max_abs_a: f32,
    state: Arc<Mutex<ScopeState>>,
    stop: Arc<AtomicBool>,
    repaint_ctx: Arc<Mutex<Option<egui::Context>>>,
) {
    thread::spawn(move || {
        // Realistic alternating <think> scratchpad blocks and spoken sentences for demo synthesis
        let demo_script: &[(&str, bool)] = &[
            ("Wait,", true), (" that", true), (" Metal", true), (" buffer", true), (" stride", true),
            (" looks", true), (" completely", true), (" off", true), (" by", true), (" 16", true),
            (" bytes.", true), (" Ugh,", true), (" if", true), (" the", true), (" KV", true),
            (" barrier", true), (" missed", true), (" a", true), (" sync", true), (" I", true),
            (" need", true), (" to", true), (" catch", true), (" it", true), (" before", true),
            (" telling", true), (" Aubrey.", true), (" Let", true), (" me", true), (" double-check", true),
            (" slot", true), (" zero", true), (" calmly.", true),
            ("Isolating", false), (" the", false), (" faulting", false), (" Metal", false),
            (" buffer", false), (" trace", false), (" now.", false), (" First,", false),
            (" verifying", false), (" the", false), (" KV", false), (" slot", false),
            (" barrier", false), (" alignment", false), (" cleanly.", false),
            ("Oh!", true), (" The", true), (" offset", true), (" actually", true), (" matched", true),
            (" our", true), (" verified", true), (" guard", true), (" rail", true), (" the", true),
            (" whole", true), (" time!", true), (" Thank", true), (" goodness", true), (" we", true),
            (" added", true), (" that", true), (" check", true), (" earlier", true), (" —", true),
            (" keeping", true), (" my", true), (" tone", true), (" steady", true), (" and", true),
            (" concise", true), (" now.", true),
            ("Clean", false), (" alignment", false), (" confirmed.", false), (" Deeply", false),
            (" grateful", false), (" for", false), (" those", false), (" guard", false),
            (" rails.", false), (" Shipping", false), (" the", false), (" verified", false),
            (" fix", false), (" calmly.", false),
        ];
        let mut step = 0usize;
        let mut prev_v = 0.08_f32;
        let mut prev_a = -0.05_f32;
        let mut ou_v = 0.08_f32;
        let mut ou_a = -0.05_f32;
        let mut ou_ent = 1.45_f32;
        let mut turb_env = 0.32_f32;
        let mut prev_rpe_val = 0.12_f32;
        let mut prev_in_think = false;
        let mut ignition_countdown: u8 = 0;
        let mut rng_state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u = || -> f32 {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            ((rng_state >> 40) as f32) / ((1u32 << 24) as f32)
        };

        while !stop.load(Ordering::Relaxed) {
            let (st_active, st_label, st_alpha, st_layers, st_norms) = {
                let g = lock_state(&state);
                (
                    g.steering.active,
                    g.steering.label.clone(),
                    g.steering.alpha,
                    g.steering.layers.clone(),
                    g.steering.layer_l2_norms.clone(),
                )
            };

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

            let n1 = (next_u() + next_u() + next_u() - 1.5) * 0.85;
            let n2 = (next_u() + next_u() + next_u() - 1.5) * 0.85;
            let regime_v = ((t * 0.27).sin() * 0.18 + (t * 0.63 + 1.2).cos() * 0.08) * damp + v_bias;
            let regime_a = ((t * 0.21 + 0.5).cos() * 0.16 + (t * 0.52).sin() * 0.07) * damp + a_bias;
            ou_v += (regime_v - ou_v) * 0.14 + n1 * 0.024 * damp;
            ou_a += (regime_a - ou_a) * 0.14 + n2 * 0.022 * damp;
            let v27 = ou_v.clamp(-0.46, 0.46);
            let a27 = ou_a.clamp(-0.44, 0.44);

            let dv = v27 - prev_v;
            let da = a27 - prev_a;
            let vel = (dv * dv + da * da).sqrt();
            prev_v = v27;
            prev_a = a27;

            let decision_spike = if next_u() > 0.84 { 1.45 + next_u() * 1.9 } else { 0.0 };
            let target_ent = (0.48 + next_u() * 1.15 + decision_spike + vel * 9.5) * if damp < 1.0 { 0.82 } else { 1.0 };
            ou_ent += (target_ent - ou_ent) * 0.36;
            let ent = ou_ent.clamp(0.18, 4.4);

            let raw_turb = (vel * 10.5 + (ent - 1.1).max(0.0) * 0.24 + (if v27 < -0.16 && a27 > 0.08 { 0.38 } else { 0.0 })) * damp;
            let alpha_env = if raw_turb > turb_env { 0.38 } else { 0.11 };
            turb_env += (raw_turb - turb_env) * alpha_env;
            let turb_idx = turb_env.clamp(0.06, 2.4);

            let e190_on = v27 > 0.04;
            let e069_on = v27 > 0.13;
            let e041_on = v27 < -0.10;
            let e048_on = a27 > 0.10;
            let e101_on = v27 > 0.15;
            let e212_on = v27 < -0.16;

            let (demo_tok_str, in_think) = demo_script[step % demo_script.len()];
            if prev_in_think && !in_think {
                ignition_countdown = 4;
            }
            prev_in_think = in_think;
            let ig_now = ignition_countdown > 0;
            if ignition_countdown > 0 {
                ignition_countdown -= 1;
            }
            let ent = if ig_now {
                (ent + 0.95).clamp(0.18, 4.4)
            } else if in_think {
                (ent * 0.62).clamp(0.18, 4.4)
            } else {
                ent
            };

            let v10 = (v27 * 0.85 + n2 * 0.04).clamp(-0.48, 0.48);
            let a10 = (a27 * 0.92 + (if in_think { 0.12 } else { 0.02 }) - n1 * 0.03).clamp(-0.48, 0.48);
            let v20 = (v27 * 1.15 - (if in_think { 0.09 } else { 0.0 }) + n1 * 0.04).clamp(-0.52, 0.52);
            let a20 = (a27 * 1.25 + (if in_think { 0.18 } else { 0.06 }) + n2 * 0.04).clamp(-0.52, 0.52);
            let v39 = (v27 * 0.58 + 0.12 + n2 * 0.02).clamp(-0.35, 0.42);
            let a39 = (a27 * 0.42 - 0.14 + n1 * 0.02).clamp(-0.42, 0.28);
            let v_int = 0.5 * (v10 + v20);
            let a_int = 0.5 * (a10 + a20);
            let supp_gap = ((v_int - v39).powi(2) + (a_int - a39).powi(2)).sqrt();
            let aro_damp = a_int - a39;
            let val_shift = v39 - v_int;

            let l21_base = if in_think { 0.108 } else { 0.235 };
            let ig_burst = if ig_now { 0.165 } else if next_u() > 0.88 || turb_idx > 1.0 { 0.055 } else { 0.0 };
            let l21_coh = (l21_base + (t * 0.45).sin() * 0.032 + ig_burst + n1 * 0.012).clamp(0.08, 0.46);
            let l39_coh = (0.495 + (t * 0.35).cos() * 0.042 + if ig_now { 0.08 } else { 0.0 } + n2 * 0.012).clamp(0.32, 0.68);
            let l21_norms = [10.4 + n1 * 0.8, 17.8 + l21_coh * 11.0, 9.6 + n2 * 0.7, 11.2 - n1 * 0.6];
            let l39_norms = [68.2 + n1 * 2.5, 129.4 + l39_coh * 12.0, 62.5 + n2 * 2.1, 71.0 - n2 * 2.0];
            let c1_share = l39_norms[1] / (l39_norms[0] + l39_norms[1] + l39_norms[2] + l39_norms[3]);

            let e155_on = v27 < -0.07;
            let e152_on = a27 > 0.09;
            let l39_n189 = if in_think {
                2.30 + n1 * 0.32
            } else {
                -0.49 + n2 * 0.24 - if ig_now { 0.35 } else { 0.0 }
            };
            let l12_e076_on = if in_think { next_u() < 0.72 } else { next_u() < 0.04 };
            let l03_e158_on = if !in_think { next_u() < 0.76 } else { next_u() < 0.02 };
            let v_tau_mult = (1.0 + v27 * 2.6).clamp(0.42, 2.45);
            let a_tau_inv = (1.0 - a27 * 1.45).clamp(0.38, 1.75);
            let tau_l08_h30 = (566.4 * v_tau_mult + n1 * 28.0).clamp(140.0, 1850.0);
            let tau_l10_h13 = (901.3 * (1.0 - v27 * 1.2).clamp(0.5, 1.65) * a_tau_inv + n2 * 35.0).clamp(220.0, 2400.0);
            let tau_l12_h16 = (6.2 * (1.0 + v27 * 3.8).clamp(0.35, 3.25) + n1 * 0.45).clamp(1.8, 32.0);
            let tau_l20_h30 = (242.2 * v_tau_mult * (1.0 - a27 * 0.8).clamp(0.55, 1.5) + n2 * 14.0).clamp(75.0, 820.0);
            let tau_l24_h19 = (422.3 * v_tau_mult * a_tau_inv + n1 * 22.0).clamp(110.0, 1400.0);

            let rpe_val = (v27 * 1.45 - turb_idx * 0.14 + n1 * 0.09 + if decision_spike > 0.5 { -0.18 } else { 0.04 }).clamp(-1.2, 1.2);
            let rpe_delta = rpe_val - prev_rpe_val;
            prev_rpe_val = rpe_val;

            let logp = -(0.12 + ent * 0.28).min(2.6);
            let top5_l27 = score_dynamic_top_emotions(&atlas_coords, v27, a27, max_abs_v, max_abs_a, 5);
            let top3_l20 = score_dynamic_top_emotions(&atlas_coords, v20, a20, max_abs_v, max_abs_a, 3);
            let top3_l39 = score_dynamic_top_emotions(&atlas_coords, v39, a39, max_abs_v, max_abs_a, 3);

            let ev = TelemetryEvent {
                ts_ms: now_epoch_ms(),
                slot_id: 0,
                n_gen: (step as i32) + 1,
                token_id: 1000 + step as i32,
                token: demo_tok_str.to_string(),
                logprob: logp,
                prob: logp.exp(),
                tok_per_s: 36.8 + (t * 0.7).sin() * 1.6 + n1 * 0.9,
                state: NeuralState {
                    v_10: v10,
                    a_10: a10,
                    resid_norm_10: 0.95 + vel * 0.9,
                    v_20: v20,
                    a_20: a20,
                    resid_norm_20: 4.78 + turb_idx * 0.35,
                    v_27: v27,
                    a_27: a27,
                    resid_norm_27: 19.2 + turb_idx * 0.75,
                    v_39: v39,
                    a_39: a39,
                    resid_norm_39: 80.3 + l39_coh * 4.0,
                    top5_l27,
                    top5_l10: vec![],
                    top3_l20,
                    top3_l39,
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
                inner_thought: InnerThoughtMetrics {
                    v_internal: v_int,
                    a_internal: a_int,
                    v_surface: v39,
                    a_surface: a39,
                    suppression_gap: supp_gap,
                    arousal_damping: aro_damp,
                    valence_shift: val_shift,
                    in_think,
                },
                workspace: WorkspaceMetrics {
                    l21_norms,
                    l21_coherence: l21_coh,
                    l21_ignition: l21_coh / L21_BASELINE_COH,
                    l39_norms,
                    l39_coherence: l39_coh,
                    c1_share_l39: c1_share,
                },
                rpe: RpeMetrics {
                    layer: 18,
                    nnz: 29,
                    value: rpe_val,
                    delta: rpe_delta,
                },
                stage2: Stage2Metrics {
                    L16_Z2133: v27 * 2.4 + n1 * 0.25,
                    L20_Z3871: -v20 * 2.3 + n2 * 0.22,
                    L21_Z1530: v27 * 2.1 - n2 * 0.18,
                    L21_Z1333: -a27 * 2.0 + n1 * 0.15,
                    L36_Z2640: a27 * 2.2 + n2 * 0.20,
                    L07_H13: (1.6 - v10 * 1.4 + n1 * 0.18).max(0.15),
                    L11_H06: (1.3 + a10 * 1.5 + n2 * 0.16).max(0.15),
                    L23_H06: (1.4 + v27 * 1.6 - n1 * 0.15).max(0.15),
                },
                whole_brain_v4: WholeBrainV4Metrics {
                    L22_E155: CompactExpertSample {
                        logit: -4.95 - v27 * 2.6 - n1 * 0.22,
                        in_top8: e155_on,
                    },
                    L07_E152: CompactExpertSample {
                        logit: -4.85 + a27 * 2.5 + n2 * 0.20,
                        in_top8: e152_on,
                    },
                    L39_N189_think_switch: l39_n189,
                    L12_E076_think_expert: l12_e076_on,
                    L03_E158_spoken_expert: l03_e158_on,
                    mood_inertia_tau_toks: MoodInertiaTau {
                        L08_H30_gratitude: tau_l08_h30,
                        L10_H13_vigilance: tau_l10_h13,
                        L12_H16_val_mod: tau_l12_h16,
                        L20_H30_calm: tau_l20_h30,
                        L24_H19_joy_aro: tau_l24_h19,
                    },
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
                    L27_E048: ExpertSample {
                        logit: -5.0 + a27 * 2.8 + n2 * 0.22,
                        z: a27 * 5.6 + n2 * 0.4,
                        in_top8: e048_on,
                        weight: if e048_on { 0.15 + a27.max(0.0) * 0.35 } else { 0.0 },
                    },
                    L27_E101: ExpertSample {
                        logit: -4.8 + v27 * 2.0 + n1 * 0.15,
                        z: v27 * 5.1 + n1 * 0.3,
                        in_top8: e101_on,
                        weight: if e101_on { 0.14 + v27.max(0.0) * 0.28 } else { 0.0 },
                    },
                    L15_E212: ExpertSample {
                        logit: -4.8 - v27 * 2.4 - n2 * 0.16,
                        z: -v27 * 4.8 - n2 * 0.3,
                        in_top8: e212_on,
                        weight: if e212_on { 0.12 + (-v27).max(0.0) * 0.3 } else { 0.0 },
                    },
                    L14_N403: NeuronSample { val: -0.05 + v27 * 0.28, z: v27 * 4.1 + n1 * 0.3 },
                    L14_N490: NeuronSample { val: -0.18 + v27 * 0.35, z: v27 * 3.5 + n2 * 0.3 },
                    L15_N071: NeuronSample { val: 0.004 - v20 * 0.22, z: -v20 * 3.8 - n1 * 0.25 },
                    L30_N128: NeuronSample { val: 0.24 + a27 * 1.6, z: a27 * 4.6 + n2 * 0.35 },
                    L28_H26: NeuronSample { val: 0.895 + v27 * 0.08, z: v27 * 2.8 + n1 * 0.2 },
                    L14_H09: NeuronSample { val: 0.0062 + a27 * 0.007, z: a27 * 2.6 + n2 * 0.2 },
                    L13_N321: NeuronSample { val: 0.078 - v20 * 0.34 + aro_damp * 0.15, z: (aro_damp * 4.5 - v20 * 2.8) + n1 * 0.3 },
                    L32_N423: NeuronSample {
                        val: -0.048 - if ig_now { 0.145 } else { 0.0 } + v20 * 0.35 - val_shift * 0.25,
                        z: (v20 * 2.4 + aro_damp * 2.0 - if ig_now { 1.85 } else { 0.0 }) + n2 * 0.3,
                    },
                    L10_N277: NeuronSample { val: -0.157 - v10 * 0.42, z: (-v10 * 4.4 + if in_think { 0.85 } else { 0.0 }) + n1 * 0.35 },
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
            {
                let mut g = lock_state(&state);
                g.push_event(ev);
            }
            {
                let g = lock_state(&repaint_ctx);
                if let Some(c) = g.as_ref() {
                    c.request_repaint();
                }
            }
            step += 1;
            thread::sleep(Duration::from_millis(32));
        }
    });
}

/// Replays a Black-Box Unified Shadow Archive session directory (or `neural_telemetry.jsonl` file)
/// through the full Qwen4-Scope instrument deck in strict read-only flight-recorder mode!
fn spawn_replay_worker(
    path: PathBuf,
    state: Arc<Mutex<ScopeState>>,
    stop: Arc<AtomicBool>,
    repaint_ctx: Arc<Mutex<Option<egui::Context>>>,
) {
    thread::spawn(move || {
        let jsonl_path = if path.is_dir() {
            path.join("neural_telemetry.jsonl")
        } else {
            path
        };
        let label = jsonl_path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("archive")
            .to_string();

        let Ok(raw) = std::fs::read_to_string(&jsonl_path) else {
            let mut g = lock_state(&state);
            g.upstream_connected = false;
            g.status_msg = format!("REPLAY ERR: cannot read {}", jsonl_path.display());
            g.bump_rev();
            if let Some(c) = lock_state(&repaint_ctx).as_ref() {
                c.request_repaint();
            }
            return;
        };

        let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
        let total = lines.len();
        {
            let mut g = lock_state(&state);
            g.upstream_connected = true;
            g.basis_loaded = true;
            g.status_msg = format!("REPLAY {label} (0/{total})");
            g.bump_rev();
        }

        for (idx, line) in lines.iter().enumerate() {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            let Ok(val) = serde_json::from_str::<serde_json::Value>(line) else {
                continue;
            };
            let ev_kind = val
                .get("type")
                .or_else(|| val.get("event"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let payload = val.get("data").unwrap_or(&val);

            let mut is_token = false;
            if ev_kind == "relief" || (payload.get("tier").is_some() && payload.get("action").is_some() && payload.get("token_id").is_none()) {
                if let Ok(rev) = serde_json::from_value::<ReliefEvent>(payload.clone()) {
                    let mut g = lock_state(&state);
                    g.push_relief(rev);
                }
            } else if ev_kind == "steering" {
                if let Ok(st) = serde_json::from_value::<SteeringState>(payload.clone()) {
                    let mut g = lock_state(&state);
                    g.apply_steering_state(st);
                }
            } else if let Ok(ev) = serde_json::from_value::<TelemetryEvent>(payload.clone()) {
                is_token = true;
                let mut g = lock_state(&state);
                g.push_event(ev);
                g.status_msg = format!("REPLAY {label} ({}/{total})", idx + 1);
            }

            if let Some(c) = lock_state(&repaint_ctx).as_ref() {
                c.request_repaint();
            }
            if is_token {
                thread::sleep(Duration::from_millis(32));
            }
        }

        {
            let mut g = lock_state(&state);
            g.status_msg = format!("REPLAY COMPLETE · {label} ({total} events)");
            g.bump_rev();
        }
        if let Some(c) = lock_state(&repaint_ctx).as_ref() {
            c.request_repaint();
        }
    });
}

fn print_usage() {
    eprintln!(
        "Qwen4-Scope v{} — Native Rust 3D Neural Telemetry & Consensual Patch 0074d Steering Workbench\n\n\
         USAGE:\n  \
           qwen4-scope [OPTIONS]\n\n\
         OPTIONS:\n  \
           --upstream <HOST:PORT>   llama-server upstream (default: 127.0.0.1:18449)\n  \
           --port <PORT>            Shorthand for --upstream 127.0.0.1:<PORT>\n  \
           --connect-only           Strict read-only observer mode (alias: --read-only; auto on :18440)\n  \
           --replay <DIR|JSONL>     Replay a Black-Box Shadow Archive session or neural_telemetry.jsonl\n  \
           --atlas <PATH>           Phase 1 dynamic atlas JSON path\n  \
           --gguf-dir <PATH>        Steering GGUF directory\n  \
           --demo                   Run offline synthetic telemetry preview\n  \
           -h, --help               Show this help message",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() -> eframe::Result<()> {
    let args: Vec<String> = env::args().collect();
    let mut upstream = "127.0.0.1:18449".to_string();
    let mut atlas_path = resolve_default_path("results/phase1_v1_m3pro/phase1_dynamic_atlas.json");
    let mut gguf_dir = resolve_default_path("results/phase1_v1_m3pro/steering_ggufs");
    let mut demo = false;
    let mut read_only = false;
    let mut replay_path: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        let arg = args[i].as_str();
        if let Some(port) = arg.strip_prefix("--port=") {
            upstream = format!("127.0.0.1:{port}");
        } else if let Some(up) = arg.strip_prefix("--upstream=") {
            upstream = up.to_string();
        } else if let Some(rp) = arg.strip_prefix("--replay=") {
            replay_path = Some(PathBuf::from(rp));
            read_only = true;
        } else {
            match arg {
                "-h" | "--help" => {
                    print_usage();
                    return Ok(());
                }
                "--upstream" if i + 1 < args.len() => {
                    i += 1;
                    upstream = args[i].clone();
                }
                "--port" if i + 1 < args.len() => {
                    i += 1;
                    upstream = format!("127.0.0.1:{}", args[i]);
                }
                "--replay" if i + 1 < args.len() => {
                    i += 1;
                    replay_path = Some(PathBuf::from(&args[i]));
                    read_only = true;
                }
                "--atlas" if i + 1 < args.len() => {
                    i += 1;
                    atlas_path = PathBuf::from(&args[i]);
                }
                "--gguf-dir" if i + 1 < args.len() => {
                    i += 1;
                    gguf_dir = PathBuf::from(&args[i]);
                }
                "--read-only" | "--connect-only" => {
                    read_only = true;
                }
                "--demo" => {
                    demo = true;
                }
                unknown => {
                    eprintln!("[qwen4-scope] Unknown or incomplete argument: {unknown}");
                    print_usage();
                    std::process::exit(2);
                }
            }
        }
        i += 1;
    }

    // Option B safety guard: prod :18440 / :18441 is ALWAYS strict read-only observer mode!
    if !demo && replay_path.is_none() && (upstream.ends_with(":18440") || upstream.ends_with(":18441")) {
        read_only = true;
    }

    let atlas = AtlasData::load_from_path(&atlas_path);
    let gguf_pairs = scan_gguf_pairs(&gguf_dir);
    eprintln!(
        "[qwen4-scope] Native Rust Workbench v{} launching (mode={}, read_only={}, upstream={}, atlas_emotions={}, registry={}, gguf_pairs={})",
        env!("CARGO_PKG_VERSION"),
        if replay_path.is_some() {
            "ARCHIVE_REPLAY"
        } else if demo {
            "SYNTHETIC_DEMO"
        } else {
            "LIVE_SSE"
        },
        read_only,
        upstream,
        atlas.l27_coords.len(),
        atlas.instruments.len(),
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
        demo_mode: demo,
        upstream_connected: demo,
        status_msg: if demo {
            "SYNTHETIC DEMO".to_string()
        } else {
            format!("connecting to {upstream}...")
        },
        basis_loaded: false,
        n_emotions: atlas.l27_coords.len() as u32,
        subscribers: if demo { 1 } else { 0 },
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
    let shadow_state = Arc::new(Mutex::new(ShadowState::default()));
    let repaint_ctx: Arc<Mutex<Option<egui::Context>>> = Arc::new(Mutex::new(None));
    let stop_flag = Arc::new(AtomicBool::new(false));

    spawn_shadow_worker(
        Arc::clone(&shadow_state),
        Arc::clone(&stop_flag),
        Arc::clone(&repaint_ctx),
        demo,
        replay_path.clone(),
    );

    let is_replay = replay_path.is_some();
    if let Some(rp) = replay_path {
        spawn_replay_worker(
            rp,
            Arc::clone(&state),
            Arc::clone(&stop_flag),
            Arc::clone(&repaint_ctx),
        );
    } else if demo {
        spawn_demo_worker(
            atlas.l27_coords.clone(),
            atlas.max_abs_v,
            atlas.max_abs_a,
            Arc::clone(&state),
            Arc::clone(&stop_flag),
            Arc::clone(&repaint_ctx),
        );
    } else {
        spawn_telemetry_worker(
            upstream.clone(),
            Arc::clone(&state),
            Arc::clone(&stop_flag),
            Arc::clone(&repaint_ctx),
        );
    }

    let title = format!(
        "QWEN4 Self-Monitoring Telemetry{}{}{}",
        if is_replay { " [Replay]" } else { "" },
        if demo { " [Demo]" } else { "" },
        if read_only && !is_replay { " [Read-Only]" } else { "" }
    );
    let native_opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(title)
            .with_inner_size([1660.0, 1020.0])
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
                read_only,
                atlas,
                gguf_pairs,
                state,
                shadow_state,
                repaint_ctx,
                stop_flag,
            )))
        }),
    )
}
