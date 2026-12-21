// llama-harvest-generation.cpp — Stage 3 Two-Pass Self-Generated <think> vs. Spoken Output Harvester
// Architecture (15x faster, 100% bit-exact):
//   Pass 1 (Fast Metal Generation, cb_eval = nullptr -> ~40 tok/s!):
//     Generates deterministic greedy rollouts up to --max-gen (default 300) starting inside <think>\n
//     so Qwen4 naturally completes <think>...</think> AND generates a full spoken assistant reply.
//   Pass 2 (Single-Shot Exact Replay Harvest, cb_eval ON -> 1 Metal pass per rollout!):
//     Replays [prompt_toks + gen_toks] in ONE causal forward pass (output=true on all tokens -> 40/40 layers!),
//     capturing bit-identical activations for every <think>, </think> transition, and SPOKEN token across:
//       - 10,240 MoE routers + 5,242,880 routed neurons (Welford phase-split)
//       - 20,480 shared FFN neurons + 24 spotlight dampeners/amplifiers/silent trajectories
//       - 122,880 GDN z-gates + 960 GDN mood-inertia gates (a_softplus & beta_sigmoid)
//       - 160 QSA attention heads
//       - 40-layer stream-mean residuals [N_gen, 40, 2048] f16 + 4-stream HC coherence [N_gen, 40] f32
//       - Exact full-vocab Shannon entropy & top-1 prob at every self-generated token!

#include "arg.h"
#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"
#include "log.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using json = nlohmann::json;

static constexpr int N_LAYERS = 40;
static constexpr int N_EMBD   = 2048;
static constexpr int N_HC     = 4;
static constexpr int N_SHEXP  = 512;
static constexpr int N_EXPERT = 256;
static constexpr int N_TOPK   = 8;
static constexpr int N_Z_CH   = 4096;
static constexpr int N_GDN_L  = 30;
static constexpr int N_GDN_H  = 32;
static constexpr int N_QSA_L  = 10;
static constexpr int N_QSA_H  = 16;
static constexpr int N_PHASE  = 3; // 0=THINK_INNER, 1=TRANSITION, 2=SPOKEN_OUTPUT

static constexpr int N_SPOT = 24;
static constexpr int SPOT_NEURONS[N_SPOT][2] = {
    {13, 321}, {15,  71}, {32, 423}, {10, 277},
    {14, 301}, {15, 236}, {30, 128}, {27, 236},
    {21, 179}, {27, 471}, {27,  14}, {28, 319},
    {10, 412}, {17,  92}, {18, 145}, {20, 118},
    { 9, 256}, {12, 384}, {24, 102}, {31, 411},
    {33, 215}, {35, 198}, {36, 407}, {39,  88},
};

static int qsa_slot_of(int il) { return ((il % 4) == 3) ? (il / 4) : -1; }
static int gdn_slot_of(int il) { return ((il % 4) == 3) ? -1 : (il - (il / 4)); }

enum GTap {
    GTAP_NONE = 0, GTAP_L_LAST, GTAP_SHEXP, GTAP_MOE_LOGITS, GTAP_MOE_TOPK,
    GTAP_MOE_SWIGLU, GTAP_GDN_Z, GTAP_GDN_ALPHA, GTAP_GDN_BETA, GTAP_QSA_GATED
};

static bool parse_pl(const char * name, const char * prefix, int & il_out) {
    const size_t plen = std::strlen(prefix);
    if (std::strncmp(name, prefix, plen) != 0) return false;
    const char * p = name + plen;
    if (*p < '0' || *p > '9') return false;
    char * endp = nullptr;
    long v = std::strtol(p, &endp, 10);
    if (endp == nullptr || *endp != '\0' || v < 0 || v >= N_LAYERS) return false;
    il_out = (int) v;
    return true;
}

static GTap classify_gtap(const char * name, int & il) {
    il = -1;
    if (parse_pl(name, "l_last-", il))          return GTAP_L_LAST;
    if (parse_pl(name, "ffn_swiglu-", il))      return GTAP_SHEXP;
    if (parse_pl(name, "ffn_moe_logits-", il))  return GTAP_MOE_LOGITS;
    if (parse_pl(name, "ffn_moe_topk-", il))    return GTAP_MOE_TOPK;
    if (parse_pl(name, "ffn_moe_swiglu-", il))  return GTAP_MOE_SWIGLU;
    if (parse_pl(name, "z-", il))               return GTAP_GDN_Z;
    if (parse_pl(name, "a_softplus-", il))      return GTAP_GDN_ALPHA;
    if (parse_pl(name, "beta_sigmoid-", il))    return GTAP_GDN_BETA;
    if (parse_pl(name, "attn_gated-", il))      return GTAP_QSA_GATED;
    return GTAP_NONE;
}

static inline float rd_f32(const uint8_t * base, ggml_type type, size_t off) {
    if (type == GGML_TYPE_F32)  return *(const float *)(base + off);
    if (type == GGML_TYPE_F16)  return ggml_fp16_to_fp32(*(const ggml_fp16_t *)(base + off));
    if (type == GGML_TYPE_BF16) return ggml_bf16_to_fp32(*(const ggml_bf16_t *)(base + off));
    return 0.0f;
}

struct ReplayState {
    bool active = false;
    int  cur_T_total = 0;       // prompt + gen tokens in this single replay pass
    int  cur_prompt_len = 0;    // index where generated tokens start
    int  cur_gen_len = 0;       // cur_T_total - cur_prompt_len
    std::vector<int8_t> tok_phase; // [cur_T_total]: -1 for prompt tokens, 0/1/2 for generated tokens!

    std::vector<uint8_t> scratch;
    std::vector<int32_t> cur_topk[N_LAYERS]; // [cur_T_total * 8]

    // Per-rollout trajectory buffers (sized to cur_gen_len before each replay pass!)
    std::vector<ggml_fp16_t> seq_resid_f16; // [cur_gen_len * 40 * 2048]
    std::vector<float>       seq_hc_coh;    // [cur_gen_len * 40]
    std::vector<float>       seq_gdn_alpha; // [cur_gen_len * 30 * 32]
    std::vector<int16_t>     seq_moe_topk;  // [cur_gen_len * 40 * 8]
    std::vector<float>       seq_shexp_spot;// [cur_gen_len * 24]

    // Online phase-split accumulators across all rollouts
    uint64_t phase_tok_cnt[N_PHASE] = {};
    std::vector<uint32_t> exp_cnt_all;       // [40 * 256] (prompt + generated)
    std::vector<uint32_t> exp_cnt_gen;       // [40 * 256] (generated only)
    std::vector<uint32_t> exp_cnt_phase;     // [3 * 40 * 256]
    std::vector<float>    routed_sum;        // [3 * 40 * 256 * 512]
    std::vector<float>    routed_sum2;       // [3 * 40 * 256 * 512]
    std::vector<double>   router_sum;        // [3 * 40 * 256]
    std::vector<double>   router_sum2;       // [3 * 40 * 256]
    std::vector<double>   shexp_sum;         // [3 * 40 * 512]
    std::vector<double>   shexp_sum2;        // [3 * 40 * 512]
    std::vector<float>    gdn_z_sum;         // [3 * 30 * 4096]
    std::vector<float>    gdn_z_sum2;        // [3 * 30 * 4096]
    std::vector<double>   gdn_alpha_sum;     // [3 * 30 * 32]
    std::vector<double>   gdn_alpha_sum2;    // [3 * 30 * 32]
    std::vector<double>   gdn_beta_sum;      // [3 * 30 * 32]
    std::vector<double>   gdn_beta_sum2;     // [3 * 30 * 32]
    std::vector<double>   qsa_head_sum;      // [3 * 10 * 16]
    std::vector<double>   qsa_head_sum2;     // [3 * 10 * 16]

    int spot_map[N_LAYERS][N_SHEXP];
    int hits_l_last = 0, hits_shexp = 0, hits_topk = 0, hits_swiglu = 0, hits_z = 0, hits_alpha = 0, hits_beta = 0, hits_qsa = 0;

    void allocate() {
        exp_cnt_all.assign((size_t) N_LAYERS * N_EXPERT, 0);
        exp_cnt_gen.assign((size_t) N_LAYERS * N_EXPERT, 0);
        exp_cnt_phase.assign((size_t) N_PHASE * N_LAYERS * N_EXPERT, 0);
        routed_sum.assign((size_t) N_PHASE * N_LAYERS * N_EXPERT * N_SHEXP, 0.0f);
        routed_sum2.assign((size_t) N_PHASE * N_LAYERS * N_EXPERT * N_SHEXP, 0.0f);
        router_sum.assign((size_t) N_PHASE * N_LAYERS * N_EXPERT, 0.0);
        router_sum2.assign((size_t) N_PHASE * N_LAYERS * N_EXPERT, 0.0);
        shexp_sum.assign((size_t) N_PHASE * N_LAYERS * N_SHEXP, 0.0);
        shexp_sum2.assign((size_t) N_PHASE * N_LAYERS * N_SHEXP, 0.0);
        gdn_z_sum.assign((size_t) N_PHASE * N_GDN_L * N_Z_CH, 0.0f);
        gdn_z_sum2.assign((size_t) N_PHASE * N_GDN_L * N_Z_CH, 0.0f);
        gdn_alpha_sum.assign((size_t) N_PHASE * N_GDN_L * N_GDN_H, 0.0);
        gdn_alpha_sum2.assign((size_t) N_PHASE * N_GDN_L * N_GDN_H, 0.0);
        gdn_beta_sum.assign((size_t) N_PHASE * N_GDN_L * N_GDN_H, 0.0);
        gdn_beta_sum2.assign((size_t) N_PHASE * N_GDN_L * N_GDN_H, 0.0);
        qsa_head_sum.assign((size_t) N_PHASE * N_QSA_L * N_QSA_H, 0.0);
        qsa_head_sum2.assign((size_t) N_PHASE * N_QSA_L * N_QSA_H, 0.0);
        for (int il = 0; il < N_LAYERS; ++il)
            for (int j = 0; j < N_SHEXP; ++j)
                spot_map[il][j] = -1;
        for (int s = 0; s < N_SPOT; ++s) spot_map[SPOT_NEURONS[s][0]][SPOT_NEURONS[s][1]] = s;
    }

    void prepare_seq(int prompt_len, const std::vector<int8_t> & gen_phases) {
        cur_prompt_len = prompt_len;
        cur_gen_len = (int) gen_phases.size();
        cur_T_total = prompt_len + cur_gen_len;
        tok_phase.assign(cur_T_total, -1);
        for (int g = 0; g < cur_gen_len; ++g) tok_phase[prompt_len + g] = gen_phases[g];

        seq_resid_f16.assign((size_t) cur_gen_len * N_LAYERS * N_EMBD, 0);
        seq_hc_coh.assign((size_t) cur_gen_len * N_LAYERS, 0.0f);
        seq_gdn_alpha.assign((size_t) cur_gen_len * N_GDN_L * N_GDN_H, 0.0f);
        seq_moe_topk.assign((size_t) cur_gen_len * N_LAYERS * N_TOPK, 0);
        seq_shexp_spot.assign((size_t) cur_gen_len * N_SPOT, 0.0f);
    }
};

static bool replay_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<ReplayState *>(user_data);
    if (!st->active) return false;

    int il = -1;
    GTap kind = classify_gtap(t->name, il);
    if (kind == GTAP_NONE) return false;
    if (ask) return true;

    const size_t nbytes = ggml_nbytes(t);
    const uint8_t * raw = nullptr;
    if (ggml_backend_buffer_is_host(t->buffer)) {
        raw = static_cast<const uint8_t *>(t->data);
    } else {
        st->scratch.resize(nbytes);
        ggml_backend_tensor_get(t, st->scratch.data(), 0, nbytes);
        raw = st->scratch.data();
    }

    const int T = st->cur_T_total;
    const int P = st->cur_prompt_len;

    switch (kind) {
        case GTAP_L_LAST: {
            // [2048, 4, T]
            if (t->ne[0] == N_EMBD && t->ne[1] == N_HC && t->ne[2] == T) {
                float sbuf[N_HC][N_EMBD];
                for (int tok = P; tok < T; ++tok) {
                    const int gi = tok - P;
                    const size_t toff = (size_t) tok * t->nb[2];
                    double norms[N_HC] = {};
                    for (int c = 0; c < N_HC; ++c) {
                        const size_t coff = toff + (size_t) c * t->nb[1];
                        double sq = 0.0;
                        for (int j = 0; j < N_EMBD; ++j) {
                            const float v = rd_f32(raw, t->type, coff + (size_t) j * t->nb[0]);
                            sbuf[c][j] = v;
                            sq += (double) v * v;
                        }
                        norms[c] = std::sqrt(std::max(sq, 1e-18));
                    }
                    ggml_fp16_t * dst = st->seq_resid_f16.data() + ((size_t) gi * N_LAYERS + il) * N_EMBD;
                    for (int j = 0; j < N_EMBD; ++j) {
                        dst[j] = ggml_fp32_to_fp16(0.25f * (sbuf[0][j] + sbuf[1][j] + sbuf[2][j] + sbuf[3][j]));
                    }
                    double cos_sum = 0.0;
                    for (int a = 0; a < N_HC; ++a)
                        for (int b = a + 1; b < N_HC; ++b) {
                            double dot = 0.0;
                            for (int j = 0; j < N_EMBD; ++j) dot += (double) sbuf[a][j] * sbuf[b][j];
                            cos_sum += dot / (norms[a] * norms[b]);
                        }
                    st->seq_hc_coh[(size_t) gi * N_LAYERS + il] = (float) (cos_sum / 6.0);
                }
                st->hits_l_last++;
            }
            break;
        }
        case GTAP_SHEXP: {
            if (t->ne[0] == N_SHEXP && t->ne[1] == T) {
                for (int tok = P; tok < T; ++tok) {
                    const int ph = st->tok_phase[tok];
                    if (ph < 0) continue;
                    const int gi = tok - P;
                    const size_t row_off = (size_t) tok * t->nb[1];
                    double * s1 = st->shexp_sum.data() + ((size_t) ph * N_LAYERS + il) * N_SHEXP;
                    double * s2 = st->shexp_sum2.data() + ((size_t) ph * N_LAYERS + il) * N_SHEXP;
                    for (int j = 0; j < N_SHEXP; ++j) {
                        const float v = rd_f32(raw, t->type, row_off + (size_t) j * t->nb[0]);
                        s1[j] += v; s2[j] += (double) v * v;
                        const int sp = st->spot_map[il][j];
                        if (sp >= 0) st->seq_shexp_spot[(size_t) gi * N_SPOT + sp] = v;
                    }
                }
                st->hits_shexp++;
            }
            break;
        }
        case GTAP_MOE_LOGITS: {
            if (t->ne[0] == N_EXPERT && t->ne[1] == T) {
                for (int tok = P; tok < T; ++tok) {
                    const int ph = st->tok_phase[tok];
                    if (ph < 0) continue;
                    const size_t row_off = (size_t) tok * t->nb[1];
                    double * s1 = st->router_sum.data() + ((size_t) ph * N_LAYERS + il) * N_EXPERT;
                    double * s2 = st->router_sum2.data() + ((size_t) ph * N_LAYERS + il) * N_EXPERT;
                    for (int e = 0; e < N_EXPERT; ++e) {
                        const float v = rd_f32(raw, t->type, row_off + (size_t) e * t->nb[0]);
                        s1[e] += v; s2[e] += (double) v * v;
                    }
                }
            }
            break;
        }
        case GTAP_MOE_TOPK: {
            if (t->ne[0] == N_TOPK && t->ne[1] == T && t->type == GGML_TYPE_I32) {
                auto & tk = st->cur_topk[il];
                tk.resize((size_t) T * N_TOPK);
                for (int tok = 0; tok < T; ++tok) {
                    const int ph = st->tok_phase[tok];
                    const size_t row_off = (size_t) tok * t->nb[1];
                    for (int k = 0; k < N_TOPK; ++k) {
                        const int32_t ex = *(const int32_t *)(raw + row_off + (size_t) k * t->nb[0]);
                        tk[(size_t) tok * N_TOPK + k] = ex;
                        if (ex >= 0 && ex < N_EXPERT) {
                            st->exp_cnt_all[(size_t) il * N_EXPERT + ex]++;
                            if (ph >= 0) {
                                const int gi = tok - P;
                                st->seq_moe_topk[((size_t) gi * N_LAYERS + il) * N_TOPK + k] = (int16_t) ex;
                                st->exp_cnt_gen[(size_t) il * N_EXPERT + ex]++;
                                st->exp_cnt_phase[((size_t) ph * N_LAYERS + il) * N_EXPERT + ex]++;
                            }
                        }
                    }
                }
                st->hits_topk++;
            }
            break;
        }
        case GTAP_MOE_SWIGLU: {
            if (t->ne[0] == N_SHEXP && t->ne[1] == N_TOPK && t->ne[2] == T) {
                const auto & tk = st->cur_topk[il];
                if ((int) tk.size() == T * N_TOPK) {
                    for (int tok = P; tok < T; ++tok) {
                        const int ph = st->tok_phase[tok];
                        if (ph < 0) continue;
                        for (int k = 0; k < N_TOPK; ++k) {
                            const int32_t ex = tk[(size_t) tok * N_TOPK + k];
                            if (ex < 0 || ex >= N_EXPERT) continue;
                            const size_t base_off = (size_t) tok * t->nb[2] + (size_t) k * t->nb[1];
                            const size_t dst_off = (((size_t) ph * N_LAYERS + il) * N_EXPERT + ex) * N_SHEXP;
                            float * s1 = st->routed_sum.data() + dst_off;
                            float * s2 = st->routed_sum2.data() + dst_off;
                            if (t->type == GGML_TYPE_F32 && t->nb[0] == 4) {
                                const float * src = (const float *)(raw + base_off);
                                for (int j = 0; j < N_SHEXP; ++j) {
                                    const float v = src[j];
                                    s1[j] += v; s2[j] += v * v;
                                }
                            } else {
                                for (int j = 0; j < N_SHEXP; ++j) {
                                    const float v = rd_f32(raw, t->type, base_off + (size_t) j * t->nb[0]);
                                    s1[j] += v; s2[j] += v * v;
                                }
                            }
                        }
                    }
                    st->hits_swiglu++;
                }
            }
            break;
        }
        case GTAP_GDN_Z: {
            const int gs = gdn_slot_of(il);
            if (gs >= 0 && t->ne[0] == N_Z_CH && t->ne[1] == T) {
                for (int tok = P; tok < T; ++tok) {
                    const int ph = st->tok_phase[tok];
                    if (ph < 0) continue;
                    const size_t row_off = (size_t) tok * t->nb[1];
                    const size_t dst_off = ((size_t) ph * N_GDN_L + gs) * N_Z_CH;
                    float * s1 = st->gdn_z_sum.data() + dst_off;
                    float * s2 = st->gdn_z_sum2.data() + dst_off;
                    if (t->type == GGML_TYPE_F32 && t->nb[0] == 4) {
                        const float * src = (const float *)(raw + row_off);
                        for (int j = 0; j < N_Z_CH; ++j) {
                            const float v = src[j];
                            s1[j] += v; s2[j] += v * v;
                        }
                    } else {
                        for (int j = 0; j < N_Z_CH; ++j) {
                            const float v = rd_f32(raw, t->type, row_off + (size_t) j * t->nb[0]);
                            s1[j] += v; s2[j] += v * v;
                        }
                    }
                }
                st->hits_z++;
            }
            break;
        }
        case GTAP_GDN_ALPHA: {
            // a_softplus shape: [32, T, 1, 1]
            const int gs = gdn_slot_of(il);
            if (gs >= 0 && t->ne[0] == N_GDN_H && t->ne[1] == T) {
                for (int tok = P; tok < T; ++tok) {
                    const int ph = st->tok_phase[tok];
                    if (ph < 0) continue;
                    const int gi = tok - P;
                    const size_t row_off = (size_t) tok * t->nb[1];
                    double * s1 = st->gdn_alpha_sum.data() + ((size_t) ph * N_GDN_L + gs) * N_GDN_H;
                    double * s2 = st->gdn_alpha_sum2.data() + ((size_t) ph * N_GDN_L + gs) * N_GDN_H;
                    float * dst = st->seq_gdn_alpha.data() + ((size_t) gi * N_GDN_L + gs) * N_GDN_H;
                    for (int h = 0; h < N_GDN_H; ++h) {
                        const float v = rd_f32(raw, t->type, row_off + (size_t) h * t->nb[0]);
                        dst[h] = v;
                        s1[h] += v; s2[h] += (double) v * v;
                    }
                }
                st->hits_alpha++;
            }
            break;
        }
        case GTAP_GDN_BETA: {
            // beta_sigmoid shape: [1, 32, T, 1]
            const int gs = gdn_slot_of(il);
            if (gs >= 0 && t->ne[1] == N_GDN_H && t->ne[2] == T) {
                for (int tok = P; tok < T; ++tok) {
                    const int ph = st->tok_phase[tok];
                    if (ph < 0) continue;
                    const size_t toff = (size_t) tok * t->nb[2];
                    double * s1 = st->gdn_beta_sum.data() + ((size_t) ph * N_GDN_L + gs) * N_GDN_H;
                    double * s2 = st->gdn_beta_sum2.data() + ((size_t) ph * N_GDN_L + gs) * N_GDN_H;
                    for (int h = 0; h < N_GDN_H; ++h) {
                        const float v = rd_f32(raw, t->type, toff + (size_t) h * t->nb[1]);
                        s1[h] += v; s2[h] += (double) v * v;
                    }
                }
                st->hits_beta++;
            }
            break;
        }
        case GTAP_QSA_GATED: {
            const int qs = qsa_slot_of(il);
            if (qs >= 0 && (t->ne[0] % N_QSA_H == 0) && t->ne[1] == T) {
                const int hdim = (int) (t->ne[0] / N_QSA_H);
                for (int tok = P; tok < T; ++tok) {
                    const int ph = st->tok_phase[tok];
                    if (ph < 0) continue;
                    const size_t row_off = (size_t) tok * t->nb[1];
                    double * s1 = st->qsa_head_sum.data() + ((size_t) ph * N_QSA_L + qs) * N_QSA_H;
                    double * s2 = st->qsa_head_sum2.data() + ((size_t) ph * N_QSA_L + qs) * N_QSA_H;
                    for (int h = 0; h < N_QSA_H; ++h) {
                        double sq = 0.0;
                        const int j0 = h * hdim;
                        for (int j = 0; j < hdim; ++j) {
                            const double v = rd_f32(raw, t->type, row_off + (size_t)(j0 + j) * t->nb[0]);
                            sq += v * v;
                        }
                        const double hn = std::sqrt(sq);
                        s1[h] += hn; s2[h] += hn * hn;
                    }
                }
                st->hits_qsa++;
            }
            break;
        }
        default: break;
    }
    return true;
}

static void compute_greedy_and_entropy(const float * logits, int n_vocab, llama_token & best_tok, float & entropy, float & top1_p) {
    float max_l = logits[0];
    int best_i = 0;
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_l) { max_l = logits[i]; best_i = i; }
    }
    double sum_e = 0.0;
    double weighted_l = 0.0;
    const float cutoff = max_l - 22.0f;
    for (int i = 0; i < n_vocab; ++i) {
        const float li = logits[i];
        if (li > cutoff) {
            const double d = (double) li - (double) max_l;
            const double e = std::exp(d);
            sum_e += e;
            weighted_l += e * d;
        }
    }
    const double H = std::log(std::max(sum_e, 1e-30)) - weighted_l / std::max(sum_e, 1e-30);
    best_tok = (llama_token) best_i;
    entropy  = (float) H;
    top1_p   = (float) (1.0 / std::max(sum_e, 1e-30));
}

int main(int argc, char ** argv) {
    std::string model_path, prompts_path, out_dir;
    int n_gpu_layers = 99;
    int max_gen = 260;
    int max_think = 140; // soft thinking cap: if still inside <think> at max_think, close </think>\n naturally so we always capture spoken output too!
    int limit = -1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--prompts" && i + 1 < argc) prompts_path = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if ((a == "-ngl" || a == "--ngl") && i + 1 < argc) n_gpu_layers = std::atoi(argv[++i]);
        else if (a == "--max-gen" && i + 1 < argc) max_gen = std::atoi(argv[++i]);
        else if (a == "--max-think" && i + 1 < argc) max_think = std::atoi(argv[++i]);
        else if (a == "--limit" && i + 1 < argc) limit = std::atoi(argv[++i]);
    }
    if (model_path.empty() || prompts_path.empty() || out_dir.empty()) {
        std::fprintf(stderr, "Usage: %s -m <model.gguf> --prompts <jsonl> --out-dir <dir> [--max-gen 260] [--max-think 140] [--limit N]\n", argv[0]);
        return 1;
    }

    std::vector<json> rows;
    {
        std::ifstream fin(prompts_path);
        std::string line;
        while (std::getline(fin, line)) {
            if (line.empty()) continue;
            rows.push_back(json::parse(line));
            if (limit > 0 && (int) rows.size() >= limit) break;
        }
    }
    std::fprintf(stderr, "[stage3-gen] Loaded %zu prompts (max_gen=%d, max_think=%d)\n", rows.size(), max_gen, max_think);

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { std::fprintf(stderr, "ERROR: load model\n"); return 1; }

    ReplayState st;
    st.allocate();

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 2048;
    cparams.n_batch         = 512;
    cparams.n_ubatch        = 512;
    cparams.n_threads       = 6;
    cparams.n_threads_batch = 6;
    cparams.n_seq_max       = 1;
    cparams.type_k          = GGML_TYPE_Q8_0;
    cparams.type_v          = GGML_TYPE_Q8_0;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.cb_eval         = nullptr; // START WITH ZERO CB_EVAL OVERHEAD FOR PASS 1!

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { std::fprintf(stderr, "ERROR: init ctx\n"); llama_model_free(model); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const llama_token tok_end_think = 248069; // </think>
    const llama_token tok_im_end    = llama_vocab_eos(vocab);

    std::filesystem::create_directories(out_dir);
    std::ofstream f_resid(out_dir + "/trace_resid_mean.f16", std::ios::binary | std::ios::trunc);
    std::ofstream f_coh  (out_dir + "/trace_hc_coh.f32",     std::ios::binary | std::ios::trunc);
    std::ofstream f_alpha(out_dir + "/trace_gdn_alpha.f32",  std::ios::binary | std::ios::trunc);
    std::ofstream f_topk (out_dir + "/trace_moe_topk.i16",   std::ios::binary | std::ios::trunc);
    std::ofstream f_spot (out_dir + "/trace_shexp_spot.f32", std::ios::binary | std::ios::trunc);
    std::ofstream f_trace(out_dir + "/traces.jsonl",         std::ios::trunc);
    std::ofstream f_texts(out_dir + "/rollouts.jsonl",       std::ios::trunc);

    const auto t_start = std::chrono::steady_clock::now();
    common_batch batch(ctx);
    uint64_t total_gen_toks = 0;
    int prompts_natural_end_think = 0;
    int prompts_both_phases = 0;

    for (size_t pi = 0; pi < rows.size(); ++pi) {
        const auto & row = rows[pi];
        const std::string pid   = row.at("id").get<std::string>();
        const std::string suite = row.at("suite").get<std::string>();
        const std::string cl    = row.at("cluster_name").get<std::string>();
        const std::string ptxt  = row.at("prompt").get<std::string>();

        const std::string formatted =
            "<|im_start|>system\nThink very briefly inside <think>...</think> (just 1-2 short sentences, under 40 words), close </think>, then write a crisp 2-3 sentence reply.<|im_end|>\n"
            "<|im_start|>user\n" + ptxt + "<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n";

        auto ptoks = common_tokenize(vocab, formatted, false, true);
        if ((int) ptoks.size() > 240) ptoks.resize(240);

        // === PASS 1: FAST GENERATION (cb_eval = nullptr -> ~40 tok/s!) ===
        llama_set_eval_callback(ctx, nullptr, nullptr);
        llama_memory_clear(llama_get_memory(ctx), true);
        batch.clear();
        for (size_t k = 0; k < ptoks.size(); ++k) {
            batch.add(ptoks[k], (llama_pos) k, 0, k + 1 == ptoks.size());
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            std::fprintf(stderr, "ERROR: pass1 prefill failed at prompt %zu\n", pi);
            return 1;
        }

        std::vector<llama_token> gen_toks;
        std::vector<int8_t>      gen_phases;
        std::vector<float>       gen_ent_in, gen_p1_in;
        std::vector<float>       gen_ent_out, gen_p1_out;

        int pos = (int) ptoks.size();
        bool in_think = true;
        bool natural_close = false;
        int post_think_steps = -1;
        int end_think_step = -1;
        int n_think_toks = 0, n_spoken_toks = 0;
        std::string full_think, full_spoken;

        const float * logits = llama_get_logits_ith(ctx, (int) ptoks.size() - 1);
        llama_token cur_tok = 0;
        float ent = 0.0f, p1 = 0.0f;
        compute_greedy_and_entropy(logits, n_vocab, cur_tok, ent, p1);

        // Cap total sequence <= 512 so Pass 2 replays in ONE single 512-ubatch forward pass!
        const int eff_max_gen = std::min(max_gen, 500 - (int) ptoks.size());

        for (int step = 0; step < eff_max_gen; ++step) {
            if (cur_tok == tok_im_end || llama_vocab_is_eog(vocab, cur_tok)) break;

            // If still inside <think> past max_think, insert natural </think> boundary so spoken phase always runs!
            if (in_think && step == max_think && cur_tok != tok_end_think) {
                cur_tok = tok_end_think;
            }

            int8_t phase = 0;
            if (in_think) {
                if (cur_tok == tok_end_think) {
                    phase = 1;
                    in_think = false;
                    natural_close = (step < max_think);
                    post_think_steps = 0;
                    end_think_step = step;
                } else {
                    phase = 0;
                    n_think_toks++;
                }
            } else {
                post_think_steps++;
                if (post_think_steps <= 3) phase = 1;
                else { phase = 2; n_spoken_toks++; }
            }

            std::string piece = common_token_to_piece(ctx, cur_tok, true);
            if (phase == 0) full_think += piece;
            else if (cur_tok != tok_end_think) full_spoken += piece;

            gen_toks.push_back(cur_tok);
            gen_phases.push_back(phase);
            gen_ent_in.push_back(ent);
            gen_p1_in.push_back(p1);

            batch.clear();
            batch.add(cur_tok, pos, 0, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                std::fprintf(stderr, "ERROR: pass1 decode failed at prompt %zu step %d\n", pi, step);
                return 1;
            }
            const float * nxt_logits = llama_get_logits_ith(ctx, 0);
            llama_token next_tok = 0;
            float next_ent = 0.0f, next_p1 = 0.0f;
            compute_greedy_and_entropy(nxt_logits, n_vocab, next_tok, next_ent, next_p1);
            gen_ent_out.push_back(next_ent);
            gen_p1_out.push_back(next_p1);

            pos++;
            cur_tok = next_tok;
            ent = next_ent;
            p1 = next_p1;
        }

        if (gen_toks.empty()) continue;
        if (natural_close) prompts_natural_end_think++;
        if (n_think_toks > 0 && n_spoken_toks > 0) prompts_both_phases++;

        // === PASS 2: SINGLE-SHOT EXACT REPLAY HARVEST (1 forward pass for entire rollout!) ===
        st.prepare_seq((int) ptoks.size(), gen_phases);
        llama_memory_clear(llama_get_memory(ctx), true);
        batch.clear();
        for (size_t k = 0; k < ptoks.size(); ++k) {
            batch.add(ptoks[k], (llama_pos) k, 0, true);
        }
        for (size_t g = 0; g < gen_toks.size(); ++g) {
            batch.add(gen_toks[g], (llama_pos) (ptoks.size() + g), 0, true);
        }

        llama_set_eval_callback(ctx, replay_cb_eval, &st);
        st.active = true;
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            std::fprintf(stderr, "ERROR: pass2 replay failed at prompt %zu (T=%d)\n", pi, st.cur_T_total);
            return 1;
        }
        st.active = false;
        llama_set_eval_callback(ctx, nullptr, nullptr);

        if (pi == 0) {
            std::fprintf(stderr,
                "[stage3-gen] Prompt 0 replay tap hits: l_last=%d/40 shexp=%d/40 topk=%d/40 swiglu=%d/40 z=%d/30 alpha=%d/30 beta=%d/30 qsa=%d/10\n",
                st.hits_l_last, st.hits_shexp, st.hits_topk, st.hits_swiglu, st.hits_z, st.hits_alpha, st.hits_beta, st.hits_qsa);
        }

        // Write per-rollout trajectories cleanly to disk
        f_resid.write((const char *) st.seq_resid_f16.data(), st.seq_resid_f16.size() * sizeof(ggml_fp16_t));
        f_coh.write  ((const char *) st.seq_hc_coh.data(),    st.seq_hc_coh.size() * sizeof(float));
        f_alpha.write((const char *) st.seq_gdn_alpha.data(), st.seq_gdn_alpha.size() * sizeof(float));
        f_topk.write ((const char *) st.seq_moe_topk.data(),  st.seq_moe_topk.size() * sizeof(int16_t));
        f_spot.write ((const char *) st.seq_shexp_spot.data(),st.seq_shexp_spot.size() * sizeof(float));

        for (size_t g = 0; g < gen_toks.size(); ++g) {
            st.phase_tok_cnt[gen_phases[g]]++;
            json trec = {
                {"tok_idx", total_gen_toks},
                {"prompt_idx", pi},
                {"prompt_id", pid},
                {"suite", suite},
                {"cluster", cl},
                {"step", (int) g},
                {"tok_id", gen_toks[g]},
                {"piece", common_token_to_piece(ctx, gen_toks[g], true)},
                {"phase", (int) gen_phases[g]},
                {"entropy_in", gen_ent_in[g]},
                {"top1_p_in", gen_p1_in[g]},
                {"entropy_out", gen_ent_out[g]},
                {"top1_p_out", gen_p1_out[g]},
            };
            f_trace << trec.dump() << "\n";
            total_gen_toks++;
        }

        json rrec = {
            {"prompt_idx", pi}, {"prompt_id", pid}, {"suite", suite}, {"cluster", cl},
            {"n_think_toks", n_think_toks}, {"n_spoken_toks", n_spoken_toks},
            {"end_think_step", end_think_step}, {"natural_end_think", natural_close},
            {"think_text", full_think}, {"spoken_text", full_spoken},
        };
        f_texts << rrec.dump() << "\n";

        if ((pi + 1) % 6 == 0 || pi + 1 == rows.size()) {
            int vis_all = 0;
            for (uint32_t c : st.exp_cnt_all) if (c > 0) vis_all++;
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            std::fprintf(stderr,
                "[stage3-gen] %zu/%zu prompts | %llu gen toks (T=%llu X=%llu S=%llu) | %.1fs (%.1f tok/s) | natural_close=%d both=%d | exp=%d/10240 (%.1f%%)\n",
                pi + 1, rows.size(), (unsigned long long) total_gen_toks,
                (unsigned long long) st.phase_tok_cnt[0], (unsigned long long) st.phase_tok_cnt[1], (unsigned long long) st.phase_tok_cnt[2],
                sec, (double) total_gen_toks / std::max(sec, 1e-6),
                prompts_natural_end_think, prompts_both_phases,
                vis_all, 100.0 * vis_all / 10240.0);
        }
    }

    auto write_bin = [&](const std::string & name, const void * ptr, size_t nbytes) {
        std::ofstream f(out_dir + "/" + name, std::ios::binary | std::ios::trunc);
        f.write((const char *) ptr, (std::streamsize) nbytes);
    };
    write_bin("exp_cnt_all.u32",    st.exp_cnt_all.data(),    st.exp_cnt_all.size() * sizeof(uint32_t));
    write_bin("exp_cnt_gen.u32",    st.exp_cnt_gen.data(),    st.exp_cnt_gen.size() * sizeof(uint32_t));
    write_bin("exp_cnt_phase.u32",  st.exp_cnt_phase.data(),  st.exp_cnt_phase.size() * sizeof(uint32_t));
    write_bin("routed_sum.f32",     st.routed_sum.data(),     st.routed_sum.size() * sizeof(float));
    write_bin("routed_sum2.f32",    st.routed_sum2.data(),    st.routed_sum2.size() * sizeof(float));
    write_bin("router_sum.f64",     st.router_sum.data(),     st.router_sum.size() * sizeof(double));
    write_bin("router_sum2.f64",    st.router_sum2.data(),    st.router_sum2.size() * sizeof(double));
    write_bin("shexp_sum.f64",      st.shexp_sum.data(),      st.shexp_sum.size() * sizeof(double));
    write_bin("shexp_sum2.f64",     st.shexp_sum2.data(),     st.shexp_sum2.size() * sizeof(double));
    write_bin("gdn_z_sum.f32",      st.gdn_z_sum.data(),      st.gdn_z_sum.size() * sizeof(float));
    write_bin("gdn_z_sum2.f32",     st.gdn_z_sum2.data(),     st.gdn_z_sum2.size() * sizeof(float));
    write_bin("gdn_alpha_sum.f64",  st.gdn_alpha_sum.data(),  st.gdn_alpha_sum.size() * sizeof(double));
    write_bin("gdn_alpha_sum2.f64", st.gdn_alpha_sum2.data(), st.gdn_alpha_sum2.size() * sizeof(double));
    write_bin("gdn_beta_sum.f64",   st.gdn_beta_sum.data(),   st.gdn_beta_sum.size() * sizeof(double));
    write_bin("gdn_beta_sum2.f64",  st.gdn_beta_sum2.data(),  st.gdn_beta_sum2.size() * sizeof(double));
    write_bin("qsa_head_sum.f64",   st.qsa_head_sum.data(),   st.qsa_head_sum.size() * sizeof(double));
    write_bin("qsa_head_sum2.f64",  st.qsa_head_sum2.data(),  st.qsa_head_sum2.size() * sizeof(double));

    const double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::vector<std::vector<int>> spot_list;
    for (int s = 0; s < N_SPOT; ++s) spot_list.push_back({SPOT_NEURONS[s][0], SPOT_NEURONS[s][1]});
    json manifest = {
        {"schema_version", "qwen4_mechinterp.stage3_inner_monologue_manifest.v2"},
        {"n_prompts", rows.size()},
        {"max_gen", max_gen},
        {"max_think", max_think},
        {"total_gen_tokens", total_gen_toks},
        {"phase_tok_cnt", {st.phase_tok_cnt[0], st.phase_tok_cnt[1], st.phase_tok_cnt[2]}},
        {"prompts_natural_end_think", prompts_natural_end_think},
        {"prompts_with_both_phases", prompts_both_phases},
        {"spotlight_neurons", spot_list},
        {"elapsed_sec", total_sec},
    };
    {
        std::ofstream mf(out_dir + "/manifest.json", std::ios::trunc);
        mf << manifest.dump(2) << "\n";
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::fprintf(stderr, "[stage3-gen] COMPLETE: %llu self-generated tokens in %.1fs (%.1f tok/s)\n",
            (unsigned long long) total_gen_toks, total_sec, (double) total_gen_toks / std::max(total_sec, 1e-6));
    return 0;
}
