// llama-harvest.cpp — Zero-patch 5-level whole-brain activation & neuron harvester
// for Qwen4-35B-A3B-Cyber (`qwen4exp`) using stock llama.cpp `cb_eval`.
//
// Two-pass + B-sequence batched acceleration (100% causally exact!):
//   Pass 1 (cb_eval OFF): prefill B prompt prefixes (seq_id = 0..B-1) in fused Metal/CUDA batches.
//   Pass 2 (cb_eval ON) : decode ONLY the B final tokens together -> amortizes cb_eval GPU syncs Bx!
//
// Captures last-token activations across all 40 layers (30 GDN + 10 QSA + PLE L1):
//   1. l_last-{il}                  : [4, 2048]  FP16 (all 4 HC residual streams)
//   2. result_norm                  : [2048]     FP32 (final normalized residual)
//   3. ffn_swiglu-{il}              : [512]      FP16 (20,480 shared-expert SwiGLU neurons)
//   4. shared_expert_gate_sigmoid   : [1]        FP32 (40 shared-expert sigmoid gates)
//   5. ffn_moe_logits-{il}          : [256]      FP16 (10,240 MoE router logits)
//   6. ffn_moe_topk-{il}            : [8]        I32  (active top-8 expert IDs)
//   7. ffn_moe_weights_norm-{il}    : [8]        FP16 (active top-8 normalized weights)
//   8. ffn_moe_swiglu-{il}          : [8, 512]   FP16 (active routed MoE SwiGLU neurons)
//   9. beta_sigmoid / a_softplus    : [32]       FP32 (30 GDN recurrent update/decay heads)
//  10. top16 next-token logits      : [16]       I32 + FP32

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
#include <numeric>
#include <string>
#include <vector>

using json = nlohmann::json;

static constexpr int N_LAYERS = 40;
static constexpr int N_HC     = 4;
static constexpr int N_EMBD   = 2048;
static constexpr int N_SHEXP  = 512;
static constexpr int N_EXPERT = 256;
static constexpr int N_TOPK   = 8;
static constexpr int N_GDN_H  = 32;
static constexpr int N_TOP_LG = 16;

struct HarvestState {
    bool active = false;
    bool verbose_shapes = false;
    int  cur_B = 1;
    int  group_idx = 0;

    std::vector<uint8_t> scratch;

    // Batched per-group buffers [B, ...]
    std::vector<ggml_fp16_t> l_last;        // [B * 40 * 4 * 2048]
    std::vector<float>       result_norm;   // [B * 2048]
    std::vector<ggml_fp16_t> shexp_swiglu;  // [B * 40 * 512]
    std::vector<float>       shexp_gate;    // [B * 40]
    std::vector<ggml_fp16_t> moe_logits;    // [B * 40 * 256]
    std::vector<int32_t>     moe_topk;      // [B * 40 * 8]
    std::vector<ggml_fp16_t> moe_weights;   // [B * 40 * 8]
    std::vector<ggml_fp16_t> moe_swiglu;    // [B * 40 * 8 * 512]
    std::vector<float>       gdn_beta;      // [B * 40 * 32]
    std::vector<float>       gdn_alpha;     // [B * 40 * 32]

    // Hit counters on group 0 verification
    int hits_l_last = 0;
    int hits_result_norm = 0;
    int hits_shexp_swiglu = 0;
    int hits_shexp_gate = 0;
    int hits_moe_logits = 0;
    int hits_moe_topk = 0;
    int hits_moe_weights = 0;
    int hits_moe_swiglu = 0;
    int hits_gdn_beta = 0;
    int hits_gdn_alpha = 0;

    void allocate(int max_B) {
        l_last.resize((size_t) max_B * N_LAYERS * N_HC * N_EMBD);
        result_norm.resize((size_t) max_B * N_EMBD);
        shexp_swiglu.resize((size_t) max_B * N_LAYERS * N_SHEXP);
        shexp_gate.resize((size_t) max_B * N_LAYERS);
        moe_logits.resize((size_t) max_B * N_LAYERS * N_EXPERT);
        moe_topk.resize((size_t) max_B * N_LAYERS * N_TOPK);
        moe_weights.resize((size_t) max_B * N_LAYERS * N_TOPK);
        moe_swiglu.resize((size_t) max_B * N_LAYERS * N_TOPK * N_SHEXP);
        gdn_beta.resize((size_t) max_B * N_LAYERS * N_GDN_H);
        gdn_alpha.resize((size_t) max_B * N_LAYERS * N_GDN_H);
    }

    void reset_group(int B) {
        cur_B = B;
        std::fill(l_last.begin(), l_last.begin() + (size_t) B * N_LAYERS * N_HC * N_EMBD, (ggml_fp16_t) 0);
        std::fill(result_norm.begin(), result_norm.begin() + (size_t) B * N_EMBD, 0.0f);
        std::fill(shexp_swiglu.begin(), shexp_swiglu.begin() + (size_t) B * N_LAYERS * N_SHEXP, (ggml_fp16_t) 0);
        std::fill(shexp_gate.begin(), shexp_gate.begin() + (size_t) B * N_LAYERS, 0.0f);
        std::fill(moe_logits.begin(), moe_logits.begin() + (size_t) B * N_LAYERS * N_EXPERT, (ggml_fp16_t) 0);
        std::fill(moe_topk.begin(), moe_topk.begin() + (size_t) B * N_LAYERS * N_TOPK, -1);
        std::fill(moe_weights.begin(), moe_weights.begin() + (size_t) B * N_LAYERS * N_TOPK, (ggml_fp16_t) 0);
        std::fill(moe_swiglu.begin(), moe_swiglu.begin() + (size_t) B * N_LAYERS * N_TOPK * N_SHEXP, (ggml_fp16_t) 0);
        std::fill(gdn_beta.begin(), gdn_beta.begin() + (size_t) B * N_LAYERS * N_GDN_H, 0.0f);
        std::fill(gdn_alpha.begin(), gdn_alpha.begin() + (size_t) B * N_LAYERS * N_GDN_H, 0.0f);
    }
};

enum TapKind {
    TAP_NONE = 0,
    TAP_L_LAST,
    TAP_RESULT_NORM,
    TAP_SHEXP_SWIGLU,
    TAP_SHEXP_GATE,
    TAP_MOE_LOGITS,
    TAP_MOE_TOPK,
    TAP_MOE_WEIGHTS,
    TAP_MOE_SWIGLU,
    TAP_GDN_BETA,
    TAP_GDN_ALPHA,
};

static bool parse_prefix_layer(const char * name, const char * prefix, int & il_out) {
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

static TapKind classify_tensor(const char * name, int & il) {
    il = -1;
    if (std::strcmp(name, "result_norm") == 0) return TAP_RESULT_NORM;
    if (parse_prefix_layer(name, "l_last-", il)) return TAP_L_LAST;
    if (parse_prefix_layer(name, "ffn_swiglu-", il)) return TAP_SHEXP_SWIGLU;
    if (parse_prefix_layer(name, "shared_expert_gate_sigmoid-", il)) return TAP_SHEXP_GATE;
    if (parse_prefix_layer(name, "ffn_moe_logits-", il)) return TAP_MOE_LOGITS;
    if (parse_prefix_layer(name, "ffn_moe_topk-", il)) return TAP_MOE_TOPK;
    if (parse_prefix_layer(name, "ffn_moe_weights_norm-", il)) return TAP_MOE_WEIGHTS;
    if (parse_prefix_layer(name, "ffn_moe_swiglu-", il)) return TAP_MOE_SWIGLU;
    if (parse_prefix_layer(name, "beta_sigmoid-", il)) return TAP_GDN_BETA;
    if (parse_prefix_layer(name, "a_softplus-", il)) return TAP_GDN_ALPHA;
    return TAP_NONE;
}

static inline float read_f32(const uint8_t * base, ggml_type type, size_t off) {
    if (type == GGML_TYPE_F32)  return *(const float *)(base + off);
    if (type == GGML_TYPE_F16)  return ggml_fp16_to_fp32(*(const ggml_fp16_t *)(base + off));
    if (type == GGML_TYPE_BF16) return ggml_bf16_to_fp32(*(const ggml_bf16_t *)(base + off));
    return 0.0f;
}

static bool harvest_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<HarvestState *>(user_data);
    if (!st->active) return false;

    int il = -1;
    TapKind kind = classify_tensor(t->name, il);
    if (kind == TAP_NONE) return false;
    if (ask) return true;

    if (st->verbose_shapes && (il <= 1 || il == 3 || il == 39 || il == -1)) {
        std::fprintf(stderr, "  [SHAPE] %-32s type=%-4s ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu]\n",
                t->name, ggml_type_name(t->type),
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                t->nb[0], t->nb[1], t->nb[2], t->nb[3]);
    }

    const bool is_host = ggml_backend_buffer_is_host(t->buffer);
    const size_t nbytes = ggml_nbytes(t);
    const uint8_t * raw = nullptr;
    if (is_host) {
        raw = static_cast<const uint8_t *>(t->data);
    } else {
        st->scratch.resize(nbytes);
        ggml_backend_tensor_get(t, st->scratch.data(), 0, nbytes);
        raw = st->scratch.data();
    }

    const int B = st->cur_B;

    switch (kind) {
        case TAP_L_LAST: {
            // [2048, 4, B]
            if (t->ne[0] == N_EMBD && t->ne[1] == N_HC && t->ne[2] == B) {
                for (int b = 0; b < B; ++b) {
                    ggml_fp16_t * dst = st->l_last.data() + ((size_t) b * N_LAYERS + il) * N_HC * N_EMBD;
                    for (int h = 0; h < N_HC; ++h) {
                        for (int d = 0; d < N_EMBD; ++d) {
                            const size_t off = (size_t) b * t->nb[2] + (size_t) h * t->nb[1] + (size_t) d * t->nb[0];
                            dst[h * N_EMBD + d] = ggml_fp32_to_fp16(read_f32(raw, t->type, off));
                        }
                    }
                }
                if (st->group_idx == 0) st->hits_l_last++;
            }
            break;
        }
        case TAP_RESULT_NORM: {
            // [2048, B]
            if (t->ne[0] == N_EMBD && t->ne[1] == B) {
                for (int b = 0; b < B; ++b) {
                    float * dst = st->result_norm.data() + (size_t) b * N_EMBD;
                    for (int d = 0; d < N_EMBD; ++d) {
                        dst[d] = read_f32(raw, t->type, (size_t) b * t->nb[1] + (size_t) d * t->nb[0]);
                    }
                }
                if (st->group_idx == 0) st->hits_result_norm++;
            }
            break;
        }
        case TAP_SHEXP_SWIGLU: {
            // [512, B, 1]
            if (t->ne[0] == N_SHEXP && t->ne[1] == B && t->ne[2] == 1) {
                for (int b = 0; b < B; ++b) {
                    ggml_fp16_t * dst = st->shexp_swiglu.data() + ((size_t) b * N_LAYERS + il) * N_SHEXP;
                    for (int j = 0; j < N_SHEXP; ++j) {
                        dst[j] = ggml_fp32_to_fp16(read_f32(raw, t->type, (size_t) b * t->nb[1] + (size_t) j * t->nb[0]));
                    }
                }
                if (st->group_idx == 0) st->hits_shexp_swiglu++;
            }
            break;
        }
        case TAP_SHEXP_GATE: {
            // [1, B]
            if (t->ne[0] == 1 && t->ne[1] == B) {
                for (int b = 0; b < B; ++b) {
                    st->shexp_gate[(size_t) b * N_LAYERS + il] = read_f32(raw, t->type, (size_t) b * t->nb[1]);
                }
                if (st->group_idx == 0) st->hits_shexp_gate++;
            }
            break;
        }
        case TAP_MOE_LOGITS: {
            // [256, B]
            if (t->ne[0] == N_EXPERT && t->ne[1] == B) {
                for (int b = 0; b < B; ++b) {
                    ggml_fp16_t * dst = st->moe_logits.data() + ((size_t) b * N_LAYERS + il) * N_EXPERT;
                    for (int e = 0; e < N_EXPERT; ++e) {
                        dst[e] = ggml_fp32_to_fp16(read_f32(raw, t->type, (size_t) b * t->nb[1] + (size_t) e * t->nb[0]));
                    }
                }
                if (st->group_idx == 0) st->hits_moe_logits++;
            }
            break;
        }
        case TAP_MOE_TOPK: {
            // [8, B] I32
            if (t->ne[0] == N_TOPK && t->ne[1] == B && t->type == GGML_TYPE_I32) {
                for (int b = 0; b < B; ++b) {
                    int32_t * dst = st->moe_topk.data() + ((size_t) b * N_LAYERS + il) * N_TOPK;
                    for (int k = 0; k < N_TOPK; ++k) {
                        dst[k] = *(const int32_t *)(raw + (size_t) b * t->nb[1] + (size_t) k * t->nb[0]);
                    }
                }
                if (st->group_idx == 0) st->hits_moe_topk++;
            }
            break;
        }
        case TAP_MOE_WEIGHTS: {
            // [8, B] or [1, 8, B]
            if (t->ne[0] == N_TOPK && t->ne[1] == B) {
                for (int b = 0; b < B; ++b) {
                    ggml_fp16_t * dst = st->moe_weights.data() + ((size_t) b * N_LAYERS + il) * N_TOPK;
                    for (int k = 0; k < N_TOPK; ++k) {
                        dst[k] = ggml_fp32_to_fp16(read_f32(raw, t->type, (size_t) b * t->nb[1] + (size_t) k * t->nb[0]));
                    }
                }
                if (st->group_idx == 0) st->hits_moe_weights++;
            } else if (t->ne[0] == 1 && t->ne[1] == N_TOPK && t->ne[2] == B) {
                for (int b = 0; b < B; ++b) {
                    ggml_fp16_t * dst = st->moe_weights.data() + ((size_t) b * N_LAYERS + il) * N_TOPK;
                    for (int k = 0; k < N_TOPK; ++k) {
                        dst[k] = ggml_fp32_to_fp16(read_f32(raw, t->type, (size_t) b * t->nb[2] + (size_t) k * t->nb[1]));
                    }
                }
                if (st->group_idx == 0) st->hits_moe_weights++;
            }
            break;
        }
        case TAP_MOE_SWIGLU: {
            // [512, 8, B]
            if (t->ne[0] == N_SHEXP && t->ne[1] == N_TOPK && t->ne[2] == B) {
                for (int b = 0; b < B; ++b) {
                    ggml_fp16_t * dst = st->moe_swiglu.data() + ((size_t) b * N_LAYERS + il) * N_TOPK * N_SHEXP;
                    for (int k = 0; k < N_TOPK; ++k) {
                        for (int j = 0; j < N_SHEXP; ++j) {
                            const size_t off = (size_t) b * t->nb[2] + (size_t) k * t->nb[1] + (size_t) j * t->nb[0];
                            dst[k * N_SHEXP + j] = ggml_fp32_to_fp16(read_f32(raw, t->type, off));
                        }
                    }
                }
                if (st->group_idx == 0) st->hits_moe_swiglu++;
            }
            break;
        }
        case TAP_GDN_BETA: {
            // [32, B], [32, 1, B], [1, 32, B], or [1, 32, 1, B]
            if (t->ne[0] == N_GDN_H && t->ne[1] == B && t->ne[2] == 1) {
                for (int b = 0; b < B; ++b) {
                    float * dst = st->gdn_beta.data() + ((size_t) b * N_LAYERS + il) * N_GDN_H;
                    for (int h = 0; h < N_GDN_H; ++h) dst[h] = read_f32(raw, t->type, (size_t) b * t->nb[1] + (size_t) h * t->nb[0]);
                }
                if (st->group_idx == 0) st->hits_gdn_beta++;
            } else if (t->ne[0] == N_GDN_H && t->ne[1] == 1 && t->ne[2] == B) {
                for (int b = 0; b < B; ++b) {
                    float * dst = st->gdn_beta.data() + ((size_t) b * N_LAYERS + il) * N_GDN_H;
                    for (int h = 0; h < N_GDN_H; ++h) dst[h] = read_f32(raw, t->type, (size_t) b * t->nb[2] + (size_t) h * t->nb[0]);
                }
                if (st->group_idx == 0) st->hits_gdn_beta++;
            } else if (t->ne[0] == 1 && t->ne[1] == N_GDN_H && t->ne[2] == B && t->ne[3] == 1) {
                for (int b = 0; b < B; ++b) {
                    float * dst = st->gdn_beta.data() + ((size_t) b * N_LAYERS + il) * N_GDN_H;
                    for (int h = 0; h < N_GDN_H; ++h) dst[h] = read_f32(raw, t->type, (size_t) b * t->nb[2] + (size_t) h * t->nb[1]);
                }
                if (st->group_idx == 0) st->hits_gdn_beta++;
            } else if (t->ne[0] == 1 && t->ne[1] == N_GDN_H && t->ne[2] == 1 && t->ne[3] == B) {
                for (int b = 0; b < B; ++b) {
                    float * dst = st->gdn_beta.data() + ((size_t) b * N_LAYERS + il) * N_GDN_H;
                    for (int h = 0; h < N_GDN_H; ++h) dst[h] = read_f32(raw, t->type, (size_t) b * t->nb[3] + (size_t) h * t->nb[1]);
                }
                if (st->group_idx == 0) st->hits_gdn_beta++;
            } else if (st->group_idx == 0 && il <= 1) {
                std::fprintf(stderr, "  [MISS] %s ne=[%lld,%lld,%lld,%lld]\n", t->name,
                        (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
            }
            break;
        }
        case TAP_GDN_ALPHA: {
            if (t->ne[0] == N_GDN_H && t->ne[1] == B && t->ne[2] == 1) {
                for (int b = 0; b < B; ++b) {
                    float * dst = st->gdn_alpha.data() + ((size_t) b * N_LAYERS + il) * N_GDN_H;
                    for (int h = 0; h < N_GDN_H; ++h) dst[h] = read_f32(raw, t->type, (size_t) b * t->nb[1] + (size_t) h * t->nb[0]);
                }
                if (st->group_idx == 0) st->hits_gdn_alpha++;
            } else if (t->ne[0] == N_GDN_H && t->ne[1] == 1 && t->ne[2] == B) {
                for (int b = 0; b < B; ++b) {
                    float * dst = st->gdn_alpha.data() + ((size_t) b * N_LAYERS + il) * N_GDN_H;
                    for (int h = 0; h < N_GDN_H; ++h) dst[h] = read_f32(raw, t->type, (size_t) b * t->nb[2] + (size_t) h * t->nb[0]);
                }
                if (st->group_idx == 0) st->hits_gdn_alpha++;
            } else if (t->ne[0] == 1 && t->ne[1] == N_GDN_H && t->ne[2] == B && t->ne[3] == 1) {
                for (int b = 0; b < B; ++b) {
                    float * dst = st->gdn_alpha.data() + ((size_t) b * N_LAYERS + il) * N_GDN_H;
                    for (int h = 0; h < N_GDN_H; ++h) dst[h] = read_f32(raw, t->type, (size_t) b * t->nb[2] + (size_t) h * t->nb[1]);
                }
                if (st->group_idx == 0) st->hits_gdn_alpha++;
            } else if (t->ne[0] == 1 && t->ne[1] == N_GDN_H && t->ne[2] == 1 && t->ne[3] == B) {
                for (int b = 0; b < B; ++b) {
                    float * dst = st->gdn_alpha.data() + ((size_t) b * N_LAYERS + il) * N_GDN_H;
                    for (int h = 0; h < N_GDN_H; ++h) dst[h] = read_f32(raw, t->type, (size_t) b * t->nb[3] + (size_t) h * t->nb[1]);
                }
                if (st->group_idx == 0) st->hits_gdn_alpha++;
            } else if (st->group_idx == 0 && il <= 1) {
                std::fprintf(stderr, "  [MISS] %s ne=[%lld,%lld,%lld,%lld]\n", t->name,
                        (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
            }
            break;
        }
        default:
            break;
    }
    return true;
}

static void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage: %s -m <model.gguf> --prompts <prompts.jsonl> --out-dir <dir> [--ngl 99] [--ctx 4096] [--batch-seqs 16] [--raw] [--no-prefix-share] [--limit N]\n",
        prog);
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string prompts_path;
    std::string out_dir;
    int n_gpu_layers = 99;
    int n_ctx = 4096;
    int batch_seqs = 16;
    int limit = -1;
    bool raw_prompt = false;
    bool prefix_share = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--prompts" && i + 1 < argc) {
            prompts_path = argv[++i];
        } else if (a == "--out-dir" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if ((a == "-ngl" || a == "--ngl") && i + 1 < argc) {
            n_gpu_layers = std::atoi(argv[++i]);
        } else if ((a == "-c" || a == "--ctx") && i + 1 < argc) {
            n_ctx = std::atoi(argv[++i]);
        } else if (a == "--batch-seqs" && i + 1 < argc) {
            batch_seqs = std::max(1, std::atoi(argv[++i]));
        } else if (a == "--limit" && i + 1 < argc) {
            limit = std::atoi(argv[++i]);
        } else if (a == "--raw") {
            raw_prompt = true;
        } else if (a == "--no-prefix-share") {
            prefix_share = false;
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty() || prompts_path.empty() || out_dir.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    std::vector<json> rows;
    {
        std::ifstream fin(prompts_path);
        if (!fin) {
            std::fprintf(stderr, "ERROR: cannot open %s\n", prompts_path.c_str());
            return 1;
        }
        std::string line;
        while (std::getline(fin, line)) {
            if (line.empty()) continue;
            rows.push_back(json::parse(line));
            if (limit > 0 && (int) rows.size() >= limit) break;
        }
    }
    const size_t N = rows.size();
    std::fprintf(stderr, "[llama-harvest] Loaded %zu prompts from %s (batch_seqs=%d)\n",
            N, prompts_path.c_str(), batch_seqs);

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load model %s\n", model_path.c_str());
        return 1;
    }

    HarvestState hstate;
    hstate.allocate(batch_seqs);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx             = (uint32_t) std::max<int>(n_ctx, batch_seqs * 384);
    cparams.n_batch           = 512;
    cparams.n_ubatch          = 512;
    cparams.n_threads         = 6;
    cparams.n_threads_batch   = 6;
    cparams.n_seq_max         = (uint32_t) batch_seqs;
    cparams.type_k            = GGML_TYPE_Q8_0;
    cparams.type_v            = GGML_TYPE_Q8_0;
    cparams.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.cb_eval           = harvest_cb_eval;
    cparams.cb_eval_user_data = &hstate;

    std::filesystem::create_directories(out_dir);

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "ERROR: failed to create llama_context\n");
        llama_model_free(model);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    // Pre-tokenize all prompts up front
    std::vector<std::vector<llama_token>> all_tokens(N);
    std::vector<int32_t> prompt_tok_counts(N, 0);
    for (size_t i = 0; i < N; ++i) {
        const std::string prompt_txt = rows[i].at("prompt").get<std::string>();
        const std::string formatted = raw_prompt
            ? prompt_txt
            : ("<|im_start|>user\n" + prompt_txt + "<|im_end|>\n<|im_start|>assistant\n");
        auto toks = common_tokenize(vocab, formatted, /*add_special=*/false, /*parse_special=*/true);
        if (toks.empty()) {
            std::fprintf(stderr, "ERROR: prompt %zu tokenized empty\n", i);
            return 1;
        }
        if ((int) toks.size() > 384) toks.resize(384);
        prompt_tok_counts[i] = (int32_t) toks.size();
        all_tokens[i] = std::move(toks);
    }

    auto open_bin = [&](const std::string & name) -> std::ofstream {
        std::ofstream f(out_dir + "/" + name, std::ios::binary | std::ios::trunc);
        if (!f) {
            std::fprintf(stderr, "ERROR: cannot open output %s/%s\n", out_dir.c_str(), name.c_str());
            std::exit(1);
        }
        return f;
    };

    auto f_l_last       = open_bin("l_last.f16");
    auto f_result_norm  = open_bin("result_norm.f32");
    auto f_shexp_swiglu = open_bin("shexp_swiglu.f16");
    auto f_shexp_gate   = open_bin("shexp_gate.f32");
    auto f_moe_logits   = open_bin("moe_logits.f16");
    auto f_moe_topk     = open_bin("moe_topk.i32");
    auto f_moe_weights  = open_bin("moe_weights.f16");
    auto f_moe_swiglu   = open_bin("moe_swiglu.f16");
    auto f_gdn_beta     = open_bin("gdn_beta.f32");
    auto f_gdn_alpha    = open_bin("gdn_alpha.f32");
    auto f_top_ids      = open_bin("top16_ids.i32");
    auto f_top_logits   = open_bin("top16_logits.f32");

    std::vector<int32_t> top_ids(N_TOP_LG);
    std::vector<float>   top_logits(N_TOP_LG);
    std::vector<int32_t> vocab_idx(n_vocab);
    std::iota(vocab_idx.begin(), vocab_idx.end(), 0);

    // Sort prompt execution order lexicographically by token IDs so prompts sharing
    // identical context prefixes cluster into the same batch for O(1) llama_memory_seq_cp!
    // Outputs are written at orig_idx * stride so binary files remain in exact 0..N-1 order.
    std::vector<size_t> exec_order(N);
    std::iota(exec_order.begin(), exec_order.end(), 0);
    if (prefix_share) {
        std::stable_sort(exec_order.begin(), exec_order.end(),
                [&](size_t a, size_t b) { return all_tokens[a] < all_tokens[b]; });
    }

    const auto t0 = std::chrono::steady_clock::now();
    double sum_clear_s = 0.0, sum_pre_s = 0.0, sum_harv_s = 0.0, sum_io_s = 0.0;
    size_t total_toks_raw = 0, total_toks_saved = 0;
    int group_idx = 0;

    for (size_t base = 0; base < N; base += (size_t) batch_seqs, ++group_idx) {
        const int B = (int) std::min<size_t>((size_t) batch_seqs, N - base);
        const auto tc0 = std::chrono::steady_clock::now();
        llama_memory_t mem = llama_get_memory(ctx);
        llama_memory_clear(mem, true);
        hstate.reset_group(B);
        hstate.group_idx = group_idx;
        const auto tc1 = std::chrono::steady_clock::now();
        sum_clear_s += std::chrono::duration<double>(tc1 - tc0).count();

        // Compute longest common prefix (LCP) across all B prompts in this group (strictly < n_pre)
        int32_t lcp = 0;
        if (prefix_share && B > 1) {
            int32_t min_pre = INT32_MAX;
            for (int b = 0; b < B; ++b) {
                min_pre = std::min(min_pre, (int32_t) all_tokens[exec_order[base + b]].size() - 1);
            }
            const auto & t_ref = all_tokens[exec_order[base]];
            while (lcp < min_pre) {
                const llama_token tok = t_ref[lcp];
                bool all_match = true;
                for (int b = 1; b < B; ++b) {
                    if (all_tokens[exec_order[base + b]][lcp] != tok) {
                        all_match = false;
                        break;
                    }
                }
                if (!all_match) break;
                lcp++;
            }
            // Leave at least 1 suffix token before the final token so seq_cp forks cleanly
            if (lcp >= min_pre) lcp = std::max(0, min_pre - 1);
            if (lcp < 4) lcp = 0;
        }

        // Pass 1 (cb_eval OFF):
        //   If lcp >= 4: prefill [0..lcp-1] ONCE on seq 0, then O(1) copy-on-write seq_cp -> seq 1..B-1!
        //   Then prefill each prompt's unique suffix [lcp..n_pre-1] cleanly on its own seq_id.
        hstate.active = false;
        hstate.verbose_shapes = false;
        common_batch b_pre(ctx);
        if (lcp > 0) {
            const auto & t_ref = all_tokens[exec_order[base]];
            b_pre.clear();
            for (int32_t p = 0; p < lcp; ++p) {
                b_pre.add(t_ref[p], p, 0, false);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b_pre.get()) != 0) {
                std::fprintf(stderr, "ERROR: shared LCP prefill failed at group %d (lcp=%d)\n", group_idx, lcp);
                return 1;
            }
            for (int b = 1; b < B; ++b) {
                llama_memory_seq_cp(mem, 0, b, 0, -1);
            }
            total_toks_saved += (size_t) (B - 1) * (size_t) lcp;
        }
        for (int b = 0; b < B; ++b) {
            const auto & toks = all_tokens[exec_order[base + b]];
            const int32_t n_pre = (int32_t) toks.size() - 1;
            total_toks_raw += (size_t) toks.size();
            if (n_pre <= lcp) continue;
            b_pre.clear();
            for (int32_t p = lcp; p < n_pre; ++p) {
                b_pre.add(toks[p], p, b, false);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b_pre.get()) != 0) {
                std::fprintf(stderr, "ERROR: suffix prefill failed at group %d seq %d (lcp=%d)\n", group_idx, b, lcp);
                return 1;
            }
        }
        const auto tc2 = std::chrono::steady_clock::now();
        sum_pre_s += std::chrono::duration<double>(tc2 - tc1).count();

        // Pass 2 (cb_eval ON): Decode ONLY the B last tokens simultaneously (1 token per seq!)
        hstate.verbose_shapes = (group_idx == 0);
        hstate.active = true;
        common_batch b_last(ctx);
        for (int b = 0; b < B; ++b) {
            const auto & toks = all_tokens[exec_order[base + b]];
            const int32_t last_pos = (int32_t) toks.size() - 1;
            b_last.add(toks[last_pos], last_pos, b, true);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b_last.get()) != 0) {
            std::fprintf(stderr, "ERROR: batched last-token harvest failed at group %d\n", group_idx);
            return 1;
        }
        hstate.active = false;
        const auto tc3 = std::chrono::steady_clock::now();
        sum_harv_s += std::chrono::duration<double>(tc3 - tc2).count();

        if (group_idx == 0) {
            std::fprintf(stderr,
                "[llama-harvest] Group 0 (B=%d) tap hits: l_last=%d/40 result_norm=%d/1 shexp_swiglu=%d/40 "
                "shexp_gate=%d/40 moe_logits=%d/40 moe_topk=%d/40 moe_weights=%d/40 moe_swiglu=%d/40 "
                "gdn_beta=%d/30 gdn_alpha=%d/30\n",
                B, hstate.hits_l_last, hstate.hits_result_norm, hstate.hits_shexp_swiglu,
                hstate.hits_shexp_gate, hstate.hits_moe_logits, hstate.hits_moe_topk,
                hstate.hits_moe_weights, hstate.hits_moe_swiglu,
                hstate.hits_gdn_beta, hstate.hits_gdn_alpha);
        }

        // Write each prompt at its original index offset so output files stay in exact 0..N-1 order
        auto write_at = [](std::ofstream & f, size_t idx, const void * ptr, size_t row_bytes) {
            f.seekp((std::streamoff)(idx * row_bytes), std::ios::beg);
            f.write((const char *) ptr, (std::streamsize) row_bytes);
        };
        for (int b = 0; b < B; ++b) {
            const size_t oi = exec_order[base + b];
            write_at(f_l_last, oi, hstate.l_last.data() + (size_t) b * N_LAYERS * N_HC * N_EMBD,
                     (size_t) N_LAYERS * N_HC * N_EMBD * sizeof(ggml_fp16_t));
            write_at(f_result_norm, oi, hstate.result_norm.data() + (size_t) b * N_EMBD,
                     (size_t) N_EMBD * sizeof(float));
            write_at(f_shexp_swiglu, oi, hstate.shexp_swiglu.data() + (size_t) b * N_LAYERS * N_SHEXP,
                     (size_t) N_LAYERS * N_SHEXP * sizeof(ggml_fp16_t));
            write_at(f_shexp_gate, oi, hstate.shexp_gate.data() + (size_t) b * N_LAYERS,
                     (size_t) N_LAYERS * sizeof(float));
            write_at(f_moe_logits, oi, hstate.moe_logits.data() + (size_t) b * N_LAYERS * N_EXPERT,
                     (size_t) N_LAYERS * N_EXPERT * sizeof(ggml_fp16_t));
            write_at(f_moe_topk, oi, hstate.moe_topk.data() + (size_t) b * N_LAYERS * N_TOPK,
                     (size_t) N_LAYERS * N_TOPK * sizeof(int32_t));
            write_at(f_moe_weights, oi, hstate.moe_weights.data() + (size_t) b * N_LAYERS * N_TOPK,
                     (size_t) N_LAYERS * N_TOPK * sizeof(ggml_fp16_t));
            write_at(f_moe_swiglu, oi, hstate.moe_swiglu.data() + (size_t) b * N_LAYERS * N_TOPK * N_SHEXP,
                     (size_t) N_LAYERS * N_TOPK * N_SHEXP * sizeof(ggml_fp16_t));
            write_at(f_gdn_beta, oi, hstate.gdn_beta.data() + (size_t) b * N_LAYERS * N_GDN_H,
                     (size_t) N_LAYERS * N_GDN_H * sizeof(float));
            write_at(f_gdn_alpha, oi, hstate.gdn_alpha.data() + (size_t) b * N_LAYERS * N_GDN_H,
                     (size_t) N_LAYERS * N_GDN_H * sizeof(float));

            const float * logits = llama_get_logits_ith(ctx, b);
            std::partial_sort(vocab_idx.begin(), vocab_idx.begin() + N_TOP_LG, vocab_idx.end(),
                    [logits](int32_t a, int32_t c) { return logits[a] > logits[c]; });
            for (int k = 0; k < N_TOP_LG; ++k) {
                top_ids[k] = vocab_idx[k];
                top_logits[k] = logits[vocab_idx[k]];
            }
            write_at(f_top_ids, oi, top_ids.data(), N_TOP_LG * sizeof(int32_t));
            write_at(f_top_logits, oi, top_logits.data(), N_TOP_LG * sizeof(float));
        }

        const auto tc4 = std::chrono::steady_clock::now();
        sum_io_s += std::chrono::duration<double>(tc4 - tc3).count();

        const size_t done = base + (size_t) B;
        if (done % 64 < (size_t) batch_seqs || done == N) {
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const double pct_saved = total_toks_raw > 0 ? 100.0 * (double) total_toks_saved / (double) total_toks_raw : 0.0;
            std::fprintf(stderr, "[llama-harvest] %zu/%zu prompts done (%.1fs, %.2f prompts/s | saved=%.1f%% toks | clear=%.2fs pre=%.2fs harv=%.2fs io=%.2fs)\n",
                    done, N, sec, (double) done / std::max(sec, 1e-6), pct_saved,
                    sum_clear_s, sum_pre_s, sum_harv_s, sum_io_s);
        }
    }

    const double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    json manifest = {
        {"schema_version", "qwen4_mechinterp.harvest_manifest.v1"},
        {"n_prompts", N},
        {"batch_seqs", batch_seqs},
        {"elapsed_sec", total_sec},
        {"raw_prompt", raw_prompt},
        {"dims", {
            {"n_layers", N_LAYERS}, {"n_hc", N_HC}, {"n_embd", N_EMBD},
            {"n_shexp", N_SHEXP}, {"n_expert", N_EXPERT}, {"n_topk", N_TOPK},
            {"n_gdn_h", N_GDN_H}, {"n_top_logits", N_TOP_LG}
        }},
        {"prompt0_tap_hits", {
            {"l_last", hstate.hits_l_last},
            {"result_norm", hstate.hits_result_norm},
            {"shexp_swiglu", hstate.hits_shexp_swiglu},
            {"shexp_gate", hstate.hits_shexp_gate},
            {"moe_logits", hstate.hits_moe_logits},
            {"moe_topk", hstate.hits_moe_topk},
            {"moe_weights", hstate.hits_moe_weights},
            {"moe_swiglu", hstate.hits_moe_swiglu},
            {"gdn_beta", hstate.hits_gdn_beta},
            {"gdn_alpha", hstate.hits_gdn_alpha}
        }},
        {"prompt_token_counts", prompt_tok_counts},
        {"files", {
            {"l_last.f16", {N, N_LAYERS, N_HC, N_EMBD}},
            {"result_norm.f32", {N, N_EMBD}},
            {"shexp_swiglu.f16", {N, N_LAYERS, N_SHEXP}},
            {"shexp_gate.f32", {N, N_LAYERS}},
            {"moe_logits.f16", {N, N_LAYERS, N_EXPERT}},
            {"moe_topk.i32", {N, N_LAYERS, N_TOPK}},
            {"moe_weights.f16", {N, N_LAYERS, N_TOPK}},
            {"moe_swiglu.f16", {N, N_LAYERS, N_TOPK, N_SHEXP}},
            {"gdn_beta.f32", {N, N_LAYERS, N_GDN_H}},
            {"gdn_alpha.f32", {N, N_LAYERS, N_GDN_H}},
            {"top16_ids.i32", {N, N_TOP_LG}},
            {"top16_logits.f32", {N, N_TOP_LG}}
        }}
    };
    {
        std::ofstream mf(out_dir + "/manifest.json", std::ios::trunc);
        mf << manifest.dump(2) << "\n";
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::fprintf(stderr, "[llama-harvest] COMPLETE: %zu prompts in %.1fs (%.2f prompts/s) -> %s\n",
            N, total_sec, (double) N / std::max(total_sec, 1e-6), out_dir.c_str());
    return 0;
}
