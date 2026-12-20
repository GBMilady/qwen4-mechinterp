// llama-harvest.cpp — Zero-patch 5-level whole-brain activation & neuron harvester
// for Qwen4-35B-A3B-Cyber (`qwen4exp`) using stock llama.cpp `cb_eval`.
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
    int  prompt_idx = 0;

    std::vector<uint8_t> scratch;

    // Per-prompt captured buffers
    std::vector<ggml_fp16_t> l_last;        // [40 * 4 * 2048]
    std::vector<float>       result_norm;   // [2048]
    std::vector<ggml_fp16_t> shexp_swiglu;  // [40 * 512]
    std::vector<float>       shexp_gate;    // [40]
    std::vector<ggml_fp16_t> moe_logits;    // [40 * 256]
    std::vector<int32_t>     moe_topk;      // [40 * 8]
    std::vector<ggml_fp16_t> moe_weights;   // [40 * 8]
    std::vector<ggml_fp16_t> moe_swiglu;    // [40 * 8 * 512]
    std::vector<float>       gdn_beta;      // [40 * 32]
    std::vector<float>       gdn_alpha;     // [40 * 32]

    // Hit counters for prompt 0 verification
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

    HarvestState() {
        l_last.resize(N_LAYERS * N_HC * N_EMBD);
        result_norm.resize(N_EMBD);
        shexp_swiglu.resize(N_LAYERS * N_SHEXP);
        shexp_gate.resize(N_LAYERS);
        moe_logits.resize(N_LAYERS * N_EXPERT);
        moe_topk.resize(N_LAYERS * N_TOPK);
        moe_weights.resize(N_LAYERS * N_TOPK);
        moe_swiglu.resize(N_LAYERS * N_TOPK * N_SHEXP);
        gdn_beta.resize(N_LAYERS * N_GDN_H);
        gdn_alpha.resize(N_LAYERS * N_GDN_H);
    }

    void reset_prompt() {
        std::fill(l_last.begin(), l_last.end(), (ggml_fp16_t) 0);
        std::fill(result_norm.begin(), result_norm.end(), 0.0f);
        std::fill(shexp_swiglu.begin(), shexp_swiglu.end(), (ggml_fp16_t) 0);
        std::fill(shexp_gate.begin(), shexp_gate.end(), 0.0f);
        std::fill(moe_logits.begin(), moe_logits.end(), (ggml_fp16_t) 0);
        std::fill(moe_topk.begin(), moe_topk.end(), -1);
        std::fill(moe_weights.begin(), moe_weights.end(), (ggml_fp16_t) 0);
        std::fill(moe_swiglu.begin(), moe_swiglu.end(), (ggml_fp16_t) 0);
        std::fill(gdn_beta.begin(), gdn_beta.end(), 0.0f);
        std::fill(gdn_alpha.begin(), gdn_alpha.end(), 0.0f);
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
    if (std::strncmp(name, prefix, plen) != 0) {
        return false;
    }
    const char * p = name + plen;
    if (*p < '0' || *p > '9') {
        return false;
    }
    char * endp = nullptr;
    long v = std::strtol(p, &endp, 10);
    if (endp == nullptr || *endp != '\0') {
        return false;
    }
    if (v < 0 || v >= N_LAYERS) {
        return false;
    }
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
    if (!st->active) {
        return false;
    }

    int il = -1;
    TapKind kind = classify_tensor(t->name, il);
    if (kind == TAP_NONE) {
        return false;
    }

    if (ask) {
        return true;
    }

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

    switch (kind) {
        case TAP_L_LAST: {
            // Expected [2048, 4, T]
            if (t->ne[0] == N_EMBD && t->ne[1] == N_HC && t->ne[2] >= 1) {
                const int64_t t_last = t->ne[2] - 1;
                ggml_fp16_t * dst = st->l_last.data() + (size_t) il * N_HC * N_EMBD;
                for (int64_t h = 0; h < N_HC; ++h) {
                    for (int64_t d = 0; d < N_EMBD; ++d) {
                        const size_t off = (size_t) t_last * t->nb[2] + (size_t) h * t->nb[1] + (size_t) d * t->nb[0];
                        dst[h * N_EMBD + d] = ggml_fp32_to_fp16(read_f32(raw, t->type, off));
                    }
                }
                if (st->prompt_idx == 0) st->hits_l_last++;
            }
            break;
        }
        case TAP_RESULT_NORM: {
            // Expected [2048, T] (T may be 1 after crop_after_nextn)
            if (t->ne[0] == N_EMBD && t->ne[1] >= 1) {
                const int64_t t_last = t->ne[1] - 1;
                for (int64_t d = 0; d < N_EMBD; ++d) {
                    const size_t off = (size_t) t_last * t->nb[1] + (size_t) d * t->nb[0];
                    st->result_norm[d] = read_f32(raw, t->type, off);
                }
                if (st->prompt_idx == 0) st->hits_result_norm++;
            }
            break;
        }
        case TAP_SHEXP_SWIGLU: {
            // Shared expert: [512, T] (ne[2] == 1)
            if (t->ne[0] == N_SHEXP && t->ne[1] >= 1 && t->ne[2] == 1) {
                const int64_t t_last = t->ne[1] - 1;
                ggml_fp16_t * dst = st->shexp_swiglu.data() + (size_t) il * N_SHEXP;
                for (int64_t j = 0; j < N_SHEXP; ++j) {
                    const size_t off = (size_t) t_last * t->nb[1] + (size_t) j * t->nb[0];
                    dst[j] = ggml_fp32_to_fp16(read_f32(raw, t->type, off));
                }
                if (st->prompt_idx == 0) st->hits_shexp_swiglu++;
            }
            break;
        }
        case TAP_SHEXP_GATE: {
            // [1, T]
            if (t->ne[0] == 1 && t->ne[1] >= 1) {
                const int64_t t_last = t->ne[1] - 1;
                st->shexp_gate[il] = read_f32(raw, t->type, (size_t) t_last * t->nb[1]);
                if (st->prompt_idx == 0) st->hits_shexp_gate++;
            }
            break;
        }
        case TAP_MOE_LOGITS: {
            // [256, T]
            if (t->ne[0] == N_EXPERT && t->ne[1] >= 1) {
                const int64_t t_last = t->ne[1] - 1;
                ggml_fp16_t * dst = st->moe_logits.data() + (size_t) il * N_EXPERT;
                for (int64_t e = 0; e < N_EXPERT; ++e) {
                    const size_t off = (size_t) t_last * t->nb[1] + (size_t) e * t->nb[0];
                    dst[e] = ggml_fp32_to_fp16(read_f32(raw, t->type, off));
                }
                if (st->prompt_idx == 0) st->hits_moe_logits++;
            }
            break;
        }
        case TAP_MOE_TOPK: {
            // [8, T] I32
            if (t->ne[0] == N_TOPK && t->ne[1] >= 1 && t->type == GGML_TYPE_I32) {
                const int64_t t_last = t->ne[1] - 1;
                int32_t * dst = st->moe_topk.data() + (size_t) il * N_TOPK;
                for (int64_t k = 0; k < N_TOPK; ++k) {
                    const size_t off = (size_t) t_last * t->nb[1] + (size_t) k * t->nb[0];
                    dst[k] = *(const int32_t *)(raw + off);
                }
                if (st->prompt_idx == 0) st->hits_moe_topk++;
            }
            break;
        }
        case TAP_MOE_WEIGHTS: {
            // [8, T] or [1, 8, T]
            if (t->ne[0] == N_TOPK && t->ne[1] >= 1) {
                const int64_t t_last = t->ne[1] - 1;
                ggml_fp16_t * dst = st->moe_weights.data() + (size_t) il * N_TOPK;
                for (int64_t k = 0; k < N_TOPK; ++k) {
                    const size_t off = (size_t) t_last * t->nb[1] + (size_t) k * t->nb[0];
                    dst[k] = ggml_fp32_to_fp16(read_f32(raw, t->type, off));
                }
                if (st->prompt_idx == 0) st->hits_moe_weights++;
            } else if (t->ne[0] == 1 && t->ne[1] == N_TOPK && t->ne[2] >= 1) {
                const int64_t t_last = t->ne[2] - 1;
                ggml_fp16_t * dst = st->moe_weights.data() + (size_t) il * N_TOPK;
                for (int64_t k = 0; k < N_TOPK; ++k) {
                    const size_t off = (size_t) t_last * t->nb[2] + (size_t) k * t->nb[1];
                    dst[k] = ggml_fp32_to_fp16(read_f32(raw, t->type, off));
                }
                if (st->prompt_idx == 0) st->hits_moe_weights++;
            }
            break;
        }
        case TAP_MOE_SWIGLU: {
            // [512, 8, T]
            if (t->ne[0] == N_SHEXP && t->ne[1] == N_TOPK && t->ne[2] >= 1) {
                const int64_t t_last = t->ne[2] - 1;
                ggml_fp16_t * dst = st->moe_swiglu.data() + (size_t) il * N_TOPK * N_SHEXP;
                for (int64_t k = 0; k < N_TOPK; ++k) {
                    for (int64_t j = 0; j < N_SHEXP; ++j) {
                        const size_t off = (size_t) t_last * t->nb[2] + (size_t) k * t->nb[1] + (size_t) j * t->nb[0];
                        dst[k * N_SHEXP + j] = ggml_fp32_to_fp16(read_f32(raw, t->type, off));
                    }
                }
                if (st->prompt_idx == 0) st->hits_moe_swiglu++;
            }
            break;
        }
        case TAP_GDN_BETA: {
            // [32, T] or [1, 32, T]
            if (t->ne[0] == N_GDN_H && t->ne[1] >= 1) {
                const int64_t t_last = t->ne[1] - 1;
                float * dst = st->gdn_beta.data() + (size_t) il * N_GDN_H;
                for (int64_t h = 0; h < N_GDN_H; ++h) {
                    dst[h] = read_f32(raw, t->type, (size_t) t_last * t->nb[1] + (size_t) h * t->nb[0]);
                }
                if (st->prompt_idx == 0) st->hits_gdn_beta++;
            } else if (t->ne[0] == 1 && t->ne[1] == N_GDN_H && t->ne[2] >= 1) {
                const int64_t t_last = t->ne[2] - 1;
                float * dst = st->gdn_beta.data() + (size_t) il * N_GDN_H;
                for (int64_t h = 0; h < N_GDN_H; ++h) {
                    dst[h] = read_f32(raw, t->type, (size_t) t_last * t->nb[2] + (size_t) h * t->nb[1]);
                }
                if (st->prompt_idx == 0) st->hits_gdn_beta++;
            }
            break;
        }
        case TAP_GDN_ALPHA: {
            if (t->ne[0] == N_GDN_H && t->ne[1] >= 1) {
                const int64_t t_last = t->ne[1] - 1;
                float * dst = st->gdn_alpha.data() + (size_t) il * N_GDN_H;
                for (int64_t h = 0; h < N_GDN_H; ++h) {
                    dst[h] = read_f32(raw, t->type, (size_t) t_last * t->nb[1] + (size_t) h * t->nb[0]);
                }
                if (st->prompt_idx == 0) st->hits_gdn_alpha++;
            } else if (t->ne[0] == 1 && t->ne[1] == N_GDN_H && t->ne[2] >= 1) {
                const int64_t t_last = t->ne[2] - 1;
                float * dst = st->gdn_alpha.data() + (size_t) il * N_GDN_H;
                for (int64_t h = 0; h < N_GDN_H; ++h) {
                    dst[h] = read_f32(raw, t->type, (size_t) t_last * t->nb[2] + (size_t) h * t->nb[1]);
                }
                if (st->prompt_idx == 0) st->hits_gdn_alpha++;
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
        "Usage: %s -m <model.gguf> --prompts <prompts.jsonl> --out-dir <dir> [--ngl 99] [--ctx 2048] [--raw] [--limit N]\n",
        prog);
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string prompts_path;
    std::string out_dir;
    int n_gpu_layers = 99;
    int n_ctx = 2048;
    int limit = -1;
    bool raw_prompt = false;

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
        } else if (a == "--limit" && i + 1 < argc) {
            limit = std::atoi(argv[++i]);
        } else if (a == "--raw") {
            raw_prompt = true;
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

    // Load prompts JSONL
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
    std::fprintf(stderr, "[llama-harvest] Loaded %zu prompts from %s\n", N, prompts_path.c_str());

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load model %s\n", model_path.c_str());
        return 1;
    }

    HarvestState hstate;
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx             = (uint32_t) n_ctx;
    cparams.n_batch           = 512;
    cparams.n_ubatch          = 512;
    cparams.n_seq_max         = 1;
    cparams.cb_eval           = harvest_cb_eval;
    cparams.cb_eval_user_data = &hstate;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "ERROR: failed to create llama_context\n");
        llama_model_free(model);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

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

    std::vector<int32_t> prompt_tok_counts(N, 0);
    std::vector<int32_t> top_ids(N_TOP_LG);
    std::vector<float>   top_logits(N_TOP_LG);
    std::vector<int32_t> vocab_idx(n_vocab);
    std::iota(vocab_idx.begin(), vocab_idx.end(), 0);

    const auto t0 = std::chrono::steady_clock::now();

    for (size_t i = 0; i < N; ++i) {
        const std::string prompt_txt = rows[i].at("prompt").get<std::string>();
        const std::string formatted = raw_prompt
            ? prompt_txt
            : ("<|im_start|>user\n" + prompt_txt + "<|im_end|>\n<|im_start|>assistant\n");

        std::vector<llama_token> tokens = common_tokenize(vocab, formatted, /*add_special=*/false, /*parse_special=*/true);
        if (tokens.empty()) {
            std::fprintf(stderr, "ERROR: prompt %zu tokenized empty\n", i);
            return 1;
        }
        if ((int) tokens.size() > 512) {
            tokens.resize(512);
        }
        prompt_tok_counts[i] = (int32_t) tokens.size();

        llama_memory_clear(llama_get_memory(ctx), true);
        hstate.reset_prompt();
        hstate.prompt_idx = (int) i;
        hstate.verbose_shapes = (i == 0);
        hstate.active = true;

        common_batch batch = common_batch_get_one(ctx, tokens);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            std::fprintf(stderr, "ERROR: llama_process decode failed on prompt %zu\n", i);
            return 1;
        }
        hstate.active = false;

        if (i == 0) {
            std::fprintf(stderr,
                "[llama-harvest] Prompt 0 tap hits: l_last=%d/40 result_norm=%d/1 shexp_swiglu=%d/40 "
                "shexp_gate=%d/40 moe_logits=%d/40 moe_topk=%d/40 moe_weights=%d/40 moe_swiglu=%d/40 "
                "gdn_beta=%d/30 gdn_alpha=%d/30\n",
                hstate.hits_l_last, hstate.hits_result_norm, hstate.hits_shexp_swiglu,
                hstate.hits_shexp_gate, hstate.hits_moe_logits, hstate.hits_moe_topk,
                hstate.hits_moe_weights, hstate.hits_moe_swiglu,
                hstate.hits_gdn_beta, hstate.hits_gdn_alpha);
        }

        // Write captured tensors
        f_l_last.write((const char *) hstate.l_last.data(), hstate.l_last.size() * sizeof(ggml_fp16_t));
        f_result_norm.write((const char *) hstate.result_norm.data(), hstate.result_norm.size() * sizeof(float));
        f_shexp_swiglu.write((const char *) hstate.shexp_swiglu.data(), hstate.shexp_swiglu.size() * sizeof(ggml_fp16_t));
        f_shexp_gate.write((const char *) hstate.shexp_gate.data(), hstate.shexp_gate.size() * sizeof(float));
        f_moe_logits.write((const char *) hstate.moe_logits.data(), hstate.moe_logits.size() * sizeof(ggml_fp16_t));
        f_moe_topk.write((const char *) hstate.moe_topk.data(), hstate.moe_topk.size() * sizeof(int32_t));
        f_moe_weights.write((const char *) hstate.moe_weights.data(), hstate.moe_weights.size() * sizeof(ggml_fp16_t));
        f_moe_swiglu.write((const char *) hstate.moe_swiglu.data(), hstate.moe_swiglu.size() * sizeof(ggml_fp16_t));
        f_gdn_beta.write((const char *) hstate.gdn_beta.data(), hstate.gdn_beta.size() * sizeof(float));
        f_gdn_alpha.write((const char *) hstate.gdn_alpha.data(), hstate.gdn_alpha.size() * sizeof(float));

        // Top-16 next-token logits
        const float * logits = llama_get_logits_ith(ctx, -1);
        std::partial_sort(vocab_idx.begin(), vocab_idx.begin() + N_TOP_LG, vocab_idx.end(),
                [logits](int32_t a, int32_t b) { return logits[a] > logits[b]; });
        for (int k = 0; k < N_TOP_LG; ++k) {
            top_ids[k] = vocab_idx[k];
            top_logits[k] = logits[vocab_idx[k]];
        }
        f_top_ids.write((const char *) top_ids.data(), N_TOP_LG * sizeof(int32_t));
        f_top_logits.write((const char *) top_logits.data(), N_TOP_LG * sizeof(float));

        if ((i + 1) % 50 == 0 || i + 1 == N) {
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[llama-harvest] %zu/%zu prompts done (%.1fs, %.2f prompts/s)\n",
                    i + 1, N, sec, (double)(i + 1) / std::max(sec, 1e-6));
        }
    }

    const double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    json manifest = {
        {"schema_version", "qwen4_mechinterp.harvest_manifest.v1"},
        {"n_prompts", N},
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
    std::fprintf(stderr, "[llama-harvest] COMPLETE: %zu prompts in %.1fs -> %s\n", N, total_sec, out_dir.c_str());
    return 0;
}
