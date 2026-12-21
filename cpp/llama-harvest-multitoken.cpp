// llama-harvest-multitoken.cpp — Stage 2 Equal-Length Batched Multi-Token Content Streaming Harvester
// Closes Gap 5 across ALL 10,240 MoE experts (5,242,880 routed neurons), 20,480 shared FFN,
// 122,880 GDN z-gate channels (30x4096), and 160 QSA attention heads (10x16) across ALL 40 layers
// (including L39!) by grouping exact-equal-length prompts into fused b_equal_seqs=true Metal calls!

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
#include <unordered_map>
#include <vector>

using json = nlohmann::json;

static constexpr int N_LAYERS = 40;
static constexpr int N_SHEXP  = 512;
static constexpr int N_EXPERT = 256;
static constexpr int N_TOPK   = 8;
static constexpr int N_Z_CH   = 4096;
static constexpr int N_QSA_L  = 10;
static constexpr int N_QSA_H  = 16;
static constexpr int N_GRP_VA = 4;
static constexpr int N_GRP_ALL = 14;

static int qsa_slot_of(int il) {
    if ((il % 4) != 3) return -1;
    return il / 4;
}

static int gdn_slot_of(int il) {
    if ((il % 4) == 3) return -1;
    return il - (il / 4);
}

struct OnlineStats {
    bool active = false;
    bool verbose_shapes = false;
    int  group_idx = 0;
    int  cur_B = 1;
    int  cur_T_seq = 0;      // per-seq length
    int  cur_T_tot = 0;      // cur_B * cur_T_seq
    // Per-token group membership mask (bitmask of 14 groups; 0 => skip token e.g. header!)
    std::vector<uint16_t> tok_mask;
    std::vector<uint8_t> scratch;
    std::vector<int32_t> cur_topk[N_LAYERS];

    int hits_shexp = 0, hits_logits = 0, hits_topk = 0, hits_swiglu = 0, hits_z = 0, hits_qsa = 0;

    uint64_t tok_total = 0;
    uint64_t tok_grp[N_GRP_ALL] = {};

    std::vector<uint32_t> exp_cnt_all;        // [40 * 256]
    std::vector<uint32_t> exp_cnt_grp;        // [14 * 40 * 256]
    std::vector<float>    routed_sum;         // [4 * 40 * 256 * 512]
    std::vector<float>    routed_sum2;        // [4 * 40 * 256 * 512]
    std::vector<double>   router_sum;         // [14 * 40 * 256]
    std::vector<double>   router_sum2;        // [14 * 40 * 256]
    std::vector<double>   shexp_sum;          // [14 * 40 * 512]
    std::vector<double>   shexp_sum2;         // [14 * 40 * 512]
    std::vector<float>    gdn_z_sum;          // [14 * 30 * 4096]
    std::vector<float>    gdn_z_sum2;         // [14 * 30 * 4096]
    std::vector<double>   qsa_head_sum;       // [14 * 10 * 16]
    std::vector<double>   qsa_head_sum2;      // [14 * 10 * 16]

    void allocate() {
        exp_cnt_all.assign((size_t) N_LAYERS * N_EXPERT, 0);
        exp_cnt_grp.assign((size_t) N_GRP_ALL * N_LAYERS * N_EXPERT, 0);
        routed_sum.assign((size_t) N_GRP_VA * N_LAYERS * N_EXPERT * N_SHEXP, 0.0f);
        routed_sum2.assign((size_t) N_GRP_VA * N_LAYERS * N_EXPERT * N_SHEXP, 0.0f);
        router_sum.assign((size_t) N_GRP_ALL * N_LAYERS * N_EXPERT, 0.0);
        router_sum2.assign((size_t) N_GRP_ALL * N_LAYERS * N_EXPERT, 0.0);
        shexp_sum.assign((size_t) N_GRP_ALL * N_LAYERS * N_SHEXP, 0.0);
        shexp_sum2.assign((size_t) N_GRP_ALL * N_LAYERS * N_SHEXP, 0.0);
        gdn_z_sum.assign((size_t) N_GRP_ALL * 30 * N_Z_CH, 0.0f);
        gdn_z_sum2.assign((size_t) N_GRP_ALL * 30 * N_Z_CH, 0.0f);
        qsa_head_sum.assign((size_t) N_GRP_ALL * N_QSA_L * N_QSA_H, 0.0);
        qsa_head_sum2.assign((size_t) N_GRP_ALL * N_QSA_L * N_QSA_H, 0.0);
    }
};

enum MTap { MTAP_NONE = 0, MTAP_SHEXP, MTAP_MOE_LOGITS, MTAP_MOE_TOPK, MTAP_MOE_SWIGLU, MTAP_GDN_Z, MTAP_QSA_GATED };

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

static MTap classify_mtap(const char * name, int & il) {
    il = -1;
    if (parse_pl(name, "ffn_swiglu-", il)) return MTAP_SHEXP;
    if (parse_pl(name, "ffn_moe_logits-", il)) return MTAP_MOE_LOGITS;
    if (parse_pl(name, "ffn_moe_topk-", il)) return MTAP_MOE_TOPK;
    if (parse_pl(name, "ffn_moe_swiglu-", il)) return MTAP_MOE_SWIGLU;
    if (parse_pl(name, "z-", il)) return MTAP_GDN_Z;
    if (parse_pl(name, "attn_gated-", il)) return MTAP_QSA_GATED;
    return MTAP_NONE;
}

static inline float rd_f32(const uint8_t * base, ggml_type type, size_t off) {
    if (type == GGML_TYPE_F32)  return *(const float *)(base + off);
    if (type == GGML_TYPE_F16)  return ggml_fp16_to_fp32(*(const ggml_fp16_t *)(base + off));
    if (type == GGML_TYPE_BF16) return ggml_bf16_to_fp32(*(const ggml_bf16_t *)(base + off));
    return 0.0f;
}

static bool mt_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<OnlineStats *>(user_data);
    if (!st->active) return false;

    int il = -1;
    MTap kind = classify_mtap(t->name, il);
    if (kind == MTAP_NONE) return false;
    if (ask) return true;

    if (st->verbose_shapes && (il == 0 || il == 3 || il == 39)) {
        std::fprintf(stderr, "  [SHAPE] %-24s type=%-4s ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu]\n",
                t->name, ggml_type_name(t->type),
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                t->nb[0], t->nb[1], t->nb[2], t->nb[3]);
    }

    const size_t nbytes = ggml_nbytes(t);
    const uint8_t * raw = nullptr;
    if (ggml_backend_buffer_is_host(t->buffer)) {
        raw = static_cast<const uint8_t *>(t->data);
    } else {
        st->scratch.resize(nbytes);
        ggml_backend_tensor_get(t, st->scratch.data(), 0, nbytes);
        raw = st->scratch.data();
    }

    const int T = st->cur_T_tot;

    switch (kind) {
        case MTAP_SHEXP: {
            if (t->ne[0] == N_SHEXP && t->ne[1] == T) {
                for (int tok = 0; tok < T; ++tok) {
                    const uint16_t m = st->tok_mask[tok];
                    if (!m) continue;
                    const size_t row_off = (size_t) tok * t->nb[1];
                    for (int g = 0; g < N_GRP_ALL; ++g) {
                        if (!(m & (1u << g))) continue;
                        double * s1 = st->shexp_sum.data() + ((size_t) g * N_LAYERS + il) * N_SHEXP;
                        double * s2 = st->shexp_sum2.data() + ((size_t) g * N_LAYERS + il) * N_SHEXP;
                        for (int j = 0; j < N_SHEXP; ++j) {
                            const double v = rd_f32(raw, t->type, row_off + (size_t) j * t->nb[0]);
                            s1[j] += v; s2[j] += v * v;
                        }
                    }
                }
                if (st->group_idx == 0) st->hits_shexp++;
            }
            break;
        }
        case MTAP_MOE_LOGITS: {
            if (t->ne[0] == N_EXPERT && t->ne[1] == T) {
                for (int tok = 0; tok < T; ++tok) {
                    const uint16_t m = st->tok_mask[tok];
                    if (!m) continue;
                    const size_t row_off = (size_t) tok * t->nb[1];
                    for (int g = 0; g < N_GRP_ALL; ++g) {
                        if (!(m & (1u << g))) continue;
                        double * s1 = st->router_sum.data() + ((size_t) g * N_LAYERS + il) * N_EXPERT;
                        double * s2 = st->router_sum2.data() + ((size_t) g * N_LAYERS + il) * N_EXPERT;
                        for (int e = 0; e < N_EXPERT; ++e) {
                            const double v = rd_f32(raw, t->type, row_off + (size_t) e * t->nb[0]);
                            s1[e] += v; s2[e] += v * v;
                        }
                    }
                }
                if (st->group_idx == 0) st->hits_logits++;
            }
            break;
        }
        case MTAP_MOE_TOPK: {
            if (t->ne[0] == N_TOPK && t->ne[1] == T && t->type == GGML_TYPE_I32) {
                auto & tk = st->cur_topk[il];
                tk.resize((size_t) T * N_TOPK);
                for (int tok = 0; tok < T; ++tok) {
                    const uint16_t m = st->tok_mask[tok];
                    const size_t row_off = (size_t) tok * t->nb[1];
                    for (int k = 0; k < N_TOPK; ++k) {
                        const int32_t ex = *(const int32_t *)(raw + row_off + (size_t) k * t->nb[0]);
                        tk[(size_t) tok * N_TOPK + k] = ex;
                        if (m && ex >= 0 && ex < N_EXPERT) {
                            st->exp_cnt_all[(size_t) il * N_EXPERT + ex]++;
                            for (int g = 0; g < N_GRP_ALL; ++g) {
                                if (m & (1u << g)) {
                                    st->exp_cnt_grp[((size_t) g * N_LAYERS + il) * N_EXPERT + ex]++;
                                }
                            }
                        }
                    }
                }
                if (st->group_idx == 0) st->hits_topk++;
            }
            break;
        }
        case MTAP_MOE_SWIGLU: {
            if (t->ne[0] == N_SHEXP && t->ne[1] == N_TOPK && t->ne[2] == T) {
                const auto & tk = st->cur_topk[il];
                if ((int) tk.size() == T * N_TOPK) {
                    for (int tok = 0; tok < T; ++tok) {
                        const uint16_t m = st->tok_mask[tok];
                        if (!m) continue;
                        for (int k = 0; k < N_TOPK; ++k) {
                            const int32_t ex = tk[(size_t) tok * N_TOPK + k];
                            if (ex < 0 || ex >= N_EXPERT) continue;
                            const size_t base_off = (size_t) tok * t->nb[2] + (size_t) k * t->nb[1];
                            for (int g = 0; g < N_GRP_VA; ++g) {
                                if (!(m & (1u << g))) continue;
                                const size_t dst_off = (((size_t) g * N_LAYERS + il) * N_EXPERT + ex) * N_SHEXP;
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
                    }
                    if (st->group_idx == 0) st->hits_swiglu++;
                }
            }
            break;
        }
        case MTAP_GDN_Z: {
            const int gs = gdn_slot_of(il);
            if (gs >= 0 && t->ne[0] == N_Z_CH && t->ne[1] == T) {
                for (int tok = 0; tok < T; ++tok) {
                    const uint16_t m = st->tok_mask[tok];
                    if (!m) continue;
                    const size_t row_off = (size_t) tok * t->nb[1];
                    for (int g = 0; g < N_GRP_ALL; ++g) {
                        if (!(m & (1u << g))) continue;
                        const size_t dst_off = ((size_t) g * 30 + gs) * N_Z_CH;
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
                }
                if (st->group_idx == 0) st->hits_z++;
            }
            break;
        }
        case MTAP_QSA_GATED: {
            const int qs = qsa_slot_of(il);
            if (qs >= 0 && (t->ne[0] % N_QSA_H == 0) && t->ne[1] == T) {
                const int hdim = (int) (t->ne[0] / N_QSA_H);
                for (int tok = 0; tok < T; ++tok) {
                    const uint16_t m = st->tok_mask[tok];
                    if (!m) continue;
                    const size_t row_off = (size_t) tok * t->nb[1];
                    double hnorms[N_QSA_H];
                    for (int h = 0; h < N_QSA_H; ++h) {
                        double sq = 0.0;
                        const int j0 = h * hdim;
                        for (int j = 0; j < hdim; ++j) {
                            const double v = rd_f32(raw, t->type, row_off + (size_t)(j0 + j) * t->nb[0]);
                            sq += v * v;
                        }
                        hnorms[h] = std::sqrt(sq);
                    }
                    for (int g = 0; g < N_GRP_ALL; ++g) {
                        if (!(m & (1u << g))) continue;
                        double * s1 = st->qsa_head_sum.data() + ((size_t) g * N_QSA_L + qs) * N_QSA_H;
                        double * s2 = st->qsa_head_sum2.data() + ((size_t) g * N_QSA_L + qs) * N_QSA_H;
                        for (int h = 0; h < N_QSA_H; ++h) {
                            s1[h] += hnorms[h]; s2[h] += hnorms[h] * hnorms[h];
                        }
                    }
                }
                if (st->group_idx == 0) st->hits_qsa++;
            }
            break;
        }
        default:
            break;
    }
    return true;
}

int main(int argc, char ** argv) {
    std::string model_path, prompts_path, out_dir;
    int n_gpu_layers = 99;
    int limit = -1;
    int stride = 1;
    int max_seqs = 8;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--prompts" && i + 1 < argc) prompts_path = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if ((a == "-ngl" || a == "--ngl") && i + 1 < argc) n_gpu_layers = std::atoi(argv[++i]);
        else if (a == "--limit" && i + 1 < argc) limit = std::atoi(argv[++i]);
        else if (a == "--stride" && i + 1 < argc) stride = std::max(1, std::atoi(argv[++i]));
        else if (a == "--max-seqs" && i + 1 < argc) max_seqs = std::max(1, std::atoi(argv[++i]));
    }
    if (model_path.empty() || prompts_path.empty() || out_dir.empty()) {
        std::fprintf(stderr, "Usage: %s -m <model.gguf> --prompts <jsonl> --out-dir <dir> [--limit N] [--stride K] [--max-seqs 8]\n", argv[0]);
        return 1;
    }

    const std::unordered_map<std::string, int> cl_map = {
        {"Exuberant Joy", 0}, {"Peaceful Contentment", 1}, {"Compassionate Gratitude", 2},
        {"Competitive Pride", 3}, {"Playful Amusement", 4}, {"Depleted Disengagement", 5},
        {"Vigilant Suspicion", 6}, {"Hostile Anger", 7}, {"Fear and Overwhelm", 8},
        {"Despair and Shame", 9},
    };

    std::vector<json> rows;
    {
        std::ifstream fin(prompts_path);
        std::string line;
        size_t idx_line = 0;
        while (std::getline(fin, line)) {
            if (line.empty()) continue;
            auto j = json::parse(line);
            if ((idx_line % (size_t) stride) == 0) {
                rows.push_back(std::move(j));
                if (limit > 0 && (int) rows.size() >= limit) break;
            }
            idx_line++;
        }
    }
    const size_t N = rows.size();
    std::fprintf(stderr, "[stage2-mt] Loaded %zu lexicon prompts (stride=%d, max_seqs=%d)\n", N, stride, max_seqs);

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { std::fprintf(stderr, "ERROR: load model\n"); return 1; }

    OnlineStats st;
    st.allocate();

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx             = (uint32_t) std::max(2048, max_seqs * 256);
    cparams.n_batch           = 512;
    cparams.n_ubatch          = 512;
    cparams.n_threads         = 6;
    cparams.n_threads_batch   = 6;
    cparams.n_seq_max         = (uint32_t) max_seqs;
    cparams.type_k            = GGML_TYPE_Q8_0;
    cparams.type_v            = GGML_TYPE_Q8_0;
    cparams.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.cb_eval           = mt_cb_eval;
    cparams.cb_eval_user_data = &st;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { std::fprintf(stderr, "ERROR: init ctx\n"); llama_model_free(model); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::filesystem::create_directories(out_dir);

    // Pre-tokenize and group by EXACT token length so every batch hits b_equal_seqs=true!
    struct PromptItem {
        std::vector<llama_token> toks;
        uint16_t grp_mask = 0;
    };
    std::vector<PromptItem> items;
    items.reserve(N);
    for (size_t i = 0; i < N; ++i) {
        const std::string prompt_txt = rows[i].at("prompt").get<std::string>();
        const std::string formatted = "<|im_start|>user\n" + prompt_txt + "<|im_end|>\n<|im_start|>assistant\n";
        auto toks = common_tokenize(vocab, formatted, false, true);
        if ((int) toks.size() < 8) continue;
        if ((int) toks.size() > 128) toks.resize(128);
        uint16_t gm = 0;
        const float vp = rows[i].value("valence_prior", 0.0f);
        const float ap = rows[i].value("arousal_prior", 0.0f);
        const std::string cname = rows[i].value("cluster_name", "");
        if (vp > 0.25f)  gm |= (1u << 0);
        if (vp < -0.25f) gm |= (1u << 1);
        if (ap > 0.25f)  gm |= (1u << 2);
        if (ap < -0.25f) gm |= (1u << 3);
        auto it = cl_map.find(cname);
        if (it != cl_map.end()) gm |= (uint16_t)(1u << (4 + it->second));
        items.push_back({std::move(toks), gm});
    }

    std::vector<size_t> order(items.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
            [&](size_t a, size_t b) { return items[a].toks.size() < items[b].toks.size(); });

    // Build exact-equal-length batches with B <= max_seqs and B * T_seq <= 512
    std::vector<std::vector<size_t>> batches;
    for (size_t i = 0; i < order.size(); ) {
        const int T_seq = (int) items[order[i]].toks.size();
        const int cap = std::max(1, std::min(max_seqs, 512 / T_seq));
        std::vector<size_t> grp;
        while (i < order.size() && (int) grp.size() < cap && (int) items[order[i]].toks.size() == T_seq) {
            grp.push_back(order[i]);
            ++i;
        }
        batches.push_back(std::move(grp));
    }
    std::fprintf(stderr, "[stage2-mt] Packed %zu prompts into %zu equal-length fused Metal batches (avg B=%.1f)\n",
            items.size(), batches.size(), (double) items.size() / std::max<size_t>(batches.size(), 1));

    const auto t_start = std::chrono::steady_clock::now();
    common_batch batch(ctx);
    size_t prompts_done = 0;

    for (size_t bi = 0; bi < batches.size(); ++bi) {
        const auto & grp = batches[bi];
        const int B = (int) grp.size();
        const int T_seq = (int) items[grp[0]].toks.size();
        const int T_tot = B * T_seq;

        llama_memory_clear(llama_get_memory(ctx), true);
        batch.clear();
        st.tok_mask.assign((size_t) T_tot, 0);

        for (int b = 0; b < B; ++b) {
            const auto & it = items[grp[b]];
            for (int p = 0; p < T_seq; ++p) {
                // output=true for ALL tokens so L39 FFN executes on every content token too (40/40 layers!)
                batch.add(it.toks[p], p, b, true);
                if (p >= 3) {
                    const size_t flat_i = (size_t) b * T_seq + p;
                    st.tok_mask[flat_i] = it.grp_mask;
                    st.tok_total++;
                    for (int g = 0; g < N_GRP_ALL; ++g) {
                        if (it.grp_mask & (1u << g)) st.tok_grp[g]++;
                    }
                }
            }
        }

        st.group_idx = (int) bi;
        st.cur_B = B;
        st.cur_T_seq = T_seq;
        st.cur_T_tot = T_tot;
        st.verbose_shapes = (bi == 0);
        st.active = true;
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            std::fprintf(stderr, "ERROR: decode failed at batch %zu (B=%d, T_seq=%d)\n", bi, B, T_seq);
            return 1;
        }
        st.active = false;

        if (bi == 0) {
            std::fprintf(stderr,
                "[stage2-mt] Batch 0 (B=%d, T_seq=%d) tap hits: shexp=%d/40 logits=%d/40 topk=%d/40 swiglu=%d/40 gdn_z=%d/30 qsa_gated=%d/10\n",
                B, T_seq, st.hits_shexp, st.hits_logits, st.hits_topk, st.hits_swiglu, st.hits_z, st.hits_qsa);
        }

        prompts_done += (size_t) B;
        if ((bi + 1) % 15 == 0 || bi + 1 == batches.size()) {
            int vis1 = 0, vis10 = 0;
            for (uint32_t c : st.exp_cnt_all) {
                if (c >= 1) vis1++;
                if (c >= 10) vis10++;
            }
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            std::fprintf(stderr,
                "[stage2-mt] %zu/%zu prompts (%llu content toks, %.1fs, %.2f p/s) | experts >=1x: %d/10240 (%.1f%%) >=10x: %d (%.1f%%)\n",
                prompts_done, items.size(), (unsigned long long) st.tok_total, sec, (double) prompts_done / std::max(sec, 1e-6),
                vis1, 100.0 * vis1 / 10240.0, vis10, 100.0 * vis10 / 10240.0);
        }
    }

    auto write_bin = [&](const std::string & name, const void * ptr, size_t nbytes) {
        std::ofstream f(out_dir + "/" + name, std::ios::binary | std::ios::trunc);
        f.write((const char *) ptr, (std::streamsize) nbytes);
    };
    write_bin("exp_cnt_all.u32", st.exp_cnt_all.data(), st.exp_cnt_all.size() * sizeof(uint32_t));
    write_bin("exp_cnt_grp.u32", st.exp_cnt_grp.data(), st.exp_cnt_grp.size() * sizeof(uint32_t));
    write_bin("routed_sum.f32",  st.routed_sum.data(),  st.routed_sum.size() * sizeof(float));
    write_bin("routed_sum2.f32", st.routed_sum2.data(), st.routed_sum2.size() * sizeof(float));
    write_bin("router_sum.f64",  st.router_sum.data(),  st.router_sum.size() * sizeof(double));
    write_bin("router_sum2.f64", st.router_sum2.data(), st.router_sum2.size() * sizeof(double));
    write_bin("shexp_sum.f64",   st.shexp_sum.data(),   st.shexp_sum.size() * sizeof(double));
    write_bin("shexp_sum2.f64",  st.shexp_sum2.data(),  st.shexp_sum2.size() * sizeof(double));
    write_bin("gdn_z_sum.f32",   st.gdn_z_sum.data(),   st.gdn_z_sum.size() * sizeof(float));
    write_bin("gdn_z_sum2.f32",  st.gdn_z_sum2.data(),  st.gdn_z_sum2.size() * sizeof(float));
    write_bin("qsa_head_sum.f64",  st.qsa_head_sum.data(),  st.qsa_head_sum.size() * sizeof(double));
    write_bin("qsa_head_sum2.f64", st.qsa_head_sum2.data(), st.qsa_head_sum2.size() * sizeof(double));

    int vis1 = 0, vis10 = 0;
    for (uint32_t c : st.exp_cnt_all) {
        if (c >= 1) vis1++;
        if (c >= 10) vis10++;
    }
    const double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::vector<uint64_t> tg(st.tok_grp, st.tok_grp + N_GRP_ALL);
    json manifest = {
        {"schema_version", "qwen4_mechinterp.stage2_multitoken_manifest.v1"},
        {"n_prompts", items.size()},
        {"n_fused_batches", batches.size()},
        {"stride", stride},
        {"total_content_tokens", st.tok_total},
        {"tok_grp", tg},
        {"elapsed_sec", total_sec},
        {"experts_visited_ge1", vis1},
        {"experts_visited_ge10", vis10},
        {"experts_coverage_ge1_pct", 100.0 * vis1 / 10240.0},
        {"experts_coverage_ge10_pct", 100.0 * vis10 / 10240.0},
        {"prompt0_tap_hits", {
            {"shexp", st.hits_shexp}, {"logits", st.hits_logits}, {"topk", st.hits_topk},
            {"swiglu", st.hits_swiglu}, {"gdn_z", st.hits_z}, {"qsa_gated", st.hits_qsa}
        }},
    };
    {
        std::ofstream mf(out_dir + "/manifest.json", std::ios::trunc);
        mf << manifest.dump(2) << "\n";
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::fprintf(stderr, "[stage2-mt] COMPLETE: %zu prompts (%llu toks) in %.1fs (%.2f p/s) | experts >=1x: %d/10240 (%.1f%%) >=10x: %d (%.1f%%)\n",
            items.size(), (unsigned long long) st.tok_total, total_sec, (double) items.size() / std::max(total_sec, 1e-6),
            vis1, 100.0 * vis1 / 10240.0, vis10, 100.0 * vis10 / 10240.0);
    return 0;
}
