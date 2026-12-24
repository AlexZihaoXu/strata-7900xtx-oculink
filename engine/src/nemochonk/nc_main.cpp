// engine/src/nemochonk/nc_main.cpp - `strata-nemochonk` native Strata CLI, benchmark runner, and --serve protocol.
#include "nc_config.hpp"
#include "nc_engine.hpp"
#include "nc_tekken.hpp"
#include "nc_http_server.hpp"
#include "nc_sampling.hpp"

#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <iterator>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <sys/stat.h>

#ifndef NEMOCHONK_VERSION
#define NEMOCHONK_VERSION "0.1.83"
#endif

using namespace strata::nemochonk;

namespace {

bool parse_i32_safe(const std::string& s, int& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    long long v = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || v < INT_MIN || v > INT_MAX) return false;
    out = (int)v;
    return true;
}

bool parse_u64_safe(const std::string& s, uint64_t& out) {
    if (s.empty() || s[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE) return false;
    out = (uint64_t)v;
    return true;
}

bool parse_f32_safe(const std::string& s, float& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    float v = std::strtof(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v)) return false;
    out = v;
    return true;
}

std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        int v = 0;
        if (!item.empty() && parse_i32_safe(item, v)) out.push_back(v);
    }
    return out;
}

bool parse_csv_ints_strict(const std::string& s, std::vector<int>& out) {
    out.clear();
    if (s.empty()) return false;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        int v = 0;
        if (!parse_i32_safe(item, v)) return false;
        out.push_back(v);
    }
    return !out.empty();
}

// Shared with MTP speculative sampling (nc_sampling.hpp), so both draw from exactly the same distribution.
int sample_logits(const std::vector<float>& logits, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    return nc_sample_logits(logits.data(), (int)logits.size(), NcSamplingParams{temp, top_p, min_p, top_k}, rng);
}

void print_usage() {
    std::fprintf(stderr,
        "strata-nemochonk %s - Native Strata engine for Mistral 5 NemoChonk (Nano-95B & Flash-422B)\n\n"
        "Usage:\n"
        "  strata-nemochonk --info --model DIR\n"
        "  strata-nemochonk --model DIR (--chat TEXT | --prompt TEXT | --ids 1,2,3) [--gen N] [options]\n"
        "  strata-nemochonk --model DIR --bench [--pp 512,2048,4096] [--tg 128] [--repeats 1] [options]\n"
        "  strata-nemochonk --model DIR --serve [options]\n"
        "  strata-nemochonk --model DIR --port 8080 [--host 127.0.0.1] [options]\n\n"
        "Options:\n"
        "  --model PATH           HF safetensors directory OR GGUF file/directory (auto-detected, native Strata)\n"
        "  --chat TEXT            User message formatted with Mistral v15 chat + reasoning template\n"
        "  --system TEXT          Optional system prompt for --chat\n"
        "  --reasoning EFFORT     low | high | max | none (default: low)\n"
        "  --prompt TEXT          Raw text prompt (BOS + BPE, no chat tags)\n"
        "  --ids CSV              Comma-separated token IDs\n"
        "  --gen N                Max tokens to generate (default: 128)\n"
        "  --gpus N               Number of GPUs (1 or 2, default: 1)\n"
        "  --gpu-ids CSV          Explicit CUDA device IDs (e.g. 0 or 0,1)\n"
        "  --peer-device ID       Asymmetric Peer Experts GPU (requires --gpus 1)\n"
        "  --peer-direct 0|1      Direct hardware PCIe flag signaling for --peer-device (or STRATA_PEER_DIRECT_SIGNAL=1)\n"
        "  --peer-auto 0|1        Peer-Direct: measure both host links at start and make the card on the faster link the\n"
        "                         primary when both cards are alike (default 0: the order given is used)\n"
        "  --split B              Block split index for 2-GPU pipeline (default: auto=21)\n"
        "  --ctx N                Max KV context length (default: 8192)\n"
        "  --slots N              Conversations kept at once, each with --ctx tokens (--port only; default: 1)\n"
        "  --slot-ctx CSV         The same with a size for each, e.g. 196608,196608,393216 (instead of --slots and --ctx;\n"
        "                         the largest is the longest conversation; --port only)\n"
        "  --chunk N              Prefill chunk size (default: 0 = auto 256..4096)\n"
        "  --vram-experts-gb F    Cap VRAM expert cache per GPU in GiB (-1 = auto fill)\n"
        "  --vram-reserve-gb F    VRAM headroom per GPU in GiB (default: 0.375)\n"
        "  --elastic 0|1          Enable CUDA VMM elastic KV <-> experts VRAM borrowing (default: 0)\n"
        "  --kv-init N            Initial mapped KV tokens when --elastic 1 (default: 4096)\n"
        "  --kv bf16|q8_0|q4_0    DSA K/V cache quantization format (default: bf16)\n"
        "  --promote N            Dynamic LRU expert promotion threshold in decode (default: 3, 0 = off)\n"
        "  --expert-profile P     Hot-expert preload profile: auto | off | PATH (default: auto)\n"
        "  --overlap 0|1          Shortcut MoE CPU/GPU overlap (default: 1)\n"
        "  --cpu-threads N        AVX2 CPU cold-expert threads (default: auto)\n"
        "  --temp F               Sampling temperature (default: 0.0 greedy; recommended: 1.0)\n"
        "  --top-p F              Top-p nucleus sampling (default: 1.0)\n"
        "  --min-p F              Min-p threshold (default: 0.005)\n"
        "  --top-k N              Top-k cutoff (default: 0 = off)\n"
        "  --seed N               RNG seed (default: 42)\n"
        "  --mtp 0|1              Enable MTP speculative head (default: 0)\n"
        "  --mtp-dir PATH         External Safetensors dir or GGUF file supplying MTP head\n"
        "  --mtp-gguf PATH        Alias for --mtp-dir when supplying an MTP GGUF file\n"
        "  --mtp-depth K          MTP draft depth 1..5 (default: 3)\n"
        "  --mtp-adaptive 0|1     Dynamically adapt MTP depth to acceptance EMA (default: 1)\n"
        "  --cuda-graph 0|1       Decode / verify (T <= 6): replay each GDP block's segment as one CUDA graph instead of\n"
        "                         ~20 kernel launches (default 0, or STRATA_NC_CUDA_GRAPH=1); a segment that cannot be\n"
        "                         captured runs as before\n"
        "  --mtp-sample 0|1       Use MTP drafts for --temp > 0 too, via exact speculative sampling (default: 1)\n"
        "  --mmproj PATH          Pixtral GGUF vision projector (mmproj-q8_0.gguf)\n"
        "  --image PATH           Image file to attach to --chat (requires --mmproj)\n"
        "  --lookup N             N-gram / suffix lookup min match (0 = off, 3 = recommended)\n"
        "  --lookup-max-t N       Max suffix lookup draft tokens 1..5 (default: 5)\n"
        "  --ckpt-dir DIR|auto    Save conversations to disk and load the deepest saved prefix of any prompt\n"
        "                         (auto = $HOME/.cache/nemochonk-ckpt; default: off). One GPU, no MTP.\n"
        "  --ckpt-pool-gb N       Disk used by saved conversations; oldest branches go first (default: 64)\n"
        "  --ckpt-min-free-gb N   Never leave less than this free on the disk (default: 20)\n"
        "  --ckpt-chunk N         A save point every N tokens of a long prompt or answer (default: 2048)\n"
        "  --ckpt-keep-turns N    The starts and ends of the last N user turns stay loadable without re-reading;\n"
        "                         further back, --ckpt-per-doubling states per doubling of distance (default: 8)\n"
        "  --ckpt-per-doubling N  Saved states kept per doubling of distance behind a branch's end (default: 4)\n"
        "  --ckpt-max-back N      Keep no thinned-out states more than N tokens behind a branch's end (default: 0 = no limit)\n"
        "  --ckpt-messages N      Save points at the starts of the last N messages a request adds; each costs\n"
        "                         one more prefill piece, about 0.45 s (default: 0)\n"
        "  --ckpt-min-piece N     No extra message save point closer than N tokens to another (default: 2048)\n"
        "  --ckpt-shared-min N    Save the shared start (system prompt + tools) only if at least N tokens (default: 0 = min-piece)\n"
        "  --dump-taps DIR        Dump FP32 layer taps & top-32 logits for parity verification\n"
        "  --bench                Run official pp/tg benchmark sweep\n"
        "  --pp CSV               Prefill lengths for --bench (default: 512,2048)\n"
        "  --tg N                 Decode tokens for --bench (default: 128)\n"
        "  --repeats N            Benchmark repeats (default: 1)\n"
        "  --serve                Run Strata engine line protocol (stdin/stdout)\n"
        "  --port N               Run OpenAI-compatible HTTP+SSE server on port N (Strata Web UI & bench)\n"
        "  --host ADDR            Bind address for --port server (default: 127.0.0.1)\n"
        "  --served-model-name S  Model ID advertised by /v1/models (default: basename of --model)\n"
        "  --version              Print version\n",
        NEMOCHONK_VERSION);
}

int run_info(const std::string& model_dir) {
    NcConfig cfg;
    std::string err;
    size_t n_shards = 0, n_tensors = 0;
    const bool is_gguf = NcGgufDir::is_gguf_path(model_dir);
    if (is_gguf) {
        NcGgufDir gguf;
        if (!gguf.open(model_dir, err) || !parse_nc_config_from_gguf(gguf, cfg, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        n_shards = gguf.shard_paths().size();
        n_tensors = gguf.tensors().size();
    } else {
        if (!parse_nc_config(model_dir + "/params.json", cfg, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        SafetensorsDir st;
        if (!st.open(model_dir, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        n_shards = st.shard_paths.size();
        n_tensors = st.tensors.size();
    }
    std::printf("architecture:       MistralLarge5 / NemoChonk\n");
    std::printf("format:             %s (%zu shard(s), %zu tensors)\n",
                is_gguf ? "Native GGUF (native Strata)" : "Safetensors", n_shards, n_tensors);
    std::printf("sublayers:          %d -> %d fused blocks (%d GDP, %d DSA, %d MoE, %d Dense)\n",
                cfg.n_sublayers, cfg.num_blocks(), cfg.num_gdp_layers, cfg.num_dsa_layers,
                cfg.num_moe_layers, cfg.num_dense_layers);
    std::printf("hidden_dim:         %d (dense_ffn=%d, vocab=%d)\n", cfg.dim, cfg.hidden_dim, cfg.vocab_size);
    std::printf("wide_residual:      %d streams (max_forget=%.3f)\n", cfg.num_residuals, cfg.wide_max_forget);
    std::printf("gdp:                heads=%d, qk_dim=%d, v_dim=%d, conv_k=%d, householder=%d\n",
                cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim, cfg.gdp_conv_kernel, cfg.gdp_num_householder);
    std::printf("dsa_mqa:            q_heads=%d, kv_heads=%d, head_dim=%d, NoPE, topk=%d, idx_heads=%d, idx_dim=%d\n",
                cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.dsa_topk, cfg.dsa_n_heads, cfg.dsa_head_dim);
    std::printf("latent_shortcut_moe: experts=%d, topk=%d, latent=%d, inter=%d, scale=%.2f, clamp=%.1f\n",
                cfg.num_experts, cfg.num_experts_per_tok, cfg.expert_latent_dim, cfg.expert_hidden_dim,
                cfg.routed_scale, cfg.clamp_scale);
    std::printf("mtp:                %s (depth=%d, layers=%d, is_moe=%d, shortcut=%d)\n",
                cfg.has_mtp ? "present" : "none", cfg.mtp_depth, cfg.mtp_n_layers, (int)cfg.mtp_is_moe, (int)cfg.mtp_shortcut_moe);
    return 0;
}

int run_serve(NcEngine& eng, const NcEngineOpts& opts) {
    const auto& cfg = eng.config();
    const auto& pl  = eng.placement();
    const int total_gpu_experts = pl.total_vram_experts + pl.total_peer_experts;
    double total_expert_vram_gib = pl.peer_expert_vram_gib;
    for (double g : pl.expert_vram_gib) total_expert_vram_gib += g;
    const int expert_cache_mib = (int)std::llround(total_expert_vram_gib * 1024.0);
    std::printf("INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=cuda gpus=%d blocks=%d vocab=%d chunk=%d "
                "vram_experts=%d/%d expert_slots=%d experts=%d expert_cache_mib=%d mtp=%d images=%d\n",
                pl.num_gpus, cfg.num_blocks(), cfg.vocab_size, eng.max_chunk(),
                total_gpu_experts, pl.total_moe_experts,
                total_gpu_experts, pl.total_moe_experts, expert_cache_mib,
                (int)pl.mtp_loaded, (int)eng.has_mmproj());
    std::printf("READY %d stop\n", eng.max_ctx());
    std::fflush(stdout);

    struct ServeCmd {
        uint64_t seq = 0;
        std::string line;
    };
    struct ServeStdinQueue {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<ServeCmd> cmds;
        bool eof = false;
        std::atomic<uint64_t> gen_seq{0};
        std::atomic<uint64_t> stop_seq{0};
        std::atomic<bool> stop_requested{false};
        std::atomic<bool> quit_requested{false};
    } sq;

    std::thread stdin_thread([&sq]() {
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "STOP") {
                const uint64_t cur = sq.gen_seq.load(std::memory_order_acquire);
                sq.stop_seq.store(cur, std::memory_order_release);
                sq.stop_requested.store(true, std::memory_order_release);
                continue;
            }
            if (ln == "QUIT" || ln == "EXIT") {
                const uint64_t cur = sq.gen_seq.load(std::memory_order_acquire);
                sq.stop_seq.store(cur, std::memory_order_release);
                sq.stop_requested.store(true, std::memory_order_release);
                sq.quit_requested.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(sq.mu);
                    sq.cmds.push_back({0, std::move(ln)});
                }
                sq.cv.notify_one();
                break;
            }
            uint64_t seq = 0;
            if (ln.rfind("GEN ", 0) == 0) {
                seq = sq.gen_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
            }
            {
                std::lock_guard<std::mutex> lk(sq.mu);
                sq.cmds.push_back({seq, std::move(ln)});
            }
            sq.cv.notify_one();
        }
        {
            std::lock_guard<std::mutex> lk(sq.mu);
            sq.eof = true;
        }
        sq.cv.notify_all();
    });

    for (;;) {
        ServeCmd cmd;
        {
            std::unique_lock<std::mutex> lk(sq.mu);
            sq.cv.wait(lk, [&]() { return !sq.cmds.empty() || sq.eof; });
            if (sq.cmds.empty()) break;
            cmd = std::move(sq.cmds.front());
            sq.cmds.pop_front();
        }

        const std::string& line = cmd.line;
        if (line.empty()) continue;
        if (line == "QUIT" || line == "EXIT") break;

        if (line.rfind("GEN ", 0) == 0) {
            const uint64_t my_seq = cmd.seq;
            sq.stop_requested.store(sq.stop_seq.load(std::memory_order_acquire) >= my_seq,
                                    std::memory_order_release);
            auto is_stopped = [&]() -> bool {
                return sq.quit_requested.load(std::memory_order_acquire) ||
                       sq.stop_seq.load(std::memory_order_acquire) >= my_seq ||
                       sq.stop_requested.load(std::memory_order_acquire);
            };

            std::istringstream iss(line.substr(4));
            std::string max_new_str;
            int max_new = 128;
            if (!(iss >> max_new_str) || !parse_i32_safe(max_new_str, max_new)) {
                std::printf("ERR invalid_max_new\n");
                std::fflush(stdout);
                continue;
            }
            if (max_new < 0) max_new = 0;

            float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
            int top_k = 0;
            uint64_t seed = 42;
            bool prefill_only = false;
            std::vector<std::string> image_paths;
            std::string tok_csv;
            std::string tok;
            while (iss >> tok) {
                const size_t eq = tok.find('=');
                if (eq != std::string::npos) {
                    const std::string k = tok.substr(0, eq);
                    const std::string v = tok.substr(eq + 1);
                    if (k == "temperature" || k == "temp") {
                        float fv = temp;
                        if (parse_f32_safe(v, fv)) temp = fv;
                    } else if (k == "top_p") {
                        float fv = top_p;
                        if (parse_f32_safe(v, fv)) top_p = fv;
                    } else if (k == "min_p") {
                        float fv = min_p;
                        if (parse_f32_safe(v, fv)) min_p = fv;
                    } else if (k == "top_k") {
                        int iv = top_k;
                        if (parse_i32_safe(v, iv)) top_k = iv;
                    } else if (k == "seed") {
                        uint64_t uv = seed;
                        if (parse_u64_safe(v, uv)) seed = uv;
                    } else if (k == "prefill") {
                        int iv = 0;
                        if (parse_i32_safe(v, iv) && iv != 0) prefill_only = true;
                    } else if (k == "image") {
                        image_paths.push_back(nc_decode_serve_path(v));
                    }
                    // Ignore unknown key=val gracefully
                } else {
                    tok_csv = tok;
                }
            }
            if (prefill_only) max_new = 0;

            std::vector<int> ids;
            if (!parse_csv_ints_strict(tok_csv, ids)) {
                std::printf("ERR empty_prompt\n");
                std::fflush(stdout);
                continue;
            }
            if ((int)ids.size() > opts.max_ctx) {
                std::printf("ERR prompt_exceeds_ctx\n");
                std::fflush(stdout);
                continue;
            }

            if (is_stopped()) {
                std::printf("DONE 0 %zu 0.00 0.00 stopped 0 0 0 0 0\n", ids.size());
                std::fflush(stdout);
                continue;
            }

            std::string err;
            std::mt19937_64 rng(seed);
            std::vector<float> logits;
            int next_id = 0;
            const int step_chunk = std::max(1, eng.max_chunk());
            bool prefill_err = false;
            bool stopped_prefill = false;
            int reused = 0;
            size_t effective_prompt_tokens = ids.size();
            double pp_ms = 0.0;

            if (!image_paths.empty()) {
                if (!eng.has_mmproj()) {
                    std::printf("ERR no_mmproj\n");
                    std::fflush(stdout);
                    continue;
                }
                std::vector<int> img_pos;
                for (size_t i = 0; i < ids.size(); ++i) {
                    if (ids[i] == TekkenTokenizer::ID_IMG) img_pos.push_back((int)i);
                }
                const bool replace_placeholders = (img_pos.size() == image_paths.size());
                if (!replace_placeholders && !img_pos.empty()) {
                    std::printf("ERR image_count_mismatch\n");
                    std::fflush(stdout);
                    continue;
                }
                int fallback_pos = std::min<int>(1, (int)ids.size());
                if (!replace_placeholders) {
                    for (int i = (int)ids.size() - 1; i >= 0; --i) {
                        if (ids[(size_t)i] == TekkenTokenizer::ID_INST) {
                            fallback_pos = i + 1;
                            break;
                        }
                    }
                }

                struct EncodedImg {
                    std::vector<uint16_t> bf16;
                    int tokens = 0;
                };
                std::vector<EncodedImg> enc_imgs(image_paths.size());
                size_t img_total_tokens = 0;
                bool img_encode_err = false;
                auto t0 = std::chrono::steady_clock::now();
                for (size_t k = 0; k < image_paths.size(); ++k) {
                    if (is_stopped()) {
                        stopped_prefill = true;
                        break;
                    }
                    if (!eng.encode_image_file(image_paths[k], enc_imgs[k].bf16, enc_imgs[k].tokens, err)) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        img_encode_err = true;
                        break;
                    }
                    img_total_tokens += (size_t)enc_imgs[k].tokens + 1; // vision tokens + [IMG_END]
                }
                if (img_encode_err) continue;
                if (stopped_prefill) {
                    pp_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    std::printf("DONE 0 %zu %.2f 0.00 stopped 0 0 0 0 0\n", ids.size(), pp_ms);
                    std::fflush(stdout);
                    continue;
                }

                effective_prompt_tokens = replace_placeholders
                    ? (ids.size() - img_pos.size() + img_total_tokens)
                    : (ids.size() + img_total_tokens);
                if ((int)effective_prompt_tokens > opts.max_ctx) {
                    std::printf("ERR prompt_exceeds_ctx\n");
                    std::fflush(stdout);
                    continue;
                }

                const int first_img_pos = replace_placeholders ? img_pos[0] : fallback_pos;
                if (first_img_pos > 0) {
                    const int reuse_lim = std::min<int>(first_img_pos + 1, (int)ids.size());
                    reused = eng.reuse_prefix(ids.data(), reuse_lim, err);
                    if (reused < 0) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        continue;
                    }
                    if (reused > first_img_pos) {
                        eng.reset_state();
                        reused = 0;
                    }
                } else {
                    eng.reset_state();
                    reused = 0;
                }
                if (reused > 0) {
                    std::printf("RESUME %d\n", reused);
                    std::fflush(stdout);
                }

                static const int kImgEndTok = TekkenTokenizer::ID_IMG_END;
                struct PrefillOp {
                    bool is_image = false;
                    const int* ids_ptr = nullptr;
                    const uint16_t* emb_ptr = nullptr;
                    int len = 0;
                };
                std::vector<PrefillOp> ops;
                int cur = reused;
                if (replace_placeholders) {
                    for (size_t k = 0; k < image_paths.size(); ++k) {
                        if (img_pos[k] > cur) {
                            ops.push_back({false, ids.data() + cur, nullptr, img_pos[k] - cur});
                        }
                        if (enc_imgs[k].tokens > 0) {
                            ops.push_back({true, nullptr, enc_imgs[k].bf16.data(), enc_imgs[k].tokens});
                        }
                        ops.push_back({false, &kImgEndTok, nullptr, 1});
                        cur = img_pos[k] + 1;
                    }
                    if (cur < (int)ids.size()) {
                        ops.push_back({false, ids.data() + cur, nullptr, (int)ids.size() - cur});
                    }
                } else {
                    if (fallback_pos > cur) {
                        ops.push_back({false, ids.data() + cur, nullptr, fallback_pos - cur});
                    }
                    for (size_t k = 0; k < image_paths.size(); ++k) {
                        if (enc_imgs[k].tokens > 0) {
                            ops.push_back({true, nullptr, enc_imgs[k].bf16.data(), enc_imgs[k].tokens});
                        }
                        ops.push_back({false, &kImgEndTok, nullptr, 1});
                    }
                    cur = fallback_pos;
                    if (cur < (int)ids.size()) {
                        ops.push_back({false, ids.data() + cur, nullptr, (int)ids.size() - cur});
                    }
                }

                eng.reset_stats();
                int forwarded = 0;
                for (size_t oi = 0; oi < ops.size(); ++oi) {
                    const auto& op = ops[oi];
                    int op_off = 0;
                    while (op_off < op.len) {
                        if (is_stopped()) {
                            stopped_prefill = true;
                            break;
                        }
                        const int chunk = std::min(op.len - op_off, step_chunk);
                        const bool is_last = (oi + 1 == ops.size()) && (op_off + chunk == op.len);
                        const bool want_logits = is_last && (max_new > 0) && (temp > 0.0f);
                        int* greedy_ptr = (is_last && max_new > 0) ? &next_id : nullptr;
                        bool fwd_ok = op.is_image
                            ? eng.forward_embeddings_bf16(op.emb_ptr + (size_t)op_off * (size_t)cfg.dim,
                                                          chunk, want_logits,
                                                          want_logits ? &logits : nullptr, greedy_ptr, err)
                            : eng.forward_tokens(op.ids_ptr + op_off, chunk, want_logits,
                                                 want_logits ? &logits : nullptr, greedy_ptr, err);
                        if (!fwd_ok) {
                            std::printf("ERR %s\n", err.c_str());
                            std::fflush(stdout);
                            prefill_err = true;
                            break;
                        }
                        op_off += chunk;
                        forwarded += chunk;
                        const double cur_pp_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
                        const double pp_tps = (cur_pp_ms > 1e-6) ? ((double)forwarded * 1000.0 / cur_pp_ms) : 0.0;
                        std::printf("PP %d %zu %.2f %.2f\n", reused + forwarded, effective_prompt_tokens, cur_pp_ms, pp_tps);
                        std::fflush(stdout);
                    }
                    if (prefill_err || stopped_prefill) break;
                }
                if (prefill_err) continue;
                pp_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
            } else {
                reused = eng.reuse_prefix(ids.data(), (int)ids.size(), err);
                if (reused < 0) {
                    std::printf("ERR %s\n", err.c_str());
                    std::fflush(stdout);
                    continue;
                }
                if (reused > 0) {
                    std::printf("RESUME %d\n", reused);
                    std::fflush(stdout);
                }

                const int delta = (int)ids.size() - reused;
                const int split_pos = nc_prefix_split_pos(
                    ids.data(), (int)ids.size(), reused,
                    TekkenTokenizer::ID_EOS, TekkenTokenizer::ID_INST_END);

                eng.reset_stats();
                auto t0 = std::chrono::steady_clock::now();
                int off = 0;
                while (off < delta) {
                    if (is_stopped()) {
                        stopped_prefill = true;
                        break;
                    }
                    int chunk = std::min(delta - off, step_chunk);
                    if (split_pos > reused + off && reused + off + chunk > split_pos) {
                        chunk = split_pos - (reused + off);
                    }
                    const bool is_last = (off + chunk == delta);
                    const bool want_logits = is_last && (max_new > 0) && (temp > 0.0f);
                    int* greedy_ptr = (is_last && max_new > 0) ? &next_id : nullptr;
                    if (!eng.forward_tokens(ids.data() + reused + off, chunk, want_logits,
                                            want_logits ? &logits : nullptr, greedy_ptr, err)) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        prefill_err = true;
                        break;
                    }
                    off += chunk;
                    if (split_pos > 0 && reused + off == split_pos && eng.cur_pos() >= 16) {
                        eng.save_prefix_checkpoint();
                    }
                    const double cur_pp_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    const double pp_tps = (cur_pp_ms > 1e-6) ? ((double)off * 1000.0 / cur_pp_ms) : 0.0;
                    std::printf("PP %d %zu %.2f %.2f\n", reused + off, ids.size(), cur_pp_ms, pp_tps);
                    std::fflush(stdout);
                }
                if (prefill_err) continue;

                pp_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
            }

            if (!stopped_prefill && image_paths.empty() && eng.cur_pos() >= 16) {
                eng.save_prefix_checkpoint();
            }
            if (stopped_prefill) {
                const auto& pst = eng.stats();
                std::printf("DONE 0 %zu %.2f 0.00 stopped 0 0 %d %llu %llu\n",
                            effective_prompt_tokens, pp_ms, reused,
                            (unsigned long long)(pst.vram_expert_hits + pst.peer_expert_hits),
                            (unsigned long long)pst.total_expert_lookups);
                std::fflush(stdout);
                continue;
            }
            if (max_new == 0) {
                const auto& pst = eng.stats();
                std::printf("DONE 0 %zu %.2f 0.00 length 0 0 %d %llu %llu\n",
                            effective_prompt_tokens, pp_ms, reused,
                            (unsigned long long)(pst.vram_expert_hits + pst.peer_expert_hits),
                            (unsigned long long)pst.total_expert_lookups);
                std::fflush(stdout);
                continue;
            }
            if (temp > 0.0f) {
                next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);
            }
            const NcSamplingParams sp{temp, top_p, min_p, top_k};

            eng.reset_stats();
            int gen_cnt = 0;
            const char* finish = "length";
            bool decode_err = false;
            auto tg0 = std::chrono::steady_clock::now();
            while (gen_cnt < max_new) {
                if (is_stopped()) {
                    finish = "stopped";
                    break;
                }
                std::printf("T %d\n", next_id);
                std::fflush(stdout);
                gen_cnt++;
                if (next_id == TekkenTokenizer::ID_EOS) {
                    finish = "stop";
                    break;
                }
                if (gen_cnt >= max_new || eng.cur_pos() >= opts.max_ctx) {
                    finish = "length";
                    break;
                }
                if (is_stopped()) {
                    finish = "stopped";
                    break;
                }
                if ((pl.mtp_loaded || opts.lookup_min_match > 0) && (temp <= 0.0f || opts.mtp_sample)) {
                    std::vector<int> step_toks;
                    const bool step_ok = temp <= 0.0f
                        ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)
                        : eng.step_mtp_sample(next_id, opts.mtp_depth, sp, rng, step_toks, err);
                    if (!step_ok) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        decode_err = true;
                        break;
                    }
                    if (is_stopped()) {
                        finish = "stopped";
                        break;
                    }
                    bool stop_loop = false;
                    for (size_t si = 0; si < step_toks.size(); ++si) {
                        int tid = step_toks[si];
                        if (si + 1 < step_toks.size()) {
                            if (is_stopped()) {
                                finish = "stopped";
                                stop_loop = true;
                                break;
                            }
                            std::printf("T %d\n", tid);
                            std::fflush(stdout);
                            gen_cnt++;
                            if (tid == TekkenTokenizer::ID_EOS) {
                                finish = "stop";
                                stop_loop = true;
                                break;
                            }
                            if (gen_cnt >= max_new) {
                                finish = "length";
                                stop_loop = true;
                                break;
                            }
                        } else {
                            next_id = tid;
                        }
                    }
                    if (stop_loop) break;
                } else {
                    if (!eng.forward_and_sample(&next_id, 1, temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        decode_err = true;
                        break;
                    }
                }
            }
            if (decode_err) continue;

            const double tg_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tg0).count();
            if (gen_cnt > 0 && image_paths.empty() && eng.cur_pos() >= 16) {
                eng.save_prefix_checkpoint();
            }
            const auto& st = eng.stats();
            std::printf("DONE %d %zu %.2f %.2f %s %llu %llu %d %llu %llu\n",
                        gen_cnt, effective_prompt_tokens, pp_ms, tg_ms, finish,
                        (unsigned long long)st.mtp_accepted,
                        (unsigned long long)st.mtp_drafted,
                        reused,
                        (unsigned long long)(st.vram_expert_hits + st.peer_expert_hits),
                        (unsigned long long)st.total_expert_lookups);
            std::fflush(stdout);
        }
    }

    if (stdin_thread.joinable()) stdin_thread.join();
    return 0;
}

}  // namespace

// --bench-shared FILE: up to four prompts, separated by lines of "=====", one for each slot. Each writes an answer alone at
// temperature 0. Then the same answers are read again token by token, by 1, 2, 3 and 4 conversations in one pass: what a pass
// costs, and whether the model says the same as alone. Greedy text is not repeatable from run to run, so the text is fixed and
// the scores of its tokens are compared: the mean of -log p, and how often the best token is the next one of the text.
static int run_bench_shared(NcEngine& eng, const TekkenTokenizer& tok, const std::string& file, int most, int repeats) {
    std::ifstream f(file);
    std::vector<std::string> texts(1);
    for (std::string line; std::getline(f, line);) {
        if (line == "=====") texts.emplace_back();
        else texts.back() += line + "\n";
    }
    const int n = std::min({(int)texts.size(), eng.slots(), NC_MAX_SHARED});
    if (texts[0].empty() || n < 2) { std::fprintf(stderr, "--bench-shared: needs two prompts in %s and two slots\n", file.c_str()); return 1; }
    const int V = eng.config().vocab_size;
    std::string err;
    std::vector<std::vector<int>> prompt((size_t)n), text((size_t)n);
    std::vector<float> lg((size_t)V * NC_MAX_SHARED);
    auto fail = [&] { std::fprintf(stderr, "BENCH ERROR: %s\n", err.c_str()); return 1; };
    auto read = [&](int s, int& next) {
        eng.select_slot(s);
        eng.reset_state();
        return eng.forward_tokens(prompt[(size_t)s].data(), (int)prompt[(size_t)s].size(), false, nullptr, &next, err);
    };
    size_t steps = (size_t)most;
    for (int s = 0; s < n; ++s) {
        std::vector<TekkenTokenizer::ChatMessage> m(1);
        m[0].role = "user";
        m[0].content = texts[(size_t)s];
        prompt[(size_t)s] = tok.encode_chat_v15_messages(m, "none", "");
        int next = 0;
        if (!read(s, next)) return fail();
        auto& t = text[(size_t)s];
        while ((int)t.size() < most && next != TekkenTokenizer::ID_EOS) {
            t.push_back(next);
            if (!eng.forward_tokens(&t.back(), 1, false, nullptr, &next, err)) return fail();
        }
        steps = std::min(steps, t.size());
        std::printf("[shared] conversation %d: prompt %d tokens, text %d tokens\n", s, (int)prompt[(size_t)s].size(), (int)t.size());
    }
    if (steps < 2) { std::fprintf(stderr, "--bench-shared: an answer is too short\n"); return 1; }
    for (int rep = 0; rep < repeats; ++rep) for (int k = 1; k <= n; ++k) for (int first = 0; first < (k == 1 ? n : 1); ++first) {
        int next = 0;
        for (int s = first; s < first + k; ++s) if (!read(s, next)) return fail();
        double nll[NC_MAX_SHARED] = {}, sum = 0;
        int same[NC_MAX_SHARED] = {};
        std::vector<double> ms;
        eng.select_slot(first);
        eng.reset_stats();
        for (size_t i = 0; i + 1 < steps; ++i) {
            int slot[NC_MAX_SHARED], last[NC_MAX_SHARED];
            NcSamplingParams sp[NC_MAX_SHARED];
            const uint64_t seed[NC_MAX_SHARED] = {};
            const bool draft[NC_MAX_SHARED] = {};
            std::vector<int> out[NC_MAX_SHARED];
            for (int c = 0; c < k; ++c) { slot[c] = first + c; last[c] = text[(size_t)(first + c)][i]; sp[c].temp = 0.0f; }
            eng.select_slot(first);
            const auto a = std::chrono::steady_clock::now();
            if (k == 1 ? !eng.forward_tokens(last, 1, false, nullptr, &next, err) : !eng.step_shared(k, slot, last, sp, seed, draft, out, err)) return fail();
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
            if (!eng.logits_rows(0, k, lg.data(), err)) return fail();
            for (int c = 0; c < k; ++c) {
                const float* l = lg.data() + (size_t)c * V;
                const int want = text[(size_t)(first + c)][i + 1];
                const float top = *std::max_element(l, l + V);
                double z = 0;
                for (int v = 0; v < V; ++v) z += std::exp((double)(l[v] - top));
                nll[c] += std::log(z) - (double)(l[want] - top);
                same[c] += (k == 1 ? next : out[c].back()) == want;
            }
        }
        for (double m : ms) sum += m;
        std::sort(ms.begin(), ms.end());
        const auto& st = eng.stats();
        std::printf("[shared] %d in a pass: %.2f ms per pass (median %.2f), %.1f tok/s together, %.1f%% of experts in VRAM; score and next tokens as in the text:",
                    k, sum / (double)ms.size(), ms[ms.size() / 2], 1000.0 * k * (double)ms.size() / sum, 100.0 * (double)st.vram_expert_hits / (double)std::max<uint64_t>(1, st.total_expert_lookups));
        for (int c = 0; c < k; ++c) std::printf(" [%d] %.4f %d", first + c, nll[c] / (double)ms.size(), same[c]);
        std::printf(" of %d\n", (int)ms.size());
        std::fflush(stdout);
    }
    return 0;
}

// --score FILE: how well the model predicts real text, and how far its scores are from a reference run.
// FILE holds passages separated by byte 0x1E; the first line of each is "name tokens first", tokens = how many are used,
// first = position of the first scored one. Modes: rN reads in pieces of N tokens (0 = one piece), wN reads up to `first`
// and then goes on with N tokens per pass, the kernels used for writing. Without --score-ref DIR the run writes ref-r.bin / ref-w.bin
// (the 512 most likely words per position); with it, every position is compared with those. KL is exact on the 512 words, the rest is one bucket.
static int run_score(NcEngine& eng, const TekkenTokenizer& tok, const std::string& file, const std::string& modes, const std::string& ref_dir) {
    constexpr int TOP = 512, ROWS = 48;
    struct Rec { int32_t target; float lp; int32_t top; float top_lp; int32_t id[TOP]; float p[TOP]; };
    struct Passage { std::string name; std::vector<int> ids; int first; };
    std::vector<Passage> ps;
    std::string err;
    {
        std::ifstream f(file, std::ios::binary);
        std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()), part;
        std::istringstream parts(all);
        while (std::getline(parts, part, '\x1e')) {
            const size_t nl = part.find('\n');
            if (nl == std::string::npos) continue;
            Passage p; int want = 0;
            std::istringstream(part.substr(0, nl)) >> p.name >> want >> p.first;
            p.ids = tok.encode_plain(part.substr(nl + 1));
            p.ids.insert(p.ids.begin(), TekkenTokenizer::ID_BOS);
            if ((int)p.ids.size() < want || want <= p.first || p.first < 32) { std::fprintf(stderr, "--score: passage %s has %d tokens, wants %d\n", p.name.c_str(), (int)p.ids.size(), want); return 1; }
            p.ids.resize((size_t)want);
            ps.push_back(std::move(p));
        }
    }
    if (ps.empty()) { std::fprintf(stderr, "--score: no passages in %s\n", file.c_str()); return 1; }
    const int V = eng.config().vocab_size;
    std::istringstream ml(modes);
    std::string mode;
    while (std::getline(ml, mode, ',')) {
        const bool writing = mode[0] == 'w';
        const int step = std::atoi(mode.c_str() + 1);
        if ((mode[0] != 'r' && !writing) || (writing && (step < 1 || step > 5))) { std::fprintf(stderr, "--score-modes: rN or w1 to w5\n"); return 2; }
        const std::string bin = std::string("ref-") + mode[0] + ".bin";
        std::ifstream ref; std::ofstream out;
        if (ref_dir.empty()) out.open(bin, std::ios::binary); else ref.open(ref_dir + "/" + bin, std::ios::binary);
        if (ref_dir.empty() ? !out : !ref) { std::fprintf(stderr, "--score: cannot open %s\n", bin.c_str()); return 1; }
        std::ofstream txt("score-" + mode + ".txt");
        txt << "passage position target nll top same kl\n";
        std::vector<float> rows((size_t)ROWS * V);
        std::vector<Rec> rec(ROWS), rr(ROWS);
        int n_rows = 0; size_t total = 0; double nll = 0, klsum = 0; size_t same = 0;
        std::vector<int> pos(ROWS);
        bool bad = false;
        auto flush = [&](const Passage& p) {
            if (!n_rows) return;
            if (!ref_dir.empty() && !ref.read((char*)rr.data(), (std::streamsize)(sizeof(Rec) * (size_t)n_rows))) { bad = true; return; }
            std::vector<double> kl((size_t)n_rows, 0);
            std::vector<std::thread> th;
            for (int t = 0; t < 8; ++t) th.emplace_back([&, t] {
                std::vector<int32_t> ix((size_t)V);
                for (int r = t; r < n_rows; r += 8) {
                    const float* l = rows.data() + (size_t)r * V;
                    const int best = (int)(std::max_element(l, l + V) - l);
                    double z = 0;
                    for (int i = 0; i < V; ++i) z += std::exp((double)(l[i] - l[best]));
                    const double lz = std::log(z) + l[best];
                    Rec& c = rec[(size_t)r];
                    c.target = p.ids[(size_t)pos[(size_t)r] + 1]; c.lp = (float)(l[c.target] - lz); c.top = best; c.top_lp = (float)(l[best] - lz);
                    if (ref_dir.empty()) {
                        std::iota(ix.begin(), ix.end(), 0);
                        std::nth_element(ix.begin(), ix.begin() + TOP, ix.end(), [&](int a, int b) { return l[a] > l[b]; });
                        for (int i = 0; i < TOP; ++i) { c.id[i] = ix[(size_t)i]; c.p[i] = (float)(l[ix[(size_t)i]] - lz); }
                    } else {
                        const Rec& q = rr[(size_t)r];
                        double k = 0, pa = 0, pb = 0;
                        for (int i = 0; i < TOP; ++i) {
                            const double a = q.p[i], b = l[q.id[i]] - lz;
                            k += std::exp(a) * (a - b); pa += std::exp(a); pb += std::exp(b);
                        }
                        const double ta = std::max(1.0 - pa, 1e-9), tb = std::max(1.0 - pb, 1e-9);
                        kl[(size_t)r] = k + ta * std::log(ta / tb);
                    }
                }
            });
            for (auto& t : th) t.join();
            if (ref_dir.empty()) out.write((const char*)rec.data(), (std::streamsize)(sizeof(Rec) * (size_t)n_rows));
            for (int r = 0; r < n_rows; ++r) {
                const Rec& c = rec[(size_t)r];
                const bool s = ref_dir.empty() || rr[(size_t)r].top == c.top;
                if (!ref_dir.empty() && rr[(size_t)r].target != c.target) bad = true;
                txt << p.name << ' ' << pos[(size_t)r] << ' ' << c.target << ' ' << -c.lp << ' ' << c.top << ' ' << s << ' ' << kl[(size_t)r] << '\n';
                nll -= c.lp; klsum += kl[(size_t)r]; same += s;
            }
            total += (size_t)n_rows; n_rows = 0;
        };
        const auto t0 = std::chrono::steady_clock::now();
        for (const Passage& p : ps) {
            eng.reset_state();
            const int end = (int)p.ids.size() - 1;  // the last token is only a target
            int at = 0;
            while (at < end) {
                int n = at < p.first ? p.first - at : writing ? step : step > 0 ? step : eng.max_chunk();
                if (!writing && step == 0 && at == 0 && end <= eng.max_chunk()) n = end;
                n = std::min(n, end - at);
                if (!eng.forward_tokens(p.ids.data() + at, n, false, nullptr, nullptr, err)) { std::fprintf(stderr, "--score: %s\n", err.c_str()); return 1; }
                for (int r = std::max(0, p.first - at); r < n;) {
                    const int k = std::min({6, n - r, ROWS - n_rows});
                    if (!eng.logits_rows(r, k, rows.data() + (size_t)n_rows * V, err)) { std::fprintf(stderr, "--score: %s\n", err.c_str()); return 1; }
                    for (int i = 0; i < k; ++i) pos[(size_t)(n_rows + i)] = at + r + i;
                    n_rows += k; r += k;
                    if (n_rows == ROWS) flush(p);
                }
                at += n;
            }
            flush(p);
            if (bad) { std::fprintf(stderr, "--score: the reference does not belong to this text\n"); return 1; }
        }
        std::printf("[score] %s: %zu tokens in %zu passages, nll %.5f, perplexity %.4f, same top word %.3f%%, KL %.6f, %.0f s\n", mode.c_str(), total, ps.size(), nll / total,
                    std::exp(nll / total), 100.0 * same / total, klsum / total, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::fflush(stdout);
    }
    return 0;
}

int main(int argc, char** argv) {
#if defined(__GLIBC__)
    // Each request makes and drops copies of a conversation's state (28 MB) in a thread of its own. By default each thread
    // gets an arena, which keeps what was freed, and freeing one large block raises the size from which blocks go back to the
    // system. So the RAM in use grew with every request.
    mallopt(M_ARENA_MAX, 2);
    mallopt(M_MMAP_THRESHOLD, 512 * 1024);
    mallopt(M_TRIM_THRESHOLD, 16 * 1024 * 1024);
#endif
    NcEngineOpts opts;
    std::string chat_msg, system_msg, prompt_txt, ids_csv, image_path;
    std::string reasoning_effort = "low";
    std::string pp_csv = "512,2048";
    int gen_n = 128;
    int bench_tg = 128;
    int bench_repeats = 1;
    bool explicit_gpu_ids = false;
    bool peer_auto = false;
    int num_gpus_flag = -1;
    float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
    int top_k = 0;
    uint64_t seed = 42;
    bool do_info = false, do_bench = false, do_serve = false;
    std::string bench_steps_file, bench_shared_file;
    std::string score_file, score_modes = "r0,w5", score_ref;
    NcHttpServerConfig http_cfg;
    int http_port = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--version") { std::printf("strata-nemochonk %s\n", NEMOCHONK_VERSION); return 0; }
        else if (a == "--info") do_info = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--bench-steps") { do_bench = true; bench_steps_file = nx(); }
        else if (a == "--bench-shared") { do_bench = true; bench_shared_file = nx(); }
        else if (a == "--score") score_file = nx();
        else if (a == "--score-modes") score_modes = nx();
        else if (a == "--score-ref") score_ref = nx();
        else if (a == "--serve") do_serve = true;
        else if (a == "--port") http_port = std::atoi(nx().c_str());
        else if (a == "--host") http_cfg.host = nx();
        else if (a == "--served-model-name") http_cfg.served_model_name = nx();
        else if (a == "--model") opts.model_dir = nx();
        else if (a == "--chat") chat_msg = nx();
        else if (a == "--system") system_msg = nx();
        else if (a == "--reasoning") reasoning_effort = nx();
        else if (a == "--prompt") prompt_txt = nx();
        else if (a == "--ids") ids_csv = nx();
        else if (a == "--gen") gen_n = std::atoi(nx().c_str());
        else if (a == "--gpus") num_gpus_flag = std::atoi(nx().c_str());
        else if (a == "--gpu-ids") { opts.gpu_ids = parse_csv_ints(nx()); explicit_gpu_ids = true; }
        else if (a == "--peer-device") opts.peer_device = std::atoi(nx().c_str());
        else if (a == "--peer-direct") opts.peer_direct_signal = std::atoi(nx().c_str());
        else if (a == "--peer-auto") peer_auto = std::atoi(nx().c_str()) != 0;
        else if (a == "--split") opts.split_block = std::atoi(nx().c_str());
        else if (a == "--ctx") opts.max_ctx = std::atoi(nx().c_str());
        else if (a == "--slots") opts.slots = std::clamp(std::atoi(nx().c_str()), 1, 8);
        else if (a == "--slot-ctx") {
            if (!parse_csv_ints_strict(nx(), opts.slot_ctx) || opts.slot_ctx.empty() || opts.slot_ctx.size() > 8 || *std::min_element(opts.slot_ctx.begin(), opts.slot_ctx.end()) < 256) {
                std::fprintf(stderr, "--slot-ctx needs 1 to 8 sizes of at least 256 tokens\n");
                return 2;
            }
        }
        else if (a == "--chunk") opts.max_chunk = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--vram-experts-gb") opts.vram_experts_cap_gib = std::atof(nx().c_str());
        else if (a == "--vram-reserve-gb") opts.vram_reserve_gib = std::atof(nx().c_str());
        else if (a == "--elastic") {
            const std::string v = nx();
            opts.elastic = (v == "1" || v == "on" || v == "true");
        }
        else if (a == "--kv-init") opts.kv_init_tokens = std::max(256, std::atoi(nx().c_str()));
        else if (a == "--kv") {
            std::string v = nx();
            for (char& ch : v) ch = (char)std::tolower((unsigned char)ch);
            if (v == "bf16" || v == "f16" || v == "fp16") opts.kv_type = strata::nemochonk::NcKvType::BF16;
            else if (v == "q8_0" || v == "q8") opts.kv_type = strata::nemochonk::NcKvType::Q8_0;
            else if (v == "q4_0" || v == "q4") opts.kv_type = strata::nemochonk::NcKvType::Q4_0;
            else {
                std::fprintf(stderr, "Unknown --kv format '%s' (expected bf16, q8_0, or q4_0)\n", v.c_str());
                return 2;
            }
        }
        else if (a == "--promote") opts.promote_thresh = std::atoi(nx().c_str());
        else if (a == "--expert-profile") opts.expert_profile = nx();
        else if (a == "--overlap") opts.shortcut_overlap = (std::atoi(nx().c_str()) != 0);
        else if (a == "--cpu-threads") opts.cpu_threads = std::atoi(nx().c_str());
        else if (a == "--temp") temp = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-p") top_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--min-p") min_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-k") top_k = std::atoi(nx().c_str());
        else if (a == "--seed") { uint64_t uv = seed; if (parse_u64_safe(nx(), uv)) seed = uv; }
        else if (a == "--mtp") opts.load_mtp = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mtp-dir" || a == "--mtp-gguf") { opts.mtp_dir = nx(); opts.load_mtp = true; }
        else if (a == "--mtp-depth") opts.mtp_depth = std::atoi(nx().c_str());
        else if (a == "--mtp-adaptive") opts.mtp_adaptive = (std::atoi(nx().c_str()) != 0);
        else if (a == "--cuda-graph") opts.cuda_graph = (std::atoi(nx().c_str()) != 0) ? 1 : 0;
        else if (a == "--mtp-sample") opts.mtp_sample = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mmproj") opts.mmproj_path = nx();
        else if (a == "--image") image_path = nx();
        else if (a == "--lookup") opts.lookup_min_match = std::atoi(nx().c_str());
        else if (a == "--lookup-max-t") opts.lookup_max_t = std::atoi(nx().c_str());
        else if (a == "--ckpt-dir") opts.ckpt_dir = nx();
        else if (a == "--ckpt-pool-gb") opts.ckpt_pool_gib = std::max(1.0, std::atof(nx().c_str()));
        else if (a == "--ckpt-min-free-gb") opts.ckpt_min_free_gib = std::max(0.0, std::atof(nx().c_str()));
        else if (a == "--ckpt-chunk") opts.ckpt_chunk = std::max(256, std::atoi(nx().c_str()));
        else if (a == "--ckpt-keep-turns") opts.ckpt_keep_turns = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--ckpt-per-doubling") opts.ckpt_per_doubling = std::max(1, std::atoi(nx().c_str()));
        else if (a == "--ckpt-max-back") opts.ckpt_max_back = std::max(0LL, std::atoll(nx().c_str()));
        else if (a == "--ckpt-messages") opts.ckpt_messages = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--ckpt-min-piece") opts.ckpt_min_piece = std::max(16, std::atoi(nx().c_str()));
        else if (a == "--ckpt-shared-min") opts.ckpt_shared_min = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--dump-taps") opts.dump_taps_dir = nx();
        else if (a == "--pp") pp_csv = nx();
        else if (a == "--tg") bench_tg = std::atoi(nx().c_str());
        else if (a == "--repeats") bench_repeats = std::atoi(nx().c_str());
        else { std::fprintf(stderr, "Unknown argument: %s\n", a.c_str()); print_usage(); return 2; }
    }

    if (opts.model_dir.empty()) {
        std::fprintf(stderr, "ERROR: --model DIR is required\n");
        print_usage();
        return 2;
    }
    if (!opts.slot_ctx.empty()) {   // decides both, wherever it stands
        if (http_port <= 0) { std::fprintf(stderr, "ERROR: --slot-ctx needs --port\n"); return 2; }
        opts.slots = (int)opts.slot_ctx.size();
        opts.max_ctx = *std::max_element(opts.slot_ctx.begin(), opts.slot_ctx.end());
    }
    if (do_info) return run_info(opts.model_dir);
    if (opts.ckpt_dir == "auto") {   // $HOME/.cache/nemochonk-ckpt, private to this user
        const char* home = std::getenv("HOME");
        if (!home || !*home) { std::fprintf(stderr, "ERROR: --ckpt-dir auto needs HOME\n"); return 2; }
        const std::string cache = std::string(home) + "/.cache";
        if (::mkdir(cache.c_str(), 0700) != 0 && errno != EEXIST) {
            std::fprintf(stderr, "ERROR: cannot create %s: %s\n", cache.c_str(), std::strerror(errno));
            return 2;
        }
        opts.ckpt_dir = cache + "/nemochonk-ckpt";
    }
    if (const char* e = std::getenv("STRATA_CKPT_ANY_BUILD")) opts.ckpt_strict_build = std::atoi(e) == 0;

    if (num_gpus_flag > 0 && !explicit_gpu_ids) {
        opts.gpu_ids.clear();
        for (int g = 0; g < num_gpus_flag; ++g) opts.gpu_ids.push_back(g);
    }

    // --peer-auto (opt-in): Peer-Direct puts every dense layer, the KV cache, the LRU promotions and the per-layer
    // routing reads on the primary card, while the peer only holds a static expert tier, so the primary should be the
    // card on the faster host link (docs/NEMOCHONK.md, "Choosing the primary GPU"). Measure both links; swap the
    // cards when the peer's is clearly faster (twice in a row) and either card can hold the primary's share.
    if (peer_auto && opts.peer_device >= 0 && opts.gpu_ids.size() == 1 && opts.peer_device != opts.gpu_ids[0]) {
        const char* env_ds = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        const bool direct = opts.peer_direct_signal >= 0 ? opts.peer_direct_signal != 0
                                                         : (env_ds != nullptr && std::atoi(env_ds) != 0);
        if (!direct) {
            std::fprintf(stderr, "[nc] --peer-auto: needs Peer-Direct (--peer-direct 1); the GPU order is kept\n");
        } else {
            const int prim = opts.gpu_ids[0], peer = opts.peer_device;
            const NcHostLink lp = nc_probe_host_link(prim);
            const NcHostLink lq = nc_probe_host_link(peer);
            if (!lp.ok || !lq.ok) {
                std::fprintf(stderr, "[nc] --peer-auto: the host link measurement failed; the GPU order is kept\n");
            } else {
                std::fprintf(stderr, "[nc] --peer-auto: primary GPU %d %.1f GB/s H2D, %.0f us 4 KiB D2H | "
                             "peer GPU %d %.1f GB/s H2D, %.0f us 4 KiB D2H\n",
                             prim, lp.h2d_gbs, lp.d2h_small_us, peer, lq.h2d_gbs, lq.d2h_small_us);
                bool better = nc_peer_link_better(lp, lq);
                if (better) better = nc_peer_link_better(nc_probe_host_link(prim), nc_probe_host_link(peer));
                if (!better) {
                    std::fprintf(stderr, "[nc] --peer-auto: the primary GPU %d keeps its role\n", prim);
                } else if (!nc_peer_swap_safe(lp, lq)) {
                    std::fprintf(stderr, "[nc] --peer-auto: the peer GPU %d has the faster link but differs in SM or VRAM; "
                                 "the GPU order is kept (swap --gpu-ids / --peer-device by hand if it fits)\n", peer);
                } else {
                    opts.gpu_ids[0] = peer;
                    opts.peer_device = prim;
                    std::fprintf(stderr, "[nc] --peer-auto: GPU %d (faster host link) is now the primary, GPU %d the peer\n",
                                 peer, prim);
                }
            }
        }
    }

    // Load tokenizer when needed
    TekkenTokenizer tok;
    std::string err;
    if (!do_serve && (http_port > 0 || do_bench || !score_file.empty() || !chat_msg.empty() || !prompt_txt.empty() || gen_n > 0)) {
        auto tt0 = std::chrono::steady_clock::now();
        if (!tok.load_auto(opts.model_dir, err)) {
            std::fprintf(stderr, "ERROR loading tokenizer: %s\n", err.c_str());
            return 1;
        }
        double ts = std::chrono::duration<double>(std::chrono::steady_clock::now() - tt0).count();
        std::fprintf(stderr, "[nc] Tekken v15 tokenizer loaded (%d vocab) in %.2fs\n", tok.vocab_size, ts);
    }

    NcEngine eng;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "ERROR loading engine: %s\n", err.c_str());
        return 1;
    }

    if (do_serve) return run_serve(eng, opts);
    if (http_port > 0) {
        http_cfg.port = http_port;
        http_cfg.default_reasoning_effort = reasoning_effort;
        http_cfg.default_temp = temp;
        http_cfg.default_top_p = top_p;
        http_cfg.default_min_p = min_p;
        http_cfg.default_top_k = top_k;
        http_cfg.default_seed = seed;
        http_cfg.default_max_tokens = (gen_n > 128) ? gen_n : 2048;
        return run_openai_http_server(eng, tok, opts, http_cfg, sample_logits);
    }

    if (!score_file.empty()) return run_score(eng, tok, score_file, score_modes, score_ref);

    if (do_bench && !bench_steps_file.empty() && std::getenv("STRATA_TAPLOG")) {
        // Test only, for DFlash2: the --bench-steps file lists "name<TAB>request file" per line. Each request is written one
        // token at a time at temperature 0, without drafts; DIR/name gets tokens.bin (int32, prompt then answer), meta.txt
        // ("from prompt total"), taps.bin (version A) and taps_b.bin (version B), BF16 [5][dim] per position from `from`.
        const std::string dir = std::getenv("STRATA_TAPLOG");
        const char* re = std::getenv("STRATA_TAPLOG_REASONING");
        const std::string effort = re ? re : "low";   // the server's default
        std::ifstream lf(bench_steps_file);
        std::string line;
        while (std::getline(lf, line)) {
            const size_t tab = line.find('\t');
            if (line.empty() || tab == std::string::npos) continue;
            const std::string name = line.substr(0, tab), out = dir + "/" + name;
            std::ifstream tf(line.substr(tab + 1), std::ios::binary);
            std::string body((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
            if (body.empty()) { std::fprintf(stderr, "[taplog] cannot read %s\n", line.c_str()); return 1; }
            std::vector<TekkenTokenizer::ChatMessage> msgs(1);
            msgs[0].role = "user";
            msgs[0].content = body;
            const std::vector<int> prompt = tok.encode_chat_v15_messages(msgs, effort, "");
            const int from = std::max(0, (int)prompt.size() - 20000);
            std::FILE* fa = std::fopen((out + "/taps.bin").c_str(), "wb");
            std::FILE* fb = std::fopen((out + "/taps_b.bin").c_str(), "wb");
            if (!fa || !fb) { std::fprintf(stderr, "[taplog] cannot write in %s (make the folder first)\n", out.c_str()); return 1; }
            eng.reset_state();
            if (!std::getenv("STRATA_TAPLOG_DRY")) eng.set_tap_log(fa, fb, from);   // DRY: same steps without the log, for the check
            std::vector<int> ref;
            int nxt = 0;
            const auto t0 = std::chrono::steady_clock::now();
            // STRATA_TAPLOG_TEMP (in %, 0 = the likeliest token): how the answer is written; min_p as given on the command line
            const float lt = (float)(std::getenv("STRATA_TAPLOG_TEMP") ? std::atoi(std::getenv("STRATA_TAPLOG_TEMP")) : 0) / 100.0f;
            std::mt19937_64 lrng(1234 + (uint64_t)from + prompt.size());
            bool ok = eng.forward_and_sample(prompt.data(), (int)prompt.size(), lt, top_p, min_p, top_k, lrng(), &nxt, err);
            while (ok && (int)ref.size() < bench_tg && nxt != TekkenTokenizer::ID_EOS) {
                ref.push_back(nxt);
                ok = eng.forward_and_sample(&ref.back(), 1, lt, top_p, min_p, top_k, lrng(), &nxt, err);
            }
            const bool taps_ok = eng.set_tap_log(nullptr, nullptr, 0);
            const bool wrote = std::fclose(fa) == 0 && std::fclose(fb) == 0 && taps_ok;
            if (!ok) { std::fprintf(stderr, "BENCH ERROR: %s\n", err.c_str()); return 1; }
            ref.push_back(nxt);   // known, never read: no taps for its position
            const char* ck = std::getenv("STRATA_TAPLOG_CHECK");   // name of a text: replay its answer without the log
            if (ck && name == ck) {
                // Writing is not bit-exact from run to run (round 55: 470 to 474 of 480 next tokens as in the reference), so
                // the answer is fed in token by token and each next token is compared, as --bench-steps does.
                eng.reset_state();
                ok = eng.forward_tokens(prompt.data(), (int)prompt.size(), false, nullptr, &nxt, err);
                size_t same = ok && nxt == ref[0], n = 1;
                for (size_t i = 0; ok && i + 1 < ref.size(); ++i, ++n) {
                    ok = eng.forward_tokens(&ref[i], 1, false, nullptr, &nxt, err);
                    same += ok && nxt == ref[i + 1];
                }
                std::printf("[taplog] %s replayed without the log: %zu of %zu next tokens as with the log\n", name.c_str(), same, n);
            }
            std::vector<int> all(prompt);
            all.insert(all.end(), ref.begin(), ref.end());
            std::FILE* ft = std::fopen((out + "/tokens.bin").c_str(), "wb");
            const bool tok_ok = ft && std::fwrite(all.data(), 4, all.size(), ft) == all.size() && std::fclose(ft) == 0;
            std::ofstream(out + "/meta.txt") << from << " " << prompt.size() << " " << all.size() << "\n";
            std::ofstream(out + "/answer.txt") << tok.decode(ref);
            std::printf("[taplog] %s: prompt %d tokens, answer %d tokens, from %d, %.1f s, files %s\n", name.c_str(), (int)prompt.size(),
                        (int)ref.size(), from, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                        wrote && tok_ok ? "ok" : "NOT OK");
            std::fflush(stdout);
        }
        return 0;
    }

    if (do_bench && !bench_shared_file.empty()) return run_bench_shared(eng, tok, bench_shared_file, bench_tg, bench_repeats);

    if (do_bench && !bench_steps_file.empty()) {
        // Cost of several tokens per pass while writing: write a reference answer to a real text one token at a time,
        // then read the same prompt again and replay that answer in steps of k tokens.
        std::ifstream tf(bench_steps_file, std::ios::binary);
        std::string body((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
        if (body.empty()) { std::fprintf(stderr, "--bench-steps: cannot read %s\n", bench_steps_file.c_str()); return 1; }
        std::vector<TekkenTokenizer::ChatMessage> msgs(1);
        msgs[0].role = "user";
        msgs[0].content = body + "\n\nWrite a detailed summary of the material above, in at least 600 words.";
        const std::vector<int> prompt = tok.encode_chat_v15_messages(msgs, "none", "");
        std::vector<int> ref;
        int nxt = 0;
        auto read_prompt = [&]() {
            eng.reset_state();
            return eng.forward_tokens(prompt.data(), (int)prompt.size(), false, nullptr, &nxt, err);
        };
        if (!read_prompt()) { std::fprintf(stderr, "BENCH ERROR: %s\n", err.c_str()); return 1; }
        while ((int)ref.size() < bench_tg && nxt != TekkenTokenizer::ID_EOS) {
            ref.push_back(nxt);
            if (!eng.forward_tokens(&ref.back(), 1, false, nullptr, &nxt, err)) { std::fprintf(stderr, "BENCH ERROR: %s\n", err.c_str()); return 1; }
        }
        std::printf("[steps] prompt %d tokens, reference answer %d tokens\n", (int)prompt.size(), (int)ref.size());
        for (int rep = 0; rep < bench_repeats; ++rep) for (int k = 1; k <= 5; ++k) {
            if (!read_prompt()) { std::fprintf(stderr, "BENCH ERROR: %s\n", err.c_str()); return 1; }
            eng.reset_stats();
            std::vector<double> ms;
            int same = 0;
            for (size_t i = 0; i + (size_t)k <= ref.size(); i += (size_t)k) {
                const auto a = std::chrono::steady_clock::now();
                if (!eng.forward_tokens(ref.data() + i, k, false, nullptr, &nxt, err)) { std::fprintf(stderr, "BENCH ERROR: %s\n", err.c_str()); return 1; }
                ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
                if (i + (size_t)k < ref.size()) same += nxt == ref[i + (size_t)k];
            }
            double sum = 0; for (double m : ms) sum += m;
            std::sort(ms.begin(), ms.end());
            const auto& st = eng.stats();
            std::printf("[steps] %d per pass: %.2f ms per pass (median %.2f), %.1f tok/s, %d of %d next tokens as in the reference, %.1f%% of experts in VRAM\n",
                        k, sum / ms.size(), ms[ms.size() / 2], 1000.0 * k * ms.size() / sum, same, (int)ms.size(),
                        100.0 * (double)st.vram_expert_hits / (double)std::max<uint64_t>(1, st.total_expert_lookups));
            std::fflush(stdout);
        }
        if (eng.slots() > 1) {
            // Two different conversations: each alone, then both in one pass, against each one's own reference answer.
            std::vector<int> pr[2], rf[2];
            int nx[2] = {0, 0};
            bool good = true;
            auto read2 = [&]() {
                for (int s = 0; s < 2 && good; ++s) {
                    eng.select_slot(s);
                    eng.reset_state();
                    good = eng.forward_tokens(pr[s].data(), (int)pr[s].size(), false, nullptr, &nx[s], err);
                }
                return good;
            };
            for (int s = 0; s < 2; ++s) {
                msgs[0].content = (s ? body.substr(body.size() * 2 / 3) : body.substr(0, body.size() * 2 / 3)) + "\n\nWrite a detailed summary of the material above, in at least 600 words.";
                pr[s] = tok.encode_chat_v15_messages(msgs, "none", "");
            }
            read2();
            for (int s = 0; s < 2 && good; ++s) {
                eng.select_slot(s);
                while (good && (int)rf[s].size() < bench_tg && nx[s] != TekkenTokenizer::ID_EOS) {
                    rf[s].push_back(nx[s]);
                    good = eng.forward_tokens(&rf[s].back(), 1, false, nullptr, &nx[s], err);
                }
            }
            const size_t n = std::min(rf[0].size(), rf[1].size());
            std::printf("[pair] prompts %d and %d tokens, %d steps\n", (int)pr[0].size(), (int)pr[1].size(), (int)n);
            for (int rep = 0; rep < bench_repeats && good; ++rep) for (int mode = 0; mode < 2 && good; ++mode) {
                if (!read2()) break;
                int same[2] = {0, 0};
                const auto a = std::chrono::steady_clock::now();
                for (size_t i = 0; i < n && good; ++i) {
                    const int t2[2] = {rf[0][i], rf[1][i]};
                    if (mode == 0) {
                        for (int s = 0; s < 2 && good; ++s) { eng.select_slot(s); good = eng.forward_tokens(&t2[s], 1, false, nullptr, &nx[s], err); }
                    } else {
                        NcSamplingParams sp[2];
                        sp[0].temp = sp[1].temp = 0.0f;
                        const uint64_t sd[2] = {0, 0};
                        const bool dr[2] = {false, false};
                        std::vector<int> o[2];
                        eng.select_slot(0);
                        good = eng.step_pair(1, t2, sp, sd, dr, o, err);
                        for (int s = 0; s < 2 && good; ++s) nx[s] = o[s].back();
                    }
                    for (int s = 0; s < 2 && i + 1 < n; ++s) same[s] += nx[s] == rf[s][i + 1];
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / (double)n;
                std::printf("[pair] %s: %.2f ms per step of two tokens, %.1f tok/s together, next tokens as in the reference: %d and %d of %d\n",
                            mode ? "one shared pass" : "taking turns", ms, 2000.0 / ms, same[0], same[1], (int)n - 1);
                std::fflush(stdout);
            }
            if (!good) { std::fprintf(stderr, "BENCH ERROR: %s\n", err.c_str()); return 1; }
        }
        return 0;
    }

    if (do_bench) {
        auto pp_lens = parse_csv_ints(pp_csv);
        std::printf("\n| Mode | GPUs | Prompt (tok) | Gen (tok) | pp (tok/s) | tg (tok/s) | VRAM Hit%% | Promotes |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");

        // Build deterministic realistic English+code token sequence so MoE routing & MTP acceptance match real workloads
                std::string seed_text =
            "A hybrid Mixture-of-Experts language model combines linear-time Gated Delta Product recurrence layers "
            "with periodic DeepSeek Sparse Attention layers and latent routed experts quantized in OCP MXFP4. "
            "During inference on multi-GPU workstations, hot experts stay pinned in GPU VRAM while cold experts "
            "execute on multi-threaded AVX2 CPU cores overlapped with the mixer block. "
            "def fibonacci(n: int) -> int:\n"
            "    a, b = 0, 1\n"
            "    for _ in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a\n\n";
        std::vector<int> unit = tok.encode_plain(seed_text);
        if (unit.empty()) unit = {1500, 1600, 1700, 1800};
        std::vector<int> tail = tok.encode_plain(
            "Summarize the architecture and write a concise Python implementation of binary search.");
        auto make_prompt = [&](int pp_n) {
            std::vector<int> pr;
            pr.reserve((size_t)pp_n + 64);
            pr.push_back(TekkenTokenizer::ID_BOS);
            pr.push_back(TekkenTokenizer::ID_INST);
            while ((int)pr.size() + (int)tail.size() + 1 < pp_n) {
                pr.insert(pr.end(), unit.begin(), unit.end());
            }
            pr.resize((size_t)std::max(2, pp_n - (int)tail.size() - 1));
            pr.insert(pr.end(), tail.begin(), tail.end());
            pr.push_back(TekkenTokenizer::ID_INST_END);
            if ((int)pr.size() > pp_n) pr.resize((size_t)pp_n);
            return pr;
        };

        for (int pp_n : pp_lens) {
            if (pp_n + bench_tg > opts.max_ctx) {
                std::fprintf(stderr, "[bench] skipping pp=%d + tg=%d > ctx=%d\n", pp_n, bench_tg, opts.max_ctx);
                continue;
            }
            auto cur_prompt = make_prompt(pp_n);
            for (int rep = 0; rep < bench_repeats; ++rep) {
                eng.reset_state();
                eng.reset_stats();
                int next_id = 0;
                auto t0 = std::chrono::steady_clock::now();
                if (!eng.forward_tokens(cur_prompt.data(), pp_n, false, nullptr, &next_id, err)) {
                    std::fprintf(stderr, "BENCH ERROR (pp): %s\n", err.c_str());
                    return 1;
                }
                auto t1 = std::chrono::steady_clock::now();
                double pp_s = std::chrono::duration<double>(t1 - t0).count();
                double pp_tps = (double)pp_n / pp_s;

                eng.reset_stats();
                auto tg0 = std::chrono::steady_clock::now();
                int generated = 0;
                while (generated < bench_tg) {
                    if (next_id == TekkenTokenizer::ID_EOS) next_id = 1500 + (generated % 5000);
                    if (opts.load_mtp || opts.lookup_min_match > 0) {
                        std::vector<int> step_toks;
                        if (!eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)) {
                            std::fprintf(stderr, "BENCH ERROR (mtp): %s\n", err.c_str());
                            return 1;
                        }
                        generated += (int)step_toks.size();
                        next_id = step_toks.back();
                    } else {
                        if (!eng.forward_tokens(&next_id, 1, false, nullptr, &next_id, err)) {
                            std::fprintf(stderr, "BENCH ERROR (tg): %s\n", err.c_str());
                            return 1;
                        }
                        generated++;
                    }
                }
                auto tg1 = std::chrono::steady_clock::now();
                double tg_s = std::chrono::duration<double>(tg1 - tg0).count();
                double tg_tps = (double)generated / tg_s;

                const auto& st = eng.stats();
                double hit_pct = st.total_expert_lookups > 0
                    ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
                const char* mode_lbl = (opts.load_mtp && opts.lookup_min_match > 0) ? "MTP+Lookup"
                                     : (opts.load_mtp ? "MTP" : (opts.lookup_min_match > 0 ? "Lookup" : "Base"));
                std::printf("| %s | %d | %d | %d | %.2f | %.2f | %.1f%% | %llu |\n",
                            mode_lbl,
                            eng.placement().num_gpus, pp_n, generated, pp_tps, tg_tps, hit_pct,
                            (unsigned long long)st.lru_promotions);
    if (st.mtp_steps > 0) {
        std::fprintf(stderr, "[nc] MTP: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                     100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                     (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
    }
    if (st.lookup_steps > 0) {
        std::fprintf(stderr, "[nc] Lookup: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_drafted,
                     100.0 * (double)st.lookup_accepted / std::max<double>(1.0, (double)st.lookup_drafted),
                     (double)(st.lookup_accepted + st.lookup_steps) / (double)st.lookup_steps);
    }
    if (st.elastic_borrows > 0 || st.elastic_returns > 0) {
        std::fprintf(stderr, "[nc] Elastic VMM: borrowed=%llu chunks, returned=%llu chunks\n",
                     (unsigned long long)st.elastic_borrows, (unsigned long long)st.elastic_returns);
    }
                std::fflush(stdout);
            }
        }
        return 0;
    }

    // Build prompt token IDs
    std::vector<int> prompt_ids;
    if (!ids_csv.empty()) {
        prompt_ids = parse_csv_ints(ids_csv);
    } else if (!chat_msg.empty()) {
        prompt_ids = tok.encode_chat_v15(chat_msg, system_msg, reasoning_effort);
    } else if (!prompt_txt.empty()) {
        prompt_ids.push_back(TekkenTokenizer::ID_BOS);
        auto e = tok.encode_plain(prompt_txt);
        prompt_ids.insert(prompt_ids.end(), e.begin(), e.end());
    } else {
        std::fprintf(stderr, "ERROR: provide --chat, --prompt, --ids, --bench, or --serve\n");
        return 2;
    }

    std::fprintf(stderr, "[nc] Prompt tokens (%zu):", prompt_ids.size());
    for (size_t i = 0; i < std::min<size_t>(24, prompt_ids.size()); ++i) std::fprintf(stderr, " %d", prompt_ids[i]);
    if (prompt_ids.size() > 24) std::fprintf(stderr, " ...");
    std::fprintf(stderr, "\n");

    std::mt19937_64 rng(seed);
    std::vector<float> logits;
    int next_id = 0;
    bool need_logits = (temp > 0.0f) || !opts.dump_taps_dir.empty();

    auto t_pp0 = std::chrono::steady_clock::now();
    if (!image_path.empty()) {
        if (!eng.has_mmproj()) {
            std::fprintf(stderr, "ERROR: --image requires --mmproj PATH\n");
            return 2;
        }
        std::vector<uint16_t> img_bf16;
        int img_toks = 0;
        if (!eng.encode_image_file(image_path, img_bf16, img_toks, err)) {
            std::fprintf(stderr, "ERROR encoding image: %s\n", err.c_str());
            return 1;
        }
        // Inject image embeddings right after [INST] (or BOS if --prompt)
        int split_idx = 1;
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            if (prompt_ids[i] == TekkenTokenizer::ID_INST) { split_idx = (int)i + 1; break; }
        }
        if (!eng.forward_tokens(prompt_ids.data(), split_idx, false, nullptr, nullptr, err)) {
            std::fprintf(stderr, "ERROR in prefill prefix: %s\n", err.c_str());
            return 1;
        }
        if (!eng.forward_embeddings_bf16(img_bf16.data(), img_toks, false, nullptr, nullptr, err)) {
            std::fprintf(stderr, "ERROR in image prefill: %s\n", err.c_str());
            return 1;
        }
        const int img_end_id = 13; // [IMG_END]
        if (!eng.forward_tokens(&img_end_id, 1, false, nullptr, nullptr, err)) {
            std::fprintf(stderr, "ERROR in image_end prefill: %s\n", err.c_str());
            return 1;
        }
        if (!eng.forward_tokens(prompt_ids.data() + split_idx, (int)prompt_ids.size() - split_idx,
                                need_logits, need_logits ? &logits : nullptr, &next_id, err)) {
            std::fprintf(stderr, "ERROR in prefill suffix: %s\n", err.c_str());
            return 1;
        }
    } else if (!eng.forward_tokens(prompt_ids.data(), (int)prompt_ids.size(), need_logits,
                            need_logits ? &logits : nullptr, &next_id, err)) {
        std::fprintf(stderr, "ERROR in prefill: %s\n", err.c_str());
        return 1;
    }
    auto t_pp1 = std::chrono::steady_clock::now();
    double pp_s = std::chrono::duration<double>(t_pp1 - t_pp0).count();

    if (!opts.dump_taps_dir.empty() && !logits.empty()) {
        std::vector<std::pair<float, int>> top;
        top.reserve(logits.size());
        for (int i = 0; i < (int)logits.size(); ++i) top.push_back({logits[(size_t)i], i});
        std::partial_sort(top.begin(), top.begin() + 32, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::ofstream ofs(opts.dump_taps_dir + "/logits_top32.txt");
        for (int i = 0; i < 32; ++i) {
            ofs << i << "\t" << top[(size_t)i].second << "\t" << top[(size_t)i].first
                << "\t" << tok.decode_token(top[(size_t)i].second, true) << "\n";
        }
        std::ofstream lbin(opts.dump_taps_dir + "/last_logits.bin", std::ios::binary);
        lbin.write(reinterpret_cast<const char*>(logits.data()), (std::streamsize)(logits.size() * sizeof(float)));
        std::fprintf(stderr, "[nc] Dumped parity taps + top-32 logits to %s\n", opts.dump_taps_dir.c_str());
    }

    if (temp > 0.0f) next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);

    eng.reset_stats();
    auto t_tg0 = std::chrono::steady_clock::now();
    int gen_cnt = 0;
    std::vector<int> gen_ids;
    while (gen_cnt < gen_n) {
        gen_ids.push_back(next_id);
        std::string piece = tok.decode_token(next_id, false);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
        gen_cnt++;
        if (next_id == TekkenTokenizer::ID_EOS) break;
        if (gen_cnt >= gen_n) break;

        if ((opts.load_mtp || opts.lookup_min_match > 0) && (temp <= 0.0f || opts.mtp_sample)) {
            std::vector<int> step_toks;
            const bool step_ok = temp <= 0.0f
                ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)
                : eng.step_mtp_sample(next_id, opts.mtp_depth, NcSamplingParams{temp, top_p, min_p, top_k}, rng,
                                      step_toks, err);
            if (!step_ok) {
                std::fprintf(stderr, "\nERROR in MTP decode: %s\n", err.c_str());
                return 1;
            }
            for (size_t si = 0; si + 1 < step_toks.size() && gen_cnt < gen_n; ++si) {
                int tid = step_toks[si];
                gen_ids.push_back(tid);
                std::string sp = tok.decode_token(tid, false);
                std::fwrite(sp.data(), 1, sp.size(), stdout);
                std::fflush(stdout);
                gen_cnt++;
                if (tid == TekkenTokenizer::ID_EOS) { next_id = tid; break; }
            }
            if (next_id == TekkenTokenizer::ID_EOS || gen_cnt >= gen_n) break;
            next_id = step_toks.back();
        } else {
            if (!eng.forward_and_sample(&next_id, 1, temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                std::fprintf(stderr, "\nERROR in decode: %s\n", err.c_str());
                return 1;
            }
        }
    }
    auto t_tg1 = std::chrono::steady_clock::now();
    double tg_s = std::chrono::duration<double>(t_tg1 - t_tg0).count();

    const auto& st = eng.stats();
    double hit_pct = st.total_expert_lookups > 0
        ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
    std::fprintf(stderr, "\n[nc] pp: %zu tok in %.3fs (%.2f tok/s) | tg: %d tok in %.3fs (%.2f tok/s) | VRAM expert hits: %.1f%% (%llu/%llu, promos=%llu)\n",
                 prompt_ids.size(), pp_s, (double)prompt_ids.size() / std::max(pp_s, 1e-9),
                 gen_cnt, tg_s, (double)std::max(0, gen_cnt - 1) / std::max(tg_s, 1e-9),
                 hit_pct, (unsigned long long)(st.vram_expert_hits + st.peer_expert_hits),
                 (unsigned long long)st.total_expert_lookups,
                 (unsigned long long)st.lru_promotions);
    if (st.mtp_steps > 0) {
        std::fprintf(stderr, "[nc] MTP: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                     100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                     (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
    }
    if (st.lookup_steps > 0) {
        std::fprintf(stderr, "[nc] Lookup: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_drafted,
                     100.0 * (double)st.lookup_accepted / std::max<double>(1.0, (double)st.lookup_drafted),
                     (double)(st.lookup_accepted + st.lookup_steps) / (double)st.lookup_steps);
    }
    if (st.elastic_borrows > 0 || st.elastic_returns > 0) {
        std::fprintf(stderr, "[nc] Elastic VMM: borrowed=%llu chunks, returned=%llu chunks\n",
                     (unsigned long long)st.elastic_borrows, (unsigned long long)st.elastic_returns);
    }
    return 0;
}
