// engine/src/nemochonk/nc_engine.hpp - Native Strata multi-GPU + hybrid CPU/GPU engine for Mistral 5 NemoChonk-Nano-95B-A7B.
#pragma once
#include <functional>
#include <cmath>

#include "nc_ckpt_splits.hpp"
#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_kernels.cuh"
#include "nc_safetensors.hpp"
#include "nc_sampling.hpp"
#include "nc_keep.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct NcEngineOpts {
    std::string model_dir;
    std::vector<int> gpu_ids = {0};     // e.g. {0} for 1x3090, {0, 1} for 2x3090
    int peer_device = -1;               // >=0: asymmetric Peer Experts GPU (all dense/KV on gpu_ids[0], cold MoE tier on peer_device)
    int peer_direct_signal = -1;        // -1 = read STRATA_PEER_DIRECT_SIGNAL env (default 0), 0 = off, 1 = hardware mapped-flag handoff
    int split_block = -1;               // -1 = auto balanced split across gpu_ids
    int max_ctx = 8192;                 // max KV context length
    int max_chunk = 0;                  // max prefill chunk size (0 = auto: 256..4096 based on VRAM headroom)
    double vram_reserve_gib = 0.375;    // safety VRAM headroom per GPU (384 MiB)
    double vram_experts_cap_gib = -1.0; // <0 = use all remaining VRAM after dense+KV+scratch
    int cpu_threads = 0;                // 0 = auto
    int promote_thresh = 3;             // dynamic LRU promote threshold during decode (0 = off/static)
    std::string expert_profile = "auto"; // --expert-profile PATH|auto|off: hot-expert preloading profile
    bool shortcut_overlap = true;       // overlap CPU cold experts with GPU mixer + shared + hot experts
    bool load_mtp = false;              // load mtp_layers.0 + mtp_linear for speculative drafting
    std::string mtp_dir;                // optional Safetensors dir supplying MTP head for GGUF models
    int mtp_depth = 3;                  // 1..5 draft steps when load_mtp=true
    int cuda_graph = -1;                // --cuda-graph 0|1, -1 = read STRATA_NC_CUDA_GRAPH (default off): replay each GDP block's
                                        // decode / verify segment (T <= 6) as one CUDA graph instead of ~20 launches
    bool mtp_adaptive = true;           // --mtp-adaptive 0|1: dynamically adapt draft depth to acceptance EMA
    bool mtp_sample = true;             // also draft for temperature > 0 (exact speculative sampling, step_mtp_sample)
    int lookup_min_match = 0;           // --lookup N: suffix-lookup min match (0 = off, 3 = recommended)
    int lookup_max_t = 5;               // --lookup-max-t N: max suffix-lookup draft tokens (1..5)
    bool elastic = false;               // --elastic: CUDA VMM dynamic KV <-> experts borrowing
    int kv_init_tokens = 4096;          // --kv-init: initial mapped KV tokens when elastic=true
    NcKvType kv_type = NcKvType::BF16;  // --kv: DSA K/V cache format (bf16 | q8_0 | q4_0)
    std::string mmproj_path;            // --mmproj PATH: optional GGUF Pixtral vision projector
    std::string dump_taps_dir;          // optional directory to dump FP32 layer taps for parity checks
    bool quiet = false;
    int slots = 1;                      // --slots N: separate conversations, each with max_ctx tokens (HTTP server)
    std::vector<int> slot_ctx;          // --slot-ctx A,B,...: one conversation for each, with so many tokens; then slots is their
                                        // number and max_ctx the largest. Empty: every slot has max_ctx.
    int ctx_of(int slot) const { return slot >= 0 && slot < (int)slot_ctx.size() ? slot_ctx[(size_t)slot] : max_ctx; }
    // --ckpt-dir DIR: save conversations to disk and load the deepest saved prefix of any prompt (empty = off).
    std::string ckpt_dir;
    double ckpt_pool_gib = 64.0;        // --ckpt-pool-gb: least recently used branches are deleted above this
    double ckpt_min_free_gib = 20.0;    // --ckpt-min-free-gb: never fill the disk past this much free space
    int ckpt_chunk = 2048;              // --ckpt-chunk: a save point every this many tokens of a prompt or answer
    bool ckpt_strict_build = true;      // checkpoints of another engine build are not loaded (STRATA_CKPT_ANY_BUILD=1: off)
    int ckpt_keep_turns = 8;            // --ckpt-keep-turns: the starts and ends of the last N user turns stay loadable as is
    int64_t ckpt_max_back = 0;          // --ckpt-max-back: no thinned-out states further back than this (tokens; 0: no limit)
    int ckpt_per_doubling = 4;          // --ckpt-per-doubling: states kept per doubling of distance behind a branch's end
    // --ckpt-messages: save points at the starts of the last N messages a request adds. Off by default: each one is
    // one more prefill piece, about 0.45 s each (measured), for little gain (NOTES.md, phase 3).
    int ckpt_messages = 0;
    int ckpt_shared_min = 0;            // --ckpt-shared-min: save the shared start (system prompt + tools) only from this size (0: ckpt_min_piece)
    int ckpt_min_piece = 2048;          // --ckpt-min-piece: no extra message save point closer than this to another
};

struct NcStats {
    uint64_t total_expert_lookups = 0;
    uint64_t vram_expert_hits = 0;
    uint64_t peer_expert_hits = 0;
    uint64_t cpu_expert_misses = 0;
    uint64_t lru_promotions = 0;
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint64_t mtp_steps = 0;
    uint64_t lookup_drafted = 0;
    uint64_t lookup_accepted = 0;
    uint64_t lookup_steps = 0;
    uint64_t elastic_borrows = 0;
    uint64_t elastic_returns = 0;

    void reset() {
        total_expert_lookups = vram_expert_hits = peer_expert_hits = cpu_expert_misses = lru_promotions = 0;
        mtp_drafted = mtp_accepted = mtp_steps = 0;
        lookup_drafted = lookup_accepted = lookup_steps = 0;
        elastic_borrows = elastic_returns = 0;
    }
};

struct NcPlacementSummary {
    int num_gpus = 1;
    std::vector<int> gpu_ids;
    std::vector<int> block_start;      // per GPU
    std::vector<int> block_end;        // per GPU (exclusive)
    std::vector<double> dense_gib;     // per GPU
    std::vector<double> kv_state_gib;  // per GPU
    std::vector<double> expert_vram_gib;
    std::vector<int> vram_slots_per_moe;
    double expert_ram_gib = 0.0;
    int total_vram_experts = 0;
    int total_moe_experts = 0;
    int peer_device = -1;
    double peer_expert_vram_gib = 0.0;
    int peer_slots_per_moe = 0;
    int total_peer_experts = 0;
    bool peer_direct_signal = false;
    bool mtp_loaded = false;
    bool eprof_loaded = false;
};


struct NcImage;   // nc_mmproj.hpp
// Encoder rows for the image tokens at absolute positions [pos, pos + n): n rows of the model's dim, BF16.
struct NcImageRows {
    int pos = 0, n = 0;
    const uint16_t* rows = nullptr;
};

// Tracks exact token IDs physically resident in trunk DSA KV caches and MTP KV cache so
// prefix checkpoints are provably invalidated whenever physical KV slots are overwritten.
struct NcPrefixKvTracker {
    std::vector<int> kv_tokens;
    std::vector<int> mtp_kv_tokens;

    void clear() {
        kv_tokens.clear();
        mtp_kv_tokens.clear();
    }

    template <typename CheckpointVec>
    void on_trunk_write(int write_pos, const int* token_ids, int T, CheckpointVec& checkpoints) {
        if (T <= 0 || write_pos < 0) return;
        const size_t w0 = (size_t)write_pos;
        const size_t w1 = w0 + (size_t)T;
        const size_t old_sz = kv_tokens.size();

        bool diverged = false;
        if (w0 > old_sz) {
            kv_tokens.resize(w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, kv_tokens.size());
        for (size_t i = w0; i < overlap_end; ++i) {
            const int new_tok = token_ids ? token_ids[i - w0] : -1;
            if (new_tok < 0 || kv_tokens[i] != new_tok) {
                diverged = true;
                break;
            }
        }

        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
                if (c.pos <= write_pos) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, (size_t)c.pos);
                for (size_t i = w0; i < chk_end; ++i) {
                    const int new_tok = token_ids ? token_ids[i - w0] : -1;
                    if (new_tok < 0 || i >= c.tokens.size() || c.tokens[i] != new_tok) return true;
                }
                return false;
            }),
            checkpoints.end());

        if (diverged || kv_tokens.size() < w1) {
            kv_tokens.resize(w1, -1);
        }
        for (int j = 0; j < T; ++j) {
            kv_tokens[w0 + (size_t)j] = token_ids ? token_ids[j] : -1;
        }
    }

    template <typename CheckpointVec>
    void on_mtp_write(int mtp_write_pos, const int* tok_ids, int T, bool is_speculative_draft,
                      CheckpointVec& checkpoints) {
        if (T <= 0 || mtp_write_pos < 0) return;
        const size_t w0 = (size_t)mtp_write_pos;
        const size_t w1 = w0 + (size_t)T;
        const size_t old_sz = mtp_kv_tokens.size();

        auto encode_tag = [&](int raw_tok) -> int {
            if (raw_tok < 0) return -1;
            return is_speculative_draft ? -(raw_tok + 2) : raw_tok;
        };

        bool diverged = false;
        if (w0 > old_sz) {
            mtp_kv_tokens.resize(w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, mtp_kv_tokens.size());
        for (size_t i = w0; i < overlap_end; ++i) {
            const int tag = encode_tag(tok_ids ? tok_ids[i - w0] : -1);
            if (tag == -1 || mtp_kv_tokens[i] != tag) {
                diverged = true;
                break;
            }
        }

        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
                if (c.mtp_pos <= mtp_write_pos) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, (size_t)c.mtp_pos);
                for (size_t i = w0; i < chk_end; ++i) {
                    const int tag = encode_tag(tok_ids ? tok_ids[i - w0] : -1);
                    if (tag == -1 || i >= c.mtp_tokens.size() || c.mtp_tokens[i] != tag) return true;
                }
                return false;
            }),
            checkpoints.end());

        if (diverged || mtp_kv_tokens.size() < w1) {
            mtp_kv_tokens.resize(w1, -1);
        }
        for (int j = 0; j < T; ++j) {
            mtp_kv_tokens[w0 + (size_t)j] = encode_tag(tok_ids ? tok_ids[j] : -1);
        }
    }

    template <typename Checkpoint>
    bool checkpoint_valid(const Checkpoint& cp, bool mtp_loaded) const {
        if (cp.pos <= 0 || (int)cp.tokens.size() != cp.pos) return false;
        if ((int)kv_tokens.size() < cp.pos) return false;
        for (int i = 0; i < cp.pos; ++i) {
            if (cp.tokens[(size_t)i] < 0 || kv_tokens[(size_t)i] != cp.tokens[(size_t)i]) return false;
        }
        if (mtp_loaded) {
            if (cp.mtp_pos < 0 || (int)cp.mtp_tokens.size() != cp.mtp_pos) return false;
            if ((int)mtp_kv_tokens.size() < cp.mtp_pos) return false;
            if (!std::equal(cp.mtp_tokens.begin(), cp.mtp_tokens.end(), mtp_kv_tokens.begin())) return false;
        }
        return true;
    }

    template <typename CheckpointVec>
    int find_best_checkpoint_idx(const int* token_ids, int max_match, bool mtp_loaded,
                                 const CheckpointVec& checkpoints) const {
        int best_idx = -1;
        int best_pos = 0;
        for (size_t idx = 0; idx < checkpoints.size(); ++idx) {
            const auto& cp = checkpoints[idx];
            if (cp.pos <= best_pos || cp.pos > max_match) continue;
            if (!checkpoint_valid(cp, mtp_loaded)) continue;
            bool match = true;
            for (int i = 0; i < cp.pos; ++i) {
                if (cp.tokens[(size_t)i] != token_ids[i]) { match = false; break; }
            }
            if (match) {
                best_idx = (int)idx;
                best_pos = cp.pos;
            }
        }
        return best_idx;
    }
};

// Host <-> GPU link of one CUDA device: a pinned 64 MiB H2D copy (median of 3) and a 4 KiB D2H round trip (median
// of 21, host clock, what a per-layer routing read pays). Used by --peer-auto (nc_main.cpp). Leaves `dev` current.
struct NcHostLink {
    bool ok = false;
    double h2d_gbs = 0.0;
    double d2h_small_us = 0.0;
    size_t total_mem = 0;
    int sm_version = 0;
};
NcHostLink nc_probe_host_link(int dev);

// --peer-auto: the peer's link is clearly better when its H2D bandwidth is >= 1.4x the primary's and its small-copy
// latency is at most 10% higher. Two links of a pair rarely differ by less than a PCIe generation or width.
inline bool nc_peer_link_better(const NcHostLink& primary, const NcHostLink& peer) {
    if (!primary.ok || !peer.ok) return false;
    if (!(primary.h2d_gbs > 0.0) || !(peer.h2d_gbs > 0.0) ||
        !(primary.d2h_small_us > 0.0) || !(peer.d2h_small_us > 0.0)) return false;   // also rejects NaN
    return peer.h2d_gbs >= 1.4 * primary.h2d_gbs && peer.d2h_small_us <= 1.1 * primary.d2h_small_us;
}

// --peer-auto swaps the two cards only when either could hold the primary's share: same SM and total VRAM within 5%.
inline bool nc_peer_swap_safe(const NcHostLink& primary, const NcHostLink& peer) {
    if (primary.sm_version != peer.sm_version || primary.total_mem == 0 || peer.total_mem == 0) return false;
    const double a = (double)primary.total_mem, b = (double)peer.total_mem;
    return std::fabs(a - b) <= 0.05 * std::max(a, b);
}

// Longest draft (MTP depth or --lookup proposal) one verify pass can check: the verify runs [last, drafts...] as ONE
// forward of `drafts + 1` tokens, and must stay one chunk, since each chunk would restart the GDP history at slot 0
// and the lm_head reads the verify rows from a max_chunk-row buffer. 0 means plain decode.
inline int nc_max_verify_drafts(int requested, int max_chunk) {
    return std::max(0, std::min(requested, max_chunk - 1));
}

class NcEngine {
public:
    NcEngine();
    ~NcEngine();

    NcEngine(const NcEngine&) = delete;
    NcEngine& operator=(const NcEngine&) = delete;

    bool load(const NcEngineOpts& opts, std::string& err);
    void unload();

    // Reset sequence state (KV caches, indexer K caches, GDP conv+ssm states, pos=0)
    void reset_state();

    // Snapshot current KV+GDP state at cur_pos() into the prefix checkpoint ring (up to 4). With --ckpt-dir also a
    // save point on disk; `ckpt_kind` says why (nc_ckpt.hpp NodeKind: 0 a message starts, 1 prompt end, 3 answer end).
    bool save_prefix_checkpoint(int ckpt_kind = 1);

    // --ckpt-dir: a save point of slot `slot` (selected or not) when it has grown by --ckpt-chunk tokens since its
    // last one. No-op when off.
    void ckpt_tick(int slot);
    // --ckpt-dir: a save point on disk at cur_pos() (no prefix checkpoint ring entry). No-op when off.
    void ckpt_mark(int ckpt_kind);
    // A reply pauses: the same save point, but made only if the slot is given to another conversation, emptied by a move, or
    // the engine ends. While the reply goes on in its slot nothing is copied or written. STRATA_CKPT_LATER=0: made at once.
    void ckpt_mark_later(int ckpt_kind);
    void ckpt_save_all();     // whatever any slot has that is not saved yet: the engine is about to end
    bool ckpt_idle() const;   // every save point made so far is in its file
    bool ckpt_on() const;
    int ckpt_messages() const { return opts_.ckpt_messages; }
    int ckpt_min_piece() const { return opts_.ckpt_min_piece; }
    int ckpt_shared_min() const { return opts_.ckpt_shared_min; }
    // One JSON object with the saver's counters (for /health); "null" when off.
    std::string ckpt_stats_json() const;

    // Reuse the longest matching KV+GDP prefix for `token_ids[0..prompt_len)` (always leaving >= 1
    // token to evaluate for logits). Restores GDP state from a checkpoint if needed, or resets to 0.
    // Returns the number of reused prefix tokens P in [0, max(0, prompt_len - 1)].
    // `who`: whose conversation it is; its save points and what it leaves in the slot are that one's.
    int reuse_prefix(const int* token_ids, int prompt_len, std::string& err, const NcKeepId& who = {});
    // The conversation was deleted: nothing that only it had stays, on disk (durably), in the slots' rows, or in RAM. None of
    // its requests may be running. In a turn of its own, like all else. False: something may still be there; call it again.
    bool forget(const NcKeepId& who, std::string& err);
    // How many of the last call's reused tokens were loaded from disk; the others were still in the slot.
    int reused_from_disk() const { return reused_from_disk_; }

    // Process a batch of tokens (prefill chunk or single decode token).
    // Returns host pointer to FP32 logits for the LAST token in the batch (size vocab_size) if need_logits=true,
    // or runs fast GPU argmax and returns greedy token ID in out_greedy_id.
    bool forward_tokens(const int* token_ids, int T,
                        bool need_full_logits,
                        std::vector<float>* out_last_logits,
                        int* out_greedy_id,
                        std::string& err);

    // Scores over the whole vocabulary for rows [first, first + rows) of the last pass (at most 6 rows); for --score.
    bool logits_rows(int first, int rows, float* out, std::string& err);

    // GPU-side sampling path (eliminates 1 MiB/token D2H logits copy when temp > 0).
    bool forward_and_sample(const int* token_ids, int T,
                            float temp, float top_p, float min_p, int top_k,
                            uint64_t rng_seed, int* out_id, std::string& err);

    // One writing step of n conversations (2 to NC_MAX_SHARED, slots[0] is the selected one) in a single pass, at most
    // NC_SHARED_ROWS tokens with the guesses. step_pair is this with two.
    bool step_shared(int n, const int slots[], const int last[], const NcSamplingParams sp[], const uint64_t seed[], const bool draft[],
                     std::vector<int> out[], std::string& err);
    // One writing step of the selected conversation and of slot_b in a single pass: the large matrix steps and the experts
    // are shared, each conversation keeps its own recurrent state and KV cache. With --lookup and draft[i], guesses from
    // the conversation's own earlier text are checked in the same pass. out[i] = the next tokens (at least one).
    bool step_pair(int slot_b, const int last[2], const NcSamplingParams sp[2], const uint64_t seed[2], const bool draft[2],
                   std::vector<int> out[2], std::string& err);

    // Process a batch of pre-projected BF16 embeddings (T * config().dim uint16_t elements, e.g. from
    // an external vision projector) without touching the token embedding table.
    bool forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                 bool need_full_logits,
                                 std::vector<float>* out_last_logits,
                                 int* out_greedy_id,
                                 std::string& err);

    bool has_mmproj() const;
    // Images in a prompt (nc_mmproj.hpp): inspect reads the header and the identity, prepare decodes and resizes (CPU,
    // outside the turn), encode_image runs the encoder on the GPU in the prompt buffers of the selected conversation's
    // engine. set_image_rows gives the selected conversation the rows of its image tokens for the passes that follow.
    bool image_inspect(NcImage& img, std::string& err) const;
    bool image_prepare(NcImage& img, std::string& err) const;
    bool encode_image(const NcImage& img, std::vector<uint16_t>& out, std::string& err);
    // The same beside the engine's work, outside any turn: the encoder's own stream and VRAM (refused, "not enough free
    // VRAM", when less than STRATA_MMPROJ_SIDE_KEEP_MB, default 256, would stay free). Thread-safe.
    bool encode_image_side(const NcImage& img, std::vector<uint16_t>& out, std::string& err) const;
    void set_image_rows(std::vector<NcImageRows> rows);
    // false (and err) when an image token of ids (positions first_pos...) has no rows.
    bool image_rows_cover(const int* ids, int n, int first_pos, std::string& err) const;
    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err) const;
    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err) const;

    // Optional MTP draft + target verification step (when load_mtp=true).
    // Given the last accepted token id and the trunk's final normalized hidden state (saved internally),
    // drafts up to `depth` tokens, verifies them in one trunk batch, rolls back state for rejected tokens,
    // and appends all accepted tokens (plus bonus token) to `out_tokens`.
    bool step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err);

    // Same draft + verify step for temperature > 0: each draft is accepted with its probability under the target
    // distribution `sp` and the first rejected one is resampled (nc_sampling.hpp), so out_tokens is distributed exactly
    // as plain sampling with the same parameters. Draws from `rng`.
    bool step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                         std::vector<int>& out_tokens, std::string& err);

    // --slots N: every conversation has its own KV + GDP state, checkpoints, position and stats. select_slot puts one in
    // place (pointer swaps, no copies); all other methods work on the selected one. Not thread-safe: see nc_slots.hpp.
    int  slots() const { return opts_.slots; }
    int  active_slot() const { return active_slot_; }
    void select_slot(int i);
    // Tokens of this prompt that slot i could reuse; *held = tokens its KV cache holds.
    int  slot_match(int i, const int* token_ids, int prompt_len, int* held) const;
    // Moves the conversation of slot `from` (not selected) into the selected one, which must have room for it: a copy of its
    // KV rows and states on the GPU, byte for byte. `from` is empty afterwards. false: nothing was moved, and the selected
    // slot is empty.
    bool move_slot_here(int from, std::string& err);
    // other_work(tokens this prompt still has to read): 0 = keep going, 1 = a conversation with less left to read waits,
    // 2 = one is writing. chunk_gap runs between two chunks of a prompt when that is not 0; it may run other slots but must select this one again.
    void set_turn_hooks(std::function<int(int)> other_work, std::function<void()> chunk_gap) {
        other_work_ = std::move(other_work);
        chunk_gap_ = std::move(chunk_gap);
    }

    // Asked between two chunks of a prompt: true ends it there with an error ("stopped"). other_work must not be 0 then.
    void set_stop_hook(std::function<bool()> stop) { stop_ = std::move(stop); }

    const NcConfig& config() const { return cfg_; }
    const NcPlacementSummary& placement() const { return placement_; }
    const NcStats& stats() const { return stats_; }
    void reset_stats() { stats_.reset(); }
    int cur_pos() const { return cur_pos_; }
    int max_ctx() const { return opts_.max_ctx; }              // of the largest slot
    int slot_ctx(int i) const { return opts_.ctx_of(i); }
    size_t kv_token_bytes() const { return kv_token_bytes_; }  // of VRAM for each token a slot has room for
    size_t state_bytes() const { return state_bytes_; }        // the recurrent state of one conversation
    int max_chunk() const { return opts_.max_chunk; }
    // Test only (STRATA_TAPLOG): from position `from` on, writes the DFlash2 taps of every token the selected slot reads.
    // fa: version A, BF16 [5][dim] per token (normed input of blocks 1, 11, 20, 30, then the final normed output).
    // fb: version B, BF16 [5][dim] per token (streams after blocks 0, 10, 19, 29, 39 mixed with the final readout weights, no norm).
    // nullptr turns it off. Graph replays are skipped while it is on. Returns false if the log that ends here had a failed copy or write.
    bool set_tap_log(std::FILE* fa, std::FILE* fb, int from);

private:
    bool step_plain(int last_token, const NcSamplingParams* sp, std::mt19937_64* rng, int* out, std::string& err);
    bool step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                       std::vector<int>& out_tokens, std::string& err);
    bool forward_input_impl(const int* token_ids, const uint16_t* emb_bf16, int T,
                            bool need_full_logits,
                            std::vector<float>* out_last_logits,
                            int* out_greedy_id,
                            std::string& err);

    bool sample_row(int row, const NcSamplingParams& sp, uint64_t seed, int* out_id, std::string& err);
    bool ckpt_open(std::string& err);
    void ckpt_point(int slot, int kind, bool wait_buffer = false);
    void ckpt_flush(int slot);   // saves the slot's paused reply if that is still to be done
    void ckpt_wait(int slot);
    int reuse_prefix_impl(const int* token_ids, int prompt_len, std::string& err);
    // Overwrites the slot's rows behind its conversation (all: the conversation, too), and forgets what else it has of others.
    bool wipe_slot(int slot, bool all);
    // Loads the deepest saved prefix of the prompt into the selected slot when it is at least `min_gain` tokens past
    // `have`. Returns the restored position, 0 when nothing was loaded, -1 when the slot's state is now unusable.
    int ckpt_restore(const int* ids, int max_match, int have, std::string& err);

    struct Impl;
    std::unique_ptr<Impl> impl_;
    NcConfig cfg_;
    size_t kv_token_bytes_ = 0, state_bytes_ = 0;
    NcEngineOpts opts_;
    NcPlacementSummary placement_;
    NcStats stats_;
    int cur_pos_ = 0;
    int reused_from_disk_ = 0;
    std::vector<int> active_tokens_;
    int active_slot_ = 0;
    std::function<int(int)> other_work_;
    std::function<void()> chunk_gap_;
    std::function<bool()> stop_;
};


// Find the deepest turn boundary (EOS or [/INST]) strictly between `reused` and `prompt_len - 1`
// so multi-turn chats reuse the KV+GDP prefix when trailing tokens follow [/INST] (e.g. [THINK][/THINK]
// for reasoning_effort=none) or when history omits previous [THINK]...[/THINK] blocks.
inline int nc_prefix_split_pos(const int* ids, int prompt_len, int reused, int id_eos, int id_inst_end) {
    if (!ids || prompt_len < 3) return 0;
    for (int i = prompt_len - 2; i > reused; --i) {
        const int tok = ids[i];
        if (tok == id_inst_end || tok == id_eos) return i + 1;
    }
    return 0;
}

// How many of a prompt's tokens are new in this turn: what stands after the last assistant message (it ends with EOS), or
// in a new chat after the system prompt and tools (from the first [INST] on). It doesn't depend on what is cached.
inline int nc_new_tokens(const int* ids, int prompt_len, int id_eos, int id_inst) {
    for (int i = prompt_len - 1; i >= 0; --i)
        if (ids[i] == id_eos) return prompt_len - i - 1;
    for (int i = 0; i < prompt_len; ++i)
        if (ids[i] == id_inst) return prompt_len - i;
    return prompt_len;
}

// Assign top VRAM + Peer VRAM expert slots from a priority-ordered expert list `ordered`.
// When `interleave_peer` is true (expert-profile hot-sorted order on 2-GPU Peer-Direct),
// alternate 1:1 between GPU 0 and Peer GPU 1 while both have free slots, then fill remaining
// slots on whichever GPU has more capacity. This balances parallel MoE prefill compute ~50/50
// across both GPUs while keeping hottest experts at low slot indices (coldest at tail for
// --elastic VMM shrinking).
inline void nc_assign_vram_peer_slots(const std::vector<int>& ordered,
                                      int vram_slots,
                                      int peer_vram_slots,
                                      bool interleave_peer,
                                      std::vector<int>& expert_to_slot,
                                      std::vector<int>& slot_to_expert,
                                      std::vector<uint64_t>& slot_last_use,
                                      std::vector<int>& peer_expert_to_slot,
                                      std::vector<int>& peer_slot_to_expert,
                                      std::vector<bool>& in_vram,
                                      std::vector<bool>& in_peer) {
    if (interleave_peer && vram_slots > 0 && peer_vram_slots > 0) {
        int gs = 0, ps = 0;
        const int tot = vram_slots + peer_vram_slots;
        for (int idx = 0; idx < tot; ++idx) {
            const int e = ordered[(size_t)idx];
            const bool to_gpu0 = (ps >= peer_vram_slots) || (gs < vram_slots && (idx & 1) == 0);
            if (to_gpu0) {
                in_vram[(size_t)e] = true;
                expert_to_slot[(size_t)e] = gs;
                slot_to_expert[(size_t)gs] = e;
                slot_last_use[(size_t)gs] = 1;
                gs++;
            } else {
                in_peer[(size_t)e] = true;
                peer_expert_to_slot[(size_t)e] = ps;
                peer_slot_to_expert[(size_t)ps] = e;
                ps++;
            }
        }
    } else {
        for (int s = 0; s < vram_slots; ++s) {
            const int e = ordered[(size_t)s];
            in_vram[(size_t)e] = true;
            expert_to_slot[(size_t)e] = s;
            slot_to_expert[(size_t)s] = e;
            slot_last_use[(size_t)s] = 1;
        }
        for (int s = 0; s < peer_vram_slots; ++s) {
            const int e = ordered[(size_t)(vram_slots + s)];
            in_peer[(size_t)e] = true;
            peer_expert_to_slot[(size_t)e] = s;
            peer_slot_to_expert[(size_t)s] = e;
        }
    }
}

// Decode a `--serve` `image=` path value (`%20` -> space, `%25` -> `%`, single-pass inverse of encode_path).
inline std::string nc_decode_serve_path(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            if (in[i + 1] == '2' && in[i + 2] == '0') {
                out.push_back(' ');
                i += 2;
                continue;
            }
            if (in[i + 1] == '2' && in[i + 2] == '5') {
                out.push_back('%');
                i += 2;
                continue;
            }
        }
        out.push_back(in[i]);
    }
    return out;
}

}  // namespace strata::nemochonk
