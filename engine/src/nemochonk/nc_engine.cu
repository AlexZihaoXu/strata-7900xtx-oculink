// engine/src/nemochonk/nc_engine.cu - Native Strata 1x/2x GPU Layer-Split + Shortcut MoE Overlap Engine
// Supports Mistral 5 NemoChonk-Nano-95B AND NemoChonk-Flash-422B (BF16 + FP8-E4M3 block-32 dense,
// MXFP4 + Strata S4_K/S3_K/S2_K routed experts, GDP, DSA MQA, Wide Residual, MTP).
#include "nc_engine.hpp"
#include "nc_elastic.hpp"
#include "nc_requant.hpp"
#include "nc_mmproj.hpp"
#include "nc_ckpt.hpp"
#include "nc_slot_pick.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/spec/suffix_drafter.hpp"

#if defined(__linux__)
#include <sys/mman.h>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <csignal>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace strata::nemochonk {

// Tensor-core (nvcuda::wmma) kernels exist only for NVIDIA sm_80+. HIP reports gfx906 as "sm_90" (major 9), so a plain
// sm_version >= 80 check would select kernels that are compiled out (empty bodies) on HIP: always false there.
static inline bool nc_tc_ok(int sm) {
#if defined(STRATA_USE_HIP)
    (void)sm; return false;
#else
    return sm >= 80;
#endif
}


// Grouped MXFP4 expert kernels: NVIDIA tensor cores, or the RDNA3 version in nc_hip_tc.inc.
static inline bool nc_expert_tc_ok(int sm) {
#if defined(STRATA_USE_HIP)
    static const bool off = [] { const char* e = std::getenv("STRATA_HIP_TC"); return e && *e == '0'; }();
    return !off && sm >= 110 && sm < 120;
#else
    return nc_tc_ok(sm);
#endif
}

static int nc_env_int(const char* name, int dflt) {
    const char* e = std::getenv(name);
    return (e && *e) ? std::atoi(e) : dflt;
}

// STRATA_NC_PROF=1: host time per stage. =2: waits for the GPU after each stage, so times are per stage but nothing overlaps.
// =3: time stamps in the GPU's own queue, so GPU time per stage (idle time included) without changing the schedule.
struct NcProf {
    struct Mark { const char* first; cudaEvent_t second; int layer, chunk; };
    std::deque<Mark> marks;  // first = stage that ends here, nullptr = start of a chunk
    struct Trace { int n = 0; double plan = 0, cpu = 0, pred = 0, idle = 0, groups = 0, cold = 0; };
    std::vector<Trace> by_layer = std::vector<Trace>(64);
    std::vector<double> idle_chunk;
    int layer = 0, chunk = -1;
    std::vector<cudaEvent_t> spare;
    bool need_start = false;
    void add(const char* name, double d) {
        for (auto& a : acc[ph]) if (a.first == name) { a.second += d; return; }
        acc[ph].push_back({name, d});
    }
    void drain(bool all) {
        while (marks.size() > 1) {
            if (all) cudaEventSynchronize(marks[1].second);
            else if (cudaEventQuery(marks[1].second) != cudaSuccess) return;
            float ms = 0.0f;
            if (marks[1].first && cudaEventElapsedTime(&ms, marks[0].second, marks[1].second) == cudaSuccess) {
                add(marks[1].first, 1e-3 * ms);
                if (!std::strcmp(marks[1].first, "idle: CPU experts")) {
                    by_layer[(size_t)marks[1].layer & 63].idle += ms;
                    if ((int)idle_chunk.size() <= marks[1].chunk) idle_chunk.resize((size_t)marks[1].chunk + 1, 0.0);
                    idle_chunk[(size_t)marks[1].chunk] += ms;
                }
            }
            spare.push_back(marks[0].second);
            marks.pop_front();
        }
    }
    bool gpu_marks() const { return (mode == 3 && ph == 0) || (mode == 4 && ph == 1); }  // GPU clock: 3 while reading, 4 while writing
    void mark(const char* name, cudaStream_t s) {
        if (!gpu_marks()) return;
        cudaEvent_t e;
        if (spare.empty()) cudaEventCreate(&e); else { e = spare.back(); spare.pop_back(); }
        cudaEventRecord(e, s);
        marks.push_back({need_start ? nullptr : name, e, layer, std::max(chunk, 0)});
        need_start = false;
        if (marks.size() > 512) drain(false);
    }
    int mode = nc_env_int("STRATA_NC_PROF", 0);
    int ph = 0;  // 0 = prompt chunks, 1 = single tokens
    std::chrono::steady_clock::time_point last;
    std::vector<std::pair<const char*, double>> acc[2];
    long toks[2] = {0, 0};
    void begin(int T) { if (mode) { ph = T >= 32 ? 0 : 1; toks[ph] += T; last = std::chrono::steady_clock::now(); need_start = gpu_marks(); if (ph == 0) ++chunk; } }
    void lap(const char* name, cudaStream_t s) {
        if (!mode) return;
        if (gpu_marks()) { mark(name, s); return; }
        if (mode == 2) cudaStreamSynchronize(s);
        const auto now = std::chrono::steady_clock::now();
        const double d = std::chrono::duration<double>(now - last).count();
        last = now;
        for (auto& a : acc[ph]) if (a.first == name) { a.second += d; return; }
        acc[ph].push_back({name, d});
    }
    void report() {
        if (mode == 4 && !marks.empty()) { ph = 1; drain(true); spare.push_back(marks[0].second); marks.clear(); }
        if (mode == 3 && !marks.empty()) { ph = 0; drain(true); spare.push_back(marks[0].second); marks.clear();
            std::fprintf(stderr, "[prof] layer: GPU idle for CPU | CPU time | CPU estimate | host planning (ms per chunk) | CPU groups | experts over the link\n");
            for (size_t i = 0; i < by_layer.size(); ++i) {
                const Trace& t = by_layer[i];
                if (t.n) std::fprintf(stderr, "[prof] layer %2zu: %6.1f | %6.1f | %6.1f | %5.1f | %5.0f | %4.0f\n", i, t.idle / t.n, t.cpu / t.n, t.pred / t.n, t.plan / t.n, t.groups / t.n, t.cold / t.n);
            }
            std::fprintf(stderr, "[prof] GPU idle for CPU by chunk (ms):");
            for (double d : idle_chunk) std::fprintf(stderr, " %.0f", d);
            std::fprintf(stderr, "\n");
            by_layer.assign(64, {}); idle_chunk.clear(); chunk = -1;
        }
        for (int p = 0; mode && p < 2; ++p) {
            if (!toks[p]) continue;
            double tot = 0;
            for (auto& a : acc[p]) tot += a.second;
            std::fprintf(stderr, "[prof] mode %d, %s: %ld tokens, %.3f s\n", mode, p ? "decode" : "prefill", toks[p], tot);
            for (auto& a : acc[p]) std::fprintf(stderr, "[prof]   %-22s %8.3f s  %5.1f%%  %8.3f ms/1k tok\n", a.first, a.second, 100 * a.second / tot, 1e6 * a.second / toks[p]);
            acc[p].clear(); toks[p] = 0;
        }
    }
};
static NcProf g_prof;

// Parallel memcpy into pinned staging, for host experts the driver could not pin.
static void nc_par_memcpy(const std::vector<std::array<size_t, 3>>& jobs) {  // {dst, src, bytes}
    const int n = std::min<int>(4, (int)jobs.size());
    auto run = [&](int t) { for (size_t i = t; i < jobs.size(); i += n) std::memcpy((void*)jobs[i][0], (const void*)jobs[i][1], jobs[i][2]); };
    std::vector<std::thread> th;
    for (int t = 1; t < n; ++t) th.emplace_back(run, t);
    if (n > 0) run(0);
    for (auto& x : th) x.join();
}

#define NC_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            err = std::string("CUDA error at ") + __FILE__ + ":" +              \
                  std::to_string(__LINE__) + ": " + cudaGetErrorString(_e);     \
            return false;                                                       \
        }                                                                       \
    } while (0)

static inline uint16_t host_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float host_e4m3fn_roundtrip(float x) {
    if (x == 0.0f) return 0.0f;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = u & 0x80000000u;
    float ax = (x < 0.0f) ? -x : x;
    if (ax >= 448.0f) {
        return sign ? -448.0f : 448.0f;
    }
    uint32_t au = u & 0x7FFFFFFFu;
    int exp_unbiased = (int)(au >> 23) - 127;
    if (exp_unbiased < -6) {
        float r = std::nearbyintf(ax * 512.0f) * (1.0f / 512.0f);
        return sign ? -r : r;
    }
    uint32_t lsb = (au >> 20) & 1u;
    au += 0x7FFFFu + lsb;
    au &= ~0xFFFFFu;
    uint32_t out_u = sign | au;
    float r = 0.0f;
    std::memcpy(&r, &out_u, sizeof(r));
    if (r > 448.0f) r = 448.0f;
    if (r < -448.0f) r = -448.0f;
    return r;
}

struct ExpertBytes {
    size_t w1_packed = 0; // 16-byte aligned slot stride for w1
    size_t w1_scale  = 0; // MXFP4 w1 scales (0 for K-quant)
    size_t w2_packed = 0; // 16-byte aligned slot stride for w2
    size_t w2_scale  = 0; // MXFP4 w2 scales (0 for K-quant)
    size_t raw_w1    = 0; // exact unpadded file bytes for w1
    size_t raw_w2    = 0; // exact unpadded file bytes for w2
    size_t total() const { return w1_packed + w1_scale + w2_packed + w2_scale; }
};

struct WideConnWeights {
    float* d_read_logit = nullptr;
    float* d_write_logit = nullptr;
    float* d_ret_logit = nullptr;
};

struct GdpWeights {
    int fused_in_mode = 0;     // 6 = [q,k,v,g,d,b], 5 = [q,k,g,d,b] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo_gate, w_decay, w_beta, wo;
    __nv_bfloat16* q_conv1d = nullptr;
    __nv_bfloat16* k_conv1d = nullptr;
    __nv_bfloat16* v_conv1d = nullptr;
    float*         A_log = nullptr;
    float*         dt_bias = nullptr;
    __nv_bfloat16* o_norm = nullptr;
};

struct DsaWeights {
    int fused_in_mode = 0;     // 5 = [q,k,v,ik,iw], 4 = [q,k,ik,iw] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo;
    __nv_bfloat16* idx_q_norm_w = nullptr;
    __nv_bfloat16* idx_q_norm_b = nullptr;
    NcLinearWeight idx_wq_b, idx_wk, idx_w_proj;
    __nv_bfloat16* idx_k_norm_w = nullptr;
    __nv_bfloat16* idx_k_norm_b = nullptr;
};

struct DenseFfnWeights {
    NcLinearWeight w1, w2;
};

struct HostExpertSlice {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    size_t w1_off = 0, s1_off = 0, w2_off = 0, s2_off = 0;
    size_t nbytes = 0;
    uint8_t* base = nullptr;   // the offsets count from here instead of the layer's arena (a place given out by STRATA_ADAPT_ASYNC)
    bool base_pinned = false;  // that place is pinned
};

// Host memory in 2 MB pages (STRATA_HUGE_PAGES=1; off by default: shorter pauses, but no faster overall and slower on short prompts). Linux moves 4 KB pages around to defragment RAM; when the GPU has them
// mapped, the AMD driver stops all GPU queues for up to a second to map them again. 2 MB pages stay put, and need fewer address lookups.
static bool nc_huge_pages() {
    static const bool on = [] { const char* e = std::getenv("STRATA_HUGE_PAGES"); return e && std::atoi(e) != 0; }();
    return on;
}
static constexpr size_t NC_HUGE = 2u << 20;
struct NcHostFree { void operator()(uint8_t* p) const { std::free(p); } };
static uint8_t* nc_alloc_arena(size_t n) {
    const size_t r = (n + NC_HUGE - 1) / NC_HUGE * NC_HUGE;
    void* p = nc_huge_pages() ? std::aligned_alloc(NC_HUGE, r) : std::malloc(n);
    if (!p) throw std::bad_alloc();
#if defined(__linux__)
    if (nc_huge_pages()) (void)madvise(p, r, MADV_HUGEPAGE);
#endif
    return (uint8_t*)p;
}
template <class P>
static cudaError_t nc_malloc_host(P** p, size_t n) {
    const bool big = nc_huge_pages() && n >= (256u << 10);
    if (big) n = (n + NC_HUGE - 1) / NC_HUGE * NC_HUGE;
    const cudaError_t e = cudaMallocHost((void**)p, n);
#if defined(__linux__)
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif
    if (e == cudaSuccess && big) {  // best effort: whole 2 MB pieces inside the buffer
        const uintptr_t b = ((uintptr_t)*p + NC_HUGE - 1) / NC_HUGE * NC_HUGE, t = ((uintptr_t)*p + n) / NC_HUGE * NC_HUGE;
        if (t > b) { (void)madvise((void*)b, t - b, MADV_HUGEPAGE); (void)madvise((void*)b, t - b, MADV_COLLAPSE); }
    }
#endif
    return e;
}
static void nc_print_huge_pages() {
#if defined(__linux__)
    std::ifstream f("/proc/self/smaps_rollup");
    std::string l; double rss = 0, huge = 0;
    while (std::getline(f, l)) {
        if (l.rfind("Anonymous:", 0) == 0) rss = std::atof(l.c_str() + 10);
        if (l.rfind("AnonHugePages:", 0) == 0) huge = std::atof(l.c_str() + 14);
    }
    std::fprintf(stderr, "[nc]   Host memory: %.2f GiB, of which %.2f GiB in 2 MB pages\n", rss / 1048576.0, huge / 1048576.0);
#endif
}


struct MoeLayerWeights {
    float*         d_shortcut_read_logit = nullptr;
    __nv_bfloat16* shortcut_pre_norm = nullptr;
    NcLinearWeight gate;
    float*         router_biases = nullptr;
    NcLinearWeight down_proj, up_proj;
    __nv_bfloat16* latent_norm = nullptr;
    NcLinearWeight shared_w1, shared_w2;

    // Per-layer expert geometry & format (MXFP4, K-quant Q4_K/Q6_K/Q5_K/Q3_K/Q8_0, or Strata S_K!)
    ExpertBytes eb;
    bool is_kquant = false;
    NcQuantType w1_qtype = NcQuantType::MXFP4_OCP;
    NcQuantType w2_qtype = NcQuantType::MXFP4_OCP;
    std::string gguf_up_exps;
    std::string gguf_down_exps;
    const NcGgufDir* gguf_src = nullptr;

    // Variable-size contiguous host RAM arena holding experts (MXFP4, K-quant, or S4_K/S3_K/S2_K)
    std::unique_ptr<uint8_t[], NcHostFree> host_arena;
    size_t host_arena_bytes = 0;
    bool w2_cols = false;       // experts in RAM keep w2 by column (the CPU skips zero columns)
    bool v_cols = false;        // and in VRAM too: writing skips them as well, reading turns them back to rows in d_w2_rows
    bool arena_pinned = false;  // registered with the driver: the GPU copies straight from it
    std::string ckpt_prefix;
    std::vector<HostExpertSlice> slices; // size 512
    bool pinned_mxfp4_no_host = false;

    // GPU VRAM resident pool for MXFP4 or K-quant experts (each slot = m.eb.total() bytes)
    uint8_t* d_expert_pool = nullptr;
    int vram_slots = 0;

    // Asymmetric Peer GPU VRAM resident pool (when --peer-device >= 0; permanently pinned, no host RAM copy)
    uint8_t* d_peer_expert_pool = nullptr;
    int peer_vram_slots = 0;
    std::vector<int> peer_expert_to_slot;
    std::vector<int> peer_slot_to_expert;

    std::vector<int> expert_to_slot;
    std::vector<int> slot_to_expert;
    std::vector<const uint8_t*> lent;  // STRATA_LEND: a copy of this expert in reading buffers lent out while writing (else nullptr)
    std::vector<uint64_t> slot_last_use;
    std::vector<uint32_t> expert_hits;
    std::vector<uint64_t> profile_hits;
    std::vector<float> heat;           // recent use per expert, and the number of tokens it covers (adaptive placement)
    double heat_T = 0.0;
    std::vector<uint32_t> cold_prev;   // tokens per expert in the last prompt chunk, and that chunk's size
    int cold_prev_T = 0;
    uint64_t cold_prev_call = 0;       // the forward call that counted cold_prev
    std::vector<int> posted;           // experts already being copied ahead for this layer's next chunk
    bool posted_valid = false;
    double cpu_budget_us = 0.0;        // CPU share that goes with `posted`
    cudaEvent_t mix_ev[2] = {};        // GPU timestamps around this block's mixer, and the time per token they gave
    int mix_T = 0;                     // > 0: a measurement is pending
    double mix_us = 0.0;
    uint64_t lru_clock = 0;
    uint64_t heat_rows = 0;

    // Async g.copy_stream LRU promotion state (zero g.stream stall; batches up to 6 hot experts/prefill chunk!)
    static constexpr int MAX_PROMO_BATCH = 6;
    bool promo_in_flight = false;
    int  promo_count = 0;
    int  promo_cands[MAX_PROMO_BATCH] = {};
    int  promo_slots[MAX_PROMO_BATCH] = {};
    cudaEvent_t promo_ev = nullptr;

    const uint8_t* host_base(int e) const { const uint8_t* b = slices[(size_t)e].base; return b ? b : host_arena.get(); }
    bool host_pinned(int e) const { const HostExpertSlice& s = slices[(size_t)e]; return s.base ? s.base_pinned : arena_pinned; }
    bool host_moved(int e) const { return slices[(size_t)e].base != nullptr; }
    const uint8_t* host_w1_p(int e) const { return host_base(e) + slices[(size_t)e].w1_off; }
    const uint8_t* host_w1_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_base(e) + slices[(size_t)e].s1_off) : nullptr; }
    const uint8_t* host_w2_p(int e) const { return host_base(e) + slices[(size_t)e].w2_off; }
    const uint8_t* host_w2_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_base(e) + slices[(size_t)e].s2_off) : nullptr; }

    uint8_t* gpu_slot_base(int slot, const ExpertBytes& eb) const { return d_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* gpu_w1_p(int slot, const ExpertBytes& eb) const { return gpu_slot_base(slot, eb); }
    const uint8_t* gpu_w1_s(int slot, const ExpertBytes& eb) const { return gpu_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* gpu_w2_p(int slot, const ExpertBytes& eb) const { return gpu_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* gpu_w2_s(int slot, const ExpertBytes& eb) const { return gpu_w2_p(slot, eb) + eb.w2_packed; }

    uint8_t* peer_slot_base(int slot, const ExpertBytes& eb) const { return d_peer_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* peer_w1_p(int slot, const ExpertBytes& eb) const { return peer_slot_base(slot, eb); }
    const uint8_t* peer_w1_s(int slot, const ExpertBytes& eb) const { return peer_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* peer_w2_p(int slot, const ExpertBytes& eb) const { return peer_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* peer_w2_s(int slot, const ExpertBytes& eb) const { return peer_w2_p(slot, eb) + eb.w2_packed; }
};

struct BlockWeights {
    int gpu_slot = 0;
    BlockSpec spec;

    __nv_bfloat16* attn_norm = nullptr;
    WideConnWeights attn_conn;
    GdpWeights gdp;
    DsaWeights dsa;

    __nv_bfloat16* ffn_norm = nullptr;
    WideConnWeights ffn_conn;
    DenseFfnWeights dense;
    MoeLayerWeights moe;
};

struct GdpState {
    __nv_bfloat16* q_conv = nullptr;
    __nv_bfloat16* k_conv = nullptr;
    __nv_bfloat16* v_conv = nullptr;
    float* ssm = nullptr;
    // Optional on-device history for zero-replay MTP verify rollback [4, ...]
    __nv_bfloat16* q_conv_hist = nullptr;
    __nv_bfloat16* k_conv_hist = nullptr;
    __nv_bfloat16* v_conv_hist = nullptr;
    float* ssm_hist = nullptr;
};

struct DsaCache {
    NcKvType kv_type = NcKvType::BF16;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    __nv_bfloat16* idx_k_cache = nullptr;
    NcVmmRange k_vmm;
    NcVmmRange v_vmm;
    NcVmmRange idx_vmm;
};

struct MtpWeights {
    bool loaded = false;
    int gpu_slot = 0;
    __nv_bfloat16* norm_e = nullptr;
    __nv_bfloat16* norm_h = nullptr;
    NcLinearWeight linear;
    __nv_bfloat16* attn_norm = nullptr;
    DsaWeights dsa;
    __nv_bfloat16* ffn_norm = nullptr;
    MoeLayerWeights moe;
    __nv_bfloat16* final_norm = nullptr;
    DsaCache cache;
    int pos = 0;
};

struct alignas(16) GpuTaskPacket {
    static constexpr int MAX_K = 16;
    const uint8_t* w1_ptrs[MAX_K];
    const uint8_t* s1_ptrs[MAX_K];
    const uint8_t* w2_ptrs[MAX_K];
    const uint8_t* s2_ptrs[MAX_K];
    int32_t        tok_idx[MAX_K];
    float          weights[MAX_K];
};

struct alignas(16) GpuGroupPacket {
    static constexpr int MAX_TASKS = 64;
    GpuExpertGroup groups[MAX_TASKS];
    int32_t        tok_idx[MAX_TASKS];
    float          weights[MAX_TASKS];
};

struct GpuCtx {
    static constexpr int PROMO_RING    = 8;
    static constexpr int SINGLE_D2H_MAX_T = 6;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    static constexpr int CPU_OUT_RING  = 4;
    static constexpr int IDX_TILE      = 64;   // rows of indexer scores that fit at full context
    int dev_id = 0;
    int sm_version = 80;
    bool has_bf16_tc = true;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cublasHandle_t cublas = nullptr;
    std::vector<void*> allocs;

    // Reusable scratch for FP8/K-quant prefill dequant (sm_80+) OR Turing sm_75 FP16 TC prefill fallback
    __nv_bfloat16* d_fp8_deq = nullptr;
    size_t         fp8_deq_elems = 0;
    void*          d_gdp_wy = nullptr;       // Exact FP32 WY chunked GDP prefill scratch (aliased to d_fp8_deq when large enough)
    size_t         gdp_wy_bytes = 0;
    uint8_t*       d_act_q8 = nullptr;       // decode Q8_1 activation image scratch (M<=4 DP4A)
    uint8_t*       d_moe_lat_q8 = nullptr;   // MoE latent Q8_1 activation scratch
    uint8_t*       d_moe_glat_q8 = nullptr;  // MoE grouped latent Q8_1 scratch (prefill)
    uint8_t*       d_moe_inter_q8 = nullptr; // MoE intermediate Q8_1 scratch
    size_t max_fp8_elems = 0;
    size_t max_deq_elems = 0;
    size_t max_linear_elems = 0;
    size_t max_linear_io = 0;
    size_t max_float_io = 0;  // largest N + K of the F32 / F16 weights: only these convert inputs and outputs in the scratch area

    // Pinned host staging ring for truly non-blocking PCIe H2D LRU promotions on copy_stream
    uint8_t*    h_promo_ring[PROMO_RING] = {};
    cudaEvent_t promo_ring_ev[PROMO_RING] = {};
    int         promo_ring_cur = 0;

    // Ping-pong PCIe staging buffers for GPU prefill of cold host-RAM experts (sm_80+, auto-gated by H2D BW)
    static constexpr int COLD_STAGE_BUFS = 14;  // copy-ahead ring, then buffers for experts found missing at dispatch
    static constexpr int PUMP_BUFS = 11;
    int             late_cur = 0;
    cudaStream_t    d2h_stream = nullptr;   // router results to the host while the mixer already runs
    cudaEvent_t     ev_router_gpu = nullptr;
    cudaStream_t    late_stream = nullptr;
    int             cold_stage_slots = 0;
    int             cold_stage_cur = 0;
    int             cold_stage_min_t = 512;
    double          cold_copy_us = 0.0; // measured time to copy one expert to this GPU
    size_t          moe_task_cap = 0;   // > 0: d_moe_inter holds this many tasks, bigger launches are split
    size_t          cold_min_tok = 1;   // experts with fewer tokens in the chunk stay on the CPU
    uint8_t*        h_cold_stage[COLD_STAGE_BUFS] = {};
    uint8_t*        d_cold_stage[COLD_STAGE_BUFS] = {};
    uint8_t*        d_w2_rows = nullptr;        // w2 of one batch of copied experts (with v_cols also of experts in VRAM), back in row order
    float*          d_parts = nullptr;          // part sums of the experts in VRAM, GpuGroupPacket::MAX_TASKS x latent x PARTS
    static constexpr int PARTS = 16;
    GpuExpertGroup* h_cold_groups[COLD_STAGE_BUFS] = {};
    GpuExpertGroup* d_cold_groups[COLD_STAGE_BUFS] = {};
    int32_t*        h_cold_tok[COLD_STAGE_BUFS] = {};
    int32_t*        d_cold_tok[COLD_STAGE_BUFS] = {};
    float*          h_cold_wt[COLD_STAGE_BUFS] = {};
    float*          d_cold_wt[COLD_STAGE_BUFS] = {};
    cudaEvent_t     ev_cold_copy[COLD_STAGE_BUFS] = {};
    cudaEvent_t     ev_cold_compute[COLD_STAGE_BUFS] = {};

    float* d_streams = nullptr;
    __nv_bfloat16* d_emb_in = nullptr;
    __nv_bfloat16* d_normed = nullptr;
    __nv_bfloat16* d_shortcut = nullptr;
    __nv_bfloat16* d_mixer_out = nullptr;
    __nv_bfloat16* d_ffn_in = nullptr;
    __nv_bfloat16* d_ffn_out = nullptr;
    __nv_bfloat16* d_shared_out = nullptr;
    __nv_bfloat16* d_routed_out = nullptr;

    __nv_bfloat16* d_gdp_fused = nullptr;
    __nv_bfloat16* d_gdp_q = nullptr;
    __nv_bfloat16* d_gdp_k = nullptr;
    __nv_bfloat16* d_gdp_v = nullptr;
    __nv_bfloat16* d_gdp_q_c = nullptr;
    __nv_bfloat16* d_gdp_k_c = nullptr;
    __nv_bfloat16* d_gdp_v_c = nullptr;
    __nv_bfloat16* d_gdp_gate = nullptr;
    __nv_bfloat16* d_gdp_decay = nullptr;
    __nv_bfloat16* d_gdp_beta = nullptr;
    __nv_bfloat16* d_gdp_o = nullptr;
    __nv_bfloat16* d_gdp_onorm = nullptr;

    __nv_bfloat16* d_dsa_fused = nullptr;
    __nv_bfloat16* d_dsa_q = nullptr;
    __nv_bfloat16* d_dsa_k = nullptr;
    __nv_bfloat16* d_dsa_v = nullptr;
    __nv_bfloat16* d_dsa_o = nullptr;
    __nv_bfloat16* d_idx_qin = nullptr;
    __nv_bfloat16* d_idx_q = nullptr;
    __nv_bfloat16* d_idx_k = nullptr;
    __nv_bfloat16* d_idx_kn = nullptr;
    __nv_bfloat16* d_idx_w = nullptr;
    float*         d_idx_scores = nullptr;
    size_t         idx_score_elems = 0;
    uint32_t*      d_idx_topk_scratch = nullptr;
    int32_t*       d_idx_topk = nullptr;
    float*         d_attn_split_o = nullptr;
    float*         d_attn_split_ml = nullptr;

    __nv_bfloat16* d_dense_inter = nullptr;
    __nv_bfloat16* d_shared_inter = nullptr;
    float*         d_router_logits = nullptr;
    int32_t*       d_topk_ids = nullptr;
    float*         d_topk_wts = nullptr;
    __nv_bfloat16* d_latent_in = nullptr;
    float*         d_latent_in_f32 = nullptr;
    float*         d_latent_accum = nullptr;
    float*         d_latent_cpu_in = nullptr;
    __nv_bfloat16* d_latent_normed = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;

    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t*        d_task_tok = nullptr;
    float*          d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;

    int32_t* h_topk_ids = nullptr;
    float*   h_topk_wts = nullptr;
    float*   h_latent_in = nullptr;
    float*   h_latent_cpu = nullptr;
    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float*   h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;

    // Event-pipelined MoE dispatch (zero GPU-idle stream syncs + single D2H router & H2D task/group packet rings!)
    uint8_t*        d_router_d2h = nullptr;
    uint8_t*        h_router_d2h = nullptr;
    GpuTaskPacket*  d_task_pkt = nullptr;
    GpuTaskPacket*  h_task_pkt = nullptr;
    int             task_pkt_cur = 0;
    GpuGroupPacket* d_group_pkt = nullptr;
    GpuGroupPacket* h_group_pkt = nullptr;
    int             group_pkt_cur = 0;
    cudaEvent_t     ev_router = nullptr;

    // --cuda-graph: one executable graph per (block, T, GDP-history, q8) decode / verify segment; keys whose capture
    // failed run eagerly from then on.
    std::unordered_map<uint64_t, cudaGraphExec_t> seg_graphs;
    std::unordered_set<uint64_t> seg_graph_bad;
    // MTP verify rollback descriptors of this GPU's GDP blocks (built on the first rollback)
    std::array<NcRollbackDesc*, 8> d_rb_desc{};   // one list per conversation (--slots)
    int    n_rb_desc = 0;
    size_t rb_max_bytes = 0;
    cudaEvent_t     ev_h2d_groups = nullptr;
    bool            h2d_groups_pending = false;
    float*         h_latent_cpu_ring[CPU_OUT_RING] = {};
    cudaEvent_t    cpu_ring_ev[CPU_OUT_RING] = {};
    bool           cpu_ring_busy[CPU_OUT_RING] = {};
    int            cpu_ring_cur = 0;

    float*         d_readout_logit = nullptr;
    __nv_bfloat16* d_final_norm_w = nullptr;
    NcLinearWeight output_w;
    __nv_bfloat16* d_final_h = nullptr;
    __nv_bfloat16* d_saved_last_h = nullptr;
    __nv_bfloat16* d_mtp_concat = nullptr;
    __nv_bfloat16* d_mtp_x = nullptr;
    __nv_bfloat16* d_mtp_res = nullptr;
    float*         d_logits = nullptr;
    int32_t*       d_argmax_id = nullptr;
    float*         d_argmax_val = nullptr;
    int32_t*       d_cand_cnt = nullptr;
    float*         d_cand_val = nullptr;
    int32_t*       d_cand_id = nullptr;

    // Elastic VRAM (--elastic): per-GPU VMM expert pool & DSA KV tracking
    NcVmmRange elastic_exp_vmm;
    std::vector<MoeLayerWeights*> elastic_moes;
    std::vector<size_t> elastic_moe_off;
    std::vector<int> elastic_moe_max_slots;
    std::vector<DsaCache*> elastic_dsas;
    int kv_mapped_tokens = 0;
    std::unordered_map<int, std::pair<size_t, int>> alloc_by_line;  // bytes and count per source line, shown with STRATA_VRAM_LOG=1

    template <typename T>
    T* dev_alloc(size_t count, std::string& err, int line = __builtin_LINE()) {
        alloc_by_line[line].first += count * sizeof(T);
        ++alloc_by_line[line].second;
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all() {
        cudaSetDevice(dev_id);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (stream) cudaStreamSynchronize(stream);
        for (int i = 0; i < PROMO_RING; ++i) {
            if (promo_ring_ev[i]) { cudaEventDestroy(promo_ring_ev[i]); promo_ring_ev[i] = nullptr; }
            if (h_promo_ring[i])  { cudaFreeHost(h_promo_ring[i]); h_promo_ring[i] = nullptr; }
        }
        for (int i = 0; i < COLD_STAGE_BUFS; ++i) {
            if (ev_cold_copy[i])    { cudaEventDestroy(ev_cold_copy[i]); ev_cold_copy[i] = nullptr; }
            if (ev_cold_compute[i]) { cudaEventDestroy(ev_cold_compute[i]); ev_cold_compute[i] = nullptr; }
            if (h_cold_stage[i])    { cudaFreeHost(h_cold_stage[i]); h_cold_stage[i] = nullptr; }
            if (h_cold_groups[i])   { cudaFreeHost(h_cold_groups[i]); h_cold_groups[i] = nullptr; }
            if (h_cold_tok[i])      { cudaFreeHost(h_cold_tok[i]); h_cold_tok[i] = nullptr; }
            if (h_cold_wt[i])       { cudaFreeHost(h_cold_wt[i]); h_cold_wt[i] = nullptr; }
            d_cold_stage[i] = nullptr; d_cold_groups[i] = nullptr;
            d_cold_tok[i] = nullptr; d_cold_wt[i] = nullptr;
        }
        cold_stage_slots = 0;
        d_w2_rows = nullptr;
        d_parts = nullptr;
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        elastic_exp_vmm.release();
        elastic_moes.clear();
        elastic_moe_off.clear();
        elastic_moe_max_slots.clear();
        elastic_dsas.clear();
        kv_mapped_tokens = 0;
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        free_host(h_topk_ids); free_host(h_topk_wts);
        free_host(h_latent_in); free_host(h_latent_cpu);
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups);
        free_host(h_task_pkt);
        free_host(h_group_pkt);
        free_host(h_router_d2h);
        for (int i = 0; i < CPU_OUT_RING; ++i) {
            if (cpu_ring_ev[i]) { cudaEventDestroy(cpu_ring_ev[i]); cpu_ring_ev[i] = nullptr; }
            if (h_latent_cpu_ring[i]) { cudaFreeHost(h_latent_cpu_ring[i]); h_latent_cpu_ring[i] = nullptr; }
            cpu_ring_busy[i] = false;
        }
        for (auto& kv : seg_graphs) if (kv.second) cudaGraphExecDestroy(kv.second);
        seg_graphs.clear();
        seg_graph_bad.clear();
        for (auto& d : d_rb_desc) if (d) { cudaFree(d); d = nullptr; }
        n_rb_desc = 0;
        rb_max_bytes = 0;
        if (ev_router) { cudaEventDestroy(ev_router); ev_router = nullptr; }
        if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
        h2d_groups_pending = false;
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        if (d2h_stream) { cudaStreamSynchronize(d2h_stream); cudaStreamDestroy(d2h_stream); d2h_stream = nullptr; }
        if (ev_router_gpu) { cudaEventDestroy(ev_router_gpu); ev_router_gpu = nullptr; }
        if (late_stream) { cudaStreamSynchronize(late_stream); cudaStreamDestroy(late_stream); late_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

struct PeerCtx {
    static constexpr int RING = 4;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    int dev_id = -1;
    int sm_version = 80;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaEvent_t done_ev = nullptr;
    cudaEvent_t ev_h2d_groups = nullptr;
    bool h2d_groups_pending = false;
    std::vector<void*> allocs;

    __nv_bfloat16* d_latent_in = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;
    float* d_latent_accum = nullptr;
    uint8_t* d_moe_lat_q8 = nullptr;
    uint8_t* d_moe_glat_q8 = nullptr;
    uint8_t* d_moe_inter_q8 = nullptr;
    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t* d_task_tok = nullptr;
    float* d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;
    GpuTaskPacket* d_task_pkt = nullptr;
    GpuGroupPacket* d_group_pkt = nullptr;
    int* d_blocks_finished = nullptr;

    // Pinned staging rings for race-free pipelined peer dispatch
    __nv_bfloat16* h_latent_in_ring[RING] = {};
    cudaEvent_t    in_h2d_ev[RING] = {};
    bool           in_ring_busy[RING] = {};
    int            in_ring_cur = 0;

    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float* h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;
    GpuTaskPacket* h_task_pkt = nullptr;
    int task_pkt_cur = 0;
    GpuGroupPacket* h_group_pkt = nullptr;
    int group_pkt_cur = 0;

    // Portable mapped host memory rings for zero-P2P direct hardware signaling
    float* h_latent_out_ring[RING] = {};
    float* d_latent_out_peer[RING] = {};
    float* d_latent_out_main[RING] = {};
    cudaEvent_t main_read_ev[RING] = {};
    bool out_ring_busy[RING] = {};
    int out_ring_cur = 0;

    volatile uint32_t* h_done_flag = nullptr;
    uint32_t* d_done_flag_peer = nullptr;
    uint32_t* d_done_flag_main = nullptr;
    uint32_t seq = 0;

    bool active() const { return dev_id >= 0; }

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("Peer cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all(int main_dev_id = 0) {
        if (dev_id >= 0) {
            cudaSetDevice(dev_id);
            if (stream) cudaStreamSynchronize(stream);
            for (int i = 0; i < RING; ++i) {
                if (in_h2d_ev[i]) { cudaEventDestroy(in_h2d_ev[i]); in_h2d_ev[i] = nullptr; }
                in_ring_busy[i] = false;
            }
            if (done_ev) { cudaEventDestroy(done_ev); done_ev = nullptr; }
            if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
            h2d_groups_pending = false;
            for (void* p : allocs) cudaFree(p);
            allocs.clear();
            if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        }
        cudaSetDevice(main_dev_id);
        for (int i = 0; i < RING; ++i) {
            if (main_read_ev[i]) { cudaEventDestroy(main_read_ev[i]); main_read_ev[i] = nullptr; }
            out_ring_busy[i] = false;
        }
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost((void*)p); p = nullptr; } };
        for (int i = 0; i < RING; ++i) {
            free_host(h_latent_in_ring[i]);
            free_host(h_latent_out_ring[i]);
            d_latent_out_peer[i] = nullptr;
            d_latent_out_main[i] = nullptr;
        }
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups); free_host(h_task_pkt); free_host(h_group_pkt);
        free_host(h_done_flag);
        d_done_flag_peer = nullptr;
        d_done_flag_main = nullptr;
        seq = 0;
        dev_id = -1;
    }
};

// Copies host experts to the GPU staging ring on its own thread, so the link stays busy while the GPU computes.
// Jobs are filled and consumed strictly in the order they were posted, one buffer per `slots` experts.
struct ColdPump {
    struct Job { const MoeLayerWeights* m; std::vector<int> ex; };
    GpuCtx* g = nullptr;
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Job> q;
    static constexpr int N = GpuCtx::PUMP_BUFS;
    bool filled[N] = {};
    int buf_n[N] = {};  // experts per buffer, 0 once the copy is known to be done
    int queued = 0;     // experts posted but not yet given to the link
    bool stop = false;
    int prod = 0, cons = 0;
    std::atomic<double> s_idle{0}, s_full{0}, s_memcpy{0}, s_gib{0};  // profile: no job, ring full, RAM copy, data sent

    bool on() const { return g != nullptr; }
    void start(GpuCtx& gpu) { g = &gpu; stop = false; prod = cons = 0; th = std::thread([this] { loop(); }); }
    void shutdown() {
        if (!on()) return;
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        cv.notify_all();
        if (th.joinable()) th.join();
        g = nullptr;
    }
    void post(const MoeLayerWeights& m, std::vector<int> ex) {
        if (ex.empty()) return;
        { std::lock_guard<std::mutex> lk(mu); queued += (int)ex.size(); q.push_back({&m, std::move(ex)}); }
        cv.notify_all();
    }
    int backlog() {  // experts the link still has to send
        std::lock_guard<std::mutex> lk(mu);
        int n = queued;
        for (int i = 0; i < N; ++i) {
            if (buf_n[i] > 0 && cudaEventQuery(g->ev_cold_copy[i]) == cudaSuccess) buf_n[i] = 0;
            n += buf_n[i];
        }
        return n;
    }
    int take() {  // main thread: next filled buffer
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return filled[cons]; });
        return cons;
    }
    void release() {  // main thread: after recording ev_cold_compute for the taken buffer
        { std::lock_guard<std::mutex> lk(mu); filled[cons] = false; cons = (cons + 1) % N; }
        cv.notify_all();
    }
    void loop() {
        cudaSetDevice(g->dev_id);
        while (true) {
            Job j;
            {
                const auto t0 = std::chrono::steady_clock::now();
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || !q.empty(); });
                s_idle = s_idle + std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (stop) return;
                j = std::move(q.front());
                q.pop_front();
            }
            const size_t eb = j.m->eb.total();
            for (size_t base = 0; base < j.ex.size(); base += (size_t)g->cold_stage_slots) {
                const int buf = prod;
                prod = (prod + 1) % N;
                const auto t1 = std::chrono::steady_clock::now();
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return stop || !filled[buf]; });
                    if (stop) return;
                }
                cudaEventSynchronize(g->ev_cold_compute[buf]);
                const auto t2 = std::chrono::steady_clock::now();
                s_full = s_full + std::chrono::duration<double>(t2 - t1).count();
                const size_t n = std::min(j.ex.size() - base, (size_t)g->cold_stage_slots);
                size_t i = 0;
                while (i < n) {  // neighbours in host memory go as one copy (only within the layer's own arena)
                    const int e0 = j.ex[base + i];
                    const uint8_t* src = j.m->host_w1_p(e0);
                    size_t k = 1;
                    while (!j.m->host_moved(e0) && i + k < n && !j.m->host_moved(j.ex[base + i + k]) && j.m->host_w1_p(j.ex[base + i + k]) == src + k * eb) ++k;
                    if (j.m->host_pinned(e0)) {
                        cudaMemcpyAsync(g->d_cold_stage[buf] + i * eb, src, k * eb, cudaMemcpyHostToDevice, g->copy_stream);
                    } else {
                        std::memcpy(g->h_cold_stage[buf] + i * eb, src, k * eb);
                        cudaMemcpyAsync(g->d_cold_stage[buf] + i * eb, g->h_cold_stage[buf] + i * eb, k * eb, cudaMemcpyHostToDevice, g->copy_stream);
                    }
                    i += k;
                }
                cudaEventRecord(g->ev_cold_copy[buf], g->copy_stream);
                if (!j.m->arena_pinned) s_memcpy = s_memcpy + std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();
                s_gib = s_gib + (double)(n * eb) / (1ULL << 30);
                { std::lock_guard<std::mutex> lk(mu); filled[buf] = true; buf_n[buf] = (int)n; queued -= (int)n; }
                cv.notify_all();
            }
        }
    }
};

// Length of the next piece of a prompt. Even pieces avoid a short last one, whose experts serve few tokens each and leave the GPU waiting.
// Cuts stay at multiples of 1,024 tokens, so the recurrence blocks line up as before.
static int nc_next_chunk(int rest, int max_chunk) {
    static const bool even = nc_env_int("STRATA_EVEN_CHUNKS", 0) != 0;
    if (!even || rest <= max_chunk || max_chunk < 2048) return std::min(rest, max_chunk);
    const int n = (rest + max_chunk - 1) / max_chunk, c = (rest + n - 1) / n;
    return std::min((c + 1023) / 1024 * 1024, max_chunk);
}

static ckpt::Geometry nc_ckpt_geometry(const NcConfig& cfg, NcKvType kv) {
    ckpt::Geometry g;
    const uint32_t row = (uint32_t)nc_kv_row_bytes(cfg.head_dim, kv);
    g.dsa_layers = cfg.num_dsa_layers;
    g.kv_parts = {row, row, (uint32_t)cfg.dsa_head_dim * 2u};
    g.gdp_layers = cfg.num_gdp_layers;
    g.gdp_parts = {(uint32_t)cfg.gdp_q_dim() * 3u * 2u, (uint32_t)cfg.gdp_k_dim() * 3u * 2u, (uint32_t)cfg.gdp_v_dim() * 3u * 2u,
                   (uint32_t)((size_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * sizeof(float))};
    g.last_h_bytes = (uint32_t)cfg.dim * 2u;
    return g;
}

struct NcBlockWeightsRef { bool gdp; int idx; };

// STRATA_CKPT_VERIFY=1 (test only): hashes of a slot's recurrent state (Geometry::state_offset order, with the last
// hidden row) and of its KV rows [0, pos) (per layer and part), read from VRAM. Logged at every save point and after
// every load, so a test can check that a load puts back exactly the bytes that were live when they were saved.
static void nc_ckpt_verify_log(const char* what, int slot, const ckpt::Geometry& geo, const std::vector<NcBlockWeightsRef>& blocks,
                               const std::vector<GdpState>& gdp, const std::vector<DsaCache>& dsa, const void* last_h,
                               const int* toks, int pos, cudaStream_t st,
                               const ckpt::Store* store = nullptr, ckpt::Id128 node = {}, int k = 0) {
    cudaStreamSynchronize(st);
    // After a load, rows [0, k) were already in the slot (computed there, maybe in another pass): those rows are
    // taken from the files instead, so the hash compares exactly what was saved with what the load put back.
    std::vector<std::vector<uint8_t>> below((size_t)geo.dsa_layers * geo.kv_parts.size());
    if (store && k > 0) {
        for (int l = 0; l < geo.dsa_layers; ++l)
            for (size_t p = 0; p < geo.kv_parts.size(); ++p) below[(size_t)l * geo.kv_parts.size() + p].resize((size_t)k * geo.kv_parts[p]);
        std::string e;
        ckpt::load_kv_rows(*store, geo, node, 0, [&](int l, int p, int64_t r0, int64_t n, const void* src, std::string&) {
            const uint64_t row = geo.kv_parts[(size_t)p];
            const int64_t n2 = std::min<int64_t>(n, (int64_t)k - r0);
            if (n2 > 0) std::memcpy(below[(size_t)l * geo.kv_parts.size() + (size_t)p].data() + (uint64_t)r0 * row, src, (size_t)((uint64_t)n2 * row));
            return true;
        }, e);
        if (!e.empty()) std::fprintf(stderr, "[ckpt] verify: cannot read the rows below %d: %s\n", k, e.c_str());
    }
    // Of a load, what all of its rows are in the files: the slot must hold exactly that. And a hash of each 64 rows, to say
    // where a load differs from the slot as it was at the save: rows that were computed twice, in passes of another size,
    // differ in their last bits, and the files keep the first ones.
    constexpr int BLOCK = 64;
    std::vector<core::SessionHasher> each((size_t)(pos + BLOCK - 1) / BLOCK, core::SessionHasher(3));
    static std::map<std::string, std::vector<uint64_t>> at_save;
    core::SessionHasher hf(2);
    if (store) {
        std::vector<std::vector<uint8_t>> all((size_t)geo.dsa_layers * geo.kv_parts.size());
        for (int l = 0; l < geo.dsa_layers; ++l)
            for (size_t p = 0; p < geo.kv_parts.size(); ++p) all[(size_t)l * geo.kv_parts.size() + p].resize((size_t)pos * geo.kv_parts[p]);
        std::string e;
        ckpt::load_kv_rows(*store, geo, node, 0, [&](int l, int p, int64_t r0, int64_t n, const void* src, std::string&) {
            const uint64_t row = geo.kv_parts[(size_t)p];
            const int64_t n2 = std::min<int64_t>(n, (int64_t)pos - r0);
            if (n2 > 0) std::memcpy(all[(size_t)l * geo.kv_parts.size() + (size_t)p].data() + (uint64_t)r0 * row, src, (size_t)((uint64_t)n2 * row));
            return true;
        }, e);
        for (const auto& a : all) hf.update(a.data(), a.size());
    }
    std::vector<uint8_t> buf;
    core::SessionHasher hs(1), hk(2);
    for (const auto& b : blocks) {
        if (!b.gdp) continue;
        const auto& gs = gdp[(size_t)b.idx];
        const void* src[4] = {gs.q_conv, gs.k_conv, gs.v_conv, gs.ssm};
        for (int p = 0; p < 4; ++p) {
            buf.resize(geo.gdp_parts[(size_t)p]);
            cudaMemcpy(buf.data(), src[p], buf.size(), cudaMemcpyDeviceToHost);
            hs.update(buf.data(), buf.size());
        }
    }
    buf.resize(geo.last_h_bytes);
    cudaMemcpy(buf.data(), last_h, buf.size(), cudaMemcpyDeviceToHost);
    hs.update(buf.data(), buf.size());
    for (size_t l = 0; l < dsa.size(); ++l) {
        const auto& dc = dsa[l];
        const uint8_t* src[3] = {static_cast<const uint8_t*>(dc.k_cache), static_cast<const uint8_t*>(dc.v_cache),
                                 reinterpret_cast<const uint8_t*>(dc.idx_k_cache)};
        for (int p = 0; p < 3; ++p) {
            const size_t row = geo.kv_parts[(size_t)p];
            const int kk = store ? std::min(k, pos) : 0;
            buf.resize((size_t)pos * row);
            if (kk > 0) std::memcpy(buf.data(), below[l * 3 + (size_t)p].data(), (size_t)kk * row);
            cudaMemcpy(buf.data() + (size_t)kk * row, src[p] + (size_t)kk * row, (size_t)(pos - kk) * row, cudaMemcpyDeviceToHost);
            hk.update(buf.data(), buf.size());
            for (size_t c = 0; c < each.size(); ++c) each[c].update(buf.data() + c * BLOCK * row, std::min((size_t)BLOCK, (size_t)pos - c * BLOCK) * row);
        }
    }
    const ckpt::Id128 pre = ckpt::prefix_hash(reinterpret_cast<const int32_t*>(toks), (size_t)pos);
    std::fprintf(stderr, "[ckpt] verify %s slot=%d pos=%d prefix=%s state=%016llx kv=%016llx\n", what, slot, pos, pre.hex().c_str(),
                 (unsigned long long)hs.digest(), (unsigned long long)hk.digest());
    std::vector<uint64_t> h;
    for (auto& x : each) h.push_back(x.digest());
    if (!std::strcmp(what, "save")) at_save[pre.hex()] = std::move(h);
    if (store) {
        const auto was = at_save.find(pre.hex());
        int first = -1, last = -1, n = 0;
        if (was != at_save.end())
            for (size_t c = 0; c < h.size(); ++c) if (h[c] != was->second[c]) { if (first < 0) first = (int)c * BLOCK; last = std::min(pos, ((int)c + 1) * BLOCK); ++n; }
        std::fprintf(stderr, "[ckpt] verify files slot=%d pos=%d prefix=%s files=%s differ_from_save=%s first=%d last=%d blocks=%d of %zu\n", slot, pos, pre.hex().c_str(),
                     hf.digest() == hk.digest() ? "same" : "OTHER", was == at_save.end() ? "unknown" : n ? "yes" : "no", first, last, n, h.size());
    }
}

// --ckpt-dir: on-disk checkpoints (nc_ckpt.hpp). A save point copies the recurrent state into a VRAM snapshot on the
// compute stream (0.04 ms), then to a pinned host buffer on its own stream; the writer thread reads the KV rows and
// writes the files. Restores load the deepest saved prefix of a prompt into the selected slot.
struct NcCkptCtx {
    ckpt::Geometry geo;
    ckpt::Identity id;
    ckpt::Store store;
    std::unique_ptr<ckpt::Saver> saver;    // declared after the store: stops first
    int dev = 0;
    int chunk = 2048;
    std::vector<uint8_t*> snap;            // per slot, device, Geometry::state_bytes
    std::vector<cudaEvent_t> mark, snap_done;   // per slot
    std::vector<uint8_t*> host;            // pinned, state_bytes each
    std::vector<cudaEvent_t> host_ev;
    uint8_t* stage = nullptr;              // pinned, writer thread: KV rows on their way to the file
    size_t stage_bytes = 0;
    cudaStream_t snap_stream = nullptr, io_stream = nullptr;
    // fast loads (STRATA_CKPT_FAST_LOAD, default on): pinned 4 MiB buffers the reader threads fill, an event per
    // buffer for the copies out of it, and a stream for those copies
    std::vector<uint8_t*> load_bufs;
    std::vector<cudaEvent_t> load_ev;
    cudaStream_t load_stream = nullptr;
    int load_threads = 4;
    std::vector<int> last_save;            // per slot: position of the last save point
    std::vector<NcUnsaved> unsaved;        // per slot: a paused reply that is saved only when its slot is given away
    bool verify = false;                   // STRATA_CKPT_VERIFY=1 (test only)
    std::vector<NcBlockWeightsRef> blocks;
    ~NcCkptCtx() {
        saver.reset();
        cudaSetDevice(dev);
        if (snap_stream) cudaStreamSynchronize(snap_stream);
        for (auto* h : host) if (h) cudaFreeHost(h);
        if (stage) cudaFreeHost(stage);
        if (load_stream) cudaStreamSynchronize(load_stream);
        for (auto* b : load_bufs) if (b) cudaFreeHost(b);
        for (auto e : load_ev) if (e) cudaEventDestroy(e);
        if (load_stream) cudaStreamDestroy(load_stream);
        for (auto e : mark) if (e) cudaEventDestroy(e);
        for (auto e : snap_done) if (e) cudaEventDestroy(e);
        for (auto e : host_ev) if (e) cudaEventDestroy(e);
        if (snap_stream) cudaStreamDestroy(snap_stream);
        if (io_stream) cudaStreamDestroy(io_stream);
    }
};

// Conversations that share one writing pass: rows [at[i], at[i + 1]) of the pass belong to conversation i, which has its own
// recurrent state (S = GdpState) or cache (S = DsaCache, with its position in `pos`).
template <class S>
struct NcSharedRows {
    int n = 0;
    S* of[NC_MAX_SHARED] = {};
    int pos[NC_MAX_SHARED] = {};
    int at[NC_MAX_SHARED + 1] = {};
    int rows(int i) const { return at[i + 1] - at[i]; }
};

struct NcEngine::Impl {
    ColdPump pump;
    // CPU cost model: each group of up to cpu_grp tokens reads the expert once. cpu_scale follows the measured times.
    const bool cpu_merge = nc_env_int("STRATA_CPU_MERGE", 1) != 0;  // whole experts per thread, up to 32 tokens each
    const uint32_t cpu_grp = cpu_merge ? 32 : 8;
    double cpu_exp_us = nc_env_int("STRATA_CPU_EXPERT_NS", cpu_merge ? 40000 : 65000) * 1e-3;
    double cpu_tok_us = nc_env_int("STRATA_CPU_TOKEN_NS", cpu_merge ? 14300 : 16000) * 1e-3;
    double cpu_scale = 1.3;
    double cpu_pred_us = 0.0;  // unscaled estimate for the work just handed to the CPU
    uint64_t call_seq = 0;     // forward calls so far; tells a guess from this prompt apart from one left by an earlier prompt
    double cpu_cost(uint32_t c) const { return c ? cpu_exp_us * ((c + cpu_grp - 1) / cpu_grp) + cpu_tok_us * c : 0.0; }
    void learn_cpu_cost(double measured_us) {
        if (cpu_pred_us > 2000.0 && measured_us > 0.0) cpu_scale = std::clamp(0.8 * cpu_scale + 0.2 * measured_us / cpu_pred_us, 0.3, 6.0);
        cpu_pred_us = 0.0;
    }
    // GPU time per token and MoE layer: router, shared FFN, routed experts. The mixer is measured per layer (mix_us).
    static constexpr double ROUTER_US = 1.4, SHARED_US = 1.2, EXPERTS_US = 2.6;
    static constexpr int LOOKAHEAD = 4;
    std::vector<std::pair<MoeLayerWeights*, int>> pump_next;  // coming layers with their chunk size, nearest first

    // The CPU runs while the GPU does the mixer, shared FFN and its own experts, so that much CPU time is free. The link
    // has `slack_us` before these experts are needed. Beyond either, CPU and link wait together, so both get a share.
    std::vector<int> split_cold(const GpuCtx& g, std::vector<std::pair<int, uint32_t>> cand, double free_us, double slack_us, double& cpu_budget) const {
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.second != b.second ? a.second > b.second : a.first < b.first; });
        auto cost = [&](uint32_t c) { return cpu_scale * cpu_cost(c); };
        auto budget = [&](size_t n) { return free_us + std::max(0.0, (double)n * g.cold_copy_us - slack_us); };
        double cpu = 0.0;
        for (auto& c : cand) cpu += cost(c.second);
        size_t n = 0;
        while (n < cand.size() && cpu > budget(n)) cpu -= cost(cand[n++].second);
        cpu_budget = budget(n);
        std::vector<int> out;
        for (size_t i = 0; i < n; ++i) out.push_back(cand[i].first);
        std::sort(out.begin(), out.end());
        return out;
    }
    static double cpu_free_us(const MoeLayerWeights& m, int T) {
        static const double share = nc_env_int("STRATA_CPU_FREE_PCT", 75) * 0.01;
        return share * (m.mix_us + SHARED_US + EXPERTS_US) * T;
    }

    // Start copying for layer m's next chunk of T tokens, guided by the previous chunk (everything, if there was none).
    void prefetch_cold(GpuCtx& g, MoeLayerWeights& m, int T, double need_by_us) {
        if (!pump.on() || m.posted_valid || T < 1024 || m.is_kquant || m.slices.empty() || m.slices[0].fmt != ExpertFmt::MXFP4) return;
        const int E = (int)m.expert_to_slot.size();
        // STRATA_PREFETCH_CAP_PCT (off: 0): when the guess was counted on an earlier, shorter prompt, scale it up by at
        // most this much (100: not at all). Which experts a longer prompt needs more of is not known from a short one.
        static const int cap_pct = nc_env_int("STRATA_PREFETCH_CAP_PCT", 0);
        int scale_T = T;
        if (cap_pct > 0 && m.cold_prev_T > 0 && m.cold_prev_call != call_seq && T > m.cold_prev_T)
            scale_T = (int)std::min<int64_t>(T, (int64_t)m.cold_prev_T * cap_pct / 100);
        std::vector<std::pair<int, uint32_t>> cand;
        for (int e = 0; e < E; ++e) {
            if (m.expert_to_slot[(size_t)e] >= 0) continue;
            const uint32_t c = m.cold_prev_T > 0 ? (uint32_t)((uint64_t)m.cold_prev[(size_t)e] * (uint64_t)scale_T / (uint64_t)m.cold_prev_T) : 1u << 20;
            cand.push_back({e, c});
        }
        const double ring_us = (double)(GpuCtx::PUMP_BUFS * g.cold_stage_slots) * g.cold_copy_us;
        const double slack = std::min(need_by_us - pump.backlog() * g.cold_copy_us, ring_us);
        m.posted = split_cold(g, std::move(cand), cpu_free_us(m, T), slack, m.cpu_budget_us);
        m.posted_valid = true;
        pump.post(m, m.posted);
    }
    void prefetch_ahead(GpuCtx& g, double gpu_busy_us) {  // gpu_busy_us: GPU work still queued in front of the first of them
        for (auto& [m, T] : pump_next) {
            if (T < 1024) break;
            prefetch_cold(g, *m, T, gpu_busy_us + (ROUTER_US + m->mix_us) * T);
            gpu_busy_us += (ROUTER_US + m->mix_us + SHARED_US + EXPERTS_US) * T;
        }
    }
    static void read_mix_time(MoeLayerWeights& m) {
        float ms = 0.0f;
        if (m.mix_T > 0 && cudaEventQuery(m.mix_ev[1]) == cudaSuccess) {
            if (cudaEventElapsedTime(&ms, m.mix_ev[0], m.mix_ev[1]) == cudaSuccess && ms > 0.0f) m.mix_us = 1e3 * ms / m.mix_T;
            m.mix_T = 0;
        }
    }
    SafetensorsDir st;
    NcGgufDir gguf;
    NcGgufDir mtp_gguf;
    NcMmprojEncoder mmproj;
    bool is_gguf = false;
    bool has_mtp_gguf = false;
    std::string mtp_gguf_bpref;
    ExpertBytes eb;
    size_t max_eb_total = 0;
    std::vector<GpuCtx> gpus;
    std::vector<BlockWeights> blocks;
    std::vector<GdpState> gdp_states;
    std::vector<DsaCache> dsa_caches;
    MtpWeights mtp;

    std::unique_ptr<uint8_t[]> tok_emb_raw;
    NcQuantType tok_emb_qtype = NcQuantType::BF16;
    size_t tok_emb_row_bytes = 0;
    std::vector<float> tok_emb_f32_tmp;
    uint16_t* h_emb_stage = nullptr;       // pinned
    float*    h_streams_bridge = nullptr;  // pinned
    bool p2p_ok = false;
    std::vector<bool> p2p_pair; // p2p_pair[gi] = true if GPU gi-1 <-> GPU gi supports peer access
    bool taps_dumped = false;
    // STRATA_TAPLOG (test only): DFlash2 taps, see NcEngine::set_tap_log
    std::FILE* tap_fa = nullptr; std::FILE* tap_fb = nullptr; int tap_from = 0; bool tap_bad = false;
    std::vector<uint16_t> tap_a, tap_b, tap_row; std::vector<float> tap_st; float tap_ro[3] = {0, 0, 0};
    bool record_gdp_hist = false;
    bool seg_graphs_on = false;     // --cuda-graph / STRATA_NC_CUDA_GRAPH
    bool capturing = false;         // a segment is being captured on the current GPU's stream
    bool defer_final_sync = false;  // MTP verify: forward_tokens leaves the last stream sync to the caller

    // Run `body` (work enqueued on g.stream only, no host waits) as a CUDA graph keyed by `key`: captured on first
    // use, replayed after. A capture that fails (an op that cannot be captured) marks the key and runs eagerly.
    // False only when a graph launch fails: the segment did not run and the caller must stop.
    template <class F>
    bool run_segment(GpuCtx& g, uint64_t key, F&& body, std::string& err) {
        auto it = g.seg_graphs.find(key);
        if (it == g.seg_graphs.end()) {
            if (g.seg_graph_bad.count(key)) { body(); return true; }
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            cudaError_t e = cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeThreadLocal);
            if (e == cudaSuccess) {
                capturing = true;
                body();
                capturing = false;
                e = cudaStreamEndCapture(g.stream, &graph);
            }
            if (e == cudaSuccess && graph != nullptr) e = cudaGraphInstantiateWithFlags(&exec, graph, 0);   // CUDA 11.8+
            if (graph) cudaGraphDestroy(graph);
            if (e != cudaSuccess || exec == nullptr) {
                cudaGetLastError();
                if (exec) cudaGraphExecDestroy(exec);
                g.seg_graph_bad.insert(key);
                std::fprintf(stderr, "[nc] --cuda-graph: segment %llx not capturable (%s), runs without a graph\n",
                             (unsigned long long)key, cudaGetErrorString(e));
                body();
                return true;
            }
            it = g.seg_graphs.emplace(key, exec).first;
        }
        const cudaError_t le = cudaGraphLaunch(it->second, g.stream);
        if (le != cudaSuccess) {
            err = std::string("--cuda-graph: segment launch failed: ") + cudaGetErrorString(le);
            return false;
        }
        return true;
    }
    std::vector<float> h_spec_logits;      // one verify row of logits for MTP speculative sampling
    int fp8_linear_count = 0;
    int kquant_linear_count = 0;
    nc_rq::Plan layer_bits;      // STRATA_LAYER_BITS: always-used Q8_0 layers stored with 6 or 5 bits
    int last_chunk_rows = 0;     // rows of d_final_h that belong to the last pass
    int kquant_expert_count = 0;
    int sk_expert_count = 0;
    std::string eprof_path;
    std::vector<uint64_t> eprof_counts; // [num_moe_layers * num_experts]

    static std::string resolve_eprof_path(const NcEngineOpts& opts) {
        if (opts.expert_profile == "off" || opts.expert_profile == "0" || opts.expert_profile == "none") return {};
        if (!opts.expert_profile.empty() && opts.expert_profile != "auto") return opts.expert_profile;
        std::error_code ec;
        if (std::filesystem::is_directory(opts.model_dir, ec)) {
            return (std::filesystem::path(opts.model_dir) / "nemochonk.eprof").string();
        }
        return opts.model_dir + ".eprof";
    }

    static bool read_eprof_file(const std::string& path, int n_layers, int n_exp, std::vector<uint64_t>& out) {
        if (path.empty()) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[8] = {};
        uint32_t nl = 0, ne = 0;
        f.read(magic, 8);
        f.read(reinterpret_cast<char*>(&nl), 4);
        f.read(reinterpret_cast<char*>(&ne), 4);
        if (!f || std::memcmp(magic, "NCEPROF1", 8) != 0 || (int)nl != n_layers || (int)ne != n_exp) return false;
        out.resize((size_t)n_layers * n_exp);
        f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(out.size() * sizeof(uint64_t)));
        return (bool)f;
    }

    static void write_eprof_file(const std::string& path, int n_layers, int n_exp, const std::vector<uint64_t>& data) {
        if (path.empty() || data.size() != (size_t)n_layers * n_exp) return;
        std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) return;
            const char magic[8] = {'N', 'C', 'E', 'P', 'R', 'O', 'F', '1'};
            uint32_t nl = (uint32_t)n_layers, ne = (uint32_t)n_exp;
            f.write(magic, 8);
            f.write(reinterpret_cast<const char*>(&nl), 4);
            f.write(reinterpret_cast<const char*>(&ne), 4);
            f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)(data.size() * sizeof(uint64_t)));
            if (!f) return;
        }
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        if (ec) std::filesystem::remove(tmp, ec);
    }

    struct GdpLayerSnap {
        std::vector<uint8_t> q_conv;
        std::vector<uint8_t> k_conv;
        std::vector<uint8_t> v_conv;
        std::vector<uint8_t> ssm;
    };
    struct PrefixCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
        std::vector<GdpLayerSnap> gdp;
        std::vector<uint16_t> saved_last_h;
    };
    // ---- Elastic VRAM helpers (per-GPU VMM KV <-> MoE expert borrowing) ----
    static int64_t kv_chunks_for_bytes(int tokens, size_t row_bytes, uint64_t gran) {
        if (tokens <= 0 || gran == 0) return 0;
        const uint64_t bytes = (uint64_t)tokens * (uint64_t)row_bytes;
        return (int64_t)((bytes + gran - 1) / gran);
    }

    static void sync_elastic_moe_slots(GpuCtx& g) {
        const uint64_t mapped_b = g.elastic_exp_vmm.mapped_bytes();
        for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
            MoeLayerWeights* mp = g.elastic_moes[i];
            const size_t off_b = g.elastic_moe_off[i];
            const int max_sl = g.elastic_moe_max_slots[i];
            const size_t eb_tot = mp->eb.total();
            int new_sl = 0;
            if (mapped_b > off_b && eb_tot > 0) {
                new_sl = (int)std::min<uint64_t>((uint64_t)max_sl, (mapped_b - off_b) / eb_tot);
            }
            if (new_sl < mp->vram_slots) {
                for (int s = new_sl; s < mp->vram_slots; ++s) {
                    const int e = mp->slot_to_expert[(size_t)s];
                    if (e >= 0) {
                        mp->expert_to_slot[(size_t)e] = -1;
                        mp->slot_to_expert[(size_t)s] = -1;
                    }
                    mp->slot_last_use[(size_t)s] = 0;
                }
            }
            mp->vram_slots = new_sl;
        }
    }

    static uint64_t borrow_expert_chunk(GpuCtx& g, NcStats& stats) {
        const int64_t mapped_n = g.elastic_exp_vmm.mapped_prefix();
        if (mapped_n <= 0) return 0;
        const uint64_t h = g.elastic_exp_vmm.unmap(mapped_n - 1);
        if (h == 0) return 0;
        sync_elastic_moe_slots(g);
        stats.elastic_borrows += 1;
        return h;
    }

    static bool map_dsa_to_tokens(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, int tokens,
                                  NcStats* stats, std::string& err) {
        const uint64_t gran = dc.k_vmm.granularity();
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        const int64_t ck = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t cv = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t ci = kv_chunks_for_bytes(tokens, (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16), gran);
        auto take_fn = [&]() -> uint64_t {
            uint64_t h = nc_vmm_chunk_new(g.dev_id, gran);
            if (h != 0) return h;
            return stats ? borrow_expert_chunk(g, *stats) : 0;
        };
        if (!dc.k_vmm.map_range(0, ck, take_fn) ||
            !dc.v_vmm.map_range(0, cv, take_fn) ||
            !dc.idx_vmm.map_range(0, ci, take_fn)) {
            err = "Elastic KV out of VRAM on GPU " + std::to_string(g.dev_id) +
                  " at " + std::to_string(tokens) + " tokens";
            return false;
        }
        return true;
    }

    // `ctx`: tokens of the slot it belongs to (--slot-ctx); --elastic and MTP have only one.
    bool alloc_dsa_cache(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, const NcEngineOpts& opts, int ctx, std::string& err) {
        dc.kv_type = opts.kv_type;
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        if (!opts.elastic) {
            if (!(dc.k_cache     = g.dev_alloc<uint8_t>((size_t)ctx * kv_row_b, err))) return false;
            if (!(dc.v_cache     = g.dev_alloc<uint8_t>((size_t)ctx * kv_row_b, err))) return false;
            if (!(dc.idx_k_cache = g.dev_alloc<__nv_bfloat16>((size_t)ctx * cfg.dsa_head_dim, err))) return false;
            return true;
        }
        if (nc_vmm_granularity(g.dev_id) == 0) {
            err = "CUDA VMM (--elastic) is not supported on GPU " + std::to_string(g.dev_id);
            return false;
        }
        if (!dc.k_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * kv_row_b) ||
            !dc.v_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * kv_row_b) ||
            !dc.idx_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * cfg.dsa_head_dim * 2)) {
            err = "CUDA VMM reserve failed for DSA KV cache on GPU " + std::to_string(g.dev_id);
            return false;
        }
        dc.k_cache     = reinterpret_cast<void*>(dc.k_vmm.base());
        dc.v_cache     = reinterpret_cast<void*>(dc.v_vmm.base());
        dc.idx_k_cache = reinterpret_cast<__nv_bfloat16*>(dc.idx_vmm.base());
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        if (!map_dsa_to_tokens(g, dc, cfg, init_tok, nullptr, err)) return false;
        g.elastic_dsas.push_back(&dc);
        g.kv_mapped_tokens = std::max(g.kv_mapped_tokens, init_tok);
        return true;
    }

    static void drain_elastic_gpu(GpuCtx& g) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
        if (g.copy_stream) cudaStreamSynchronize(g.copy_stream);
        for (MoeLayerWeights* mp : g.elastic_moes) {
            if (mp->promo_in_flight) {
                for (int pi = 0; pi < mp->promo_count; ++pi) {
                    const int c = mp->promo_cands[pi];
                    const int sl = mp->promo_slots[pi];
                    if (sl >= 0 && sl < mp->vram_slots && c >= 0 && c < (int)mp->expert_to_slot.size()) {
                        mp->expert_to_slot[(size_t)c] = sl;
                        mp->slot_to_expert[(size_t)sl] = c;
                        mp->slot_last_use[(size_t)sl] = ++mp->lru_clock;
                    }
                }
                mp->promo_in_flight = false;
                mp->promo_count = 0;
            }
        }
    }

    bool ensure_kv_mapped(int need_tokens, const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats, std::string& err) {
        if (!opts.elastic) return true;
        const int step = std::max(1024, opts.kv_init_tokens);
        const int target = std::min(opts.max_ctx, ((need_tokens + step - 1) / step) * step);
        for (auto& g : gpus) {
            if (g.elastic_dsas.empty() || target <= g.kv_mapped_tokens) continue;
            drain_elastic_gpu(g);
            for (DsaCache* dc : g.elastic_dsas) {
                if (!map_dsa_to_tokens(g, *dc, cfg, target, &stats, err)) return false;
            }
            g.kv_mapped_tokens = target;
        }
        return true;
    }

    void shrink_kv_to_init(const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats) {
        if (!opts.elastic) return;
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        bool any_shrunk = false;
        for (auto& g : gpus) {
            if (g.elastic_dsas.empty() || g.kv_mapped_tokens <= init_tok) continue;
            any_shrunk = true;
            drain_elastic_gpu(g);
            std::vector<uint64_t> freed;
            for (DsaCache* dc : g.elastic_dsas) {
                const uint64_t gran = dc->k_vmm.granularity();
                const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc->kv_type);
                auto shrink_one = [&](NcVmmRange& r, size_t row_bytes) {
                    const int64_t keep = kv_chunks_for_bytes(init_tok, row_bytes, gran);
                    for (int64_t c = r.chunks() - 1; c >= keep; --c) {
                        uint64_t h = r.unmap(c);
                        if (h != 0) freed.push_back(h);
                    }
                };
                shrink_one(dc->k_vmm, kv_row_b);
                shrink_one(dc->v_vmm, kv_row_b);
                shrink_one(dc->idx_vmm, (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16));
            }
            g.kv_mapped_tokens = init_tok;
            if (!freed.empty() && g.elastic_exp_vmm.chunks() > 0) {
                size_t fi = 0;
                const int64_t cur_mapped = g.elastic_exp_vmm.mapped_prefix();
                const int64_t want = std::min<int64_t>(g.elastic_exp_vmm.chunks(), cur_mapped + (int64_t)freed.size());
                g.elastic_exp_vmm.map_range(cur_mapped, want, [&]() -> uint64_t {
                    return (fi < freed.size()) ? freed[fi++] : 0;
                });
                for (; fi < freed.size(); ++fi) nc_vmm_chunk_free(freed[fi]);
                sync_elastic_moe_slots(g);
                stats.elastic_returns += (uint64_t)fi;
            } else {
                for (uint64_t h : freed) nc_vmm_chunk_free(h);
            }
        }
        if (any_shrunk) {
            if ((int)prefix_kv.kv_tokens.size() > init_tok) prefix_kv.kv_tokens.resize((size_t)init_tok);
            if ((int)prefix_kv.mtp_kv_tokens.size() > init_tok) prefix_kv.mtp_kv_tokens.resize((size_t)init_tok);
            checkpoints.erase(
                std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const PrefixCheckpoint& c) {
                    return c.pos > init_tok || c.mtp_pos > init_tok;
                }),
                checkpoints.end());
        }
    }

    static constexpr size_t kMaxCheckpoints = 4;
    std::vector<PrefixCheckpoint> checkpoints;
    NcPrefixKvTracker prefix_kv;
    std::unique_ptr<NcCkptCtx> ck;   // --ckpt-dir

    // Conversations that are not selected (--slots). The selected slot's own entry is empty.
    struct SlotState {
        std::vector<GdpState> gdp_states;
        std::vector<DsaCache> dsa_caches;
        std::vector<PrefixCheckpoint> checkpoints;
        NcPrefixKvTracker prefix_kv;
        std::vector<int> active_tokens;
        int cur_pos = 0;
        NcStats stats;
        std::unique_ptr<strata::spec::SuffixDrafter> suffix_drafter;
        size_t suffix_synced_len = 0;
        std::vector<NcImageRows> image_rows;
    };
    std::vector<SlotState> parked;
    std::vector<NcSlotTrace> trace;   // whose text each slot holds
    // step_shared, while its pass runs: the conversations in it. 0 is the selected one (of[0] is null); n = 0: not shared.
    NcSharedRows<SlotState> share;
    int share_ctx[NC_MAX_SHARED] = {};   // how many tokens each one's slot has room for

    // The states or caches of one layer for the conversations of the shared pass.
    template <class S>
    const NcSharedRows<S>* shared_rows(NcSharedRows<S>& r, std::vector<S>& selected, std::vector<S> SlotState::*part, size_t layer, int pos) const {
        r.n = share.n;
        for (int i = 0; i < r.n; ++i) {
            r.of[i] = i ? &(share.of[i]->*part)[layer] : &selected[layer];
            r.pos[i] = i ? share.of[i]->cur_pos : pos;
        }
        std::copy(share.at, share.at + r.n + 1, r.at);
        return &r;
    }

    // Puts the recurrent states of one conversation back to row `row` of the recorded history, one launch per GPU.
    bool rollback_gdp(int gi, int slot, const std::vector<GdpState>& states, const NcConfig& cfg, int row, std::string& err) {
        auto& g = gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        const size_t q_b = (size_t)cfg.gdp_q_dim() * 3 * 2, k_b = (size_t)cfg.gdp_k_dim() * 3 * 2, v_b = (size_t)cfg.gdp_v_dim() * 3 * 2;
        const size_t s_b = (size_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * 4;
        auto& list = g.d_rb_desc[(size_t)slot];
        if (list == nullptr) {
            std::vector<NcRollbackDesc> descs;
            for (const auto& bw : blocks) {
                if (bw.spec.mixer != MixerKind::GDP || bw.gpu_slot != gi) continue;
                const auto& gs = states[(size_t)bw.spec.gdp_idx];
                descs.push_back({gs.q_conv, gs.q_conv_hist, (unsigned long long)q_b});
                descs.push_back({gs.k_conv, gs.k_conv_hist, (unsigned long long)k_b});
                descs.push_back({gs.v_conv, gs.v_conv_hist, (unsigned long long)v_b});
                descs.push_back({gs.ssm,    gs.ssm_hist,    (unsigned long long)s_b});
            }
            if (descs.empty()) return true;
            NcRollbackDesc* tmp = nullptr;
            cudaError_t de = cudaMalloc(&tmp, descs.size() * sizeof(NcRollbackDesc));
            if (de == cudaSuccess) de = cudaMemcpy(tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice);
            if (de != cudaSuccess) {
                if (tmp) cudaFree(tmp);
                err = std::string("rollback descriptors: ") + cudaGetErrorString(de);
                return false;
            }
            list = tmp;   // published only once complete
            g.n_rb_desc = (int)descs.size();
            g.rb_max_bytes = std::max({q_b, k_b, v_b, s_b});
        }
        nc_rollback_copy(list, g.n_rb_desc, row, g.rb_max_bytes, g.stream);
        NC_CUDA_CHECK(cudaGetLastError());
        return true;
    }
    std::unique_ptr<strata::spec::SuffixDrafter> suffix_drafter;
    size_t suffix_synced_len = 0;
    double mtp_accept_ema = 0.70;
    int mtp_eff_depth = 3;
    int mtp_cooldown = 0;

    void sync_suffix_and_append(const std::vector<int>& committed, int pending_token) {
        if (suffix_drafter) sync_drafter(*suffix_drafter, suffix_synced_len, committed, pending_token);
    }
    static void sync_drafter(strata::spec::SuffixDrafter& d, size_t& synced, const std::vector<int>& committed, int pending_token) {
        if (committed.size() < synced) {
            d.reset();
            synced = 0;
        }
        for (size_t i = synced; i < committed.size(); ++i) {   // image rows are not text: the drafter never sees or proposes them
            if (committed[i] >= 0 && !nc_is_image_token(committed[i])) d.append((int32_t)committed[i]);
        }
        synced = committed.size();
        if (pending_token >= 0) {
            d.append((int32_t)pending_token);
            synced += 1;
        }
    }

    // Image rows of the selected conversation (NcEngine::set_image_rows), by absolute position.
    std::vector<NcImageRows> image_rows;
    void stage_image_rows(const int* ids, int pos0, int T, int H, uint16_t* dst_bf16) const {
        for (const auto& r : image_rows) {
            const int a = std::max(pos0, r.pos), b = std::min(pos0 + T, r.pos + r.n);
            for (int p = a; p < b && r.rows; ++p)
                if (nc_is_image_token(ids[p - pos0]))
                    std::memcpy(dst_bf16 + (size_t)(p - pos0) * H, r.rows + (size_t)(p - r.pos) * H, (size_t)H * 2);
        }
    }

    void stage_token_embeddings(const int* ids, int T, int H, int V, uint16_t* dst_bf16) {
        if (tok_emb_qtype == NcQuantType::BF16) {
            for (int t = 0; t < T; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                std::memcpy(dst_bf16 + (size_t)t * H,
                            tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                            (size_t)H * 2);
            }
        } else {
            if ((int)tok_emb_f32_tmp.size() < H) tok_emb_f32_tmp.resize((size_t)H);
            for (int t = 0; t < T; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                nc_dq::dequant_row_f32(tok_emb_qtype,
                                       tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                                       tok_emb_f32_tmp.data(), H);
                uint16_t* out = dst_bf16 + (size_t)t * H;
                for (int i = 0; i < H; ++i) out[i] = nc_dq::f32_to_bf16_rn(tok_emb_f32_tmp[(size_t)i]);
            }
        }
    }

    // Reusable prefill expert buckets (zero per-layer heap allocs!)
    PeerCtx peer;
    bool peer_direct_signal = false;
    std::vector<std::vector<std::pair<int, float>>> gpu_buckets;
    std::vector<std::vector<std::pair<int, float>>> peer_buckets;
    std::vector<std::vector<std::pair<int, float>>> cpu_buckets;

    std::unique_ptr<CpuMxfp4Pool> cpu_pool;

    ~Impl() {
        if (h_emb_stage) cudaFreeHost(h_emb_stage);
        if (h_streams_bridge) cudaFreeHost(h_streams_bridge);
    }

    void dump_f32_device(int gpu_slot, const float* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<float> buf(n);
        cudaMemcpy(buf.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost);
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    void dump_bf16_as_f32_device(int gpu_slot, const __nv_bfloat16* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<uint16_t> raw(n);
        cudaMemcpy(raw.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        std::vector<float> buf(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)raw[i] << 16;
            std::memcpy(&buf[i], &u, sizeof(float));
        }
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    bool upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        std::vector<uint16_t> tmp(elems);
        if (!st.read_bf16(name, tmp.data(), elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        std::vector<float> tmp;
        if (!st.read_as_f32(name, tmp, elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    // Unified BF16 OR FP8-E4M3 block-32 Safetensors linear loader
    const TensorLoc* find_qscale_tensor(const std::string& weight_name) const {
        std::string base = weight_name;
        if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
            base = base.substr(0, base.size() - 7);
        }
        return st.find(base + ".qscale_weight");
    }

    bool apply_qscale_if_present(const std::string& weight_name, int N, int K, uint16_t* w_bf16, std::string& err) {
        if ((K & 31) != 0) return true;
        const TensorLoc* sloc = find_qscale_tensor(weight_name);
        if (!sloc) return true;
        if (sloc->dtype != "F32") {
            err = weight_name + ": unsupported qscale_weight dtype " + sloc->dtype;
            return false;
        }
        const int blocks_per_row = K / 32;
        const size_t s_elems = (size_t)N * (size_t)blocks_per_row;
        std::vector<float> scales(s_elems);
        if (!st.read_into(*sloc, scales.data(), s_elems * sizeof(float), err)) return false;
        for (int r = 0; r < N; ++r) {
            const float* rs = scales.data() + (size_t)r * (size_t)blocks_per_row;
            uint16_t* rw = w_bf16 + (size_t)r * (size_t)K;
            for (int blk = 0; blk < blocks_per_row; ++blk) {
                const float s = rs[blk];
                if (s <= 0.0f) {
                    std::memset(rw + (size_t)blk * 32, 0, 32 * sizeof(uint16_t));
                    continue;
                }
                const float inv_s = 1.0f / s;
                for (int j = 0; j < 32; ++j) {
                    float w = host_bf16_to_f32(rw[(size_t)blk * 32 + (size_t)j]);
                    float q = host_e4m3fn_roundtrip(w * inv_s) * s;
                    rw[(size_t)blk * 32 + (size_t)j] = host_f32_to_bf16(q);
                }
            }
        }
        return true;
    }

    bool upload_linear(GpuCtx& g, const std::string& weight_name, int N, int K, NcLinearWeight& out, std::string& err,
                       bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        }
        const TensorLoc* loc = st.find(weight_name);
        if (!loc) { err = "missing linear weight: " + weight_name; return false; }

        if (loc->dtype == "BF16") {
            out.qtype = NcQuantType::BF16;
            out.is_fp8 = false;
            if (find_qscale_tensor(weight_name)) {
                const size_t elems = (size_t)N * (size_t)K;
                std::vector<uint16_t> buf(elems);
                if (!st.read_bf16(weight_name, buf.data(), elems, err)) return false;
                if (!apply_qscale_if_present(weight_name, N, K, buf.data(), err)) return false;
                out.bf16 = g.dev_alloc<__nv_bfloat16>(elems, err);
                if (!out.bf16) return false;
                NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
                return true;
            }
            return upload_bf16(g, weight_name, (size_t)N * K, out.bf16, err);
        } else if (loc->dtype == "F8_E4M3" || loc->dtype == "U8") {
            out.qtype = NcQuantType::FP8_B32;
            out.is_fp8 = true;
            fp8_linear_count++;
            if (track_prefill_deq) g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)N * K);
            const size_t wbytes = (size_t)N * K;
            const size_t sbytes = (size_t)N * (size_t)(K / 32);

            std::vector<uint8_t> wbuf(wbytes);
            if (!st.read_into(*loc, wbuf.data(), wbytes, err)) return false;
            out.fp8 = g.dev_alloc<uint8_t>(wbytes, err);
            if (!out.fp8) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8, wbuf.data(), wbytes, cudaMemcpyHostToDevice));

            // Find companion block-32 scale (.qscale_weight or .weight_scale in U8 UE8M0 or F32)
            std::string base = weight_name;
            if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                base = base.substr(0, base.size() - 7);
            }
            const TensorLoc* sloc = st.find(base + ".qscale_weight");
            if (!sloc) sloc = st.find(base + ".weight_scale");
            if (!sloc) sloc = st.find(base + ".weight_scale_inv");
            if (!sloc) { err = "FP8 weight missing scale tensor: " + weight_name; return false; }

            std::vector<uint8_t> e8m0(sbytes);
            if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                if (!st.read_into(*sloc, e8m0.data(), sbytes, err)) return false;
            } else if (sloc->dtype == "F32") {
                std::vector<float> sf32(sbytes);
                if (!st.read_into(*sloc, sf32.data(), sbytes * 4, err)) return false;
                for (size_t i = 0; i < sbytes; ++i) {
                    uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                    e8m0[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                }
            } else {
                err = "unsupported FP8 scale dtype: " + sloc->dtype;
                return false;
            }
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, e8m0.data(), sbytes, cudaMemcpyHostToDevice));
            return true;
        }
        err = weight_name + ": unsupported linear weight dtype " + loc->dtype;
        return false;
    }

    // Stack multiple same-K linear matrices vertically into ONE contiguous GPU matrix (reads x_in ONCE, 1 launch!)
    bool try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                   int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const TensorLoc* loc0 = st.find(items[0].first);
        if (!loc0) { err = "missing linear weight: " + items[0].first; return false; }
        const bool is_bf16 = (loc0->dtype == "BF16");
        const bool is_fp8  = (loc0->dtype == "F8_E4M3" || loc0->dtype == "U8");
        if (!is_bf16 && !is_fp8) return true;

        int total_N = 0;
        for (const auto& it : items) {
            const TensorLoc* l = st.find(it.first);
            if (!l) { err = "missing linear weight: " + it.first; return false; }
            if (is_bf16 && l->dtype != "BF16") return true;
            if (is_fp8 && l->dtype != "F8_E4M3" && l->dtype != "U8") return true;
            total_N += it.second;
        }

        out = NcLinearWeight{};
        out.N = total_N;
        out.K = K;
        out.qtype = is_fp8 ? NcQuantType::FP8_B32 : NcQuantType::BF16;
        out.is_fp8 = is_fp8;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (is_bf16) {
            std::vector<uint16_t> buf((size_t)total_N * (size_t)K);
            size_t row_off = 0;
            for (const auto& it : items) {
                size_t elems = (size_t)it.second * (size_t)K;
                uint16_t* dst = buf.data() + row_off * (size_t)K;
                if (!st.read_bf16(it.first, dst, elems, err)) return false;
                if (!apply_qscale_if_present(it.first, it.second, K, dst, err)) return false;
                row_off += (size_t)it.second;
            }
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), (size_t)total_N * (size_t)K * 2, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        } else {
            fp8_linear_count += (int)items.size();
            g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)total_N * (size_t)K);
            const size_t wbytes = (size_t)total_N * (size_t)K;
            const size_t sbytes = (size_t)total_N * (size_t)(K / 32);
            std::vector<uint8_t> wbuf(wbytes);
            std::vector<uint8_t> sbuf(sbytes);
            size_t row_off = 0;
            for (const auto& it : items) {
                const TensorLoc* l = st.find(it.first);
                size_t wb = (size_t)it.second * (size_t)K;
                size_t sb = (size_t)it.second * (size_t)(K / 32);
                if (!st.read_into(*l, wbuf.data() + row_off * (size_t)K, wb, err)) return false;
                std::string base = it.first;
                if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                    base = base.substr(0, base.size() - 7);
                }
                const TensorLoc* sloc = st.find(base + ".qscale_weight");
                if (!sloc) sloc = st.find(base + ".weight_scale");
                if (!sloc) sloc = st.find(base + ".weight_scale_inv");
                if (!sloc) { err = "FP8 weight missing scale tensor: " + it.first; return false; }
                uint8_t* sdst = sbuf.data() + row_off * (size_t)(K / 32);
                if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                    if (!st.read_into(*sloc, sdst, sb, err)) return false;
                } else if (sloc->dtype == "F32") {
                    std::vector<float> sf32(sb);
                    if (!st.read_into(*sloc, sf32.data(), sb * 4, err)) return false;
                    for (size_t i = 0; i < sb; ++i) {
                        uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                        sdst[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                    }
                } else {
                    err = "unsupported FP8 scale dtype: " + sloc->dtype;
                    return false;
                }
                row_off += (size_t)it.second;
            }
            out.fp8  = g.dev_alloc<uint8_t>(wbytes, err);
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.fp8 || !out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8,  wbuf.data(), wbytes, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, sbuf.data(), sbytes, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        }
    }

    bool load_wide_conn(GpuCtx& g, const std::string& prefix, WideConnWeights& w, std::string& err) {
        if (!upload_f32(g, prefix + ".reader.read_logit", 3, w.d_read_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.write_logit", 3, w.d_write_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.discount.retention_logit", 3, w.d_ret_logit, err)) return false;
        return true;
    }

    bool load_dsa(GpuCtx& g, const std::string& prefix, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;

        std::vector<std::pair<std::string, int>> fused_items = {
            {prefix + ".wq.weight", q_dim},
            {prefix + ".wk.weight", kv_dim},
            {prefix + ".wv.weight", kv_dim},
            {prefix + ".indexer.wk.weight", idx_k_dim},
            {prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads},
        };
        bool stacked = false;
        if (!try_upload_linear_stacked(g, fused_items, H, d.w_fused_in, stacked, err)) return false;
        d.fused_in_mode = stacked ? 5 : 0;
        if (!stacked) {
            if (!upload_linear(g, prefix + ".wq.weight", q_dim, H, d.wq, err)) return false;
            if (!upload_linear(g, prefix + ".wk.weight", kv_dim, H, d.wk, err)) return false;
            if (!upload_linear(g, prefix + ".wv.weight", kv_dim, H, d.wv, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.wk.weight", idx_k_dim, H, d.idx_wk, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads, H, d.idx_w_proj, err)) return false;
        }
        if (!upload_linear(g, prefix + ".wo.weight", H, q_dim, d.wo, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.weight", H, d.idx_q_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.bias", H, d.idx_q_norm_b, err)) return false;
        if (!upload_linear(g, prefix + ".indexer.wq_b.weight", idx_q_dim, H, d.idx_wq_b, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.weight", idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.bias", idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }

    bool load_moe_dense_only(GpuCtx& g, const std::string& prefix, const NcConfig& cfg,
                             bool has_wide_shortcut, MoeLayerWeights& m, std::string& err) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;
        m.eb = eb;
        m.is_kquant = false;
        m.w1_qtype = NcQuantType::MXFP4_OCP;
        m.w2_qtype = NcQuantType::MXFP4_OCP;
        m.ckpt_prefix = prefix;

        if (has_wide_shortcut) {
            if (!upload_f32(g, prefix + ".shortcut_moe_reader.read_logit", 3, m.d_shortcut_read_logit, err)) return false;
        }
        if (st.find(prefix + ".shortcut_moe_pre_norm.weight")) {
            if (!upload_bf16(g, prefix + ".shortcut_moe_pre_norm.weight", H, m.shortcut_pre_norm, err)) return false;
        }
        if (!upload_linear(g, prefix + ".gate.weight", E, H, m.gate, err)) return false;
        if (cfg.use_load_balancing_bias) {
            if (!upload_f32(g, prefix + ".router_biases", E, m.router_biases, err)) return false;
        }
        if (!upload_linear(g, prefix + ".routed_expert_down_proj.weight", L, H, m.down_proj, err)) return false;
        if (!upload_bf16(g, prefix + ".routed_expert_norm.weight", L, m.latent_norm, err)) return false;
        if (!upload_linear(g, prefix + ".routed_expert_up_proj.weight", H, L, m.up_proj, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w1.weight", I, H, m.shared_w1, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w2.weight", H, I, m.shared_w2, err)) return false;

        m.slices.resize((size_t)E);
        for (int e = 0; e < E; ++e) {
            std::string ep = prefix + ".experts." + std::to_string(e);
            auto& sl = m.slices[(size_t)e];
            if (st.find(ep + ".w1.weight")) {
                sl.fmt = ExpertFmt::MXFP4;
                sl.nbytes = eb.total();
            } else {
                strata::quant::sk::SkCode sc = strata::quant::sk::SkCode::S3_K;
                if (st.find(ep + ".w1.s4k"))      { sl.fmt = ExpertFmt::S4_K; sc = strata::quant::sk::SkCode::S4_K; }
                else if (st.find(ep + ".w1.s3k")) { sl.fmt = ExpertFmt::S3_K; sc = strata::quant::sk::SkCode::S3_K; }
                else if (st.find(ep + ".w1.s2k")) { sl.fmt = ExpertFmt::S2_K; sc = strata::quant::sk::SkCode::S2_K; }
                else { err = "missing expert weights for " + ep; return false; }
                sk_expert_count++;
                size_t sb = strata::quant::sk::superblock_bytes(sc);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * sb;
                size_t w2b = (size_t)L * (size_t)(I / strata::quant::sk::QK_S) * sb;
                sl.nbytes = w1b + w2b;
            }
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    // Zero-duplication placed expert loader:
    // - If ALL MXFP4 experts fit in VRAM (`slots >= mxfp4_count`) OR static mode (`promote_thresh == 0`),
    //   VRAM-pinned MXFP4 experts are streamed straight to VRAM with ZERO duplicate host RAM copy!
    //   (Saves 22+ GiB DDR4 RAM on large mixed-precision MoE checkpoints and 35+ GiB on Nano-95B static!)
    // - Non-VRAM experts (and all MXFP4 experts when dynamic LRU eviction can occur) live in `m.host_arena`.
    bool load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                 int slots, int promote_thresh, std::string& err,
                                 PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                 const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        std::vector<int> mxfp4_ids;
        mxfp4_ids.reserve((size_t)E);
        for (int e = 0; e < E; ++e) {
            if (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4) mxfp4_ids.push_back(e);
        }
        if (hot_counts) {
            std::stable_sort(mxfp4_ids.begin(), mxfp4_ids.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        }

        m.vram_slots = std::min(slots, (int)mxfp4_ids.size());
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, (int)mxfp4_ids.size() - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        // Permanently pinned if either ALL MXFP4 experts fit in GPU0+Peer VRAM or LRU promotion is disabled (unless elastic!)
        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= (int)mxfp4_ids.size()) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(mxfp4_ids, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        m.lru_clock = 1;

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        // Size host RAM arena ONLY for experts that need a host copy!
        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            if (sl.fmt == ExpertFmt::MXFP4) {
                sl.w1_off = cur_off;
                sl.s1_off = sl.w1_off + eb.w1_packed;
                sl.w2_off = sl.s1_off + eb.w1_scale;
                sl.s2_off = sl.w2_off + eb.w2_packed;
            } else {
                auto sc = (sl.fmt == ExpertFmt::S4_K) ? strata::quant::sk::SkCode::S4_K
                        : (sl.fmt == ExpertFmt::S3_K ? strata::quant::sk::SkCode::S3_K : strata::quant::sk::SkCode::S2_K);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(sc);
                sl.w1_off = cur_off;
                sl.w2_off = cur_off + w1b;
            }
            cur_off = (cur_off + sl.nbytes + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0) m.host_arena.reset(nc_alloc_arena(cur_off));

        // Load host-resident experts in parallel
        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        std::vector<std::string> terrs((size_t)n_thr);
        std::vector<std::thread> threads;
        threads.reserve((size_t)n_thr);
        for (int t = 0; t < n_thr; ++t) {
            threads.emplace_back([&, t]() {
                for (int e = t; e < E; e += n_thr) {
                    if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                    std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                    const auto& sl = m.slices[(size_t)e];
                    std::string lerr;
                    if (sl.fmt == ExpertFmt::MXFP4) {
                        if (!st.read_named_raw(ep + ".w1.weight",       m.host_arena.get() + sl.w1_off, eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", m.host_arena.get() + sl.s1_off, eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       m.host_arena.get() + sl.w2_off, eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", m.host_arena.get() + sl.s2_off, eb.w2_scale,  lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    } else {
                        const char* suf = (sl.fmt == ExpertFmt::S4_K) ? ".s4k" : (sl.fmt == ExpertFmt::S3_K ? ".s3k" : ".s2k");
                        size_t w1b = sl.w2_off - sl.w1_off;
                        size_t w2b = sl.nbytes - w1b;
                        if (!st.read_named_raw(ep + ".w1" + suf, m.host_arena.get() + sl.w1_off, w1b, lerr) ||
                            !st.read_named_raw(ep + ".w2" + suf, m.host_arena.get() + sl.w2_off, w2b, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }

        // Upload VRAM-resident MXFP4 experts (either from host_arena or directly via tiny staging buffer!)
        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, eb), m.host_w1_p(e), eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                // Parallel disk read in small 16-expert batches -> H2D -> drop staging buffer (0 permanent RAM!)
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                            uint8_t* dst = stage.data() + (size_t)j * eb.total();
                            std::string lerr;
                            if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                                !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                                !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                                !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, eb), stage.data(),
                                             (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                        uint8_t* dst = stage.data() + (size_t)j * eb.total();
                        std::string lerr;
                        if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, eb), stage.data(),
                                         (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }


    // ---- Native GGUF loaders (weights kept quantized in VRAM) ----
    bool gguf_upload_bf16(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        std::vector<uint16_t> bf(elems);
        for (size_t i = 0; i < elems; ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, bf.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        return gguf_upload_bf16(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_f32(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        return gguf_upload_f32(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_hc_mix_diag(GpuCtx& g, const std::string& name, int R, float*& dst, std::string& err) {
        std::vector<float> mat;
        if (!gguf.read_tensor_f32(name, mat, err)) return false;
        if ((int)mat.size() < R * R) {
            err = "GGUF " + name + ": expected >= " + std::to_string(R * R) + " elems";
            return false;
        }
        std::vector<float> diag((size_t)R);
        for (int r = 0; r < R; ++r) diag[(size_t)r] = mat[(size_t)(r * R + r)];
        dst = g.dev_alloc<float>((size_t)R, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, diag.data(), (size_t)R * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    bool gguf_load_wide_conn(GpuCtx& g, const std::string& bpref, const std::string& kind,
                             int R, WideConnWeights& w, std::string& err) {
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_read.weight", (size_t)R, w.d_read_logit, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_write.weight", (size_t)R, w.d_write_logit, err)) return false;
        if (!gguf_upload_hc_mix_diag(g, bpref + ".hc_" + kind + "_mix.weight", R, w.d_ret_logit, err)) return false;
        return true;
    }

    static nc_rq::Group layer_group(const NcGgufDir& src, const std::string& name, bool stacked) {
        auto has = [&](const char* s) { return name.find(s) != std::string::npos; };
        if (name == "output.weight") return nc_rq::OUT;
        if (has(".ffn_latent_")) return nc_rq::LATENT;
        if (has("_shexp.")) return nc_rq::SHARED;
        if (has(".ffn_up.") || has(".ffn_down.")) return nc_rq::DENSE;
        const bool gdp = src.has(name.substr(0, name.find('.', name.find('.') + 1)) + ".ssm_a.weight");
        return !gdp ? nc_rq::ATTN : (!stacked && has(".attn_output.")) ? nc_rq::GDP_OUT : nc_rq::GDP_IN;
    }

    bool gguf_upload_linear(const NcGgufDir& src, GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        const GgufTensorInfo* ti = src.find(name);
        if (!ti) { err = "missing GGUF linear weight: " + name; return false; }
        NcQuantType qt = ti->qtype;
        if (qt == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF dtype " + std::to_string(ti->gguf_type) + " for " + name;
            return false;
        }
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
            if (qt == NcQuantType::F32 || qt == NcQuantType::F16) g.max_float_io = std::max(g.max_float_io, (size_t)(N + K));
        }

        if (qt == NcQuantType::BF16) {
            out.qtype = NcQuantType::BF16;
            size_t nb = (size_t)N * (size_t)K * 2;
            std::vector<uint8_t> buf(nb);
            if (!src.read_tensor(name, buf.data(), nb, err)) return false;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), nb, cudaMemcpyHostToDevice));
            return true;
        }

        if (qt == NcQuantType::MXFP4_BLK) {
            std::vector<float> tmp;
            if (!src.read_tensor_f32(name, tmp, err)) return false;
            std::vector<uint16_t> bf(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
            out.qtype = NcQuantType::BF16;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice));
            return true;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t nb = (size_t)N * row_b;
        if (ti->nbytes != nb) {
            err = "GGUF " + name + ": byte size mismatch (" + std::to_string(ti->nbytes) + " vs " + std::to_string(nb) + ")";
            return false;
        }
        std::vector<uint8_t> buf(nb);
        if (!src.read_tensor(name, buf.data(), nb, err)) return false;
        if (layer_bits.on) {
            if (!layer_bits.convert(layer_group(src, name, false), buf, N, K, qt, name, err)) return false;
            nb = buf.size();
        }
        out.qtype = qt;
        out.raw = g.dev_alloc<uint8_t>(nb, err);
        if (!out.raw) return false;
        NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), nb, cudaMemcpyHostToDevice));
        if (nc_qtype_is_kquant(qt)) kquant_linear_count++;
        if (track_prefill_deq) g.max_deq_elems = std::max(g.max_deq_elems, (size_t)N * (size_t)K);
        return true;
    }
    bool gguf_upload_linear(GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        return gguf_upload_linear(gguf, g, name, N, K, out, err, track_prefill_deq);
    }

    bool gguf_try_upload_linear_stacked(const NcGgufDir& src, GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const GgufTensorInfo* ti0 = src.find(items[0].first);
        if (!ti0) { err = "missing GGUF linear weight: " + items[0].first; return false; }
        NcQuantType qt = ti0->qtype;
        if (!(nc_qtype_is_kquant(qt) || qt == NcQuantType::BF16 || qt == NcQuantType::F16 || qt == NcQuantType::F32)) {
            return true;
        }
        int total_N = 0;
        for (const auto& it : items) {
            const GgufTensorInfo* ti = src.find(it.first);
            if (!ti) { err = "missing GGUF linear weight: " + it.first; return false; }
            if (ti->qtype != qt) return true;
            total_N += it.second;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t total_b = (size_t)total_N * row_b;
        std::vector<uint8_t> buf(total_b);
        size_t off = 0;
        for (const auto& it : items) {
            size_t nb = (size_t)it.second * row_b;
            if (!src.read_tensor(it.first, buf.data() + off, nb, err)) return false;
            off += nb;
        }
        if (layer_bits.on) {
            if (!layer_bits.convert(layer_group(src, items[0].first, true), buf, total_N, K, qt, items[0].first + " and the rest of its stack", err)) return false;
            total_b = buf.size();
        }

        out = NcLinearWeight{};
        out.qtype = qt;
        out.N = total_N;
        out.K = K;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));
        if (qt == NcQuantType::F32 || qt == NcQuantType::F16) g.max_float_io = std::max(g.max_float_io, (size_t)(total_N + K));

        if (qt == NcQuantType::BF16) {
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), total_b, cudaMemcpyHostToDevice));
        } else {
            out.raw = g.dev_alloc<uint8_t>(total_b, err);
            if (!out.raw) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), total_b, cudaMemcpyHostToDevice));
            if (nc_qtype_is_kquant(qt)) kquant_linear_count += (int)items.size();
            g.max_deq_elems = std::max(g.max_deq_elems, (size_t)total_N * (size_t)K);
        }
        stacked = true;
        return true;
    }
    bool gguf_try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        return gguf_try_upload_linear_stacked(gguf, g, items, K, out, stacked, err);
    }

    bool gguf_load_gdp(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, GdpWeights& w, std::string& err) {
        const int H = cfg.dim;
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items6 = {
            {bpref + ".attn_q.weight", dq},
            {bpref + ".attn_k.weight", dk},
            {bpref + ".attn_v.weight", dv},
            {bpref + ".attn_gate.weight", dg},
            {bpref + ".ssm_alpha.weight", dd},
            {bpref + ".ssm_beta.weight", db},
        };
        if (!gguf_try_upload_linear_stacked(g, items6, H, w.w_fused_in, stacked, err)) return false;
        if (stacked) {
            w.fused_in_mode = 6;
        } else {
            std::vector<std::pair<std::string, int>> items5 = {
                {bpref + ".attn_q.weight", dq},
                {bpref + ".attn_k.weight", dk},
                {bpref + ".attn_gate.weight", dg},
                {bpref + ".ssm_alpha.weight", dd},
                {bpref + ".ssm_beta.weight", db},
            };
            if (!gguf_try_upload_linear_stacked(g, items5, H, w.w_fused_in, stacked, err)) return false;
            if (stacked) {
                w.fused_in_mode = 5;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
            } else {
                w.fused_in_mode = 0;
                if (!gguf_upload_linear(g, bpref + ".attn_q.weight", dq, H, w.wq, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_k.weight", dk, H, w.wk, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_gate.weight", dg, H, w.wo_gate, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_alpha.weight", dd, H, w.w_decay, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_beta.weight", db, H, w.w_beta, err)) return false;
            }
        }

        std::vector<float> conv_f32;
        if (!gguf.read_tensor_f32(bpref + ".ssm_conv1d.weight", conv_f32, err)) return false;
        const size_t nq = (size_t)dq * 4, nk = (size_t)dk * 4, nv = (size_t)dv * 4;
        if (conv_f32.size() != nq + nk + nv) {
            err = "GGUF " + bpref + ".ssm_conv1d.weight: unexpected size " + std::to_string(conv_f32.size());
            return false;
        }
        std::vector<uint16_t> conv_bf(conv_f32.size());
        for (size_t i = 0; i < conv_f32.size(); ++i) conv_bf[i] = nc_dq::f32_to_bf16_rn(conv_f32[i]);
        w.q_conv1d = g.dev_alloc<__nv_bfloat16>(nq, err); if (!w.q_conv1d) return false;
        w.k_conv1d = g.dev_alloc<__nv_bfloat16>(nk, err); if (!w.k_conv1d) return false;
        w.v_conv1d = g.dev_alloc<__nv_bfloat16>(nv, err); if (!w.v_conv1d) return false;
        NC_CUDA_CHECK(cudaMemcpy(w.q_conv1d, conv_bf.data(),           nq * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.k_conv1d, conv_bf.data() + nq,      nk * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.v_conv1d, conv_bf.data() + nq + nk, nv * 2, cudaMemcpyHostToDevice));

        if (!gguf_upload_f32(g, bpref + ".ssm_a.weight", (size_t)cfg.gdp_n_v_heads, w.A_log, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".ssm_dt.bias", (size_t)cfg.gdp_n_v_heads, w.dt_bias, err)) return false;
        if (!gguf_upload_bf16(g, bpref + ".ssm_norm.weight", (size_t)dg, w.o_norm, err)) return false;
        if (!gguf_upload_linear(g, bpref + ".attn_output.weight", H, dg, w.wo, err)) return false;
        return true;
    }

    bool gguf_load_dsa(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim  = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items5 = {
            {bpref + ".attn_q.weight", q_dim},
            {bpref + ".attn_k.weight", kv_dim},
            {bpref + ".attn_v.weight", kv_dim},
            {bpref + ".indexer.attn_k.weight", idx_k_dim},
            {bpref + ".indexer.proj.weight", idx_w_dim},
        };
        if (!gguf_try_upload_linear_stacked(src, g, items5, H, d.w_fused_in, stacked, err)) return false;
        if (stacked) {
            d.fused_in_mode = 5;
        } else {
            std::vector<std::pair<std::string, int>> items4 = {
                {bpref + ".attn_q.weight", q_dim},
                {bpref + ".attn_k.weight", kv_dim},
                {bpref + ".indexer.attn_k.weight", idx_k_dim},
                {bpref + ".indexer.proj.weight", idx_w_dim},
            };
            if (!gguf_try_upload_linear_stacked(src, g, items4, H, d.w_fused_in, stacked, err)) return false;
            if (stacked) {
                d.fused_in_mode = 4;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
            } else {
                d.fused_in_mode = 0;
                if (!gguf_upload_linear(src, g, bpref + ".attn_q.weight", q_dim, H, d.wq, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_k.weight", kv_dim, H, d.wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_k.weight", idx_k_dim, H, d.idx_wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.proj.weight", idx_w_dim, H, d.idx_w_proj, err)) return false;
            }
        }
        if (!gguf_upload_linear(src, g, bpref + ".attn_output.weight", H, q_dim, d.wo, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.weight", (size_t)H, d.idx_q_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.bias",   (size_t)H, d.idx_q_norm_b, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_q_b.weight", cfg.dsa_n_heads * cfg.dsa_head_dim, H, d.idx_wq_b, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.weight", (size_t)idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.bias",   (size_t)idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }
    bool gguf_load_dsa(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        return gguf_load_dsa(gguf, g, bpref, cfg, d, err);
    }

    bool gguf_load_moe_dense_only(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;

        if (wide_shortcut) {
            if (!gguf_upload_f32(src, g, bpref + ".hc_moe_read.weight", (size_t)cfg.num_residuals, m.d_shortcut_read_logit, err)) return false;
        }
        if ((wide_shortcut || cfg.mtp_shortcut_moe) && src.has(bpref + ".ffn_pre_exp_norm.weight")) {
            if (!gguf_upload_bf16(src, g, bpref + ".ffn_pre_exp_norm.weight", (size_t)H, m.shortcut_pre_norm, err)) return false;
        }
        if (!gguf_upload_linear(src, g, bpref + ".ffn_gate_inp.weight", E, H, m.gate, err)) return false;
        if (!gguf_upload_f32(src, g, bpref + ".exp_probs_b.bias", (size_t)E, m.router_biases, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_down.weight", L, H, m.down_proj, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".ffn_routed_norm.weight", (size_t)L, m.latent_norm, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_up.weight", H, L, m.up_proj, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_up_shexp.weight", I, H, m.shared_w1, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_down_shexp.weight", H, I, m.shared_w2, err)) return false;

        m.gguf_src       = &src;
        m.gguf_up_exps   = bpref + ".ffn_up_exps.weight";
        m.gguf_down_exps = bpref + ".ffn_down_exps.weight";
        const GgufTensorInfo* tu = src.find(m.gguf_up_exps);
        const GgufTensorInfo* td = src.find(m.gguf_down_exps);
        if (!tu || !td) { err = "missing GGUF routed expert tensors for " + bpref; return false; }

        NcQuantType q1 = tu->qtype;
        NcQuantType q2 = td->qtype;
        if (q1 == NcQuantType::MXFP4_BLK && q2 == NcQuantType::MXFP4_BLK) {
            m.is_kquant = false;
            m.w1_qtype  = NcQuantType::MXFP4_OCP;
            m.w2_qtype  = NcQuantType::MXFP4_OCP;
            m.eb = eb;
            m.eb.raw_w1 = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2 = (size_t)L * nc_qtype_row_bytes(q2, I);
        } else if (nc_qtype_is_kquant(q1) && nc_qtype_is_kquant(q2)) {
            m.is_kquant = true;
            m.w1_qtype  = q1;
            m.w2_qtype  = q2;
            m.eb = ExpertBytes{};
            m.eb.raw_w1    = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2    = (size_t)L * nc_qtype_row_bytes(q2, I);
            m.eb.w1_packed = (m.eb.raw_w1 + 15u) & ~size_t(15);
            m.eb.w2_packed = (m.eb.raw_w2 + 15u) & ~size_t(15);
            kquant_expert_count += E;
        } else {
            err = "unsupported GGUF expert quant pair (" + std::string(nc_qtype_name(q1)) + ", " +
                  std::string(nc_qtype_name(q2)) + ") in " + bpref;
            return false;
        }

        m.slices.assign((size_t)E, HostExpertSlice{});
        for (int e = 0; e < E; ++e) {
            m.slices[(size_t)e].fmt = m.is_kquant ? ExpertFmt::KQUANT : ExpertFmt::MXFP4;
            m.slices[(size_t)e].nbytes = m.eb.total();
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    bool gguf_load_moe_dense_only(GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true) {
        return gguf_load_moe_dense_only(gguf, g, bpref, cfg, m, err, wide_shortcut);
    }

    bool gguf_read_one_expert(const MoeLayerWeights& m, int e, const NcConfig& cfg,
                              uint8_t* dst, std::string& err) const {
        const NcGgufDir& src = m.gguf_src ? *m.gguf_src : gguf;
        if (m.is_kquant) {
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, dst, m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, dst + m.eb.w1_packed, m.eb.raw_w2, err)) return false;
            return true;
        } else {
            std::vector<uint8_t> r1(m.eb.raw_w1), r2(m.eb.raw_w2);
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, r1.data(), m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, r2.data(), m.eb.raw_w2, err)) return false;
            nc_dq::convert_mxfp4_blk_to_ocp(r1.data(), dst, dst + m.eb.w1_packed,
                                            cfg.expert_hidden_dim, cfg.expert_latent_dim);
            nc_dq::convert_mxfp4_blk_to_ocp(r2.data(),
                                            dst + m.eb.w1_packed + m.eb.w1_scale,
                                            dst + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed,
                                            cfg.expert_latent_dim, cfg.expert_hidden_dim);
            return true;
        }
    }

    bool gguf_load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                      int slots, int promote_thresh, std::string& err,
                                      PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                      const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        std::vector<int> exp_order((size_t)E);
        std::iota(exp_order.begin(), exp_order.end(), 0);
        if (hot_counts) {
            std::stable_sort(exp_order.begin(), exp_order.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        }
        m.vram_slots = std::min(slots, E);
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, E - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= E) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(exp_order, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        m.lru_clock = 1;

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * m.eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * m.eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            sl.w1_off = cur_off;
            sl.s1_off = cur_off + m.eb.w1_packed;
            sl.w2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale;
            sl.s2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed;
            cur_off = (cur_off + m.eb.total() + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0) m.host_arena.reset(nc_alloc_arena(cur_off));

        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        if (cur_off > 0) {
            std::vector<std::string> terrs((size_t)n_thr);
            std::vector<std::thread> threads;
            threads.reserve((size_t)n_thr);
            for (int t = 0; t < n_thr; ++t) {
                threads.emplace_back([&, t]() {
                    for (int e = t; e < E; e += n_thr) {
                        if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, m.host_arena.get() + m.slices[(size_t)e].w1_off, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
            for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }
        }

        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, m.eb), m.host_w1_p(e), m.eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string lerr;
                            if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, m.eb), stage.data(),
                                             (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, m.eb), stage.data(),
                                         (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }

    void run_dsa_mixer(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int pos_start, int T,
                       const uint8_t* x_q8_pre = nullptr, const NcSharedRows<DsaCache>* sh = nullptr) {
        // sh: rows of several conversations, each with its own cache and position; `c` and `pos_start` are those of the first
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        const __nv_bfloat16* p_q  = g.d_dsa_q;
        const __nv_bfloat16* p_k  = g.d_dsa_k;
        const __nv_bfloat16* p_v  = g.d_dsa_v;
        const __nv_bfloat16* p_ik = g.d_idx_k;
        const __nv_bfloat16* p_iw = g.d_idx_w;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (d.fused_in_mode == 4 || d.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(d.w_fused_in.qtype) || nc_qtype_is_kquant(d.wv.qtype) || nc_qtype_is_kquant(d.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (d.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_v  = p_k  + kv_dim;
                p_ik = p_v  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_5_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else if (d.fused_in_mode == 4) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_ik = p_k  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_4_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, d.wq, g.d_dsa_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wk, g.d_dsa_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.idx_wk, g.d_idx_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        if (sh) {
            for (int r = 0; r < sh->n; ++r)
                nc_kv_cache_append(p_k + (size_t)sh->at[r] * kv_dim, p_v + (size_t)sh->at[r] * kv_dim, sh->of[r]->k_cache, sh->of[r]->v_cache,
                                   sh->pos[r], sh->rows(r), cfg.head_dim, g.stream, sh->of[r]->kv_type);
        } else nc_kv_cache_append(p_k, p_v, c.k_cache, c.v_cache, pos_start, T, cfg.head_dim, g.stream, c.kv_type);
        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_dim, cfg.dsa_norm_eps, g.stream);
        if (sh) {
            for (int r = 0; r < sh->n; ++r)
                nc_idx_k_cache_append(g.d_idx_kn + (size_t)sh->at[r] * idx_k_dim, sh->of[r]->idx_k_cache, sh->pos[r], sh->rows(r), idx_k_dim, g.stream);
        } else nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache, pos_start, T, idx_k_dim, g.stream);

        const int32_t* sparse_ptr = nullptr;
        bool sparse[NC_MAX_SHARED] = {}, any_sparse = !sh && pos_start + T > cfg.dsa_topk;
        for (int r = 0; sh && r < sh->n; ++r) any_sparse |= sparse[r] = sh->pos[r] + sh->rows(r) > cfg.dsa_topk;
        if (any_sparse) {
            if (d.fused_in_mode == 0) {
                nc_linear(g.cublas, x_in, d.idx_w_proj, g.d_idx_w, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            }
            uint8_t* idxq_q8 = (T <= 6 && nc_qtype_is_kquant(d.idx_wq_b.qtype)) ? g.d_act_q8 : nullptr;
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T, cfg.dim, cfg.dsa_norm_eps, g.stream, idxq_q8);
            nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T, g.d_fp8_deq, g.stream, idxq_q8, g.d_act_q8, g.fp8_deq_elems);
            const int idx_q_stride = cfg.dsa_n_heads * cfg.dsa_head_dim;
            // Shorter contexts fit more rows in the same scratch memory.
            const int fit = (int)std::min<int64_t>(1024, (int64_t)g.idx_score_elems / (pos_start + T) / 64 * 64);
            const int tile = T > GpuCtx::IDX_TILE ? std::max(GpuCtx::IDX_TILE, fit) : GpuCtx::IDX_TILE;
            for (int r = 0; sh && r < sh->n; ++r) if (sparse[r])
                nc_dsa_indexer_topk(g.d_idx_q + (size_t)sh->at[r] * idx_q_stride, p_iw + (size_t)sh->at[r] * idx_w_dim, sh->of[r]->idx_k_cache,
                                    g.d_idx_scores, g.d_idx_topk + (size_t)sh->at[r] * cfg.dsa_topk, sh->pos[r], sh->rows(r),
                                    cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk, g.stream, g.d_idx_topk_scratch, nc_expert_tc_ok(g.sm_version));
            for (int t0 = 0; !sh && t0 < T; t0 += tile) {
                const int tc = std::min(tile, T - t0);
                nc_dsa_indexer_topk(g.d_idx_q + (size_t)t0 * idx_q_stride,
                                    p_iw + (size_t)t0 * idx_w_dim,
                                    c.idx_k_cache,
                                    g.d_idx_scores,
                                    g.d_idx_topk + (size_t)t0 * cfg.dsa_topk,
                                    pos_start + t0, tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                    g.stream, g.d_idx_topk_scratch, nc_expert_tc_ok(g.sm_version));
            }
            sparse_ptr = g.d_idx_topk;
        }

        const int mqa_max_kv = sparse_ptr ? cfg.dsa_topk : (pos_start + T);
        const bool mqa_uses_merge = (cfg.head_dim != 256 || (cfg.n_heads & 15) != 0) || (T == 1 && mqa_max_kv >= 512);
        uint8_t* wo_q8 = (T == 1 && mqa_uses_merge && nc_qtype_is_kquant(d.wo.qtype)) ? g.d_act_q8 : nullptr;
        if (sh) {
            for (int r = 0; r < sh->n; ++r) {
                DsaCache& cr = *sh->of[r];
                nc_mqa_attention(p_q + (size_t)sh->at[r] * q_dim, cr.k_cache, cr.v_cache, sparse[r] ? g.d_idx_topk + (size_t)sh->at[r] * cfg.dsa_topk : nullptr,
                                 cfg.dsa_topk, g.d_dsa_o + (size_t)sh->at[r] * q_dim, g.d_attn_split_o, g.d_attn_split_ml,
                                 sh->pos[r], sh->rows(r), cfg.n_heads, cfg.head_dim, g.stream, nullptr, cr.kv_type,
                                 nc_tc_ok(g.sm_version) || nc_expert_tc_ok(g.sm_version));
            }
        } else nc_mqa_attention(p_q, c.k_cache, c.v_cache, sparse_ptr, cfg.dsa_topk,
                         g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                         pos_start, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8, c.kv_type,
                         nc_tc_ok(g.sm_version) || nc_expert_tc_ok(g.sm_version));
        nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T, g.d_fp8_deq, g.stream, wo_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    void run_gdp_mixer(GpuCtx& g, const GdpWeights& w, GdpState& st, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T,
                       const uint8_t* x_q8_pre = nullptr, const NcSharedRows<GdpState>* sh = nullptr) {
        // sh: rows of several conversations, each with its own state; `st` is that of the first
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        const __nv_bfloat16* p_q = g.d_gdp_q;
        const __nv_bfloat16* p_k = g.d_gdp_k;
        const __nv_bfloat16* p_v = g.d_gdp_v;
        const __nv_bfloat16* p_g = g.d_gdp_gate;
        const __nv_bfloat16* p_d = g.d_gdp_decay;
        const __nv_bfloat16* p_b = g.d_gdp_beta;

        const bool rec = record_gdp_hist && (T <= 6) && (st.ssm_hist != nullptr);
        const bool rows = !rec && nc_gdp_conv_rows_ok(dq, dk, dv, dg, dd, db, T);  // long chunks: convolve straight from the fused rows
        int sq = dq, sk = dk, sv = dv;
        __nv_bfloat16 *q_c = g.d_gdp_q_c, *k_c = g.d_gdp_k_c, *v_c = g.d_gdp_v_c;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (w.fused_in_mode == 5 || w.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(w.w_fused_in.qtype) || nc_qtype_is_kquant(w.wv.qtype) || nc_qtype_is_kquant(w.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (w.fused_in_mode == 6) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_v = p_k + dk;
                p_g = p_v + dv;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else if (rows) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_v = p_k + dk;
                sq = sk = sv = dq + dk + dv + dg + dd + db;
                q_c = g.d_gdp_q;  // unused without the split, and clear of the fused rows in the shared work area
                k_c = g.d_gdp_k;
                v_c = g.d_gdp_v;
                nc_gdp_tail_cols(p_v + dv, sq, g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            } else {
                nc_split_6_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else if (w.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_g = p_k + dk;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_5_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, w.wq, g.d_gdp_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wk, g.d_gdp_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wo_gate, g.d_gdp_gate, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_decay, g.d_gdp_decay, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_beta, g.d_gdp_beta, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        g_prof.mark("GDP: linear in", g.stream);
        if (rows) nc_gdp_conv_rows(p_q, q_c, st.q_conv, w.q_conv1d, dq, sq, p_k, k_c, st.k_conv, w.k_conv1d, dk, sk, p_v, v_c, st.v_conv, w.v_conv1d, dv, sv, T, g.stream);
        else if (sh) {
            for (int r = 0; r < sh->n; ++r) {
                GdpState& s = *sh->of[r];
                const size_t o = (size_t)sh->at[r];
                nc_gdp_conv1d_silu_qkv(p_q + o * dq, g.d_gdp_q_c + o * dq, s.q_conv, w.q_conv1d, dq,
                                       p_k + o * dk, g.d_gdp_k_c + o * dk, s.k_conv, w.k_conv1d, dk,
                                       p_v + o * dv, g.d_gdp_v_c + o * dv, s.v_conv, w.v_conv1d, dv, sh->rows(r), g.stream,
                                       rec ? s.q_conv_hist + o * dq * 3 : nullptr,
                                       rec ? s.k_conv_hist + o * dk * 3 : nullptr,
                                       rec ? s.v_conv_hist + o * dv * 3 : nullptr);
            }
        }
        else nc_gdp_conv1d_silu_qkv(p_q, g.d_gdp_q_c, st.q_conv, w.q_conv1d, dq,
                               p_k, g.d_gdp_k_c, st.k_conv, w.k_conv1d, dk,
                               p_v, g.d_gdp_v_c, st.v_conv, w.v_conv1d, dv,
                               T, g.stream,
                               rec ? st.q_conv_hist : nullptr,
                               rec ? st.k_conv_hist : nullptr,
                               rec ? st.v_conv_hist : nullptr);

        g_prof.mark("GDP: convolution", g.stream);
        static const int env_wy_min_t = []() {
            const char* e = std::getenv("STRATA_NC_GDP_WY_MIN_T");
            return (e && *e) ? std::atoi(e) : -1;
        }();
        // After warp-vectorized k_gdp_recurrence_warp128x8, register-resident recurrence beats chunked WY
        // on Turing/Ampere/Ada up through 1024-token chunks (+5.0% pp512, +1.0% pp4096 on RTX 3090).
        const int wy_min_t = (env_wy_min_t >= 0) ? env_wy_min_t : (g.sm_version >= 90 ? 512 : 2048);
        const bool use_wy = (T >= wy_min_t && !rec && g.d_gdp_wy != nullptr &&
                             cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
                             cfg.gdp_num_householder == 3);
        if (sh) {
            const int dout = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim;
            const size_t ssm_n = (size_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;
            for (int r = 0; r < sh->n; ++r) {
                const size_t o = (size_t)sh->at[r];
                GdpState& s = *sh->of[r];
                nc_gdp_recurrence(q_c + o * dq, k_c + o * dk, v_c + o * dv, p_d + o * dd, p_b + o * db,
                                  w.A_log, w.dt_bias, s.ssm, g.d_gdp_o + o * dout,
                                  sh->rows(r), cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                                  cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream, rec ? s.ssm_hist + o * ssm_n : nullptr, cfg.is_gguf, cfg.gdp_hh_outer);
            }
        } else if (!use_wy ||
            !nc_gdp_wy_prefill(g.cublas, g.d_gdp_wy, g.gdp_wy_bytes,
                               q_c, k_c, v_c,
                               p_d, p_b, w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                               T, cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, g.stream,
                               cfg.is_gguf, cfg.gdp_hh_outer)) {
            nc_gdp_recurrence(q_c, k_c, v_c,
                              p_d, p_b,
                              w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                              T, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                              cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
                              rec ? st.ssm_hist : nullptr, cfg.is_gguf, cfg.gdp_hh_outer);
        }

        g_prof.mark("GDP: recurrence", g.stream);
        uint8_t* onorm_q8 = (T <= 6 && nc_qtype_is_kquant(w.wo.qtype)) ? g.d_act_q8 : nullptr;
        nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            T, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream, onorm_q8);

        nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream, onorm_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    struct MoeDispatchPlan {
        int  n_gpu_tasks = 0;
        int  n_gpu_groups = 0;
        int  n_peer_tasks = 0;
        int  n_peer_groups = 0;
        int  pkt_slot = -1;
        int  peer_pkt_slot = -1;
        int  grp_pkt_slot = -1;
        int  peer_grp_pkt_slot = -1;
        int  peer_out_slot = -1;
        int  cpu_slot = -1;
        int  n_pre = -1;  // >= 0: cold_pcie comes through the pump, the first n_pre entries were copied ahead
        uint32_t peer_wait_seq = 0;
        bool use_grouped_gpu = false;
        bool use_task_pkt = false;
        bool use_group_pkt = false;
        bool use_peer_group_pkt = false;
        bool cpu_async_started = false;
        int v_mode = 0;       // experts in VRAM: 0 by row, 1 by column, 2 by column and turned to rows in batches of slots
        int v_count = 1;      // v_mode 1: most tokens in one group
        std::vector<int> v_first;  // v_mode 2: first group of each batch, then the number of groups
        std::vector<CpuExpertGroup> cpu_groups;
        std::vector<std::pair<int, std::vector<std::pair<int32_t, float>>>> cold_pcie;
        std::vector<int> promote_candidates;
        uint64_t pre_chunk_lru = 0;
    };

    static size_t single_d2h_ids_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(int32_t)) + 63u) & ~63u;
    }
    static size_t single_d2h_wts_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(float)) + 63u) & ~63u;
    }

    // Commit completed async copy_stream LRU promotion batch (non-blocking poll, zero g.stream stall!)
    void commit_moe_promotions(MoeLayerWeights& m) {
        if (m.promo_in_flight && m.promo_ev != nullptr && cudaEventQuery(m.promo_ev) == cudaSuccess) {
            for (int pi = 0; pi < m.promo_count; ++pi) {
                int c = m.promo_cands[pi];
                int sl = m.promo_slots[pi];
                m.expert_to_slot[(size_t)c] = sl;
                m.slot_to_expert[(size_t)sl] = c;
                m.slot_last_use[(size_t)sl]  = ++m.lru_clock;
            }
            m.promo_in_flight = false;
            m.promo_count = 0;
        }
    }

    // Fewer GPU launches per expert layer when writing (T <= SINGLE_D2H_MAX_T). Bits: 1 CPU results added inside the norm,
    // 2 router results written straight to host memory, 4 sums cleared by the convert step, 8 task lists uploaded by the shader.
    static int merge_steps() {
        static const int v = nc_env_int("STRATA_MERGE_STEPS", 15);
        return v;
    }

    // Phase 1 (100% async, ZERO host sync!): queue router + latent down_proj + D2H copies + ev_router
    void queue_moe_router(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* shortcut_in, int T,
                          const uint8_t* shortcut_q8 = nullptr) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        // Host-side; inside a --cuda-graph capture the caller commits before the graph launch (a capture may not query events).
        if (!capturing) commit_moe_promotions(m);

        const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.d_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        const bool to_host = single_d2h && (merge_steps() & 2) != 0;  // these three are only read by the host
        const bool clear_here = single_d2h && (merge_steps() & 4) != 0;
        uint8_t* r_out = to_host ? g.h_router_d2h : g.d_router_d2h;
        int32_t* d_tids = single_d2h ? reinterpret_cast<int32_t*>(r_out) : g.d_topk_ids;
        float*   d_twts = single_d2h ? reinterpret_cast<float*>(r_out + ids_b) : g.d_topk_wts;
        float*   d_latf = single_d2h ? reinterpret_cast<float*>(r_out + ids_b + wts_b) : g.d_latent_in_f32;

        nc_linear_f32(g.cublas, shortcut_in, m.gate, g.d_router_logits, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        nc_moe_router_topk(g.d_router_logits, m.router_biases, d_tids, d_twts,
                           T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream);
        nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* lat_q8_out = (T <= 6 && m.is_kquant) ? g.d_moe_lat_q8 : nullptr;
        nc_bf16_to_f32(g.d_latent_in, d_latf, (int64_t)T * L, g.stream, lat_q8_out, L, clear_here ? g.d_latent_accum : nullptr);

        if (to_host) {
        } else if (single_d2h) {
            cudaMemcpyAsync(g.h_router_d2h, g.d_router_d2h, ids_b + wts_b + (size_t)T * (size_t)L * sizeof(float),
                            cudaMemcpyDeviceToHost, g.stream);
        } else if (g.d2h_stream && T >= 1024 && !capturing) {
            // These buffers are next written by the following layer's router, which is queued after the host waited for ev_router.
            cudaEventRecord(g.ev_router_gpu, g.stream);
            cudaStreamWaitEvent(g.d2h_stream, g.ev_router_gpu, 0);
            cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.d2h_stream);
            cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, g.d2h_stream);
            cudaMemcpyAsync(g.h_latent_in, g.d_latent_in_f32, (size_t)T * L * sizeof(float), cudaMemcpyDeviceToHost, g.d2h_stream);
            cudaEventRecord(g.ev_router, g.d2h_stream);
            cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * L * sizeof(float), g.stream);
            return;
        } else {
            cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
            cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            cudaMemcpyAsync(g.h_latent_in, g.d_latent_in_f32, (size_t)T * L * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
        }
        // Inside a --cuda-graph capture the event must be an external node, or the host wait below would not see it.
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        cudaEventRecord(g.ev_router, g.stream);
#else
        cudaEventRecordWithFlags(g.ev_router, g.stream, capturing ? cudaEventRecordExternal : cudaEventRecordDefault);
#endif
        if (!clear_here) cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * L * sizeof(float), g.stream);
    }

    // Queue shared FFN (independent of router output; runs on GPU while CPU syncs ev_router!)
    void queue_moe_shared(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* ffn_in, __nv_bfloat16* shared_out, int T,
                          const uint8_t* ffn_q8 = nullptr) {
        const int I = cfg.expert_hidden_dim;
        nc_linear(g.cublas, ffn_in, m.shared_w1, g.d_shared_inter, T, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* sh_q8 = (T <= 6 && nc_qtype_is_kquant(m.shared_w2.qtype)) ? g.d_act_q8 : nullptr;
        nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * I, cfg.clamp_scale, g.stream, sh_q8, I);
        nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, shared_out, T, g.d_fp8_deq, g.stream, sh_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    // Phase 2: sync ONLY ev_router (GPU is busy with mixer + shared FFN!), build plan, kick off CPU pool + single H2D packet
    void sync_and_dispatch_moe(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                               int T, bool overlap_cpu, int promote_thresh, NcStats& stats,
                               MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        cudaEventSynchronize(g.ev_router);
        const auto t_plan = std::chrono::steady_clock::now();
        // STRATA_LEND: lent copies serve only writing passes (T < 32 uses the writing set; v_mode 2 needs a slot).
        const bool use_lent = lend.writing && T < 32 && !m.lent.empty();
        long long& lent_hits = lend.hits;

        plan.cpu_groups.clear();
        plan.cold_pcie.clear();
        plan.promote_candidates.clear();
        plan.pre_chunk_lru = m.lru_clock;
        plan.n_gpu_tasks = 0;
        plan.n_gpu_groups = 0;
        plan.n_peer_tasks = 0;
        plan.n_peer_groups = 0;
        plan.pkt_slot = -1;
        plan.peer_pkt_slot = -1;
        plan.grp_pkt_slot = -1;
        plan.peer_grp_pkt_slot = -1;
        plan.peer_out_slot = -1;
        plan.cpu_slot = -1;
        plan.n_pre = -1;
        plan.peer_wait_seq = 0;
        plan.use_grouped_gpu = (T > 1);
        plan.use_task_pkt = (!plan.use_grouped_gpu && K <= GpuTaskPacket::MAX_K);
        plan.use_group_pkt = false;
        plan.use_peer_group_pkt = false;

        const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        const int32_t* h_tids = single_d2h ? reinterpret_cast<const int32_t*>(g.h_router_d2h) : g.h_topk_ids;
        const float*   h_twts = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b) : g.h_topk_wts;
        const float*   h_latf = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b + wts_b) : g.h_latent_in;

        if (T <= GpuCtx::SINGLE_D2H_MAX_T && promote_thresh > 0 && !m.expert_hits.empty()) {
            if ((m.heat_rows / 128u) != ((m.heat_rows + (uint64_t)T) / 128u)) {
                for (auto& h : m.expert_hits) h >>= 1;
            }
            m.heat_rows += (uint64_t)T;
        }

        if (!plan.use_grouped_gpu) {
            int gcnt = 0;
            int pcnt = 0;
            const int pkt_slot = g.task_pkt_cur;
            GpuTaskPacket* hp = plan.use_task_pkt ? (g.h_task_pkt + pkt_slot) : nullptr;
            if (plan.use_task_pkt) {
                g.task_pkt_cur = (pkt_slot + 1) % GpuCtx::TASK_PKT_RING;
                plan.pkt_slot = pkt_slot;
            }
            GpuTaskPacket* pp = nullptr;
            if (peer.active() && plan.use_task_pkt) {
                const int pslot_pkt = peer.task_pkt_cur;
                peer.task_pkt_cur = (pslot_pkt + 1) % PeerCtx::TASK_PKT_RING;
                plan.peer_pkt_slot = pslot_pkt;
                pp = peer.h_task_pkt + pslot_pkt;
            }
            for (int k = 0; k < K; ++k) {
                int e = h_tids[k];
                if (e < 0 || e >= E) continue;
                float wt = h_twts[k];
                stats.total_expert_lookups++;
                m.expert_hits[(size_t)e]++;
                if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                if ((size_t)e < m.heat.size()) m.heat[(size_t)e] += heat_w;
                int slot = m.expert_to_slot[(size_t)e];
                const uint8_t* lent = (slot < 0 && use_lent) ? m.lent[(size_t)e] : nullptr;   // STRATA_LEND
                int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                            ? m.peer_expert_to_slot[(size_t)e] : -1;
                if (slot >= 0 || lent) {
                    stats.vram_expert_hits++;
                    const uint8_t* xb = lent ? lent : m.gpu_slot_base(slot, m.eb);
                    if (lent) ++lent_hits; else m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                    const uint8_t* xs1 = xb + m.eb.w1_packed;
                    const uint8_t* xw2 = xs1 + m.eb.w1_scale;
                    const uint8_t* xs2 = xw2 + m.eb.w2_packed;
                    if (hp) {
                        hp->w1_ptrs[gcnt] = xb;
                        hp->s1_ptrs[gcnt] = xs1;
                        hp->w2_ptrs[gcnt] = xw2;
                        hp->s2_ptrs[gcnt] = xs2;
                        hp->tok_idx[gcnt] = 0;
                        hp->weights[gcnt] = wt;
                    } else {
                        g.h_w1_ptrs[gcnt] = xb;
                        g.h_s1_ptrs[gcnt] = xs1;
                        g.h_w2_ptrs[gcnt] = xw2;
                        g.h_s2_ptrs[gcnt] = xs2;
                        g.h_task_tok[gcnt] = 0;
                        g.h_task_wt[gcnt]  = wt;
                    }
                    ++gcnt;
                } else if (pslot >= 0) {
                    stats.peer_expert_hits++;
                    if (pp) {
                        pp->w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        pp->s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        pp->w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        pp->s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        pp->tok_idx[pcnt] = 0;
                        pp->weights[pcnt] = wt;
                    } else {
                        peer.h_w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        peer.h_s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        peer.h_w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        peer.h_s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        peer.h_task_tok[pcnt] = 0;
                        peer.h_task_wt[pcnt]  = wt;
                    }
                    ++pcnt;
                } else {
                    stats.cpu_expert_misses++;
                    CpuExpertGroup cg;
                    cg.fmt       = m.slices[(size_t)e].fmt;
                    cg.w1_qtype  = m.w1_qtype;
                    cg.w2_qtype  = m.w2_qtype;
                    cg.w1_packed = m.host_w1_p(e);
                    cg.w1_scale  = m.host_w1_s(e);
                    cg.w2_packed = m.host_w2_p(e);
                    cg.w2_scale  = m.host_w2_s(e); cg.w2_cols = m.w2_cols;
                    cg.count     = 1;
                    cg.token_idx[0] = 0;
                    cg.weight[0]    = wt;
                    plan.cpu_groups.push_back(cg);
                    if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        (int)m.expert_hits[(size_t)e] >= promote_thresh) {
                        plan.promote_candidates.push_back(e);
                    }
                }
            }
            plan.n_gpu_tasks = gcnt;
            plan.n_peer_tasks = pcnt;
            if (gcnt > 0) {
                if (hp) {
                    if (merge_steps() & 8) upload_small(g.d_task_pkt + pkt_slot, hp, sizeof(GpuTaskPacket), g.stream);
                    else cudaMemcpyAsync(g.d_task_pkt + pkt_slot, hp, sizeof(GpuTaskPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else {
                    cudaMemcpyAsync(g.d_w1_ptrs, g.h_w1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s1_ptrs, g.h_s1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_w2_ptrs, g.h_w2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s2_ptrs, g.h_s2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)gcnt * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)gcnt * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                }
            }
        } else {
            const bool can_grp_pkt = (T <= GpuCtx::SINGLE_D2H_MAX_T && T * K <= GpuGroupPacket::MAX_TASKS && g.h_group_pkt != nullptr);
            if (!can_grp_pkt) {
                if (g.h2d_groups_pending) {
                    cudaEventSynchronize(g.ev_h2d_groups);
                    g.h2d_groups_pending = false;
                }
                if (peer.active() && peer.h2d_groups_pending) {
                    cudaSetDevice(peer.dev_id);
                    cudaEventSynchronize(peer.ev_h2d_groups);
                    peer.h2d_groups_pending = false;
                    cudaSetDevice(g.dev_id);
                }
            }
            for (int e = 0; e < E; ++e) {
                gpu_buckets[(size_t)e].clear();
                if (peer.active()) peer_buckets[(size_t)e].clear();
                cpu_buckets[(size_t)e].clear();
            }
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    int e = h_tids[t * K + k];
                    if (e < 0 || e >= E) continue;
                    float wt = h_twts[t * K + k];
                    stats.total_expert_lookups++;
                    if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                    if ((size_t)e < m.heat.size()) m.heat[(size_t)e] += heat_w;
                    int slot = m.expert_to_slot[(size_t)e];
                    const bool lent = slot < 0 && use_lent && m.lent[(size_t)e];   // STRATA_LEND
                    int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                                ? m.peer_expert_to_slot[(size_t)e] : -1;
                    if (slot >= 0 || lent) {
                        stats.vram_expert_hits++;
                        if (lent) ++lent_hits; else m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                        gpu_buckets[(size_t)e].push_back({t, wt});
                    } else if (pslot >= 0) {
                        stats.peer_expert_hits++;
                        peer_buckets[(size_t)e].push_back({t, wt});
                    } else {
                        stats.cpu_expert_misses++;
                        cpu_buckets[(size_t)e].push_back({t, wt});
                        if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                            (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT)) {
                            m.expert_hits[(size_t)e]++;
                        }
                    }
                }
            }
            if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0) {
                const int max_cands = (T >= 32) ? MoeLayerWeights::MAX_PROMO_BATCH : 1;
                std::vector<std::pair<uint32_t, int>> hot;
                hot.reserve(32);
                const uint32_t min_h = (uint32_t)promote_thresh;
                for (int e = 0; e < E; ++e) {
                    if (!cpu_buckets[(size_t)e].empty() && m.expert_to_slot[(size_t)e] < 0 &&
                        (m.peer_expert_to_slot.empty() || m.peer_expert_to_slot[(size_t)e] < 0) &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        m.expert_hits[(size_t)e] >= min_h) {
                        hot.push_back({m.expert_hits[(size_t)e], e});
                    }
                }
                if ((int)hot.size() > max_cands) {
                    std::partial_sort(hot.begin(), hot.begin() + max_cands, hot.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    hot.resize((size_t)max_cands);
                } else {
                    std::sort(hot.begin(), hot.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                for (const auto& kv : hot) plan.promote_candidates.push_back(kv.second);
            }
            const bool mxfp4_tc_shape = (!m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4 &&
                                         (cfg.expert_latent_dim & 31) == 0 && (cfg.expert_hidden_dim & 31) == 0);
            const size_t base_gpu_g = (cfg.expert_latent_dim > 1024) ? 4 : 8;
            plan.v_mode = !m.v_cols ? 0 : T < 64 ? 1 : 2;
            const size_t max_gpu_g  = plan.v_mode == 1 ? (size_t)8 : (T >= 32 && nc_expert_tc_ok(g.sm_version) && mxfp4_tc_shape) ? (size_t)nc_expert_group_size() : base_gpu_g;
            const size_t max_peer_g = (T >= 32 && peer.active() && nc_tc_ok(peer.sm_version) && mxfp4_tc_shape) ? 64 : base_gpu_g;

            GpuGroupPacket* hgp = nullptr;
            GpuGroupPacket* php = nullptr;
            if (can_grp_pkt) {
                const int gslot = g.group_pkt_cur;
                g.group_pkt_cur = (gslot + 1) % GpuCtx::GROUP_PKT_RING;
                plan.grp_pkt_slot = gslot;
                plan.use_group_pkt = true;
                hgp = g.h_group_pkt + gslot;
                if (peer.active() && peer.h_group_pkt != nullptr) {
                    const int pslot_g = peer.group_pkt_cur;
                    peer.group_pkt_cur = (pslot_g + 1) % PeerCtx::GROUP_PKT_RING;
                    plan.peer_grp_pkt_slot = pslot_g;
                    plan.use_peer_group_pkt = true;
                    php = peer.h_group_pkt + pslot_g;
                }
            }
            GpuExpertGroup* g_grps_dst = hgp ? hgp->groups  : g.h_groups;
            int32_t*        g_toks_dst = hgp ? hgp->tok_idx : g.h_task_tok;
            float*          g_wts_dst  = hgp ? hgp->weights : g.h_task_wt;
            GpuExpertGroup* p_grps_dst = php ? php->groups  : peer.h_groups;
            int32_t*        p_toks_dst = php ? php->tok_idx : peer.h_task_tok;
            float*          p_wts_dst  = php ? php->weights : peer.h_task_wt;

            int tok_off = 0, grp_cnt = 0;
            int p_tok_off = 0, p_grp_cnt = 0;
            const bool use_pcie_cold =
                (T >= g.cold_stage_min_t) && g.cold_stage_slots > 0 && nc_expert_tc_ok(g.sm_version) &&
                !m.slices.empty() &&
                (m.slices[0].fmt == ExpertFmt::MXFP4 || m.slices[0].fmt == ExpertFmt::KQUANT);
            const bool use_pump = use_pcie_cold && pump.on() && !m.is_kquant;
            std::vector<uint8_t> to_link;
            std::vector<int> late;  // needed on the GPU but not copied ahead
            if (use_pump) {
                to_link.assign((size_t)E, 0);
                std::vector<std::pair<int, uint32_t>> rest;
                if (m.posted_valid) for (int e : m.posted) to_link[(size_t)e] = 1;
                for (int e = 0; e < E; ++e)
                    if (!to_link[(size_t)e] && !cpu_buckets[(size_t)e].empty()) rest.push_back({e, (uint32_t)cpu_buckets[(size_t)e].size()});
                if (m.posted_valid) {
                    std::sort(rest.begin(), rest.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
                    double used = 0.0;
                    for (auto& c : rest) {
                        const double us = cpu_scale * cpu_cost(c.second);
                        if (used + us > m.cpu_budget_us && us > 0.5 * g.cold_copy_us) late.push_back(c.first);
                        else { used += us; cpu_pred_us += cpu_cost(c.second); }
                    }
                    std::sort(late.begin(), late.end());
                } else {
                    double unused = 0.0;
                    late = split_cold(g, rest, cpu_free_us(m, T), 0.0, unused);
                    for (auto& c : rest) if (!std::binary_search(late.begin(), late.end(), c.first)) cpu_pred_us += cpu_cost(c.second);
                }
                for (int e : late) to_link[(size_t)e] = 1;
                prefetch_ahead(g, (m.mix_us + SHARED_US + EXPERTS_US) * T);
                m.cold_prev.assign((size_t)E, 0);
                for (int e = 0; e < E; ++e) m.cold_prev[(size_t)e] = (uint32_t)(cpu_buckets[(size_t)e].size() + gpu_buckets[(size_t)e].size());
                m.cold_prev_T = T;
                m.cold_prev_call = call_seq;
            }
            auto add_gpu_expert = [&](int e) {
                const auto& gb = gpu_buckets[(size_t)e];
                if (!gb.empty()) {
                    int slot = m.expert_to_slot[(size_t)e];
                    const uint8_t* xb = slot >= 0 ? m.gpu_slot_base(slot, m.eb) : m.lent[(size_t)e];   // a lent copy only while writing (v_mode < 2)
                    for (size_t i = 0; i < gb.size(); i += max_gpu_g) {
                        int c = (int)std::min<size_t>(max_gpu_g, gb.size() - i);
                        GpuExpertGroup grp;
                        grp.w1_packed  = xb;
                        grp.w1_scale   = xb + m.eb.w1_packed;
                        grp.w2_packed  = plan.v_mode == 2 ? g.d_w2_rows + (size_t)(slot % g.cold_stage_slots) * (m.eb.w2_packed + m.eb.w2_scale) : xb + m.eb.w1_packed + m.eb.w1_scale;
                        grp.w2_scale   = grp.w2_packed + m.eb.w2_packed;
                        grp.tok_offset = tok_off;
                        grp.count      = c;
                        if (c > plan.v_count) plan.v_count = c;
                        g_grps_dst[grp_cnt++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g_toks_dst[tok_off + j] = gb[i + j].first;
                            g_wts_dst[tok_off + j]  = gb[i + j].second;
                        }
                        tok_off += c;
                    }
                }
            };
            plan.v_count = 1;
            plan.v_first.clear();
            if (plan.v_mode == 2) {  // in slot order: a batch of slots next to each other is turned at once
                for (int s = 0; s < m.vram_slots; ++s) {
                    if (s % g.cold_stage_slots == 0) plan.v_first.push_back(grp_cnt);
                    if (m.slot_to_expert[(size_t)s] >= 0) add_gpu_expert(m.slot_to_expert[(size_t)s]);
                }
                plan.v_first.push_back(grp_cnt);
            }
            for (int e = 0; e < E; ++e) {
                if (plan.v_mode != 2) add_gpu_expert(e);
                if (peer.active()) {
                    const auto& pb = peer_buckets[(size_t)e];
                    if (!pb.empty()) {
                        int pslot = m.peer_expert_to_slot[(size_t)e];
                        for (size_t i = 0; i < pb.size(); i += max_peer_g) {
                            int c = (int)std::min<size_t>(max_peer_g, pb.size() - i);
                            GpuExpertGroup grp;
                            grp.w1_packed  = m.peer_w1_p(pslot, m.eb);
                            grp.w1_scale   = m.peer_w1_s(pslot, m.eb);
                            grp.w2_packed  = m.peer_w2_p(pslot, m.eb);
                            grp.w2_scale   = m.peer_w2_s(pslot, m.eb);
                            grp.tok_offset = p_tok_off;
                            grp.count      = c;
                            p_grps_dst[p_grp_cnt++] = grp;
                            for (int j = 0; j < c; ++j) {
                                p_toks_dst[p_tok_off + j] = pb[i + j].first;
                                p_wts_dst[p_tok_off + j]  = pb[i + j].second;
                            }
                            p_tok_off += c;
                        }
                    }
                }
                auto& cb = cpu_buckets[(size_t)e];
                if (!cb.empty() && !(use_pump && to_link[(size_t)e])) {
                    if (use_pcie_cold && !use_pump && cb.size() >= g.cold_min_tok && (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT)) {
                        plan.cold_pcie.push_back({e, std::move(cb)});
                    } else {
                        for (size_t i = 0; i < cb.size(); i += 8) {
                            int c = (int)std::min<size_t>(8, cb.size() - i);
                            CpuExpertGroup cg;
                            cg.fmt       = m.slices[(size_t)e].fmt;
                            cg.w1_qtype  = m.w1_qtype;
                            cg.w2_qtype  = m.w2_qtype;
                            cg.w1_packed = m.host_w1_p(e);
                            cg.w1_scale  = m.host_w1_s(e);
                            cg.w2_packed = m.host_w2_p(e);
                            cg.w2_scale  = m.host_w2_s(e); cg.w2_cols = m.w2_cols;
                            cg.count     = c;
                            for (int j = 0; j < c; ++j) {
                                cg.token_idx[j] = cb[i + j].first;
                                cg.weight[j]    = cb[i + j].second;
                            }
                            plan.cpu_groups.push_back(cg);
                        }
                    }
                }
            }
            plan.n_pre = 0;
            if (use_pump) {
                if (m.posted_valid) for (int e : m.posted) plan.cold_pcie.push_back({e, std::move(cpu_buckets[(size_t)e])});
                plan.n_pre = (int)plan.cold_pcie.size();
                for (int e : late) plan.cold_pcie.push_back({e, std::move(cpu_buckets[(size_t)e])});
                m.posted_valid = false;
            }
            plan.n_gpu_tasks = tok_off;
            plan.n_gpu_groups = grp_cnt;
            plan.n_peer_tasks = p_tok_off;
            plan.n_peer_groups = p_grp_cnt;
            if (grp_cnt > 0) {
                if (hgp) {
                    if (merge_steps() & 8) upload_small(g.d_group_pkt + plan.grp_pkt_slot, hgp, sizeof(GpuGroupPacket), g.stream);
                    else cudaMemcpyAsync(g.d_group_pkt + plan.grp_pkt_slot, hgp, sizeof(GpuGroupPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else {
                    upload_small(g.d_groups, g.h_groups, (size_t)grp_cnt * sizeof(GpuExpertGroup), g.stream);
                    upload_small(g.d_task_tok, g.h_task_tok, (size_t)tok_off * sizeof(int32_t), g.stream);
                    upload_small(g.d_task_wt, g.h_task_wt, (size_t)tok_off * sizeof(float), g.stream);
                    cudaEventRecord(g.ev_h2d_groups, g.stream);
                    g.h2d_groups_pending = true;
                }
            }
        }

        // Launch Peer GPU experts asynchronously (100% parallel with GPU0 mixer+shared+hot MoE & CPU AVX2!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int islot = peer.in_ring_cur;
            peer.in_ring_cur = (islot + 1) % PeerCtx::RING;
            const int oslot = peer.out_ring_cur;
            peer.out_ring_cur = (oslot + 1) % PeerCtx::RING;
            plan.peer_out_slot = oslot;

            // Ensure GPU0 has finished reading oslot from 4 layers ago (0 us in practice, 100% race-free!)
            if (peer.out_ring_busy[oslot]) {
                cudaEventSynchronize(peer.main_read_ev[oslot]);
                peer.out_ring_busy[oslot] = false;
            }
            cudaSetDevice(peer.dev_id);
            if (peer.in_ring_busy[islot]) {
                cudaEventSynchronize(peer.in_h2d_ev[islot]);
                peer.in_ring_busy[islot] = false;
            }
            uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(peer.h_latent_in_ring[islot]);
            nc_f32_to_bf16_cpu(h_latf, dst_bf16, (size_t)n_lat);

            cudaMemsetAsync(peer.d_latent_accum, 0, (size_t)n_lat * sizeof(float), peer.stream);
            cudaMemcpyAsync(peer.d_latent_in, peer.h_latent_in_ring[islot], (size_t)n_lat * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, peer.stream);
            cudaEventRecord(peer.in_h2d_ev[islot], peer.stream);
            peer.in_ring_busy[islot] = true;

            if (!plan.use_grouped_gpu) {
                const uint8_t* const* pp_w1 = peer.d_w1_ptrs;
                const uint8_t* const* pp_s1 = peer.d_s1_ptrs;
                const uint8_t* const* pp_w2 = peer.d_w2_ptrs;
                const uint8_t* const* pp_s2 = peer.d_s2_ptrs;
                const int32_t*        pp_tk = peer.d_task_tok;
                const float*          pp_wt = peer.d_task_wt;
                if (plan.use_task_pkt && plan.peer_pkt_slot >= 0) {
                    cudaMemcpyAsync(peer.d_task_pkt + plan.peer_pkt_slot,
                                    peer.h_task_pkt + plan.peer_pkt_slot,
                                    sizeof(GpuTaskPacket), cudaMemcpyHostToDevice, peer.stream);
                    pp_w1 = peer.d_task_pkt[plan.peer_pkt_slot].w1_ptrs;
                    pp_s1 = peer.d_task_pkt[plan.peer_pkt_slot].s1_ptrs;
                    pp_w2 = peer.d_task_pkt[plan.peer_pkt_slot].w2_ptrs;
                    pp_s2 = peer.d_task_pkt[plan.peer_pkt_slot].s2_ptrs;
                    pp_tk = peer.d_task_pkt[plan.peer_pkt_slot].tok_idx;
                    pp_wt = peer.d_task_pkt[plan.peer_pkt_slot].weights;
                } else {
                    int pcnt = plan.n_peer_tasks;
                    cudaMemcpyAsync(peer.d_w1_ptrs, peer.h_w1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s1_ptrs, peer.h_s1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_w2_ptrs, peer.h_w2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s2_ptrs, peer.h_s2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)pcnt * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)pcnt * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                }
                if (m.is_kquant) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                        pp_w1, pp_w2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_moe_lat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                } else {
                    nc_mxfp4_experts_gpu_batched(
                        peer.d_latent_in, pp_w1, pp_s1, pp_w2, pp_s2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                }
            } else {
                const GpuExpertGroup* p_grps = peer.d_groups;
                const int32_t*        p_toks = peer.d_task_tok;
                const float*          p_wts  = peer.d_task_wt;
                if (plan.use_peer_group_pkt && plan.peer_grp_pkt_slot >= 0) {
                    cudaMemcpyAsync(peer.d_group_pkt + plan.peer_grp_pkt_slot,
                                    peer.h_group_pkt + plan.peer_grp_pkt_slot,
                                    sizeof(GpuGroupPacket), cudaMemcpyHostToDevice, peer.stream);
                    p_grps = peer.d_group_pkt[plan.peer_grp_pkt_slot].groups;
                    p_toks = peer.d_group_pkt[plan.peer_grp_pkt_slot].tok_idx;
                    p_wts  = peer.d_group_pkt[plan.peer_grp_pkt_slot].weights;
                } else {
                    cudaMemcpyAsync(peer.d_groups, peer.h_groups, (size_t)plan.n_peer_groups * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)plan.n_peer_tasks * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)plan.n_peer_tasks * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                    cudaEventRecord(peer.ev_h2d_groups, peer.stream);
                    peer.h2d_groups_pending = true;
                }
                if (m.is_kquant) {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                        p_grps, plan.n_peer_groups, plan.n_peer_tasks,
                        p_toks, p_wts, peer.d_moe_inter,
                        peer.d_moe_lat_q8, peer.d_moe_glat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                } else {
                    nc_mxfp4_experts_gpu_grouped(
                        peer.d_latent_in, p_grps, plan.n_peer_groups,
                        p_toks, p_wts, peer.d_moe_inter, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream,
                        (T >= 32 && nc_tc_ok(peer.sm_version) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4));
                }
            }
            if (peer_direct_signal) {
                plan.peer_wait_seq = ++peer.seq;
                nc_peer_copy_and_signal(peer.d_latent_accum, peer.d_latent_out_peer[oslot], n_lat,
                                        peer.d_blocks_finished, peer.d_done_flag_peer, plan.peer_wait_seq,
                                        peer.stream);
            } else {
                cudaMemcpyAsync(peer.h_latent_out_ring[oslot], peer.d_latent_accum, (size_t)n_lat * sizeof(float),
                                cudaMemcpyDeviceToHost, peer.stream);
                cudaEventRecord(peer.done_ev, peer.stream);
            }
            cudaSetDevice(g.dev_id);
        }

        plan.cpu_async_started = false;
        if (!plan.cpu_groups.empty()) {
            const int cslot = g.cpu_ring_cur;
            g.cpu_ring_cur = (cslot + 1) % GpuCtx::CPU_OUT_RING;
            if (g.cpu_ring_busy[cslot]) {
                cudaEventSynchronize(g.cpu_ring_ev[cslot]);
                g.cpu_ring_busy[cslot] = false;
            }
            plan.cpu_slot = cslot;
            float* h_cpu = g.h_latent_cpu_ring[cslot];
            std::memset(h_cpu, 0, (size_t)T * L * sizeof(float));
            if (overlap_cpu) {
                cpu_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                             h_latf, h_cpu, T, L,
                                             cfg.expert_hidden_dim, cfg.clamp_scale);
                plan.cpu_async_started = true;
            }
        }
        if (g_prof.mode == 3 && T >= 1024) {
            auto& t = g_prof.by_layer[(size_t)g_prof.layer & 63];
            ++t.n;
            t.plan += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_plan).count();
            t.pred += 1e-3 * cpu_scale * cpu_pred_us;
            t.groups += (double)plan.cpu_groups.size();
            t.cold += (double)plan.cold_pcie.size();
        }
    }

    // Phase 3: run GPU routed experts, merge CPU cold experts, latent RMSNorm -> up_proj, async LRU promotion
    // ---- Adaptive placement: trade rarely used GPU experts for host experts the current text uses more ----
    const bool   adapt_on = nc_env_int("STRATA_ADAPT", 0) != 0;
    const double adapt_gain = nc_env_int("STRATA_ADAPT_GAIN_PPM", 10000) * 1e-6;  // least extra uses per token that justify a swap
    const int    adapt_every = nc_env_int("STRATA_ADAPT_EVERY", 128);             // also while writing, every N tokens (0 = never)
    const float  adapt_decode_w = (float)nc_env_int("STRATA_ADAPT_DECODE_W", 16); // weight of a written token against a read one
    float heat_w = 1.0f;
    int   adapt_since = 0;

    float* d_draft_p = nullptr;                                        // confidence of a draft, for nc_top1_prob_f32
    const float mtp_min_p = (float)nc_env_int("STRATA_MTP_MIN_P", 0) / 100.0f;  // drafts below this probability (in %) are not tried
    const bool  mtp_log = nc_env_int("STRATA_MTP_LOG", 0) != 0;
    int         mtp_checked = 0;

    // Every layer with experts, the draft head's last.
    std::vector<MoeLayerWeights*> moe_layers() {
        std::vector<MoeLayerWeights*> v;
        for (auto& bw : blocks) if (bw.spec.ffn == FfnKind::MOE) v.push_back(&bw.moe);
        if (!mtp.moe.expert_to_slot.empty()) v.push_back(&mtp.moe);
        return v;
    }

    void heat_begin(int T) {  // before each chunk or written token
        if (!adapt_on) return;
        heat_w = T >= 32 ? 1.0f : adapt_decode_w;
        const float keep = T >= 32 ? (float)std::exp(-(double)T / 16384.0) : 1.0f;
        for (MoeLayerWeights* mp : moe_layers()) {
            MoeLayerWeights& m = *mp;
            if (m.heat.empty()) m.heat.assign(m.expert_to_slot.size(), 0.0f);
            if (keep < 1.0f) { for (float& h : m.heat) h *= keep; m.heat_T *= keep; }
            m.heat_T += (double)T * heat_w;
        }
    }

    // One expert as in the model file -> as kept in RAM
    static bool turn_host_w2(const MoeLayerWeights& m, const NcConfig& cfg, uint8_t* expert, std::vector<uint8_t>& tmp) {
        if (!m.w2_cols) return true;
        uint8_t* w2 = expert + m.eb.w1_packed + m.eb.w1_scale;
        tmp.assign(w2, w2 + m.eb.w2_packed + m.eb.w2_scale);
        CpuMxfp4Pool::to_cols(tmp.data(), tmp.data() + m.eb.w2_packed, w2, w2 + m.eb.w2_packed, cfg.expert_latent_dim, cfg.expert_hidden_dim);
        return true;
    }

    struct SwapBatch { MoeLayerWeights* m; std::vector<std::pair<int, int>> sw; };  // {promoted, victim}, one layer, at most cold_stage_slots
    // The swaps worth making now, in batches. -1: a layer has copies posted for its next chunk (the pump is not idle).
    int plan_swaps(const GpuCtx& g, std::vector<SwapBatch>& batches, double& uses, double& hit0, double& hit1) {
        int n_swaps = 0;
        uses = hit0 = hit1 = 0.0;
        for (MoeLayerWeights* mp : moe_layers()) {
            MoeLayerWeights& m = *mp;
            if (m.heat.empty() || m.heat_T <= 0.0 || m.is_kquant || m.vram_slots <= 0) continue;
            if (m.posted_valid) return -1;
            std::vector<int> in, out;
            for (int e = 0; e < (int)m.heat.size(); ++e) {
                uses += m.heat[(size_t)e];
                if (m.slices[(size_t)e].fmt != ExpertFmt::MXFP4) continue;
                if (m.expert_to_slot[(size_t)e] >= 0) { out.push_back(e); hit0 += m.heat[(size_t)e]; hit1 += m.heat[(size_t)e]; }
                else in.push_back(e);
            }
            std::sort(in.begin(), in.end(), [&](int a, int b) { return m.heat[(size_t)a] > m.heat[(size_t)b]; });
            std::sort(out.begin(), out.end(), [&](int a, int b) { return m.heat[(size_t)a] < m.heat[(size_t)b]; });
            for (size_t i = 0; i < std::min(in.size(), out.size()); ++i) {
                const double gain = (double)m.heat[(size_t)in[i]] - (double)m.heat[(size_t)out[i]];
                if (gain <= adapt_gain * m.heat_T) break;
                if (batches.empty() || batches.back().m != &m || (int)batches.back().sw.size() >= g.cold_stage_slots) batches.push_back({&m, {}});
                batches.back().sw.push_back({in[i], out[i]});
                hit1 += gain;
                ++n_swaps;
            }
        }
        return n_swaps;
    }

    // Every swapped expert must match the model file, on the GPU and in RAM (STRATA_ADAPT_VERIFY=1). The GPU must be idle.
    void verify_swaps(const std::vector<SwapBatch>& batches, const NcConfig& cfg) const {
        int ok = 0, bad = 0;
        for (const SwapBatch& b : batches) {
            const MoeLayerWeights& m = *b.m;
            std::vector<uint8_t> ref(m.eb.total()), got(m.eb.total()), tmp;
            for (auto& p : b.sw) for (int e : {p.first, p.second}) {
                std::string lerr;
                const int slot = m.expert_to_slot[(size_t)e];
                const bool want_gpu = e == p.first;
                if (slot >= 0) cudaMemcpy(got.data(), m.gpu_slot_base(slot, m.eb), m.eb.total(), cudaMemcpyDeviceToHost);
                else std::memcpy(got.data(), m.host_w1_p(e), m.eb.total());
                const bool good = (slot >= 0) == want_gpu && (slot < 0 || m.slot_to_expert[(size_t)slot] == e) &&
                                  gguf_read_one_expert(m, e, cfg, ref.data(), lerr) && ((slot >= 0 && !m.v_cols) || turn_host_w2(m, cfg, ref.data(), tmp)) && ref == got;
                good ? ++ok : ++bad;
            }
        }
        std::fprintf(stderr, "[adapt] verify: %d match the model file, %d differ\n", ok, bad);
    }

    // Needs an idle pump. The victim's bytes go to the host place the promoted expert leaves, so RAM use stays the same.
    // may_wait: the swaps can be copied while the model writes (STRATA_ADAPT_ASYNC), instead of now.
    void adapt_placement(GpuCtx& g, const NcConfig& cfg, const char* why, bool may_wait = false) {
        if (!adapt_on || g.cold_stage_slots <= 0) return;
        if (may_wait && mover.swaps_on) { mover_plan(g, cfg, why); return; }
        // Swaps in flight are committed before planning: a plan made before their commit could pick a victim they move to RAM
        // (its slot is then -1, and the table writes land before the vector). The staging buffers and the copy stream are ours then.
        mover_finish(g, cfg);
        std::vector<SwapBatch> batches;
        double uses = 0.0, hit0 = 0.0, hit1 = 0.0;
        const int n_swaps = plan_swaps(g, batches, uses, hit0, hit1);
        if (n_swaps <= 0) return;
        const auto t0 = std::chrono::steady_clock::now();
        cudaStreamSynchronize(g.stream);
        constexpr int LANES_ALL = GpuCtx::COLD_STAGE_BUFS / 2;
        const int LANES = lend.writing ? 1 : LANES_ALL;   // while lending, buffers 2 and up hold experts
        const SwapBatch* busy[LANES_ALL] = {};
        auto finish = [&](int l) {
            const SwapBatch* b = busy[l];
            if (!b) return;
            busy[l] = nullptr;
            MoeLayerWeights& m = *b->m;
            const size_t eb = m.eb.total();
            cudaEventSynchronize(g.ev_cold_compute[2 * l + 1]);
            std::vector<std::array<size_t, 3>> jobs;
            for (size_t i = 0; i < b->sw.size(); ++i) jobs.push_back({(size_t)m.host_w1_p(b->sw[i].first), (size_t)(g.h_cold_stage[2 * l] + i * eb), eb});
            nc_par_memcpy(jobs);
            for (auto& p : b->sw) {
                const int slot = m.expert_to_slot[(size_t)p.second];
                std::swap(m.slices[(size_t)p.first], m.slices[(size_t)p.second]);
                m.expert_to_slot[(size_t)p.second] = -1;
                m.expert_to_slot[(size_t)p.first] = slot;
                m.slot_to_expert[(size_t)slot] = p.first;
                m.slot_last_use[(size_t)slot] = ++m.lru_clock;
            }
        };
        for (size_t k = 0; k < batches.size(); ++k) {
            const int l = (int)(k % LANES), in = 2 * l + 1;
            finish(l);
            const SwapBatch& b = batches[k];
            MoeLayerWeights& m = *b.m;
            const size_t eb = m.eb.total();
            const size_t w1b = m.eb.w1_packed + m.eb.w1_scale, w2b = m.eb.w2_packed + m.eb.w2_scale;
            const int L = cfg.expert_latent_dim, I = cfg.expert_hidden_dim;
            for (size_t i = 0; i < b.sw.size(); ++i) {
                const uint8_t* slot = m.gpu_slot_base(m.expert_to_slot[(size_t)b.sw[i].second], m.eb);
                if (m.w2_cols == m.v_cols) { cudaMemcpyAsync(g.h_cold_stage[2 * l] + i * eb, slot, eb, cudaMemcpyDeviceToHost, g.stream); continue; }
                uint8_t* turned = g.d_cold_stage[2 * l] + i * eb + w1b;
                nc_mxfp4_w2_turn(turned, 0, slot + w1b, 0, 1, L, I, true, g.stream);
                cudaMemcpyAsync(g.h_cold_stage[2 * l] + i * eb, slot, w1b, cudaMemcpyDeviceToHost, g.stream);
                cudaMemcpyAsync(g.h_cold_stage[2 * l] + i * eb + w1b, turned, w2b, cudaMemcpyDeviceToHost, g.stream);
            }
            {
                std::vector<std::array<size_t, 3>> jobs;   // experts in unpinned memory go through the pinned staging buffer
                for (size_t i = 0; i < b.sw.size(); ++i) {
                    if (m.host_pinned(b.sw[i].first)) cudaMemcpyAsync(g.d_cold_stage[in] + i * eb, m.host_w1_p(b.sw[i].first), eb, cudaMemcpyHostToDevice, g.copy_stream);
                    else jobs.push_back({(size_t)(g.h_cold_stage[in] + i * eb), (size_t)m.host_w1_p(b.sw[i].first), eb});
                }
                if (!jobs.empty()) nc_par_memcpy(jobs);
                if (jobs.size() == b.sw.size()) cudaMemcpyAsync(g.d_cold_stage[in], g.h_cold_stage[in], b.sw.size() * eb, cudaMemcpyHostToDevice, g.copy_stream);
                else for (const auto& j : jobs) cudaMemcpyAsync(g.d_cold_stage[in] + (j[0] - (size_t)g.h_cold_stage[in]), (const void*)j[0], eb, cudaMemcpyHostToDevice, g.copy_stream);
            }
            cudaEventRecord(g.ev_cold_copy[in], g.copy_stream);
            cudaStreamWaitEvent(g.stream, g.ev_cold_copy[in], 0);
            for (size_t i = 0; i < b.sw.size(); ++i) {
                uint8_t* slot = m.gpu_slot_base(m.expert_to_slot[(size_t)b.sw[i].second], m.eb);
                const uint8_t* from = g.d_cold_stage[in] + i * eb;
                cudaMemcpyAsync(slot, from, m.w2_cols != m.v_cols ? w1b : eb, cudaMemcpyDeviceToDevice, g.stream);
                if (m.w2_cols != m.v_cols) nc_mxfp4_w2_turn(slot + w1b, 0, from + w1b, 0, 1, L, I, false, g.stream);
            }
            cudaEventRecord(g.ev_cold_compute[in], g.stream);
            busy[l] = &b;
        }
        for (int l = 0; l < LANES; ++l) finish(l);
        std::fprintf(stderr, "[adapt] %s: %d swaps in %.0f ms, GPU share of recent expert use %.1f%% -> %.1f%%\n", why, n_swaps,
                     1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), 100.0 * hit0 / uses, 100.0 * hit1 / uses);
        if (nc_env_int("STRATA_ADAPT_VERIFY", 0)) { cudaStreamSynchronize(g.stream); verify_swaps(batches, cfg); }
    }

    // ---- STRATA_ADAPT_ASYNC=1: swaps chosen after a prompt (and while writing) are copied while the model writes ----
    // The first token no longer waits for them. A helper thread copies each victim from VRAM to a free place in RAM and each promoted
    // expert to a staging buffer in VRAM, on their own streams. Between two passes the engine commits a finished batch: one copy inside
    // VRAM on the main stream (after the passes that still read the victim) and a table update. The promoted expert's old place in RAM
    // becomes free. Nothing a pass in flight reads is changed: the victim stays in its slot and the promoted expert in its place until
    // the commit, and the CPU is idle between passes. Any pass of 32 tokens or more first finishes the batches in flight and drops
    // the rest, so reading runs as before.
    struct FillItem { MoeLayerWeights* m; int e; int s; };   // expert e of layer m into lent place s
    struct MoverLane {
        int state = 0;          // 0 free, 1 handed to the thread, 2 copies queued
        bool fill = false;      // a batch of lent copies (STRATA_LEND) instead of swaps
        std::vector<FillItem> items;
        std::vector<uint8_t*> dst;
        SwapBatch b;
        std::vector<const uint8_t*> vsrc, src;   // victim in VRAM, promoted expert in RAM
        std::vector<char> src_pinned;
        std::vector<std::pair<uint8_t*, bool>> place;   // victims' new places in RAM, pinned or not
        int buf = 0;            // staging buffer in VRAM (and its pinned twin in RAM)
        cudaEvent_t ev_d2h = nullptr, ev_h2d = nullptr;
    };
    struct Mover {
        bool on = false;
        GpuCtx* g = nullptr;
        cudaStream_t d2h = nullptr;
        static constexpr int LANES = 2;
        MoverLane lane[LANES];
        std::deque<SwapBatch> todo;
        std::deque<std::vector<FillItem>> fills;               // STRATA_LEND
        bool swaps_on = false;                                 // STRATA_ADAPT_ASYNC
        bool last_fill = false;                                // alternate swaps and fills when both wait
        std::vector<std::pair<uint8_t*, bool>> free_places;   // {place, pinned}
        uint8_t* spare = nullptr;
        size_t spare_bytes = 0;
        std::thread th;
        std::mutex mu;
        std::condition_variable cv;
        bool stop = false;
        // the job being worked through, for the log
        std::string why;
        int job_swaps = 0, job_passes = 0, job_done = 0;
        std::chrono::steady_clock::time_point job_t0;
        double hit0 = 0, hit1 = 0;
    } mover;
    // Calls with a pass of 32 tokens or more in progress (also while another conversation writes in their gaps). A count, not a
    // flag: two conversations' prompts take turns at chunk gaps, and the one that started first may end first.
    int reading_now = 0;

    // ---- STRATA_LEND=1: the reading buffers' VRAM holds extra experts while the model writes ----
    // Every buffer whose size follows the chunk length (streams, activations, the shared work area, router and latent buffers) lives in one
    // block, the reading set. A twin for passes of up to 256 rows, the writing set, is allocated next to it. A pass of fewer than 32 tokens
    // points the engine at the writing set; nothing then reads or writes the block or the copy-ahead buffers 2 and up, and they hold copies of
    // the hottest experts that are in RAM. Their RAM copies stay where they are, so a prompt only drops the copies: it waits for the GPU and
    // the copies in flight, clears the table and points back at the reading set.
    struct Lend {
        bool on = false, writing = false, need_plan = false;
        std::vector<void**> at;                  // the GpuCtx fields of both sets
        std::vector<void*> ptr_read, ptr_write;
        uint8_t* block = nullptr;
        size_t block_bytes = 0, write_bytes = 0;
        std::vector<uint8_t*> slot;              // lent places, one expert each
        std::vector<std::pair<MoeLayerWeights*, int>> owner;   // expert copied there, or on its way ({nullptr, -1}: free)
        std::vector<int> free_slots;
        int n_block = 0, n_stage = 0;
        double drop_ms = 0.0; int drops = 0, dropped = 0;
        long long hits = 0;                      // expert uses served from a lent copy
        long long filled = 0, plans = 0;         // copies made, plans made
    } lend;

    bool lend_wanted(const NcEngineOpts& opts, int n_gpus) const {
        if (!nc_env_int("STRATA_LEND", 0)) return false;
        const bool ok = n_gpus == 1 && opts.peer_device < 0 && !opts.elastic && !opts.load_mtp && opts.promote_thresh <= 0 && is_gguf &&
                        nc_env_int("STRATA_MXFP4_ONLY", 0) && nc_env_int("STRATA_SHARE_SCRATCH", 1) && !seg_graphs_on && opts.max_chunk >= 1024;
        if (!ok) std::fprintf(stderr, "[nc]   STRATA_LEND: needs one GPU, GGUF with STRATA_MXFP4_ONLY=1, no MTP, peer, --elastic, promotion or --cuda-graph; off\n");
        return ok;
    }

    // The fields of one set and their offsets in its block, for passes of up to t rows. The work area part repeats the layout of the
    // shared work area in load().
    static size_t layout_rows(GpuCtx& g, const NcConfig& c, size_t t, bool mx_only, std::vector<std::pair<void**, size_t>>& at) {
        constexpr size_t B = sizeof(__nv_bfloat16);
        const size_t H = (size_t)c.dim, R = (size_t)c.num_residuals, L = (size_t)c.expert_latent_dim, I = (size_t)c.expert_hidden_dim,
                     K = (size_t)c.num_experts_per_tok;
        size_t off = 0;
        auto put = [&](auto*& p, size_t bytes) { at.push_back({reinterpret_cast<void**>(&p), off}); off += (bytes + 4095) & ~(size_t)4095; };
        put(g.d_streams, t * R * H * sizeof(float));
        put(g.d_emb_in, t * H * B); put(g.d_normed, t * H * B); put(g.d_shortcut, t * H * B); put(g.d_mixer_out, t * H * B);
        put(g.d_ffn_in, t * H * B); put(g.d_ffn_out, t * H * B); put(g.d_shared_out, t * H * B); put(g.d_routed_out, t * H * B);
        put(g.d_final_h, t * H * B);
        put(g.d_router_logits, t * (size_t)c.num_experts * sizeof(float));
        put(g.d_topk_ids, t * K * sizeof(int32_t)); put(g.d_topk_wts, t * K * sizeof(float));
        put(g.d_latent_in, t * L * B); put(g.d_latent_in_f32, t * L * sizeof(float)); put(g.d_latent_accum, t * L * sizeof(float));
        put(g.d_latent_cpu_in, t * L * sizeof(float)); put(g.d_latent_normed, t * L * B);
        put(g.d_moe_lat_q8, t * nc_act_img_col_bytes((int)L));
        // the shared work area: groups that run one after another start at the same offset
        const size_t gdp_fused_dim = (size_t)(c.gdp_q_dim() + c.gdp_k_dim() + c.gdp_v_dim() + c.gdp_o_dim() + c.gdp_n_v_heads + c.gdp_n_v_heads * c.gdp_num_householder);
        const size_t dsa_fused_dim = (size_t)(c.n_heads * c.head_dim + 2 * c.n_kv_heads * c.head_dim + c.dsa_head_dim + c.dsa_n_heads);
        const size_t w0 = off;
        size_t end = off;
        auto grp = [&] { end = std::max(end, off); off = w0; };
        put(g.d_gdp_fused, gdp_fused_dim * B);
        put(g.d_gdp_q_c, t * c.gdp_q_dim() * B); put(g.d_gdp_k_c, t * c.gdp_k_dim() * B); put(g.d_gdp_v_c, t * c.gdp_v_dim() * B);
        off = std::max(off, w0 + ((t * gdp_fused_dim * B + 4095) & ~(size_t)4095));
        put(g.d_gdp_q, t * c.gdp_q_dim() * B); put(g.d_gdp_k, t * c.gdp_k_dim() * B); put(g.d_gdp_v, t * c.gdp_v_dim() * B);
        put(g.d_gdp_gate, t * c.gdp_o_dim() * B); put(g.d_gdp_decay, t * c.gdp_n_v_heads * B);
        put(g.d_gdp_beta, t * c.gdp_n_v_heads * c.gdp_num_householder * B);
        put(g.d_gdp_o, t * c.gdp_o_dim() * B); put(g.d_gdp_onorm, t * c.gdp_o_dim() * B);
        grp();
        put(g.d_dsa_fused, t * dsa_fused_dim * B);
        put(g.d_dsa_q, t * c.n_heads * c.head_dim * B); put(g.d_dsa_k, t * c.head_dim * B); put(g.d_dsa_v, t * c.head_dim * B);
        put(g.d_dsa_o, t * c.n_heads * c.head_dim * B);
        put(g.d_idx_qin, t * H * B); put(g.d_idx_q, t * c.dsa_n_heads * c.dsa_head_dim * B);
        put(g.d_idx_k, t * c.dsa_head_dim * B); put(g.d_idx_kn, t * c.dsa_head_dim * B); put(g.d_idx_w, t * c.dsa_n_heads * B);
        put(g.d_idx_topk, t * c.dsa_topk * sizeof(int32_t));
        put(g.d_attn_split_o, std::max<size_t>(t, 64) * c.n_heads * c.head_dim * sizeof(float));
        put(g.d_attn_split_ml, std::max<size_t>(t, 64) * c.n_heads * 2 * sizeof(float));
        grp();
        put(g.d_dense_inter, t * c.hidden_dim * B);
        grp();
        put(g.d_shared_inter, t * I * B);
        grp();
        put(g.d_moe_inter, (mx_only ? std::min<size_t>(t * K, 16384) : t * K) * I * B);
        grp();
        return end;
    }

    bool lend_alloc_rows(GpuCtx& g, const NcConfig& c, int Tmax, std::string& err) {
        const bool mx_only = nc_env_int("STRATA_MXFP4_ONLY", 0) && nc_expert_tc_ok(g.sm_version);
        std::vector<std::pair<void**, size_t>> rd, wr;
        lend.block_bytes = layout_rows(g, c, (size_t)Tmax, mx_only, rd);
        lend.write_bytes = layout_rows(g, c, 256, mx_only, wr);
        uint8_t* rb = g.dev_alloc<uint8_t>(lend.block_bytes, err);
        uint8_t* wb = rb ? g.dev_alloc<uint8_t>(lend.write_bytes, err) : nullptr;
        if (!rb || !wb) return false;
        lend.block = rb;
        for (size_t i = 0; i < rd.size(); ++i) {
            lend.at.push_back(rd[i].first);
            lend.ptr_read.push_back(rb + rd[i].second);
            lend.ptr_write.push_back(wb + wr[i].second);
            *rd[i].first = rb + rd[i].second;
        }
        lend.on = true;
        return true;
    }

    // After loading: cut the block and the copy-ahead buffers 2 and up into places. Buffers 0 and 1 stay for the copies made while writing.
    void lend_setup(GpuCtx& g) {
        if (!lend.on) return;
        if (!mover.on || g.cold_stage_slots <= 0) { std::fprintf(stderr, "[nc]   STRATA_LEND: needs the copy-ahead buffers; off\n"); lend.on = false; return; }
        const size_t eb = max_eb_total;
        for (size_t o = 0; o + eb <= lend.block_bytes; o += eb) lend.slot.push_back(lend.block + o);
        lend.n_block = (int)lend.slot.size();
        for (int b = Mover::LANES; b < GpuCtx::COLD_STAGE_BUFS; ++b)
            for (int i = 0; i < g.cold_stage_slots; ++i) lend.slot.push_back(g.d_cold_stage[b] + (size_t)i * eb);
        lend.n_stage = (int)lend.slot.size() - lend.n_block;
        lend.owner.assign(lend.slot.size(), {nullptr, -1});
        for (int i = (int)lend.slot.size() - 1; i >= 0; --i) lend.free_slots.push_back(i);
        for (MoeLayerWeights* mp : moe_layers()) mp->lent.assign(mp->expert_to_slot.size(), nullptr);
        std::fprintf(stderr, "[nc]   STRATA_LEND: %d places for experts while writing (%d in the reading set of %.0f MiB, %d in copy-ahead buffers), "
                     "writing set %.0f MiB\n", (int)lend.slot.size(), lend.n_block, (double)lend.block_bytes / (1 << 20), lend.n_stage,
                     (double)lend.write_bytes / (1 << 20));
    }

    void lend_apply(bool writing) {
        const auto& v = writing ? lend.ptr_write : lend.ptr_read;
        for (size_t i = 0; i < lend.at.size(); ++i) *lend.at[i] = v[i];
        lend.writing = writing;
    }

    void lend_release(int s) {   // the place is free; the caller made sure no pass reads it any more
        auto& o = lend.owner[(size_t)s];
        if (o.first) o.first->lent[(size_t)o.second] = nullptr;
        o = {nullptr, -1};
        lend.free_slots.push_back(s);
    }

    // Which experts deserve the places: the hottest ones in RAM over all layers. Places of experts that dropped out are freed at once
    // (the GPU is idle between passes); missing ones are queued for copying.
    void lend_plan(GpuCtx& g) {
        lend.need_plan = false;
        if (!mover.fills.empty()) return;
        const size_t N = lend.slot.size();
        // STRATA_LEND_KEEP: a copy stays while its heat is at least this share of the coldest wanted one (fewer copies over the link)
        static const double keep = std::max(0.0, std::min(1.0, nc_env_int("STRATA_LEND_KEEP_PCT", 50) / 100.0));
        static const int bmax = std::max(1, std::min(g.cold_stage_slots, nc_env_int("STRATA_LEND_BATCH", 4)));
        struct C { float h; MoeLayerWeights* m; int e; };
        std::vector<C> cand;
        for (MoeLayerWeights* mp : moe_layers()) {
            MoeLayerWeights& m = *mp;
            if (m.heat.empty() || m.lent.empty()) continue;
            for (int e = 0; e < (int)m.heat.size(); ++e)
                if (m.expert_to_slot[(size_t)e] < 0 && m.heat[(size_t)e] > 0.0f && m.slices[(size_t)e].fmt == ExpertFmt::MXFP4) cand.push_back({m.heat[(size_t)e], &m, e});
        }
        auto hotter = [](const C& a, const C& b) { return a.h > b.h; };
        if (cand.size() > N) {
            std::nth_element(cand.begin(), cand.begin() + (ptrdiff_t)N, cand.end(), hotter);
            cand.resize(N);
        }
        std::sort(cand.begin(), cand.end(), hotter);
        const float cut = cand.size() >= N && !cand.empty() ? cand.back().h : 0.0f;
        std::map<std::pair<MoeLayerWeights*, int>, int> owned;   // copies held or on their way
        for (size_t s = 0; s < N; ++s) {
            auto& o = lend.owner[s];
            if (!o.first) continue;
            MoeLayerWeights& m = *o.first;
            const bool mapped = m.lent[(size_t)o.second] != nullptr;
            if (mapped && (m.expert_to_slot[(size_t)o.second] >= 0 || m.heat[(size_t)o.second] < keep * cut)) { lend_release((int)s); continue; }
            owned[o] = 1;
        }
        std::vector<C> add;
        for (auto& c : cand) {
            if ((int)add.size() >= (int)lend.free_slots.size()) break;
            if (!owned.count({c.m, c.e})) add.push_back(c);
        }
        std::stable_sort(add.begin(), add.end(), [](const C& a, const C& b) { return a.m < b.m; });   // one layer per batch
        std::vector<FillItem> batch;
        for (auto& c : add) {
            const int s = lend.free_slots.back();
            lend.free_slots.pop_back();
            lend.owner[(size_t)s] = {c.m, c.e};
            if (!batch.empty() && (batch.back().m != c.m || (int)batch.size() >= bmax)) { mover.fills.push_back(std::move(batch)); batch.clear(); }
            batch.push_back({c.m, c.e, s});
            ++lend.filled;
        }
        ++lend.plans;
        if (!batch.empty()) mover.fills.push_back(std::move(batch));
    }

    // A prompt comes: every lent copy goes. Waits for the GPU and the copies in flight (the caller already finished the mover's lanes).
    void lend_drop(GpuCtx& g) {
        const auto t0 = std::chrono::steady_clock::now();
        cudaStreamSynchronize(g.stream);
        cudaStreamSynchronize(g.copy_stream);
        int n = 0;
        for (size_t s = 0; s < lend.slot.size(); ++s) if (lend.owner[s].first) { lend_release((int)s); ++n; }
        mover.fills.clear();
        lend_apply(false);
        const double ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        lend.drop_ms += ms; ++lend.drops; lend.dropped += n;
        std::fprintf(stderr, "[lend] prompt: %d lent experts dropped in %.2f ms\n", n, ms);
    }

    bool place_pinned(const uint8_t* p) {
        if (mover.spare && p >= mover.spare && p < mover.spare + mover.spare_bytes) return true;
        for (MoeLayerWeights* mp : moe_layers())
            if (mp->host_arena && p >= mp->host_arena.get() && p < mp->host_arena.get() + mp->host_arena_bytes) return mp->arena_pinned;
        return false;
    }

    bool mover_start(GpuCtx& g, const NcConfig& cfg, std::string& err) {
        const bool swaps = adapt_on && nc_env_int("STRATA_ADAPT_ASYNC", 1);
        if ((!swaps && !lend.on) || g.cold_stage_slots <= 0) return true;
        size_t eb = 0;
        for (MoeLayerWeights* mp : moe_layers()) {
            const MoeLayerWeights& m = *mp;
            if (m.vram_slots <= 0) continue;
            if (m.is_kquant || !m.pinned_mxfp4_no_host || m.w2_cols != m.v_cols || (eb && m.eb.total() != eb)) {   // experts in VRAM have no copy in RAM
                std::fprintf(stderr, "[nc]   STRATA_ADAPT_ASYNC / STRATA_LEND: needs MXFP4 experts of one size, the same order in RAM and VRAM and no RAM copy of VRAM experts; off\n");
                return true;
            }
            eb = m.eb.total();
        }
        (void)cfg;
        if (!eb) return true;
        const int n = Mover::LANES * g.cold_stage_slots;
        mover.spare_bytes = (size_t)n * eb;
        if (nc_malloc_host(&mover.spare, mover.spare_bytes) != cudaSuccess) { err = "STRATA_ADAPT_ASYNC: no pinned RAM for spare places"; return false; }
        for (int i = 0; i < n; ++i) mover.free_places.push_back({mover.spare + (size_t)i * eb, true});
        if (cudaStreamCreateWithFlags(&mover.d2h, cudaStreamNonBlocking) != cudaSuccess) { err = "STRATA_ADAPT_ASYNC: stream"; return false; }
        for (auto& l : mover.lane) {
            cudaEventCreateWithFlags(&l.ev_d2h, cudaEventDisableTiming);
            cudaEventCreateWithFlags(&l.ev_h2d, cudaEventDisableTiming);
        }
        for (int i = 0; i < Mover::LANES; ++i) mover.lane[i].buf = i;
        mover.g = &g;
        mover.on = true;
        mover.swaps_on = swaps;
        mover.stop = false;
        mover.th = std::thread([this] { mover_loop(); });
        if (swaps) std::fprintf(stderr, "[nc]   STRATA_ADAPT_ASYNC: swaps are copied while writing, %d spare places in RAM (%.0f MiB pinned)\n",
                                n, (double)mover.spare_bytes / (1 << 20));
        return true;
    }
    void mover_shutdown() {
        if (!mover.on) return;
        { std::lock_guard<std::mutex> lk(mover.mu); mover.stop = true; }
        mover.cv.notify_all();
        if (mover.th.joinable()) mover.th.join();
        cudaSetDevice(mover.g->dev_id);
        cudaStreamSynchronize(mover.d2h);
        cudaStreamSynchronize(mover.g->copy_stream);
        for (auto& l : mover.lane) { cudaEventDestroy(l.ev_d2h); cudaEventDestroy(l.ev_h2d); }
        cudaStreamDestroy(mover.d2h);
        mover.on = false;   // the spare places stay allocated: experts may live there until the arenas go
    }

    void mover_loop() {   // helper thread: queue the copies of a handed-out batch
        cudaSetDevice(mover.g->dev_id);
        GpuCtx& g = *mover.g;
        while (true) {
            MoverLane* l = nullptr;
            {
                std::unique_lock<std::mutex> lk(mover.mu);
                mover.cv.wait(lk, [&] {
                    if (mover.stop) return true;
                    for (auto& x : mover.lane) if (x.state == 1) return true;
                    return false;
                });
                if (mover.stop) return;
                for (auto& x : mover.lane) if (x.state == 1) { l = &x; break; }
            }
            if (l->fill) {   // RAM -> lent place, through the pinned staging buffer when the expert's place is not pinned
                const size_t eb = max_eb_total;
                for (size_t i = 0; i < l->dst.size(); ++i) {
                    if (l->src_pinned[i]) {
                        cudaMemcpyAsync(l->dst[i], l->src[i], eb, cudaMemcpyHostToDevice, g.copy_stream);
                    } else {
                        uint8_t* h = g.h_cold_stage[l->buf] + i * eb;
                        std::memcpy(h, l->src[i], eb);
                        cudaMemcpyAsync(l->dst[i], h, eb, cudaMemcpyHostToDevice, g.copy_stream);
                    }
                }
                cudaEventRecord(l->ev_h2d, g.copy_stream);
                cudaEventRecord(l->ev_d2h, mover.d2h);
                { std::lock_guard<std::mutex> lk(mover.mu); l->state = 2; }
                mover.cv.notify_all();
                continue;
            }
            const size_t eb = l->b.m->eb.total();
            cudaEventSynchronize(g.ev_cold_compute[l->buf]);   // the last commit from this staging buffer is done
            for (size_t i = 0; i < l->place.size(); ++i)
                cudaMemcpyAsync(l->place[i].first, l->vsrc[i], eb, cudaMemcpyDeviceToHost, mover.d2h);
            cudaEventRecord(l->ev_d2h, mover.d2h);
            for (size_t i = 0; i < l->src.size(); ++i) {
                uint8_t* d = g.d_cold_stage[l->buf] + i * eb;
                if (l->src_pinned[i]) {
                    cudaMemcpyAsync(d, l->src[i], eb, cudaMemcpyHostToDevice, g.copy_stream);
                } else {
                    uint8_t* h = g.h_cold_stage[l->buf] + i * eb;
                    std::memcpy(h, l->src[i], eb);
                    cudaMemcpyAsync(d, h, eb, cudaMemcpyHostToDevice, g.copy_stream);
                }
            }
            cudaEventRecord(l->ev_h2d, g.copy_stream);
            { std::lock_guard<std::mutex> lk(mover.mu); l->state = 2; }
            mover.cv.notify_all();
        }
    }

    bool mover_busy() {   // swaps still to copy or in flight
        if (!mover.on) return false;
        if (!mover.todo.empty()) return true;
        std::lock_guard<std::mutex> lk(mover.mu);
        for (auto& l : mover.lane) if (l.state != 0 && !l.fill) return true;
        return false;
    }

    void mover_plan(GpuCtx& g, const NcConfig& cfg, const char* why) {
        const bool after_prompt = reading_now > 0;   // at the end of a prompt: the lanes were emptied when it began
        if (after_prompt) {
            mover_finish(g, cfg);   // normally nothing to do; a plan must never be made while swaps are in flight
            mover.todo.clear();
        } else if (mover_busy()) return;         // the job before is still running; its successor comes with the next check
        std::vector<SwapBatch> batches;
        double uses = 0, hit0 = 0, hit1 = 0;
        const int n = plan_swaps(g, batches, uses, hit0, hit1);
        if (n <= 0) return;
        for (auto& b : batches) mover.todo.push_back(std::move(b));
        mover.why = why;
        mover.job_swaps = n; mover.job_passes = 0; mover.job_done = 0;
        mover.job_t0 = std::chrono::steady_clock::now();
        mover.hit0 = 100.0 * hit0 / uses; mover.hit1 = 100.0 * hit1 / uses;
    }

    void mover_commit(GpuCtx& g, MoverLane& l, const NcConfig& cfg) {   // between passes, the copies of this lane are done
        if (l.fill) {
            for (const FillItem& it : l.items) {
                auto& o = lend.owner[(size_t)it.s];
                if (o.first != it.m || o.second != it.e) continue;
                if (it.m->expert_to_slot[(size_t)it.e] >= 0) lend_release(it.s);   // swapped into VRAM meanwhile
                else it.m->lent[(size_t)it.e] = lend.slot[(size_t)it.s];
            }
            std::lock_guard<std::mutex> lk(mover.mu);
            l.state = 0;
            l.items.clear();
            return;
        }
        MoeLayerWeights& m = *l.b.m;
        const size_t eb = m.eb.total();
        for (size_t i = 0; i < l.b.sw.size(); ++i) {
            const int p = l.b.sw[i].first, v = l.b.sw[i].second, slot = m.expert_to_slot[(size_t)v];
            cudaMemcpyAsync(m.gpu_slot_base(slot, m.eb), g.d_cold_stage[l.buf] + i * eb, eb, cudaMemcpyDeviceToDevice, g.stream);
            uint8_t* old = const_cast<uint8_t*>(m.host_w1_p(p));
            mover.free_places.push_back({old, place_pinned(old)});
            HostExpertSlice ps = m.slices[(size_t)v], vs = m.slices[(size_t)p];   // the victim gets the promoted one's layout, at its new place
            vs.base = l.place[i].first;
            vs.base_pinned = l.place[i].second;
            vs.w2_off -= vs.w1_off; vs.s1_off -= vs.w1_off; vs.s2_off -= vs.w1_off; vs.w1_off = 0;
            m.slices[(size_t)v] = vs;
            m.slices[(size_t)p] = ps;
            m.expert_to_slot[(size_t)v] = -1;
            m.expert_to_slot[(size_t)p] = slot;
            m.slot_to_expert[(size_t)slot] = p;
            m.slot_last_use[(size_t)slot] = ++m.lru_clock;
            if (!m.lent.empty() && m.lent[(size_t)p])   // its lent copy is not needed any more
                for (size_t s = 0; s < lend.slot.size(); ++s) if (lend.owner[s].first == &m && lend.owner[s].second == p) { lend_release((int)s); break; }
        }
        cudaEventRecord(g.ev_cold_compute[l.buf], g.stream);   // the staging buffer is free again once this copy is done
        mover.job_done += (int)l.b.sw.size();
        if (nc_env_int("STRATA_ADAPT_VERIFY", 0)) { cudaStreamSynchronize(g.stream); verify_swaps({l.b}, cfg); }
        std::lock_guard<std::mutex> lk(mover.mu);
        l.state = 0;
        l.b = SwapBatch{};
    }

    bool mover_hand_out_fill(MoverLane& l) {
        {   // one batch of lent copies on the link at a time: writing passes share it
            std::lock_guard<std::mutex> lk(mover.mu);
            for (auto& x : mover.lane) if (&x != &l && x.fill && x.state != 0) return false;
        }
        while (!mover.fills.empty()) {
            std::vector<FillItem> items = std::move(mover.fills.front());
            mover.fills.pop_front();
            l.items.clear(); l.dst.clear(); l.src.clear(); l.src_pinned.clear();
            for (const FillItem& it : items) {
                if (lend.owner[(size_t)it.s].first != it.m || lend.owner[(size_t)it.s].second != it.e) continue;
                if (it.m->expert_to_slot[(size_t)it.e] >= 0) { lend_release(it.s); continue; }
                l.items.push_back(it);
                l.dst.push_back(lend.slot[(size_t)it.s]);
                l.src.push_back(it.m->host_w1_p(it.e));
                l.src_pinned.push_back(it.m->host_pinned(it.e));
            }
            if (l.items.empty()) continue;
            l.fill = true;
            { std::lock_guard<std::mutex> lk(mover.mu); l.state = 1; }
            mover.cv.notify_all();
            return true;
        }
        return false;
    }
    bool mover_hand_out(MoverLane& l) {   // the next batch to a free lane, swaps and lent copies in turn; false: nothing to hand out
        const bool fill_first = !mover.last_fill || mover.todo.empty();
        if (fill_first && mover_hand_out_fill(l)) { mover.last_fill = true; return true; }
        mover.last_fill = false;
        if (mover_hand_out_swap(l)) return true;
        if (mover_hand_out_fill(l)) { mover.last_fill = true; return true; }
        return false;
    }
    bool mover_hand_out_swap(MoverLane& l) {
        while (!mover.todo.empty()) {
            SwapBatch b = std::move(mover.todo.front());
            mover.todo.pop_front();
            MoeLayerWeights& m = *b.m;
            // Experts of this layer in the other lane's batch, not committed yet: the table does not show their move until then.
            std::vector<int> moving;
            for (auto& x : mover.lane)
                if (&x != &l && !x.fill && x.state != 0 && x.b.m == &m)
                    for (auto& q : x.b.sw) { moving.push_back(q.first); moving.push_back(q.second); }
            auto in_flight = [&](int e) { return std::find(moving.begin(), moving.end(), e) != moving.end(); };
            std::vector<std::pair<int, int>> ok;   // still valid: promoted in RAM, victim in VRAM, neither moving now
            for (auto& p : b.sw)
                if (m.expert_to_slot[(size_t)p.first] < 0 && m.expert_to_slot[(size_t)p.second] >= 0 && !in_flight(p.first) && !in_flight(p.second))
                    ok.push_back(p);
            if (ok.empty() || mover.free_places.size() < ok.size()) continue;
            b.sw = std::move(ok);
            l.b = std::move(b);
            l.fill = false;
            l.vsrc.clear(); l.src.clear(); l.src_pinned.clear(); l.place.clear();
            for (auto& p : l.b.sw) {
                l.vsrc.push_back(m.gpu_slot_base(m.expert_to_slot[(size_t)p.second], m.eb));
                l.src.push_back(m.host_w1_p(p.first));
                l.src_pinned.push_back(m.host_pinned(p.first));
                size_t k = 0;   // a place as pinned as the layer, if there is one
                while (k + 1 < mover.free_places.size() && mover.free_places[k].second != m.arena_pinned) ++k;
                l.place.push_back(mover.free_places[k]);
                mover.free_places.erase(mover.free_places.begin() + (ptrdiff_t)k);
            }
            { std::lock_guard<std::mutex> lk(mover.mu); l.state = 1; }
            mover.cv.notify_all();
            return true;
        }
        return false;
    }

    // Wait for every lane and commit it (the GPU may still run; commits go on its stream).
    void mover_finish(GpuCtx& g, const NcConfig& cfg) {
        if (!mover.on) return;
        for (auto& l : mover.lane) {
            { std::unique_lock<std::mutex> lk(mover.mu); mover.cv.wait(lk, [&] { return l.state != 1; }); }
            if (l.state != 2) continue;
            cudaEventSynchronize(l.ev_d2h);
            cudaEventSynchronize(l.ev_h2d);
            mover_commit(g, l, cfg);
        }
    }

    // At the start of every pass. Writing: commit what is done, hand out more. Reading: finish what is in flight, drop the rest
    // (and every lent copy).
    void mover_tick(GpuCtx& g, const NcConfig& cfg, bool reading) {
        if (!mover.on) return;
        if (reading) {
            mover_finish(g, cfg);
            if (!mover.todo.empty())
                std::fprintf(stderr, "[adapt] %s (async): %d of %d swaps dropped, a prompt came first\n", mover.why.c_str(),
                             mover.job_swaps - mover.job_done, mover.job_swaps);
            mover.todo.clear();
            if (lend.writing) lend_drop(g);
        } else {
            bool synced = false;
            bool posted = pump.on() && pump.backlog() > 0;   // copies ahead into the buffers 2 and up must all be used first
            for (MoeLayerWeights* mp : moe_layers()) posted = posted || mp->posted_valid;
            if (lend.on && !lend.writing && !posted) {   // the reading set is idle from here on: lend it out
                cudaStreamSynchronize(g.stream);
                cudaStreamSynchronize(g.copy_stream);
                if (g.late_stream) cudaStreamSynchronize(g.late_stream);
                synced = true;
                lend_apply(true);
                lend.need_plan = true;
            }
            if (mover.job_swaps > 0) ++mover.job_passes;
            for (auto& l : mover.lane) {
                int st;
                { std::lock_guard<std::mutex> lk(mover.mu); st = l.state; }
                if (st == 2 && cudaEventQuery(l.ev_d2h) == cudaSuccess && cudaEventQuery(l.ev_h2d) == cudaSuccess) {
                    if (!synced) { cudaStreamSynchronize(g.stream); synced = true; }   // the pass before is over (normally it already is)
                    mover_commit(g, l, cfg);
                }
            }
            if (lend.writing && lend.need_plan && mover.fills.empty()) {
                if (!synced) { cudaStreamSynchronize(g.stream); synced = true; }       // places may be freed: no pass may read them
                lend_plan(g);
            }
            for (auto& l : mover.lane) {
                int st;
                { std::lock_guard<std::mutex> lk(mover.mu); st = l.state; }
                if (st == 0 && !mover_hand_out(l)) break;
            }
        }
        bool idle = mover.todo.empty();
        { std::lock_guard<std::mutex> lk(mover.mu); for (auto& l : mover.lane) idle = idle && (l.state == 0 || l.fill); }
        if (idle && mover.job_swaps > 0) {
            std::fprintf(stderr, "[adapt] %s (async): %d swaps over %d passes in %.0f ms, GPU share of recent expert use %.1f%% -> %.1f%%\n",
                         mover.why.c_str(), mover.job_done, mover.job_passes,
                         1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - mover.job_t0).count(), mover.hit0, mover.hit1);
            mover.job_swaps = 0;
            lend.need_plan = true;   // what is in VRAM changed
        }
    }

    static void upload_small(void* dst, const void* src, size_t bytes, cudaStream_t s) {  // src is pinned
        static const bool shader = nc_env_int("STRATA_SHADER_UPLOAD", 1) != 0;
        if (shader && bytes % 4 == 0) nc_upload_from_host(dst, src, bytes, s);
        else cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s);
    }

    void launch_grouped(GpuCtx& g, const GpuExpertGroup* hg, const GpuExpertGroup* dg, int ng, int n_tasks,
                        const int32_t* toks, const float* wts, int L, int I, float clamp, bool tc) {
        if (ng <= 0) return;
        if (g.moe_task_cap == 0 || (size_t)n_tasks <= g.moe_task_cap) {
            nc_mxfp4_experts_gpu_grouped(g.d_latent_in, dg, ng, toks, wts, g.d_moe_inter, g.d_latent_accum, L, I, clamp, g.stream, tc);
            return;
        }
        for (int i0 = 0, i1; i0 < ng; i0 = i1) {
            const int off = hg[i0].tok_offset;
            for (i1 = i0 + 1; i1 < ng && (size_t)(hg[i1].tok_offset + hg[i1].count - off) <= g.moe_task_cap; ++i1) {}
            nc_mxfp4_experts_gpu_grouped(g.d_latent_in, dg + i0, i1 - i0, toks, wts, g.d_moe_inter - (int64_t)off * I, g.d_latent_accum, L, I, clamp, g.stream, tc);
        }
    }

    void finish_moe_routed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                           __nv_bfloat16* routed_out, int T,
                           NcStats& stats, MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;

        int n_parts = 0;  // tasks whose part sums are still to be added, by the norm below
        const int32_t* parts_tok = nullptr;
        if (plan.n_gpu_tasks > 0) {
            const uint8_t* const* dp_w1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w1_ptrs : g.d_w1_ptrs;
            const uint8_t* const* dp_s1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s1_ptrs : g.d_s1_ptrs;
            const uint8_t* const* dp_w2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w2_ptrs : g.d_w2_ptrs;
            const uint8_t* const* dp_s2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s2_ptrs : g.d_s2_ptrs;
            const int32_t*        dp_tk = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].tok_idx : g.d_task_tok;
            const float*          dp_wt = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].weights : g.d_task_wt;

            const GpuExpertGroup* dg_grps = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].groups  : g.d_groups;
            const int32_t*        dg_toks = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].tok_idx : g.d_task_tok;
            const float*          dg_wts  = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].weights : g.d_task_wt;

            if (m.is_kquant) {
                if (!plan.use_grouped_gpu) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, g.d_latent_in, T,
                        dp_w1, dp_w2, dp_tk, dp_wt,
                        g.d_moe_inter, g.d_moe_lat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream,
                        (T == 1) ? g.d_moe_lat_q8 : nullptr);
                } else {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, (T <= 6) ? nullptr : g.d_latent_in, T,
                        dg_grps, plan.n_gpu_groups, plan.n_gpu_tasks,
                        dg_toks, dg_wts, g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream);
                }
            } else if (m.v_cols && plan.v_mode != 2) {
                const bool parts = T <= GpuCtx::SINGLE_D2H_MAX_T && plan.n_gpu_tasks <= GpuGroupPacket::MAX_TASKS && L <= 768 && I == 256 * GpuCtx::PARTS && g.d_parts != nullptr;
                if (parts) { n_parts = plan.n_gpu_tasks; parts_tok = plan.use_grouped_gpu ? dg_toks : dp_tk; }
                float* sums = parts ? g.d_parts : g.d_latent_accum;
                if (!plan.use_grouped_gpu) {
                    nc_mxfp4_experts_gpu_cols(g.d_latent_in, dp_w1, dp_s1, dp_w2, dp_s2, dp_tk, dp_wt, g.d_moe_inter, sums,
                                              plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream, parts ? 256 : 512, parts ? 7 : 3);
                } else {
                    const GpuExpertGroup* hg = plan.use_group_pkt ? g.h_group_pkt[plan.grp_pkt_slot].groups : g.h_groups;
                    const size_t cap = g.moe_task_cap == 0 ? SIZE_MAX : g.moe_task_cap;
                    if ((size_t)plan.n_gpu_tasks <= cap) {
                        nc_mxfp4_experts_gpu_cols_grouped(g.d_latent_in, dg_grps, plan.n_gpu_groups, plan.v_count, dg_toks, dg_wts, g.d_moe_inter, sums, L, I, cfg.clamp_scale, g.stream, parts);
                    } else for (int i0 = 0, i1; i0 < plan.n_gpu_groups; i0 = i1) {  // more than 64 tasks, so no parts
                        const int off = hg[i0].tok_offset;
                        for (i1 = i0 + 1; i1 < plan.n_gpu_groups && (size_t)(hg[i1].tok_offset + hg[i1].count - off) <= cap; ++i1) {}
                        nc_mxfp4_experts_gpu_cols_grouped(g.d_latent_in, dg_grps + i0, i1 - i0, plan.v_count, dg_toks, dg_wts, g.d_moe_inter - (int64_t)off * I, sums, L, I, cfg.clamp_scale, g.stream, false);
                    }
                }
            } else if (plan.v_mode == 2) {
                const GpuExpertGroup* hg = plan.use_group_pkt ? g.h_group_pkt[plan.grp_pkt_slot].groups : g.h_groups;
                const size_t w1b = m.eb.w1_packed + m.eb.w1_scale, w2b = m.eb.w2_packed + m.eb.w2_scale;
                for (size_t b = 0; b + 1 < plan.v_first.size(); ++b) {
                    const int i0 = plan.v_first[b], n = plan.v_first[b + 1] - i0, s0 = (int)b * g.cold_stage_slots;
                    if (n <= 0) continue;
                    nc_mxfp4_w2_turn(g.d_w2_rows, w2b, m.gpu_slot_base(s0, m.eb) + w1b, m.eb.total(), std::min(g.cold_stage_slots, m.vram_slots - s0), L, I, false, g.stream);
                    launch_grouped(g, hg + i0, dg_grps + i0, n, plan.n_gpu_tasks, dg_toks, dg_wts, L, I, cfg.clamp_scale, nc_expert_tc_ok(g.sm_version));
                }
            } else if (!plan.use_grouped_gpu) {
                nc_mxfp4_experts_gpu_batched(
                    g.d_latent_in, dp_w1, dp_s1, dp_w2, dp_s2,
                    dp_tk, dp_wt, g.d_moe_inter, g.d_latent_accum,
                    plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream);
            } else {
                launch_grouped(g, plan.use_group_pkt ? g.h_group_pkt[plan.grp_pkt_slot].groups : g.h_groups, dg_grps, plan.n_gpu_groups,
                    plan.n_gpu_tasks, dg_toks, dg_wts, L, I, cfg.clamp_scale,
                    (T >= 32 && nc_expert_tc_ok(g.sm_version) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4));
            }
        }

        g_prof.lap("experts in VRAM", g.stream);
        // Stream cold host-RAM experts over PCIe into ping-pong GPU staging and run on WMMA TC (overlaps with Peer GPU!)
        if (!plan.cold_pcie.empty()) {
            const bool mxfp4_tc_shape = (!m.is_kquant && (L & 31) == 0 && (I & 31) == 0);
            const size_t max_cg = m.is_kquant ? (size_t)((L > 1024) ? 4 : 8) : (mxfp4_tc_shape ? (size_t)nc_expert_group_size() : (size_t)8);
            const int n_total = (int)plan.cold_pcie.size();
            for (int base = 0, n_exp = 0; base < n_total; base += n_exp) {
                const bool pumped = base < plan.n_pre;  // copied ahead; the rest is copied here, on a stream of its own if the pump runs
                const cudaStream_t cs = pump.on() ? g.late_stream : g.copy_stream;
                n_exp = std::min(g.cold_stage_slots, (pumped ? plan.n_pre : n_total) - base);
                int buf;
                if (pumped) {
                    buf = pump.take();
                    cudaEventSynchronize(g.ev_cold_compute[buf]);  // its group lists were read by then (the pump waited too)
                    g_prof.lap("wait for copies", g.stream);
                } else if (pump.on()) {
                    constexpr int LATE = GpuCtx::COLD_STAGE_BUFS - GpuCtx::PUMP_BUFS;
                    buf = GpuCtx::PUMP_BUFS + g.late_cur;
                    g.late_cur = (g.late_cur + 1) % LATE;
                    cudaEventSynchronize(g.ev_cold_compute[buf]);
                } else {
                    buf = g.cold_stage_cur;
                    g.cold_stage_cur = (buf + 1) % GpuCtx::COLD_STAGE_BUFS;
                    cudaEventSynchronize(g.ev_cold_compute[buf]);
                }

                const size_t w2_bytes = m.eb.w2_packed + m.eb.w2_scale;
                int c_grps = 0, c_toks = 0;
                uint8_t* h_stage_base = g.h_cold_stage[buf];
                std::vector<std::array<size_t, 4>> copies;  // direct: contiguous arena runs {dst, src, bytes, may grow}
                std::vector<std::array<size_t, 3>> staged;  // through pinned staging: memcpy jobs
                uint8_t* d_stage_base = g.d_cold_stage[buf];
                for (int si = 0; si < n_exp; ++si) {
                    const int e = plan.cold_pcie[(size_t)(base + si)].first;
                    const auto& toks = plan.cold_pcie[(size_t)(base + si)].second;
                    const size_t off = (size_t)si * m.eb.total();
                    const size_t src = (size_t)m.host_w1_p(e);
                    if (pumped) {}
                    else if (!m.host_pinned(e)) staged.push_back({(size_t)(h_stage_base + off), src, m.eb.total()});
                    else if (!m.host_moved(e) && !copies.empty() && copies.back()[1] + copies.back()[2] == src && copies.back()[3]) copies.back()[2] += m.eb.total();
                    else copies.push_back({(size_t)(d_stage_base + off), src, m.eb.total(), (size_t)!m.host_moved(e)});
                    const uint8_t* dw1_p = d_stage_base + off;
                    const uint8_t* dw1_s = dw1_p + m.eb.w1_packed;
                    const uint8_t* dw2_p = dw1_s + m.eb.w1_scale;
                    const uint8_t* dw2_s = dw2_p + m.eb.w2_packed;
                    for (size_t ti = 0; ti < toks.size(); ti += max_cg) {
                        const int c = (int)std::min<size_t>(max_cg, toks.size() - ti);
                        GpuExpertGroup grp;
                        grp.w1_packed  = dw1_p;
                        grp.w1_scale   = dw1_s;
                        grp.w2_packed  = m.w2_cols ? g.d_w2_rows + (size_t)si * w2_bytes : dw2_p;
                        grp.w2_scale   = m.w2_cols ? g.d_w2_rows + (size_t)si * w2_bytes + m.eb.w2_packed : dw2_s;
                        grp.tok_offset = c_toks;
                        grp.count      = c;
                        g.h_cold_groups[buf][c_grps++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g.h_cold_tok[buf][c_toks + j] = toks[ti + j].first;
                            g.h_cold_wt[buf][c_toks + j]  = toks[ti + j].second;
                        }
                        c_toks += c;
                    }
                }
                const cudaStream_t gs = pumped ? g.stream : cs;
                if (pumped) {
                } else {
                    for (const auto& c : copies) cudaMemcpyAsync((void*)c[0], (const void*)c[1], c[2], cudaMemcpyHostToDevice, cs);
                    if (!staged.empty()) nc_par_memcpy(staged);
                    if ((int)staged.size() == n_exp) {
                        cudaMemcpyAsync(g.d_cold_stage[buf], g.h_cold_stage[buf], (size_t)n_exp * m.eb.total(), cudaMemcpyHostToDevice, cs);
                    } else {   // some experts of this batch sit in pinned memory, some not (places moved by STRATA_ADAPT_ASYNC)
                        for (const auto& c : staged)
                            cudaMemcpyAsync(g.d_cold_stage[buf] + (c[0] - (size_t)h_stage_base), (const void*)c[0], c[2], cudaMemcpyHostToDevice, cs);
                    }
                }
                if (c_grps > 0) {
                    upload_small(g.d_cold_groups[buf], g.h_cold_groups[buf], (size_t)c_grps * sizeof(GpuExpertGroup), gs);
                    upload_small(g.d_cold_tok[buf], g.h_cold_tok[buf], (size_t)c_toks * sizeof(int32_t), gs);
                    upload_small(g.d_cold_wt[buf], g.h_cold_wt[buf], (size_t)c_toks * sizeof(float), gs);
                }
                if (!pumped) cudaEventRecord(g.ev_cold_copy[buf], cs);

                cudaStreamWaitEvent(g.stream, g.ev_cold_copy[buf], 0);
                g_prof.mark("idle: expert copy", g.stream);
                if (m.w2_cols) nc_mxfp4_w2_turn(g.d_w2_rows, w2_bytes, d_stage_base + m.eb.w1_packed + m.eb.w1_scale, m.eb.total(), n_exp, L, I, false, g.stream);
                if (m.is_kquant) {
                    const __nv_bfloat16* kq_lat_in = (base == 0 && plan.n_gpu_tasks == 0) ? g.d_latent_in : nullptr;
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, kq_lat_in, T,
                        g.d_cold_groups[buf], c_grps, c_toks,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream);
                } else {
                    launch_grouped(g, g.h_cold_groups[buf], g.d_cold_groups[buf], c_grps, c_toks,
                                   g.d_cold_tok[buf], g.d_cold_wt[buf], L, I, cfg.clamp_scale, mxfp4_tc_shape);
                }
                cudaEventRecord(g.ev_cold_compute[buf], g.stream);
                g_prof.mark("experts copied over", g.stream);
                if (pumped) pump.release();
            }
        }

        g_prof.lap("experts copied over", g.stream);
        // PR #4: join Peer GPU output EXACTLY ONCE here after primary GPU experts launch (true 3-way GPU0 + GPU1 + CPU overlap!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int oslot = plan.peer_out_slot;
            if (peer_direct_signal) {
                nc_wait_flag_ge(peer.d_done_flag_main, plan.peer_wait_seq, g.stream);
                nc_add_f32(g.d_latent_accum, peer.d_latent_out_main[oslot], (int64_t)n_lat, g.stream);
            } else {
                cudaEventSynchronize(peer.done_ev);
                cudaMemcpyAsync(g.d_latent_cpu_in, peer.h_latent_out_ring[oslot], (size_t)n_lat * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)n_lat, g.stream);
            }
            cudaEventRecord(peer.main_read_ev[oslot], g.stream);
            peer.out_ring_busy[oslot] = true;
        }

        const float* h_add = nullptr;  // CPU results still to be added, by the norm below
        if (!plan.cpu_groups.empty()) {
            float* h_cpu = g.h_latent_cpu_ring[plan.cpu_slot];
            if (plan.cpu_async_started) {
                cpu_pool->wait_groups_async();
                plan.cpu_async_started = false;
            } else {
                const bool sd2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && cfg.num_experts_per_tok <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
                const size_t lat_off = sd2h ? (single_d2h_ids_bytes(T, cfg.num_experts_per_tok) + single_d2h_wts_bytes(T, cfg.num_experts_per_tok)) : 0u;
                const float* h_lat_sync = sd2h ? reinterpret_cast<const float*>(g.h_router_d2h + lat_off) : g.h_latent_in;
                cpu_pool->run_groups(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                     h_lat_sync, h_cpu, T, L, I, cfg.clamp_scale);
            }
            g_prof.mark("idle: CPU experts", g.stream);
            if (g_prof.mode == 3 && T >= 1024) g_prof.by_layer[(size_t)g_prof.layer & 63].cpu += 1e-3 * cpu_pool->last_run_us();
            if (T >= 1024) learn_cpu_cost(cpu_pool->last_run_us());
            cpu_pred_us = 0.0;
            static const bool direct = nc_env_int("STRATA_CPU_DIRECT", 1) != 0;
            if (direct && T >= 1024 && (L & 3) == 0) {
                nc_add_f32_from_host(g.d_latent_accum, h_cpu, (int64_t)T * L, g.stream);
                cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);  // after the kernel: it reads h_cpu
                g.cpu_ring_busy[plan.cpu_slot] = true;
            } else if ((merge_steps() & 1) != 0 && T <= GpuCtx::SINGLE_D2H_MAX_T && L <= 1024) {
                h_add = h_cpu;
            } else {
                cudaMemcpyAsync(g.d_latent_cpu_in, h_cpu, (size_t)T * L * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);
                g.cpu_ring_busy[plan.cpu_slot] = true;
                nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)T * L, g.stream);
            }
        }

        g_prof.lap("experts on CPU (wait)", g.stream);
        uint8_t* lat_q8 = (T <= 6 && nc_qtype_is_kquant(m.up_proj.qtype)) ? g.d_act_q8 : nullptr;
        if (n_parts > 0) {
            nc_rmsnorm_parts(g.d_latent_accum, h_add, g.d_parts, GpuCtx::PARTS, parts_tok, n_parts, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream, lat_q8);
            if (h_add != nullptr) { cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream); g.cpu_ring_busy[plan.cpu_slot] = true; }
        } else if (h_add != nullptr && nc_rmsnorm_sum_from_host(g.d_latent_accum, h_add, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream, lat_q8)) {
            cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);  // after the kernel: it reads h_add
            g.cpu_ring_busy[plan.cpu_slot] = true;
        } else {
            nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream, lat_q8);
        }
        nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);

        // Async non-blocking LRU promotion batch over pinned ring + g.copy_stream (zero g.stream compute stall!)
        if (!plan.promote_candidates.empty() && m.vram_slots > 0 && !m.promo_in_flight && m.promo_ev != nullptr) {
            const int max_b = (T >= 32) ? std::min<int>((int)plan.promote_candidates.size(), MoeLayerWeights::MAX_PROMO_BATCH) : 1;
            const uint64_t safe_ts_cap = (T >= 32) ? plan.pre_chunk_lru
                                                   : std::min(plan.pre_chunk_lru, m.lru_clock > 40 ? (m.lru_clock - 40) : 0);
            int launched = 0;
            for (int ci = 0; ci < max_b; ++ci) {
                int cand = plan.promote_candidates[(size_t)ci];
                if (m.expert_to_slot[(size_t)cand] >= 0) continue;
                int ri = g.promo_ring_cur;
                if (g.h_promo_ring[ri] == nullptr || cudaEventQuery(g.promo_ring_ev[ri]) != cudaSuccess) break;
                int victim_slot = -1;
                uint64_t best_ts = UINT64_MAX;
                for (int sl = 0; sl < m.vram_slots; ++sl) {
                    if (m.slot_to_expert[(size_t)sl] < 0) {
                        bool already_claimed = false;
                        for (int pi = 0; pi < launched; ++pi) {
                            if (m.promo_slots[pi] == sl) { already_claimed = true; break; }
                        }
                        if (!already_claimed) { victim_slot = sl; break; }
                    }
                    if (m.slot_to_expert[(size_t)sl] >= 0 &&
                        m.slot_last_use[(size_t)sl] <= safe_ts_cap &&
                        m.slot_last_use[(size_t)sl] < best_ts) {
                        best_ts = m.slot_last_use[(size_t)sl];
                        victim_slot = sl;
                    }
                }
                if (victim_slot < 0) break;
                int old_e = m.slot_to_expert[(size_t)victim_slot];
                if (old_e >= 0) m.expert_to_slot[(size_t)old_e] = -1;
                m.slot_to_expert[(size_t)victim_slot] = -1;
                std::memcpy(g.h_promo_ring[ri], m.host_w1_p(cand), m.eb.total());
                cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb),
                                g.h_promo_ring[ri], m.eb.total(),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream);
                g.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;
                m.promo_cands[launched] = cand;
                m.promo_slots[launched] = victim_slot;
                m.expert_hits[(size_t)cand] = 0;
                ++launched;
                stats.lru_promotions++;
            }
            if (launched > 0) {
                cudaEventRecord(m.promo_ev, g.copy_stream);
                m.promo_count = launched;
                m.promo_in_flight = true;
            }
        }
    }

    // Batched MTP forward (T=1 for drafting/boundary, T=chunk-1 for fast prefill KV catchup)
    void run_mtp_batch(GpuCtx& gl, const NcConfig& cfg, const int* tok_ids, const __nv_bfloat16* prev_h,
                       int T, __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                       bool is_speculative_draft = false) {
        if (T <= 0) return;
        const int H = cfg.dim;
        auto& m = mtp;
        stage_token_embeddings(tok_ids, T, H, cfg.vocab_size, h_emb_stage);
        cudaMemcpyAsync(gl.d_emb_in, h_emb_stage, (size_t)T * H * 2, cudaMemcpyHostToDevice, gl.stream);

        nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, T, H, cfg.norm_eps, gl.stream);
        nc_rmsnorm_bf16(prev_h, m.norm_h, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, T, H, gl.stream);
        nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, T, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);

        cudaMemcpyAsync(gl.d_mtp_res, gl.d_mtp_x, (size_t)T * H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, T, H, cfg.norm_eps, gl.stream);

        MoeDispatchPlan plan;
        const bool has_sc = (m.moe.shortcut_pre_norm != nullptr) && cfg.mtp_shortcut_moe;
        if (has_sc) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, T, H, cfg.norm_eps, gl.stream);
            queue_moe_router(gl, m.moe, cfg, gl.d_shortcut, T);
        }

        prefix_kv.on_mtp_write(m.pos, tok_ids, T, is_speculative_draft, checkpoints);
        run_dsa_mixer(gl, m.dsa, m.cache, cfg, gl.d_normed, gl.d_mixer_out, m.pos, T);
        m.pos += T;

        nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        if (!has_sc) {
            queue_moe_router(gl, m.moe, cfg, gl.d_ffn_in, T);
        }
        queue_moe_shared(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, T);
        sync_and_dispatch_moe(gl, m.moe, cfg, T, has_sc && overlap_cpu, promote_thresh, stats, plan);
        finish_moe_routed(gl, m.moe, cfg, gl.d_routed_out, T, stats, plan);

        nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)T * H, gl.stream);
        nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        if (out_h != nullptr) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, T, H, cfg.norm_eps, gl.stream);
        }
    }

    void run_mtp_step(GpuCtx& gl, const NcConfig& cfg, int tok_id, const __nv_bfloat16* prev_h,
                      __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                      bool is_speculative_draft = false) {
        run_mtp_batch(gl, cfg, &tok_id, prev_h, 1, out_h, overlap_cpu, promote_thresh, stats, is_speculative_draft);
    }
};

NcEngine::NcEngine() : impl_(std::make_unique<Impl>()) {}
NcEngine::~NcEngine() { unload(); }

void NcEngine::unload() {
    if (!impl_) return;
    ckpt_save_all();
    impl_->ck.reset();   // finishes queued saves while the GPU buffers still exist
    if (impl_->lend.on)
        std::fprintf(stderr, "[lend] totals: %lld expert uses from lent copies, %lld copies made in %lld plans, %d drops of %d copies in %.1f ms\n",
                     impl_->lend.hits, impl_->lend.filled, impl_->lend.plans, impl_->lend.drops, impl_->lend.dropped, impl_->lend.drop_ms);
    impl_->mover_shutdown();
    impl_->pump.shutdown();
    g_prof.report();
    for (auto& bw : impl_->blocks) {
        for (auto& ev : bw.moe.mix_ev) if (ev) { cudaEventDestroy(ev); ev = nullptr; }
        if (bw.moe.arena_pinned) { cudaHostUnregister(bw.moe.host_arena.get()); bw.moe.arena_pinned = false; }
    }
    if (!impl_->eprof_path.empty() && cfg_.num_moe_layers > 0 && cfg_.num_experts > 0) {
        std::vector<uint64_t> merged((size_t)cfg_.num_moe_layers * cfg_.num_experts, 0);
        Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged);
        bool any_new = false;
        int moe_idx = 0;
        for (const auto& bw : impl_->blocks) {
            if (bw.spec.ffn != FfnKind::MOE) continue;
            if (moe_idx < cfg_.num_moe_layers && bw.moe.profile_hits.size() == (size_t)cfg_.num_experts) {
                for (int e = 0; e < cfg_.num_experts; ++e) {
                    const uint64_t h = bw.moe.profile_hits[(size_t)e];
                    if (h > 0) any_new = true;
                    uint64_t& dst = merged[(size_t)moe_idx * cfg_.num_experts + e];
                    dst = (dst * 7u) / 8u + h;
                }
            }
            moe_idx++;
        }
        if (any_new) Impl::write_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged);
    }
    impl_->eprof_path.clear();
    impl_->eprof_counts.clear();
    for (auto& g : impl_->gpus) {
        if (g.copy_stream) { cudaSetDevice(g.dev_id); cudaStreamSynchronize(g.copy_stream); }
    }
    for (auto& bw : impl_->blocks) {
        if (bw.moe.promo_ev) {
            cudaSetDevice(impl_->gpus[(size_t)bw.gpu_slot].dev_id);
            cudaEventDestroy(bw.moe.promo_ev);
            bw.moe.promo_ev = nullptr;
        }
    }
    if (impl_->mtp.moe.promo_ev) {
        cudaSetDevice(impl_->gpus[(size_t)impl_->mtp.gpu_slot].dev_id);
        cudaEventDestroy(impl_->mtp.moe.promo_ev);
        impl_->mtp.moe.promo_ev = nullptr;
    }
    if (impl_->peer.active()) impl_->peer.free_all(impl_->gpus.empty() ? 0 : impl_->gpus[0].dev_id);
    for (auto& g : impl_->gpus) g.free_all();
    impl_->gpus.clear();
    impl_->blocks.clear();
    if (impl_->mover.spare) { cudaFreeHost(impl_->mover.spare); impl_->mover.spare = nullptr; impl_->mover.free_places.clear(); }
    impl_->gdp_states.clear();
    impl_->dsa_caches.clear();
    impl_->mtp = MtpWeights{};
    impl_->tok_emb_raw.reset();
    impl_->tok_emb_f32_tmp.clear();
    if (impl_->h_emb_stage) { cudaFreeHost(impl_->h_emb_stage); impl_->h_emb_stage = nullptr; }
    if (impl_->h_streams_bridge) { cudaFreeHost(impl_->h_streams_bridge); impl_->h_streams_bridge = nullptr; }
    impl_->cpu_pool.reset();
    impl_->st.close();
    impl_->gguf.close();
    impl_->mtp_gguf.close();
    impl_->mmproj.unload();
    impl_->is_gguf = false;
    impl_->has_mtp_gguf = false;
    impl_->mtp_gguf_bpref.clear();
    impl_->checkpoints.clear();
    impl_->prefix_kv.clear();
    impl_->parked.clear();
    active_slot_ = 0;
    cur_pos_ = 0;
    active_tokens_.clear();
}

NcHostLink nc_probe_host_link(int dev) {
    NcHostLink r;
    if (cudaSetDevice(dev) != cudaSuccess) { cudaGetLastError(); return r; }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        r.total_mem = prop.totalGlobalMem;
        r.sm_version = prop.major * 10 + prop.minor;
    }
    constexpr size_t kBig = 64ull << 20;
    constexpr size_t kSmall = 4096;
    void* h = nullptr;
    void* d = nullptr;
    cudaStream_t s = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    bool ok = nc_malloc_host(&h, kBig) == cudaSuccess && cudaMalloc(&d, kBig) == cudaSuccess &&
              cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
    if (ok) {
        std::memset(h, 0, kBig);
        ok = cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
             cudaStreamSynchronize(s) == cudaSuccess;                                   // warm-up
        std::vector<float> ms_runs;
        for (int i = 0; ok && i < 3; ++i) {
            float ms = 0.0f;
            ok = cudaEventRecord(e0, s) == cudaSuccess &&
                 cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
                 cudaEventRecord(e1, s) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
                 cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
            if (ok) ms_runs.push_back(ms);
        }
        std::vector<double> us;
        for (int i = 0; ok && i < 21; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            ok = cudaMemcpyAsync(h, d, kSmall, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
                 cudaStreamSynchronize(s) == cudaSuccess;
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        if (ok && ms_runs.size() == 3 && !us.empty()) {
            std::sort(ms_runs.begin(), ms_runs.end());
            std::sort(us.begin(), us.end());
            if (ms_runs[1] > 0.0f) {
                r.h2d_gbs = (double)kBig / 1e9 / (ms_runs[1] / 1e3);
                r.d2h_small_us = us[us.size() / 2];
                r.ok = true;
            }
        }
    }
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    if (s) cudaStreamDestroy(s);
    if (d) cudaFree(d);
    if (h) cudaFreeHost(h);
    cudaGetLastError();
    return r;
}

bool NcEngine::load(const NcEngineOpts& opts, std::string& err) {
    unload();
    opts_ = opts;
    {
        const char* eg = std::getenv("STRATA_NC_CUDA_GRAPH");   // used only when --cuda-graph is not given
        impl_->seg_graphs_on = opts.cuda_graph >= 0 ? opts.cuda_graph != 0 : (eg != nullptr && std::atoi(eg) != 0);
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        if (impl_->seg_graphs_on) {
            std::fprintf(stderr, "[nc] --cuda-graph requires ROCm 6.2+ (hipEventRecordExternal); disabled on this HIP build\n");
            impl_->seg_graphs_on = false;
        }
#endif
        if (impl_->seg_graphs_on) std::fprintf(stderr, "[nc] --cuda-graph: GDP decode / verify segments run as CUDA graphs\n");
    }
    auto t0 = std::chrono::steady_clock::now();

    impl_->is_gguf = NcGgufDir::is_gguf_path(opts.model_dir);
    if (impl_->is_gguf) {
        if (!impl_->gguf.open(opts.model_dir, err)) return false;
        if (!parse_nc_config_from_gguf(impl_->gguf, cfg_, err)) return false;
    } else {
        if (!parse_nc_config(opts.model_dir + "/params.json", cfg_, err)) return false;
        if (!impl_->st.open(opts.model_dir, err)) return false;
    }
    if (opts.kv_type != NcKvType::BF16 && (cfg_.head_dim % 32) != 0) {
        err = "Quantized KV cache (--kv q8_0/q4_0) requires head_dim % 32 == 0 (got " + std::to_string(cfg_.head_dim) + ")";
        return false;
    }
    if (opts.load_mtp && !opts.mtp_dir.empty()) {
        if (NcGgufDir::is_gguf_path(opts.mtp_dir)) {
            if (!impl_->mtp_gguf.open(opts.mtp_dir, err)) return false;
            std::string bpref;
            if (impl_->mtp_gguf.has("mtp_layers.0.nextn.eh_proj.weight") || impl_->mtp_gguf.has("mtp_layers.0.attn_q.weight")) {
                bpref = "mtp_layers.0";
            } else {
                const auto* bc = impl_->mtp_gguf.get_meta("nemochonk.block_count");
                const int total_b = bc ? (int)bc->as_i64(0) : 0;
                if (total_b > 1) {
                    std::string cand = "blk." + std::to_string(total_b - 1);
                    if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) bpref = cand;
                }
                if (bpref.empty()) {
                    for (int bi = 0; bi < 128; ++bi) {
                        std::string cand = "blk." + std::to_string(bi);
                        if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) { bpref = cand; break; }
                    }
                }
            }
            if (bpref.empty()) {
                err = "No NextN/MTP block found in external GGUF: " + opts.mtp_dir;
                return false;
            }
            impl_->has_mtp_gguf = true;
            impl_->mtp_gguf_bpref = bpref;
            cfg_.has_mtp = true;
            cfg_.mtp_depth = 3;
            cfg_.mtp_n_layers = 1;
            cfg_.mtp_is_moe = true;
            cfg_.mtp_shortcut_moe = impl_->mtp_gguf.has(bpref + ".ffn_pre_exp_norm.weight");
        } else {
            if (!impl_->st.open(opts.mtp_dir, err)) return false;
            NcConfig mtp_cfg;
            std::string mtp_cfg_err;
            if (parse_nc_config(opts.mtp_dir + "/params.json", mtp_cfg, mtp_cfg_err)) {
                cfg_.has_mtp = mtp_cfg.has_mtp;
                cfg_.mtp_depth = mtp_cfg.mtp_depth;
                cfg_.mtp_n_layers = mtp_cfg.mtp_n_layers;
                cfg_.mtp_is_moe = mtp_cfg.mtp_is_moe;
                cfg_.mtp_shortcut_moe = mtp_cfg.mtp_shortcut_moe;
            } else {
                cfg_.has_mtp = (impl_->st.find("mtp_linear.weight") != nullptr);
                cfg_.mtp_depth = 3;
                cfg_.mtp_n_layers = 1;
                cfg_.mtp_is_moe = true;
                cfg_.mtp_shortcut_moe = true;
            }
        }
    }

    impl_->eb.w1_packed = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 2);
    impl_->eb.w1_scale  = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 32);
    impl_->eb.w2_packed = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 2);
    impl_->eb.w2_scale  = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 32);
    impl_->eb.raw_w1    = impl_->eb.w1_packed;
    impl_->eb.raw_w2    = impl_->eb.w2_packed;
    impl_->max_eb_total = impl_->eb.total();
    impl_->gpu_buckets.resize((size_t)cfg_.num_experts);
    impl_->peer_buckets.resize((size_t)cfg_.num_experts);
    impl_->cpu_buckets.resize((size_t)cfg_.num_experts);
    if (opts.peer_direct_signal >= 0) {
        impl_->peer_direct_signal = (opts.peer_direct_signal != 0);
    } else {
        const char* env_ds = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        impl_->peer_direct_signal = (env_ds != nullptr && std::atoi(env_ds) != 0);
    }
    impl_->taps_dumped = false;
    impl_->fp8_linear_count = 0;
    impl_->kquant_linear_count = 0;
    impl_->layer_bits = nc_rq::Plan{};
    if (!impl_->layer_bits.parse(std::getenv("STRATA_LAYER_BITS"), err)) return false;
    impl_->kquant_expert_count = 0;
    impl_->sk_expert_count = 0;

    int dev_cnt = 0;
    NC_CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
    if (opts.gpu_ids.empty() || (int)opts.gpu_ids.size() > 8) {
        err = "gpu_ids must specify 1 to 8 GPUs";
        return false;
    }
    for (int id : opts.gpu_ids) {
        if (id < 0 || id >= dev_cnt) {
            err = "invalid GPU id " + std::to_string(id);
            return false;
        }
    }

    const int n_gpus = (int)opts.gpu_ids.size();
    impl_->gpus.resize((size_t)n_gpus);
    std::vector<size_t> free_vram((size_t)n_gpus, 0);
    for (int i = 0; i < n_gpus; ++i) {
        auto& g = impl_->gpus[(size_t)i];
        g.dev_id = opts.gpu_ids[(size_t)i];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, g.dev_id));
        g.dev_name = prop.name;
        g.sm_version = nc_device_sm_version(g.dev_id);
        g.has_bf16_tc = nc_device_has_bf16_tc(g.dev_id);
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        free_vram[(size_t)i] = fb;
        NC_CUDA_CHECK(cudaStreamCreate(&g.stream));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.copy_stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.late_stream, cudaStreamNonBlocking));
        if (nc_env_int("STRATA_D2H_STREAM", 1)) {
            NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.d2h_stream, cudaStreamNonBlocking));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_router_gpu, cudaEventDisableTiming));
        }
        if (cublasCreate(&g.cublas) != CUBLAS_STATUS_SUCCESS) { err = "cublasCreate failed"; return false; }
        cublasSetMathMode(g.cublas, CUBLAS_DEFAULT_MATH);
        // h_promo_ring is allocated after MoE layer metadata is loaded (to match max per-layer m.eb.total())
    }

    impl_->p2p_pair.assign((size_t)n_gpus, false);
    int p2p_links = 0;
    for (int i = 1; i < n_gpus; ++i) {
        int can_ab = 0, can_ba = 0;
        cudaDeviceCanAccessPeer(&can_ab, impl_->gpus[(size_t)(i - 1)].dev_id, impl_->gpus[(size_t)i].dev_id);
        cudaDeviceCanAccessPeer(&can_ba, impl_->gpus[(size_t)i].dev_id, impl_->gpus[(size_t)(i - 1)].dev_id);
        if (can_ab && can_ba) {
            cudaSetDevice(impl_->gpus[(size_t)(i - 1)].dev_id);
            cudaError_t e0 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)i].dev_id, 0);
            cudaSetDevice(impl_->gpus[(size_t)i].dev_id);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)(i - 1)].dev_id, 0);
            if ((e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled)) {
                impl_->p2p_pair[(size_t)i] = true;
                p2p_links++;
            }
            cudaGetLastError();
        }
    }
    impl_->p2p_ok = (n_gpus > 1 && p2p_links == n_gpus - 1);

    const int n_blocks = cfg_.num_blocks();
    placement_ = NcPlacementSummary{};
    placement_.num_gpus = n_gpus;
    placement_.gpu_ids = opts.gpu_ids;
    placement_.block_start.resize((size_t)n_gpus);
    placement_.block_end.resize((size_t)n_gpus);
    placement_.dense_gib.assign((size_t)n_gpus, 0.0);
    placement_.kv_state_gib.assign((size_t)n_gpus, 0.0);
    placement_.expert_vram_gib.assign((size_t)n_gpus, 0.0);
    placement_.vram_slots_per_moe.assign((size_t)n_gpus, 0);

    if (n_gpus == 1) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = n_blocks;
    } else if (n_gpus == 2 && opts.split_block > 0 && opts.split_block < n_blocks) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = opts.split_block;
        placement_.block_start[1] = opts.split_block;
        placement_.block_end[1]   = n_blocks;
    } else if (n_gpus == 2 && n_blocks == 40 &&
               std::abs((double)free_vram[0] - (double)free_vram[1]) < 0.15 * (double)std::max(free_vram[0], free_vram[1])) {
        const int auto_split = (impl_->is_gguf && !(opts.load_mtp && cfg_.has_mtp)) ? 20 : 21;
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = auto_split;
        placement_.block_start[1] = auto_split;
        placement_.block_end[1]   = n_blocks;
    } else {
        std::vector<double> w((size_t)n_gpus, 1.0);
        double lm_head_reserve = (double)cfg_.vocab_size * (double)cfg_.dim * 2.0 + (opts.load_mtp ? 1.8e9 : 0.0);
        double wsum = 0.0;
        for (int i = 0; i < n_gpus; ++i) {
            double avail = (double)free_vram[(size_t)i] - (i == n_gpus - 1 ? lm_head_reserve : 0.0);
            w[(size_t)i] = std::max(1.0e9, avail);
            wsum += w[(size_t)i];
        }
        int cur = 0;
        for (int i = 0; i < n_gpus; ++i) {
            placement_.block_start[(size_t)i] = cur;
            int cnt = (i == n_gpus - 1) ? (n_blocks - cur) : std::max(1, (int)std::llround((double)n_blocks * w[(size_t)i] / wsum));
            cnt = std::min(cnt, n_blocks - cur - (n_gpus - 1 - i));
            cur += cnt;
            placement_.block_end[(size_t)i] = cur;
        }
    }

    auto gpu_of_block = [&](int b) -> int {
        for (int i = 0; i < n_gpus; ++i) {
            if (b >= placement_.block_start[(size_t)i] && b < placement_.block_end[(size_t)i]) return i;
        }
        return n_gpus - 1;
    };

    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loading Mistral 5 NemoChonk [%s] (%d blocks: %d GDP, %d DSA, %d MoE, %d Dense, H=%d) on %d GPU(s)...\n",
                     impl_->is_gguf ? "native GGUF" : "Safetensors",
                     n_blocks, cfg_.num_gdp_layers, cfg_.num_dsa_layers, cfg_.num_moe_layers, cfg_.num_dense_layers, cfg_.dim, n_gpus);
    }

    if (impl_->is_gguf) {
        const GgufTensorInfo* te = impl_->gguf.find("token_embd.weight");
        if (!te) { err = "missing GGUF token_embd.weight"; return false; }
        impl_->tok_emb_qtype = te->qtype;
        if (impl_->tok_emb_qtype == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF token_embd dtype " + std::to_string(te->gguf_type);
            return false;
        }
        impl_->tok_emb_row_bytes = nc_qtype_row_bytes(impl_->tok_emb_qtype, cfg_.dim);
        size_t nb = (size_t)cfg_.vocab_size * impl_->tok_emb_row_bytes;
        impl_->tok_emb_raw.reset(new uint8_t[nb]);
        if (!impl_->gguf.read_tensor("token_embd.weight", impl_->tok_emb_raw.get(), nb, err)) return false;
    } else {
        const size_t emb_elems = (size_t)cfg_.vocab_size * (size_t)cfg_.dim;
        impl_->tok_emb_qtype = NcQuantType::BF16;
        impl_->tok_emb_row_bytes = (size_t)cfg_.dim * 2;
        impl_->tok_emb_raw.reset(new uint8_t[emb_elems * 2]);
        if (!impl_->st.read_bf16("tok_embeddings.weight",
                                 reinterpret_cast<uint16_t*>(impl_->tok_emb_raw.get()), emb_elems, err)) return false;
    }

    int Tmax = opts.max_chunk;
    if (Tmax <= 0) {
        size_t sum_free_b = 0;
        for (int gi = 0; gi < n_gpus; ++gi) {
            NC_CUDA_CHECK(cudaSetDevice(opts.gpu_ids[(size_t)gi]));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        if (opts.peer_device >= 0) {
            NC_CUDA_CHECK(cudaSetDevice(opts.peer_device));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        size_t model_bytes = 0;
        if (impl_->is_gguf) {
            for (const auto& kv : impl_->gguf.tensors()) model_bytes += (size_t)kv.second.nbytes;
        } else {
            for (const auto& kv : impl_->st.tensors) model_bytes += kv.second.nbytes;
        }
        const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, opts.kv_type);
        size_t kv_tokens = (size_t)opts.max_ctx;
        if (!opts.slot_ctx.empty()) { kv_tokens = 0; for (const int c : opts.slot_ctx) kv_tokens += (size_t)c; }
        const size_t kv_est = kv_tokens * (size_t)cfg_.num_dsa_layers *
                              (2u * kv_row_b + (size_t)cfg_.dsa_head_dim * 2u);
        const size_t need_b = model_bytes + kv_est;
        const size_t headroom = (sum_free_b > need_b) ? (sum_free_b - need_b) : 0;
        const bool allow_1024 = (opts.peer_device >= 0 || n_gpus > 1 || sum_free_b >= (20ULL << 30));
        if (headroom >= (8ULL << 30))                                        Tmax = 4096;
        else if (headroom >= (4ULL << 30))                                   Tmax = 2048;
        else if (headroom >= (1536ULL << 20) || (allow_1024 && sum_free_b >= (12ULL << 30))) Tmax = 1024;
        else                                                                 Tmax = 256;
    }
    opts_.max_chunk = Tmax;
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int K = cfg_.num_experts_per_tok;

    NC_CUDA_CHECK(nc_malloc_host(&impl_->h_emb_stage, (size_t)Tmax * H * sizeof(uint16_t)));
    // host bridge between GPUs without peer access; only used from the second GPU on (453 MiB pinned at chunk 12288)
    if (n_gpus > 1) NC_CUDA_CHECK(nc_malloc_host(&impl_->h_streams_bridge, (size_t)Tmax * R * H * sizeof(float)));

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        // STRATA_LEND=1: the buffers sized by the chunk length live in one block (the reading set), with a twin for passes of up to 256 rows
        // (the writing set). While the model writes, the engine points at the twin and lends the block to experts (Impl::lend_*).
        if (gi == 0 && impl_->lend_wanted(opts, n_gpus) && !impl_->lend_alloc_rows(g, cfg_, Tmax, err)) return false;
        if (!g.d_streams && !(g.d_streams       = g.dev_alloc<float>((size_t)Tmax * R * H, err))) return false;
        if (!g.d_emb_in && !(g.d_emb_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!g.d_normed && !(g.d_normed        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!g.d_shortcut && !(g.d_shortcut      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!g.d_mixer_out && !(g.d_mixer_out     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!g.d_ffn_in && !(g.d_ffn_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!g.d_ffn_out && !(g.d_ffn_out       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!g.d_shared_out && !(g.d_shared_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!g.d_routed_out && !(g.d_routed_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;

        const int gdp_fused_dim = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + cfg_.gdp_o_dim()
                                + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder;
        const int dsa_fused_dim = cfg_.n_heads * cfg_.head_dim + 2 * cfg_.n_kv_heads * cfg_.head_dim
                                + cfg_.dsa_head_dim + cfg_.dsa_n_heads;
        // STRATA_MXFP4_ONLY=1: every expert is MXFP4 (checked after loading), so K-quant scratch is not needed and launches can be split.
        const bool mx_only = nc_env_int("STRATA_MXFP4_ONLY", 0) && nc_expert_tc_ok(g.sm_version);
        g.moe_task_cap = mx_only ? std::min<size_t>((size_t)Tmax * K, 16384) : 0;
        // Mixers, dense and shared layers and the GPU experts run one after another on g.stream and keep nothing in their scratch, so they can
        // share one area (STRATA_SHARE_SCRATCH=0 gives each its own). With T == 1 the GDP convolution still reads d_gdp_fused, so its outputs start
        // one row further; for T > 1 the fused rows are dead once they are split.
        if (nc_env_int("STRATA_SHARE_SCRATCH", 1) && !impl_->lend.on) {
            constexpr size_t B = sizeof(__nv_bfloat16);
            const size_t t = (size_t)Tmax;
            std::vector<std::pair<void**, size_t>> at;
            size_t off = 0, area = 0;
            auto put = [&](auto*& p, size_t bytes) { at.push_back({reinterpret_cast<void**>(&p), off}); off += (bytes + 4095) & ~(size_t)4095; area = std::max(area, off); };
            put(g.d_gdp_fused, (size_t)gdp_fused_dim * B);
            put(g.d_gdp_q_c, t * cfg_.gdp_q_dim() * B);
            put(g.d_gdp_k_c, t * cfg_.gdp_k_dim() * B);
            put(g.d_gdp_v_c, t * cfg_.gdp_v_dim() * B);
            off = std::max(off, (t * gdp_fused_dim * B + 4095) & ~(size_t)4095);
            put(g.d_gdp_q, t * cfg_.gdp_q_dim() * B);
            put(g.d_gdp_k, t * cfg_.gdp_k_dim() * B);
            put(g.d_gdp_v, t * cfg_.gdp_v_dim() * B);
            put(g.d_gdp_gate, t * cfg_.gdp_o_dim() * B);
            put(g.d_gdp_decay, t * cfg_.gdp_n_v_heads * B);
            put(g.d_gdp_beta, t * cfg_.gdp_n_v_heads * cfg_.gdp_num_householder * B);
            put(g.d_gdp_o, t * cfg_.gdp_o_dim() * B);
            put(g.d_gdp_onorm, t * cfg_.gdp_o_dim() * B);
            off = 0;
            put(g.d_dsa_fused, t * dsa_fused_dim * B);
            put(g.d_dsa_q, t * cfg_.n_heads * cfg_.head_dim * B);
            put(g.d_dsa_k, t * cfg_.head_dim * B);
            put(g.d_dsa_v, t * cfg_.head_dim * B);
            put(g.d_dsa_o, t * cfg_.n_heads * cfg_.head_dim * B);
            put(g.d_idx_qin, t * H * B);
            put(g.d_idx_q, t * cfg_.dsa_n_heads * cfg_.dsa_head_dim * B);
            put(g.d_idx_k, t * cfg_.dsa_head_dim * B);
            put(g.d_idx_kn, t * cfg_.dsa_head_dim * B);
            put(g.d_idx_w, t * cfg_.dsa_n_heads * B);
            put(g.d_idx_topk, t * cfg_.dsa_topk * sizeof(int32_t));
            put(g.d_attn_split_o, std::max<size_t>(t, 64) * cfg_.n_heads * cfg_.head_dim * sizeof(float));
            put(g.d_attn_split_ml, std::max<size_t>(t, 64) * cfg_.n_heads * 2 * sizeof(float));
            off = 0;
            put(g.d_dense_inter, t * cfg_.hidden_dim * B);
            off = 0;
            put(g.d_shared_inter, t * I * B);
            off = 0;
            put(g.d_moe_inter, (mx_only ? g.moe_task_cap : t * K) * I * B);
            uint8_t* base = g.dev_alloc<uint8_t>(area, err);
            if (!base) return false;
            for (auto& [p, o] : at) *p = base + o;
            std::fprintf(stderr, "[nc]   Shared work area: %.0f MiB for %d tokens per chunk\n", (double)area / (1 << 20), Tmax);
        }
        if (!g.d_gdp_fused && !(g.d_gdp_fused = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * gdp_fused_dim, err))) return false;
        if (!g.d_dsa_fused && !(g.d_dsa_fused = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * dsa_fused_dim, err))) return false;
        if (!g.d_gdp_q && !(g.d_gdp_q = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_q_dim(), err))) return false;
        if (!g.d_gdp_k && !(g.d_gdp_k = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_k_dim(), err))) return false;
        if (!g.d_gdp_v && !(g.d_gdp_v = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_v_dim(), err))) return false;
        if (!g.d_gdp_q_c && !(g.d_gdp_q_c = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_q_dim(), err))) return false;
        if (!g.d_gdp_k_c && !(g.d_gdp_k_c = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_k_dim(), err))) return false;
        if (!g.d_gdp_v_c && !(g.d_gdp_v_c = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_v_dim(), err))) return false;
        if (!g.d_gdp_gate && !(g.d_gdp_gate = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;
        if (!g.d_gdp_decay && !(g.d_gdp_decay = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_n_v_heads, err))) return false;
        if (!g.d_gdp_beta && !(g.d_gdp_beta = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, err))) return false;
        if (!g.d_gdp_o && !(g.d_gdp_o = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;
        if (!g.d_gdp_onorm && !(g.d_gdp_onorm = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;

        if (!g.d_dsa_q && !(g.d_dsa_q = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!g.d_dsa_k && !(g.d_dsa_k = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.head_dim, err))) return false;
        if (!g.d_dsa_v && !(g.d_dsa_v = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.head_dim, err))) return false;
        if (!g.d_dsa_o && !(g.d_dsa_o = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!g.d_idx_qin && !(g.d_idx_qin = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!g.d_idx_q && !(g.d_idx_q = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_n_heads * cfg_.dsa_head_dim, err))) return false;
        if (!g.d_idx_k && !(g.d_idx_k = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_head_dim, err))) return false;
        if (!g.d_idx_kn && !(g.d_idx_kn = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_head_dim, err))) return false;
        if (!g.d_idx_w && !(g.d_idx_w = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_n_heads, err))) return false;
        const size_t idx_tile_rows = (size_t)std::min(Tmax, GpuCtx::IDX_TILE);
        if (!(g.d_idx_scores       = g.dev_alloc<float>(idx_tile_rows * (size_t)opts.max_ctx, err))) return false;
        g.idx_score_elems = idx_tile_rows * (size_t)opts.max_ctx;
        if (!(g.d_idx_topk_scratch = g.dev_alloc<uint32_t>((size_t)2052 + (size_t)opts.max_ctx, err))) return false;
        if (!g.d_idx_topk && !(g.d_idx_topk = g.dev_alloc<int32_t>((size_t)Tmax * cfg_.dsa_topk, err))) return false;
        const size_t max_split_slots = std::max<size_t>((size_t)Tmax, 64u);
        if (!g.d_attn_split_o && !(g.d_attn_split_o = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!g.d_attn_split_ml && !(g.d_attn_split_ml = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * 2, err))) return false;

        if (!g.d_dense_inter && !(g.d_dense_inter = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.hidden_dim, err))) return false;
        if (!g.d_shared_inter && !(g.d_shared_inter = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * I, err))) return false;
        if (!g.d_router_logits && !(g.d_router_logits = g.dev_alloc<float>((size_t)Tmax * cfg_.num_experts, err))) return false;
        if (!g.d_topk_ids && !(g.d_topk_ids      = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!g.d_topk_wts && !(g.d_topk_wts      = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!g.d_latent_in && !(g.d_latent_in     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!g.d_latent_in_f32 && !(g.d_latent_in_f32 = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!g.d_latent_accum && !(g.d_latent_accum  = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!g.d_latent_cpu_in && !(g.d_latent_cpu_in = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!g.d_latent_normed && !(g.d_latent_normed = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!g.d_moe_inter && !(g.d_moe_inter = g.dev_alloc<__nv_bfloat16>((mx_only ? g.moe_task_cap : (size_t)Tmax * K) * I, err))) return false;

        if (!(g.d_w1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_w2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_tok = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_wt  = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_groups   = g.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (impl_->is_gguf) {
            const int max_act_k = std::max({2 * H, cfg_.hidden_dim, I, cfg_.n_heads * cfg_.head_dim, cfg_.gdp_o_dim()});
            if (!(g.d_act_q8       = g.dev_alloc<uint8_t>((size_t)6 * nc_act_img_col_bytes(max_act_k), err))) return false;
            if (!g.d_moe_lat_q8 && !(g.d_moe_lat_q8   = g.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            if (!(g.d_moe_glat_q8  = g.dev_alloc<uint8_t>((size_t)(mx_only ? 8 : Tmax) * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(g.d_moe_inter_q8 = g.dev_alloc<uint8_t>((size_t)(mx_only ? 8 : Tmax) * K * nc_act_img_col_bytes(I), err))) return false;
        }

        NC_CUDA_CHECK(nc_malloc_host(&g.h_topk_ids, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(nc_malloc_host(&g.h_topk_wts, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(nc_malloc_host(&g.h_latent_in, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(nc_malloc_host(&g.h_latent_cpu, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(nc_malloc_host(&g.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(nc_malloc_host(&g.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(nc_malloc_host(&g.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(nc_malloc_host(&g.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(nc_malloc_host(&g.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(nc_malloc_host(&g.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(nc_malloc_host(&g.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        const size_t sd2h_cap = Impl::single_d2h_ids_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                              + Impl::single_d2h_wts_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                              + (size_t)GpuCtx::SINGLE_D2H_MAX_T * (size_t)L * sizeof(float);
        if (!(g.d_router_d2h = g.dev_alloc<uint8_t>(sd2h_cap, err))) return false;
#if defined(STRATA_USE_HIP)
        NC_CUDA_CHECK(hipHostMalloc((void**)&g.h_router_d2h, sd2h_cap, hipHostMallocCoherent));  // the shader writes it directly
#else
        NC_CUDA_CHECK(nc_malloc_host(&g.h_router_d2h, sd2h_cap));
#endif
        if (!(g.d_task_pkt = g.dev_alloc<GpuTaskPacket>(GpuCtx::TASK_PKT_RING, err))) return false;
        NC_CUDA_CHECK(nc_malloc_host(&g.h_task_pkt, (size_t)GpuCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        if (!(g.d_group_pkt = g.dev_alloc<GpuGroupPacket>(GpuCtx::GROUP_PKT_RING, err))) return false;
        NC_CUDA_CHECK(nc_malloc_host(&g.h_group_pkt, (size_t)GpuCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_router, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_h2d_groups, cudaEventDisableTiming));
        for (int ri = 0; ri < GpuCtx::CPU_OUT_RING; ++ri) {
            NC_CUDA_CHECK(nc_malloc_host(&g.h_latent_cpu_ring[ri], (size_t)Tmax * L * sizeof(float)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.cpu_ring_ev[ri], cudaEventDisableTiming));
            g.cpu_ring_busy[ri] = false;
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.kv_state_gib[(size_t)gi] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
    }

    impl_->blocks.resize((size_t)n_blocks);
    impl_->gdp_states.resize((size_t)cfg_.num_gdp_layers);
    impl_->dsa_caches.resize((size_t)cfg_.num_dsa_layers);
    if (!opts.slot_ctx.empty() && ((int)opts.slot_ctx.size() != opts.slots || *std::max_element(opts.slot_ctx.begin(), opts.slot_ctx.end()) != opts.max_ctx ||
                                   *std::min_element(opts.slot_ctx.begin(), opts.slot_ctx.end()) < 1)) {
        err = "--slot-ctx: slots and context do not fit the list";
        return false;
    }
    const ckpt::Geometry sizes = nc_ckpt_geometry(cfg_, opts.kv_type);
    kv_token_bytes_ = (size_t)sizes.kv_token_bytes();
    state_bytes_ = (size_t)sizes.state_bytes();
    if (opts.slots > 1 && (opts.load_mtp || opts.elastic || n_gpus != 1)) {
        err = "--slots > 1 needs one GPU and does not work with MTP or --elastic";
        return false;
    }
    impl_->parked.resize((size_t)std::max(1, opts.slots));
    impl_->trace.assign(impl_->parked.size(), {});
    for (size_t i = 1; i < impl_->parked.size(); ++i) {
        impl_->parked[i].gdp_states.resize((size_t)cfg_.num_gdp_layers);
        impl_->parked[i].dsa_caches.resize((size_t)cfg_.num_dsa_layers);
    }
    if (!opts.ckpt_dir.empty()) {
        if (n_gpus != 1 || opts.load_mtp || opts.elastic || opts.peer_device >= 0 || !impl_->is_gguf) {
            err = "--ckpt-dir needs one GPU and a GGUF model, and does not work with MTP, --elastic or --peer-device";
            return false;
        }
        impl_->ck = std::make_unique<NcCkptCtx>();
        auto& C = *impl_->ck;
        C.geo = nc_ckpt_geometry(cfg_, opts.kv_type);
        auto& g = impl_->gpus[0];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        C.dev = g.dev_id;
        for (size_t i = 0; i < impl_->parked.size(); ++i) {   // before the experts take the rest of the VRAM
            uint8_t* p = g.dev_alloc<uint8_t>((size_t)C.geo.state_bytes(), err);
            if (!p) return false;
            C.snap.push_back(p);
        }
    }
    auto alloc_parked_gdp = [&](GpuCtx& g, int idx) -> bool {
        for (size_t i = 1; i < impl_->parked.size(); ++i) {
            auto& gs = impl_->parked[i].gdp_states[(size_t)idx];
            if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
            if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
            if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
            if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
        }
        return true;
    };
    auto alloc_parked_dsa = [&](GpuCtx& g, int idx) -> bool {
        for (size_t i = 1; i < impl_->parked.size(); ++i)
            if (!impl_->alloc_dsa_cache(g, impl_->parked[i].dsa_caches[(size_t)idx], cfg_, opts, opts.ctx_of((int)i), err)) return false;
        return true;
    };
    size_t total_ram_bytes = 0;

    for (int b = 0; b < n_blocks; ++b) {
        const auto& spec = cfg_.blocks[(size_t)b];
        int gi = gpu_of_block(b);
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        auto& bw = impl_->blocks[(size_t)b];
        bw.gpu_slot = gi;
        bw.spec = spec;
        if (impl_->is_gguf) {
            std::string bpref = "blk." + std::to_string(b);
            if (!impl_->gguf_upload_bf16(g, bpref + ".attn_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->gguf_load_wide_conn(g, bpref, "attn", R, bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                if (!impl_->gguf_load_gdp(g, bpref, cfg_, bw.gdp, err)) return false;
                if (!alloc_parked_gdp(g, spec.gdp_idx)) return false;
                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if ((opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
            } else {
                if (!impl_->gguf_load_dsa(g, bpref, cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, opts.ctx_of(0), err)) return false;
                if (!alloc_parked_dsa(g, spec.dsa_idx)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_up.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_down.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(g, bpref, cfg_, bw.moe, err, true)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        } else {
            std::string mpref = "layers." + std::to_string(spec.mixer_sublayer);

            if (!impl_->upload_bf16(g, mpref + ".attention_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->load_wide_conn(g, mpref + ".attention_connection", bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                std::string ap = mpref + ".attention";
                std::vector<std::pair<std::string, int>> gdp_items = {
                    {ap + ".wq.weight", cfg_.gdp_q_dim()},
                    {ap + ".wk.weight", cfg_.gdp_k_dim()},
                    {ap + ".wv.weight", cfg_.gdp_v_dim()},
                    {ap + ".wo_gate.weight", cfg_.gdp_o_dim()},
                    {ap + ".w_decay.weight", cfg_.gdp_n_v_heads},
                    {ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder},
                };
                bool stacked = false;
                if (!impl_->try_upload_linear_stacked(g, gdp_items, H, bw.gdp.w_fused_in, stacked, err)) return false;
                bw.gdp.fused_in_mode = stacked ? 6 : 0;
                if (!stacked) {
                    if (!impl_->upload_linear(g, ap + ".wq.weight", cfg_.gdp_q_dim(), H, bw.gdp.wq, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wk.weight", cfg_.gdp_k_dim(), H, bw.gdp.wk, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wv.weight", cfg_.gdp_v_dim(), H, bw.gdp.wv, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wo_gate.weight", cfg_.gdp_o_dim(), H, bw.gdp.wo_gate, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_decay.weight", cfg_.gdp_n_v_heads, H, bw.gdp.w_decay, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, H, bw.gdp.w_beta, err)) return false;
                }
                if (!impl_->upload_bf16(g, ap + ".q_conv1d.weight", (size_t)cfg_.gdp_q_dim() * 4, bw.gdp.q_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".k_conv1d.weight", (size_t)cfg_.gdp_k_dim() * 4, bw.gdp.k_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".v_conv1d.weight", (size_t)cfg_.gdp_v_dim() * 4, bw.gdp.v_conv1d, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.A_log", cfg_.gdp_n_v_heads, bw.gdp.A_log, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.dt_bias", cfg_.gdp_n_v_heads, bw.gdp.dt_bias, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".o_norm.weight", cfg_.gdp_o_dim(), bw.gdp.o_norm, err)) return false;
                if (!impl_->upload_linear(g, ap + ".wo.weight", H, cfg_.gdp_o_dim(), bw.gdp.wo, err)) return false;

                if (!alloc_parked_gdp(g, spec.gdp_idx)) return false;
                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if (opts.load_mtp || opts.lookup_min_match > 0) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
            } else {
                if (!impl_->load_dsa(g, mpref + ".attention", cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, opts.ctx_of(0), err)) return false;
                if (!alloc_parked_dsa(g, spec.dsa_idx)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w1.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w2.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->load_moe_dense_only(g, fpref, cfg_, true, bw.moe, err)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)gi] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    {
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (impl_->is_gguf) {
            if (!impl_->gguf_upload_f32(gl, "hc_head_read.weight", (size_t)R, gl.d_readout_logit, err)) return false;
            if (!impl_->gguf_upload_bf16(gl, "output_norm.weight", (size_t)H, gl.d_final_norm_w, err)) return false;
            if (!impl_->gguf_upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
            impl_->layer_bits.report();
        } else {
            if (!impl_->upload_f32(gl, "wide_residual_readout.read_logit", 3, gl.d_readout_logit, err)) return false;
            if (!impl_->upload_bf16(gl, "norm.weight", H, gl.d_final_norm_w, err)) return false;
            if (!impl_->upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        }
        if (!gl.d_final_h && !(gl.d_final_h = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(gl.d_saved_last_h = gl.dev_alloc<__nv_bfloat16>(H, err))) return false;
        if (!(gl.d_logits       = gl.dev_alloc<float>((size_t)6 * cfg_.vocab_size, err))) return false;
        if (!(gl.d_argmax_id    = gl.dev_alloc<int32_t>(64, err))) return false;
        if (!(gl.d_argmax_val   = gl.dev_alloc<float>(64, err))) return false;
        if (!(gl.d_cand_cnt     = gl.dev_alloc<int32_t>(1, err))) return false;
        if (!(gl.d_cand_val     = gl.dev_alloc<float>(1024, err))) return false;
        if (!(gl.d_cand_id      = gl.dev_alloc<int32_t>(1024 + 64, err))) return false;

        const bool embedded_mtp = cfg_.gguf_mtp_block >= 0 && opts.mtp_dir.empty();
        const bool use_gguf_mtp = impl_->has_mtp_gguf || embedded_mtp;
        if (opts.load_mtp && cfg_.has_mtp && (use_gguf_mtp || impl_->st.find("mtp_linear.weight"))) {
            auto& m = impl_->mtp;
            m.gpu_slot = n_gpus - 1;
            if (use_gguf_mtp) {
                const NcGgufDir& msrc = impl_->has_mtp_gguf ? impl_->mtp_gguf : impl_->gguf;
                const std::string bp = impl_->has_mtp_gguf
                    ? impl_->mtp_gguf_bpref
                    : ("blk." + std::to_string(cfg_.gguf_mtp_block));
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.enorm.weight", H, m.norm_e, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.hnorm.weight", H, m.norm_h, err)) return false;
                if (!impl_->gguf_upload_linear(msrc, gl, bp + ".nextn.eh_proj.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.shared_head_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".attn_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->gguf_load_dsa(msrc, gl, bp, cfg_, m.dsa, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(msrc, gl, bp, cfg_, m.moe, err, false)) return false;
            } else {
                if (!impl_->upload_bf16(gl, "mtp_norm_e.weight", H, m.norm_e, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm_h.weight", H, m.norm_h, err)) return false;
                if (!impl_->upload_linear(gl, "mtp_linear.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.attention_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->load_dsa(gl, "mtp_layers.0.attention", cfg_, m.dsa, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->load_moe_dense_only(gl, "mtp_layers.0", cfg_, false, m.moe, err)) return false;
            }
            if (!impl_->alloc_dsa_cache(gl, m.cache, cfg_, opts, opts.max_ctx, err)) return false;
            if (!(gl.d_mtp_concat     = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * 2 * H, err))) return false;
            if (!(gl.d_mtp_x          = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            if (!(gl.d_mtp_res        = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            if (!(impl_->d_draft_p = gl.dev_alloc<float>(33, err))) return false;
            impl_->max_eb_total = std::max(impl_->max_eb_total, m.moe.eb.total());
            m.loaded = true;
            placement_.mtp_loaded = true;
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)(n_gpus - 1)] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    // Allocate reusable FP8/K-quant prefill dequant scratch (sm_80+), Turing sm_75 FP16-TC scratch, or Pascal sm_61 FP32-SIMT scratch + promo ring
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t need = 0;
        const size_t max_q = std::max(g.max_fp8_elems, g.max_deq_elems);
        const size_t f32_io_need = (size_t)2 * (size_t)Tmax * g.max_linear_io;
        if (nc_use_fp32_prefill(g.dev_id)) {
            need = (std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io) * 2u;
        } else if (!g.has_bf16_tc) {
            need = std::max(std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io, f32_io_need);
        } else if (max_q > 0) {
            // Sized by the weights that use it, not by the largest weight of any type; also enough for a whole chunk's recurrence blocks.
            need = !cfg_.is_gguf || nc_env_int("STRATA_BIG_SCRATCH", 0) ? std::max(max_q, f32_io_need)
                 : std::max({max_q, (size_t)2 * (size_t)Tmax * g.max_float_io, nc_gdp_wy_chunk_bytes(Tmax, cfg_.gdp_n_v_heads) / sizeof(__nv_bfloat16)});
            std::fprintf(stderr, "[nc]   Scratch area: %.0f MiB\n", (double)need * sizeof(__nv_bfloat16) / (1 << 20));
        }
        if (need > 0) {
            if (!(g.d_fp8_deq = g.dev_alloc<__nv_bfloat16>(need, err))) return false;
            g.fp8_deq_elems = need;
        }
        // Exact FP32 WY chunked GDP prefill scratch: reuse d_fp8_deq or d_idx_scores at 0 extra VRAM when large enough,
        // else allocate a compact 64-tok sub-batch workspace (~18 MiB for Nano, ~30 MiB for Flash).
        if (cfg_.num_gdp_layers > 0 && cfg_.gdp_qk_head_dim == 128 && cfg_.gdp_v_head_dim == 64 && cfg_.gdp_num_householder == 3) {
            const size_t wy_min = nc_gdp_wy_workspace_bytes(32, cfg_.gdp_n_v_heads);
            const size_t wy_compact = nc_gdp_wy_workspace_bytes(64, cfg_.gdp_n_v_heads);
            const size_t idx_bytes = (size_t)std::min(Tmax, GpuCtx::IDX_TILE) * (size_t)opts.max_ctx * sizeof(float);
            if (g.d_fp8_deq != nullptr && g.fp8_deq_elems * sizeof(__nv_bfloat16) >= wy_min) {
                g.d_gdp_wy = g.d_fp8_deq;
                g.gdp_wy_bytes = g.fp8_deq_elems * sizeof(__nv_bfloat16);
            } else if (g.d_idx_scores != nullptr && idx_bytes >= wy_min) {
                g.d_gdp_wy = g.d_idx_scores;
                g.gdp_wy_bytes = idx_bytes;
            } else if ((g.d_gdp_wy = g.dev_alloc<uint8_t>(wy_compact, err)) != nullptr) {
                g.gdp_wy_bytes = wy_compact;
            } else {
                err.clear(); // non-fatal: fall back seamlessly to sequential k_gdp_recurrence_128x8
            }
            // Warm cuBLAS strided-batched FP32 SGEMM handle once at load so first pp512 never pays ~50ms cold init!
            if (g.d_gdp_wy != nullptr && g.cublas != nullptr) {
                float* wf = static_cast<float*>(g.d_gdp_wy);
                const float one = 1.0f, zero = 0.0f;
                cudaMemsetAsync(wf, 0, 768u * sizeof(float), g.stream);
                cublasSetStream(g.cublas, g.stream);
                cublasSgemmStridedBatched(g.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                          16, 16, 16, &one,
                                          wf, 16, 256,
                                          wf + 256, 16, 256,
                                          &zero,
                                          wf + 512, 16, 256, 1);
                cudaStreamSynchronize(g.stream);
            }
        }
        if (opts.promote_thresh > 0 && impl_->max_eb_total > 0) {
            for (int ri = 0; ri < GpuCtx::PROMO_RING; ++ri) {
                NC_CUDA_CHECK(nc_malloc_host(&g.h_promo_ring[ri], impl_->max_eb_total));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.promo_ring_ev[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream));
            }
        }
        const char* pcie_cold_env = std::getenv("STRATA_PCIE_COLD_PREFILL");
        const int pcie_cold_mode = pcie_cold_env ? std::atoi(pcie_cold_env) : -1; // -1=auto, 0=off, 1=force
        bool enable_cold_stage = false;
        int cold_min_t = 32;
        if (Tmax >= 32 && nc_expert_tc_ok(g.sm_version) && impl_->max_eb_total > 0 && !impl_->blocks.empty()) {
            if (pcie_cold_mode > 0) {
                enable_cold_stage = true;
                cold_min_t = 32;
            } else if (pcie_cold_mode < 0 && opts.peer_device < 0) {
                // Quick 2ms 16 MiB pinned H2D PCIe bandwidth probe: PCIe Gen4/5 x16 (>=22 GB/s) beats CPU AVX2;
                // PCIe Gen3 / x8 (<22 GB/s) or Peer multi-GPU stays on 3-way CPU AVX2 with 0 MiB staging VRAM.
                constexpr size_t PROBE_B = 16ULL << 20;
                void *h_pr = nullptr, *d_pr = nullptr;
                if (nc_malloc_host(&h_pr, PROBE_B) == cudaSuccess && cudaMalloc(&d_pr, PROBE_B) == cudaSuccess) {
                    std::memset(h_pr, 0, PROBE_B);
                    cudaEvent_t pe0 = nullptr, pe1 = nullptr;
                    cudaEventCreate(&pe0);
                    cudaEventCreate(&pe1);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaEventRecord(pe0, g.copy_stream);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaEventRecord(pe1, g.copy_stream);
                    cudaEventSynchronize(pe1);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, pe0, pe1);
#if defined(STRATA_USE_HIP)
                    {
                        // HIP events around async copies give 0 or absurd times on some Windows drivers: time the copies on the host clock instead
                        // (warm copy first, then three timed 16 MiB copies, all synchronized).
                        (void)cudaStreamSynchronize(g.copy_stream);
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int r = 0; r < 3; ++r) cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                        (void)cudaStreamSynchronize(g.copy_stream);
                        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        ms = (float)(s * 1e3 * (2.0 / 3.0));   // the formula below counts 2 copies
                    }
#endif
                    const double gbps = (ms > 1e-3f) ? ((2.0 * (double)PROBE_B) / ((double)ms * 1e6)) : 0.0;
                    cudaEventDestroy(pe0);
                    cudaEventDestroy(pe1);
                    const int eff_cpu_thr = (opts.cpu_threads > 0) ? opts.cpu_threads : nc_auto_cpu_threads();
                    if (gbps >= 36.0) {
                        enable_cold_stage = true;
                        cold_min_t = 32;
                    } else if (gbps >= 22.0 && Tmax >= 512 && eff_cpu_thr <= 12) {
                        enable_cold_stage = true;
                        cold_min_t = 512;
                    }
                    std::fprintf(stderr, "[nc]   GPU %d PCIe H2D probe: %.1f GB/s (CPU=%d thr) -> cold-expert GPU prefill %s\n",
                                 g.dev_id, gbps, eff_cpu_thr, enable_cold_stage ? "ON" : "OFF (CPU AVX2)");
                }
                if (d_pr) cudaFree(d_pr);
                if (h_pr) cudaFreeHost(h_pr);
            }
        }
        if (enable_cold_stage) {
            const int cslots = std::clamp((int)(((size_t)nc_env_int("STRATA_COLD_STAGE_MB", 64) << 20) / impl_->max_eb_total), 4, 128);
            const size_t max_tk = (size_t)Tmax * (size_t)cfg_.num_experts_per_tok;
            bool ok_cold = true;
            const bool want_w2_cols = opts.gpu_ids.size() == 1 && nc_env_int("STRATA_W2_COLS", 1) != 0;
            for (int bi = 0; bi < GpuCtx::COLD_STAGE_BUFS && ok_cold; ++bi) {
                if (nc_malloc_host(&g.h_cold_stage[bi], (size_t)cslots * impl_->max_eb_total) != cudaSuccess ||
                    nc_malloc_host(&g.h_cold_groups[bi], max_tk * sizeof(GpuExpertGroup)) != cudaSuccess ||
                    nc_malloc_host(&g.h_cold_tok[bi], max_tk * sizeof(int32_t)) != cudaSuccess ||
                    nc_malloc_host(&g.h_cold_wt[bi], max_tk * sizeof(float)) != cudaSuccess ||
                    !(g.d_cold_stage[bi]  = g.dev_alloc<uint8_t>((size_t)cslots * impl_->max_eb_total, err)) ||
                    !(g.d_cold_groups[bi] = g.dev_alloc<GpuExpertGroup>(max_tk, err)) ||
                    !(g.d_cold_tok[bi]    = g.dev_alloc<int32_t>(max_tk, err)) ||
                    !(g.d_cold_wt[bi]     = g.dev_alloc<float>(max_tk, err))) {
                    ok_cold = false;
                    err.clear();
                    break;
                }
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_copy[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_compute[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_compute[bi], g.stream));
            }
            if (ok_cold && want_w2_cols) {
                g.d_w2_rows = g.dev_alloc<uint8_t>((size_t)cslots * impl_->max_eb_total / 2, err);
                if (!g.d_w2_rows) err.clear();
                g.d_parts = g.dev_alloc<float>((size_t)GpuGroupPacket::MAX_TASKS * cfg_.expert_latent_dim * GpuCtx::PARTS, err);
                if (!g.d_parts) err.clear();
            }
            if (ok_cold) {
                g.cold_stage_slots = cslots;
                const size_t cb = (size_t)cslots * impl_->max_eb_total;
                std::memset(g.h_cold_stage[0], 0, cb);
                cudaMemcpyAsync(g.d_cold_stage[0], g.h_cold_stage[0], cb, cudaMemcpyHostToDevice, g.copy_stream);
                cudaStreamSynchronize(g.copy_stream);
                const auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < 4; ++r) cudaMemcpyAsync(g.d_cold_stage[0], g.h_cold_stage[0], cb, cudaMemcpyHostToDevice, g.copy_stream);
                cudaStreamSynchronize(g.copy_stream);
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                g.cold_copy_us = sec * 1e6 / (4.0 * cslots);
                std::fprintf(stderr, "[nc]   Bulk expert copy link: %.1f GB/s, %.0f us per expert\n", 4.0 * (double)cb / sec / 1e9, g.cold_copy_us);
                g.cold_stage_min_t = cold_min_t;
                g.cold_min_tok = (size_t)std::max(1, nc_env_int("STRATA_COLD_MIN_TOK", 3));
            }
        }
    }

    int peer_slots_per_layer = 0;
    if (opts.peer_device >= 0) {
        if (n_gpus != 1 || opts.peer_device == opts.gpu_ids[0]) {
            err = "Asymmetric --peer-device requires --gpus 1 and peer_device != primary gpu_id";
            return false;
        }
        int dev_count = 0;
        NC_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (opts.peer_device >= dev_count) {
            err = "Invalid --peer-device " + std::to_string(opts.peer_device) + " (only " + std::to_string(dev_count) + " CUDA devices)";
            return false;
        }
        auto& p = impl_->peer;
        p.dev_id = opts.peer_device;
        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, p.dev_id));
        p.dev_name = prop.name;
        p.sm_version = prop.major * 10 + prop.minor;
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.done_ev, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_h2d_groups, cudaEventDisableTiming));

        if (!(p.d_latent_in       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(p.d_moe_inter       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;
        if (!(p.d_latent_accum    = p.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(p.d_w1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_w2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_tok        = p.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_wt         = p.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(p.d_groups          = p.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_pkt        = p.dev_alloc<GpuTaskPacket>(PeerCtx::TASK_PKT_RING, err))) return false;
        if (!(p.d_group_pkt       = p.dev_alloc<GpuGroupPacket>(PeerCtx::GROUP_PKT_RING, err))) return false;
        if (!(p.d_blocks_finished = p.dev_alloc<int>(1, err))) return false;
        NC_CUDA_CHECK(cudaMemset(p.d_blocks_finished, 0, sizeof(int)));
        if (impl_->is_gguf) {
            if (!(p.d_moe_lat_q8   = p.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_glat_q8  = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_inter_q8 = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(I), err))) return false;
        }

        NC_CUDA_CHECK(nc_malloc_host(&p.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(nc_malloc_host(&p.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(nc_malloc_host(&p.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(nc_malloc_host(&p.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(nc_malloc_host(&p.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(nc_malloc_host(&p.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(nc_malloc_host(&p.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        NC_CUDA_CHECK(nc_malloc_host(&p.h_task_pkt, (size_t)PeerCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        NC_CUDA_CHECK(nc_malloc_host(&p.h_group_pkt, (size_t)PeerCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));

        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(nc_malloc_host(&p.h_latent_in_ring[ri], (size_t)Tmax * L * sizeof(__nv_bfloat16)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.in_h2d_ev[ri], cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_latent_out_ring[ri], (size_t)Tmax * L * sizeof(float),
                                        cudaHostAllocPortable | cudaHostAllocMapped));
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_peer[ri], (void*)p.h_latent_out_ring[ri], 0));
        }
        NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_done_flag, sizeof(uint32_t),
                                    cudaHostAllocPortable | cudaHostAllocMapped));
        *p.h_done_flag = 0;
        p.seq = 0;
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_peer, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[0].dev_id));
        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_main[ri], (void*)p.h_latent_out_ring[ri], 0));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.main_read_ev[ri], cudaEventDisableTiming));
        }
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_main, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        size_t p_free = 0, p_tot = 0;
        cudaMemGetInfo(&p_free, &p_tot);
        size_t p_reserve = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t p_avail = (p_free > p_reserve) ? (p_free - p_reserve) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            p_avail = std::min(p_avail, cap_b);
        }
        size_t sum_eb_all = 0;
        for (int b = 0; b < n_blocks; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) sum_eb_all += impl_->blocks[(size_t)b].moe.eb.total();
        }
        if (impl_->mtp.loaded) sum_eb_all += impl_->mtp.moe.eb.total();
        if (sum_eb_all > 0) {
            peer_slots_per_layer = (int)(p_avail / sum_eb_all);
            peer_slots_per_layer = std::min(peer_slots_per_layer, cfg_.num_experts);
        }
        placement_.peer_device = p.dev_id;
        placement_.peer_slots_per_moe = peer_slots_per_layer;
        placement_.peer_direct_signal = impl_->peer_direct_signal;
    }

    impl_->eprof_path = Impl::resolve_eprof_path(opts);
    placement_.eprof_loaded = Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, impl_->eprof_counts);

    int total_vram_exp = 0;
    int total_peer_exp = 0;
    int total_moe_exp = cfg_.num_moe_layers * cfg_.num_experts + (impl_->mtp.loaded ? cfg_.num_experts : 0);
    std::vector<int> blk_moe_idx(impl_->blocks.size(), -1);
    {
        int mi = 0;
        for (size_t b = 0; b < impl_->blocks.size(); ++b) {
            if (impl_->blocks[b].spec.ffn == FfnKind::MOE) blk_moe_idx[b] = mi++;
        }
    }
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);

        std::vector<std::pair<MoeLayerWeights*, int>> gpu_moes;
        for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) {
                gpu_moes.push_back({&impl_->blocks[(size_t)b].moe, blk_moe_idx[(size_t)b]});
            }
        }
        if (impl_->mtp.loaded && impl_->mtp.gpu_slot == gi) gpu_moes.push_back({&impl_->mtp.moe, -1});

        size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            avail_b = std::min(avail_b, cap_b);
        }
        if (opts.elastic) {
            const size_t gran = (size_t)nc_vmm_granularity(g.dev_id);
            avail_b = (avail_b > gran) ? (avail_b - gran) : 0;
        }
        int slots_per_layer = 0;
        if (!gpu_moes.empty()) {
            size_t sum_eb = 0;
            for (auto& pr : gpu_moes) sum_eb += pr.first->eb.total();
            if (sum_eb > 0) slots_per_layer = (int)(avail_b / sum_eb);
            slots_per_layer = std::min(slots_per_layer, cfg_.num_experts);
        }
        if (opts.elastic && !gpu_moes.empty() && slots_per_layer > 0) {
            size_t total_exp_bytes = 0;
            for (auto& pr : gpu_moes) {
                MoeLayerWeights* mp = pr.first;
                g.elastic_moes.push_back(mp);
                g.elastic_moe_off.push_back(total_exp_bytes);
                g.elastic_moe_max_slots.push_back(slots_per_layer);
                total_exp_bytes += (size_t)slots_per_layer * mp->eb.total();
            }
            if (!g.elastic_exp_vmm.reserve(g.dev_id, total_exp_bytes) ||
                !g.elastic_exp_vmm.map_range(0, g.elastic_exp_vmm.chunks(), [&]() {
                    return nc_vmm_chunk_new(g.dev_id, g.elastic_exp_vmm.granularity());
                })) {
                err = "CUDA VMM (--elastic) expert pool allocation failed on GPU " + std::to_string(g.dev_id);
                return false;
            }
            for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
                g.elastic_moes[i]->d_expert_pool = g.elastic_exp_vmm.base() + g.elastic_moe_off[i];
            }
        }
        placement_.vram_slots_per_moe[(size_t)gi] = slots_per_layer;
        // STRATA_SLOT_PLAN="7:95,5:60": extra GPU experts for some blocks, taken evenly from the others, so the total stays the same.
        std::unordered_map<const MoeLayerWeights*, int> slot_plan;
        if (const char* sp = std::getenv("STRATA_SLOT_PLAN"); sp && *sp && slots_per_layer > 0 && !opts.elastic && n_gpus == 1) {
            std::vector<const MoeLayerWeights*> rest;
            int extra = 0;
            for (size_t b = 0; b < impl_->blocks.size(); ++b) {
                auto& bw = impl_->blocks[b];
                if (bw.spec.ffn != FfnKind::MOE) continue;
                int add = 0;
                for (const char* q = sp; q && *q; q = std::strchr(q, ','), q = q ? q + 1 : nullptr) {
                    int pb = -1, pa = 0;
                    if (std::sscanf(q, "%d:%d", &pb, &pa) == 2 && pb == (int)b) add = pa;
                }
                if (add > 0) { add = std::min(add, cfg_.num_experts - slots_per_layer); slot_plan[&bw.moe] = slots_per_layer + add; extra += add; }
                else rest.push_back(&bw.moe);
            }
            const int nr = (int)rest.size();
            if (nr > 0 && extra < nr * slots_per_layer / 2) {
                for (int i = 0; i < nr; ++i) slot_plan[rest[(size_t)i]] = slots_per_layer - (extra * (i + 1) / nr - extra * i / nr);
                std::fprintf(stderr, "[nc]   Slot plan: %d extra GPU experts for %d blocks, %d to %d fewer in the others\n", extra, (int)slot_plan.size() - nr, extra / nr, (extra + nr - 1) / nr);
            } else slot_plan.clear();
        }
        auto slots_of = [&](const MoeLayerWeights* m) { const auto it = slot_plan.find(m); return it == slot_plan.end() ? slots_per_layer : it->second; };
        for (auto& pr : gpu_moes) {
            MoeLayerWeights* mp = pr.first;
            const int mi = pr.second;
            const uint64_t* hot_ptr = (placement_.eprof_loaded && mi >= 0 && mi < cfg_.num_moe_layers)
                ? (impl_->eprof_counts.data() + (size_t)mi * cfg_.num_experts) : nullptr;
            const bool use_gguf_exp = (mp->gguf_src != nullptr);
            PeerCtx* peer_arg = (gi == 0 && impl_->peer.active()) ? &impl_->peer : nullptr;
            int peer_sl_arg   = (gi == 0 && impl_->peer.active()) ? peer_slots_per_layer : 0;
            bool ok = use_gguf_exp
                ? impl_->gguf_load_moe_experts_placed(g, *mp, cfg_, slots_of(mp), opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr)
                : impl_->load_moe_experts_placed(g, *mp, cfg_, slots_of(mp), opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr);
            if (!ok) return false;
            if (opts.promote_thresh > 0 && !mp->pinned_mxfp4_no_host) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&mp->promo_ev, cudaEventDisableTiming));
            }
            total_vram_exp += mp->vram_slots;
            total_peer_exp += mp->peer_vram_slots;
            total_ram_bytes += mp->host_arena_bytes;
            placement_.expert_vram_gib[(size_t)gi] += (double)((size_t)mp->vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
            placement_.peer_expert_vram_gib += (double)((size_t)mp->peer_vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
        }
    }
    placement_.total_vram_experts = total_vram_exp;
    placement_.total_peer_experts = total_peer_exp;
    placement_.total_moe_experts = total_moe_exp;
    placement_.expert_ram_gib = (double)total_ram_bytes / (1024.0 * 1024.0 * 1024.0);

    // Opportunistic BF16 dense prefill cache in leftover VRAM (never steals expert/KV headroom).
    // Eliminates repeated per-chunk dequantization of quantized dense weights during long prefill.
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        if (!g.has_bf16_tc) continue;
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        const size_t keep_b = std::max<size_t>(256ULL << 20, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0));
        size_t budget_b = (fb > keep_b) ? (fb - keep_b) : 0;
        if (budget_b < (64ULL << 20)) continue;
        int cached_cnt = 0;
        size_t cached_bytes = 0;
        auto try_cache = [&](NcLinearWeight& w) {
            if (!nc_can_cache_linear_bf16(w)) return;
            const size_t bytes = (size_t)w.N * (size_t)w.K * sizeof(__nv_bfloat16);
            if (bytes > budget_b) return;
            std::string cerr;
            __nv_bfloat16* p = g.dev_alloc<__nv_bfloat16>((size_t)w.N * (size_t)w.K, cerr);
            if (!p) { budget_b = 0; return; }
            nc_cache_linear_bf16(w, p, g.stream);
            w.bf16 = p;
            budget_b -= bytes;
            cached_bytes += bytes;
            cached_cnt++;
        };
        for (auto& bw : impl_->blocks) {
            if (bw.gpu_slot != gi) continue;
            if (bw.spec.mixer == MixerKind::GDP) {
                try_cache(bw.gdp.w_fused_in);
                try_cache(bw.gdp.wq); try_cache(bw.gdp.wk); try_cache(bw.gdp.wv);
                try_cache(bw.gdp.wo_gate); try_cache(bw.gdp.w_decay); try_cache(bw.gdp.w_beta);
                try_cache(bw.gdp.wo);
            } else {
                try_cache(bw.dsa.w_fused_in);
                try_cache(bw.dsa.wq); try_cache(bw.dsa.wk); try_cache(bw.dsa.wv); try_cache(bw.dsa.wo);
                try_cache(bw.dsa.idx_wq_b); try_cache(bw.dsa.idx_wk); try_cache(bw.dsa.idx_w_proj);
            }
            if (bw.spec.ffn == FfnKind::DENSE) {
                try_cache(bw.dense.w1); try_cache(bw.dense.w2);
            } else {
                try_cache(bw.moe.gate); try_cache(bw.moe.down_proj); try_cache(bw.moe.up_proj);
                try_cache(bw.moe.shared_w1); try_cache(bw.moe.shared_w2);
            }
        }
        if (cached_cnt > 0) {
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            placement_.dense_gib[(size_t)gi] += (double)cached_bytes / (1024.0 * 1024.0 * 1024.0);
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc]   GPU %d: dense BF16 prefill cache = %d weights (%.2f GiB)\n",
                             g.dev_id, cached_cnt, (double)cached_bytes / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    // Experts in RAM: w2 by column, so the CPU never reads the columns of zero middle values. STRATA_W2_COLS=0 keeps rows.
    if (n_gpus == 1 && opts.peer_device < 0 && opts.promote_thresh <= 0 && !opts.elastic && nc_env_int("STRATA_W2_COLS", 1) &&
        (impl_->gpus[0].cold_stage_slots <= 0 || impl_->gpus[0].d_w2_rows) && CpuMxfp4Pool::can_use_cols(cfg_.expert_latent_dim, cfg_.expert_hidden_dim)) {
        const auto t0 = std::chrono::steady_clock::now();
        const size_t cells = (size_t)cfg_.expert_latent_dim * cfg_.expert_hidden_dim;
        std::vector<std::pair<MoeLayerWeights*, int>> todo;
        for (MoeLayerWeights* mp : impl_->moe_layers()) {
            MoeLayerWeights& m = *mp;
            if (!m.host_arena || m.is_kquant || m.eb.w2_packed != cells / 2 || m.eb.w2_scale != cells / 32) continue;
            if (!std::all_of(m.slices.begin(), m.slices.end(), [](const HostExpertSlice& s) { return s.fmt == ExpertFmt::MXFP4; })) continue;
            m.w2_cols = true;
            for (int e = 0; e < (int)m.slices.size(); ++e)
                if (!(m.pinned_mxfp4_no_host && m.expert_to_slot[(size_t)e] >= 0)) todo.push_back({&m, e});
        }
        std::atomic<size_t> next{0};
        std::vector<std::thread> th;
        for (int t = 0; t < std::min(8, nc_usable_cpu_count()); ++t) th.emplace_back([&] {
            std::vector<uint8_t> tmp;
            for (size_t i; (i = next.fetch_add(1)) < todo.size();) Impl::turn_host_w2(*todo[i].first, cfg_, const_cast<uint8_t*>(todo[i].first->host_w1_p(todo[i].second)), tmp);
        });
        for (auto& x : th) x.join();
        std::fprintf(stderr, "[nc]   %zu experts in RAM turned to column order in %.1f s: the CPU skips zero middle values\n", todo.size(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        // The same for the experts in VRAM. STRATA_VRAM_COLS=0 keeps rows there.
        GpuCtx& g = impl_->gpus[0];
        const int L = cfg_.expert_latent_dim, I = cfg_.expert_hidden_dim;
        if (nc_env_int("STRATA_VRAM_COLS", 1) && g.cold_stage_slots > 0 && g.d_w2_rows && g.d_parts && L % 256 == 0 && I % 512 == 0) {
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            NC_CUDA_CHECK(cudaDeviceSynchronize());
            int n_turned = 0;
            for (MoeLayerWeights* mp : impl_->moe_layers()) {
                MoeLayerWeights& m = *mp;
                if (!m.w2_cols || m.vram_slots <= 0) continue;
                const size_t w1b = m.eb.w1_packed + m.eb.w1_scale, w2b = m.eb.w2_packed + m.eb.w2_scale;
                for (int s0 = 0; s0 < m.vram_slots; s0 += g.cold_stage_slots) {
                    const int n = std::min(g.cold_stage_slots, m.vram_slots - s0);
                    nc_mxfp4_w2_turn(g.d_w2_rows, w2b, m.gpu_slot_base(s0, m.eb) + w1b, m.eb.total(), n, L, I, true, g.stream);
                    for (int i = 0; i < n; ++i) NC_CUDA_CHECK(cudaMemcpyAsync(m.gpu_slot_base(s0 + i, m.eb) + w1b, g.d_w2_rows + (size_t)i * w2b, w2b, cudaMemcpyDeviceToDevice, g.stream));
                }
                m.v_cols = true;
                n_turned += m.vram_slots;
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            std::fprintf(stderr, "[nc]   %d experts in VRAM turned too: writing skips them there as well\n", n_turned);
        }
    }

    if (!impl_->gpus.empty() && impl_->gpus[0].cold_stage_slots > 0) {
        // The driver pins at most its GTT size (half of RAM by default), so some layers may stay unpinned and go through staging.
        const size_t cap = (size_t)nc_env_int("STRATA_PIN_GIB", 20) << 30;
        size_t pinned = 0;
        int n_pin = 0, n_moe = 0;
        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[0].dev_id));
        for (MoeLayerWeights* mp : impl_->moe_layers()) {
            MoeLayerWeights& m = *mp;
            if (!m.host_arena) continue;
            ++n_moe;
            if (pinned + m.host_arena_bytes > cap) continue;
            if (cudaHostRegister(m.host_arena.get(), m.host_arena_bytes, 0) != cudaSuccess) { (void)cudaGetLastError(); break; }
            m.arena_pinned = true;
            pinned += m.host_arena_bytes;
            ++n_pin;
        }
        std::fprintf(stderr, "[nc]   Bulk expert copy ON: %d of %d layers pinned (%.1f GiB), %d experts per batch, CPU keeps experts with < %d tokens\n",
                     n_pin, n_moe, (double)pinned / (1ULL << 30), impl_->gpus[0].cold_stage_slots, (int)impl_->gpus[0].cold_min_tok);
        nc_print_huge_pages();
    }

    if (nc_env_int("STRATA_MXFP4_ONLY", 0) && impl_->kquant_expert_count > 0) {
        err = "STRATA_MXFP4_ONLY=1, but this model has K-quant experts";
        return false;
    }
    if (n_gpus == 1 && opts.peer_device < 0 && impl_->gpus[0].cold_stage_slots > 0 && nc_env_int("STRATA_PUMP", 1)) impl_->pump.start(impl_->gpus[0]);
    if (n_gpus == 1 && opts.peer_device < 0 && opts.promote_thresh <= 0 && !opts.elastic && !impl_->mover_start(impl_->gpus[0], cfg_, err)) return false;
    if (impl_->lend.on) impl_->lend_setup(impl_->gpus[0]);

    impl_->cpu_pool = std::make_unique<CpuMxfp4Pool>(opts.cpu_threads);
    if (opts.lookup_min_match > 0) {
        const int min_m = std::max(3, opts.lookup_min_match);
        impl_->suffix_drafter = std::make_unique<strata::spec::SuffixDrafter>(
            min_m, 32, (size_t)std::max(opts.ctx_of(0), 16384));
        impl_->suffix_drafter->configure_from_env();
        impl_->suffix_synced_len = 0;
        for (size_t i = 1; i < impl_->parked.size(); ++i) {
            auto& p = impl_->parked[i];
            p.suffix_drafter = std::make_unique<strata::spec::SuffixDrafter>(min_m, 32, (size_t)std::max(opts.ctx_of((int)i), 16384));
            p.suffix_drafter->configure_from_env();
            for (size_t k = 0; k < p.gdp_states.size(); ++k) {   // only used within one step, so all conversations share it
                p.gdp_states[k].q_conv_hist = impl_->gdp_states[k].q_conv_hist;
                p.gdp_states[k].k_conv_hist = impl_->gdp_states[k].k_conv_hist;
                p.gdp_states[k].v_conv_hist = impl_->gdp_states[k].v_conv_hist;
                p.gdp_states[k].ssm_hist = impl_->gdp_states[k].ssm_hist;
            }
        }
    }
    if (!opts.mmproj_path.empty()) {
        if (!impl_->mmproj.load(opts.mmproj_path, opts.gpu_ids[0], err)) return false;
        if (impl_->mmproj.config().projection_dim != cfg_.dim) {
            err = "mmproj projection_dim (" + std::to_string(impl_->mmproj.config().projection_dim) +
                  ") != model dim (" + std::to_string(cfg_.dim) + ")";
            return false;
        }
    }
    if (impl_->ck && !ckpt_open(err)) return false;
    reset_state();

    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loaded in %.2fs | CPU=%d thr (mxfp4=%s, sk=%s) | FP8=%d KQ_lin=%d KQ_exp=%d SK=%d | P2P=%d | overlap=%d | promote=%d | MTP=%d | eprof=%d | kv=%s | chunk=%d\n",
                     load_s, impl_->cpu_pool->num_threads(), active_mxfp4_cpu_isa(), strata::quant::sk::active_sk_isa(),
                     impl_->fp8_linear_count, impl_->kquant_linear_count, impl_->kquant_expert_count, impl_->sk_expert_count,
                     (int)impl_->p2p_ok, (int)opts.shortcut_overlap, opts.promote_thresh, (int)impl_->mtp.loaded,
                     (int)placement_.eprof_loaded, nc_kv_type_name(opts.kv_type), opts_.max_chunk);
        for (int gi = 0; gi < n_gpus; ++gi) {
            const auto& g = impl_->gpus[(size_t)gi];
            const char* pf_tag = nc_use_fp32_prefill(g.dev_id) ? "FP32-SIMT"
                               : (g.has_bf16_tc ? "BF16-TC" : "FP16-TC");
            if (nc_env_int("STRATA_VRAM_LOG", 0))
                for (const auto& kv : g.alloc_by_line)
                    if (kv.second.first >= (8u << 20)) std::fprintf(stderr, "[vram] line %d: %.1f MiB in %d parts\n", kv.first, (double)kv.second.first / (1 << 20), kv.second.second);
            std::fprintf(stderr, "[nc]   GPU %d (%s, sm_%d %s, blocks %d..%d): dense=%.2f GiB, kv+scratch=%.2f GiB, experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         opts.gpu_ids[(size_t)gi], g.dev_name.c_str(), g.sm_version, pf_tag,
                         placement_.block_start[(size_t)gi], placement_.block_end[(size_t)gi] - 1,
                         placement_.dense_gib[(size_t)gi], placement_.kv_state_gib[(size_t)gi],
                         placement_.expert_vram_gib[(size_t)gi],
                         placement_.vram_slots_per_moe[(size_t)gi], cfg_.num_experts,
                         100.0 * placement_.vram_slots_per_moe[(size_t)gi] / cfg_.num_experts);
        }
        if (impl_->peer.active()) {
            std::fprintf(stderr, "[nc]   Peer GPU %d (%s, sm_%d, direct_signal=%d): experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         impl_->peer.dev_id, impl_->peer.dev_name.c_str(), impl_->peer.sm_version,
                         (int)impl_->peer_direct_signal, placement_.peer_expert_vram_gib,
                         placement_.peer_slots_per_moe, cfg_.num_experts,
                         100.0 * placement_.peer_slots_per_moe / cfg_.num_experts);
        }
        std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM experts: %.2f GiB\n",
                     total_vram_exp + total_peer_exp, total_moe_exp,
                     100.0 * (total_vram_exp + total_peer_exp) / total_moe_exp,
                     total_peer_exp, placement_.expert_ram_gib);
    }
    return true;
}

void NcEngine::reset_state() {
    ckpt_flush(active_slot_);
    if (impl_->ck) {   // queued saves of this slot read its KV rows: they finish before the rows change
        ckpt_wait(active_slot_);
        impl_->ck->last_save[(size_t)active_slot_] = 0;
    }
    cur_pos_ = 0;
    active_tokens_.clear();
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
    impl_->mtp_accept_ema = 0.70;
    impl_->mtp_eff_depth = opts_.mtp_depth;
    impl_->mtp_cooldown = 0;
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        if (bw.spec.mixer == MixerKind::GDP) {
            auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            cudaMemsetAsync(gs.q_conv, 0, (size_t)cfg_.gdp_q_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.k_conv, 0, (size_t)cfg_.gdp_k_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.v_conv, 0, (size_t)cfg_.gdp_v_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.ssm, 0, (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float), g.stream);
        }
    }
    if (impl_->mtp.loaded) impl_->mtp.pos = 0;
    impl_->shrink_kv_to_init(cfg_, opts_, stats_);
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
    }
}

bool NcEngine::set_tap_log(std::FILE* fa, std::FILE* fb, int from) {
    const bool was_ok = !impl_->tap_bad;
    impl_->tap_fa = fa; impl_->tap_fb = fb; impl_->tap_from = std::max(0, from); impl_->tap_bad = false;
    if (fb) {   // version B needs the final readout weights (the GGUF holds them prebaked: used as they are)
        auto& gl = impl_->gpus.back();
        cudaSetDevice(gl.dev_id);
        if (cfg_.num_residuals != 3 || !cfg_.is_gguf ||
            cudaMemcpy(impl_->tap_ro, gl.d_readout_logit, 3 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) impl_->tap_bad = true;
    }
    return was_ok;
}

void NcEngine::select_slot(int i) {
    if (i == active_slot_ || i < 0 || i >= (int)impl_->parked.size()) return;
    auto swap_with = [&](Impl::SlotState& s) {
        std::swap(impl_->gdp_states, s.gdp_states);
        std::swap(impl_->dsa_caches, s.dsa_caches);
        std::swap(impl_->checkpoints, s.checkpoints);
        std::swap(impl_->prefix_kv, s.prefix_kv);
        std::swap(active_tokens_, s.active_tokens);
        std::swap(cur_pos_, s.cur_pos);
        std::swap(stats_, s.stats);
        std::swap(impl_->suffix_drafter, s.suffix_drafter);
        std::swap(impl_->suffix_synced_len, s.suffix_synced_len);
        std::swap(impl_->image_rows, s.image_rows);
    };
    swap_with(impl_->parked[(size_t)active_slot_]);
    swap_with(impl_->parked[(size_t)i]);
    active_slot_ = i;
}

int NcEngine::slot_match(int i, const int* token_ids, int prompt_len, int* held) const {
    const bool act = i == active_slot_;
    const auto& p = impl_->parked[(size_t)i];
    const auto& kv = act ? impl_->prefix_kv : p.prefix_kv;
    const auto& cps = act ? impl_->checkpoints : p.checkpoints;
    const auto& toks = act ? active_tokens_ : p.active_tokens;
    const int pos = act ? cur_pos_ : p.cur_pos;
    if (held) *held = pos;
    if (!token_ids || prompt_len <= 1) return 0;
    if (pos > 0 && pos <= prompt_len - 1 && (int)toks.size() == pos && (int)kv.kv_tokens.size() >= pos &&
        std::equal(toks.begin(), toks.end(), token_ids) && std::equal(toks.begin(), toks.end(), kv.kv_tokens.begin())) return pos;
    const int b = kv.find_best_checkpoint_idx(token_ids, prompt_len - 1, impl_->mtp.loaded, cps);
    return b >= 0 ? cps[(size_t)b].pos : 0;
}

bool NcEngine::move_slot_here(int from, std::string& err) {
    const int to = active_slot_;
    if (from == to || from < 0 || from >= (int)impl_->parked.size()) { err = "move_slot_here: bad slot"; return false; }
    if (impl_->gpus.size() != 1 || impl_->mtp.loaded || opts_.elastic) { err = "move_slot_here: one GPU, no MTP, no --elastic"; return false; }
    auto& P = impl_->parked[(size_t)from];
    const size_t rows = P.prefix_kv.kv_tokens.size();   // all that hold something: its checkpoints may reach past its position
    ckpt_flush(from);
    if (P.cur_pos < 0 || (size_t)P.cur_pos > rows || rows > (size_t)opts_.ctx_of(from) || rows > (size_t)opts_.ctx_of(to)) {
        err = "move_slot_here: " + std::to_string(rows) + " tokens do not fit";
        ckpt_wait(from);   // it is loaded from disk instead
        return false;
    }
    reset_state();   // waits for the saves that read this slot's rows; those of `from` go on, its rows are only read here
    if (impl_->ck && impl_->ck->verify)
        nc_ckpt_verify_log("move-from", from, impl_->ck->geo, impl_->ck->blocks, P.gdp_states, P.dsa_caches,
                           impl_->gpus[0].d_saved_last_h, P.active_tokens.data(), P.cur_pos, impl_->gpus[0].stream);
    const auto t0 = std::chrono::steady_clock::now();
    impl_->checkpoints.clear();
    impl_->prefix_kv.clear();
    auto& g = impl_->gpus[0];
    cudaSetDevice(g.dev_id);
    const size_t kv_row = nc_kv_row_bytes(cfg_.head_dim, opts_.kv_type), idx_row = (size_t)cfg_.dsa_head_dim * sizeof(__nv_bfloat16);
    bool ok = true;
    auto copy = [&](void* dst, const void* src, size_t n) {
        if (n) ok = ok && cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, g.stream) == cudaSuccess;
    };
    for (size_t l = 0; l < impl_->dsa_caches.size(); ++l) {
        const auto& a = P.dsa_caches[l];
        auto& b = impl_->dsa_caches[l];
        copy(b.k_cache, a.k_cache, rows * kv_row);
        copy(b.v_cache, a.v_cache, rows * kv_row);
        copy(b.idx_k_cache, a.idx_k_cache, rows * idx_row);
    }
    for (size_t l = 0; l < impl_->gdp_states.size(); ++l) {
        const auto& a = P.gdp_states[l];
        auto& b = impl_->gdp_states[l];
        copy(b.q_conv, a.q_conv, (size_t)cfg_.gdp_q_dim() * 3 * 2);
        copy(b.k_conv, a.k_conv, (size_t)cfg_.gdp_k_dim() * 3 * 2);
        copy(b.v_conv, a.v_conv, (size_t)cfg_.gdp_v_dim() * 3 * 2);
        copy(b.ssm, a.ssm, (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float));
    }
    ok = cudaStreamSynchronize(g.stream) == cudaSuccess && ok;
    if (!ok) {
        err = "move_slot_here: copy on the GPU failed";
        reset_state();
        ckpt_wait(from);   // it is loaded from disk instead
        return false;
    }
    impl_->checkpoints = std::move(P.checkpoints);
    impl_->prefix_kv = std::move(P.prefix_kv);
    active_tokens_ = std::move(P.active_tokens);
    cur_pos_ = P.cur_pos;
    P.checkpoints.clear();
    P.prefix_kv.clear();
    P.active_tokens.clear();
    P.cur_pos = 0;
    if (P.suffix_drafter) P.suffix_drafter->reset();
    P.suffix_synced_len = 0;
    impl_->trace[(size_t)to].merge(impl_->trace[(size_t)from]);
    impl_->trace[(size_t)from].begin({});   // its rows are still there
    if (impl_->ck) {
        impl_->ck->last_save[(size_t)to] = impl_->ck->last_save[(size_t)from];
        impl_->ck->last_save[(size_t)from] = 0;
        if (impl_->ck->verify) nc_ckpt_verify_log("move", to, impl_->ck->geo, impl_->ck->blocks, impl_->gdp_states, impl_->dsa_caches,
                                                  g.d_saved_last_h, active_tokens_.data(), cur_pos_, g.stream);
    }
    if (!opts_.quiet)
        std::fprintf(stderr, "[nc] slot %d -> %d: moved %zu tokens in %.1f ms\n", from, to, rows,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

bool NcEngine::save_prefix_checkpoint(int ckpt_kind) {
    if (impl_->ck) ckpt_point(active_slot_, ckpt_kind);
    std::string err;
    if (cur_pos_ <= 0 || (int)active_tokens_.size() != cur_pos_) return false;
    if ((int)impl_->prefix_kv.kv_tokens.size() < cur_pos_) return false;
    for (int i = 0; i < cur_pos_; ++i) {
        int t = active_tokens_[(size_t)i];
        if (t < 0 || impl_->prefix_kv.kv_tokens[(size_t)i] != t) return false; // physical KV must match active tokens
    }
    if (impl_->mtp.loaded && (impl_->mtp.pos < 0 || impl_->mtp.pos > (int)impl_->prefix_kv.mtp_kv_tokens.size())) {
        return false;
    }

    Impl::PrefixCheckpoint cp;
    cp.pos = cur_pos_;
    cp.mtp_pos = impl_->mtp.loaded ? impl_->mtp.pos : 0;
    cp.tokens = active_tokens_;
    if (impl_->mtp.loaded && cp.mtp_pos > 0) {
        cp.mtp_tokens.assign(impl_->prefix_kv.mtp_kv_tokens.begin(),
                             impl_->prefix_kv.mtp_kv_tokens.begin() + cp.mtp_pos);
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    cp.gdp.resize((size_t)cfg_.num_gdp_layers);

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        const auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
        auto& snap = cp.gdp[(size_t)bw.spec.gdp_idx];
        snap.q_conv.resize(q_bytes);
        snap.k_conv.resize(k_bytes);
        snap.v_conv.resize(v_bytes);
        snap.ssm.resize(s_bytes);
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.q_conv.data(), gs.q_conv, q_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.k_conv.data(), gs.k_conv, k_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.v_conv.data(), gs.v_conv, v_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.ssm.data(),    gs.ssm,    s_bytes, cudaMemcpyDeviceToHost, g.stream));
    }

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    cp.saved_last_h.resize((size_t)cfg_.dim);
    NC_CUDA_CHECK(cudaMemcpyAsync(cp.saved_last_h.data(), gl.d_saved_last_h,
                                  (size_t)cfg_.dim * 2, cudaMemcpyDeviceToHost, gl.stream));

    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }

    for (auto& existing : impl_->checkpoints) {
        if (existing.pos == cp.pos && existing.tokens == cp.tokens) {
            existing = std::move(cp);
            return true;
        }
    }
    if (impl_->checkpoints.size() >= Impl::kMaxCheckpoints) {
        impl_->checkpoints.erase(impl_->checkpoints.begin());
    }
    impl_->checkpoints.push_back(std::move(cp));
    return true;
}

int NcEngine::reuse_prefix(const int* token_ids, int prompt_len, std::string& err, const NcKeepId& who) {
    // The slot's paused reply goes on: nothing to save. For everything else it is saved now, before its rows or state change,
    // and as the one whose it is.
    if (!nc_reply_goes_on(active_tokens_, cur_pos_, token_ids, prompt_len)) ckpt_flush(active_slot_);
    const bool many = impl_->trace[(size_t)active_slot_].begin(who);
    const int r = reuse_prefix_impl(token_ids, prompt_len, err);
    if (many && wipe_slot(active_slot_, false)) impl_->trace[(size_t)active_slot_].before.clear();
    return r;
}

bool NcEngine::wipe_slot(int slot, bool all) {
    const int back = active_slot_;
    select_slot(slot);
    auto* C = impl_->ck.get();
    if (C && C->saver) {   // nothing reads what is overwritten
        if (all) C->saver->wait_slot(slot);
        else C->saver->wait_slot_rows(slot, cur_pos_);
    }
    auto blank = [](std::vector<int>& v, size_t from) {
        for (volatile int* p = v.data() + std::min(from, v.size()); p != v.data() + v.size(); ++p) *p = 0;
        if (v.size() > from) v.resize(from);
    };
    if (all) {
        blank(active_tokens_, 0);
        cur_pos_ = 0;
        if (impl_->suffix_drafter) impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
        impl_->image_rows.clear();
        if (C && C->saver) { C->last_save[(size_t)slot] = 0; C->unsaved[(size_t)slot] = {}; }
    }
    const size_t keep = (size_t)cur_pos_;
    auto& cps = impl_->checkpoints;   // those further on, or of another text
    for (auto it = cps.begin(); it != cps.end();) {
        if (!all && (size_t)it->pos <= keep && it->tokens.size() <= active_tokens_.size() &&
            std::equal(it->tokens.begin(), it->tokens.end(), active_tokens_.begin())) { ++it; continue; }
        blank(it->tokens, 0);
        it = cps.erase(it);
    }
    blank(impl_->prefix_kv.kv_tokens, keep);
    if (all) blank(impl_->prefix_kv.mtp_kv_tokens, 0);
    bool ok = true;
    // STRATA_FORGET_VERIFY=1 (test only): what was overwritten is read back from the card.
    static const bool verify = nc_env_int("STRATA_FORGET_VERIFY", 0) != 0;
    std::vector<std::pair<const uint8_t*, size_t>> wiped;
    const size_t kv_row = nc_kv_row_bytes(cfg_.head_dim, opts_.kv_type), idx_row = (size_t)cfg_.dsa_head_dim * sizeof(__nv_bfloat16);
    for (const auto& bw : impl_->blocks) {
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        auto zero = [&](void* p, size_t from, size_t n) {
            if (p && n) ok = cudaMemsetAsync(static_cast<uint8_t*>(p) + from, 0, n, g.stream) == cudaSuccess && ok;
            if (p && n && verify) wiped.push_back({static_cast<const uint8_t*>(p) + from, n});
        };
        if (bw.spec.mixer == MixerKind::GDP) {
            if (!all) continue;
            auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            zero(gs.q_conv, 0, (size_t)cfg_.gdp_q_dim() * 3 * 2);
            zero(gs.k_conv, 0, (size_t)cfg_.gdp_k_dim() * 3 * 2);
            zero(gs.v_conv, 0, (size_t)cfg_.gdp_v_dim() * 3 * 2);
            zero(gs.ssm, 0, (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float));
        } else {
            const size_t rows = (size_t)(opts_.elastic ? std::min(opts_.ctx_of(slot), g.kv_mapped_tokens) : opts_.ctx_of(slot));
            if (rows <= keep) continue;
            auto& dc = impl_->dsa_caches[(size_t)bw.spec.dsa_idx];
            zero(dc.k_cache, keep * kv_row, (rows - keep) * kv_row);
            zero(dc.v_cache, keep * kv_row, (rows - keep) * kv_row);
            zero(dc.idx_k_cache, keep * idx_row, (rows - keep) * idx_row);
        }
    }
    if (C && C->saver) {   // the snapshot of the slot's last save point, once it was copied out
        auto& g = impl_->gpus[0];
        cudaSetDevice(g.dev_id);
        ok = cudaStreamWaitEvent(g.stream, C->snap_done[(size_t)slot], 0) == cudaSuccess &&
             cudaMemsetAsync(C->snap[(size_t)slot], 0, (size_t)C->geo.state_bytes(), g.stream) == cudaSuccess && ok;
    }
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        ok = cudaStreamSynchronize(g.stream) == cudaSuccess && ok;
    }
    if (verify) {
        std::vector<uint8_t> h(16u << 20);
        size_t bytes = 0, left = 0;
        for (const auto& [p, n] : wiped)
            for (size_t at = 0; at < n; at += h.size()) {
                const size_t k = std::min(h.size(), n - at);
                if (cudaMemcpy(h.data(), p + at, k, cudaMemcpyDeviceToHost) != cudaSuccess) { left += k; continue; }
                left += k - (size_t)std::count(h.begin(), h.begin() + (long)k, 0);
                bytes += k;
            }
        std::fprintf(stderr, "[ckpt] verify wiped slot=%d from=%zu: %.1f MB read back, %zu bytes not empty\n", slot, keep, (double)bytes / 1e6, left);
    }
    select_slot(back);
    return ok;
}

bool NcEngine::forget(const NcKeepId& who, std::string& err) {
    if (who.zero()) { err = "no conversation"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    auto* C = impl_->ck && impl_->ck->saver ? impl_->ck.get() : nullptr;
    const ckpt::Owner o{who.lo, who.hi};
    if (C) {   // no save of it begins or ends from here on
        for (size_t i = 0; i < impl_->trace.size(); ++i) if (impl_->trace[i].owner == who) C->unsaved[i] = {};
        C->saver->drop(o);
    }
    int slots = 0;
    bool ok = true;
    for (int i = 0; i < (int)impl_->trace.size(); ++i) {
        auto& t = impl_->trace[(size_t)i];
        const bool all = t.owner == who;
        if (!all && !t.had(who)) continue;
        ++slots;
        if (!wipe_slot(i, all)) { ok = false; err = "a slot could not be overwritten"; continue; }
        if (all) t = {}; else t.before.clear();
    }
    ckpt::Forgotten f;
    if (C) {
        {
            auto hold = C->saver->hold();
            std::string e;
            if (!C->store.forget(o, f, e)) { ok = false; err = e; }
            if (C->stage) std::memset(C->stage, 0, C->stage_bytes);
        }
        C->saver->wipe_buffers();
        for (auto* b : C->load_bufs) std::memset(b, 0, ckpt::kBlockBytes);   // loads only run in a turn, and end in it
    }
    std::fprintf(stderr, "[ckpt] forgot a conversation%s: %d points (%.1f MB), %d slots in %.1f ms\n", ok ? "" : " ONLY IN PART", f.nodes,
                 (double)f.bytes / 1e6, slots, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return ok;
}

int NcEngine::reuse_prefix_impl(const int* token_ids, int prompt_len, std::string& err) {
    (void)err;
    reused_from_disk_ = 0;
    if (!token_ids || prompt_len <= 1) {
        reset_state();
        return 0;
    }
    const int max_match = prompt_len - 1; // leave >= 1 token to forward for output logits

    // Fast path: exact append onto active KV + GDP state (zero copy, zero rollback)
    if (cur_pos_ > 0 && cur_pos_ <= max_match &&
        (int)active_tokens_.size() == cur_pos_ &&
        (int)impl_->prefix_kv.kv_tokens.size() >= cur_pos_ &&
        (!impl_->mtp.loaded || (impl_->mtp.pos >= 0 && impl_->mtp.pos <= (int)impl_->prefix_kv.mtp_kv_tokens.size()))) {
        bool match = true;
        for (int i = 0; i < cur_pos_; ++i) {
            if (active_tokens_[(size_t)i] < 0 ||
                active_tokens_[(size_t)i] != token_ids[i] ||
                impl_->prefix_kv.kv_tokens[(size_t)i] != token_ids[i]) {
                match = false;
                break;
            }
        }
        if (match) {
            if (!impl_->ck) return cur_pos_;
            const int r = ckpt_restore(token_ids, max_match, cur_pos_, err);   // a deeper prefix saved on disk
            if (r >= 0) return r > 0 ? r : cur_pos_;
        }
    }
    if (impl_->ck) ckpt_wait(active_slot_);   // the rows past the reused prefix change: queued saves finish first

    // Search saved checkpoints for longest matching prefix <= max_match whose physical DSA & MTP KV is intact
    const int best_idx = impl_->prefix_kv.find_best_checkpoint_idx(
        token_ids, max_match, impl_->mtp.loaded, impl_->checkpoints);
    const Impl::PrefixCheckpoint* best = (best_idx >= 0) ? &impl_->checkpoints[(size_t)best_idx] : nullptr;
    if (impl_->ck) {
        const int r = ckpt_restore(token_ids, max_match, best ? best->pos : 0, err);
        if (r > 0) return r;
        if (r < 0) {   // the slot was reset; checkpoints up to the rows still in place stay valid
            const int i2 = impl_->prefix_kv.find_best_checkpoint_idx(token_ids, max_match, impl_->mtp.loaded, impl_->checkpoints);
            best = i2 >= 0 ? &impl_->checkpoints[(size_t)i2] : nullptr;
        }
    }

    if (!best) {
        reset_state();
        return 0;
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

    auto cuda_chk = [&](cudaError_t ce) -> bool {
        if (ce == cudaSuccess) return true;
        err = std::string("reuse_prefix CUDA error: ") + cudaGetErrorString(ce);
        reset_state();
        return false;
    };

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
        const auto& snap = best->gdp[(size_t)bw.spec.gdp_idx];
        if (!cuda_chk(cudaMemcpyAsync(gs.q_conv, snap.q_conv.data(), q_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.k_conv, snap.k_conv.data(), k_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.v_conv, snap.v_conv.data(), v_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.ssm,    snap.ssm.data(),    s_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
    }

    auto& gl = impl_->gpus.back();
    if (!cuda_chk(cudaSetDevice(gl.dev_id))) return -1;
    if (!cuda_chk(cudaMemcpyAsync(gl.d_saved_last_h, best->saved_last_h.data(),
                                  (size_t)cfg_.dim * 2, cudaMemcpyHostToDevice, gl.stream))) return -1;

    for (auto& g : impl_->gpus) {
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        if (!cuda_chk(cudaStreamSynchronize(g.stream))) return -1;
    }

    cur_pos_ = best->pos;
    if (impl_->mtp.loaded) impl_->mtp.pos = best->mtp_pos;
    active_tokens_ = best->tokens;
    if (impl_->ck) impl_->ck->last_save[(size_t)active_slot_] = best->pos;
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
    impl_->mtp_accept_ema = 0.70;
    impl_->mtp_eff_depth = opts_.mtp_depth;
    impl_->mtp_cooldown = 0;
    return best->pos;
}

// ---- --ckpt-dir

bool NcEngine::ckpt_on() const { return impl_->ck && impl_->ck->saver; }

bool NcEngine::ckpt_open(std::string& err) {
    auto& C = *impl_->ck;
    ckpt::IdentityFields f;
    std::vector<core::SessionModelFile> files;
    const auto& shards = impl_->gguf.shard_paths();
    for (size_t i = 0; i < shards.size(); ++i) files.push_back({"gguf shard " + std::to_string(i + 1), shards[i], false});
    std::string e2;
    if (files.empty() || !core::session_model_fingerprint(files, f.model_fingerprint, e2)) {
        err = "--ckpt-dir: cannot fingerprint the model: " + e2;
        return false;
    }
#if defined(STRATA_USE_HIP)
    f.backend = "hip";
#else
    f.backend = "cuda";
#endif
    f.kv_type = nc_kv_type_name(opts_.kv_type);
    for (int gi = 0; gi < nc_rq::N_GROUPS; ++gi)
        f.layer_bits += std::string(gi ? "," : "") + nc_rq::group_name(gi) + ":" + std::to_string(impl_->layer_bits.bits[gi]);
    for (const auto& b : cfg_.blocks) f.block_pattern += b.mixer == MixerKind::GDP ? 'G' : 'D';
    if (opts_.ckpt_strict_build) {   // another build may compute other bits: its files are not ours
        std::ifstream exe("/proc/self/exe", std::ios::binary);
        if (!exe) { err = "--ckpt-dir: cannot read the engine binary for its build hash"; return false; }
        core::SessionHasher h(0x6275696c64ull);
        std::vector<char> buf(1 << 20);
        while (exe) {
            exe.read(buf.data(), (std::streamsize)buf.size());
            if (exe.gcount() > 0) h.update(buf.data(), (size_t)exe.gcount());
        }
        char hex[17];
        std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long)h.digest());
        f.build = hex;
    }
    f.geometry = C.geo;
    C.id = ckpt::make_identity(f);
    ckpt::StoreOptions so;
    so.max_bytes = (uint64_t)(opts_.ckpt_pool_gib * (double)(1ull << 30));
    so.min_free_bytes = (uint64_t)(opts_.ckpt_min_free_gib * (double)(1ull << 30));
    if (const int kill_at = nc_env_int("STRATA_CKPT_TEST_KILL", 0); kill_at > 0) {   // test only: crash in the middle of a save
        so.fault = [kill_at, n = std::make_shared<std::atomic<int>>(0)](const char* step) {
            if (std::strcmp(step, "rename") == 0 && ++*n == kill_at) {
                std::fprintf(stderr, "[ckpt] STRATA_CKPT_TEST_KILL: killing the engine before rename %d\n", kill_at);
                std::fflush(stderr);
                ::raise(SIGKILL);
            }
            return 0;
        };
    }
    // The stores of other builds and settings: nothing would ever be forgotten in them. STRATA_CKPT_KEEP_OTHERS=1 leaves them.
    so.remove_others = nc_env_int("STRATA_CKPT_KEEP_OTHERS", 0) == 0;
    if (!C.store.open(opts_.ckpt_dir, C.id, C.geo, so, err)) { err = "--ckpt-dir: " + err; return false; }
    C.chunk = std::max(256, opts_.ckpt_chunk);
    C.verify = nc_env_int("STRATA_CKPT_VERIFY", 0) != 0;
    for (const auto& bw : impl_->blocks) C.blocks.push_back({bw.spec.mixer == MixerKind::GDP, bw.spec.mixer == MixerKind::GDP ? bw.spec.gdp_idx : bw.spec.dsa_idx});
    NC_CUDA_CHECK(cudaSetDevice(C.dev));
    if (cudaStreamCreateWithFlags(&C.snap_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&C.io_stream, cudaStreamNonBlocking) != cudaSuccess) { err = "--ckpt-dir: cannot create streams"; return false; }
    const size_t slots = impl_->parked.size();
    C.mark.assign(slots, nullptr);
    C.snap_done.assign(slots, nullptr);
    for (size_t i = 0; i < slots; ++i)
        if (cudaEventCreateWithFlags(&C.mark[i], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&C.snap_done[i], cudaEventDisableTiming) != cudaSuccess) { err = "--ckpt-dir: cannot create events"; return false; }
    const int nbuf = 2 + (int)slots;   // a save point is skipped when all are still being written
    for (int i = 0; i < nbuf; ++i) {
        void* p = nullptr;
        cudaEvent_t ev = nullptr;
        if (cudaHostAlloc(&p, (size_t)C.geo.state_bytes(), cudaHostAllocDefault) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) { err = "--ckpt-dir: cannot allocate pinned buffers"; return false; }
        C.host.push_back(static_cast<uint8_t*>(p));
        C.host_ev.push_back(ev);
    }
    C.stage_bytes = 8u << 20;
    void* st = nullptr;
    if (cudaHostAlloc(&st, C.stage_bytes, cudaHostAllocDefault) != cudaSuccess) { err = "--ckpt-dir: cannot allocate pinned buffers"; return false; }
    C.stage = static_cast<uint8_t*>(st);
    if (nc_env_int("STRATA_CKPT_FAST_LOAD", 1) != 0) {
        const int nb = std::clamp(nc_env_int("STRATA_CKPT_LOAD_BUFS", 16), 2, 64);
        C.load_threads = std::clamp(nc_env_int("STRATA_CKPT_LOAD_THREADS", 4), 1, 16);
        if (cudaStreamCreateWithFlags(&C.load_stream, cudaStreamNonBlocking) != cudaSuccess) { err = "--ckpt-dir: cannot create streams"; return false; }
        for (int i = 0; i < nb; ++i) {
            void* p = nullptr;
            cudaEvent_t ev = nullptr;
            if (cudaHostAlloc(&p, ckpt::kBlockBytes, cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) { err = "--ckpt-dir: cannot allocate pinned buffers"; return false; }
            C.load_bufs.push_back(static_cast<uint8_t*>(p));
            C.load_ev.push_back(ev);
        }
    }
    C.last_save.assign(slots, 0);
    C.unsaved.assign(slots, {});
    ckpt::SaverOptions sv;
    sv.pool_bytes = so.max_bytes;
    sv.rule.turn_points = 2 * std::max(0, opts_.ckpt_keep_turns) + 1;   // before and after each user message, + the newest prompt end
    sv.rule.keep_superseded = std::max(0, opts_.ckpt_keep_turns);
    sv.rule.max_back = std::max<int64_t>(0, opts_.ckpt_max_back);
    sv.rule.per_band = std::max(1, opts_.ckpt_per_doubling);
    C.saver = std::make_unique<ckpt::Saver>(C.store, C.geo, sv, C.host);
    if (!opts_.quiet) {
        const auto bad = C.store.invalid_files();
        std::fprintf(stderr, "[ckpt] on: %s | %zu saved points, %.2f GiB | pool %.0f GiB, keep %.0f GiB free, save every %d tokens\n"
                             "[ckpt] keep: last %d user turns, %d message starts per request, %d states per doubling of distance%s\n"
                             "[ckpt] identity %016llx: %s\n",
                     C.store.dir().c_str(), C.store.node_count(), (double)C.store.total_bytes() / (double)(1ull << 30),
                     opts_.ckpt_pool_gib, opts_.ckpt_min_free_gib, C.chunk, opts_.ckpt_keep_turns, opts_.ckpt_messages, opts_.ckpt_per_doubling,
                     opts_.ckpt_max_back > 0 ? (" up to " + std::to_string(opts_.ckpt_max_back) + " tokens back").c_str() : "",
                     (unsigned long long)C.id.hash, C.id.text.c_str());
        if (!bad.empty()) std::fprintf(stderr, "[ckpt] %zu files could not be used and were removed (damaged, or of a save that did not finish)\n", bad.size());
    }
    return true;
}

void NcEngine::ckpt_wait(int slot) {
    if (impl_->ck && impl_->ck->saver) impl_->ck->saver->wait_slot(slot);
}

void NcEngine::ckpt_mark(int ckpt_kind) {
    if (impl_->ck) ckpt_point(active_slot_, ckpt_kind);
}

void NcEngine::ckpt_mark_later(int ckpt_kind) {
    auto* C = impl_->ck.get();
    if (!C || !C->saver) return;
    static const bool later = nc_env_int("STRATA_CKPT_LATER", 1) != 0;   // 0: save at every pause, as before
    if (!later) return ckpt_point(active_slot_, ckpt_kind);
    if (cur_pos_ != C->last_save[(size_t)active_slot_]) C->unsaved[(size_t)active_slot_] = {cur_pos_, ckpt_kind};
}

void NcEngine::ckpt_flush(int slot) {
    auto* C = impl_->ck.get();
    if (!C || !C->saver || slot < 0 || slot >= (int)C->unsaved.size()) return;
    const NcUnsaved u = C->unsaved[(size_t)slot];
    C->unsaved[(size_t)slot] = {};
    if (u.at(slot == active_slot_ ? cur_pos_ : impl_->parked[(size_t)slot].cur_pos)) ckpt_point(slot, u.kind, true);
}

void NcEngine::ckpt_save_all() {
    auto* C = impl_->ck.get();
    if (!C || !C->saver) return;
    for (int i = 0; i < (int)C->unsaved.size(); ++i) {
        ckpt_flush(i);
        ckpt_point(i, (int)ckpt::NodeKind::chunk, true);   // what a reply that is being written has since its last save point
    }
}

bool NcEngine::ckpt_idle() const { return !impl_->ck || !impl_->ck->saver || impl_->ck->saver->idle(); }

void NcEngine::ckpt_tick(int slot) {
    auto* C = impl_->ck.get();
    if (!C || !C->saver || slot < 0 || slot >= (int)impl_->parked.size()) return;
    const int pos = slot == active_slot_ ? cur_pos_ : impl_->parked[(size_t)slot].cur_pos;
    if (pos >= C->last_save[(size_t)slot] + C->chunk) ckpt_point(slot, (int)ckpt::NodeKind::chunk);
}

void NcEngine::ckpt_point(int slot, int kind, bool wait_buffer) {
    auto* C = impl_->ck.get();
    if (!C || !C->saver || slot < 0 || slot >= (int)impl_->parked.size()) return;
    const bool act = slot == active_slot_;
    auto& P = impl_->parked[(size_t)slot];
    const auto& gdp = act ? impl_->gdp_states : P.gdp_states;
    const auto& dsa = act ? impl_->dsa_caches : P.dsa_caches;
    const auto& kv = act ? impl_->prefix_kv : P.prefix_kv;
    const auto& toks = act ? active_tokens_ : P.active_tokens;
    const int pos = act ? cur_pos_ : P.cur_pos;
    if (pos < 16 || pos == C->last_save[(size_t)slot] || (int)toks.size() != pos || (int)kv.kv_tokens.size() < pos) return;
    for (int i = 0; i < pos; ++i)   // only text, and only rows that hold exactly these tokens
        if (toks[(size_t)i] < 0 || kv.kv_tokens[(size_t)i] != toks[(size_t)i]) return;
    const auto t0 = std::chrono::steady_clock::now();
    // The last chance to save it: wait a little for a buffer (at most 2 s), the writer frees one after each file.
    const int b = C->saver->take_buffer(wait_buffer ? 2000 : 0);
    if (b < 0) { C->saver->skip(); return; }
    auto& g = impl_->gpus[0];
    cudaSetDevice(g.dev_id);
    uint8_t* snap = C->snap[(size_t)slot];
    const auto& geo = C->geo;
    // the previous copy out of this slot's snapshot is done before it is overwritten
    bool ok = cudaStreamWaitEvent(g.stream, C->snap_done[(size_t)slot], 0) == cudaSuccess;
    for (const auto& bw : impl_->blocks) {
        if (bw.spec.mixer != MixerKind::GDP) continue;
        const int li = bw.spec.gdp_idx;
        const auto& gs = gdp[(size_t)li];
        const void* src[4] = {gs.q_conv, gs.k_conv, gs.v_conv, gs.ssm};
        for (int p = 0; p < 4; ++p)
            ok &= cudaMemcpyAsync(snap + geo.state_offset(li, p), src[p], geo.gdp_parts[(size_t)p], cudaMemcpyDeviceToDevice, g.stream) == cudaSuccess;
    }
    ok &= cudaMemcpyAsync(snap + geo.last_h_offset(), g.d_saved_last_h, geo.last_h_bytes, cudaMemcpyDeviceToDevice, g.stream) == cudaSuccess;
    ok &= cudaEventRecord(C->mark[(size_t)slot], g.stream) == cudaSuccess &&
          cudaStreamWaitEvent(C->snap_stream, C->mark[(size_t)slot], 0) == cudaSuccess &&
          cudaMemcpyAsync(C->host[(size_t)b], snap, (size_t)geo.state_bytes(), cudaMemcpyDeviceToHost, C->snap_stream) == cudaSuccess &&
          cudaEventRecord(C->snap_done[(size_t)slot], C->snap_stream) == cudaSuccess &&
          cudaEventRecord(C->host_ev[(size_t)b], C->snap_stream) == cudaSuccess;
    ckpt::SaveJob j;
    j.slot = slot;
    j.kind = (ckpt::NodeKind)kind;
    j.who = {impl_->trace[(size_t)slot].owner.lo, impl_->trace[(size_t)slot].owner.hi};
    j.buf = b;
    j.tokens.assign(toks.begin(), toks.begin() + pos);
    if (!ok) {
        j.ready = [](std::string& e) { e = "GPU copy of the state failed"; return false; };
    } else {
        // The rows of this slot below `pos` do not change until the job is done (ckpt_wait before any rollback).
        j.ready = [ev = C->host_ev[(size_t)b], dev = C->dev](std::string& e) {
            cudaSetDevice(dev);
            if (cudaEventSynchronize(ev) == cudaSuccess) return true;
            e = "GPU copy of the state failed";
            return false;
        };
        std::vector<std::array<const uint8_t*, 3>> base;
        for (const auto& dc : dsa)
            base.push_back({static_cast<const uint8_t*>(dc.k_cache), static_cast<const uint8_t*>(dc.v_cache),
                            reinterpret_cast<const uint8_t*>(dc.idx_k_cache)});
        j.rows = [C, base = std::move(base)](int l, int p, int64_t r0, int64_t n, void* dst, std::string& e) {
            const uint64_t row = C->geo.kv_parts[(size_t)p];
            const uint8_t* src = base[(size_t)l][(size_t)p] + (uint64_t)r0 * row;
            uint8_t* d = static_cast<uint8_t*>(dst);
            cudaSetDevice(C->dev);
            for (uint64_t left = (uint64_t)n * row; left;) {
                const size_t take = (size_t)std::min<uint64_t>(left, C->stage_bytes);
                if (cudaMemcpyAsync(C->stage, src, take, cudaMemcpyDeviceToHost, C->io_stream) != cudaSuccess ||
                    cudaStreamSynchronize(C->io_stream) != cudaSuccess) { e = "GPU copy of KV rows failed"; return false; }
                std::memcpy(d, C->stage, take);
                src += take; d += take; left -= take;
            }
            return true;
        };
    }
    C->last_save[(size_t)slot] = pos;
    C->unsaved[(size_t)slot] = {};
    C->saver->submit(std::move(j));
    C->saver->count_point_ms(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    if (C->verify) nc_ckpt_verify_log("save", slot, geo, C->blocks, gdp, dsa, g.d_saved_last_h, toks.data(), pos, g.stream);
}

int NcEngine::ckpt_restore(const int* ids, int max_match, int have, std::string& err) {
    auto* C = impl_->ck.get();
    if (!C || !C->saver || !ids || max_match <= 0) return 0;
    static const int min_gain = std::max(1, nc_env_int("STRATA_CKPT_MIN_GAIN", 64));
    const int64_t ctx = opts_.ctx_of(active_slot_);   // never more rows than this slot has
    const ckpt::Match m = C->store.find(reinterpret_cast<const int32_t*>(ids), max_match, std::min<int64_t>(max_match, ctx));
    if (m.state_node.zero() || m.state_pos < (int64_t)have + min_gain || m.state_pos > ctx) return 0;
    using clk = std::chrono::steady_clock;
    auto ms_since = [](clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); };
    const auto t0 = clk::now();
    const int S = (int)m.state_pos;
    const auto& kvt = impl_->prefix_kv.kv_tokens;
    int k = 0;   // rows already in place
    while (k < S && k < (int)kvt.size() && kvt[(size_t)k] >= 0 && kvt[(size_t)k] == ids[k]) ++k;
    // Saves of this slot still to be written read its KV rows from the GPU: wait for those that read rows from k on
    // (the load overwrites those). STRATA_CKPT_WAIT_ALL=1: wait for every save of the slot, as before.
    static const bool wait_all = nc_env_int("STRATA_CKPT_WAIT_ALL", 0) != 0;
    if (wait_all) ckpt_wait(active_slot_);
    else C->saver->wait_slot_rows(active_slot_, k);
    const double wait_slot_ms = ms_since(t0);
    const auto t_hold = clk::now();
    auto hold = C->saver->hold();   // no save, thinning or eviction while the files are opened (old path: read)
    const double wait_hold_ms = ms_since(t_hold);
    auto& g = impl_->gpus[0];
    cudaSetDevice(g.dev_id);
    cudaStreamSynchronize(g.stream);
    // From here the slot's rows from k and its state change: unknown until the load is done.
    impl_->prefix_kv.on_trunk_write(k, nullptr, S - k, impl_->checkpoints);
    cur_pos_ = 0;
    active_tokens_.clear();
    const auto& geo = C->geo;
    uint64_t bytes = 0;
    ckpt::RowSink sink = [&](int l, int p, int64_t r0, int64_t n, const void* src, std::string& e) {
        const auto& dc = impl_->dsa_caches[(size_t)l];
        uint8_t* base = p == 0 ? static_cast<uint8_t*>(dc.k_cache) : p == 1 ? static_cast<uint8_t*>(dc.v_cache)
                                                                     : reinterpret_cast<uint8_t*>(dc.idx_k_cache);
        const uint64_t row = geo.kv_parts[(size_t)p];
        if (r0 < 0 || n < 0 || r0 + n > ctx) { e = "KV rows past the end of the slot"; return false; }
        if (cudaMemcpy(base + (uint64_t)r0 * row, src, (size_t)((uint64_t)n * row), cudaMemcpyHostToDevice) != cudaSuccess) {
            e = "KV rows to the GPU failed";
            return false;
        }
        return true;
    };
    std::string e;
    uint8_t* snap = C->snap[(size_t)active_slot_];
    const auto t_load = clk::now();
    char prof[320] = "";
    bool ok = cudaEventSynchronize(C->snap_done[(size_t)active_slot_]) == cudaSuccess;
    if (ok && !C->load_bufs.empty()) {
        // fast path: reader threads fill pinned buffers; each checked block is copied to the GPU without waiting
        ckpt::ParallelLoad pl;
        pl.bufs = C->load_bufs;
        pl.threads = C->load_threads;
        pl.direct = nc_env_int("STRATA_CKPT_LOAD_DIRECT", 1) != 0;
        pl.reuse = [&](int slot, std::string& e2) {
            if (cudaEventSynchronize(C->load_ev[(size_t)slot]) == cudaSuccess) return true;
            e2 = "waiting for a GPU copy failed";
            return false;
        };
        pl.after = [&](int slot, std::string& e2) {
            if (cudaEventRecord(C->load_ev[(size_t)slot], C->load_stream) == cudaSuccess) return true;
            e2 = "GPU event failed";
            return false;
        };
        ckpt::ByteSink kv = [&](int l, int p, uint64_t dst_off, const void* src, size_t n, int, std::string& e2) {
            const auto& dc = impl_->dsa_caches[(size_t)l];
            uint8_t* base = p == 0 ? static_cast<uint8_t*>(dc.k_cache) : p == 1 ? static_cast<uint8_t*>(dc.v_cache)
                                                                         : reinterpret_cast<uint8_t*>(dc.idx_k_cache);
            if (dst_off + n > (uint64_t)ctx * geo.kv_parts[(size_t)p]) { e2 = "KV rows past the end of the slot"; return false; }
            if (cudaMemcpyAsync(base + dst_off, src, n, cudaMemcpyHostToDevice, C->load_stream) == cudaSuccess) return true;
            e2 = "KV rows to the GPU failed";
            return false;
        };
        ckpt::StateSink stf = [&](uint64_t off, const void* src, size_t n, int, std::string& e2) {
            if (off + n <= geo.state_bytes() && cudaMemcpyAsync(snap + off, src, n, cudaMemcpyHostToDevice, C->load_stream) == cudaSuccess) return true;
            e2 = "state to the GPU failed";
            return false;
        };
        ckpt::LoadStats ls;
        ok = ckpt::load_parallel(C->store, geo, m.state_node, k, kv, &stf, pl, e, &ls, [&] { hold.unlock(); });
        const auto t_sync = clk::now();
        ok &= cudaStreamSynchronize(C->load_stream) == cudaSuccess;   // also after a failure: no copy may still read the buffers
        bytes = ls.bytes_used - (ls.bytes_used >= geo.state_bytes() ? geo.state_bytes() : 0);
        std::snprintf(prof, sizeof prof, " | wait %.0f+%.0f ms, open %.0f, blocks %llu (%d/%d files direct), wait for reads %.0f, "
                      "copies issued %.0f, buffer reuse %.0f, final sync %.0f; threads: read %.0f, hash %.0f ms",
                      wait_slot_ms, wait_hold_ms, ls.open_ms, (unsigned long long)ls.blocks, ls.direct_files, ls.files, ls.wait_ms,
                      ls.sink_ms, ls.reuse_ms, ms_since(t_sync), ls.read_ms, ls.hash_ms);
    } else if (ok) {
        double sink_ms = 0.0, rd = 0.0, hs = 0.0;
        ckpt::block_prof_take(rd, hs);
        ckpt::RowSink timed = [&](int l, int p, int64_t r0, int64_t n, const void* src, std::string& e2) {
            const auto t = clk::now();
            const bool r = sink(l, p, r0, n, src, e2);
            sink_ms += ms_since(t);
            return r;
        };
        ok = ckpt::load_kv_rows(C->store, geo, m.state_node, k, timed, e, &bytes) &&
             ckpt::load_state(C->store, m.state_node, [&](uint64_t off, const void* src, size_t n, std::string& e2) {
                 const auto t = clk::now();
                 const bool r = cudaMemcpy(snap + off, src, n, cudaMemcpyHostToDevice) == cudaSuccess;
                 sink_ms += ms_since(t);
                 if (r) return true;
                 e2 = "state to the GPU failed";
                 return false;
             }, e);
        ckpt::block_prof_take(rd, hs);
        std::snprintf(prof, sizeof prof, " | old path: wait %.0f+%.0f ms, file reads %.0f, hash %.0f, GPU copies %.0f, other %.0f ms",
                      wait_slot_ms, wait_hold_ms, rd, hs, sink_ms, ms_since(t_load) - rd - hs - sink_ms);
    }
    if (hold.owns_lock()) hold.unlock();
    if (ok) {
        for (const auto& bw : impl_->blocks) {
            if (bw.spec.mixer != MixerKind::GDP) continue;
            const int li = bw.spec.gdp_idx;
            auto& gs = impl_->gdp_states[(size_t)li];
            void* dst[4] = {gs.q_conv, gs.k_conv, gs.v_conv, gs.ssm};
            for (int p = 0; p < 4; ++p)
                ok &= cudaMemcpyAsync(dst[p], snap + geo.state_offset(li, p), geo.gdp_parts[(size_t)p], cudaMemcpyDeviceToDevice, g.stream) == cudaSuccess;
        }
        ok &= cudaMemcpyAsync(g.d_saved_last_h, snap + geo.last_h_offset(), geo.last_h_bytes, cudaMemcpyDeviceToDevice, g.stream) == cudaSuccess;
        ok &= cudaStreamSynchronize(g.stream) == cudaSuccess;
        if (!ok) e = "state copy on the GPU failed";
    }
    if (!ok) {
        std::fprintf(stderr, "[ckpt] load of %d tokens failed, reading the prompt instead: %s\n", S, e.c_str());
        reset_state();
        return -1;
    }
    impl_->prefix_kv.on_trunk_write(k, ids + k, S - k, impl_->checkpoints);
    if (C->verify) nc_ckpt_verify_log("load", active_slot_, geo, C->blocks, impl_->gdp_states, impl_->dsa_caches, g.d_saved_last_h, ids, S, g.stream,
                                      &C->store, m.state_node, k);
    cur_pos_ = S;
    active_tokens_.assign(ids, ids + S);
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
    impl_->mtp_accept_ema = 0.70;
    impl_->mtp_eff_depth = opts_.mtp_depth;
    impl_->mtp_cooldown = 0;
    C->last_save[(size_t)active_slot_] = S;
    C->store.touch(m.node);
    if (m.state_node != m.node) C->store.touch(m.state_node);
    C->saver->count_restore(S - k);
    reused_from_disk_ = S - k;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!opts_.quiet)
        std::fprintf(stderr, "[ckpt] slot %d: loaded %d tokens from disk (%d already in place, %.1f MB read) in %.1f ms%s\n",
                     active_slot_, S, k, (double)(bytes + geo.state_bytes()) / 1e6, ms, prof);
    (void)err;
    return S;
}

std::string NcEngine::ckpt_stats_json() const {
    const auto* C = impl_->ck.get();
    if (!C || !C->saver) return "null";
    const ckpt::SaverStats st = C->saver->stats();
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "{\"points\":%llu,\"nodes\":%zu,\"bytes\":%llu,\"saved\":%llu,\"skipped\":%llu,\"failed\":%llu,"
                  "\"restores\":%llu,\"restored_tokens\":%llu,\"thinned\":%llu,\"evicted_bytes\":%llu,\"write_ms\":%.0f,\"point_ms\":%.2f}",
                  (unsigned long long)st.points, C->store.node_count(), (unsigned long long)C->store.total_bytes(),
                  (unsigned long long)(st.nodes + st.states), (unsigned long long)st.skipped, (unsigned long long)st.failed,
                  (unsigned long long)st.restores, (unsigned long long)st.restored_tokens, (unsigned long long)st.thinned,
                  (unsigned long long)st.evicted_bytes, st.write_ms, st.point_ms);
    return buf;
}

bool NcEngine::forward_tokens(const int* token_ids, int T,
                              bool need_full_logits,
                              std::vector<float>* out_last_logits,
                              int* out_greedy_id,
                              std::string& err) {
    return forward_input_impl(token_ids, nullptr, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_and_sample(const int* token_ids, int T,
                                  float temp, float top_p, float min_p, int top_k,
                                  uint64_t rng_seed, int* out_id, std::string& err) {
    if (!out_id) { err = "forward_and_sample: out_id is null"; return false; }
    if (temp <= 0.0f) {
        return forward_tokens(token_ids, T, false, nullptr, out_id, err);
    }
    if (!forward_tokens(token_ids, T, true, nullptr, nullptr, err)) return false;
    return sample_row(0, NcSamplingParams{temp, top_p, min_p, top_k}, rng_seed, out_id, err);
}

// Samples the next token from row `row` of the output scores on the GPU.
bool NcEngine::sample_row(int row, const NcSamplingParams& sp, uint64_t rng_seed, int* out_id, std::string& err) {
    (void)err;
    const float temp = sp.temp, top_p = sp.top_p, min_p = sp.min_p;
    const int top_k = sp.top_k;
    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const int V = cfg_.vocab_size;
    const float* scores = gl.d_logits + (size_t)row * V;

    if (top_p >= 1.0f && top_k <= 0) {
        nc_sample_gumbel_f32(scores, V, temp, min_p, rng_seed,
                             gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        int32_t pred = 0;
        NC_CUDA_CHECK(cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        *out_id = pred;
        return true;
    }

    constexpr int MAX_CAND = 1024;
    nc_filter_logits_f32(scores, V, temp, min_p, gl.d_argmax_val,
                         gl.d_cand_cnt, gl.d_cand_val, gl.d_cand_id, MAX_CAND, gl.stream);
    int32_t cnt = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(&cnt, gl.d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

    std::vector<std::pair<float, int>> cands;
    if (cnt > 0 && cnt <= MAX_CAND) {
        std::vector<float> vals((size_t)cnt);
        std::vector<int32_t> ids((size_t)cnt);
        NC_CUDA_CHECK(cudaMemcpyAsync(vals.data(), gl.d_cand_val, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(ids.data(), gl.d_cand_id, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        cands.reserve((size_t)cnt);
        for (int i = 0; i < cnt; ++i) cands.push_back({vals[(size_t)i], ids[(size_t)i]});
    } else {
        std::vector<float> logits((size_t)V);
        NC_CUDA_CHECK(cudaMemcpyAsync(logits.data(), scores, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        const float max_l = logits[(size_t)nc_argmax_logits(logits.data(), V)];
        const float cut = (min_p > 0.0f && min_p < 1.0f) ? (max_l + temp * std::log(min_p)) : -FLT_MAX;
        cands.reserve(4096);
        for (int i = 0; i < V; ++i) {
            if (logits[(size_t)i] >= cut && logits[(size_t)i] <= FLT_MAX) cands.push_back({logits[(size_t)i], i});
        }
    }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (top_k > 0 && (int)cands.size() > top_k) cands.resize((size_t)top_k);

    const float max_l = cands.empty() ? 0.0f : cands[0].first;
    const float inv_t = 1.0f / temp;
    std::vector<double> probs(cands.size());
    double sum_p = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        double p = std::exp((double)(cands[i].first - max_l) * (double)inv_t);
        probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0 || cands.empty()) { *out_id = cands.empty() ? 0 : cands[0].second; return true; }
    for (double& p : probs) p /= sum_p;

    if (min_p > 0.0f && min_p < 1.0f) {
        double thr = (double)min_p * probs[0];
        size_t keep = 1;
        while (keep < probs.size() && probs[keep] >= thr) ++keep;
        probs.resize(keep);
        cands.resize(keep);
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            keep = i + 1;
            if (cum >= (double)top_p) break;
        }
        probs.resize(keep);
        cands.resize(keep);
    }

    double tot = 0.0;
    for (double p : probs) tot += p;
    std::mt19937_64 rgen(rng_seed);
    std::uniform_real_distribution<double> u01(0.0, tot);
    double r = u01(rgen), acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (r <= acc) { *out_id = cands[i].second; return true; }
    }
    *out_id = cands.back().second;
    return true;
}

bool NcEngine::step_pair(int slot_b, const int last[2], const NcSamplingParams sp[2], const uint64_t seed[2], const bool draft[2],
                         std::vector<int> out[2], std::string& err) {
    const int slots[2] = {active_slot_, slot_b};
    return step_shared(2, slots, last, sp, seed, draft, out, err);
}

bool NcEngine::step_shared(int n, const int slots[], const int last[], const NcSamplingParams sp[], const uint64_t seed[], const bool draft[],
                           std::vector<int> out[], std::string& err) {
    if (n < 2 || n > NC_MAX_SHARED || slots[0] != active_slot_) { err = "step_shared: 2 to 4 conversations, the selected one first"; return false; }
    for (int i = 1; i < n; ++i) {
        bool ok = slots[i] >= 0 && slots[i] < (int)impl_->parked.size();
        for (int j = 0; j < i; ++j) ok = ok && slots[i] != slots[j];
        if (!ok) { err = "step_shared: bad slot"; return false; }
        if (impl_->parked[(size_t)slots[i]].cur_pos + 1 > opts_.ctx_of(slots[i])) { err = "context overflow in another conversation of the pass"; return false; }
    }
    // What belongs to conversation i: 0 is the selected one, the others are parked.
    auto parked = [&](int i) -> Impl::SlotState& { return impl_->parked[(size_t)slots[i]]; };
    const int V = cfg_.vocab_size;
    int saved[NC_MAX_SHARED];
    for (int i = 0; i < n; ++i) saved[i] = i ? parked(i).cur_pos : cur_pos_;
    // Guesses from each conversation's own earlier text, at most 6 rows in all (the size of the small-batch buffers).
    std::vector<int> dr[NC_MAX_SHARED];
    for (int i = 0; i < n; ++i) {
        out[i].clear();
        auto& sd = i ? parked(i).suffix_drafter : impl_->suffix_drafter;
        const int room = std::min({5, opts_.lookup_max_t, opts_.ctx_of(slots[i]) - saved[i] - 2});
        if (!draft[i] || !sd || opts_.lookup_min_match <= 0) continue;
        Impl::sync_drafter(*sd, i ? parked(i).suffix_synced_len : impl_->suffix_synced_len, i ? parked(i).active_tokens : active_tokens_, last[i]);
        int32_t buf[5] = {};
        const int k = room > 0 ? sd->propose(room, buf) : 0;
        dr[i].assign(buf, buf + std::max(0, k));
    }
    nc_trim_guesses(dr, n, NC_SHARED_ROWS);
    std::vector<int> in;
    auto& sh = impl_->share;
    for (int i = 0; i < n; ++i) {
        sh.at[i] = (int)in.size();
        sh.of[i] = i ? &parked(i) : nullptr;
        impl_->share_ctx[i] = opts_.ctx_of(slots[i]);
        in.push_back(last[i]);
        in.insert(in.end(), dr[i].begin(), dr[i].end());
    }
    const int rows = sh.at[n] = (int)in.size();

    const NcStats before = stats_;
    sh.n = n;
    impl_->defer_final_sync = true;   // the output scores below go on the same stream and end in one sync
    impl_->record_gdp_hist = rows > n;
    const bool ok = forward_input_impl(in.data(), nullptr, rows, false, nullptr, nullptr, err);
    impl_->record_gdp_hist = false;
    impl_->defer_final_sync = false;
    sh.n = 0;
    if (!ok) return false;
    auto split = [&](uint64_t NcStats::*f) {
        const uint64_t all = stats_.*f - before.*f;
        for (int i = 1; i < n; ++i) { const uint64_t d = all * (uint64_t)sh.rows(i) / (uint64_t)rows; stats_.*f -= d; parked(i).stats.*f += d; }
    };
    split(&NcStats::total_expert_lookups); split(&NcStats::vram_expert_hits); split(&NcStats::cpu_expert_misses);

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const uint8_t* q8 = impl_->is_gguf && nc_qtype_is_kquant(gl.output_w.qtype) ? gl.d_act_q8 : nullptr;
    nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, rows, gl.d_fp8_deq, gl.stream, q8, gl.d_act_q8, gl.fp8_deq_elems);
    int32_t best[NC_SHARED_ROWS] = {};
    bool any_greedy = false;
    for (int i = 0; i < n; ++i) if (sp[i].temp <= 0.0f) {
        any_greedy = true;
        for (int r = sh.at[i]; r < sh.at[i + 1]; ++r)
            nc_argmax_f32(gl.d_logits + (size_t)r * V, V, gl.d_argmax_id + r, gl.d_argmax_val + r, gl.stream);
    }
    if (any_greedy) NC_CUDA_CHECK(cudaMemcpyAsync(best, gl.d_argmax_id, (size_t)rows * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

    for (int i = 0; i < n; ++i) {
        const int off = sh.at[i], nd = (int)dr[i].size();
        int accepted = 0;
        if (sp[i].temp <= 0.0f) {
            while (accepted < nd && best[off + accepted] == dr[i][(size_t)accepted]) ++accepted;
            out[i].assign(dr[i].begin(), dr[i].begin() + accepted);
            out[i].push_back(best[off + accepted]);
        } else if (nd == 0) {
            int t = 0;
            if (!sample_row(off, sp[i], seed[i], &t, err)) return false;
            out[i].push_back(t);
        } else {
            std::mt19937_64 rng(seed[i]);
            std::vector<float>& row = impl_->h_spec_logits;
            row.resize((size_t)V);
            auto target = [&](int k) -> const float* {
                if (cudaMemcpyAsync(row.data(), gl.d_logits + (size_t)(off + k) * V, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, gl.stream) != cudaSuccess ||
                    cudaStreamSynchronize(gl.stream) != cudaSuccess) return nullptr;
                return row.data();
            };
            accepted = nc_spec_verify_drafts(dr[i], V, sp[i], target, rng, out[i]);
            if (accepted < 0) { err = "step_shared: logits copy failed"; return false; }
        }
        if (nd == 0) continue;
        (i ? parked(i).suffix_drafter : impl_->suffix_drafter)->observe(nd, accepted);
        NcStats& st = i ? parked(i).stats : stats_;
        st.lookup_drafted += (uint64_t)nd;
        st.lookup_accepted += (uint64_t)accepted;
        st.lookup_steps += 1;
        if (accepted < nd) {   // wrong guesses: back to the state after the last right one
            if (!impl_->rollback_gdp(0, slots[i], i ? parked(i).gdp_states : impl_->gdp_states, cfg_, off + accepted, err)) return false;
            (i ? parked(i).cur_pos : cur_pos_) = saved[i] + accepted + 1;
            (i ? parked(i).active_tokens : active_tokens_).resize((size_t)(saved[i] + accepted + 1));
        }
    }
    return true;
}

bool NcEngine::forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                       bool need_full_logits,
                                       std::vector<float>* out_last_logits,
                                       int* out_greedy_id,
                                       std::string& err) {
    return forward_input_impl(nullptr, emb_bf16, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_input_impl(const int* token_ids, const uint16_t* emb_bf16, int T,
                                  bool need_full_logits,
                                  std::vector<float>* out_last_logits,
                                  int* out_greedy_id,
                                  std::string& err) {
    if (T <= 0) return true;
    ++impl_->call_seq;
    if (!token_ids && !emb_bf16) {
        err = "forward_input_impl: both token_ids and emb_bf16 are null";
        return false;
    }
    const auto* const pr = impl_->share.n ? &impl_->share : nullptr;   // several conversations: rows [0, r0) are the selected one's
    const int r0 = pr ? pr->at[1] : T;
    // every image token of this call has encoder rows (checked before anything changes)
    if (token_ids && !image_rows_cover(token_ids, pr ? r0 : T, cur_pos_, err)) return false;
    if (token_ids && pr)
        for (int i = r0; i < T; ++i)
            if (nc_is_image_token(token_ids[i])) { err = "image token in a shared writing pass"; return false; }
    // No pass may write past its own slot: behind the rows of a slot lie those of another conversation.
    const int ctx = opts_.ctx_of(active_slot_);
    if (cur_pos_ + (pr ? r0 : T) > ctx) {
        err = "context overflow: pos=" + std::to_string(cur_pos_) + " + T=" + std::to_string(T) +
              " > ctx=" + std::to_string(ctx) + " of slot " + std::to_string(active_slot_);
        return false;
    }
    for (int i = 1; pr && i < pr->n; ++i)
        if (pr->of[i]->cur_pos + pr->rows(i) > impl_->share_ctx[i]) { err = "context overflow in another conversation of the pass"; return false; }

    // STRATA_ADAPT_ASYNC: between passes, commit finished swaps and start more while writing; a prompt first finishes those in flight.
    // A short pass inside a long prompt's gap (another conversation writing) leaves them alone.
    struct ReadingFlag {   // counts this call while it runs; the calls of two conversations do not end in the order they began
        int& n; const bool on;
        ReadingFlag(int& count, bool o) : n(count), on(o) { if (on) ++n; }
        ~ReadingFlag() { if (on) --n; }
    };
    if (impl_->mover.on && !impl_->reading_now) impl_->mover_tick(impl_->gpus[0], cfg_, T >= 32);
    ReadingFlag reading_flag(impl_->reading_now, T >= 32);

    const bool do_dump = !opts_.dump_taps_dir.empty() && !impl_->taps_dumped;
    int done = 0;
    // While another conversation writes, chunks are smaller so that it never waits long.
    static const int shared_chunk = std::max(256, nc_env_int("STRATA_SHARED_CHUNK", 4096));
    int planned = 0;   // the next chunk's size, when its experts are already being copied
    while (done < T) {
        const int others = other_work_ && !pr ? other_work_(T - done) : 0;
        if (done > 0 && planned == 0 && stop_ && !pr && stop_()) { err = "stopped"; return false; }
        const int max_chunk = others == 2 ? std::min(opts_.max_chunk, shared_chunk) : opts_.max_chunk;
        int chunk = planned > 0 ? planned : nc_next_chunk(T - done, max_chunk);
        if (!impl_->ensure_kv_mapped(cur_pos_ + (pr ? r0 : chunk), cfg_, opts_, stats_, err)) return false;
        bool is_last_chunk = (done + chunk == T);
        const int H = cfg_.dim;
        const int R = cfg_.num_residuals;
        const int n_gpus = (int)impl_->gpus.size();
        // STRATA_TAPLOG (test only): copy the DFlash2 taps of this chunk to the host; written once the last one is in.
        const int tap_pos = cur_pos_;
        const bool tap_on = (impl_->tap_fa || impl_->tap_fb) && !pr && n_gpus == 1 && !impl_->tap_bad;
        auto tap = [&](int slot, const __nv_bfloat16* dn, const float* streams, cudaStream_t st) {
            auto& I = *impl_;
            const size_t n = (size_t)chunk * H;
            static const bool final_only = nc_env_int("STRATA_TAPLOG_FINAL", 0) != 0;   // only the final outputs, one [dim] row per position
            if (final_only) {
                if (slot != 4 || !I.tap_fa) return;
                const int skip = std::clamp(I.tap_from - tap_pos, 0, chunk);
                const size_t m = (size_t)(chunk - skip) * H;
                I.tap_row.resize(m);
                cudaStreamSynchronize(st);
                if (m && (cudaMemcpy(I.tap_row.data(), dn + (size_t)skip * H, m * 2, cudaMemcpyDeviceToHost) != cudaSuccess ||
                          std::fwrite(I.tap_row.data(), 2, m, I.tap_fa) != m)) I.tap_bad = true;
                return;
            }
            cudaStreamSynchronize(st);
            if (I.tap_fa) {
                I.tap_a.resize(n * 5); I.tap_row.resize(n);
                if (cudaMemcpy(I.tap_row.data(), dn, n * 2, cudaMemcpyDeviceToHost) != cudaSuccess) I.tap_bad = true;
                for (int t = 0; t < chunk; ++t) std::memcpy(&I.tap_a[((size_t)t * 5 + slot) * H], &I.tap_row[(size_t)t * H], (size_t)H * 2);
            }
            if (I.tap_fb) {
                I.tap_b.resize(n * 5); I.tap_st.resize(n * 3);
                if (cudaMemcpy(I.tap_st.data(), streams, n * 3 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) I.tap_bad = true;
                for (int t = 0; t < chunk; ++t) {
                    const float* s0 = &I.tap_st[(size_t)t * 3 * H];
                    uint16_t* o = &I.tap_b[((size_t)t * 5 + slot) * H];
                    for (int i = 0; i < H; ++i) {
                        const float m = std::fmaf(s0[2 * H + i], I.tap_ro[2], std::fmaf(s0[H + i], I.tap_ro[1], s0[i] * I.tap_ro[0]));
                        uint32_t u; std::memcpy(&u, &m, 4);
                        o[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);   // round to nearest even
                    }
                }
            }
            if (slot != 4) return;
            const int skip = std::clamp(I.tap_from - tap_pos, 0, chunk);
            const size_t rows = (size_t)(chunk - skip), row = (size_t)5 * H;
            if (I.tap_fa && std::fwrite(&I.tap_a[(size_t)skip * row], row * 2, rows, I.tap_fa) != rows) I.tap_bad = true;
            if (I.tap_fb && std::fwrite(&I.tap_b[(size_t)skip * row], row * 2, rows, I.tap_fb) != rows) I.tap_bad = true;
        };

        // Update physical DSA KV token map and invalidate any prefix checkpoints whose KV range is overwritten
        impl_->prefix_kv.on_trunk_write(cur_pos_, token_ids ? (token_ids + done) : nullptr,
                                        pr ? r0 : chunk, impl_->checkpoints);
        for (int i = 1; pr && i < pr->n; ++i)
            pr->of[i]->prefix_kv.on_trunk_write(pr->of[i]->cur_pos, token_ids + pr->at[i], pr->rows(i), pr->of[i]->checkpoints);

        if (token_ids) {
            impl_->stage_token_embeddings(token_ids + done, chunk, H, cfg_.vocab_size, impl_->h_emb_stage);
            impl_->stage_image_rows(token_ids + done, cur_pos_, chunk, H, impl_->h_emb_stage);   // image tokens: their encoder rows
        } else {
            std::memcpy(impl_->h_emb_stage, emb_bf16 + (size_t)done * H, (size_t)chunk * H * sizeof(uint16_t));
        }
        auto& g0 = impl_->gpus[0];
        g_prof.begin(chunk);
        // Placement changes need an idle pump, so nothing is copied ahead across them.
        // STRATA_ADAPT_FIRST_REST=n: no placement change after the first chunk when fewer than n tokens follow it (the after-prompt one
        // still comes), so the second chunk's experts can be copied ahead.
        static const int first_rest = nc_env_int("STRATA_ADAPT_FIRST_REST", 0);
        const bool adapt_here = impl_->adapt_on && n_gpus == 1 &&
                                (is_last_chunk ? T >= 256 : done == 0 && !(first_rest > 0 && T - chunk < first_rest));
        impl_->heat_begin(chunk);
        // Nothing may be copied ahead when another conversation runs after this chunk.
        int next_chunk = is_last_chunk || adapt_here || others != 0 || impl_->mtp.loaded ? 0 : nc_next_chunk(T - done - chunk, opts_.max_chunk);
        planned = next_chunk;
        bool copies_reach_next = false;
        // Copy-ahead targets: the next MoE blocks, continuing into the next chunk.
        auto coming_moes = [&](int b0) {
            auto& v = impl_->pump_next;
            v.clear();
            if (next_chunk > 0 && !copies_reach_next) {
                int rest = 0;
                for (int b = b0; b < (int)impl_->blocks.size(); ++b) rest += impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE;
                if (rest < Impl::LOOKAHEAD) {   // last moment to let a conversation that arrived meanwhile go first
                    if (other_work_ && other_work_(T - done) != 0) next_chunk = planned = 0;
                    else copies_reach_next = true;
                }
            }
            for (int pass = 0; pass < (next_chunk > 0 ? 2 : 1); ++pass)
                for (int b = pass ? 0 : b0; b < (pass ? b0 : (int)impl_->blocks.size()) && (int)v.size() < Impl::LOOKAHEAD; ++b)
                    if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) v.push_back({&impl_->blocks[(size_t)b].moe, pass ? next_chunk : chunk});
        };
        for (auto& bw : impl_->blocks) if (bw.spec.ffn == FfnKind::MOE) {
            if (bw.moe.mix_us <= 0.0) bw.moe.mix_us = bw.spec.mixer == MixerKind::GDP ? 4.7 : 25.0;
            Impl::read_mix_time(bw.moe);
        }
        coming_moes(0);
        impl_->prefetch_ahead(g0, 0.0);
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage,
                                      (size_t)chunk * H * 2, cudaMemcpyHostToDevice, g0.stream));
        {
            // An earlier unchecked runtime call (HIP: e.g. a probe the platform does not support) can leave a sticky last error; report and clear it
            // here so the launch check below only sees this launch.
            const cudaError_t stale = cudaGetLastError();
            if (stale != cudaSuccess && std::getenv("NC_STALE_ERR_TRACE") != nullptr)
                std::fprintf(stderr, "[nc] stale runtime error before first launch: %s\n", cudaGetErrorString(stale));
        }
        nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, chunk, H, R, g0.stream);
        {
            cudaError_t ke = cudaGetLastError();
            if (ke == cudaErrorNoKernelImageForDevice) {
                err = "No CUDA kernel image compiled for GPU " + std::to_string(g0.dev_id) + " (" + g0.dev_name +
                      ", sm_" + std::to_string(g0.sm_version) + "). Rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                      std::to_string(g0.sm_version);
                return false;
            } else if (ke != cudaSuccess) {
                err = std::string("CUDA launch error: ") + cudaGetErrorString(ke);
                return false;
            }
        }

        if (do_dump && done == 0) {
            std::filesystem::create_directories(opts_.dump_taps_dir);
            impl_->dump_bf16_as_f32_device(0, g0.d_emb_in, (size_t)chunk * H, opts_.dump_taps_dir + "/embed.bin");
        }

        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

            if (gi > 0) {
                auto& gprev = impl_->gpus[(size_t)(gi - 1)];
                size_t sbytes = (size_t)chunk * R * H * sizeof(float);
                if (impl_->p2p_pair[(size_t)gi]) {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
                } else {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    NC_CUDA_CHECK(cudaMemcpy(impl_->h_streams_bridge, gprev.d_streams, sbytes, cudaMemcpyDeviceToHost));
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, impl_->h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g.stream));
                }
            }

            const int b0 = placement_.block_start[(size_t)gi];
            const int b1 = placement_.block_end[(size_t)gi];
            for (int b = b0; b < b1; ++b) {
                auto& bw = impl_->blocks[(size_t)b];
                const auto& spec = bw.spec;
                Impl::MoeDispatchPlan moe_plan;
                g_prof.layer = b;

                const bool pb = cfg_.is_gguf;
                const bool dec_q8 = (chunk <= 6 && impl_->is_gguf);
                // Everything up to the host wait on ev_router: router, mixer, wide write and the dense / shared FFN.
                auto pre_dispatch = [&]() {
                    if (spec.ffn == FfnKind::MOE) {
                        uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                         ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                             bw.moe.shortcut_pre_norm, g.d_shortcut,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
                        impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, chunk, sc_q8);
                        g_prof.lap("router + latent", g.stream);
                    }

                    uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                    nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                         bw.attn_norm, g.d_normed,
                                         chunk, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
                    if (tap_on && (b == 1 || b == 11 || b == 20 || b == 30))
                        tap(b == 1 ? 0 : b == 11 ? 1 : b == 20 ? 2 : 3, g.d_normed, g.d_streams, g.stream);
                    const bool time_mix = chunk >= 1024 && spec.ffn == FfnKind::MOE && bw.moe.mix_T == 0;
                    if (time_mix) {
                        for (auto& ev : bw.moe.mix_ev) if (!ev) cudaEventCreateWithFlags(&ev, 0);
                        cudaEventRecord(bw.moe.mix_ev[0], g.stream);
                    }
                    NcSharedRows<GdpState> gsh;
                    NcSharedRows<DsaCache> dsh;
                    if (spec.mixer == MixerKind::GDP) {
                        impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, chunk, attn_q8,
                                             pr ? impl_->shared_rows(gsh, impl_->gdp_states, &Impl::SlotState::gdp_states, (size_t)spec.gdp_idx, cur_pos_) : nullptr);
                    } else {
                        impl_->run_dsa_mixer(g, bw.dsa, impl_->dsa_caches[(size_t)spec.dsa_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, cur_pos_, chunk, attn_q8,
                                             pr ? impl_->shared_rows(dsh, impl_->dsa_caches, &Impl::SlotState::dsa_caches, (size_t)spec.dsa_idx, cur_pos_) : nullptr);
                    }
                    if (time_mix) { cudaEventRecord(bw.moe.mix_ev[1], g.stream); bw.moe.mix_T = chunk; }

                    nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                                  bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    g_prof.lap(spec.mixer == MixerKind::GDP ? "GDP mixer" : "DSA attention", g.stream);

                    if (spec.ffn == FfnKind::DENSE) {
                        uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, chunk, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
                        uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                        nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                        nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
                        nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                                      bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    } else if (spec.ffn == FfnKind::MOE) {
                        uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, chunk, ffn_q8);
                    }
                    g_prof.lap("dense / shared FFN", g.stream);
                };
                // GDP blocks do not depend on the position, so their decode / verify segment is the same work every
                // step: with --cuda-graph it is one graph launch instead of ~20 kernel launches.
                if (impl_->seg_graphs_on && spec.mixer == MixerKind::GDP && chunk <= 6 && !do_dump && !pr && !tap_on) {
                    const uint64_t key = (uint64_t)b | ((uint64_t)chunk << 16) |
                                         ((uint64_t)(impl_->record_gdp_hist ? 1 : 0) << 24) | ((uint64_t)(dec_q8 ? 1 : 0) << 25);
                    if (spec.ffn == FfnKind::MOE) impl_->commit_moe_promotions(bw.moe);
                    if (!impl_->run_segment(g, key, pre_dispatch, err)) return false;
                } else {
                    pre_dispatch();
                }

                if (spec.ffn == FfnKind::MOE) {
                    coming_moes(b + 1);
                    impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, chunk,
                                                 opts_.shortcut_overlap, opts_.promote_thresh,
                                                 stats_, moe_plan);
                    g_prof.lap("router wait + plan", g.stream);
                    impl_->pump_next.clear();
                    impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, chunk, stats_, moe_plan);
                    nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                  bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                }

                if (do_dump && done == 0 && (b <= 5 || b == cfg_.num_blocks() - 1)) {
                    char fn[256];
                    std::snprintf(fn, sizeof(fn), "%s/block_%02d_streams.bin", opts_.dump_taps_dir.c_str(), b);
                    impl_->dump_f32_device(gi, g.d_streams, (size_t)chunk * R * H, fn);
                }
            }
        }

        const bool had_prev = (cur_pos_ > 0);
        cur_pos_ += pr ? r0 : chunk;
        for (int i = 1; pr && i < pr->n; ++i) pr->of[i]->cur_pos += pr->rows(i);
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        uint8_t* head_q8 = (chunk <= 6 && is_last_chunk && (!token_ids || !impl_->mtp.loaded) &&
                            nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
        nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit,
                             gl.d_final_norm_w, gl.d_final_h,
                             chunk, H, R, cfg_.norm_eps, gl.stream, cfg_.is_gguf, head_q8);
        if (tap_on) tap(4, gl.d_final_h, gl.d_streams, gl.stream);

        // If MTP is loaded, populate MTP KV cache for (token[done], prev_last_h) whenever continuing
        // an existing sequence (had_prev || done > 0), then batch-populate the remaining chunk - 1 pairs.
        if (token_ids && impl_->mtp.loaded) {
            if ((done > 0 || had_prev) && impl_->mtp.pos < opts_.max_ctx) {
                impl_->run_mtp_step(gl, cfg_, token_ids[done], gl.d_saved_last_h,
                                    nullptr, opts_.shortcut_overlap, 0, stats_);
            }
            if (chunk > 1) {
                int mtp_batch = std::min(chunk - 1, opts_.max_ctx - impl_->mtp.pos);
                if (mtp_batch > 0) {
                    impl_->run_mtp_batch(gl, cfg_, token_ids + done + 1, gl.d_final_h,
                                         mtp_batch, nullptr, opts_.shortcut_overlap, 0, stats_);
                }
            }
        }

        impl_->last_chunk_rows = chunk;

        // Always save last trunk hidden state of this chunk (for next chunk MTP boundary + next decode step)
        const __nv_bfloat16* last_h = gl.d_final_h + (size_t)(chunk - 1) * H;
        cudaMemcpyAsync(gl.d_saved_last_h, last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);

        g_prof.lap("rest", gl.stream);
        if (adapt_here) {
            impl_->adapt_placement(g0, cfg_, is_last_chunk ? "after prompt" : "after first chunk", is_last_chunk);
            impl_->adapt_since = 0;
        } else if (T < 32 && n_gpus == 1 && impl_->adapt_every > 0 && (impl_->adapt_since += T) >= impl_->adapt_every) {
            if (!(impl_->mover.on && impl_->reading_now)) impl_->adapt_placement(g0, cfg_, "while writing", true);   // not in a long prompt's gap
            impl_->adapt_since = 0;
            impl_->lend.need_plan = true;
        }
        g_prof.lap("swapping experts", gl.stream);
        done += chunk;
        for (int i = 1; pr && i < pr->n; ++i)
            pr->of[i]->active_tokens.insert(pr->of[i]->active_tokens.end(), token_ids + pr->at[i], token_ids + pr->at[i + 1]);
        for (int ci = 0; ci < (pr ? r0 : chunk); ++ci) {
            active_tokens_.push_back(token_ids ? token_ids[done - chunk + ci] : -1);
        }
        // --ckpt-dir: a save point inside a long prompt (the end of a prompt is saved by the caller)
        if (impl_->ck && !pr && token_ids && !impl_->record_gdp_hist && !is_last_chunk) ckpt_tick(active_slot_);
        if (!is_last_chunk && planned == 0 && chunk_gap_ && other_work_ && other_work_(T - done) != 0) {
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            const bool defer = impl_->defer_final_sync;   // belongs to this call, not to the ones that run in the gap
            impl_->defer_final_sync = false;
            chunk_gap_();
            impl_->defer_final_sync = defer;
            NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        }

        if (is_last_chunk) {
            if (do_dump) {
                impl_->dump_bf16_as_f32_device(n_gpus - 1, gl.d_final_h, (size_t)chunk * H,
                                               opts_.dump_taps_dir + "/final_norm.bin");
                impl_->taps_dumped = true;
            }

            if (need_full_logits || out_greedy_id != nullptr) {
                nc_linear_f32(gl.cublas, last_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, (chunk == 1) ? head_q8 : nullptr, gl.d_act_q8, gl.fp8_deq_elems);
            }

            if (need_full_logits && out_last_logits) {
                out_last_logits->resize((size_t)cfg_.vocab_size);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), gl.d_logits,
                                              (size_t)cfg_.vocab_size * sizeof(float),
                                              cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                if (out_greedy_id) {
                    int best = 0;
                    float bv = (*out_last_logits)[0];
                    for (int i = 1; i < cfg_.vocab_size; ++i) {
                        if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
                    }
                    *out_greedy_id = best;
                }
            } else if (out_greedy_id) {
                nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_greedy_id, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            } else if (!impl_->defer_final_sync) {
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
        }
    }
    if (T >= 1024 && g_prof.mode) {
        ColdPump& pu = impl_->pump;
        std::fprintf(stderr, "[prof] copier: %.1f GiB sent, %.2f s with nothing to do, %.2f s ring full, %.2f s in RAM copies; CPU cost scale %.2f, mixer us/token:",
                     pu.s_gib.exchange(0), pu.s_idle.exchange(0), pu.s_full.exchange(0), pu.s_memcpy.exchange(0), impl_->cpu_scale);
        for (auto& bw : impl_->blocks) if (bw.spec.ffn == FfnKind::MOE) std::fprintf(stderr, " %.1f", bw.moe.mix_us);
        std::fprintf(stderr, "\n");
    }
    if (T >= 1024) g_prof.report();  // server runs never reach unload()
    return true;
}

bool NcEngine::logits_rows(int first, int rows, float* out, std::string& err) {
    auto& gl = impl_->gpus.back();
    if (rows < 1 || rows > 6 || first < 0 || first + rows > impl_->last_chunk_rows) { err = "logits_rows: not in the last pass"; return false; }
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    nc_linear_f32(gl.cublas, gl.d_final_h + (size_t)first * cfg_.dim, gl.output_w, gl.d_logits, rows, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
    NC_CUDA_CHECK(cudaMemcpyAsync(out, gl.d_logits, (size_t)rows * cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
    return true;
}

bool NcEngine::step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err) {
    return step_mtp_impl(last_token, depth, nullptr, nullptr, out_tokens, err);
}

bool NcEngine::step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                               std::vector<int>& out_tokens, std::string& err) {
    return step_mtp_impl(last_token, depth, &sp, &rng, out_tokens, err);
}

// One token without guesses. It is drawn on the GPU, as in shared passes, instead of copying all scores to the host (STRATA_SAMPLE_GPU=0: as before).
bool NcEngine::step_plain(int last_token, const NcSamplingParams* sp, std::mt19937_64* rng, int* out, std::string& err) {
    if (!sp) return forward_tokens(&last_token, 1, false, nullptr, out, err);
    static const bool on_gpu = nc_env_int("STRATA_SAMPLE_GPU", 1) != 0;
    if (on_gpu) return forward_and_sample(&last_token, 1, sp->temp, sp->top_p, sp->min_p, sp->top_k, (*rng)(), out, err);
    std::vector<float> lg;
    if (!forward_tokens(&last_token, 1, true, &lg, nullptr, err)) return false;
    *out = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
    return true;
}

// sp == nullptr: greedy verification (accept drafts while they equal the target argmax).
// sp != nullptr: speculative sampling against the target distribution sp (nc_spec_verify_drafts).
bool NcEngine::step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                             std::vector<int>& out_tokens, std::string& err) {
    out_tokens.clear();
    depth = std::min(depth, std::min(5, std::max(0, opts_.ctx_of(active_slot_) - cur_pos_ - 1))); // history holds up to 1 + 5 = 6 positions
    const bool have_lookup = (impl_->suffix_drafter && opts_.lookup_min_match > 0 &&
                              nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk) >= 1);
    depth = nc_max_verify_drafts(depth, opts_.max_chunk);   // --chunk 1: 0, plain decode
    int req_depth = depth;
    if (opts_.mtp_adaptive && impl_->mtp.loaded && depth > 1) {
        req_depth = std::clamp(impl_->mtp_eff_depth, 0, depth);
        if (req_depth == 0) {
            if (++impl_->mtp_cooldown >= 16) {
                impl_->mtp_cooldown = 0;
                req_depth = 1;
            }
        }
    }
    if ((!impl_->mtp.loaded || req_depth <= 0) && !have_lookup) {
        int nxt = 0;
        if (!step_plain(last_token, sp, rng, &nxt, err)) return false;
        out_tokens.push_back(nxt);
        return true;
    }

    const int H = cfg_.dim;
    auto& gl = impl_->gpus.back();
    auto& m = impl_->mtp;
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    const int saved_pos = cur_pos_;
    const int saved_mtp_pos = m.pos;

    std::vector<int> draft_ids;
    bool used_lookup = false;
    bool gated = false;        // the last draft was too unsure and is not in draft_ids
    float draft_p = 0.0f;
    const auto t_step = std::chrono::steady_clock::now();
    auto t_draft = t_step, t_verify = t_step;
    if (have_lookup) {
        impl_->sync_suffix_and_append(active_tokens_, last_token);
        const int max_l = std::clamp(nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk), 1, 5);
        int32_t lbuf[5] = {};
        const int ln = impl_->suffix_drafter->propose(max_l, lbuf);
        const int min_accept_len = (impl_->mtp.loaded && depth >= 2) ? 2 : 1;
        if (ln >= min_accept_len && saved_pos + 1 + ln < opts_.ctx_of(active_slot_)) {
            draft_ids.reserve((size_t)ln);
            for (int i = 0; i < ln; ++i) draft_ids.push_back((int)lbuf[i]);
            used_lookup = true;
        }
    }

    if (!used_lookup) {
        if (!impl_->mtp.loaded || req_depth <= 0) {
            int nxt = 0;
            if (!step_plain(last_token, sp, rng, &nxt, err)) return false;
            out_tokens.push_back(nxt);
            return true;
        }
        // 1. Draft `req_depth` tokens sequentially using 1-layer MTP head
        const int need_mtp_kv = std::min(opts_.max_ctx, std::max(cur_pos_, m.pos) + req_depth + 1);
        if (!impl_->ensure_kv_mapped(need_mtp_kv, cfg_, opts_, stats_, err)) return false;
        draft_ids.reserve((size_t)req_depth);
        int cur_tok = last_token;
        __nv_bfloat16* cur_h = gl.d_saved_last_h;

        for (int d = 0; d < req_depth; ++d) {
            if (m.pos >= opts_.max_ctx) break;
            impl_->run_mtp_step(gl, cfg_, cur_tok, cur_h, gl.d_final_h,
                                opts_.shortcut_overlap, opts_.promote_thresh, stats_, d > 0);
            cur_h = gl.d_final_h;
            nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
            nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
            int pred = 0;
            const bool want_p = impl_->mtp_min_p > 0.0f || impl_->mtp_log;
            if (want_p) {
                nc_top1_prob_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_val, impl_->d_draft_p, gl.stream);
                cudaMemcpyAsync(&draft_p, impl_->d_draft_p, sizeof(float), cudaMemcpyDeviceToHost, gl.stream);
            }
            cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream);
            cudaStreamSynchronize(gl.stream);
            if (impl_->mtp_log && impl_->mtp_checked < 20) {
                ++impl_->mtp_checked;
                std::vector<float> lg((size_t)cfg_.vocab_size);
                cudaMemcpy(lg.data(), gl.d_logits, lg.size() * sizeof(float), cudaMemcpyDeviceToHost);
                const float mx = *std::max_element(lg.begin(), lg.end());
                double sum = 0.0;
                for (float x : lg) sum += std::exp((double)x - mx);
                std::fprintf(stderr, "[mtp-check] confidence on the GPU %.5f, on the CPU %.5f\n", draft_p, 1.0 / sum);
            }
            if (draft_p < impl_->mtp_min_p) { gated = true; break; }
            draft_ids.push_back(pred);
            cur_tok = pred;
        }
    }

    // 2. SINGLE batched trunk verify pass on [last_token, draft_0, ..., draft_{k-1}] recording on-device GDP history!
    if (impl_->mtp_log) t_draft = std::chrono::steady_clock::now();
    if (used_lookup && impl_->mtp.loaded) {
        cudaMemcpyAsync(gl.d_mtp_x, gl.d_saved_last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    }
    bool old_mtp_flag = m.loaded;
    m.loaded = false;
    impl_->record_gdp_hist = true;
    std::vector<int> verify_in;
    verify_in.push_back(last_token);
    for (int d : draft_ids) verify_in.push_back(d);
    const int Vlen = (int)verify_in.size();

    // Pass out_greedy_id=nullptr to skip redundant lm_head read inside forward_tokens!
    impl_->defer_final_sync = true;   // the lm_head + argmax below go on the same stream and end in one sync
    bool ok = forward_tokens(verify_in.data(), Vlen, false, nullptr, nullptr, err);
    impl_->defer_final_sync = false;
    impl_->record_gdp_hist = false;
    m.loaded = old_mtp_flag;
    if (!ok) return false;

    // 3. Exact greedy verification over all Vlen<=4 verify positions in ONE single batched lm_head read!
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const uint8_t* v_head_q8 = (Vlen <= 6 && impl_->is_gguf && nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
    nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, Vlen, gl.d_fp8_deq, gl.stream, v_head_q8, gl.d_act_q8, gl.fp8_deq_elems);
    int accepted = 0;
    if (!sp) {
        for (int i = 0; i < Vlen; ++i) {
            nc_argmax_f32(gl.d_logits + (size_t)i * cfg_.vocab_size, cfg_.vocab_size,
                          gl.d_argmax_id + i, gl.d_argmax_val + i, gl.stream);
        }
        std::vector<int> target_ids((size_t)Vlen);
        // Also the trunk's error check: forward_tokens left its final sync to this one (defer_final_sync).
        NC_CUDA_CHECK(cudaMemcpyAsync(target_ids.data(), gl.d_argmax_id, (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

        for (int d = 0; d < (int)draft_ids.size(); ++d) {
            if (target_ids[(size_t)d] == draft_ids[(size_t)d]) {
                out_tokens.push_back(draft_ids[(size_t)d]);
                accepted++;
            } else {
                out_tokens.push_back(target_ids[(size_t)d]);
                break;
            }
        }
        if (accepted == (int)draft_ids.size()) {
            out_tokens.push_back(target_ids[(size_t)draft_ids.size()]);
        }
    } else {
        // Speculative sampling instead of greedy verification (nc_sampling.hpp). Logit rows are copied one at a time,
        // so a rejected draft skips the rows behind it.
        const int V = cfg_.vocab_size;
        std::vector<float>& row = impl_->h_spec_logits;
        row.resize((size_t)V);
        std::string copy_err;
        auto target_logits = [&](int i) -> const float* {
            cudaError_t ce = cudaMemcpyAsync(row.data(), gl.d_logits + (size_t)i * V, (size_t)V * sizeof(float),
                                             cudaMemcpyDeviceToHost, gl.stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(gl.stream);
            if (ce != cudaSuccess) { copy_err = cudaGetErrorString(ce); return nullptr; }
            return row.data();
        };
        accepted = nc_spec_verify_drafts(draft_ids, V, *sp, target_logits, *rng, out_tokens);
        if (accepted < 0) {
            err = "MTP speculative sampling: logits copy failed: " + copy_err;
            return false;
        }
    }

    if (impl_->mtp_log && impl_->mtp.loaded) {
        t_verify = std::chrono::steady_clock::now();
        auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        std::fprintf(stderr, "[mtp-step] %s drafts %d accepted %d p %.4f draft_ms %.3f verify_ms %.3f\n", used_lookup ? "copy" : gated ? "unsure" : "head",
                     (int)draft_ids.size(), accepted, draft_p, ms(t_step, t_draft), ms(t_draft, t_verify));
    }
    if (used_lookup) {
        impl_->suffix_drafter->observe((int)draft_ids.size(), accepted);
        stats_.lookup_drafted += (uint64_t)draft_ids.size();
        stats_.lookup_accepted += (uint64_t)accepted;
        stats_.lookup_steps += 1;
    } else {
        stats_.mtp_drafted += (uint64_t)draft_ids.size();
        stats_.mtp_accepted += (uint64_t)accepted;
        stats_.mtp_steps += 1;
        if (opts_.mtp_adaptive && depth > 1 && !draft_ids.empty()) {
            const double step_acc = (double)accepted / (double)draft_ids.size();
            impl_->mtp_accept_ema = 0.80 * impl_->mtp_accept_ema + 0.20 * step_acc;
            if (impl_->mtp_accept_ema >= 0.65) {
                impl_->mtp_eff_depth = depth;
            } else if (impl_->mtp_accept_ema >= 0.45) {
                impl_->mtp_eff_depth = std::min(depth, 2);
            } else if (impl_->mtp_accept_ema >= 0.25) {
                impl_->mtp_eff_depth = 1;
            } else {
                impl_->mtp_eff_depth = (stats_.cpu_expert_misses > 0) ? 0 : 1;
            }
        }
    }

    // 4. ZERO-REPLAY on-device GDP state rollback to exact index `accepted` (one copy kernel per GPU)
    if (accepted < (int)draft_ids.size()) {
        for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi)
            if (!impl_->rollback_gdp(gi, active_slot_, impl_->gdp_states, cfg_, accepted, err)) return false;
        cur_pos_ = saved_pos + accepted + 1;
        active_tokens_.resize((size_t)cur_pos_);
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (impl_->mtp.loaded) {
            if (used_lookup) {
                if (m.pos < opts_.max_ctx) {
                    impl_->run_mtp_step(gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                        opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
                if (accepted > 0 && m.pos < opts_.max_ctx) {
                    const int catchup = std::min(accepted, opts_.max_ctx - m.pos);
                    impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                         opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
            } else {
                m.pos = saved_mtp_pos + accepted + 1;
            }
        }
        cudaMemcpyAsync(gl.d_saved_last_h, gl.d_final_h + (size_t)accepted * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    } else if (impl_->mtp.loaded) {
        // All drafts accepted + bonus token! Keep MTP KV cache 100% contiguous.
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (used_lookup) {
            if (m.pos < opts_.max_ctx) {
                impl_->run_mtp_step(gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                    opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
            if (accepted > 0 && m.pos < opts_.max_ctx) {
                const int catchup = std::min(accepted, opts_.max_ctx - m.pos);
                impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                     opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
        } else if (gated) {
            m.pos = saved_mtp_pos + accepted + 1;  // the unsure draft's step already put the last token into the head's cache
        } else {
            m.pos = saved_mtp_pos + accepted;
            if (m.pos < opts_.max_ctx && accepted > 0) {
                impl_->run_mtp_step(gl, cfg_, draft_ids.back(), gl.d_final_h + (size_t)(accepted - 1) * H,
                                    gl.d_mtp_x, false, 0, stats_);
            }
        }
    }
    return true;
}

bool NcEngine::has_mmproj() const {
    return impl_ && impl_->mmproj.is_loaded();
}

bool NcEngine::image_inspect(NcImage& img, std::string& err) const {
    if (!has_mmproj()) { err = "this server reads no images (started without --mmproj)"; return false; }
    return impl_->mmproj.inspect(img, err);
}

bool NcEngine::image_prepare(NcImage& img, std::string& err) const {
    if (!has_mmproj()) { err = "this server reads no images (started without --mmproj)"; return false; }
    return impl_->mmproj.prepare(img, err);
}

bool NcEngine::encode_image(const NcImage& img, std::vector<uint16_t>& out, std::string& err) {
    if (!has_mmproj()) { err = "this server reads no images (started without --mmproj)"; return false; }
    auto& g = impl_->gpus[0];
    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
    // The prompt buffers are idle between passes: the residual streams (max_chunk rows) hold the encoder's activations.
    // Not while STRATA_LEND points them at lent experts, and not with two GPUs (the streams are bridged between them).
    NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    void* scratch = nullptr;
    size_t bytes = 0;
    if (!impl_->lend.on && impl_->gpus.size() == 1 && g.d_streams && nc_env_int("STRATA_MMPROJ_BORROW", 1)) {
        scratch = g.d_streams;
        bytes = (size_t)opts_.max_chunk * (size_t)cfg_.num_residuals * (size_t)cfg_.dim * sizeof(float);
    }
    return impl_->mmproj.encode(img, out, scratch, bytes, g.stream, err);
}

bool NcEngine::encode_image_side(const NcImage& img, std::vector<uint16_t>& out, std::string& err) const {
    if (!has_mmproj()) { err = "this server reads no images (started without --mmproj)"; return false; }
    NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[0].dev_id));
    static const size_t keep = (size_t)std::max(1, nc_env_int("STRATA_MMPROJ_SIDE_KEEP_MB", 256)) << 20;
    return impl_->mmproj.encode(img, out, nullptr, 0, nullptr, err, keep);
}

void NcEngine::set_image_rows(std::vector<NcImageRows> rows) { impl_->image_rows = std::move(rows); }

bool NcEngine::image_rows_cover(const int* ids, int n, int first_pos, std::string& err) const {
    for (int i = 0; i < n; ++i) {
        if (!nc_is_image_token(ids[i])) continue;
        const int p = first_pos + i;
        bool have = false;
        for (const auto& r : impl_->image_rows) have |= p >= r.pos && p < r.pos + r.n && r.rows;
        if (!have) { err = "image row at position " + std::to_string(p) + " has no encoder output"; return false; }
    }
    return true;
}

bool NcEngine::encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                                 int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_file(path, out_bf16, out_tokens, err);
}

bool NcEngine::encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                                int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_url(url, out_bf16, out_tokens, err);
}

}  // namespace strata::nemochonk
