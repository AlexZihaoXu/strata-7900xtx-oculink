// engine/src/nemochonk/nc_mmproj.cu - Pixtral vision encoder on the GPU, weights streamed from the file or pinned RAM (see nc_mmproj.hpp).
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_GIF
#define STBI_ONLY_BMP
#include "third_party/stb/stb_image.h"

#include "nc_mmproj.hpp"
#include "strata/core/conversation_file.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <fcntl.h>
#include <unistd.h>

namespace strata::nemochonk {

namespace {

__device__ __forceinline__ float bf2f(uint16_t u) { return __uint_as_float((uint32_t)u << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u) return (uint16_t)((u >> 16) | ((u & 0xFFFF) ? 0x40u : 0u));   // inf / nan
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
inline uint16_t f2bf_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return (uint16_t)((u >> 16) | ((u & 0xFFFF) ? 0x40u : 0u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

constexpr int NT = 256;

// Block-wide sum over NT threads (shared memory only: no assumption on the wave size).
__device__ float block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = NT / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}
__device__ float block_max(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = NT / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

// RMS norm of each row of x [rows][H] (F32) times w; to out_f (F32, may be x) or out_b (BF16).
__global__ void k_rms(const float* x, const float* w, float* out_f, uint16_t* out_b, int H, float eps) {
    __shared__ float sh[NT];
    const float* r = x + (size_t)blockIdx.x * H;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += NT) ss += r[i] * r[i];
    const float inv = rsqrtf(block_sum(ss, sh) / (float)H + eps);
    for (int i = threadIdx.x; i < H; i += NT) {
        const float v = r[i] * inv * w[i];
        if (out_f) out_f[(size_t)blockIdx.x * H + i] = v;
        else out_b[(size_t)blockIdx.x * H + i] = f2bf(v);
    }
}

// 2D RoPE (adjacent pairs) on t [N][nh][hd] BF16 in place; cs, sn [N][hd]. One block per (token, head), hd/2 threads.
__global__ void k_rope(uint16_t* t, const float* cs, const float* sn, int nh, int hd) {
    const int tok = blockIdx.x / nh, h = blockIdx.x % nh, i = threadIdx.x;
    uint16_t* v = t + ((size_t)tok * nh + h) * hd;
    const float c = cs[(size_t)tok * hd + 2 * i], s = sn[(size_t)tok * hd + 2 * i];
    const float x0 = bf2f(v[2 * i]), x1 = bf2f(v[2 * i + 1]);
    v[2 * i] = f2bf(x0 * c - x1 * s);
    v[2 * i + 1] = f2bf(x0 * s + x1 * c);
}

// Softmax of each row of S [R][N] (F32) after scaling, to P (BF16).
__global__ void k_softmax(const float* S, uint16_t* P, int N, float scale) {
    __shared__ float sh[NT];
    const float* r = S + (size_t)blockIdx.x * N;
    uint16_t* o = P + (size_t)blockIdx.x * N;
    float mx = -3.0e38f;
    for (int j = threadIdx.x; j < N; j += NT) mx = fmaxf(mx, r[j] * scale);
    mx = block_max(mx, sh);
    float se = 0.0f;
    for (int j = threadIdx.x; j < N; j += NT) se += __expf(r[j] * scale - mx);
    const float inv = 1.0f / fmaxf(block_sum(se, sh), 1e-30f);
    for (int j = threadIdx.x; j < N; j += NT) o[j] = f2bf(__expf(r[j] * scale - mx) * inv);
}

__global__ void k_add(float* x, const uint16_t* y, size_t n) {
    for (size_t i = blockIdx.x * (size_t)NT + threadIdx.x; i < n; i += (size_t)gridDim.x * NT) x[i] += bf2f(y[i]);
}
__global__ void k_silu_mul(uint16_t* g, const uint16_t* u, size_t n) {
    for (size_t i = blockIdx.x * (size_t)NT + threadIdx.x; i < n; i += (size_t)gridDim.x * NT) {
        const float a = bf2f(g[i]);
        g[i] = f2bf(a / (1.0f + __expf(-a)) * bf2f(u[i]));
    }
}
__global__ void k_gelu(const float* p, uint16_t* o, size_t n) {
    for (size_t i = blockIdx.x * (size_t)NT + threadIdx.x; i < n; i += (size_t)gridDim.x * NT) {
        const float v = p[i];
        o[i] = f2bf(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
    }
}
// 2x2 patch merge: cat[m][c*4 + dy*2 + dx] = x[(2*my+dy)*nw + 2*mx+dx][c], BF16 out.
__global__ void k_merge(const float* x, uint16_t* cat, int nw, int mw, int H, size_t total) {
    for (size_t i = blockIdx.x * (size_t)NT + threadIdx.x; i < total; i += (size_t)gridDim.x * NT) {
        const size_t m = i / (size_t)H;
        const int c = (int)(i % (size_t)H);
        const int my = (int)(m / (size_t)mw), mx = (int)(m % (size_t)mw);
        uint16_t* d = cat + m * 4 * (size_t)H + (size_t)c * 4;
        for (int dy = 0; dy < 2; ++dy)
            for (int dx = 0; dx < 2; ++dx)
                d[dy * 2 + dx] = f2bf(x[((size_t)(2 * my + dy) * nw + 2 * mx + dx) * H + c]);
    }
}

inline int nc_env_int_mm(const char* k, int d) { const char* v = std::getenv(k); return v ? std::atoi(v) : d; }

inline int grid_for(size_t n) { return (int)std::min<size_t>((n + NT - 1) / NT, 4096); }

}  // namespace

// ---- CPU preparation

void nc_mmproj_prepare_rgb(const NcMmprojConfig& cfg, const uint8_t* rgb, const NcImageGeom& g, std::vector<float>& chw, int threads) {
    struct Tap { int p[4]; float w[4]; };
    auto taps = [](int n, int m) {
        std::vector<Tap> t((size_t)m);
        constexpr float A = -0.75f;
        for (int i = 0; i < m; ++i) {
            const double z = (i + 0.5) * ((double)n / m) - 0.5;
            const int b0 = (int)std::floor(z);
            const float x = (float)(z - b0), y = 1.0f - x;
            for (int j = 0; j < 4; ++j) t[(size_t)i].p[j] = std::clamp(b0 + j - 1, 0, n - 1);
            float* w = t[(size_t)i].w;
            w[0] = A * x * y * y;
            w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
            w[2] = ((A + 2) * y - (A + 3)) * y * y + 1;
            w[3] = 1 - w[0] - w[1] - w[2];
        }
        return t;
    };
    const int sw = g.src_w, sh = g.src_h, dw = g.dst_w, dh = g.dst_h;
    const auto TX = taps(sw, dw), TY = taps(sh, dh);
    chw.assign((size_t)3 * dh * dw, 0.0f);
    auto rows = [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const Tap& ty = TY[(size_t)y];
            for (int x = 0; x < dw; ++x) {
                const Tap& tx = TX[(size_t)x];
                for (int c = 0; c < 3; ++c) {
                    float v = 0.0f;
                    for (int j = 0; j < 4; ++j)
                        for (int i = 0; i < 4; ++i)
                            v += (float)rgb[((size_t)ty.p[j] * sw + tx.p[i]) * 3 + c] * (tx.w[i] * ty.w[j]);
                    chw[(size_t)c * dh * dw + (size_t)y * dw + x] = (v / 255.0f - cfg.image_mean[c]) / cfg.image_std[c];
                }
            }
        }
    };
    threads = std::clamp(threads, 1, 16);
    if (threads == 1 || dh < 64) { rows(0, dh); return; }
    std::vector<std::thread> th;
    for (int t = 0; t < threads; ++t) th.emplace_back(rows, dh * t / threads, dh * (t + 1) / threads);
    for (auto& t : th) t.join();
}

// ---- the encoder

struct NcMmprojEncoder::Impl {
    bool loaded = false;
    int dev = 0;
    NcMmprojConfig cfg;
    uint64_t ident = 0;
    // Where the streamed weights come from. pinned (STRATA_MMPROJ_HOST=pinned): all of them in pinned host memory, BF16, in
    // the order of use. file (default): read from the GGUF file into a ring of pinned staging buffers, with O_DIRECT
    // (the page cache cannot hold the file under the serving RAM cap, so reading through it only evicts other files)
    // and 4 threads per weight; STRATA_MMPROJ_DIRECT=0 reads through the page cache instead.
    bool pinned = false;
    NcGgufDir gguf;
    uint8_t* host = nullptr;
    size_t host_size = 0;
    struct W { size_t off = 0, bytes = 0; uint64_t file_off = 0; int shard = 0, out = 0, in = 0; bool f32 = false; std::string name; };
    int dfd = -1;                  // O_DIRECT descriptor of the file (file mode), -1 when not available
    std::vector<W> blk;            // 7 per block: q k v o gate up down
    W merger, mm1, mm2;            // streamed too
    std::vector<float> patch_w;    // F32 patch embedding [H][3*ps*ps], 4.6 MiB on the heap
    size_t ring_slot = 0;          // the largest streamed weight (BF16 bytes)
    static constexpr int NSTAGE = 4;
    uint8_t* stage[NSTAGE] = {};
    cudaEvent_t stage_ev[NSTAGE] = {};
    std::vector<float> tmp;        // F32 -> BF16 conversion in file mode
    std::vector<float> pre_ln, mm_norm, img_break;
    std::vector<std::vector<float>> ln1, ln2;
    cublasHandle_t blas = nullptr;
    cudaStream_t copy = nullptr;
    cudaStream_t side = nullptr;   // non-blocking: kernels run beside the engine's streams (encode with no stream given)
    std::mutex mu;                 // one image at a time (staging, ring events, the BLAS handle)
    cudaEvent_t ev_copied[3] = {}, ev_used[3] = {}, ev_t0 = nullptr, ev_t1 = nullptr;
    mutable Times last;
    mutable double read_ms = 0.0;  // file mode: time in reads, last call
    mutable double wait_ms = 0.0;  // file mode: time waiting for a staging buffer (the GPU is behind), last call

    ~Impl() { release(); }
    void release() {
        if (dfd >= 0) ::close(dfd);
        dfd = -1;
        if (host) cudaFreeHost(host);
        host = nullptr;
        host_size = 0;
        for (int i = 0; i < NSTAGE; ++i) {
            if (stage[i]) cudaFreeHost(stage[i]);
            if (stage_ev[i]) cudaEventDestroy(stage_ev[i]);
            stage[i] = nullptr;
            stage_ev[i] = nullptr;
        }
        if (blas) cublasDestroy(blas);
        blas = nullptr;
        if (copy) cudaStreamDestroy(copy);
        copy = nullptr;
        if (side) cudaStreamDestroy(side);
        side = nullptr;
        for (int i = 0; i < 3; ++i) {
            if (ev_copied[i]) cudaEventDestroy(ev_copied[i]);
            if (ev_used[i]) cudaEventDestroy(ev_used[i]);
            ev_copied[i] = ev_used[i] = nullptr;
        }
        if (ev_t0) cudaEventDestroy(ev_t0);
        if (ev_t1) cudaEventDestroy(ev_t1);
        ev_t0 = ev_t1 = nullptr;
        blk.clear();
        gguf.close();
        loaded = false;
    }
    // File mode: streamed weight w into staging buffer st (ring_slot + 8 KiB); src gets where its BF16 bytes start.
    // BF16 weights with O_DIRECT: the 4 KiB-aligned range that holds the weight, split over 4 threads.
    bool read_stage(const W& w, uint8_t* st, const uint8_t*& src, std::string& err) {
        src = st;
        if (w.f32 || dfd < 0 || w.shard != 0) return read_bf16(w, st, err);
        constexpr uint64_t A = 4096;
        const uint64_t a = w.file_off / A * A, lead = w.file_off - a;
        const uint64_t len = (lead + w.bytes + A - 1) / A * A;
        const int nt = len >= (8u << 20) ? 4 : 1;
        const uint64_t part = (len / nt + A - 1) / A * A;
        bool bad = false;
        auto run = [&](uint64_t from, uint64_t to) {
            while (from < to) {
                const ssize_t r = ::pread(dfd, st + from, (size_t)(to - from), (off_t)(a + from));
                if (r <= 0) { if (from < lead + w.bytes) bad = true; return; }   // a short read past the end of the file is fine
                from += (uint64_t)r;
            }
        };
        if (nt == 1) {
            run(0, len);
        } else {
            std::vector<std::thread> th;
            for (int t = 0; t < nt; ++t) {
                const uint64_t f = std::min(len, part * t), e = std::min(len, part * (t + 1));
                if (f < e) th.emplace_back(run, f, e);
            }
            for (auto& t : th) t.join();
        }
        if (bad) { err = "mmproj: read failed for " + w.name; return false; }
        src = st + lead;
        return true;
    }
    // Reads streamed weight w as BF16 into dst (file mode).
    bool read_bf16(const W& w, uint8_t* dst, std::string& err) {
        if (!w.f32) return gguf.read_tensor(w.name, dst, w.bytes, err);
        if (!gguf.read_tensor_f32(w.name, tmp, err)) return false;
        uint16_t* d = reinterpret_cast<uint16_t*>(dst);
        for (size_t i = 0; i < tmp.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &tmp[i], 4);
            if (u & 0xFFFFu) { err = "mmproj: " + w.name + " is not exactly BF16"; return false; }
            d[i] = (uint16_t)(u >> 16);
        }
        return true;
    }
};

NcMmprojEncoder::NcMmprojEncoder() : p_(std::make_unique<Impl>()) {}
NcMmprojEncoder::~NcMmprojEncoder() = default;
bool NcMmprojEncoder::is_loaded() const { return p_->loaded; }
const NcMmprojConfig& NcMmprojEncoder::config() const { return p_->cfg; }
uint64_t NcMmprojEncoder::identity() const { return p_->ident; }
size_t NcMmprojEncoder::host_bytes() const { return p_->host_size; }
NcMmprojEncoder::Times NcMmprojEncoder::last() const { return p_->last; }
void NcMmprojEncoder::unload() { p_->release(); }

bool NcMmprojEncoder::load(const std::string& path, int cuda_dev, std::string& err) {
    auto& I = *p_;
    I.release();
    I.dev = cuda_dev;
    const auto t0 = std::chrono::steady_clock::now();
    NcGgufDir& g = I.gguf;
    if (!g.open(path, err)) return false;
    if (!parse_mmproj_config(g, I.cfg, err)) return false;
    const auto& c = I.cfg;
    const int H = c.hidden_size, F = c.ffn_size, P = c.projection_dim;
    {
        const char* m = std::getenv("STRATA_MMPROJ_HOST");
        const std::string mode = m ? m : "file";
        if (mode != "file" && mode != "pinned") { err = "STRATA_MMPROJ_HOST must be file or pinned"; return false; }
        I.pinned = mode == "pinned";
    }

    // identity: the file's sampled fingerprint and the preparation version; seeds every image id
    {
        uint64_t fp = 0;
        std::string e2;
        if (!core::session_model_fingerprint({{"mmproj", path, false}}, fp, e2)) { err = "mmproj fingerprint: " + e2; return false; }
        I.ident = nc_mix64(fp ^ 0x7069787472616C31ull);   // "pixtral1": bump when preparation or encoding changes
    }

    // every streamed weight is BF16 [out][in] on the GPU
    size_t off = 0;
    auto add = [&](const std::string& name, int out, int in, Impl::W& w) -> bool {
        const auto* ti = g.find(name);
        if (!ti) { err = "mmproj: missing " + name; return false; }
        if (ti->dims.size() < 2 || ti->dims[0] != in || ti->dims[1] != out) { err = "mmproj: unexpected shape of " + name; return false; }
        if (ti->gguf_type != 30 && ti->gguf_type != 0) { err = "mmproj: " + name + " must be BF16 or F32"; return false; }
        w.off = off; w.bytes = (size_t)out * in * 2; w.out = out; w.in = in; w.f32 = ti->gguf_type == 0; w.name = name;
        w.file_off = ti->file_offset; w.shard = ti->shard_idx;
        off += (w.bytes + 4095) & ~(size_t)4095;
        I.ring_slot = std::max(I.ring_slot, w.bytes);
        return true;
    };
    static const char* kNames[7] = {"attn_q", "attn_k", "attn_v", "attn_out", "ffn_gate", "ffn_up", "ffn_down"};
    I.blk.assign((size_t)c.block_count * 7, {});
    for (int b = 0; b < c.block_count; ++b)
        for (int k = 0; k < 7; ++k) {
            const int out = k < 4 ? H : (k < 6 ? F : H), in = k < 4 ? H : (k < 6 ? H : F);
            if (!add("v.blk." + std::to_string(b) + "." + kNames[k] + ".weight", out, in, I.blk[(size_t)b * 7 + k])) return false;
        }
    if (!add("mm.patch_merger.weight", H, 4 * H, I.merger) || !add("mm.1.weight", P, H, I.mm1) || !add("mm.2.weight", P, P, I.mm2)) return false;
    const int pe = 3 * c.patch_size * c.patch_size;
    {
        const auto* ti = g.find("v.patch_embd.weight");
        if (!ti || ti->gguf_type != 0 || ti->nbytes != (uint64_t)H * pe * 4) { err = "mmproj: unexpected v.patch_embd.weight"; return false; }
        if (!g.read_tensor_f32("v.patch_embd.weight", I.patch_w, err)) return false;
    }
    if (cudaSetDevice(I.dev) != cudaSuccess) { err = "mmproj: cudaSetDevice failed"; return false; }
    if (I.pinned) {
        void* hp = nullptr;
        if (cudaHostAlloc(&hp, off, cudaHostAllocDefault) != cudaSuccess) {
            err = "mmproj: cannot pin " + std::to_string(off >> 20) + " MiB of host memory for the projector (STRATA_MMPROJ_HOST=pinned)";
            return false;
        }
        I.host = static_cast<uint8_t*>(hp);
        I.host_size = off;
        for (auto& w : I.blk) if (!I.read_bf16(w, I.host + w.off, err)) return false;
        if (!I.read_bf16(I.merger, I.host + I.merger.off, err) || !I.read_bf16(I.mm1, I.host + I.mm1.off, err) ||
            !I.read_bf16(I.mm2, I.host + I.mm2.off, err)) return false;
    } else {
        for (int i = 0; i < Impl::NSTAGE; ++i) {
            void* hp = nullptr;
            if (cudaHostAlloc(&hp, I.ring_slot + 8192, cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&I.stage_ev[i], cudaEventDisableTiming) != cudaSuccess) {
                err = "mmproj: cannot allocate the staging buffers";
                return false;
            }
            I.stage[i] = static_cast<uint8_t*>(hp);
            I.host_size += I.ring_slot + 8192;
        }
        const char* dv = std::getenv("STRATA_MMPROJ_DIRECT");
        if (!dv || std::atoi(dv) != 0) I.dfd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);   // -1: buffered reads
        // the F32 weights must be exact BF16 values: checked once here (the merger, 64 MiB)
        if (!I.read_bf16(I.merger, I.stage[0], err)) return false;
    }
    if (!g.read_tensor_f32("v.pre_ln.weight", I.pre_ln, err) || !g.read_tensor_f32("mm.input_norm.weight", I.mm_norm, err)) return false;
    if (g.has("v.token_embd.img_break") && !g.read_tensor_f32("v.token_embd.img_break", I.img_break, err)) return false;
    if (!I.img_break.empty() && (int)I.img_break.size() != P) { err = "mmproj: img_break has the wrong size"; return false; }
    I.ln1.resize((size_t)c.block_count);
    I.ln2.resize((size_t)c.block_count);
    for (int b = 0; b < c.block_count; ++b) {
        const std::string p = "v.blk." + std::to_string(b);
        if (!g.read_tensor_f32(p + ".ln1.weight", I.ln1[(size_t)b], err) || !g.read_tensor_f32(p + ".ln2.weight", I.ln2[(size_t)b], err)) return false;
    }
    if (cublasCreate(&I.blas) != CUBLAS_STATUS_SUCCESS) { err = "mmproj: cublasCreate failed"; return false; }
    // the side stream gets the lowest priority, so the engine's own kernels are dispatched first while both run
    int prio_least = 0, prio_greatest = 0;
    bool streams_ok = cudaStreamCreateWithFlags(&I.copy, cudaStreamNonBlocking) == cudaSuccess;
#ifdef STRATA_USE_HIP
    if (streams_ok && hipDeviceGetStreamPriorityRange(&prio_least, &prio_greatest) != hipSuccess) prio_least = 0;
    streams_ok = streams_ok && hipStreamCreateWithPriority(&I.side, hipStreamNonBlocking,
                                                           nc_env_int_mm("STRATA_MMPROJ_LOW_PRIO", 1) ? prio_least : 0) == hipSuccess;
#else
    if (streams_ok && cudaDeviceGetStreamPriorityRange(&prio_least, &prio_greatest) != cudaSuccess) prio_least = 0;
    streams_ok = streams_ok && cudaStreamCreateWithPriority(&I.side, cudaStreamNonBlocking,
                                                            nc_env_int_mm("STRATA_MMPROJ_LOW_PRIO", 1) ? prio_least : 0) == cudaSuccess;
#endif
    if (!streams_ok) { err = "mmproj: cannot create a stream"; return false; }
    for (int i = 0; i < 3; ++i)
        if (cudaEventCreateWithFlags(&I.ev_copied[i], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&I.ev_used[i], cudaEventDisableTiming) != cudaSuccess) { err = "mmproj: cannot create events"; return false; }
    if (cudaEventCreate(&I.ev_t0) != cudaSuccess || cudaEventCreate(&I.ev_t1) != cudaSuccess) { err = "mmproj: cannot create events"; return false; }
    I.loaded = true;
    std::fprintf(stderr, "[mmproj] loaded %s: %d blocks, hidden %d, weights %.0f MiB %s, %.0f MiB pinned, no VRAM held, %.1f s\n",
                 path.c_str(), c.block_count, H, (double)off / (1 << 20), I.pinned ? "in pinned RAM" : (I.dfd >= 0 ? "read from the file per image (O_DIRECT)" : "read from the file per image (page cache)"),
                 (double)I.host_size / (1 << 20), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

bool NcMmprojEncoder::inspect(NcImage& img, std::string& err) const {
    if (!p_->loaded) { err = "mmproj encoder not loaded"; return false; }
    if (img.file.empty() || img.file.size() > (size_t)INT32_MAX) { err = "empty or oversized image"; return false; }
    int w = 0, h = 0, ch = 0;
    if (!stbi_info_from_memory(img.file.data(), (int)img.file.size(), &w, &h, &ch) || w <= 0 || h <= 0) {
        err = "cannot read the image: only PNG, JPEG, GIF and BMP are supported";
        return false;
    }
    static const double max_mp = [] { const char* s = std::getenv("STRATA_IMG_MAX_MP"); return s ? std::atof(s) : 100.0; }();
    if ((double)w * (double)h > max_mp * 1e6) {
        err = "image too large: " + std::to_string(w) + "x" + std::to_string(h) + " pixels (at most " + std::to_string((int)max_mp) +
              " megapixels decoded)";
        return false;
    }
    img.orient = nc_jpeg_exif_orientation(img.file.data(), img.file.size());
    img.geom = img.orient >= 5 ? nc_image_geom(p_->cfg, h, w) : nc_image_geom(p_->cfg, w, h);
    core::SessionHasher hs(p_->ident);
    hs.update(img.file.data(), img.file.size());
    img.id = hs.digest();
    return true;
}

bool NcMmprojEncoder::prepare(NcImage& img, std::string& err) const {
    const auto t0 = std::chrono::steady_clock::now();
    int w = 0, h = 0, ch = 0;
    uint8_t* rgb = stbi_load_from_memory(img.file.data(), (int)img.file.size(), &w, &h, &ch, 3);
    if (!rgb) { err = "cannot decode the image"; return false; }
    const bool swap = img.orient >= 5;
    if ((swap ? h : w) != img.geom.src_w || (swap ? w : h) != img.geom.src_h) {
        stbi_image_free(rgb);
        err = "image size changed between header and pixels";
        return false;
    }
    std::vector<uint8_t> turned;
    if (img.orient >= 2 && img.orient <= 8) nc_apply_orientation(rgb, w, h, img.orient, turned);
    nc_mmproj_prepare_rgb(p_->cfg, turned.empty() ? rgb : turned.data(), img.geom, img.chw,
                          (int)std::min(8u, std::max(1u, std::thread::hardware_concurrency() / 2)));
    stbi_image_free(rgb);
    img.prep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

namespace {
struct Plan {   // scratch layout for N patches
    int N = 0, R = 0, C = 0;
    size_t x = 0, hn = 0, q = 0, k = 0, v = 0, s = 0, pb = 0, g = 0, u = 0, ring = 0, cs = 0, sn = 0, pw = 0, small = 0, total = 0;
    std::vector<std::pair<size_t, size_t>> regs;   // (start, padded size) in layout order: the big activations first
};
Plan make_plan(const NcMmprojConfig& c, const NcImageGeom& g, size_t ring_slot) {
    Plan p;
    const size_t H = (size_t)c.hidden_size, F = (size_t)c.ffn_size, hd = H / c.head_count;
    const int ps = c.patch_size;
    p.N = (g.dst_w / ps) * (g.dst_h / ps);
    const size_t N = (size_t)p.N;
    // attention rows per tile: scores F32 + probabilities BF16 within about 64 MiB; FFN rows per pass within about 64 MiB
    p.R = (int)std::clamp<size_t>((64ull << 20) / (6 * N), 64, N);
    p.C = (int)std::clamp<size_t>((64ull << 20) / (4 * F), 256, N);
    size_t o = 0;
    auto put = [&](size_t& at, size_t bytes) { at = o; const size_t b = (bytes + 4095) & ~(size_t)4095; p.regs.push_back({o, b}); o += b; };
    put(p.x, N * H * 4);
    put(p.hn, N * H * 2);
    put(p.q, N * H * 2);
    put(p.k, N * H * 2);
    put(p.v, N * H * 2);
    put(p.s, (size_t)p.R * N * 4);
    put(p.pb, (size_t)p.R * N * 2);
    put(p.g, (size_t)p.C * F * 2);
    put(p.u, (size_t)p.C * F * 2);
    put(p.ring, 3 * ((ring_slot + 4095) & ~(size_t)4095));
    put(p.cs, N * hd * 4);
    put(p.sn, N * hd * 4);
    put(p.pw, (size_t)H * 3 * ps * ps * 4);
    // norm weights: pre_ln, mm_norm, ln1 and ln2 of every block
    put(p.small, (size_t)(2 + 2 * c.block_count) * H * 4);
    p.total = o;
    return p;
}
}  // namespace

size_t NcMmprojEncoder::scratch_bytes(const NcImageGeom& g) const { return make_plan(p_->cfg, g, p_->ring_slot).total; }

bool NcMmprojEncoder::encode(const NcImage& img, std::vector<uint16_t>& out, void* scratch, size_t scratch_size, cudaStream_t st,
                             std::string& err, size_t min_free_after) const {
    auto& I = *p_;
    if (!I.loaded) { err = "mmproj encoder not loaded"; return false; }
    std::lock_guard<std::mutex> lock(I.mu);
    if (!st) st = I.side;
    const auto& c = I.cfg;
    const NcImageGeom& G = img.geom;
    if (G.dst_w <= 0 || img.chw.size() != (size_t)3 * G.dst_w * G.dst_h) { err = "mmproj: image not prepared"; return false; }
    const int H = c.hidden_size, F = c.ffn_size, Pd = c.projection_dim, nh = c.head_count, hd = H / nh, ps = c.patch_size;
    const int nw = G.dst_w / ps, nhp = G.dst_h / ps;
    const Plan pl = make_plan(c, G, I.ring_slot);
    const int N = pl.N;
    const int mw = G.cols, mh = G.rows, M = mw * mh;

    cudaSetDevice(I.dev);
    // regions that fit go to the borrowed scratch, the rest (from the first that does not fit) to an allocation for this call
    size_t split = 0;
    if (scratch)
        for (const auto& r : pl.regs) {
            if (r.first + r.second > scratch_size) break;
            split = r.first + r.second;
        }
    uint8_t* sbase = static_cast<uint8_t*>(scratch);
    void* own = nullptr;
    size_t vfree = 0, vtotal = 0;
    const size_t keep = min_free_after;   // VRAM that must stay free beside this call's own allocation
    if (split < pl.total && keep && (cudaMemGetInfo(&vfree, &vtotal) != cudaSuccess || vfree < pl.total - split + keep)) {
        cudaGetLastError();
        err = "not enough free VRAM to read this image (" + std::to_string((pl.total - split) >> 20) + " MiB more needed)";
        return false;
    }
    if (split < pl.total && cudaMalloc(&own, pl.total - split) != cudaSuccess) {
        cudaGetLastError();
        err = "not enough free VRAM to read this image (" + std::to_string((pl.total - split) >> 20) + " MiB more needed)";
        return false;
    }
    I.last.borrowed = split;
    I.last.allocated = pl.total - split;
    I.read_ms = I.wait_ms = 0.0;
    struct Free { void* p; ~Free() { if (p) cudaFree(p); } } free_own{own};
    auto at = [&](size_t o) -> uint8_t* { return o < split ? sbase + o : static_cast<uint8_t*>(own) + (o - split); };
    auto F32 = [&](size_t o) { return reinterpret_cast<float*>(at(o)); };
    auto B16 = [&](size_t o) { return reinterpret_cast<uint16_t*>(at(o)); };
    bool ok = true;
    auto ck = [&](cudaError_t e, const char* what) {
        if (e != cudaSuccess && ok) { ok = false; err = std::string("mmproj: ") + what + ": " + cudaGetErrorString(e); }
    };
    auto bk = [&](cublasStatus_t s) {
        if (s != CUBLAS_STATUS_SUCCESS && ok) { ok = false; err = "mmproj: GEMM failed (" + std::to_string((int)s) + ")"; }
    };
    cublasSetStream(I.blas, st);
    ck(cudaEventRecord(I.ev_t0, st), "event");

    // small inputs: norm weights, rope tables, patches (pageable copies, ordered on st)
    {
        std::vector<float> small((size_t)(2 + 2 * c.block_count) * H);
        std::memcpy(&small[0], I.pre_ln.data(), (size_t)H * 4);
        std::memcpy(&small[(size_t)H], I.mm_norm.data(), (size_t)H * 4);
        for (int b = 0; b < c.block_count; ++b) {
            std::memcpy(&small[(size_t)(2 + 2 * b) * H], I.ln1[(size_t)b].data(), (size_t)H * 4);
            std::memcpy(&small[(size_t)(3 + 2 * b) * H], I.ln2[(size_t)b].data(), (size_t)H * 4);
        }
        std::vector<float> cs((size_t)N * hd), sn((size_t)N * hd);
        const int half = hd / 2, qtr = half / 2;
        for (int py = 0; py < nhp; ++py)
            for (int px = 0; px < nw; ++px) {
                float* cc = &cs[(size_t)(py * nw + px) * hd];
                float* ss = &sn[(size_t)(py * nw + px) * hd];
                for (int i = 0; i < qtr; ++i) {
                    const float th = py * (1.0f / std::pow(c.rope_freq_base, (4.0f * i) / (float)hd));
                    const float tw = px * (1.0f / std::pow(c.rope_freq_base, (4.0f * i + 2.0f) / (float)hd));
                    cc[2 * i] = cc[2 * i + 1] = std::cos(th);
                    ss[2 * i] = ss[2 * i + 1] = std::sin(th);
                    cc[half + 2 * i] = cc[half + 2 * i + 1] = std::cos(tw);
                    ss[half + 2 * i] = ss[half + 2 * i + 1] = std::sin(tw);
                }
            }
        // im2col: patches [N][3*ps*ps] in the weight's order (c, ky, kx); F32, in the k and v area (free until block 0)
        const int pe = 3 * ps * ps;
        std::vector<float> patches((size_t)N * pe);
        for (int py = 0; py < nhp; ++py)
            for (int px = 0; px < nw; ++px) {
                float* d = &patches[(size_t)(py * nw + px) * pe];
                for (int ch = 0; ch < 3; ++ch)
                    for (int ky = 0; ky < ps; ++ky)
                        std::memcpy(d + (ch * ps + ky) * ps, &img.chw[((size_t)ch * G.dst_h + py * ps + ky) * G.dst_w + px * ps], (size_t)ps * 4);
            }
        ck(cudaMemcpyAsync(F32(pl.small), small.data(), small.size() * 4, cudaMemcpyHostToDevice, st), "copy");
        ck(cudaMemcpyAsync(F32(pl.cs), cs.data(), cs.size() * 4, cudaMemcpyHostToDevice, st), "copy");
        ck(cudaMemcpyAsync(F32(pl.sn), sn.data(), sn.size() * 4, cudaMemcpyHostToDevice, st), "copy");
        ck(cudaMemcpyAsync(F32(pl.k), patches.data(), patches.size() * 4, cudaMemcpyHostToDevice, st), "copy");
        ck(cudaMemcpyAsync(F32(pl.pw), I.patch_w.data(), I.patch_w.size() * 4, cudaMemcpyHostToDevice, st), "copy");
        // patch embedding, F32: x[N][H] = patches[N][pe] * W[H][pe]^T
        const float one = 1.0f, zero = 0.0f;
        bk(cublasGemmEx(I.blas, CUBLAS_OP_T, CUBLAS_OP_N, H, N, pe, &one, F32(pl.pw), CUDA_R_32F, pe, F32(pl.k), CUDA_R_32F, pe, &zero,
                        F32(pl.x), CUDA_R_32F, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        // the host vectors above must outlive the copies
        ck(cudaStreamSynchronize(st), "sync");
    }
    k_rms<<<N, NT, 0, st>>>(F32(pl.x), F32(pl.small), F32(pl.x), nullptr, H, c.norm_eps);

    // the weight ring: weight i goes to slot i % 3; copied on I.copy once its slot's last user is done
    const size_t slot_bytes = (I.ring_slot + 4095) & ~(size_t)4095;
    std::vector<const Impl::W*> order;
    for (const auto& w : I.blk) order.push_back(&w);
    order.push_back(&I.merger);
    order.push_back(&I.mm1);
    order.push_back(&I.mm2);
    int issued = 0;
    std::vector<char> released(order.size(), 0);
    auto issue = [&](int i) {   // copy weight i into its slot (only once release(i - 3) is recorded on st)
        const int sl = i % 3;
        if (i >= 3) ck(cudaStreamWaitEvent(I.copy, I.ev_used[sl], 0), "wait");
        const Impl::W& w = *order[(size_t)i];
        const uint8_t* src = nullptr;
        if (I.pinned) {
            src = I.host + w.off;
        } else {   // read into staging buffer i % NSTAGE once its last copy is done
            const int j = i % Impl::NSTAGE;
            const auto tw = std::chrono::steady_clock::now();
            if (i >= Impl::NSTAGE) ck(cudaEventSynchronize(I.stage_ev[j]), "staging wait");
            const auto tr = std::chrono::steady_clock::now();
            if (ok && !I.read_stage(w, I.stage[j], src, err)) ok = false;
            I.wait_ms += std::chrono::duration<double, std::milli>(tr - tw).count();
            I.read_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
        }
        if (!ok) return;
        ck(cudaMemcpyAsync(at(pl.ring) + sl * slot_bytes, src, w.bytes, cudaMemcpyHostToDevice, I.copy), "copy");
        if (!I.pinned) ck(cudaEventRecord(I.stage_ev[i % Impl::NSTAGE], I.copy), "event");
        ck(cudaEventRecord(I.ev_copied[sl], I.copy), "event");
    };
    auto acquire = [&](int i) -> const uint16_t* {   // weight i ready for kernels on st
        while (issued < (int)order.size() && issued <= i + 2 && (issued < 3 || released[(size_t)issued - 3])) issue(issued++);
        if (issued <= i) { ok = false; err = "mmproj: weight ring order"; }
        ck(cudaStreamWaitEvent(st, I.ev_copied[i % 3], 0), "wait");
        return reinterpret_cast<const uint16_t*>(at(pl.ring) + (i % 3) * slot_bytes);
    };
    auto release = [&](int i) { ck(cudaEventRecord(I.ev_used[i % 3], st), "event"); released[(size_t)i] = 1; };
    const float one = 1.0f, zero = 0.0f;
    // out[rows][o] = a[rows][in] * W[o][in]^T, BF16 inputs; out BF16 or F32
    auto lin = [&](const uint16_t* W, const uint16_t* a, void* o, bool o_f32, int rows, int in, int outd) {
        bk(cublasGemmEx(I.blas, CUBLAS_OP_T, CUBLAS_OP_N, outd, rows, in, &one, W, CUDA_R_16BF, in, a, CUDA_R_16BF, in, &zero,
                        o, o_f32 ? CUDA_R_32F : CUDA_R_16BF, outd, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    };
    const size_t NH = (size_t)N * H;
    const float scale = 1.0f / std::sqrt((float)hd);
    for (int b = 0; b < c.block_count && ok; ++b) {
        const int w0 = b * 7;
        const float* ln1 = F32(pl.small) + (size_t)(2 + 2 * b) * H;
        const float* ln2 = F32(pl.small) + (size_t)(3 + 2 * b) * H;
        k_rms<<<N, NT, 0, st>>>(F32(pl.x), ln1, nullptr, B16(pl.hn), H, c.norm_eps);
        lin(acquire(w0 + 0), B16(pl.hn), B16(pl.q), false, N, H, H); release(w0 + 0);
        lin(acquire(w0 + 1), B16(pl.hn), B16(pl.k), false, N, H, H); release(w0 + 1);
        lin(acquire(w0 + 2), B16(pl.hn), B16(pl.v), false, N, H, H); release(w0 + 2);
        k_rope<<<N * nh, hd / 2, 0, st>>>(B16(pl.q), F32(pl.cs), F32(pl.sn), nh, hd);
        k_rope<<<N * nh, hd / 2, 0, st>>>(B16(pl.k), F32(pl.cs), F32(pl.sn), nh, hd);
        // attention, bidirectional, by tiles of R query rows; the output goes to hn (free after q, k, v)
        for (int h = 0; h < nh && ok; ++h)
            for (int r0 = 0; r0 < N && ok; r0 += pl.R) {
                const int R = std::min(pl.R, N - r0);
                bk(cublasGemmEx(I.blas, CUBLAS_OP_T, CUBLAS_OP_N, N, R, hd, &one, B16(pl.k) + (size_t)h * hd, CUDA_R_16BF, H,
                                B16(pl.q) + (size_t)r0 * H + (size_t)h * hd, CUDA_R_16BF, H, &zero, F32(pl.s), CUDA_R_32F, N,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                k_softmax<<<R, NT, 0, st>>>(F32(pl.s), B16(pl.pb), N, scale);
                bk(cublasGemmEx(I.blas, CUBLAS_OP_N, CUBLAS_OP_N, hd, R, N, &one, B16(pl.v) + (size_t)h * hd, CUDA_R_16BF, H,
                                B16(pl.pb), CUDA_R_16BF, N, &zero, B16(pl.hn) + (size_t)r0 * H + (size_t)h * hd, CUDA_R_16BF, H,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            }
        lin(acquire(w0 + 3), B16(pl.hn), B16(pl.q), false, N, H, H); release(w0 + 3);
        k_add<<<grid_for(NH), NT, 0, st>>>(F32(pl.x), B16(pl.q), NH);
        k_rms<<<N, NT, 0, st>>>(F32(pl.x), ln2, nullptr, B16(pl.hn), H, c.norm_eps);
        const uint16_t* wg = acquire(w0 + 4);
        const uint16_t* wu = acquire(w0 + 5);
        const uint16_t* wd = acquire(w0 + 6);
        for (int r0 = 0; r0 < N && ok; r0 += pl.C) {
            const int R = std::min(pl.C, N - r0);
            lin(wg, B16(pl.hn) + (size_t)r0 * H, B16(pl.g), false, R, H, F);
            lin(wu, B16(pl.hn) + (size_t)r0 * H, B16(pl.u), false, R, H, F);
            k_silu_mul<<<grid_for((size_t)R * F), NT, 0, st>>>(B16(pl.g), B16(pl.u), (size_t)R * F);
            lin(wd, B16(pl.g), B16(pl.q) + (size_t)r0 * H, false, R, F, H);
        }
        release(w0 + 4); release(w0 + 5); release(w0 + 6);
        k_add<<<grid_for(NH), NT, 0, st>>>(F32(pl.x), B16(pl.q), NH);
        ck(cudaGetLastError(), "kernel launch");
    }
    // merge 2x2 patches and project: x -> norm -> cat [M][4H] (in q..v) -> merger -> mm.1 -> GELU -> mm.2
    std::vector<uint16_t> p2;
    if (ok) {
        const int wi = c.block_count * 7;
        k_rms<<<N, NT, 0, st>>>(F32(pl.x), F32(pl.small) + H, F32(pl.x), nullptr, H, c.norm_eps);
        const size_t tot = (size_t)M * H;
        k_merge<<<grid_for(tot), NT, 0, st>>>(F32(pl.x), B16(pl.q), nw, mw, H, tot);   // 8MH bytes: fits q + k (4NH bytes)
        lin(acquire(wi), B16(pl.q), B16(pl.hn), false, M, 4 * H, H); release(wi);        // merged [M][H] BF16
        lin(acquire(wi + 1), B16(pl.hn), F32(pl.x), true, M, H, Pd); release(wi + 1);    // [M][P] F32 (x is free)
        k_gelu<<<grid_for((size_t)M * Pd), NT, 0, st>>>(F32(pl.x), B16(pl.q), (size_t)M * Pd);
        lin(acquire(wi + 2), B16(pl.q), B16(pl.hn), false, M, Pd, Pd); release(wi + 2); // [M][P] BF16
        ck(cudaGetLastError(), "kernel launch");
        p2.resize((size_t)M * Pd);
        ck(cudaMemcpyAsync(p2.data(), B16(pl.hn), p2.size() * 2, cudaMemcpyDeviceToHost, st), "copy");
        ck(cudaEventRecord(I.ev_t1, st), "event");
        ck(cudaStreamSynchronize(st), "sync");
        ck(cudaStreamSynchronize(I.copy), "sync");
    } else {
        cudaStreamSynchronize(st);
        cudaStreamSynchronize(I.copy);
    }
    if (!ok) return false;
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, I.ev_t0, I.ev_t1);
    I.last.gpu_ms = ms;
    // rows of merged patches, an [IMG_BREAK] row after each but the last
    const bool brk = !I.img_break.empty();
    out.resize((size_t)G.tokens * Pd);
    std::vector<uint16_t> brk_row((size_t)Pd);
    for (int d = 0; d < Pd && brk; ++d) brk_row[(size_t)d] = f2bf_host(I.img_break[(size_t)d]);
    size_t w = 0;
    double sum2 = 0.0;
    int nans = 0;
    for (int my = 0; my < mh; ++my) {
        std::memcpy(&out[w], &p2[(size_t)my * mw * Pd], (size_t)mw * Pd * 2);
        for (size_t i = 0; i < (size_t)mw * Pd; ++i) {
            uint32_t u = (uint32_t)out[w + i] << 16;
            float f;
            std::memcpy(&f, &u, 4);
            if (!std::isfinite(f)) ++nans; else sum2 += (double)f * f;
        }
        w += (size_t)mw * Pd;
        if (my + 1 < mh) {
            if (brk) std::memcpy(&out[w], brk_row.data(), (size_t)Pd * 2);
            else std::memset(&out[w], 0, (size_t)Pd * 2);
            w += (size_t)Pd;
        }
    }
    std::fprintf(stderr, "[mmproj] %dx%d -> %dx%d -> %d image tokens (rms=%.4f, nans=%d) | prep %.0f ms, GPU %.0f ms (%s, %.0f ms in reads, %.0f ms waiting for the GPU), scratch %zu MiB borrowed + %zu MiB allocated\n",
                 G.src_w, G.src_h, G.dst_w, G.dst_h, G.tokens, std::sqrt(sum2 / std::max<size_t>(1, (size_t)M * Pd)), nans,
                 img.prep_ms, (double)ms, I.pinned ? "pinned" : "file", I.read_ms, I.wait_ms, I.last.borrowed >> 20, I.last.allocated >> 20);
    if (nans) { err = "mmproj: the image encoding has non-finite values"; return false; }
    return true;
}

bool NcMmprojEncoder::encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const {
    NcImage img;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open image file: " + path; return false; }
    uint8_t buf[1 << 16];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) img.file.insert(img.file.end(), buf, buf + n);
    std::fclose(f);
    if (!inspect(img, err) || !prepare(img, err)) return false;
    cudaSetDevice(p_->dev);
    if (!encode(img, out_bf16, nullptr, 0, nullptr, err)) return false;
    out_tokens = img.geom.tokens;
    return true;
}

bool NcMmprojEncoder::encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const {
    NcImage img;
    if (!nc_decode_data_url(url, img.file, err) || !inspect(img, err) || !prepare(img, err)) return false;
    cudaSetDevice(p_->dev);
    if (!encode(img, out_bf16, nullptr, 0, nullptr, err)) return false;
    out_tokens = img.geom.tokens;
    return true;
}

}  // namespace strata::nemochonk
