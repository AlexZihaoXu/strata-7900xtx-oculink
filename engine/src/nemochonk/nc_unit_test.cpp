#include <array>
// engine/src/nemochonk/nc_unit_test.cpp - Mathematical unit tests for all NemoChonk primitives (CPU + CUDA).
#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_engine.hpp"
#include "nc_elastic.hpp"
#include "nc_requant.hpp"
#include "nc_kernels.cuh"
#include "nc_mmproj.hpp"
#include "nc_tekken.hpp"
#include "nc_http_server.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <set>
#include <unordered_map>
#include <vector>

using namespace strata::nemochonk;

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float x; std::memcpy(&x, &u, 4);
    return x;
}

static bool test_mxfp4_cpu_gpu_parity() {
    std::mt19937 rng(12345);
    const int L = 768, I = 4096;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
    const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(120 + (rng() % 10)); // 2^-7 .. 2^2
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(120 + (rng() % 10));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> h_x_f32(L);
    std::vector<uint16_t> h_x_bf16(L);
    for (int i = 0; i < L; ++i) {
        h_x_bf16[i] = f32_to_bf16(nd(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }

    // CPU AVX2 result
    CpuMxfp4Pool pool(4);
    CpuExpertTask task{h_w1p.data(), h_w1s.data(), h_w2p.data(), h_w2s.data(), h_x_f32.data(), 1.5f, 0};
    std::vector<float> cpu_out(L, 0.0f);
    pool.run_tasks(&task, 1, cpu_out.data(), 1, L, I, 16.0f);

    // GPU CUDA result
    __nv_bfloat16 *d_x, *d_inter;
    uint8_t *d_w1p, *d_w1s, *d_w2p, *d_w2s;
    const uint8_t **d_p1, **d_ps1, **d_p2, **d_ps2;
    int32_t* d_tok; float *d_wt, *d_out;
    cudaMalloc(&d_x, L * 2);
    cudaMalloc(&d_inter, I * 2);
    cudaMalloc(&d_w1p, w1p); cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_w2p, w2p); cudaMalloc(&d_w2s, w2s);
    cudaMalloc(&d_p1, 8); cudaMalloc(&d_ps1, 8); cudaMalloc(&d_p2, 8); cudaMalloc(&d_ps2, 8);
    cudaMalloc(&d_tok, 4); cudaMalloc(&d_wt, 4); cudaMalloc(&d_out, L * 4);

    cudaMemcpy(d_x, h_x_bf16.data(), L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
    const uint8_t* p1 = d_w1p; const uint8_t* ps1 = d_w1s;
    const uint8_t* p2 = d_w2p; const uint8_t* ps2 = d_w2s;
    int32_t tok0 = 0; float wt0 = 1.5f;
    cudaMemcpy(d_p1, &p1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps1, &ps1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_p2, &p2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps2, &ps2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, &tok0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wt, &wt0, 4, cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, L * 4);

    nc_mxfp4_experts_gpu_batched(d_x, d_p1, d_ps1, d_p2, d_ps2, d_tok, d_wt, d_inter, d_out, 1, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(L);
    cudaMemcpy(gpu_out.data(), d_out, L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (int i = 0; i < L; ++i) {
        double a = cpu_out[i], b = gpu_out[i];
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] MXFP4 CPU(AVX2) vs GPU(CUDA): cos=%.7f max_abs=%.6f\n", cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s); cudaFree(d_w2p); cudaFree(d_w2s);
    cudaFree(d_p1); cudaFree(d_ps1); cudaFree(d_p2); cudaFree(d_ps2);
    cudaFree(d_tok); cudaFree(d_wt); cudaFree(d_out);
    return cos_sim > 0.99999;
}

static bool test_gdp_recurrence_parity() {
    // Compare GPU k_gdp_recurrence_128x16 against exact FP32 CPU reference on T=5, H=24, dk=128, dv=64, hh=3
    const int T = 5, H = 24, dk = 128, dv = 64, hh = 3;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    auto rand_bf16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
        return v;
    };
    auto hq = rand_bf16((size_t)T * H * dk);
    auto hk = rand_bf16((size_t)T * H * hh * dk);
    auto hv = rand_bf16((size_t)T * H * hh * dv);
    auto hdec = rand_bf16((size_t)T * H);
    auto hbet = rand_bf16((size_t)T * H * hh);
    std::vector<float> hA(H), hdt(H);
    for (int h = 0; h < H; ++h) { hA[h] = -0.5f + 0.1f * h; hdt[h] = -1.0f + 0.05f * h; }

    // CPU exact reference
    std::vector<float> state((size_t)H * dv * dk, 0.0f);
    std::vector<float> ref_out((size_t)T * H * dv, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            float d_in = bf16_to_f32(hdec[t * H + h]) + hdt[h];
            float sp = d_in <= 20.0f ? std::log1p(std::exp(d_in)) : d_in;
            float decay = std::exp(-std::exp(hA[h]) * sp);
            float* S = state.data() + (size_t)h * dv * dk;
            for (int i = 0; i < dv * dk; ++i) S[i] *= decay;
            for (int u = 0; u < hh; ++u) {
                float k_hat[128], ksq = 0;
                for (int i = 0; i < dk; ++i) {
                    k_hat[i] = bf16_to_f32(hk[((t * H + h) * hh + u) * dk + i]);
                    ksq += k_hat[i] * k_hat[i];
                }
                float ki = 1.0f / std::sqrt(ksq + 1e-6f);
                for (int i = 0; i < dk; ++i) k_hat[i] *= ki;
                float beta = 1.0f / (1.0f + std::exp(-bf16_to_f32(hbet[(t * H + h) * hh + u])));
                for (int r = 0; r < dv; ++r) {
                    float kv_mem = 0;
                    for (int i = 0; i < dk; ++i) kv_mem += S[r * dk + i] * k_hat[i];
                    float v_val = bf16_to_f32(hv[((t * H + h) * hh + u) * dv + r]);
                    float delta = (v_val - kv_mem) * beta;
                    for (int i = 0; i < dk; ++i) S[r * dk + i] += delta * k_hat[i];
                }
            }
            float q_hat[128], qsq = 0;
            for (int i = 0; i < dk; ++i) {
                q_hat[i] = bf16_to_f32(hq[(t * H + h) * dk + i]);
                qsq += q_hat[i] * q_hat[i];
            }
            float qi = (1.0f / std::sqrt(qsq + 1e-6f)) / std::sqrt((float)dk);
            for (int i = 0; i < dk; ++i) q_hat[i] *= qi;
            for (int r = 0; r < dv; ++r) {
                float o = 0;
                for (int i = 0; i < dk; ++i) o += S[r * dk + i] * q_hat[i];
                ref_out[(t * H + h) * dv + r] = o;
            }
        }
    }

    __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *dout;
    float *dA, *ddt, *dssm;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
    cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2); cudaMalloc(&dout, ref_out.size() * 2);
    cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4); cudaMalloc(&dssm, state.size() * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemset(dssm, 0, state.size() * 4);

    nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout, T, H, dk, dv, hh, -1e30f, 0);
    cudaDeviceSynchronize();
    std::vector<uint16_t> gpu_bf16(ref_out.size());
    cudaMemcpy(gpu_bf16.data(), dout, ref_out.size() * 2, cudaMemcpyDeviceToHost);

    double max_diff = 0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        max_diff = std::max(max_diff, (double)std::abs(bf16_to_f32(gpu_bf16[i]) - bf16_to_f32(f32_to_bf16(ref_out[i]))));
    }
    std::printf("[PASS/CHECK] GDP Householder=3 recurrence GPU vs CPU ref: max_abs=%.6f\n", max_diff);

    cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet); cudaFree(dout);
    cudaFree(dA); cudaFree(ddt); cudaFree(dssm);
    return max_diff < 1e-2;
}

static bool test_dsa_radix_topk_and_mqa() {
    // Test DSA indexer top-K selection when seq_len (2500) > topk (2048)
    const int seq_len = 2500, topk = 2048, idx_h = 4, idx_d = 128;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hq(idx_h * idx_d), hw(idx_h), hk(seq_len * idx_d);
    for (auto& x : hq) x = f32_to_bf16(nd(rng));
    for (auto& x : hw) x = f32_to_bf16(std::abs(nd(rng)) + 0.1f);
    for (auto& x : hk) x = f32_to_bf16(nd(rng));

    // CPU exact scores & top-2048 set
    float w_scale = 1.0f / std::sqrt((float)(idx_h * idx_d));
    std::vector<std::pair<float, int>> sc(seq_len);
    for (int j = 0; j < seq_len; ++j) {
        float tot = 0;
        for (int h = 0; h < idx_h; ++h) {
            float dot = 0;
            for (int d = 0; d < idx_d; ++d) dot += bf16_to_f32(hq[h * idx_d + d]) * bf16_to_f32(hk[j * idx_d + d]);
            tot += (bf16_to_f32(hw[h]) * w_scale) * std::max(0.0f, dot);
        }
        sc[j] = {tot, j};
    }
    std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    float ref_min_topk = sc[topk - 1].first;

    __nv_bfloat16 *dq, *dw, *dk;
    float* dsc; int32_t* dtk;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, seq_len * 4); cudaMalloc(&dtk, topk * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtk, seq_len - 1, 1, idx_h, idx_d, topk, 0);
    cudaDeviceSynchronize();
    std::vector<int32_t> gpu_idx(topk);
    std::vector<float> gpu_sc(seq_len);
    cudaMemcpy(gpu_idx.data(), dtk, topk * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_sc.data(), dsc, seq_len * 4, cudaMemcpyDeviceToHost);

    int bad = 0;
    for (int i = 0; i < topk; ++i) {
        int id = gpu_idx[i];
        if (id < 0 || id >= seq_len || gpu_sc[id] + 1e-4f < ref_min_topk) bad++;
    }
    std::printf("[PASS/CHECK] DSA Lightning Indexer top-2048 over %d tokens: bad=%d\n", seq_len, bad);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtk);
    return bad == 0;
}


static bool test_fp8_block32_linear() {
    // Test native FP8-E4M3FN block-32 UE8M0 CUDA GEMV (M=1) and GEMM (M=8) against exact CPU reference!
    const int M = 8, N = 128, K = 256;
    std::mt19937 rng(4242);
    std::vector<uint8_t> h_fp8(N * K), h_e8m0(N * (K / 32));
    for (auto& b : h_fp8) {
        uint8_t u = (uint8_t)(rng() & 0xFF);
        if ((u & 0x7F) == 0x7F) u = 0x7E; // avoid E4M3FN NaN
        b = u;
    }
    for (auto& b : h_e8m0) b = (uint8_t)(122 + (rng() % 8));

    auto fp8_to_f32 = [](uint8_t b) -> float {
        uint32_t e = (b >> 3) & 0x0Fu, m = b & 0x07u;
        if (e == 0u) { float v = (float)m / 512.0f; return (b & 0x80u) ? -v : v; }
        uint32_t bits = ((uint32_t)(b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
        float f; std::memcpy(&f, &bits, 4); return f;
    };
    auto e8m0_f32 = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float f; std::memcpy(&f, &bits, 4); return f;
    };

    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> h_a(M * K);
    for (auto& x : h_a) x = f32_to_bf16(nd(rng));

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                float w = fp8_to_f32(h_fp8[n * K + k]) * e8m0_f32(h_e8m0[n * (K / 32) + (k / 32)]);
                acc += bf16_to_f32(h_a[m * K + k]) * w;
            }
            ref[m * N + n] = acc;
        }
    }

    cublasHandle_t handle; cublasCreate(&handle);
    __nv_bfloat16 *da, *ddeq; uint8_t *dw, *ds; float *dc;
    cudaMalloc(&da, M * K * 2); cudaMalloc(&ddeq, ((size_t)N * K + (size_t)M * (K + N)) * 4);
    cudaMalloc(&dw, N * K); cudaMalloc(&ds, N * (K / 32)); cudaMalloc(&dc, M * N * 4);
    cudaMemcpy(da, h_a.data(), M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, h_fp8.data(), N * K, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, h_e8m0.data(), N * (K / 32), cudaMemcpyHostToDevice);

    NcLinearWeight W{}; W.qtype = NcQuantType::FP8_B32; W.fp8 = dw; W.e8m0 = ds; W.N = N; W.K = K; W.is_fp8 = true;
    // M=1 GEMV path
    nc_linear_f32(handle, da, W, dc, 1, ddeq, 0);
    cudaDeviceSynchronize();
    std::vector<float> g1(N);
    cudaMemcpy(g1.data(), dc, N * 4, cudaMemcpyDeviceToHost);
    double max_d1 = 0, norm1 = 0;
    for (int n = 0; n < N; ++n) { max_d1 = std::max(max_d1, (double)std::abs(g1[n] - ref[n])); norm1 += ref[n]*ref[n]; }

    // M=6 GEMV path with scratch=nullptr (verifies --mtp-depth 5 never touches d_fp8_deq!)
    nc_linear_f32(handle, da, W, dc, 6, nullptr, 0);
    cudaDeviceSynchronize();
    std::vector<float> g6(6 * N);
    cudaMemcpy(g6.data(), dc, 6 * N * 4, cudaMemcpyDeviceToHost);
    double dot6 = 0, na6 = 0, nb6 = 0;
    for (int i = 0; i < 6 * N; ++i) { dot6 += g6[i]*ref[i]; na6 += g6[i]*g6[i]; nb6 += ref[i]*ref[i]; }
    double cos6 = dot6 / (std::sqrt(na6 * nb6) + 1e-12);

    // M=8 GEMM dequant+cuBLAS path (both FP32 and BF16 output)
    const size_t deq_elems = ((size_t)N * K + (size_t)M * (K + N)) * 2u;
    nc_linear_f32(handle, da, W, dc, M, ddeq, 0, nullptr, nullptr, deq_elems);
    __nv_bfloat16* dc_bf16 = nullptr;
    cudaMalloc(&dc_bf16, M * N * 2);
    nc_linear(handle, da, W, dc_bf16, M, ddeq, 0, nullptr, nullptr, deq_elems);
    cudaDeviceSynchronize();
    std::vector<float> g8(M * N);
    std::vector<uint16_t> g8b(M * N);
    cudaMemcpy(g8.data(), dc, M * N * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g8b.data(), dc_bf16, M * N * 2, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0, dotb = 0, nab = 0;
    for (int i = 0; i < M * N; ++i) {
        dot += g8[i]*ref[i]; na += g8[i]*g8[i]; nb += ref[i]*ref[i];
        float bv = bf16_to_f32(g8b[i]);
        dotb += bv*ref[i]; nab += bv*bv;
    }
    double cos8 = dot / (std::sqrt(na * nb) + 1e-12);
    double cos8b = dotb / (std::sqrt(nab * nb) + 1e-12);

    std::printf("[PASS/CHECK] FP8-E4M3 block-32 CUDA GEMV(M=1) rel=%.2e | GEMV(M=6,null-scratch) cos=%.7f | GEMM(M=8) f32=%.7f bf16=%.7f\n",
                max_d1 / (std::sqrt(norm1) + 1e-12), cos6, cos8, cos8b);
    cudaFree(da); cudaFree(ddeq); cudaFree(dw); cudaFree(ds); cudaFree(dc); cudaFree(dc_bf16);
    cublasDestroy(handle);
    return (max_d1 / (std::sqrt(norm1) + 1e-12) < 1e-4) && (cos6 > 0.99999) && (cos8 > 0.99999) && (cos8b > 0.9999);
}

static bool test_grouped_cpu_mxfp4() {
    // Verify grouped 5-token AVX2 MXFP4 matches 5 independent single-token calls bit-for-bit!
    std::mt19937 rng(31415);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 6));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 6));
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat(T * L);
    for (auto& x : lat) x = nd(rng);

    CpuMxfp4Pool pool(4);
    std::vector<float> out_single(T * L, 0.0f), out_grp(T * L, 0.0f);
    std::vector<CpuExpertTask> tasks(T);
    CpuExpertGroup grp;
    grp.fmt = ExpertFmt::MXFP4;
    grp.w1_packed = w1p.data(); grp.w1_scale = w1s.data();
    grp.w2_packed = w2p.data(); grp.w2_scale = w2s.data();
    grp.count = T;
    for (int t = 0; t < T; ++t) {
        float w = 0.2f * (t + 1);
        tasks[t] = {w1p.data(), w1s.data(), w2p.data(), w2s.data(), lat.data() + t * L, w, t};
        grp.token_idx[t] = t;
        grp.weight[t] = w;
    }
    pool.run_tasks(tasks.data(), T, out_single.data(), T, L, I, 16.0f);
    pool.run_groups(&grp, 1, lat.data(), out_grp.data(), T, L, I, 16.0f);

    double max_d = 0, nrm = 0;
    for (int i = 0; i < T * L; ++i) { max_d = std::max(max_d, (double)std::abs(out_single[i] - out_grp[i])); nrm += out_single[i]*out_single[i]; }
    double rel = max_d / (std::sqrt(nrm) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok AVX2 MXFP4 vs single-tok: rel=%.2e max_abs=%.6f\n", rel, max_d);
    return rel < 1e-5;
}

static bool test_grouped_gpu_vs_cpu_mxfp4() {
    // Verify 0B-SMEM uint4 grouped GPU MXFP4 (w1 8-lane + w2 32-lane) matches AVX2 CPU ref across 5 tokens!
    std::mt19937 rng(27182);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 5));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 5));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat_f32(T * L);
    std::vector<__nv_bfloat16> lat_bf16(T * L);
    for (int i = 0; i < T * L; ++i) {
        lat_bf16[i] = __float2bfloat16(nd(rng));
        lat_f32[i] = __bfloat162float(lat_bf16[i]);
    }

    std::vector<int32_t> tok_ids = {0, 1, 2, 3, 4};
    std::vector<float> wts = {0.35f, 0.50f, 0.65f, 0.80f, 0.95f};

    CpuMxfp4Pool pool(4);
    CpuExpertGroup cg;
    cg.fmt = ExpertFmt::MXFP4;
    cg.w1_packed = w1p.data(); cg.w1_scale = w1s.data();
    cg.w2_packed = w2p.data(); cg.w2_scale = w2s.data();
    cg.count = T;
    for (int t = 0; t < T; ++t) { cg.token_idx[t] = tok_ids[t]; cg.weight[t] = wts[t]; }
    std::vector<float> cpu_out(T * L, 0.0f);
    pool.run_groups(&cg, 1, lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *dlat, *dinter;
    int32_t *dtoks;
    float *dwts, *daccum;
    GpuExpertGroup *dgrp;
    cudaMalloc(&dw1p, w1p.size()); cudaMalloc(&dw1s, w1s.size());
    cudaMalloc(&dw2p, w2p.size()); cudaMalloc(&dw2s, w2s.size());
    cudaMalloc(&dlat, T * L * 2); cudaMalloc(&dinter, T * I * 2);
    cudaMalloc(&dtoks, T * 4); cudaMalloc(&dwts, T * 4); cudaMalloc(&daccum, T * L * 4);
    cudaMalloc(&dgrp, sizeof(GpuExpertGroup));
    cudaMemcpy(dw1p, w1p.data(), w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, w1s.data(), w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, w2p.data(), w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, w2s.data(), w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dlat, lat_bf16.data(), T * L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dtoks, tok_ids.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwts, wts.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemset(daccum, 0, T * L * 4);
    GpuExpertGroup hgrp{dw1p, dw1s, dw2p, dw2s, 0, T};
    cudaMemcpy(dgrp, &hgrp, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_experts_gpu_grouped(dlat, dgrp, 1, dtoks, dwts, dinter, daccum, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(T * L);
    cudaMemcpy(gpu_out.data(), daccum, T * L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_d = 0;
    for (int i = 0; i < T * L; ++i) {
        dot += (double)cpu_out[i] * gpu_out[i];
        na  += (double)cpu_out[i] * cpu_out[i];
        nb  += (double)gpu_out[i] * gpu_out[i];
        max_d = std::max(max_d, (double)std::abs(cpu_out[i] - gpu_out[i]));
    }
    double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok GPU(0B-smem uint4) vs CPU MXFP4: cos=%.7f max_abs=%.6f\n", cos_v, max_d);
    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(dlat); cudaFree(dinter); cudaFree(dtoks); cudaFree(dwts); cudaFree(daccum); cudaFree(dgrp);
    return cos_v > 0.999999;
}

static bool test_sk_gpu_vs_cpu_parity() {
    // Verify native CUDA fwht64 + Q8_1_G64 + STRATA_DP4A S4_K/S3_K/S2_K against Strata CPU sk_codecs.cpp!
    std::mt19937 rng(7777);
    const int N = 128, K = 1536; // Flash-422B exact latent_dim=1536 (6 superblocks of 256)
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x(K);
    for (auto& v : x) v = nd(rng);

    std::vector<float> rot(K);
    std::vector<strata::quant::sk::BlockQ8_1_G64> xq_cpu(K / 64);
    strata::quant::sk::fwht64_f32(x.data(), rot.data(), K);
    strata::quant::sk::quantize_q8_1_g64(rot.data(), xq_cpu.data(), K);

    float *dx, *dout;
    NcBlockQ8_1_G64* dxq;
    cudaMalloc(&dx, K * 4);
    cudaMalloc(&dxq, (K / 64) * sizeof(NcBlockQ8_1_G64));
    cudaMalloc(&dout, N * 4);
    cudaMemcpy(dx, x.data(), K * 4, cudaMemcpyHostToDevice);
    nc_fwht64_quant_q8_1_gpu(dx, dxq, 1, K, 0);

    bool all_ok = true;
    const int bits_list[3] = {4, 3, 2};
    const strata::quant::sk::SkCode codes[3] = {
        strata::quant::sk::SkCode::S4_K, strata::quant::sk::SkCode::S3_K, strata::quant::sk::SkCode::S2_K
    };
    for (int ci = 0; ci < 3; ++ci) {
        size_t sb = strata::quant::sk::superblock_bytes(codes[ci]);
        std::vector<uint8_t> w((size_t)N * (K / 256) * sb);
        for (int r = 0; r < N; ++r) {
            for (int s = 0; s < K / 256; ++s) {
                uint8_t* blk = w.data() + ((size_t)r * (K / 256) + s) * sb;
                __half dh = __float2half(0.15f + 0.02f * (rng() % 10));
                std::memcpy(blk, &dh, 2);
                for (int g = 0; g < 4; ++g) blk[2 + g] = (uint8_t)(40 + (rng() % 200));
                for (size_t j = 6; j < sb; ++j) blk[j] = (uint8_t)(rng() & 0xFF);
            }
        }
        std::vector<float> ref(N);
        for (int r = 0; r < N; ++r) {
            ref[r] = strata::quant::sk::dot_sk_q8_1_row(w.data() + (size_t)r * (K / 256) * sb, codes[ci], xq_cpu.data(), K);
        }
        uint8_t* dw;
        cudaMalloc(&dw, w.size());
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        nc_sk_gemv_gpu(dw, bits_list[ci], dxq, dout, N, K, 0);
        cudaDeviceSynchronize();
        std::vector<float> got(N);
        cudaMemcpy(got.data(), dout, N * 4, cudaMemcpyDeviceToHost);
        cudaFree(dw);

        double dot = 0, na = 0, nb = 0, md = 0;
        for (int r = 0; r < N; ++r) {
            dot += (double)ref[r] * got[r];
            na += (double)ref[r] * ref[r];
            nb += (double)got[r] * got[r];
            md = std::max(md, (double)std::abs(ref[r] - got[r]));
        }
        double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
        std::printf("[PASS/CHECK] CUDA S%d_K (fwht64+DP4A) vs CPU sk_codecs: cos=%.7f max_abs=%.6f\n", bits_list[ci], cos_v, md);
        if (cos_v < 0.99999) all_ok = false;
    }
    cudaFree(dx); cudaFree(dxq); cudaFree(dout);
    return all_ok;
}

static bool test_parallel_moe_router() {
    // Verify 256-thread parallel k_moe_router_topk_par matches CPU ref bit-for-bit in score AND logit bias spaces!
    std::mt19937 rng(999);
    const int T = 4, E = 512, K = 10;
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> logits(T * E), bias(E);
    for (auto& v : logits) v = nd(rng);
    for (auto& v : bias) v = 0.05f * nd(rng);
    // Inject an exact tie to verify smaller-index deterministic tie-breaking!
    logits[10] = logits[400] = 3.0f;
    bias[10] = bias[400] = 0.0f;

    float *dl, *db, *dw;
    int32_t *di;
    cudaMalloc(&dl, T * E * 4); cudaMalloc(&db, E * 4);
    cudaMalloc(&di, T * K * 4); cudaMalloc(&dw, T * K * 4);
    cudaMemcpy(dl, logits.data(), T * E * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, bias.data(), E * 4, cudaMemcpyHostToDevice);

    bool ok = true;
    for (int mode = 0; mode < 2; ++mode) {
        bool score_space = (mode == 0);
        nc_moe_router_topk(dl, db, di, dw, T, E, K, 3.16f, score_space, 0);
        cudaDeviceSynchronize();
        std::vector<int32_t> gids(T * K);
        std::vector<float> gwts(T * K);
        cudaMemcpy(gids.data(), di, T * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gwts.data(), dw, T * K * 4, cudaMemcpyDeviceToHost);

        int mismatches = 0;
        double max_wd = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<float, int>> keys(E);
            std::vector<float> sc(E);
            for (int e = 0; e < E; ++e) {
                float lg = logits[t * E + e];
                sc[e] = 1.0f / (1.0f + std::exp(-lg));
                keys[e] = {score_space ? (sc[e] + bias[e]) : (lg + bias[e]), -e};
            }
            std::sort(keys.begin(), keys.end(), std::greater<>());
            float sw = 0;
            for (int k = 0; k < K; ++k) sw += sc[-keys[k].second];
            for (int k = 0; k < K; ++k) {
                int re = -keys[k].second;
                float rw = sc[re] * (3.16f / sw);
                if (gids[t * K + k] != re) mismatches++;
                max_wd = std::max(max_wd, (double)std::abs(gwts[t * K + k] - rw));
            }
        }
        std::printf("[PASS/CHECK] Parallel MoE router (%s bias): id_mismatch=%d max_w_diff=%.2e\n",
                    score_space ? "score" : "logit", mismatches, max_wd);
        if (mismatches > 0 || max_wd > 1e-5) ok = false;
    }
    cudaFree(dl); cudaFree(db); cudaFree(di); cudaFree(dw);
    return ok;
}

// Helper: fill deterministic valid blocks for any K-quant format (valid non-NaN/Inf FP16 scales!)
static uint16_t ut_f32_to_f16(float x) {
    uint32_t u = 0; std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static void fill_valid_kquant(NcQuantType qt, uint8_t* dst, int rows, int K, std::mt19937& rng) {
    const size_t rb = nc_qtype_row_bytes(qt, K);
    std::uniform_int_distribution<int> bd(0, 255);
    std::uniform_real_distribution<float> sd(0.01f, 0.15f);
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = dst + (size_t)r * rb;
        for (size_t i = 0; i < rb; ++i) row[i] = (uint8_t)bd(rng);
        if (qt == NcQuantType::Q4_K || qt == NcQuantType::Q5_K) {
            const size_t sb_b = (qt == NcQuantType::Q4_K) ? 144u : 176u;
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * sb_b;
                uint16_t d = ut_f32_to_f16(sd(rng)), dm = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &dm, 2);
            }
        } else if (qt == NcQuantType::Q6_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 210u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 208, &d, 2);
            }
        } else if (qt == NcQuantType::Q3_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 110u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 108, &d, 2);
            }
        } else if (qt == NcQuantType::Q8_0) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * 34u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::Q4_0 || qt == NcQuantType::Q5_0) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::Q4_1 || qt == NcQuantType::Q5_1) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t m = ut_f32_to_f16(sd(rng) * 0.25f);
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &m, 2);
            }
        } else if (qt == NcQuantType::Q2_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 84u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t dm = ut_f32_to_f16(sd(rng) * 0.25f);
                std::memcpy(p + 80, &d, 2);
                std::memcpy(p + 82, &dm, 2);
            }
        }
    }
}

static bool test_kquant_cuda_and_cpu_parity() {
    std::mt19937 rng(202607);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);

    const NcQuantType qts[10] = {
        NcQuantType::Q4_K, NcQuantType::Q6_K, NcQuantType::Q5_K, NcQuantType::Q3_K, NcQuantType::Q8_0,
        NcQuantType::Q4_0, NcQuantType::Q4_1, NcQuantType::Q5_0, NcQuantType::Q5_1,
        NcQuantType::Q2_K
    };
    const int N = 128, K = 768;
    const int M_list[4] = {1, 4, 6, 16};
    bool ok = true;

    for (NcQuantType qt : qts) {
        const size_t rb = nc_qtype_row_bytes(qt, K);
        std::vector<uint8_t> h_w((size_t)N * rb);
        fill_valid_kquant(qt, h_w.data(), N, K, rng);

        // Reference FP32 weights
        std::vector<float> w_f32((size_t)N * K);
        for (int n = 0; n < N; ++n) {
            nc_dq::dequant_row_f32(qt, h_w.data() + (size_t)n * rb, w_f32.data() + (size_t)n * K, K);
        }

        uint8_t *d_w = nullptr, *d_act = nullptr;
        __nv_bfloat16 *d_a = nullptr, *d_c_bf16 = nullptr, *d_deq = nullptr;
        float *d_c_f32 = nullptr;
        cudaMalloc(&d_w, h_w.size());
        cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&d_a, 16 * K * 2);
        cudaMalloc(&d_c_bf16, 16 * N * 2);
        cudaMalloc(&d_c_f32, 16 * N * 4);
        cudaMalloc(&d_deq, ((size_t)N * K + 16 * (K + N)) * 4);
        cudaMalloc(&d_act, 6 * nc_act_img_col_bytes(K));

        NcLinearWeight lw;
        lw.qtype = qt; lw.raw = d_w; lw.N = N; lw.K = K;

        double min_cos = 1.0;
        for (int M : M_list) {
            if (M > 6 && qt != NcQuantType::Q4_K && qt != NcQuantType::Q6_K &&
                qt != NcQuantType::Q5_K && qt != NcQuantType::Q3_K && qt != NcQuantType::Q8_0) continue;
            std::vector<uint16_t> h_a((size_t)M * K);
            std::vector<float> a_f32((size_t)M * K);
            for (int i = 0; i < M * K; ++i) {
                h_a[i] = f32_to_bf16(dist(rng));
                a_f32[i] = bf16_to_f32(h_a[i]);
            }
            cudaMemcpy(d_a, h_a.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);

            // FP32 reference C = A @ W^T
            std::vector<float> ref((size_t)M * N, 0.0f);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) acc += (double)a_f32[m * K + k] * (double)w_f32[n * K + k];
                    ref[m * N + n] = (float)acc;
                }
            }

            nc_linear(cublas, d_a, lw, d_c_bf16, M, d_deq, nullptr, nullptr, d_act);
            nc_linear_f32(cublas, d_a, lw, d_c_f32, M, d_deq, nullptr, nullptr, d_act);
            cudaDeviceSynchronize();

            std::vector<uint16_t> g_bf16((size_t)M * N);
            std::vector<float> g_f32((size_t)M * N);
            cudaMemcpy(g_bf16.data(), d_c_bf16, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(g_f32.data(), d_c_f32, (size_t)M * N * 4, cudaMemcpyDeviceToHost);

            double dot1 = 0, na1 = 0, nb1 = 0, dot2 = 0, nb2 = 0;
            for (int i = 0; i < M * N; ++i) {
                double r = ref[i], b = bf16_to_f32(g_bf16[i]), f = g_f32[i];
                dot1 += r * b; na1 += r * r; nb1 += b * b;
                dot2 += r * f; nb2 += f * f;
            }
            double c1 = dot1 / (std::sqrt(na1 * nb1) + 1e-12);
            double c2 = dot2 / (std::sqrt(na1 * nb2) + 1e-12);
            min_cos = std::min(min_cos, std::min(c1, c2));
        }

        // Also test Batched (T=1), Shared-Memory 8-Warp Grouped (T=5), and CPU AVX2 MoE on (qt, qt)!
        const int L = 768, I = 1024, T = 5;
        const size_t w1b = (size_t)I * nc_qtype_row_bytes(qt, L);
        const size_t w2b = (size_t)L * nc_qtype_row_bytes(qt, I);
        std::vector<uint8_t> hw1(w1b), hw2(w2b);
        fill_valid_kquant(qt, hw1.data(), I, L, rng);
        fill_valid_kquant(qt, hw2.data(), L, I, rng);

        std::vector<uint16_t> h_lat_bf16((size_t)T * L);
        std::vector<float> h_lat_f32((size_t)T * L), cpu_out((size_t)T * L, 0.0f);
        for (int i = 0; i < T * L; ++i) {
            h_lat_bf16[i] = f32_to_bf16(dist(rng) * 0.5f);
            h_lat_f32[i] = bf16_to_f32(h_lat_bf16[i]);
        }

        CpuExpertGroup cg;
        cg.fmt = ExpertFmt::KQUANT; cg.w1_qtype = qt; cg.w2_qtype = qt;
        cg.w1_packed = hw1.data(); cg.w2_packed = hw2.data();
        cg.count = T;
        for (int t = 0; t < T; ++t) { cg.token_idx[t] = t; cg.weight[t] = 0.7f + 0.1f * t; }
        CpuMxfp4Pool pool(4);
        pool.run_groups(&cg, 1, h_lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

        uint8_t *dw1 = nullptr, *dw2 = nullptr, *d_lat_q8 = nullptr, *d_glat_q8 = nullptr, *d_inter_q8 = nullptr;
        __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
        float *d_acc = nullptr, *d_wt = nullptr;
        int32_t *d_tok = nullptr;
        GpuExpertGroup *d_grp = nullptr;
        const uint8_t **d_p1 = nullptr, **d_p2 = nullptr;
        cudaMalloc(&dw1, w1b); cudaMalloc(&dw2, w2b);
        cudaMemcpy(dw1, hw1.data(), w1b, cudaMemcpyHostToDevice);
        cudaMemcpy(dw2, hw2.data(), w2b, cudaMemcpyHostToDevice);
        cudaMalloc(&d_lat, (size_t)T * L * 2);
        cudaMemcpy(d_lat, h_lat_bf16.data(), (size_t)T * L * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_inter, (size_t)T * I * 2);
        cudaMalloc(&d_acc, (size_t)T * L * 4);
        cudaMalloc(&d_lat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_glat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_inter_q8, (size_t)T * nc_act_img_col_bytes(I));
        cudaMalloc(&d_tok, (size_t)T * 4);
        cudaMalloc(&d_wt, (size_t)T * 4);
        cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
        cudaMalloc(&d_p1, sizeof(void*)); cudaMalloc(&d_p2, sizeof(void*));

        // 1) Shared-memory 8-warp grouped MoE (T=5)
        cudaMemset(d_acc, 0, (size_t)T * L * 4);
        GpuExpertGroup hgrp{dw1, nullptr, dw2, nullptr, 0, T};
        cudaMemcpy(d_grp, &hgrp, sizeof(hgrp), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tok, cg.token_idx, (size_t)T * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wt, cg.weight, (size_t)T * 4, cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_grouped(qt, qt, d_lat, T, d_grp, 1, T, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_glat_q8, d_inter_q8, d_acc, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_grp((size_t)T * L);
        cudaMemcpy(gpu_grp.data(), d_acc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);

        // 2) Batched MoE (T=1, tok 0)
        cudaMemset(d_acc, 0, (size_t)L * 4);
        const uint8_t* p1v = dw1; const uint8_t* p2v = dw2;
        cudaMemcpy(d_p1, &p1v, sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(d_p2, &p2v, sizeof(void*), cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_batched(qt, qt, d_lat, 1, d_p1, d_p2, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_inter_q8, d_acc, 1, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_bat(L);
        cudaMemcpy(gpu_bat.data(), d_acc, (size_t)L * 4, cudaMemcpyDeviceToHost);

        double dg = 0, na = 0, nb = 0, db = 0, na0 = 0, nb0 = 0;
        for (int i = 0; i < T * L; ++i) {
            dg += (double)cpu_out[i] * (double)gpu_grp[i];
            na += (double)cpu_out[i] * (double)cpu_out[i];
            nb += (double)gpu_grp[i] * (double)gpu_grp[i];
        }
        for (int i = 0; i < L; ++i) {
            db += (double)cpu_out[i] * (double)gpu_bat[i];
            na0 += (double)cpu_out[i] * (double)cpu_out[i];
            nb0 += (double)gpu_bat[i] * (double)gpu_bat[i];
        }
        double cos_grp = dg / (std::sqrt(na * nb) + 1e-12);
        double cos_bat = db / (std::sqrt(na0 * nb0) + 1e-12);
        std::printf("[PASS/CHECK] K-Quant %-4s CUDA(M=1/4/6/16) min_cos=%.7f | MoE batched=%.7f smem_grp5=%.7f\n",
                    nc_qtype_name(qt), min_cos, cos_bat, cos_grp);
        if (min_cos < 0.999 || cos_bat < 0.999 || cos_grp < 0.999) ok = false;

        cudaFree(d_w); cudaFree(d_a); cudaFree(d_c_bf16); cudaFree(d_c_f32); cudaFree(d_deq); cudaFree(d_act);
        cudaFree(dw1); cudaFree(dw2); cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc);
        cudaFree(d_lat_q8); cudaFree(d_glat_q8); cudaFree(d_inter_q8); cudaFree(d_tok); cudaFree(d_wt);
        cudaFree(d_grp); cudaFree(d_p1); cudaFree(d_p2);
    }
    cublasDestroy(cublas);
    return ok;
}

static bool test_fused_q8_epilogues() {
    std::mt19937 rng(7771);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int H = 3072, R = 3;
    const size_t q8_bytes = nc_act_img_col_bytes(H);

    std::vector<float> h_streams(R * H), h_rp = {0.4f, 0.35f, 0.25f}, h_f32(H);
    std::vector<uint16_t> h_nw(H), h_nb(H), h_bf(H);
    for (int i = 0; i < R * H; ++i) h_streams[i] = dist(rng);
    for (int i = 0; i < H; ++i) {
        h_f32[i] = dist(rng);
        h_nw[i]  = f32_to_bf16(0.5f + 0.5f * std::abs(dist(rng)));
        h_nb[i]  = f32_to_bf16(0.1f * dist(rng));
        h_bf[i]  = f32_to_bf16(dist(rng));
    }

    float *d_streams = nullptr, *d_rp = nullptr, *d_f32 = nullptr;
    __nv_bfloat16 *d_nw = nullptr, *d_nb = nullptr, *d_in = nullptr, *d_out = nullptr;
    uint8_t *d_q8_fused = nullptr, *d_q8_ref = nullptr;
    cudaMalloc(&d_streams, R * H * 4); cudaMalloc(&d_rp, R * 4); cudaMalloc(&d_f32, H * 4);
    cudaMalloc(&d_nw, H * 2); cudaMalloc(&d_nb, H * 2); cudaMalloc(&d_in, H * 2); cudaMalloc(&d_out, H * 2);
    cudaMalloc(&d_q8_fused, q8_bytes); cudaMalloc(&d_q8_ref, q8_bytes);
    cudaMemcpy(d_streams, h_streams.data(), R * H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rp, h_rp.data(), R * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_f32, h_f32.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nw, h_nw.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nb, h_nb.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_in, h_bf.data(), H * 2, cudaMemcpyHostToDevice);

    auto compare = [&](const char* label) -> bool {
        cudaDeviceSynchronize();
        std::vector<uint8_t> a(q8_bytes), b(q8_bytes);
        cudaMemcpy(a.data(), d_q8_fused, q8_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), d_q8_ref, q8_bytes, cudaMemcpyDeviceToHost);
        int bad = 0;
        for (size_t i = 0; i < q8_bytes; ++i) if (a[i] != b[i]) bad++;
        if (bad > 0) std::printf("[FAIL] Fused Q8_1 %s: byte_diff=%d\n", label, bad);
        return bad == 0;
    };

    bool ok = true;
    nc_wide_read_rmsnorm(d_streams, d_rp, d_nw, d_out, 1, H, R, 1e-5f, nullptr, true, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("wide_read_rmsnorm");

    nc_layernorm_bf16(d_in, d_nw, d_nb, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("layernorm_bf16");

    nc_rmsnorm_f32_to_bf16(d_f32, d_nw, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("rmsnorm_f32_to_bf16");

    cudaMemcpy(d_out, h_bf.data(), H * 2, cudaMemcpyHostToDevice);
    nc_clamped_relu2_inplace(d_out, H, 16.0f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("clamped_relu2");

    nc_bf16_to_f32(d_in, d_f32, H, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_in, d_q8_ref, 1, H, nullptr);
    ok &= compare("bf16_to_f32");

    // Multi-token T=3 fused Q8_1 parity (MTP verify batching)
    {
        const int Tm = 3;
        std::vector<float> h_st3((size_t)Tm * R * H), h_f3((size_t)Tm * H);
        std::vector<uint16_t> h_bf3((size_t)Tm * H);
        for (auto& x : h_st3) x = dist(rng);
        for (auto& x : h_bf3) x = f32_to_bf16(dist(rng));
        float *dst3 = nullptr, *df3 = nullptr;
        __nv_bfloat16 *din3 = nullptr, *dout3 = nullptr;
        uint8_t *dqf3 = nullptr, *dqr3 = nullptr;
        cudaMalloc(&dst3, h_st3.size() * 4); cudaMalloc(&df3, h_f3.size() * 4);
        cudaMalloc(&din3, h_bf3.size() * 2); cudaMalloc(&dout3, h_bf3.size() * 2);
        cudaMalloc(&dqf3, Tm * q8_bytes);    cudaMalloc(&dqr3, Tm * q8_bytes);
        cudaMemcpy(dst3, h_st3.data(), h_st3.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(din3, h_bf3.data(), h_bf3.size() * 2, cudaMemcpyHostToDevice);
        auto cmp3 = [&](const char* label) -> bool {
            cudaDeviceSynchronize();
            std::vector<uint8_t> a(Tm * q8_bytes), b(Tm * q8_bytes);
            cudaMemcpy(a.data(), dqf3, Tm * q8_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), dqr3, Tm * q8_bytes, cudaMemcpyDeviceToHost);
            int bad = 0;
            for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) bad++;
            if (bad > 0) std::printf("[FAIL] Fused Q8_1 %s (T=3): byte_diff=%d\n", label, bad);
            return bad == 0;
        };
        nc_wide_read_rmsnorm(dst3, d_rp, d_nw, dout3, Tm, H, R, 1e-5f, nullptr, true, dqf3);
        nc_quant_bf16_to_act_img(dout3, dqr3, Tm, H, nullptr);
        ok &= cmp3("wide_read_rmsnorm_T3");
        nc_bf16_to_f32(din3, df3, (int64_t)Tm * H, nullptr, dqf3, H);
        nc_quant_bf16_to_act_img(din3, dqr3, Tm, H, nullptr);
        ok &= cmp3("bf16_to_f32_T3");
        cudaFree(dst3); cudaFree(df3); cudaFree(din3); cudaFree(dout3); cudaFree(dqf3); cudaFree(dqr3);
    }

    std::printf("[PASS/CHECK] Fused Q8_1 epilogues (7 kernels vs standalone): %s\n", ok ? "0 byte diff" : "MISMATCH");
    cudaFree(d_streams); cudaFree(d_rp); cudaFree(d_f32);
    cudaFree(d_nw); cudaFree(d_nb); cudaFree(d_in); cudaFree(d_out);
    cudaFree(d_q8_fused); cudaFree(d_q8_ref);
    return ok;
}

static bool test_mqa16_and_256k_dsa_topk() {
    std::mt19937 rng(99123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    bool ok = true;

    // 1) Shared-KV 16-warp MQA FlashAttention (n_splits=1 @ kv=64 AND n_splits=32 @ kv=1024 + fused Q8_1!)
    const int n_heads = 16, D = 256;
    for (int kv_len : {64, 1024}) {
        std::vector<uint16_t> hq(n_heads * D), hk(kv_len * D), hv(kv_len * D);
        for (auto& x : hq) x = f32_to_bf16(dist(rng));
        for (auto& x : hk) x = f32_to_bf16(dist(rng));
        for (auto& x : hv) x = f32_to_bf16(dist(rng));

        std::vector<float> ref(n_heads * D, 0.0f);
        const float sc = 1.0f / std::sqrt((float)D);
        for (int h = 0; h < n_heads; ++h) {
            std::vector<float> scores(kv_len);
            float mx = -1e30f;
            for (int j = 0; j < kv_len; ++j) {
                double s = 0;
                for (int d = 0; d < D; ++d) s += (double)bf16_to_f32(hq[h * D + d]) * (double)bf16_to_f32(hk[j * D + d]);
                scores[j] = (float)s * sc;
                mx = std::max(mx, scores[j]);
            }
            double lsum = 0;
            for (int j = 0; j < kv_len; ++j) { scores[j] = std::exp(scores[j] - mx); lsum += scores[j]; }
            for (int d = 0; d < D; ++d) {
                double acc = 0;
                for (int j = 0; j < kv_len; ++j) acc += (double)scores[j] * (double)bf16_to_f32(hv[j * D + d]);
                ref[h * D + d] = (float)(acc / lsum);
            }
        }

        __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
        float *dso = nullptr, *dsml = nullptr;
        uint8_t *dq8_f = nullptr, *dq8_r = nullptr;
        const size_t q8b = nc_act_img_col_bytes(n_heads * D);
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&dv, hv.size() * 2); cudaMalloc(&dout, hq.size() * 2);
        cudaMalloc(&dso, 64 * n_heads * D * 4); cudaMalloc(&dsml, 64 * n_heads * 2 * 4);
        cudaMalloc(&dq8_f, q8b); cudaMalloc(&dq8_r, q8b);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);

        nc_mqa_attention(dq, dk, dv, nullptr, 2048, dout, dso, dsml, kv_len - 1, 1, n_heads, D, nullptr,
                         (kv_len >= 512) ? dq8_f : nullptr);
        if (kv_len >= 512) nc_quant_bf16_to_act_img(dout, dq8_r, 1, n_heads * D, nullptr);
        cudaDeviceSynchronize();

        std::vector<uint16_t> gout(n_heads * D);
        cudaMemcpy(gout.data(), dout, gout.size() * 2, cudaMemcpyDeviceToHost);
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < n_heads * D; ++i) {
            double a = ref[i], b = bf16_to_f32(gout[i]);
            dot += a * b; na += a * a; nb += b * b;
        }
        double cos_s = dot / (std::sqrt(na * nb) + 1e-12);
        int q8_bad = 0;
        if (kv_len >= 512) {
            std::vector<uint8_t> a(q8b), b(q8b);
            cudaMemcpy(a.data(), dq8_f, q8b, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), dq8_r, q8b, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < q8b; ++i) if (a[i] != b[i]) q8_bad++;
        }
        std::printf("[PASS/CHECK] MQA-16 Shared-KV (kv=%4d): cos=%.7f q8_byte_diff=%d\n", kv_len, cos_s, q8_bad);
        if (cos_s < 0.9999 || q8_bad != 0) ok = false;
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
        cudaFree(dso); cudaFree(dsml); cudaFree(dq8_f); cudaFree(dq8_r);
    }

    // 2) Multi-block 11-bit parallel radix Top-2048 over 65,536 tokens (256K DSA path!)
    const int KV = 65536, IH = 4, ID = 128, TOPK = 2048;
    std::vector<uint16_t> hq(IH * ID), hw(IH), hk((size_t)KV * ID);
    for (auto& x : hq) x = f32_to_bf16(dist(rng));
    for (auto& x : hw) x = f32_to_bf16(0.2f + std::abs(dist(rng)));
    for (auto& x : hk) x = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk = nullptr;
    float *dsc = nullptr;
    int32_t *dtop = nullptr;
    uint32_t *dscr = nullptr;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, (size_t)KV * 4); cudaMalloc(&dtop, (size_t)TOPK * 4);
    cudaMalloc(&dscr, ((size_t)2052 + KV) * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtop, KV - 1, 1, IH, ID, TOPK, nullptr, dscr);
    cudaDeviceSynchronize();

    std::vector<float> scores(KV);
    std::vector<int32_t> gtop(TOPK);
    cudaMemcpy(scores.data(), dsc, (size_t)KV * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gtop.data(), dtop, (size_t)TOPK * 4, cudaMemcpyDeviceToHost);

    std::vector<float> sorted_sc = scores;
    std::nth_element(sorted_sc.begin(), sorted_sc.begin() + (TOPK - 1), sorted_sc.end(), std::greater<float>());
    float kth = sorted_sc[TOPK - 1];
    std::vector<uint8_t> seen(KV, 0);
    int bad = 0;
    for (int i = 0; i < TOPK; ++i) {
        int j = gtop[i];
        if (j < 0 || j >= KV || seen[j] || scores[j] < kth) bad++;
        else seen[j] = 1;
    }
    std::printf("[PASS/CHECK] 256K DSA 11-bit parallel radix Top-2048 over 65536 tokens: bad=%d\n", bad);
    if (bad != 0) ok = false;
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtop); cudaFree(dscr);
    return ok;
}

static bool test_peer_direct_signal_mxfp4() {
    bool ok = true;

    // 1) Bounded timeout + abort flag verification on GPU 0 (never hangs!)
    {
        cudaSetDevice(0);
        cudaStream_t s = nullptr;
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        volatile uint32_t* h_flag = nullptr;
        volatile uint32_t* h_abort = nullptr;
        volatile uint32_t* h_to = nullptr;
        cudaHostAlloc((void**)&h_flag,  sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_abort, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_to,    sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        uint32_t *d_flag = nullptr, *d_abort = nullptr, *d_to = nullptr;
        cudaHostGetDevicePointer(&d_flag,  (void*)h_flag,  0);
        cudaHostGetDevicePointer(&d_abort, (void*)h_abort, 0);
        cudaHostGetDevicePointer(&d_to,    (void*)h_to,    0);

        // Timeout test (5 ms) with unsignaled flag -> must exit with *h_to == 1
        *h_flag = 0; *h_abort = 0; *h_to = 0;
        nc_wait_flag_ge(d_flag, 1u, s, d_abort, 5000000ULL, d_to);
        cudaStreamSynchronize(s);
        const uint32_t to_res = *h_to;

        // Immediate abort test -> must exit with *h_to == 2
        *h_flag = 0; *h_abort = 1; *h_to = 0;
        nc_wait_flag_ge(d_flag, 1u, s, d_abort, 5000000000ULL, d_to);
        cudaStreamSynchronize(s);
        const uint32_t ab_res = *h_to;

        std::printf("[PASS/CHECK] Peer Direct Wait Timeout/Abort: timeout_flag=%u abort_flag=%u\n",
                    (unsigned)to_res, (unsigned)ab_res);
        if (to_res != 1u || ab_res != 2u) ok = false;

        cudaStreamDestroy(s);
        cudaFreeHost((void*)h_flag);
        cudaFreeHost((void*)h_abort);
        cudaFreeHost((void*)h_to);
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 2) {
        std::printf("[SKIP] Peer Direct Signal MXFP4 GPU1->GPU0 test requires >= 2 CUDA devices (found %d)\n", dev_count);
        return ok;
    }

    // 2) Test BOTH single-block L=768 (blocks=1) AND multi-block L=4096 (blocks=4 > 1)!
    for (int L : {768, 4096}) {
        std::mt19937 rng(424242u + (unsigned)L);
        const int I = (L == 768) ? 4096 : 1024;
        const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
        const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

        std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> exp_dist(118, 127);
        for (auto& b : h_w1p) b = (uint8_t)byte_dist(rng);
        for (auto& b : h_w2p) b = (uint8_t)byte_dist(rng);
        for (auto& b : h_w1s) b = (uint8_t)exp_dist(rng);
        for (auto& b : h_w2s) b = (uint8_t)exp_dist(rng);

        std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
        std::vector<uint16_t> h_x_bf16(L);
        std::vector<float> h_x_f32(L), cpu_out(L, 0.0f);
        for (int i = 0; i < L; ++i) {
            h_x_bf16[i] = f32_to_bf16(fdist(rng));
            h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
        }
        CpuExpertGroup cg{};
        cg.fmt = ExpertFmt::MXFP4;
        cg.w1_packed = h_w1p.data(); cg.w1_scale = h_w1s.data();
        cg.w2_packed = h_w2p.data(); cg.w2_scale = h_w2s.data();
        cg.count = 1; cg.token_idx[0] = 0; cg.weight[0] = 1.5f;
        CpuMxfp4Pool pool(4);
        pool.run_groups(&cg, 1, h_x_f32.data(), cpu_out.data(), 1, L, I, 16.0f);

        float* h_mapped_out = nullptr;
        volatile uint32_t* h_flag = nullptr;
        volatile uint32_t* h_to = nullptr;
        cudaHostAlloc((void**)&h_mapped_out, (size_t)L * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_flag, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_to, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        std::memset(h_mapped_out, 0, (size_t)L * sizeof(float));
        *h_flag = 0;
        *h_to = 0;

        cudaSetDevice(1);
        cudaStream_t peer_stream = nullptr, main_stream = nullptr;
        cudaStreamCreateWithFlags(&peer_stream, cudaStreamNonBlocking);

        __nv_bfloat16 *p_x, *p_inter;
        uint8_t *p_w1p, *p_w1s, *p_w2p, *p_w2s;
        const uint8_t **p_p1, **p_ps1, **p_p2, **p_ps2;
        int32_t* p_tok; float *p_wt, *p_accum;
        int* p_blk_fin;
        cudaMalloc(&p_x, (size_t)L * 2); cudaMalloc(&p_inter, (size_t)I * 2);
        cudaMalloc(&p_w1p, w1p); cudaMalloc(&p_w1s, w1s);
        cudaMalloc(&p_w2p, w2p); cudaMalloc(&p_w2s, w2s);
        cudaMalloc(&p_p1, 8); cudaMalloc(&p_ps1, 8); cudaMalloc(&p_p2, 8); cudaMalloc(&p_ps2, 8);
        cudaMalloc(&p_tok, 4); cudaMalloc(&p_wt, 4); cudaMalloc(&p_accum, (size_t)L * 4);
        cudaMalloc(&p_blk_fin, sizeof(int));
        cudaMemset(p_blk_fin, 0, sizeof(int));
        cudaMemset(p_accum, 0, (size_t)L * 4);

        cudaMemcpy(p_x, h_x_bf16.data(), (size_t)L * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
        const uint8_t *pp1 = p_w1p, *pps1 = p_w1s, *pp2 = p_w2p, *pps2 = p_w2s;
        int32_t tok0 = 0; float wt0 = 1.5f;
        cudaMemcpy(p_p1, &pp1, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_ps1, &pps1, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_p2, &pp2, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_ps2, &pps2, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_tok, &tok0, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(p_wt, &wt0, 4, cudaMemcpyHostToDevice);

        float* d_out_peer = nullptr; uint32_t* d_flag_peer = nullptr;
        cudaHostGetDevicePointer(&d_out_peer, h_mapped_out, 0);
        cudaHostGetDevicePointer(&d_flag_peer, (void*)h_flag, 0);

        cudaSetDevice(0);
        cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking);
        float* d_main_accum = nullptr;
        cudaMalloc(&d_main_accum, (size_t)L * 4);
        cudaMemset(d_main_accum, 0, (size_t)L * 4);
        float* d_out_main = nullptr; uint32_t* d_flag_main = nullptr; uint32_t* d_to_main = nullptr;
        cudaHostGetDevicePointer(&d_out_main, h_mapped_out, 0);
        cudaHostGetDevicePointer(&d_flag_main, (void*)h_flag, 0);
        cudaHostGetDevicePointer(&d_to_main, (void*)h_to, 0);

        nc_wait_flag_ge(d_flag_main, 1u, main_stream, nullptr, 5000000000ULL, d_to_main);
        nc_add_f32(d_main_accum, d_out_main, L, main_stream);

        cudaSetDevice(1);
        nc_mxfp4_experts_gpu_batched(p_x, p_p1, p_ps1, p_p2, p_ps2, p_tok, p_wt, p_inter, p_accum, 1, L, I, 16.0f, peer_stream);
        nc_peer_copy_and_signal(p_accum, d_out_peer, L, p_blk_fin, d_flag_peer, 1u, peer_stream);

        cudaSetDevice(0);
        cudaStreamSynchronize(main_stream);
        std::vector<float> main_out(L);
        cudaMemcpy(main_out.data(), d_main_accum, (size_t)L * 4, cudaMemcpyDeviceToHost);

        double dot = 0, na = 0, nb = 0, max_diff = 0;
        for (int i = 0; i < L; ++i) {
            double a = cpu_out[i], b = main_out[i];
            dot += a * b; na += a * a; nb += b * b;
            max_diff = std::max(max_diff, std::abs(a - b));
        }
        double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        const uint32_t final_flag = *h_flag;
        const uint32_t to_flag = *h_to;
        const int blocks = std::max(1, ((L >> 2) + 255) / 256);
        std::printf("[PASS/CHECK] Peer Direct Signal MXFP4 (GPU1->GPU0, L=%d, blocks=%d): cos=%.7f max_abs=%.6f flag=%u timeout=%u\n",
                    L, blocks, cos_sim, max_diff, (unsigned)final_flag, (unsigned)to_flag);
        if (!(cos_sim > 0.99999 && final_flag == 1u && to_flag == 0u)) ok = false;

        cudaFree(d_main_accum);
        cudaStreamDestroy(main_stream);
        cudaSetDevice(1);
        cudaStreamSynchronize(peer_stream);
        cudaStreamDestroy(peer_stream);
        cudaFree(p_x); cudaFree(p_inter); cudaFree(p_w1p); cudaFree(p_w1s); cudaFree(p_w2p); cudaFree(p_w2s);
        cudaFree(p_p1); cudaFree(p_ps1); cudaFree(p_p2); cudaFree(p_ps2);
        cudaFree(p_tok); cudaFree(p_wt); cudaFree(p_accum); cudaFree(p_blk_fin);
        cudaFreeHost(h_mapped_out);
        cudaFreeHost((void*)h_flag);
        cudaFreeHost((void*)h_to);
        cudaSetDevice(0);
    }
    return ok;
}

static bool test_q8_1_subnormal_zero() {
    bool ok = true;
    const int K = 256;
    const float sub = 1e-38f;
    const uint16_t sub_bf16 = f32_to_bf16(sub);

    // 1) K-quant Q8_1 activation image (nc_quant_bf16_to_act_img)
    {
        std::vector<uint16_t> h_in(K, sub_bf16);
        const size_t col_b = nc_act_img_col_bytes(K);
        const size_t dsz = nc_act_img_dsz(K);
        __nv_bfloat16* d_in = nullptr;
        uint8_t* d_img = nullptr;
        cudaMalloc(&d_in, (size_t)K * 2);
        cudaMalloc(&d_img, col_b);
        cudaMemcpy(d_in, h_in.data(), (size_t)K * 2, cudaMemcpyHostToDevice);
        nc_quant_bf16_to_act_img(d_in, d_img, 1, K, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint8_t> h_img(col_b);
        cudaMemcpy(h_img.data(), d_img, col_b, cudaMemcpyDeviceToHost);
        const int nb = K / 32;
        const float* ds = reinterpret_cast<const float*>(h_img.data() + K);
        const float* ss = reinterpret_cast<const float*>(h_img.data() + K + dsz);
        int bad = 0;
        for (int i = 0; i < K; ++i) if (h_img[(size_t)i] != 0) bad++;
        for (int b = 0; b < nb; ++b) {
            if (!std::isfinite(ds[b]) || ds[b] != 0.0f || !std::isfinite(ss[b]) || ss[b] != 0.0f) bad++;
        }
        std::printf("[PASS/CHECK] Q8_1 ActImg Subnormal (1e-38f -> finite 0): bad=%d\n", bad);
        if (bad != 0) ok = false;
        cudaFree(d_in); cudaFree(d_img);
    }

    // 2) Strata S_K FWHT64 + Q8_1_G64 (nc_fwht64_quant_q8_1_gpu)
    {
        std::vector<float> h_in(K, sub);
        float* d_in = nullptr;
        NcBlockQ8_1_G64* d_out = nullptr;
        cudaMalloc(&d_in, (size_t)K * sizeof(float));
        cudaMalloc(&d_out, (size_t)(K / 64) * sizeof(NcBlockQ8_1_G64));
        cudaMemcpy(d_in, h_in.data(), (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
        nc_fwht64_quant_q8_1_gpu(d_in, d_out, 1, K, nullptr);
        cudaDeviceSynchronize();
        std::vector<NcBlockQ8_1_G64> h_out(K / 64);
        cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(NcBlockQ8_1_G64), cudaMemcpyDeviceToHost);
        int bad = 0;
        for (const auto& blk : h_out) {
            if (!std::isfinite(blk.d) || blk.d != 0.0f || !std::isfinite(blk.s) || blk.s != 0.0f) bad++;
            for (int i = 0; i < 64; ++i) if (blk.qs[i] != 0) bad++;
        }
        std::printf("[PASS/CHECK] Q8_1_G64 FWHT64 Subnormal (1e-38f -> finite 0): bad=%d\n", bad);
        if (bad != 0) ok = false;
        cudaFree(d_in); cudaFree(d_out);
    }
    return ok;
}

static bool test_mxfp4_w1_grouped_non_mult16() {
    // Tests k_mxfp4_w1_act_grouped with inter_dim=100 (100 % 16 == 4 != 0) so partial tail CTA
    // must still reach __syncthreads() cleanly without deadlock and match scalar reference!
    std::mt19937 rng(777100);
    const int L = 64, I = 100, T = 4;
    const float clamp_scale = 16.0f;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(118, 127);
    for (auto& b : h_w1p) b = (uint8_t)byte_dist(rng);
    for (auto& b : h_w1s) b = (uint8_t)exp_dist(rng);

    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<uint16_t> h_x_bf16((size_t)T * L);
    std::vector<float> h_x_f32((size_t)T * L);
    for (size_t i = 0; i < h_x_bf16.size(); ++i) {
        h_x_bf16[i] = f32_to_bf16(fdist(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }
    const int32_t h_toks[T] = {2, 0, 3, 1};

    static const float e2m1_lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    auto e8m0_f = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float v; std::memcpy(&v, &bits, 4);
        return v;
    };
    std::vector<float> ref((size_t)T * I, 0.0f);
    for (int m = 0; m < T; ++m) {
        const float* xm = h_x_f32.data() + (size_t)h_toks[m] * L;
        for (int r = 0; r < I; ++r) {
            float acc = 0.0f;
            for (int blk = 0; blk < L / 32; ++blk) {
                float sc = e8m0_f(h_w1s[(size_t)r * (L / 32) + blk]);
                const uint8_t* bp = h_w1p.data() + (size_t)r * (L / 2) + blk * 16;
                for (int j = 0; j < 16; ++j) {
                    float w0 = e2m1_lut[bp[j] & 0x0Fu] * sc;
                    float w1 = e2m1_lut[bp[j] >> 4]    * sc;
                    acc += w0 * xm[blk * 32 + 2 * j] + w1 * xm[blk * 32 + 2 * j + 1];
                }
            }
            float y = 0.0f;
            if (acc > 0.0f) {
                float c = bf16_to_f32(f32_to_bf16(clamp_scale * std::tanh(acc / clamp_scale)));
                y = bf16_to_f32(f32_to_bf16(c * c));
            }
            ref[(size_t)m * I + r] = y;
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_inter = nullptr;
    uint8_t *d_w1p = nullptr, *d_w1s = nullptr;
    GpuExpertGroup* d_grp = nullptr;
    int32_t* d_toks = nullptr;
    cudaMalloc(&d_x, h_x_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_w1p, w1p);
    cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
    cudaMalloc(&d_toks, sizeof(h_toks));
    cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, h_toks, sizeof(h_toks), cudaMemcpyHostToDevice);
    GpuExpertGroup hg{};
    hg.w1_packed = d_w1p; hg.w1_scale = d_w1s;
    hg.tok_offset = 0; hg.count = T;
    cudaMemcpy(d_grp, &hg, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_w1_act_grouped(d_x, d_grp, 1, d_toks, d_inter, L, I, clamp_scale, nullptr);
    cudaError_t ce = cudaDeviceSynchronize();
    std::vector<uint16_t> h_out((size_t)T * I);
    cudaMemcpy(h_out.data(), d_inter, h_out.size() * 2, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = ref[i], b = bf16_to_f32(h_out[i]);
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = (na > 0.0 || nb > 0.0) ? (dot / (std::sqrt(na * nb) + 1e-12)) : 1.0;
    std::printf("[PASS/CHECK] MXFP4 W1 Grouped (inter_dim=%d, non-mult16): err=%d cos=%.7f max_abs=%.6f\n",
                I, (int)ce, cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s);
    cudaFree(d_grp); cudaFree(d_toks);
    return ce == cudaSuccess && cos_sim > 0.9999;
}

static bool test_router_topk_nonfinite_logits() {
    const int T = 3, E = 256, K = 8;
    const float ninf = -std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> h_logits((size_t)T * E);
    for (int e = 0; e < E; ++e) h_logits[(size_t)0 * E + e] = ninf;
    for (int e = 0; e < E; ++e) h_logits[(size_t)1 * E + e] = qnan;
    for (int e = 0; e < E; ++e) h_logits[(size_t)2 * E + e] = (e & 1) ? qnan : ninf;
    h_logits[(size_t)2 * E + 17]  = 1.0f;
    h_logits[(size_t)2 * E + 42]  = 2.0f;
    h_logits[(size_t)2 * E + 200] = 3.0f;

    float *d_logits = nullptr, *d_wts = nullptr;
    int32_t *d_ids = nullptr;
    cudaMalloc(&d_logits, h_logits.size() * sizeof(float));
    cudaMalloc(&d_ids, (size_t)T * K * sizeof(int32_t));
    cudaMalloc(&d_wts, (size_t)T * K * sizeof(float));
    cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice);

    nc_moe_router_topk(d_logits, nullptr, d_ids, d_wts, T, E, K, 2.5f, false, nullptr);
    cudaError_t ce = cudaDeviceSynchronize();

    std::vector<int32_t> h_ids((size_t)T * K);
    std::vector<float> h_wts((size_t)T * K);
    cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_wts.data(), d_wts, h_wts.size() * sizeof(float), cudaMemcpyDeviceToHost);

    bool ok = (ce == cudaSuccess);
    int oob = 0, dup = 0, nonfin = 0;
    for (int t = 0; t < T; ++t) {
        std::set<int32_t> seen;
        for (int k = 0; k < K; ++k) {
            int32_t id = h_ids[(size_t)t * K + k];
            float w = h_wts[(size_t)t * K + k];
            if (id < 0 || id >= E) oob++;
            if (!seen.insert(id).second) dup++;
            if (!std::isfinite(w)) nonfin++;
        }
    }
    bool order_ok = (h_ids[(size_t)2 * K + 0] == 200 &&
                     h_ids[(size_t)2 * K + 1] == 42 &&
                     h_ids[(size_t)2 * K + 2] == 17);
    if (oob != 0 || dup != 0 || nonfin != 0 || !order_ok) ok = false;
    std::printf("[PASS/CHECK] Router Top-K (-inf/NaN, E=%d): oob=%d dup=%d nonfin=%d finite_top3=(%d,%d,%d)\n",
                E, oob, dup, nonfin,
                (int)h_ids[(size_t)2 * K + 0], (int)h_ids[(size_t)2 * K + 1], (int)h_ids[(size_t)2 * K + 2]);
    cudaFree(d_logits); cudaFree(d_ids); cudaFree(d_wts);
    return ok;
}

static bool test_prefix_kv_invalidation() {
    struct MockCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
    };
    NcPrefixKvTracker tr;
    std::vector<MockCheckpoint> cps;
    bool ok = true;

    // 1) Conv A prefills [10, 20, 30, 40] + MTP [20, 30, 40] and saves CP_A (pos=4, mtp_pos=3)
    const int seqA[4] = {10, 20, 30, 40};
    tr.on_trunk_write(0, seqA, 4, cps);
    tr.on_mtp_write(0, seqA + 1, 3, false, cps);
    cps.push_back({4, 3, {10, 20, 30, 40}, tr.mtp_kv_tokens});

    // Conv B resets (cur_pos=0, physical KV NOT cleared!) and overwrites [99, 88, 77] -> CP_A MUST be invalidated!
    const int seqB[3] = {99, 88, 77};
    tr.on_trunk_write(0, seqB, 3, cps);
    const int seqA_next[5] = {10, 20, 30, 40, 50};
    int match_after_B = tr.find_best_checkpoint_idx(seqA_next, 4, true, cps);
    if (!cps.empty() || match_after_B != -1) ok = false;

    // 2) Shared prefix [1, 2] -> save CP_P (pos=2), extend A [3, 4] -> save CP_A2 (pos=4),
    //    branch B restores CP_P and writes [9] at pos=2 -> CP_A2 MUST be invalidated, CP_P MUST stay valid!
    tr.clear();
    cps.clear();
    const int pref[2] = {1, 2};
    const int extA[2] = {3, 4};
    tr.on_trunk_write(0, pref, 2, cps);
    cps.push_back({2, 0, {1, 2}, {}});
    tr.on_trunk_write(2, extA, 2, cps);
    cps.push_back({4, 0, {1, 2, 3, 4}, {}});
    const int extB[1] = {9};
    tr.on_trunk_write(2, extB, 1, cps);
    const int q_shared[3] = {1, 2, 7};
    const int q_oldA[5]   = {1, 2, 3, 4, 5};
    int m_shared = tr.find_best_checkpoint_idx(q_shared, 2, false, cps);
    int m_oldA   = tr.find_best_checkpoint_idx(q_oldA, 4, false, cps);
    if (cps.size() != 1 || m_shared != 0 || m_oldA != 0 || cps[0].pos != 2) ok = false;

    // 3) Single-token overwrite at pos=0 invalidates CP at pos=2
    const int diff0[1] = {777};
    tr.on_trunk_write(0, diff0, 1, cps);
    if (!cps.empty() || tr.find_best_checkpoint_idx(q_shared, 2, false, cps) != -1) ok = false;

    // 4) MTP speculative draft overwrite at mtp_pos=2 invalidates CP with mtp_pos=3 while keeping CP with mtp_pos=1
    tr.clear();
    cps.clear();
    const int s4[4] = {5, 6, 7, 8};
    tr.on_trunk_write(0, s4, 4, cps);
    tr.on_mtp_write(0, s4 + 1, 3, false, cps);
    cps.push_back({2, 1, {5, 6}, {6}});
    cps.push_back({4, 3, {5, 6, 7, 8}, {6, 7, 8}});
    const int draft1[1] = {8};
    tr.on_mtp_write(2, draft1, 1, true, cps);
    int m_mtp = tr.find_best_checkpoint_idx(s4, 3, true, cps);
    if (cps.size() != 1 || m_mtp != 0 || cps[0].pos != 2) ok = false;

    // 5) Non-token BF16 embedding write (nullptr) invalidates overlapping checkpoints
    tr.on_trunk_write(1, nullptr, 1, cps);
    if (!cps.empty()) ok = false;

    std::printf("[PASS/CHECK] Prefix Checkpoint DSA/MTP KV Invalidation: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_elastic_vmm() {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint64_t gran = nc_vmm_granularity(dev);
    if (gran == 0) {
        std::printf("[SKIP] Elastic VMM test: CUDA VMM unsupported on device %d\n", dev);
        return true;
    }
    NcVmmRange exp_r, kv_r;
    if (!exp_r.reserve(dev, 4 * gran) || !kv_r.reserve(dev, 4 * gran)) {
        std::printf("[FAIL] Elastic VMM reserve failed\n");
        return false;
    }
    if (!exp_r.map_range(0, 4, [&]() { return nc_vmm_chunk_new(dev, gran); })) {
        std::printf("[FAIL] Elastic VMM initial map_range failed\n");
        return false;
    }
    // Write sentinel into expert chunk 0 and chunk 3
    uint32_t w0 = 0xCAFEBABEu, w3 = 0xDEADBEEFu, r0 = 0, r3 = 0;
    cudaMemcpy(exp_r.base(), &w0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(exp_r.base() + 3 * gran, &w3, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(&r0, exp_r.base(), 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r3, exp_r.base() + 3 * gran, 4, cudaMemcpyDeviceToHost);
    if (r0 != w0 || r3 != w3 || exp_r.mapped_prefix() != 4) {
        std::printf("[FAIL] Elastic VMM initial RW mismatch\n");
        return false;
    }
    // Borrow 2 tail chunks from exp_r -> kv_r
    auto borrow_fn = [&]() -> uint64_t {
        int64_t m = exp_r.mapped_prefix();
        return m > 0 ? exp_r.unmap(m - 1) : 0;
    };
    if (!kv_r.map_range(0, 2, borrow_fn)) {
        std::printf("[FAIL] Elastic VMM borrow failed\n");
        return false;
    }
    if (exp_r.mapped_prefix() != 2 || kv_r.mapped_prefix() != 2) {
        std::printf("[FAIL] Elastic VMM count mismatch after borrow\n");
        return false;
    }
    uint32_t kv_w = 0x12345678u, kv_rval = 0;
    cudaMemcpy(kv_r.base() + gran, &kv_w, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(&kv_rval, kv_r.base() + gran, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r0, exp_r.base(), 4, cudaMemcpyDeviceToHost);
    if (kv_rval != kv_w || r0 != w0) {
        std::printf("[FAIL] Elastic VMM RW mismatch after borrow\n");
        return false;
    }
    // Return 1 chunk from kv_r -> exp_r
    uint64_t ret_h = kv_r.unmap(1);
    if (ret_h == 0 || !exp_r.map_range(2, 3, [&]() { return ret_h; })) {
        std::printf("[FAIL] Elastic VMM return failed\n");
        return false;
    }
    bool pass = (exp_r.mapped_prefix() == 3 && kv_r.mapped_prefix() == 1);
    std::printf("[%s] Elastic CUDA VMM (dev=%d, gran=%llu MiB): borrow 2 chunks & return 1 OK\n",
                pass ? "PASS/CHECK" : "FAIL", dev, (unsigned long long)(gran >> 20));
    return pass;
}

static bool test_eprof_peer_interleave_placement() {
    const int E = 512;
    std::vector<int> ordered((size_t)E);
    // Non-identity hot order (reversed + shuffled) to catch any slot-index vs expert-id confusion
    for (int i = 0; i < E; ++i) ordered[(size_t)i] = (E - 1 - ((i * 73 + 19) % E));
    // Verify permutation is unique
    std::vector<int> rank((size_t)E, -1);
    for (int i = 0; i < E; ++i) rank[(size_t)ordered[(size_t)i]] = i;

    struct Case { int vram; int peer; bool interleave; };
    const Case cases[] = {
        {126, 253, true},
        {193, 231, true},
        {300, 100, true},
        {193, 231, false},
        {193, 0,   true},
    };
    for (const auto& tc : cases) {
        std::vector<int> e2s((size_t)E, -1), s2e((size_t)tc.vram, -1);
        std::vector<uint64_t> lru((size_t)tc.vram, 0);
        std::vector<int> pe2s((size_t)E, -1), ps2e((size_t)tc.peer, -1);
        std::vector<bool> in_v((size_t)E, false), in_p((size_t)E, false);
        nc_assign_vram_peer_slots(ordered, tc.vram, tc.peer, tc.interleave,
                                  e2s, s2e, lru, pe2s, ps2e, in_v, in_p);
        int v_cnt = 0, p_cnt = 0;
        for (int e = 0; e < E; ++e) {
            if (in_v[(size_t)e] && in_p[(size_t)e]) {
                std::printf("[FAIL] eprof placement overlap on expert %d\n", e);
                return false;
            }
            if (in_v[(size_t)e]) {
                v_cnt++;
                int s = e2s[(size_t)e];
                if (s < 0 || s >= tc.vram || s2e[(size_t)s] != e || lru[(size_t)s] != 1) {
                    std::printf("[FAIL] eprof VRAM bijection mismatch e=%d s=%d\n", e, s);
                    return false;
                }
            }
            if (in_p[(size_t)e]) {
                p_cnt++;
                int s = pe2s[(size_t)e];
                if (s < 0 || s >= tc.peer || ps2e[(size_t)s] != e) {
                    std::printf("[FAIL] eprof Peer bijection mismatch e=%d s=%d\n", e, s);
                    return false;
                }
            }
        }
        if (v_cnt != tc.vram || p_cnt != tc.peer) {
            std::printf("[FAIL] eprof placement counts %d/%d vs %d/%d\n", v_cnt, p_cnt, tc.vram, tc.peer);
            return false;
        }
        // Monotonic hotness order on each GPU (coldest at tail for --elastic eviction)
        for (int s = 1; s < tc.vram; ++s) {
            if (rank[(size_t)s2e[(size_t)s]] <= rank[(size_t)s2e[(size_t)(s - 1)]]) {
                std::printf("[FAIL] eprof GPU0 non-monotonic hotness at slot %d\n", s);
                return false;
            }
        }
        for (int s = 1; s < tc.peer; ++s) {
            if (rank[(size_t)ps2e[(size_t)s]] <= rank[(size_t)ps2e[(size_t)(s - 1)]]) {
                std::printf("[FAIL] eprof Peer GPU1 non-monotonic hotness at slot %d\n", s);
                return false;
            }
        }
        // Interleaved mode must split top 2*min(vram,peer) experts 50/50
        if (tc.interleave && tc.vram > 0 && tc.peer > 0) {
            const int top2 = 2 * std::min(tc.vram, tc.peer);
            int top_g = 0, top_p = 0;
            for (int i = 0; i < top2; ++i) {
                int e = ordered[(size_t)i];
                if (in_v[(size_t)e]) top_g++;
                if (in_p[(size_t)e]) top_p++;
            }
            if (top_g != top2 / 2 || top_p != top2 / 2) {
                std::printf("[FAIL] eprof peer balance %d vs %d (expected %d each)\n", top_g, top_p, top2 / 2);
                return false;
            }
        }
    }
    std::printf("[PASS/CHECK] eprof + Peer 1:1 balanced placement (5 cases, bijection + monotonic + 50/50 top split): OK\n");
    return true;
}

// Regression (fork PR #67): the top 24 SplitMix bits 0xFFFFFF + 0.5 round to 1.0 in float, -logf(-logf(1)) = +inf, and a token with
// logit -20 beat logit 0. With the draw clamped below 1 the logit-0 token must win for this seed.
static bool test_gumbel_top_draw_clamp() {
    float h[2] = {-20.0f, 0.0f};
    float* d_logits = nullptr;
    float* d_val = nullptr;
    int32_t* d_id = nullptr;
    cudaMalloc(&d_logits, sizeof(h));
    cudaMalloc(&d_val, 64 * sizeof(float));
    cudaMalloc(&d_id, 64 * sizeof(int32_t));
    cudaMemcpy(d_logits, h, sizeof(h), cudaMemcpyHostToDevice);
    nc_sample_gumbel_f32(d_logits, 2, 1.0f, 0.0f, 0x70c243c2e68f4879ULL, d_id, d_val, nullptr);
    int32_t id = -1;
    cudaMemcpy(&id, d_id, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaFree(d_logits); cudaFree(d_val); cudaFree(d_id);
    const bool ok = (id == 1);
    std::printf("[%s] Gumbel sampler top-draw clamp (seed 0x70c243c2e68f4879, logits [-20, 0]): picked %d\n", ok ? "PASS/CHECK" : "FAIL", (int)id);
    return ok;
}

// The GPU sampler against the exact distribution of the CPU sampler (nc_sampling_dist): how often each word is drawn, chi-square per degree
// of freedom. The last case draws at another temperature than it is compared with, to show that a difference this small would be seen.
static bool test_gpu_sampler_distribution() {
    const int V = 262144, N = 40000;
    float *d_logits = nullptr, *d_val = nullptr;
    int32_t* d_id = nullptr;
    cudaMalloc(&d_logits, (size_t)V * sizeof(float));
    cudaMalloc(&d_val, 64 * sizeof(float));
    cudaMalloc(&d_id, 64 * sizeof(int32_t));
    struct Case { const char* name; float fall, temp, min_p, drawn_temp; int near; };   // near: distance between the ids of the likely words
    const Case cases[] = {{"steep", 1.5f, 1.0f, 0.005f, 1.0f, 0}, {"flat", 0.35f, 1.0f, 0.005f, 1.0f, 0}, {"side by side", 0.8f, 1.0f, 0.005f, 1.0f, 1},
                          {"one thread's", 0.8f, 1.0f, 0.005f, 1.0f, 8192}, {"cooler", 0.6f, 0.7f, 0.05f, 0.7f, 0}, {"control", 0.8f, 1.0f, 0.005f, 1.08f, 0}};
    bool all = true;
    for (const Case& c : cases) {
        std::mt19937_64 rng(20261224);
        std::normal_distribution<float> noise(0.0f, 0.3f);
        std::vector<int> ids(V);
        for (int i = 0; i < V; ++i) ids[(size_t)i] = i;
        if (c.near == 0) std::shuffle(ids.begin(), ids.end(), rng);
        std::vector<float> h((size_t)V);
        for (int k = 0; k < V; ++k) {
            const int id = c.near > 1 ? (int)(((int64_t)k * c.near) % V + k / (V / c.near)) : ids[(size_t)k];
            h[(size_t)id] = 20.0f - c.fall * 2.0f * std::log((float)(k + 1)) + noise(rng);
        }
        cudaMemcpy(d_logits, h.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice);
        NcSamplingDist d;
        nc_sampling_dist(h.data(), V, NcSamplingParams{c.temp, 1.0f, c.min_p, 0}, d);
        std::unordered_map<int, int> cnt;
        for (int n = 0; n < N; ++n) {
            nc_sample_gumbel_f32(d_logits, V, c.drawn_temp, c.min_p, rng(), d_id, d_val, nullptr);
            int32_t id = -1;
            cudaMemcpy(&id, d_id, sizeof(int32_t), cudaMemcpyDeviceToHost);
            ++cnt[id];
        }
        double chi = 0.0, rest_e = 0.0;
        int bins = 0, seen = 0, rest_o = 0;
        for (size_t i = 0; i < d.ids.size(); ++i) {
            const double e = d.w[i] / d.total * N;
            const int o = cnt.count(d.ids[i]) ? cnt[d.ids[i]] : 0;
            seen += o;
            if (e < 10.0) { rest_e += e; rest_o += o; continue; }
            chi += (o - e) * (o - e) / e; ++bins;
        }
        if (rest_e >= 10.0) { chi += (rest_o - rest_e) * (rest_o - rest_e) / rest_e; ++bins; }
        const double df = std::max(1, bins - 1), per = chi / df, most = 1.0 + 4.0 * std::sqrt(2.0 / df);
        const bool control = c.drawn_temp != c.temp, ok = control ? per > most : per < most && seen == N;
        std::printf("[%s] GPU sampler's distribution, %s: %d possible words, %d draws, chi2/df %.2f over %d bins (%s %.2f), %d outside\n", ok ? "PASS/CHECK" : "FAIL",
                    c.name, (int)d.ids.size(), N, per, bins, control ? "must be above" : "at most", most, N - seen);
        all &= ok;
    }
    cudaFree(d_logits); cudaFree(d_val); cudaFree(d_id);
    return all;
}

static bool test_gpu_sampling() {
    const int V = 262144;
    std::vector<float> h_logits(V, -20.0f);
    h_logits[100] = 10.0f;
    h_logits[200] = 10.0f;
    h_logits[300] = 0.0f; // below min_p=0.05 cutoff (exp(-10) << 0.05)

    float* d_logits = nullptr;
    float* d_max_val = nullptr;
    int32_t* d_out_id = nullptr;
    int32_t* d_cand_cnt = nullptr;
    float* d_cand_val = nullptr;
    int32_t* d_cand_id = nullptr;
    cudaMalloc(&d_logits, (size_t)V * sizeof(float));
    cudaMalloc(&d_max_val, 64 * sizeof(float));
    cudaMalloc(&d_out_id, 64 * sizeof(int32_t));
    cudaMalloc(&d_cand_cnt, sizeof(int32_t));
    cudaMalloc(&d_cand_val, 1024 * sizeof(float));
    cudaMalloc(&d_cand_id, (1024 + 64) * sizeof(int32_t));
    cudaMemcpy(d_logits, h_logits.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice);

    int c100 = 0, c200 = 0, bad = 0;
    for (uint64_t s = 1; s <= 100; ++s) {
        nc_sample_gumbel_f32(d_logits, V, 1.0f, 0.05f, s * 1337ULL, d_out_id, d_max_val, nullptr);
        int32_t id = -1;
        cudaMemcpy(&id, d_out_id, sizeof(int32_t), cudaMemcpyDeviceToHost);
        if (id == 100) c100++;
        else if (id == 200) c200++;
        else bad++;
    }

    nc_filter_logits_f32(d_logits, V, 1.0f, 0.05f, d_max_val, d_cand_cnt, d_cand_val, d_cand_id, 1024, nullptr);
    int32_t cnt = -1;
    cudaMemcpy(&cnt, d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);

    cudaFree(d_logits); cudaFree(d_max_val); cudaFree(d_out_id);
    cudaFree(d_cand_cnt); cudaFree(d_cand_val); cudaFree(d_cand_id);

    bool pass = (bad == 0 && c100 > 25 && c200 > 25 && cnt == 2);
    std::printf("[%s] GPU Sampling (V=%d): c100=%d c200=%d bad=%d filtered_cnt=%d\n",
                pass ? "PASS/CHECK" : "FAIL", V, c100, c200, bad, cnt);
    return pass;
}

static bool test_mxfp4_tc_grouped_parity() {
    if (!nc_device_has_bf16_tc(0)) {
        std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC: skipped on sm_%d (< sm_80)\n", nc_device_sm_version(0));
        return true;
    }
    const int T = 40, L = 768, I = 768;   // 40: more than two 16-token tiles, the last one partial
    const float clamp_s = 16.0f;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<uint8_t> h_w1p(I * L / 2), h_w1s(I * L / 32);
    std::vector<uint8_t> h_w2p(L * I / 2), h_w2s(L * I / 32);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(124 + (rng() % 5));
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(124 + (rng() % 5));

    std::vector<uint16_t> h_lat_bf16((size_t)T * L);
    std::vector<float> h_lat_f32((size_t)T * L);
    for (size_t i = 0; i < h_lat_f32.size(); ++i) {
        h_lat_bf16[i] = f32_to_bf16(dist(rng));
        uint32_t u = (uint32_t)h_lat_bf16[i] << 16;
        std::memcpy(&h_lat_f32[i], &u, 4);
    }
    std::vector<int32_t> h_toks(T);
    std::vector<float> h_wts(T, 0.5f);
    for (int t = 0; t < T; ++t) h_toks[t] = t;

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *d_lat, *d_inter;
    float *d_acc_ref, *d_acc_tc, *d_wts;
    int32_t *d_toks;
    GpuExpertGroup *d_grp;
    cudaMalloc(&dw1p, h_w1p.size()); cudaMalloc(&dw1s, h_w1s.size());
    cudaMalloc(&dw2p, h_w2p.size()); cudaMalloc(&dw2s, h_w2s.size());
    cudaMalloc(&d_lat, h_lat_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_acc_ref, (size_t)T * L * 4);
    cudaMalloc(&d_acc_tc, (size_t)T * L * 4);
    cudaMalloc(&d_toks, T * 4); cudaMalloc(&d_wts, T * 4);
    cudaMalloc(&d_grp, sizeof(GpuExpertGroup));

    cudaMemcpy(dw1p, h_w1p.data(), h_w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, h_w1s.data(), h_w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, h_w2p.data(), h_w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, h_w2s.data(), h_w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lat, h_lat_bf16.data(), h_lat_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, h_toks.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts, h_wts.data(), T * 4, cudaMemcpyHostToDevice);
    GpuExpertGroup hgrp_tc{dw1p, dw1s, dw2p, dw2s, 0, T};
    std::vector<GpuExpertGroup> hgrp_ref;
    for (int off = 0; off < T; off += 8) {
        hgrp_ref.push_back(GpuExpertGroup{dw1p, dw1s, dw2p, dw2s, off, std::min(8, T - off)});
    }
    GpuExpertGroup* d_grp_ref = nullptr;
    cudaMalloc(&d_grp_ref, hgrp_ref.size() * sizeof(GpuExpertGroup));
    cudaMemcpy(d_grp_ref, hgrp_ref.data(), hgrp_ref.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp, &hgrp_tc, sizeof(hgrp_tc), cudaMemcpyHostToDevice);

    cudaMemset(d_acc_ref, 0, (size_t)T * L * 4);
    cudaMemset(d_acc_tc, 0, (size_t)T * L * 4);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp_ref, (int)hgrp_ref.size(), d_toks, d_wts, d_inter, d_acc_ref, L, I, clamp_s, nullptr, false);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp, 1, d_toks, d_wts, d_inter, d_acc_tc, L, I, clamp_s, nullptr, true);
    cudaDeviceSynchronize();
    cudaFree(d_grp_ref);

    std::vector<float> ref((size_t)T * L), tc((size_t)T * L);
    cudaMemcpy(ref.data(), d_acc_ref, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(tc.data(), d_acc_tc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        dot += (double)ref[i] * tc[i];
        na  += (double)ref[i] * ref[i];
        nb  += (double)tc[i] * tc[i];
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    cudaEvent_t ev0, ev1, ev2;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);
    // Warmup + saturated benchmark (64 groups x 32 tokens, L=3072, I=1024)
    const int G_sat = 64, L_sat = 3072, I_sat = 1024;
    std::vector<uint8_t> hw1p_s(I_sat * L_sat / 2, 0x35), hw1s_s(I_sat * L_sat / 32, 127);
    std::vector<uint8_t> hw2p_s(L_sat * I_sat / 2, 0x35), hw2s_s(L_sat * I_sat / 32, 127);
    uint8_t *dw1p_s, *dw1s_s, *dw2p_s, *dw2s_s;
    __nv_bfloat16 *d_lat_s, *d_inter_s;
    float *d_acc_s, *d_wts_s;
    int32_t *d_toks_s;
    GpuExpertGroup *d_grp_tc_s, *d_grp_ref_s;
    cudaMalloc(&dw1p_s, hw1p_s.size()); cudaMalloc(&dw1s_s, hw1s_s.size());
    cudaMalloc(&dw2p_s, hw2p_s.size()); cudaMalloc(&dw2s_s, hw2s_s.size());
    cudaMalloc(&d_lat_s, (size_t)T * L_sat * 2);
    cudaMalloc(&d_inter_s, (size_t)G_sat * T * I_sat * 2);
    cudaMalloc(&d_acc_s, (size_t)T * L_sat * 4);
    cudaMalloc(&d_toks_s, (size_t)G_sat * T * 4);
    cudaMalloc(&d_wts_s, (size_t)G_sat * T * 4);
    std::vector<int32_t> h_toks_s(G_sat * T);
    for (int i = 0; i < G_sat * T; ++i) h_toks_s[i] = i % T;
    std::vector<float> h_wts_s(G_sat * T, 0.125f);
    cudaMemcpy(dw1p_s, hw1p_s.data(), hw1p_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s_s, hw1s_s.data(), hw1s_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p_s, hw2p_s.data(), hw2p_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s_s, hw2s_s.data(), hw2s_s.size(), cudaMemcpyHostToDevice);
    cudaMemset(d_lat_s, 0x3C, (size_t)T * L_sat * 2);
    cudaMemcpy(d_toks_s, h_toks_s.data(), h_toks_s.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts_s, h_wts_s.data(), h_wts_s.size() * 4, cudaMemcpyHostToDevice);
    std::vector<GpuExpertGroup> v_tc_s, v_ref_s;
    for (int g = 0; g < G_sat; ++g) {
        v_tc_s.push_back(GpuExpertGroup{dw1p_s, dw1s_s, dw2p_s, dw2s_s, g * T, T});
        for (int off = 0; off < T; off += 8)
            v_ref_s.push_back(GpuExpertGroup{dw1p_s, dw1s_s, dw2p_s, dw2s_s, g * T + off, 8});
    }
    cudaMalloc(&d_grp_tc_s, v_tc_s.size() * sizeof(GpuExpertGroup));
    cudaMalloc(&d_grp_ref_s, v_ref_s.size() * sizeof(GpuExpertGroup));
    cudaMemcpy(d_grp_tc_s, v_tc_s.data(), v_tc_s.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp_ref_s, v_ref_s.data(), v_ref_s.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_ref_s, (int)v_ref_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, false);
    nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_tc_s, (int)v_tc_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, true);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);
    for (int it = 0; it < 5; ++it)
        nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_ref_s, (int)v_ref_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, false);
    cudaEventRecord(ev1);
    for (int it = 0; it < 5; ++it)
        nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_tc_s, (int)v_tc_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, true);
    cudaEventRecord(ev2);
    cudaEventSynchronize(ev2);
    float ref_ms = 0.0f, tc_ms = 0.0f;
    cudaEventElapsedTime(&ref_ms, ev0, ev1);
    cudaEventElapsedTime(&tc_ms, ev1, ev2);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
    cudaFree(dw1p_s); cudaFree(dw1s_s); cudaFree(dw2p_s); cudaFree(dw2s_s);
    cudaFree(d_lat_s); cudaFree(d_inter_s); cudaFree(d_acc_s); cudaFree(d_toks_s); cudaFree(d_wts_s);
    cudaFree(d_grp_tc_s); cudaFree(d_grp_ref_s);
    std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC (T=%d, L=%d, I=%d): cos=%.7f | 64x32-tok (L=3072,I=1024): ref=%.3fms tc=%.3fms (%.2fx)\n",
                T, L, I, cos_sim, ref_ms * 0.2f, tc_ms * 0.2f, ref_ms / (tc_ms + 1e-6f));

    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc_ref); cudaFree(d_acc_tc);
    cudaFree(d_toks); cudaFree(d_wts); cudaFree(d_grp);
    return cos_sim > 0.999;
}

static bool test_mmproj_cpu() {
    bool ok = true;
    auto check = [&](bool c, const char* what) { if (!c) { std::printf("[FAIL] mmproj cpu: %s\n", what); ok = false; } };
    NcMmprojConfig c;
    auto g = nc_image_geom(c, 512, 512);
    check(g.dst_w == 532 && g.rows == 19 && g.cols == 19 && g.tokens == 19 * 19 + 18, "512x512 -> 19x19, 379 rows");
    g = nc_image_geom(c, 1540, 1540);
    check(g.tokens == 55 * 55 + 54, "1540x1540 -> 3079 rows");
    g = nc_image_geom(c, 4032, 3024);
    check(g.dst_w == 1540 && g.dst_h == 1176 && g.tokens == 55 * 42 + 41, "4032x3024 -> 1540x1176");
    g = nc_image_geom(c, 8000, 6000);
    check(g.dst_w == 1540 && g.dst_h == 1176, "8000x6000 scaled to 1540 wide");
    g = nc_image_geom(c, 20, 12);
    check(g.dst_w == 28 && g.dst_h == 28 && g.tokens == 1, "20x12 -> one patch");
    std::vector<uint8_t> raw;
    std::string err;
    check(nc_decode_data_url("data:image/png;base64,aGVsbG8=", raw, err) && std::string(raw.begin(), raw.end()) == "hello", "base64 with padding");
    check(nc_decode_data_url("data:image/png;base64,aGVsbG8", raw, err) && raw.size() == 5, "base64 without padding");
    check(!nc_decode_data_url("https://example.com/a.png", raw, err), "remote URL refused");
    check(nc_decode_data_url("DATA:Image/PNG;BASE64,aGVsbG8=", raw, err) && raw.size() == 5, "scheme and type are case-insensitive");
    check(!nc_decode_data_url("data:text/plain;base64,aGVsbG8=", raw, err), "non-image media type refused");
    check(!nc_decode_data_url("data:image/png,hello", raw, err), "not base64 refused");
    check(!nc_decode_data_url("data:image/png;base64,aGV sbG8=", raw, err), "space in base64 refused");
    check(!nc_decode_data_url("data:image/png;base64,", raw, err), "empty data refused");
    std::vector<int> a(64), b(64), a2(64);
    nc_image_token_ids(0x1234, 64, a.data());
    nc_image_token_ids(0x1234, 64, a2.data());
    nc_image_token_ids(0x1235, 64, b.data());
    bool all_img = true, differ_all = true;
    for (int i = 0; i < 64; ++i) { all_img &= nc_is_image_token(a[(size_t)i]) && a[(size_t)i] > 0; differ_all &= a[(size_t)i] != b[(size_t)i]; }
    check(a == a2, "image ids are deterministic");
    check(all_img, "image ids are positive and above the vocabulary");
    check(differ_all, "two images differ in every row id");
    check(!nc_is_image_token(262143) && !nc_is_image_token(-1), "text ids are not image ids");
    // JPEG with an APP1 Exif block: orientation 6, little and big endian; none without the tag
    auto jpeg = [](bool le, int orient) {
        std::vector<uint8_t> t = le ? std::vector<uint8_t>{'I', 'I', 42, 0, 8, 0, 0, 0, 1, 0, 0x12, 0x01, 3, 0, 1, 0, 0, 0, (uint8_t)orient, 0, 0, 0}
                                    : std::vector<uint8_t>{'M', 'M', 0, 42, 0, 0, 0, 8, 0, 1, 0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, (uint8_t)orient, 0, 0};
        std::vector<uint8_t> j = {0xFF, 0xD8, 0xFF, 0xE1};
        const size_t len = 2 + 6 + t.size();
        j.push_back((uint8_t)(len >> 8)); j.push_back((uint8_t)len);
        for (char ch : std::string("Exif\0\0", 6)) j.push_back((uint8_t)ch);
        j.insert(j.end(), t.begin(), t.end());
        j.push_back(0xFF); j.push_back(0xDA);
        return j;
    };
    auto j1 = jpeg(true, 6), j2 = jpeg(false, 8);
    check(nc_jpeg_exif_orientation(j1.data(), j1.size()) == 6, "exif orientation 6 (little endian)");
    check(nc_jpeg_exif_orientation(j2.data(), j2.size()) == 8, "exif orientation 8 (big endian)");
    const uint8_t png[8] = {0x89, 'P', 'N', 'G', 13, 10, 26, 10};
    check(nc_jpeg_exif_orientation(png, 8) == 1, "no orientation for a PNG");
    // 3x2 image, pixel value = its index; orientation 6 (turn 90 degrees clockwise) -> 2x3
    std::vector<uint8_t> src(18), out;
    for (int i = 0; i < 6; ++i) src[(size_t)i * 3] = src[(size_t)i * 3 + 1] = src[(size_t)i * 3 + 2] = (uint8_t)i;
    nc_apply_orientation(src.data(), 3, 2, 6, out);
    // source rows: [0 1 2] / [3 4 5]; clockwise: rows [3 0] / [4 1] / [5 2]
    const uint8_t want6[6] = {3, 0, 4, 1, 5, 2};
    bool r6 = out.size() == 18;
    for (int i = 0; i < 6 && r6; ++i) r6 &= out[(size_t)i * 3] == want6[i];
    check(r6, "orientation 6 turns clockwise");
    nc_apply_orientation(src.data(), 3, 2, 8, out);
    const uint8_t want8[6] = {2, 5, 1, 4, 0, 3};
    bool r8 = out.size() == 18;
    for (int i = 0; i < 6 && r8; ++i) r8 &= out[(size_t)i * 3] == want8[i];
    check(r8, "orientation 8 turns counter-clockwise");
    nc_apply_orientation(src.data(), 3, 2, 3, out);
    bool r3 = true;
    for (int i = 0; i < 6; ++i) r3 &= out[(size_t)i * 3] == 5 - i;
    check(r3, "orientation 3 turns half way");
    std::printf("[%s] mmproj CPU parts (geometry, data URLs, image ids, EXIF orientation)\n", ok ? "PASS/CHECK" : "FAIL");
    return ok;
}

// A 24-bit BMP (bottom-up rows) of w x h, pixel (x, y) = f(x, y).
template <typename Fn>
static std::vector<uint8_t> make_bmp(int w, int h, Fn f) {
    const int row = (w * 3 + 3) & ~3;
    const uint32_t size = 54 + (uint32_t)row * h;
    std::vector<uint8_t> b(size, 0);
    auto u32 = [&](size_t o, uint32_t v) { for (int i = 0; i < 4; ++i) b[o + i] = (uint8_t)(v >> (8 * i)); };
    b[0] = 'B'; b[1] = 'M'; u32(2, size); u32(10, 54); u32(14, 40); u32(18, (uint32_t)w); u32(22, (uint32_t)h);
    b[26] = 1; b[28] = 24; u32(34, (uint32_t)row * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const auto px = f(x, y);
            uint8_t* d = &b[54 + (size_t)(h - 1 - y) * row + (size_t)x * 3];
            d[0] = px[2]; d[1] = px[1]; d[2] = px[0];
        }
    return b;
}

static bool test_mmproj_gguf() {
    NcMmprojEncoder enc;
    std::string err;
    NcImage none;
    none.file = make_bmp(4, 4, [](int, int) { return std::array<uint8_t, 3>{1, 2, 3}; });
    if (enc.inspect(none, err)) {
        std::printf("[FAIL] mmproj inspect should fail when unloaded\n");
        return false;
    }
    const char* mp = std::getenv("STRATA_TEST_MMPROJ");
    FILE* fp = (mp && mp[0]) ? std::fopen(mp, "rb") : nullptr;
    if (!fp) {
        std::printf("[PASS/CHECK] mmproj GGUF guard OK (STRATA_TEST_MMPROJ unset, skipped live encode)\n");
        return true;
    }
    std::fclose(fp);
    if (!enc.load(mp, 0, err)) {
        std::printf("[FAIL] mmproj load failed: %s\n", err.c_str());
        return false;
    }
    NcImage img;
    img.file = make_bmp(120, 70, [](int x, int y) { return std::array<uint8_t, 3>{(uint8_t)(x * 2), (uint8_t)(y * 3), (uint8_t)((x + y) & 255)}; });
    std::vector<uint16_t> out, out2;
    if (!enc.inspect(img, err) || !enc.prepare(img, err) || !enc.encode(img, out, nullptr, 0, nullptr, err)) {
        std::printf("[FAIL] mmproj encode (120x70) failed: %s\n", err.c_str());
        return false;
    }
    // the same image again, with a borrowed scratch that holds only part of the layout: the same rows
    const size_t need = enc.scratch_bytes(img.geom);
    void* scratch = nullptr;
    cudaMalloc(&scratch, need / 2);
    const bool ok2 = enc.encode(img, out2, scratch, need / 2, nullptr, err);
    cudaFree(scratch);
    // the same image read through the page cache instead of O_DIRECT: the same rows
    std::vector<uint16_t> out3;
    bool ok3 = false;
    {
        setenv("STRATA_MMPROJ_DIRECT", "0", 1);
        NcMmprojEncoder enc2;
        ok3 = enc2.load(mp, 0, err) && enc2.encode(img, out3, nullptr, 0, nullptr, err) && out3 == out;
        unsetenv("STRATA_MMPROJ_DIRECT");
        std::printf("[%s] mmproj page-cache reads give the same rows as O_DIRECT\n", ok3 ? "PASS/CHECK" : "FAIL");
    }
    const int toks = img.geom.tokens;   // 140x84 after alignment: 5 x 3 merged patches + 2 breaks
    const bool pass = ok2 && ok3 && toks == 5 * 3 + 2 && (int)out.size() == toks * 3072 && out == out2;
    std::printf("[%s] mmproj GGUF Pixtral (120x70 -> %d image rows, dim=%d, borrowed scratch gives the same rows: %s)\n",
                pass ? "PASS/CHECK" : "FAIL", toks, enc.config().projection_dim, ok2 && out == out2 ? "yes" : "no");
    return pass;
}

static bool test_dsa_indexer_tc_parity(int T = 256, int kv_len = 32768) {
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    if (cc_major < 8) {
        std::printf("[PASS/CHECK] DSA Indexer WMMA TC: skipped on sm_%d (< sm_80)\n", cc_major * 10);
        return true;
    }
    const int H = 4, D = 128, K = 2048;
    const int pos_start = kv_len - T;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> hq((size_t)T * H * D), hw((size_t)T * H), hk((size_t)kv_len * D);
    for (auto& v : hq) v = f32_to_bf16(dist(rng));
    for (auto& v : hw) v = f32_to_bf16(std::abs(dist(rng)) + 0.1f);
    for (auto& v : hk) v = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq, *dw, *dk;
    float* d_sc;
    int32_t *d_top_ref, *d_top_tc;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&d_sc, (size_t)T * kv_len * sizeof(float));
    cudaMalloc(&d_top_ref, (size_t)T * K * sizeof(int32_t));
    cudaMalloc(&d_top_tc, (size_t)T * K * sizeof(int32_t));
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_ref, pos_start, T, H, D, K, nullptr, nullptr, false);
    nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_tc,  pos_start, T, H, D, K, nullptr, nullptr, true);
    cudaDeviceSynchronize();

    std::vector<int32_t> href((size_t)T * K), htc((size_t)T * K);
    cudaMemcpy(href.data(), d_top_ref, href.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(htc.data(),  d_top_tc,  htc.size() * 4,  cudaMemcpyDeviceToHost);
    int mismatch = 0;
    for (int t = 0; t < T; ++t) {
        std::set<int32_t> sref(href.begin() + (size_t)t * K, href.begin() + (size_t)(t + 1) * K);
        for (int i = 0; i < K; ++i) {
            if (!sref.count(htc[(size_t)t * K + i])) mismatch++;
        }
    }

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    cudaEventRecord(e0);
    for (int it = 0; it < 5; ++it)
        nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_ref, pos_start, T, H, D, K, nullptr, nullptr, false);
    cudaEventRecord(e1);
    for (int it = 0; it < 5; ++it)
        nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_tc,  pos_start, T, H, D, K, nullptr, nullptr, true);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float ref_ms = 0, tc_ms = 0;
    cudaEventElapsedTime(&ref_ms, e0, e1);
    cudaEventElapsedTime(&tc_ms,  e1, e2);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(d_sc); cudaFree(d_top_ref); cudaFree(d_top_tc);

    bool pass = (mismatch <= T * 4);
    std::printf("[%s] DSA Indexer WMMA TC (T=%d, kv=%d, K=%d): mismatch=%d | ref=%.3fms tc=%.3fms (%.2fx)\n",
                pass ? "PASS/CHECK" : "FAIL", T, kv_len, K, mismatch, ref_ms * 0.2f, tc_ms * 0.2f, ref_ms / (tc_ms + 1e-6f));
    return pass;
}

static bool test_dense_bf16_prefill_cache() {
    if (!nc_device_has_bf16_tc(0)) {
        std::printf("[PASS/CHECK] Dense BF16 Prefill Cache: skipped on sm_%d (< sm_80)\n", nc_device_sm_version(0));
        return true;
    }
    const int M = 256, N = 3072, K = 3072;
    const size_t nsb = (size_t)N * (K / 256);
    std::vector<uint8_t> h_raw(nsb * 144, 0);
    for (size_t i = 0; i < nsb; ++i) {
        h_raw[i * 144 + 0] = 0x00; h_raw[i * 144 + 1] = 0x38; // d = 0.5
        h_raw[i * 144 + 4] = 0x11;
        h_raw[i * 144 + 16 + (i & 63)] = (uint8_t)(0x23 + (i & 15));
    }
    std::mt19937 rng(909);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> h_a((size_t)M * K);
    for (auto& v : h_a) v = f32_to_bf16(dist(rng));

    uint8_t* d_raw = nullptr;
    __nv_bfloat16 *d_a = nullptr, *d_c_deq = nullptr, *d_c_cache = nullptr, *d_scr = nullptr, *d_bf16 = nullptr;
    cudaMalloc(&d_raw, h_raw.size());
    cudaMalloc(&d_a, h_a.size() * 2);
    cudaMalloc(&d_c_deq, (size_t)M * N * 2);
    cudaMalloc(&d_c_cache, (size_t)M * N * 2);
    cudaMalloc(&d_scr, (size_t)N * K * 2);
    cudaMalloc(&d_bf16, (size_t)N * K * 2);
    cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice);

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    NcLinearWeight w;
    w.qtype = NcQuantType::Q4_K;
    w.raw = d_raw;
    w.N = N; w.K = K;

    nc_linear(cublas, d_a, w, d_c_deq, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    nc_cache_linear_bf16(w, d_bf16, nullptr);
    w.bf16 = d_bf16;
    nc_linear(cublas, d_a, w, d_c_cache, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaDeviceSynchronize();

    std::vector<uint16_t> h_deq((size_t)M * N), h_cache((size_t)M * N);
    cudaMemcpy(h_deq.data(), d_c_deq, h_deq.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cache.data(), d_c_cache, h_cache.size() * 2, cudaMemcpyDeviceToHost);
    int diff = 0;
    for (size_t i = 0; i < h_deq.size(); ++i) if (h_deq[i] != h_cache[i]) diff++;

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    w.bf16 = nullptr;
    cudaEventRecord(e0);
    for (int it = 0; it < 20; ++it)
        nc_linear(cublas, d_a, w, d_c_deq, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaEventRecord(e1);
    w.bf16 = d_bf16;
    for (int it = 0; it < 20; ++it)
        nc_linear(cublas, d_a, w, d_c_cache, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float ms_deq = 0, ms_cache = 0;
    cudaEventElapsedTime(&ms_deq, e0, e1);
    cudaEventElapsedTime(&ms_cache, e1, e2);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cublasDestroy(cublas);
    cudaFree(d_raw); cudaFree(d_a); cudaFree(d_c_deq); cudaFree(d_c_cache); cudaFree(d_scr); cudaFree(d_bf16);

    bool pass = (diff == 0);
    std::printf("[%s] Dense BF16 Prefill Cache (Q4_K M=%d N=%d K=%d): diff=%d | deq=%.3fms cached=%.3fms (%.2fx)\n",
                pass ? "PASS/CHECK" : "FAIL", M, N, K, diff, ms_deq / 20.0f, ms_cache / 20.0f, ms_deq / (ms_cache + 1e-6f));
    return pass;
}

// Default CPU expert pool size must come from the CPUs this process may use, not every online CPU (CPU only).
static bool test_auto_cpu_threads() {
    const int usable = nc_usable_cpu_count();
    const int auto_thr = nc_auto_cpu_threads();
    const int hc = static_cast<int>(std::thread::hardware_concurrency());
    bool ok = usable >= 1 && auto_thr >= 1 && auto_thr <= usable && (hc <= 0 || usable <= hc);
#if defined(__linux__)
    ok = ok && auto_thr <= std::max(1, usable - 3);
#endif
    CpuMxfp4Pool pool;   // num_threads = 0 -> auto
    ok = ok && pool.num_threads() == auto_thr;
    std::printf("[PASS/CHECK] Auto CPU threads: usable=%d of %d online -> pool=%d: %s\n",
                usable, hc, pool.num_threads(), ok ? "OK" : "FAIL");
    return ok;
}

// --peer-auto decision (no GPU needed): 2x RTX 3090, M.2 PCIe 4.0 x4 (~6.5 GB/s) vs Thunderbolt PCIe 3.0 x4 (~2.6 GB/s).
// MTP verify rollback (nc_rollback_copy): each descriptor gets exactly its history slot `accepted`, for aligned
// (uint4 path) and misaligned / odd-sized (byte path) buffers, every accepted index of a 6-slot history.
static bool test_rollback_copy() {
    const size_t sizes[4] = {4096, 1536, 1000, 786432};   // aligned, aligned, odd, the Nano SSM state
    const size_t offs[4]  = {0, 0, 3, 0};                  // the third one starts misaligned
    const int slots = 6;
    std::vector<uint8_t*> d_dst(4, nullptr), d_hist(4, nullptr);
    std::vector<NcRollbackDesc> descs(4);
    size_t max_b = 0;
    bool ok = true;
    for (int i = 0; i < 4; ++i) {
        ok = ok && cudaMalloc(&d_dst[i], sizes[i] + 16) == cudaSuccess && cudaMalloc(&d_hist[i], sizes[i] * slots + 16) == cudaSuccess;
        if (!ok) break;
        std::vector<uint8_t> h(sizes[i] * slots);
        for (size_t k = 0; k < h.size(); ++k) h[k] = (uint8_t)((k * 131u + (size_t)i * 17u) ^ (k >> 9));
        cudaMemcpy(d_hist[i] + offs[i], h.data(), h.size(), cudaMemcpyHostToDevice);
        cudaMemset(d_dst[i], 0xA5, sizes[i] + 16);
        descs[(size_t)i] = {d_dst[i] + offs[i], d_hist[i] + offs[i], (unsigned long long)sizes[i]};
        max_b = std::max(max_b, sizes[i]);
    }
    NcRollbackDesc* d_desc = nullptr;
    ok = ok && cudaMalloc(&d_desc, sizeof(NcRollbackDesc) * 4) == cudaSuccess &&
         cudaMemcpy(d_desc, descs.data(), sizeof(NcRollbackDesc) * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    for (int acc = 0; ok && acc < slots; ++acc) {
        nc_rollback_copy(d_desc, 4, acc, max_b, 0);
        ok = cudaDeviceSynchronize() == cudaSuccess;
        for (int i = 0; ok && i < 4; ++i) {
            std::vector<uint8_t> got(sizes[i] + 16), want(sizes[i]);
            cudaMemcpy(got.data(), d_dst[i], got.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(want.data(), d_hist[i] + offs[i] + (size_t)acc * sizes[i], sizes[i], cudaMemcpyDeviceToHost);
            ok = std::equal(want.begin(), want.end(), got.begin() + (ptrdiff_t)offs[i]);
            for (size_t k = 0; ok && k < offs[i]; ++k) ok = got[k] == 0xA5;                       // nothing before
            for (size_t k = offs[i] + sizes[i]; ok && k < got.size(); ++k) ok = got[k] == 0xA5;   // nothing after
        }
    }
    for (int i = 0; i < 4; ++i) { if (d_dst[i]) cudaFree(d_dst[i]); if (d_hist[i]) cudaFree(d_hist[i]); }
    if (d_desc) cudaFree(d_desc);
    std::printf("[PASS/CHECK] MTP rollback copy kernel (4 descriptors incl. misaligned/odd size, accepted 0..5): %s\n",
                ok ? "OK" : "FAIL");
    return ok;
}

// MTP / --lookup drafts must fit one verify chunk (drafts + 1 <= max_chunk); --chunk 1 means plain decode.
static bool test_max_verify_drafts() {
    const int cases[][3] = {   // requested, max_chunk, expected
        {3, 1, 0}, {5, 1, 0}, {3, 2, 1}, {3, 3, 2}, {3, 4, 3}, {5, 4, 3},
        {2, 256, 2}, {5, 256, 5}, {0, 256, 0}, {-1, 4, 0}, {3, 0, 0}};
    bool ok = true;
    for (const auto& c : cases) ok = ok && nc_max_verify_drafts(c[0], c[1]) == c[2];
    std::printf("[PASS/CHECK] MTP / lookup drafts clamped to one verify chunk (11 cases incl. --chunk 1): %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_peer_link_decision() {
    auto link = [](double gbs, double us, size_t mem = 24ull << 30, int sm = 86) {
        NcHostLink l; l.ok = true; l.h2d_gbs = gbs; l.d2h_small_us = us; l.total_mem = mem; l.sm_version = sm; return l;
    };
    const NcHostLink m2 = link(6.5, 18.0), tb = link(2.6, 30.0);
    bool ok = true;
    ok = ok && nc_peer_link_better(tb, m2);                        // eGPU primary, M.2 peer: swap
    ok = ok && !nc_peer_link_better(m2, tb);                       // already right
    ok = ok && !nc_peer_link_better(m2, m2);                       // equal links: keep
    ok = ok && nc_peer_link_better(link(4.0, 20.0), link(5.6, 22.0));    // exactly 1.4x bandwidth, exactly 1.1x latency
    ok = ok && !nc_peer_link_better(link(4.0, 20.0), link(5.59, 20.0));  // just under 1.4x
    ok = ok && !nc_peer_link_better(link(4.0, 20.0), link(8.0, 22.1));   // faster but latency over 1.1x
    NcHostLink bad = m2; bad.ok = false;
    ok = ok && !nc_peer_link_better(tb, bad) && !nc_peer_link_better(bad, m2);
    ok = ok && !nc_peer_link_better(tb, link(0.0, 18.0)) && !nc_peer_link_better(tb, link(std::nan(""), 18.0));
    ok = ok && nc_peer_swap_safe(tb, m2);                          // same SM and VRAM
    ok = ok && nc_peer_swap_safe(link(2.6, 30.0, 24ull << 30), link(6.5, 18.0, 23ull << 30));   // within 5%
    ok = ok && !nc_peer_swap_safe(link(2.6, 30.0, 16ull << 30), link(6.5, 18.0, 24ull << 30));  // VRAM differs
    ok = ok && !nc_peer_swap_safe(link(2.6, 30.0, 16ull << 30, 120), link(6.5, 18.0, 16ull << 30, 89));   // SM differs
    std::printf("[PASS/CHECK] --peer-auto link decision (better / keep / thresholds / invalid / swap guard): %s\n",
                ok ? "OK" : "FAIL");
    return ok;
}

static bool test_dsa_kv_quant_parity() {
    if (nc_kv_row_bytes(256, NcKvType::BF16) != 512 ||
        nc_kv_row_bytes(256, NcKvType::Q8_0) != 272 ||
        nc_kv_row_bytes(256, NcKvType::Q4_0) != 144) {
        std::printf("[FAIL] nc_kv_row_bytes mismatch\n");
        return false;
    }

    const int kv_len = 640;
    const int n_heads = 16;
    const int head_dim = 256;
    const int topk = 256;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    auto f32_to_bf16_u16 = [](float x) -> uint16_t {
        uint32_t u = 0; std::memcpy(&u, &x, 4);
        return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    };
    auto bf16_u16_to_f32 = [](uint16_t h) -> float {
        uint32_t u = static_cast<uint32_t>(h) << 16;
        float x = 0.0f; std::memcpy(&x, &u, 4); return x;
    };

    std::vector<uint16_t> h_k((size_t)kv_len * head_dim);
    std::vector<uint16_t> h_v((size_t)kv_len * head_dim);
    std::vector<uint16_t> h_q((size_t)n_heads * head_dim);
    for (auto& x : h_k) x = f32_to_bf16_u16(dist(rng));
    for (auto& x : h_v) x = f32_to_bf16_u16(dist(rng));
    for (auto& x : h_q) x = f32_to_bf16_u16(dist(rng));
    // Give 16 keys (even indices, present in sparse_idx) realistic alignment with the 16 Q heads
    for (int h = 0; h < n_heads; ++h) {
        int t_sig = ((h * 19) % (kv_len / 2)) * 2;
        for (int d = 0; d < head_dim; ++d) {
            float kv = bf16_u16_to_f32(h_k[(size_t)t_sig * head_dim + d]) + 0.8f * bf16_u16_to_f32(h_q[(size_t)h * head_dim + d]);
            h_k[(size_t)t_sig * head_dim + d] = f32_to_bf16_u16(kv);
        }
    }

    std::vector<int32_t> h_sparse(topk);
    for (int i = 0; i < topk; ++i) h_sparse[i] = (i * 2) % kv_len;

    void *d_k_in = nullptr, *d_v_in = nullptr, *d_q = nullptr, *d_sp = nullptr;
    void *d_k_bf16 = nullptr, *d_v_bf16 = nullptr;
    void *d_k_q8 = nullptr, *d_v_q8 = nullptr;
    void *d_k_q4 = nullptr, *d_v_q4 = nullptr;
    void *d_o_bf16 = nullptr, *d_o_q8 = nullptr, *d_o_q4 = nullptr;
    void *d_split_o = nullptr, *d_split_ml = nullptr;

    cudaMalloc(&d_k_in, h_k.size() * 2);
    cudaMalloc(&d_v_in, h_v.size() * 2);
    cudaMalloc(&d_q, h_q.size() * 2);
    cudaMalloc(&d_sp, h_sparse.size() * sizeof(int32_t));
    cudaMalloc(&d_k_bf16, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::BF16));
    cudaMalloc(&d_v_bf16, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::BF16));
    cudaMalloc(&d_k_q8, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q8_0));
    cudaMalloc(&d_v_q8, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q8_0));
    cudaMalloc(&d_k_q4, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q4_0));
    cudaMalloc(&d_v_q4, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q4_0));
    cudaMalloc(&d_o_bf16, h_q.size() * 2);
    cudaMalloc(&d_o_q8, h_q.size() * 2);
    cudaMalloc(&d_o_q4, h_q.size() * 2);
    cudaMalloc(&d_split_o, (size_t)n_heads * 32 * head_dim * sizeof(float));
    cudaMalloc(&d_split_ml, (size_t)n_heads * 32 * 2 * sizeof(float));

    cudaMemcpy(d_k_in, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_in, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sp, h_sparse.data(), h_sparse.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    // Append in two chunks (600 + 40) to exercise pos_start > 0
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_bf16, d_v_bf16, 0, 600, head_dim, 0, NcKvType::BF16);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_bf16, d_v_bf16, 600, 40, head_dim, 0, NcKvType::BF16);

    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_q8, d_v_q8, 0, 600, head_dim, 0, NcKvType::Q8_0);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_q8, d_v_q8, 600, 40, head_dim, 0, NcKvType::Q8_0);

    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_q4, d_v_q4, 0, 600, head_dim, 0, NcKvType::Q4_0);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_q4, d_v_q4, 600, 40, head_dim, 0, NcKvType::Q4_0);

    auto run_and_cos = [&](const int32_t* sp, double& cos_q8, double& cos_q4) {
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_bf16, d_v_bf16, sp, topk, (__nv_bfloat16*)d_o_bf16, (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::BF16);
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_q8,   d_v_q8,   sp, topk, (__nv_bfloat16*)d_o_q8,   (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::Q8_0);
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_q4,   d_v_q4,   sp, topk, (__nv_bfloat16*)d_o_q4,   (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::Q4_0);
        cudaDeviceSynchronize();

        std::vector<uint16_t> o_b(h_q.size()), o_8(h_q.size()), o_4(h_q.size());
        cudaMemcpy(o_b.data(), d_o_bf16, h_q.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_8.data(), d_o_q8,   h_q.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_4.data(), d_o_q4,   h_q.size() * 2, cudaMemcpyDeviceToHost);
        auto calc_cos = [&](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                double fa = bf16_u16_to_f32(a[i]), fb = bf16_u16_to_f32(b[i]);
                dot += fa * fb; na += fa * fa; nb += fb * fb;
            }
            return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
        };
        cos_q8 = calc_cos(o_b, o_8);
        cos_q4 = calc_cos(o_b, o_4);
    };

    double c8_dense = 0.0, c4_dense = 0.0, c8_sp = 0.0, c4_sp = 0.0;
    run_and_cos(nullptr, c8_dense, c4_dense);
    run_and_cos((const int32_t*)d_sp, c8_sp, c4_sp);

    cudaFree(d_k_in); cudaFree(d_v_in); cudaFree(d_q); cudaFree(d_sp);
    cudaFree(d_k_bf16); cudaFree(d_v_bf16);
    cudaFree(d_k_q8); cudaFree(d_v_q8);
    cudaFree(d_k_q4); cudaFree(d_v_q4);
    cudaFree(d_o_bf16); cudaFree(d_o_q8); cudaFree(d_o_q4);
    cudaFree(d_split_o); cudaFree(d_split_ml);

    bool pass = (c8_dense > 0.9995 && c4_dense > 0.985 && c8_sp > 0.9995 && c4_sp > 0.985);
    std::printf("[%s] DSA KV quant parity (dense: Q8_0 cos=%.6f, Q4_0 cos=%.6f | sparse: Q8_0 cos=%.6f, Q4_0 cos=%.6f)\n",
                pass ? "PASS/CHECK" : "FAIL", c8_dense, c4_dense, c8_sp, c4_sp);
    return pass;
}

// MTP speculative sampling (nc_sampling.hpp) must emit tokens distributed exactly as plain sampling with the same
// temperature / top_p / min_p / top_k. CPU only, fixed seeds.
static double ut_total_variation(const std::vector<double>& p, const std::vector<long>& cnt, long n) {
    double tv = 0.0;
    for (size_t i = 0; i < p.size(); ++i) tv += std::fabs((double)cnt[i] / (double)n - p[i]);
    return 0.5 * tv;
}

// Broken scores (not a number, infinite) are never drawn, wherever they are, and don't change the chances of the others.
static bool test_sampling_broken_scores() {
    const int V = 1000;
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    std::vector<float> lg((size_t)V, -20.0f);
    lg[7] = 5.0f; lg[8] = 4.0f; lg[900] = 3.0f;
    const std::vector<float> good = lg;
    lg[0] = nan; lg[1] = inf; lg[2] = -inf; lg[500] = nan; lg[999] = inf;
    bool ok = nc_argmax_logits(lg.data(), V) == 7;
    for (const NcSamplingParams sp : {NcSamplingParams{1.0f, 1.0f, 0.005f, 0}, NcSamplingParams{1.0f, 0.95f, 0.0f, 50}, NcSamplingParams{0.0f, 1.0f, 0.005f, 0}}) {
        NcSamplingDist a, b;
        nc_sampling_dist(lg.data(), V, sp, a);
        nc_sampling_dist(good.data(), V, sp, b);
        ok &= a.ids.size() <= b.ids.size() && std::isfinite(a.total) && a.total > 0.0;
        for (size_t i = 0; i < std::min<size_t>(3, a.ids.size()); ++i) ok &= a.ids[i] == b.ids[i] && std::fabs(a.w[i] - b.w[i]) < 1e-6;
        for (int id : a.ids) ok &= id > 2 && id != 500 && id != 999;
    }
    const std::vector<float> none((size_t)V, nan);   // nothing usable: some token, and no endless loop or crash
    NcSamplingDist d;
    nc_sampling_dist(none.data(), V, {1.0f, 1.0f, 0.005f, 0}, d);
    ok &= d.greedy && d.ids.size() == 1 && d.ids[0] == 0;
    std::printf("[%s] sampling: broken scores are never drawn\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_mtp_spec_sampling_single_step() {
    const int V = 64;
    const long N = 400000;
    const NcSamplingParams cfgs[4] = {{1.0f, 1.0f, 0.005f, 0}, {0.7f, 0.9f, 0.0f, 20},
                                      {1.3f, 0.95f, 0.05f, 0}, {1.0f, 1.0f, 0.0f, 0}};
    std::mt19937_64 rng(12345);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    bool ok = true;
    int cases = 0;
    double worst_tv = 0.0, worst_tv_plain = 0.0, worst_acc_err = 0.0;
    for (int trial = 0; trial < 3; ++trial) {
        std::vector<float> lg((size_t)V);
        for (auto& x : lg) x = nd(rng);
        for (const auto& sp : cfgs) {
            NcSamplingDist d;
            nc_sampling_dist(lg.data(), V, sp, d);
            std::vector<double> p((size_t)V, 0.0);
            for (size_t i = 0; i < d.ids.size(); ++i) p[(size_t)d.ids[i]] = d.w[i] / d.total;
            int outside = -1;   // a token the filters removed: must always be rejected
            for (int t = 0; t < V && outside < 0; ++t) if (p[(size_t)t] == 0.0) outside = t;
            const int drafts[3] = {d.ids[0], d.ids[d.ids.size() / 2], outside};
            for (int draft : drafts) {
                if (draft < 0) continue;
                std::vector<long> cnt((size_t)V, 0), cnt_plain((size_t)V, 0);
                long acc = 0;
                for (long n = 0; n < N; ++n) {
                    bool a = false;
                    cnt[(size_t)nc_spec_accept_or_resample(d, draft, rng, a)]++;
                    acc += a;
                    cnt_plain[(size_t)nc_sample_dist(d, rng)]++;
                }
                long leaked = 0;
                for (int t = 0; t < V; ++t) if (p[(size_t)t] == 0.0) leaked += cnt[(size_t)t];
                const double tv = ut_total_variation(p, cnt, N);
                const double tv_plain = ut_total_variation(p, cnt_plain, N);
                const double acc_err = std::fabs((double)acc / (double)N - p[(size_t)draft]);
                worst_tv = std::max(worst_tv, tv);
                worst_tv_plain = std::max(worst_tv_plain, tv_plain);
                worst_acc_err = std::max(worst_acc_err, acc_err);
                if (!(tv < 0.006) || leaked != 0 || !(acc_err < 0.004)) ok = false;
                ++cases;
            }
        }
    }
    std::printf("[PASS/CHECK] MTP speculative sampling, one step (%d cases x %ld draws): max TV %.5f (plain sampling %.5f), "
                "max |accept rate - p(draft)| %.5f: %s\n", cases, N, worst_tv, worst_tv_plain, worst_acc_err, ok ? "OK" : "FAIL");
    return ok;
}

// Whole draft chains through nc_spec_verify_drafts on a toy model: the joint distribution of the first three emitted
// tokens must equal the product of the target conditionals, whatever the draft depth.
static bool test_mtp_spec_sampling_chain() {
    const int V = 8, L = 3;
    const long N = 1000000;
    const NcSamplingParams sp{0.8f, 0.95f, 0.02f, 0};
    auto mix = [](uint64_t x) {   // splitmix64 finalizer
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    };
    auto ctx_hash = [&](const std::vector<int>& ctx) {
        uint64_t h = 0x243F6A8885A308D3ull;
        for (int t : ctx) h = mix(h ^ (uint64_t)(t + 1));
        return h;
    };
    auto toy_logits = [&](const std::vector<int>& ctx, std::vector<float>& out) {   // logits in [-3, 3)
        uint64_t h = ctx_hash(ctx);
        out.resize((size_t)V);
        for (auto& x : out) { h = mix(h); x = (float)((double)(h >> 11) * 0x1.0p-53 * 6.0 - 3.0); }
    };
    auto toy_draft = [&](const std::vector<int>& ctx) {   // deterministic drafter: usually the argmax, sometimes not
        std::vector<float> lg;
        toy_logits(ctx, lg);
        const uint64_t h = ctx_hash(ctx) >> 7;
        return (h % 3 == 0) ? (int)((h >> 3) % V) : nc_argmax_logits(lg.data(), V);
    };
    std::vector<double> p_ref((size_t)V * V * V, 0.0);
    {
        std::vector<float> lg;
        NcSamplingDist d0, d1, d2;
        toy_logits({}, lg);
        nc_sampling_dist(lg.data(), V, sp, d0);
        for (size_t a = 0; a < d0.ids.size(); ++a) {
            toy_logits({d0.ids[a]}, lg);
            nc_sampling_dist(lg.data(), V, sp, d1);
            for (size_t b = 0; b < d1.ids.size(); ++b) {
                toy_logits({d0.ids[a], d1.ids[b]}, lg);
                nc_sampling_dist(lg.data(), V, sp, d2);
                for (size_t c = 0; c < d2.ids.size(); ++c) {
                    p_ref[((size_t)d0.ids[a] * V + (size_t)d1.ids[b]) * V + (size_t)d2.ids[c]] =
                        (d0.w[a] / d0.total) * (d1.w[b] / d1.total) * (d2.w[c] / d2.total);
                }
            }
        }
    }
    bool ok = true;
    std::mt19937_64 rng(777);
    for (int depth = 0; depth <= 3; ++depth) {   // depth 0: no drafts, i.e. plain sampling (the control)
        std::vector<long> cnt(p_ref.size(), 0);
        long drafted = 0, accepted = 0;
        bool depth_ok = true;
        std::vector<int> out, drafts, step, ctx;
        std::vector<std::vector<float>> rows;
        for (long n = 0; n < N; ++n) {
            out.clear();
            while ((int)out.size() < L) {
                drafts.clear();
                ctx = out;
                for (int k = 0; k < depth; ++k) { drafts.push_back(toy_draft(ctx)); ctx.push_back(drafts.back()); }
                rows.assign((size_t)depth + 1, {});
                auto target = [&](int i) -> const float* {
                    std::vector<int> c = out;
                    c.insert(c.end(), drafts.begin(), drafts.begin() + i);
                    toy_logits(c, rows[(size_t)i]);
                    return rows[(size_t)i].data();
                };
                step.clear();
                const int acc = nc_spec_verify_drafts(drafts, V, sp, target, rng, step);
                if (acc < 0 || (int)step.size() != acc + 1) { depth_ok = false; break; }
                drafted += depth;
                accepted += acc;
                out.insert(out.end(), step.begin(), step.end());
            }
            if (!depth_ok) break;
            cnt[((size_t)out[0] * V + (size_t)out[1]) * V + (size_t)out[2]]++;
        }
        long leaked = 0;
        for (size_t i = 0; i < p_ref.size(); ++i) if (p_ref[i] == 0.0) leaked += cnt[i];
        const double tv = ut_total_variation(p_ref, cnt, N);
        depth_ok = depth_ok && tv < 0.01 && leaked == 0;
        ok &= depth_ok;
        std::printf("[PASS/CHECK] MTP speculative sampling, draft chains depth %d (%ld x %d tokens): TV %.5f over %zu "
                    "outcomes, accept %.1f%%: %s\n", depth, N, L, tv, p_ref.size(),
                    100.0 * (double)accepted / (double)std::max(1L, drafted), depth_ok ? "OK" : "FAIL");
    }
    return ok;
}

static bool test_tekken_consecutive_turns() {
    using Msg = TekkenTokenizer::ChatMessage;
    using TC  = TekkenTokenizer::ToolCall;
    std::vector<Msg> in = {
        {"system", "sys", "", {}},
        {"user", "x", "", {}},
        {"user", "y", "", {}},
        {"user", "", "", {}},
        {"assistant", "a", "think1", {}},
        {"assistant", "b", "", {TC{"f", "{}"}}},
        {"tool", "res1", "", {}},
        {"tool", "res2", "", {}},
    };
    auto out = TekkenTokenizer::normalize_v15_messages(in);
    bool pass = (out.size() == 4) &&
                (out[0].role == "user" && out[0].content == "x\n\ny") &&
                (out[1].role == "assistant" && out[1].content == "a\n\nb" &&
                 out[1].reasoning_content == "think1" && out[1].tool_calls.size() == 1 &&
                 out[1].tool_calls[0].name == "f") &&
                (out[2].role == "tool" && out[2].content == "res1") &&
                (out[3].role == "tool" && out[3].content == "res2");
    std::printf("[%s] Tekken v15 consecutive user/assistant normalization (8->4 turns)\n",
                pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

static bool test_tekken_available_tools_placement() {
    using Msg = TekkenTokenizer::ChatMessage;
    TekkenTokenizer tok;
    const std::string tools_json = "[{\"type\":\"function\"}]";
    auto idx_of = [](const std::vector<int>& v, int id) -> ptrdiff_t {
        auto it = std::find(v.begin(), v.end(), id);
        return it == v.end() ? -1 : (it - v.begin());
    };

    // 1. System + tools: [SYSTEM_PROMPT]...[/SYSTEM_PROMPT][AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS][MODEL_SETTINGS]...
    std::vector<Msg> both = {
        {"system", "Be brief", "", {}},
        {"user", "Hi", "", {}},
    };
    auto ids_both = tok.encode_chat_v15_messages(both, "low", tools_json);
    const ptrdiff_t p_sys = idx_of(ids_both, TekkenTokenizer::ID_SYS);
    const ptrdiff_t p_sys_end = idx_of(ids_both, TekkenTokenizer::ID_SYS_END);
    const ptrdiff_t p_tools = idx_of(ids_both, TekkenTokenizer::ID_AVAIL_TOOLS);
    const ptrdiff_t p_tools_end = idx_of(ids_both, TekkenTokenizer::ID_AVAIL_TOOLS_END);
    const ptrdiff_t p_settings = idx_of(ids_both, TekkenTokenizer::ID_SETTINGS);
    bool pass = (p_sys == 1) && (p_sys_end > p_sys) &&
                (p_tools == p_sys_end + 1) && (p_tools_end > p_tools) &&
                (p_settings == p_tools_end + 1);

    // 2. Tools without system: no [SYSTEM_PROMPT] wrapper, [AVAILABLE_TOOLS] directly after BOS
    std::vector<Msg> tools_only = {{"user", "Hi", "", {}}};
    auto ids_only = tok.encode_chat_v15_messages(tools_only, "low", tools_json);
    pass &= (idx_of(ids_only, TekkenTokenizer::ID_SYS) == -1) &&
            (idx_of(ids_only, TekkenTokenizer::ID_SYS_END) == -1) &&
            (idx_of(ids_only, TekkenTokenizer::ID_AVAIL_TOOLS) == 1) &&
            (idx_of(ids_only, TekkenTokenizer::ID_SETTINGS) == idx_of(ids_only, TekkenTokenizer::ID_AVAIL_TOOLS_END) + 1);

    std::printf("[%s] Tekken v15 [AVAILABLE_TOOLS] placed after [/SYSTEM_PROMPT] before [MODEL_SETTINGS]\n",
                pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

static bool test_f32_to_bf16_cpu() {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-25.0f, 25.0f);
    const size_t N = 1029; // non-multiple of 8 to test scalar tail too
    std::vector<float> src(N);
    for (size_t i = 0; i < N; ++i) src[i] = dist(rng);
    // Inject edge cases: 0, -0, ties, inf, -inf, NaN
    src[0] = 0.0f;
    src[1] = -0.0f;
    uint32_t tie_even = 0x3F808000u; std::memcpy(&src[2], &tie_even, 4);
    uint32_t tie_odd  = 0x3F818000u; std::memcpy(&src[3], &tie_odd, 4);
    src[4] = std::numeric_limits<float>::infinity();
    src[5] = -std::numeric_limits<float>::infinity();
    src[6] = std::numeric_limits<float>::quiet_NaN();

    std::vector<uint16_t> dst(N, 0);
    nc_f32_to_bf16_cpu(src.data(), dst.data(), N);
    int bad = 0;
    for (size_t i = 0; i < N; ++i) {
        uint32_t u = 0; std::memcpy(&u, &src[i], 4);
        uint16_t ref = ((u & 0x7FFFFFFFu) > 0x7F800000u)
                       ? static_cast<uint16_t>((u >> 16) | 0x0040u)
                       : static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        if (dst[i] != ref) ++bad;
    }
    bool pass = (bad == 0);
    std::printf("[%s] AVX2 f32->bf16 CPU staging parity (N=%zu): bad=%d\n",
                pass ? "PASS/CHECK" : "FAIL", N, bad);
    return pass;
}

static bool test_prefill_bf16_f16_linear() {
    const int M = 8, N = 128, K = 256;
    std::mt19937 rng(202612);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> h_a(M * K), h_w_bf16(N * K), h_w_f16(N * K);
    std::vector<float> ref_bf16(M * N, 0.0f), ref_f16(M * N, 0.0f);
    for (auto& x : h_a) x = f32_to_bf16(nd(rng));
    for (int i = 0; i < N * K; ++i) {
        float v = nd(rng);
        h_w_bf16[i] = f32_to_bf16(v);
        h_w_f16[i] = ut_f32_to_f16(v);
    }
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double sb = 0.0, sf = 0.0;
            for (int k = 0; k < K; ++k) {
                double a = bf16_to_f32(h_a[m * K + k]);
                sb += a * bf16_to_f32(h_w_bf16[n * K + k]);
                sf += a * nc_dq::fp16_to_f32(h_w_f16[n * K + k]);
            }
            ref_bf16[m * N + n] = (float)sb;
            ref_f16[m * N + n]  = (float)sf;
        }
    }

    cublasHandle_t handle = nullptr;
    cublasCreate(&handle);
    const size_t scr_elems = ((size_t)N * K + (size_t)M * (K + N)) * 2u;
    __nv_bfloat16 *da = nullptr, *dw_bf16 = nullptr, *dc_bf16 = nullptr, *dscr = nullptr;
    uint8_t* dw_f16 = nullptr;
    float* dc_f32 = nullptr;
    cudaMalloc(&da, M * K * 2);
    cudaMalloc(&dw_bf16, N * K * 2);
    cudaMalloc(&dw_f16, N * K * 2);
    cudaMalloc(&dc_bf16, M * N * 2);
    cudaMalloc(&dc_f32, M * N * 4);
    cudaMalloc(&dscr, scr_elems * 2);
    cudaMemcpy(da, h_a.data(), M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw_bf16, h_w_bf16.data(), N * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw_f16, h_w_f16.data(), N * K * 2, cudaMemcpyHostToDevice);

    auto cos_f32 = [&](const std::vector<float>& ref) -> double {
        std::vector<float> got(M * N);
        cudaMemcpy(got.data(), dc_f32, M * N * 4, cudaMemcpyDeviceToHost);
        double d = 0, na = 0, nb = 0;
        for (int i = 0; i < M * N; ++i) { d += got[i] * ref[i]; na += got[i] * got[i]; nb += ref[i] * ref[i]; }
        return d / (std::sqrt(na * nb) + 1e-12);
    };
    auto cos_bf16 = [&](const std::vector<float>& ref) -> double {
        std::vector<uint16_t> got(M * N);
        cudaMemcpy(got.data(), dc_bf16, M * N * 2, cudaMemcpyDeviceToHost);
        double d = 0, na = 0, nb = 0;
        for (int i = 0; i < M * N; ++i) { float v = bf16_to_f32(got[i]); d += v * ref[i]; na += v * v; nb += ref[i] * ref[i]; }
        return d / (std::sqrt(na * nb) + 1e-12);
    };

    NcLinearWeight wb{}; wb.qtype = NcQuantType::BF16; wb.bf16 = dw_bf16; wb.N = N; wb.K = K;
    nc_linear(handle, da, wb, dc_bf16, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    nc_linear_f32(handle, da, wb, dc_f32, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    cudaDeviceSynchronize();
    double cb_b = cos_bf16(ref_bf16), cb_f = cos_f32(ref_bf16);

    NcLinearWeight wf{}; wf.qtype = NcQuantType::F16; wf.raw = dw_f16; wf.N = N; wf.K = K;
    nc_linear(handle, da, wf, dc_bf16, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    nc_linear_f32(handle, da, wf, dc_f32, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    cudaDeviceSynchronize();
    double cf_b = cos_bf16(ref_f16), cf_f = cos_f32(ref_f16);

    cudaFree(da); cudaFree(dw_bf16); cudaFree(dw_f16); cudaFree(dc_bf16); cudaFree(dc_f32); cudaFree(dscr);
    cublasDestroy(handle);
    bool pass = (cb_b > 0.9999) && (cb_f > 0.99999) && (cf_b > 0.9999) && (cf_f > 0.99999);
    std::printf("[%s] Prefill Linear BF16/F16 (M=%d): BF16(bf16=%.7f f32=%.7f) F16(bf16=%.7f f32=%.7f)\n",
                pass ? "PASS/CHECK" : "FAIL", M, cb_b, cb_f, cf_b, cf_f);
    return pass;
}

static bool test_http_json_escape_utf8() {
    // Valid ASCII, 2-byte (é), 3-byte (€), 4-byte (😀), plus invalid/truncated bytes (0x9c, 0xc5)
    std::string raw = "hi \xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80 ";
    raw.push_back((char)0x9C);
    raw.push_back((char)0xC5);
    std::string esc = http_detail::json_escape(raw);
    std::string expected = "hi \xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80 \xEF\xBF\xBD\xEF\xBF\xBD";
    bool pass = (esc == expected);
    std::printf("[%s] HTTP json_escape UTF-8 sanitization (valid + 0x9c/0xc5)\n",
                pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

static bool test_gdp_wy_prefill_parity() {
    const int H = 24, dk = 128, dv = 64, hh = 3;
    const float decay_lb = -0.35f;
    bool ok = true;

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    const size_t ws_bytes = nc_gdp_wy_workspace_bytes(128, H);
    void* d_ws = nullptr;
    cudaMalloc(&d_ws, ws_bytes);

    for (int mode = 0; mode < 2; ++mode) {
        const bool is_gguf = (mode == 1);
        const int T = (mode == 0) ? 96 : 77; // test both exact multiple of 32 and partial tail chunk
        std::mt19937 rng(77700 + mode);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        auto rand_bf16 = [&](size_t n) {
            std::vector<uint16_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
            return v;
        };
        auto hq   = rand_bf16((size_t)T * H * dk);
        auto hk   = rand_bf16((size_t)T * H * hh * dk);
        auto hv   = rand_bf16((size_t)T * H * hh * dv);
        auto hdec = rand_bf16((size_t)T * H);
        auto hbet = rand_bf16((size_t)T * H * hh);
        std::vector<float> hA(H), hdt(H), hssm0((size_t)H * dv * dk);
        for (int h = 0; h < H; ++h) {
            float alog = -0.6f + 0.08f * h;
            hA[h]  = is_gguf ? -std::exp(alog) : alog;
            hdt[h] = -0.8f + 0.04f * h;
        }
        for (auto& x : hssm0) x = nd(rng) * 0.25f;

        __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *do_ref, *do_wy;
        float *dA, *ddt, *ds_ref, *ds_wy;
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
        cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2);
        cudaMalloc(&do_ref, (size_t)T * H * dv * 2); cudaMalloc(&do_wy, (size_t)T * H * dv * 2);
        cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4);
        cudaMalloc(&ds_ref, hssm0.size() * 4); cudaMalloc(&ds_wy, hssm0.size() * 4);

        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds_ref, hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds_wy,  hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);

        nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, ds_ref, do_ref,
                          T, H, dk, dv, hh, decay_lb, nullptr, nullptr, is_gguf, is_gguf);
        bool ran = nc_gdp_wy_prefill(cublas, d_ws, ws_bytes, dq, dkp, dvp, ddec, dbet,
                                     dA, ddt, ds_wy, do_wy, T, H, decay_lb, nullptr, is_gguf, is_gguf);
        cudaDeviceSynchronize();

        std::vector<uint16_t> ho_ref((size_t)T * H * dv), ho_wy((size_t)T * H * dv);
        std::vector<float> hs_ref(hssm0.size()), hs_wy(hssm0.size());
        cudaMemcpy(ho_ref.data(), do_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ho_wy.data(),  do_wy,  ho_wy.size() * 2,  cudaMemcpyDeviceToHost);
        cudaMemcpy(hs_ref.data(), ds_ref, hs_ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hs_wy.data(),  ds_wy,  hs_wy.size() * 4,  cudaMemcpyDeviceToHost);

        double o_dot = 0, o_na = 0, o_nb = 0, o_max = 0;
        for (size_t i = 0; i < ho_ref.size(); ++i) {
            double a = bf16_to_f32(ho_ref[i]), b = bf16_to_f32(ho_wy[i]);
            o_dot += a * b; o_na += a * a; o_nb += b * b;
            o_max = std::max(o_max, std::abs(a - b));
        }
        double o_cos = o_dot / (std::sqrt(o_na * o_nb) + 1e-12);

        double s_dot = 0, s_na = 0, s_nb = 0, s_max = 0;
        for (size_t i = 0; i < hs_ref.size(); ++i) {
            double a = hs_ref[i], b = hs_wy[i];
            s_dot += a * b; s_na += a * a; s_nb += b * b;
            s_max = std::max(s_max, std::abs(a - b));
        }
        double s_cos = s_dot / (std::sqrt(s_na * s_nb) + 1e-12);
        bool pass = ran && o_cos > 0.99999 && s_cos > 0.99999 && o_max < 2e-2 && s_max < 2e-3;
        std::printf("[%s] GDP WY Chunked Prefill (%s, T=%d): out_cos=%.7f max=%.5f | ssm_cos=%.7f max=%.6f\n",
                    pass ? "PASS/CHECK" : "FAIL", is_gguf ? "GGUF" : "ST", T, o_cos, o_max, s_cos, s_max);
        ok &= pass;

        if (mode == 0) {
            // Timing check on T=256 (standard prefill chunk)
            const int Tb = 256;
            __nv_bfloat16 *bq, *bk, *bv, *bdec, *bbet, *bo;
            cudaMalloc(&bq, (size_t)Tb * H * dk * 2);
            cudaMalloc(&bk, (size_t)Tb * H * hh * dk * 2);
            cudaMalloc(&bv, (size_t)Tb * H * hh * dv * 2);
            cudaMalloc(&bdec, (size_t)Tb * H * 2);
            cudaMalloc(&bbet, (size_t)Tb * H * hh * 2);
            cudaMalloc(&bo, (size_t)Tb * H * dv * 2);
            cudaMemset(bq, 0x3C, (size_t)Tb * H * dk * 2);
            cudaMemset(bk, 0x3C, (size_t)Tb * H * hh * dk * 2);
            cudaMemset(bv, 0x3C, (size_t)Tb * H * hh * dv * 2);
            cudaMemset(bdec, 0, (size_t)Tb * H * 2);
            cudaMemset(bbet, 0, (size_t)Tb * H * hh * 2);
            nc_gdp_recurrence(bq, bk, bv, bdec, bbet, dA, ddt, ds_ref, bo, Tb, H, dk, dv, hh, decay_lb, nullptr);
            nc_gdp_wy_prefill(cublas, d_ws, ws_bytes, bq, bk, bv, bdec, bbet, dA, ddt, ds_wy, bo, Tb, H, decay_lb, nullptr);
            cudaDeviceSynchronize();
            cudaEvent_t e0, e1, e2;
            cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
            cudaEventRecord(e0);
            for (int it = 0; it < 5; ++it)
                nc_gdp_recurrence(bq, bk, bv, bdec, bbet, dA, ddt, ds_ref, bo, Tb, H, dk, dv, hh, decay_lb, nullptr);
            cudaEventRecord(e1);
            for (int it = 0; it < 5; ++it)
                nc_gdp_wy_prefill(cublas, d_ws, ws_bytes, bq, bk, bv, bdec, bbet, dA, ddt, ds_wy, bo, Tb, H, decay_lb, nullptr);
            cudaEventRecord(e2);
            cudaEventSynchronize(e2);
            float ms_ref = 0.0f, ms_wy = 0.0f;
            cudaEventElapsedTime(&ms_ref, e0, e1);
            cudaEventElapsedTime(&ms_wy,  e1, e2);
            std::printf("[BENCH] GDP Prefill (T=%d, H=%d): seq=%.3fms wy=%.3fms (%.2fx)\n",
                        Tb, H, ms_ref * 0.2f, ms_wy * 0.2f, ms_ref / (ms_wy + 1e-6f));
            cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
            cudaFree(bq); cudaFree(bk); cudaFree(bv); cudaFree(bdec); cudaFree(bbet); cudaFree(bo);
        }

        cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet);
        cudaFree(do_ref); cudaFree(do_wy); cudaFree(dA); cudaFree(ddt); cudaFree(ds_ref); cudaFree(ds_wy);
    }

    cudaFree(d_ws);
    cublasDestroy(cublas);
    return ok;
}

static bool test_mqa_tiled_tc_parity() {
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    if (cc_major < 8) {
        std::printf("[PASS/CHECK] MQA Tiled MMA TC Prefill: skipped on sm_%d (< sm_80)\n", cc_major * 10);
        return true;
    }

    bool ok = true;
    const int D = 256, topk = 2048;
    struct Case { int T; int pos_start; int H; bool sparse; const char* tag; NcKvType ty = NcKvType::BF16; float qs = 0.6f; bool holes = false; };
    const Case cases[] = {
        {64,  2048, 16, false, "dense-H16"},
        {64,  1024, 32, false, "dense-H32"},
        {64,  4096, 16, true,  "sparse-H16"},
        {256, 32768, 16, true, "sparse-H16-int8", NcKvType::Q8_0},
        {256, 32768, 16, true, "sparse-H16-int8-peaked", NcKvType::Q8_0, 12.0f},
        {100, 4096, 16, true,  "sparse-H16-int8-holes", NcKvType::Q8_0, 4.0f, true},
    };
    for (const auto& tc : cases) {
        const int kv_len = tc.pos_start + tc.T;
        std::mt19937 rng(88800 + tc.H + (tc.sparse ? 100 : 0));
        std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
        std::vector<uint16_t> hq((size_t)tc.T * tc.H * D);
        std::vector<uint16_t> hk((size_t)kv_len * D);
        std::vector<uint16_t> hv((size_t)kv_len * D);
        for (auto& x : hq) x = f32_to_bf16(dist(rng) * (tc.qs / 0.6f));
        for (auto& x : hk) x = f32_to_bf16(dist(rng));
        for (auto& x : hv) x = f32_to_bf16(dist(rng));
        std::vector<int32_t> hsp;
        if (tc.sparse) {
            hsp.resize((size_t)tc.T * topk);
            for (int t = 0; t < tc.T; ++t) {
                const int max_p = tc.pos_start + t;
                for (int i = 0; i < topk; ++i) {
                    hsp[(size_t)t * topk + i] = tc.ty == NcKvType::Q8_0 ? (int32_t)(((int64_t)i * 7919 + t * 31) % (max_p + 1)) : (i * 2) % (max_p + 1);
                    if (tc.holes && (i % 5 == 3 || i > 1500 + t)) hsp[(size_t)t * topk + i] = -1;
                }
            }
        }

        __nv_bfloat16 *dq, *dk, *dv, *do_ref, *do_tc;
        int32_t* dsp = nullptr;
        float *dso, *dsml;
        cudaMalloc(&dq, hq.size() * 2);
        cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&dv, hv.size() * 2);
        cudaMalloc(&do_ref, hq.size() * 2);
        cudaMalloc(&do_tc,  hq.size() * 2);
        cudaMalloc(&dso, (size_t)tc.H * 32 * D * 4);
        cudaMalloc(&dsml, (size_t)tc.H * 32 * 2 * 4);
        if (tc.sparse) {
            cudaMalloc(&dsp, hsp.size() * 4);
            cudaMemcpy(dsp, hsp.data(), hsp.size() * 4, cudaMemcpyHostToDevice);
        }
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        void *ck = dk, *cv = dv;
        if (tc.ty == NcKvType::Q8_0) {
            cudaMalloc(&ck, (size_t)kv_len * 272); cudaMalloc(&cv, (size_t)kv_len * 272);
            nc_kv_cache_append(dk, dv, ck, cv, 0, kv_len, D, nullptr, tc.ty);
        }

        nc_mqa_attention(dq, ck, cv, dsp, topk, do_ref, dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, tc.ty, false);
        nc_mqa_attention(dq, ck, cv, dsp, topk, do_tc,  dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, tc.ty, true);
        cudaDeviceSynchronize();

        std::vector<uint16_t> ho_ref(hq.size()), ho_tc(hq.size());
        cudaMemcpy(ho_ref.data(), do_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ho_tc.data(),  do_tc,  ho_tc.size() * 2,  cudaMemcpyDeviceToHost);

        double dot = 0, na = 0, nb = 0, max_d = 0;
        for (size_t i = 0; i < ho_ref.size(); ++i) {
            double a = bf16_to_f32(ho_ref[i]), b = bf16_to_f32(ho_tc[i]);
            dot += a * b; na += a * a; nb += b * b;
            max_d = std::max(max_d, std::abs(a - b));
        }
        double cos_s = dot / (std::sqrt(na * nb) + 1e-12);

        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
        cudaEventRecord(e0);
        for (int it = 0; it < 5; ++it)
            nc_mqa_attention(dq, ck, cv, dsp, topk, do_ref, dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, tc.ty, false);
        cudaEventRecord(e1);
        for (int it = 0; it < 5; ++it)
            nc_mqa_attention(dq, ck, cv, dsp, topk, do_tc,  dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, tc.ty, true);
        cudaEventRecord(e2);
        cudaEventSynchronize(e2);
        float ms_ref = 0.0f, ms_tc = 0.0f;
        cudaEventElapsedTime(&ms_ref, e0, e1);
        cudaEventElapsedTime(&ms_tc,  e1, e2);
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);

        bool pass = (cos_s > 0.99999 && max_d < 2e-2);
        std::printf("[%s] MQA Tiled MMA TC (%s, T=%d, kv=%d): cos=%.7f max=%.5f | ref=%.3fms tc=%.3fms (%.2fx)\n",
                    pass ? "PASS/CHECK" : "FAIL", tc.tag, tc.T, kv_len, cos_s, max_d,
                    ms_ref * 0.2f, ms_tc * 0.2f, ms_ref / (ms_tc + 1e-6f));
        ok &= pass;

        if (ck != dk) { cudaFree(ck); cudaFree(cv); }
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(do_ref); cudaFree(do_tc);
        cudaFree(dso); cudaFree(dsml);
        if (dsp) cudaFree(dsp);
    }
    return ok;
}

// The recurrence at the engine's real size: 8,192 tokens, 100 MB of workspace, against the plain recurrence.
namespace strata::nemochonk { extern int nc_hip_wy_mode; }
static bool test_gdp_wy_large(int mode, int T, bool outer, int heads = 24) {
    const int H = heads, dk = 128, dv = 64, hh = 3;
    const int keep = nc_hip_wy_mode; nc_hip_wy_mode = mode;
    const size_t ws = (size_t)64 * 393216 * 4;
    std::mt19937 rng(991); std::normal_distribution<float> nd(0.0f, 0.35f);
    std::vector<uint16_t> pool(1 << 20); for (auto& v : pool) v = f32_to_bf16(nd(rng));
    auto make = [&](size_t n, size_t off) {  // repeats with a shifting offset, so rows differ
        std::vector<uint16_t> h(n); for (size_t i = 0; i < n; ++i) h[i] = pool[(i + off + (i >> 20) * 7919) & (pool.size() - 1)];
        __nv_bfloat16* d; cudaMalloc(&d, n * 2); cudaMemcpy(d, h.data(), n * 2, cudaMemcpyHostToDevice); return d;
    };
    auto *q = make((size_t)T * H * dk, 1), *k = make((size_t)T * H * hh * dk, 7), *v = make((size_t)T * H * hh * dv, 13), *dec = make((size_t)T * H, 17), *bet = make((size_t)T * H * hh, 29);
    std::vector<float> hA(H), hdt(H), hs((size_t)H * dv * dk);
    for (int h = 0; h < H; ++h) { hA[h] = -std::exp(-0.6f + 0.08f * h); hdt[h] = -0.8f + 0.04f * h; }
    for (auto& x : hs) x = nd(rng) * 0.25f;
    float *dA, *ddt, *s0, *s1; __nv_bfloat16 *o0, *o1; void* w;
    const size_t no = (size_t)T * H * dv;
    cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4); cudaMalloc(&s0, hs.size() * 4); cudaMalloc(&s1, hs.size() * 4); cudaMalloc(&o0, no * 2); cudaMalloc(&o1, no * 2); cudaMalloc(&w, ws);
    cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice); cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
    cublasHandle_t bl = nullptr; cublasCreate(&bl);
    cudaMemcpy(s0, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
    nc_gdp_recurrence(q, k, v, dec, bet, dA, ddt, s0, o0, T, H, dk, dv, hh, -0.35f, nullptr, nullptr, true, outer);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    std::vector<float> ms; bool ran = true;
    for (int it = 0; it < 9; ++it) {
        cudaMemcpy(s1, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
        cudaEventRecord(e0);
        ran &= nc_gdp_wy_prefill(bl, w, ws, q, k, v, dec, bet, dA, ddt, s1, o1, T, H, -0.35f, nullptr, true, outer);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float x = 0; cudaEventElapsedTime(&x, e0, e1); ms.push_back(x);
    }
    std::sort(ms.begin(), ms.end());
    std::vector<uint16_t> a(no), b(no); std::vector<float> sa(hs.size()), sb(hs.size());
    cudaMemcpy(a.data(), o0, no * 2, cudaMemcpyDeviceToHost); cudaMemcpy(b.data(), o1, no * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(sa.data(), s0, hs.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(sb.data(), s1, hs.size() * 4, cudaMemcpyDeviceToHost);
    double e2 = 0, r2 = 0, se = 0, sr = 0; size_t diff = 0;
    for (size_t i = 0; i < no; ++i) { const double x = bf16_to_f32(a[i]), y = bf16_to_f32(b[i]); e2 += (x - y) * (x - y); r2 += x * x; diff += a[i] != b[i]; }
    for (size_t i = 0; i < sa.size(); ++i) { se += ((double)sa[i] - sb[i]) * ((double)sa[i] - sb[i]); sr += (double)sa[i] * sa[i]; }
    const double re = std::sqrt(e2 / r2), rs = std::sqrt(se / sr);
    const bool pass = ran && r2 > 0 && re < 1e-3 && rs < 1e-4;
    std::printf("[%s] GDP recurrence (%s, householders %s), %d tokens, %zu MB workspace: median %.3f ms | relative error: outputs %.3g (%.4f%% of values differ), state %.3g\n", pass ? "PASS/CHECK" : "FAIL", mode ? "matrix units" : "before", outer ? "outer" : "inner", T, ws >> 20, ms[4], re, 100.0 * diff / no, rs);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cublasDestroy(bl);
    for (void* x : {(void*)q, (void*)k, (void*)v, (void*)dec, (void*)bet, (void*)dA, (void*)ddt, (void*)s0, (void*)s1, (void*)o0, (void*)o1, w}) cudaFree(x);
    nc_hip_wy_mode = keep;
    return pass;
}

// CPU experts: whole experts per thread against the tiled version, with a double precision reference, then timings on weights larger than the caches.
static bool test_cpu_merge() {
    const int L = 768, I = 4096, EX = 128;
    const size_t w1 = (size_t)I * L / 2, s1 = (size_t)I * L / 32, total = 2 * (w1 + s1);
    std::mt19937_64 rng(77);
    std::vector<uint8_t> W(total * EX);
    for (size_t i = 0; i + 8 <= W.size(); i += 8) { const uint64_t r = rng(); std::memcpy(&W[i], &r, 8); }
    auto ptr = [&](int e, int part) { const size_t off[4] = {0, w1, w1 + s1, 2 * w1 + s1}; return W.data() + e * total + off[part]; };
    for (int e = 0; e < EX; ++e) for (int part = 1; part < 4; part += 2) for (size_t i = 0; i < s1; ++i) {
        const uint32_t r = (uint32_t)rng();
        ptr(e, part)[i] = (r & 127) == 0 ? (uint8_t)(r >> 8) % 114 : (uint8_t)(117 + (r >> 8) % 7);
    }
    const int T = 8192;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> lat((size_t)T * L);
    for (auto& v : lat) v = nd(rng);
    auto groups = [&](int ex, int per, int nt) {
        std::vector<CpuExpertGroup> g;
        for (int e = 0; e < ex; ++e) for (int i = 0; i < per; i += 8) {
            CpuExpertGroup c;
            c.w1_packed = ptr(e, 0); c.w1_scale = ptr(e, 1); c.w2_packed = ptr(e, 2); c.w2_scale = ptr(e, 3);
            c.count = std::min(8, per - i);
            for (int m = 0; m < c.count; ++m) { c.token_idx[m] = (e * 61 + (i + m) * 127) % nt; c.weight[m] = 0.05f + 0.01f * (float)((e + m) % 10); }
            g.push_back(c);
        }
        return g;
    };
    const char* te = std::getenv("NC_CPU_THREADS");
    const int nth = te ? std::atoi(te) : 8;
    setenv("STRATA_CPU_MERGE", "0", 1); CpuMxfp4Pool tiled(nth);
    setenv("STRATA_CPU_MERGE", "1", 1); CpuMxfp4Pool whole(nth);
    unsetenv("STRATA_CPU_MERGE");
    bool ok = true;
    {
        const int ex = std::max(40, 4 * nth), per = 3, nt = 64;
        const auto g = groups(ex, per, nt);
        std::vector<double> ref((size_t)nt * L, 0.0);
        static const double lut[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6};
        auto dec = [&](const uint8_t* p, const uint8_t* s, size_t i) { const uint8_t e = s[i / 32]; return e ? lut[(p[i / 2] >> ((i & 1) * 4)) & 15] * std::ldexp(1.0, (int)e - 127) : 0.0; };
        auto rnd = [](float x) { uint32_t u; std::memcpy(&u, &x, 4); u += 0x7FFFu + ((u >> 16) & 1u); u &= 0xFFFF0000u; std::memcpy(&x, &u, 4); return x; };
        std::vector<double> mid(I);
        for (const auto& c : g) for (int m = 0; m < c.count; ++m) {
            for (int r = 0; r < I; ++r) {
                double a = 0;
                for (int k = 0; k < L; ++k) a += dec(c.w1_packed + (size_t)r * L / 2, c.w1_scale + (size_t)r * L / 32, k) * lat[(size_t)c.token_idx[m] * L + k];
                const float q = a > 0 ? rnd((float)(16.0 * std::tanh(a / 16.0))) : 0.f;
                mid[r] = rnd(q * q);
            }
            for (int r = 0; r < L; ++r) {
                double a = 0;
                for (int k = 0; k < I; ++k) if (mid[k] != 0) a += dec(c.w2_packed + (size_t)r * I / 2, c.w2_scale + (size_t)r * I / 32, k) * mid[k];
                ref[(size_t)c.token_idx[m] * L + r] += a * c.weight[m];
            }
        }
        double err[2], norm = 0;
        for (double v : ref) norm += v * v;
        for (int w = 0; w < 2; ++w) {
            std::vector<float> o((size_t)nt * L, 0.f);
            (w ? whole : tiled).run_groups(g.data(), (int)g.size(), lat.data(), o.data(), nt, L, I, 16.f);
            double e = 0;
            for (size_t i = 0; i < o.size(); ++i) e += (o[i] - ref[i]) * (o[i] - ref[i]);
            err[w] = std::sqrt(e / norm);
        }
        ok = norm > 0 && err[1] < 1e-3 && err[1] <= 1.2 * err[0] + 1e-6;
        std::printf("[%s] CPU experts against double precision: relative error %.3g tiled, %.3g whole experts\n", ok ? "PASS/CHECK" : "FAIL", err[0], err[1]);
    }
    for (int per : {1, 2, 4, 8, 16, 32, 48, 96}) {
        const auto g = groups(EX, per, T);
        double ms[2], d2 = 0, n2 = 0;
        std::vector<float> o[2];
        for (int w = 0; w < 2; ++w) {
            std::vector<double> v;
            for (int it = 0; it < 5; ++it) {
                o[w].assign((size_t)T * L, 0.f);
                (w ? whole : tiled).run_groups(g.data(), (int)g.size(), lat.data(), o[w].data(), T, L, I, 16.f);
                v.push_back((w ? whole : tiled).last_run_us() * 1e-3);
            }
            std::sort(v.begin(), v.end());
            ms[w] = v[2];
        }
        for (size_t i = 0; i < o[0].size(); ++i) { const double d = (double)o[0][i] - o[1][i]; d2 += d * d; n2 += (double)o[0][i] * o[0][i]; }
        const double rel = std::sqrt(d2 / n2);
        const bool same = rel < 1e-3;
        ok &= same;
        std::printf("[%s]   %3d tokens for each of %d experts, %d threads: tiled %7.2f ms, whole %7.2f ms (%.2fx), %.1f us per expert, relative difference %.2g\n",
                    same ? "PASS/CHECK" : "FAIL", per, EX, nth, ms[0], ms[1], ms[0] / ms[1], 1e3 * ms[1] / EX, rel);
    }
    return ok;
}

// w2 by column for experts in RAM: CPU and GPU must write the same bytes, turning back must restore them, and both layouts must give the same result.
// The merged steps for writing give the same bits as the separate ones, also when the result goes straight to host memory. NC_TEST_ONLY=merge.
static bool test_merged_steps();
namespace strata::nemochonk { extern int nc_q8_whole; }
// Q8_0 layers with one lane per whole block: against the old order of sums, and a token's bits do not depend on how many share the pass. NC_TEST_ONLY=q8.
static bool test_q8_whole() {
    std::mt19937 rng(2468); std::normal_distribution<float> nd(0.f, 1.f);
    const int old = strata::nemochonk::nc_q8_whole; bool ok = true; double worst = 0;
    cublasHandle_t bl; cublasCreate(&bl); cudaStream_t st; cudaStreamCreate(&st);
    for (auto [N, K] : {std::array<int, 2>{4632, 3072}, {3072, 4096}, {3072, 1536}, {3072, 768}, {768, 3072}, {1025, 12288}, {24, 3072}, {3, 32}, {1031, 1056}}) {
        const size_t nb = (size_t)N * (K / 32); std::vector<uint8_t> w(nb * 34);
        for (size_t i = 0; i < nb; ++i) {
            const uint16_t h = (uint16_t)(0x1400 + rng() % 0x400); std::memcpy(&w[i * 34], &h, 2);  // half-precision scales near 0.001
            for (int k = 0; k < 32; ++k) w[i * 34 + 2 + k] = (uint8_t)(int8_t)((int)(rng() % 255) - 127);
        }
        std::vector<uint16_t> a((size_t)6 * K); for (auto& v : a) v = f32_to_bf16(nd(rng));
        uint8_t *dw, *img; __nv_bfloat16 *da, *db; float* df;
        cudaMalloc(&dw, w.size()); cudaMalloc(&img, 6 * nc_act_img_col_bytes(K)); cudaMalloc(&da, a.size() * 2); cudaMalloc(&db, (size_t)6 * N * 2 + 64); cudaMalloc(&df, (size_t)6 * N * 4 + 64);
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice); cudaMemcpy(da, a.data(), a.size() * 2, cudaMemcpyHostToDevice);
        NcLinearWeight lw{}; lw.N = N; lw.K = K; lw.qtype = NcQuantType::Q8_0; lw.raw = (decltype(lw.raw))dw;
        std::vector<float> alone;
        for (int M = 1; M <= 6; ++M) {
            std::vector<float> f[2]; std::vector<uint16_t> b((size_t)M * N); bool tail = true;
            for (int m = 0; m < 2; ++m) {
                strata::nemochonk::nc_q8_whole = m; f[m].resize((size_t)M * N);
                cudaMemset(df, 0x55, (size_t)6 * N * 4 + 64); cudaMemset(db, 0x55, (size_t)6 * N * 2 + 64);
                nc_kquant_linear_f32(bl, da, nullptr, lw, df, M, nullptr, img, st, 0);
                nc_kquant_linear(bl, da, nullptr, lw, db, M, nullptr, img, st, 0);
                cudaStreamSynchronize(st);
                cudaMemcpy(f[m].data(), df, f[m].size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(b.data(), db, b.size() * 2, cudaMemcpyDeviceToHost);
                uint32_t t[2]; cudaMemcpy(&t[0], df + (size_t)M * N, 4, cudaMemcpyDeviceToHost); cudaMemcpy(&t[1], db + (size_t)M * N, 4, cudaMemcpyDeviceToHost);
                tail &= t[0] == 0x55555555u && t[1] == 0x55555555u;
            }
            double d = 0, n = 0; bool same = true, bf = true;
            for (size_t i = 0; i < f[0].size(); ++i) { d += std::pow((double)f[0][i] - f[1][i], 2); n += std::pow((double)f[0][i], 2); bf &= b[i] == f32_to_bf16(f[1][i]); }
            if (M == 1) alone = f[1]; else same = !std::memcmp(alone.data(), f[1].data(), (size_t)N * 4);
            const double e = std::sqrt(d / std::max(n, 1e-30)); worst = std::max(worst, e);
            if (!(e < 2e-6 && n > 0 && same && bf && tail)) { ok = false; std::printf("  %d x %d, %d tokens: error %.2e, same bits as alone %d, bf16 %d, nothing past the end %d\n", N, K, M, e, same, bf, tail); }
        }
        cudaFree(dw); cudaFree(img); cudaFree(da); cudaFree(db); cudaFree(df);
    }
    strata::nemochonk::nc_q8_whole = old; cudaStreamDestroy(st); cublasDestroy(bl);
    std::printf("[%s] Q8 layers, one lane per block: largest relative difference from the old order %.1e, a token's bits do not depend on the others: %s\n", ok ? "PASS" : "FAIL", worst, ok ? "yes" : "see above");
    return ok;
}
// Always-used layers with 8, 6 and 5 bits: packing from Q8_0, the GPU result against a plain sum over the unpacked weights on the CPU, and time. NC_TEST_ONLY=layerbits.
// Every group's real shapes; 6 bits with the wide kernel (STRATA_Q6_WIDE=1, default) and the old one (0). NC_LB_PART=check or speed runs one part only.
// NC_LB_Q6="0,1" lists the 6-bit kernels timed on the largest layer.
namespace strata::nemochonk { extern int nc_q6_wide; }
static bool test_layer_bits() {
    std::mt19937 rng(1357); std::normal_distribution<float> nd(0.f, 1.f); bool ok = true;
    const char* part = std::getenv("NC_LB_PART"); const bool do_check = !part || !std::strcmp(part, "check"), do_speed = !part || !std::strcmp(part, "speed");
    const int wide0 = strata::nemochonk::nc_q6_wide; double worst6 = 0;
    {   // numbers the half-precision rounding must keep, small ones included
        for (uint32_t h = 0; h < 0x7C00u; ++h) if (nc_rq::f32_to_fp16_rn(nc_dq::fp16_to_f32((uint16_t)h)) != h) { ok = false; std::printf("  half precision %04x not kept\n", h); break; }
    }
    cublasHandle_t bl; cublasCreate(&bl); cudaStream_t st; cudaStreamCreate(&st);
    struct Shape { int N, K; nc_rq::Group g; const char* name; };
    const Shape shapes[] = {{18528, 3072, nc_rq::GDP_IN, "gdpin"}, {24, 3072, nc_rq::GDP_IN, "gdpin"}, {3072, 1536, nc_rq::GDP_OUT, "gdpout"},
                            {4096, 3072, nc_rq::SHARED, "shared"}, {3072, 4096, nc_rq::SHARED, "shared"}, {12288, 3072, nc_rq::DENSE, "dense"},
                            {3072, 12288, nc_rq::DENSE, "dense"}, {1025, 12288, nc_rq::DENSE, "dense"}, {768, 3072, nc_rq::LATENT, "latent"},
                            {3072, 768, nc_rq::LATENT, "latent"}, {4096, 3072, nc_rq::ATTN, "attn"}, {256, 3072, nc_rq::ATTN, "attn"},
                            {512, 3072, nc_rq::ATTN, "attn"}, {128, 3072, nc_rq::ATTN, "attn"}, {4, 3072, nc_rq::ATTN, "attn"},
                            {3072, 4096, nc_rq::ATTN, "attn"}, {262144, 3072, nc_rq::OUT, "out"}};
    for (const Shape& sh : shapes) {
        if (!do_check) break;
        const int N = sh.N, K = sh.K;
        std::vector<uint8_t> w8((size_t)N * (K / 32) * 34); std::vector<float> x((size_t)K);
        for (int n = 0; n < N; ++n) {
            const float sz = 0.004f * std::exp(nd(rng));  // rows of different size, a few weights far outside
            for (int k = 0; k < K; ++k) x[k] = sz * nd(rng) * (rng() % 200 == 0 ? 5.f : 1.f);
            for (int b = 0; b < K / 32; ++b) {
                float m = 0; for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(x[32 * b + i]));
                uint8_t* p = &w8[((size_t)n * (K / 32) + b) * 34]; const uint16_t h = nc_rq::f32_to_fp16_rn(m / 127.f); std::memcpy(p, &h, 2);
                const float d = nc_dq::fp16_to_f32(h); for (int i = 0; i < 32; ++i) p[2 + i] = (uint8_t)(int8_t)std::clamp((int)std::lrintf(x[32 * b + i] / d), -127, 127);
            }
        }
        std::vector<uint16_t> a((size_t)40 * K); std::vector<float> af(a.size()); for (size_t i = 0; i < a.size(); ++i) { a[i] = f32_to_bf16(nd(rng)); af[i] = bf16_to_f32(a[i]); }
        // 8 bits, 6 bits with the wide kernel, 6 bits with the old kernel, 5 bits (the largest table: 8 and 6 only)
        for (int v = 0; v < 4; ++v) {
            const int bits = v == 0 ? 8 : v == 3 ? 5 : 6;
            if (N > 100000 && bits == 5) continue;
            strata::nemochonk::nc_q6_wide = v == 2 ? 0 : 1;
            nc_rq::Plan plan; std::string err; plan.parse(("all:" + std::to_string(bits)).c_str(), err);
            std::vector<uint8_t> w = w8; NcQuantType qt = NcQuantType::Q8_0;
            if (!plan.convert(sh.g, w, N, K, qt, "test", err)) { ok = false; std::printf("  %s\n", err.c_str()); continue; }
            const double lost = bits == 8 ? 0 : std::sqrt(plan.err2[sh.g] / plan.sum2[sh.g]);
            const size_t rb = nc_qtype_row_bytes(qt, K); std::vector<float> wf((size_t)N * K);
            for (int n = 0; n < N; ++n) nc_dq::dequant_row_f32(qt, w.data() + n * rb, wf.data() + (size_t)n * K, K);
            uint8_t *dw, *img; __nv_bfloat16 *da, *db, *dq; float* df; const size_t dqn = (size_t)N * K + (size_t)40 * (N + K);
            cudaMalloc(&dw, w.size()); cudaMalloc(&img, 6 * nc_act_img_col_bytes(K)); cudaMalloc(&da, a.size() * 2); cudaMalloc(&db, (size_t)40 * N * 2); cudaMalloc(&df, (size_t)6 * N * 4 + 64); cudaMalloc(&dq, dqn * 2);
            cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice); cudaMemcpy(da, a.data(), a.size() * 2, cudaMemcpyHostToDevice);
            NcLinearWeight lw{}; lw.N = N; lw.K = K; lw.qtype = qt; lw.raw = (decltype(lw.raw))dw;
            std::printf("  %-6s %6d x %5d, %d bits%s: weights changed %.3f%%; GPU against CPU", sh.name, N, K, bits, v == 2 ? " old kernel" : v == 1 ? " wide      " : "           ", 100 * lost);
            std::vector<float> alone;
            for (int M : {1, 2, 3, 4, 5, 6, 40}) {
                // the writing kernels round the inputs to 8 bits per 32: do the same here, so only the weights' arithmetic is compared
                std::vector<float> ar(af.begin(), af.begin() + (size_t)M * K);
                if (M <= 6) for (size_t b = 0; b < ar.size(); b += 32) { float m = 0; for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(ar[b + i])); for (int i = 0; i < 32; ++i) ar[b + i] = std::nearbyint(ar[b + i] * (127.f / m)) * (m / 127.f); }
                std::vector<float> got((size_t)M * N); bool tail = true;
                if (M <= 6) { cudaMemset(df, 0x55, (size_t)6 * N * 4 + 64); nc_kquant_linear_f32(bl, da, nullptr, lw, df, M, nullptr, img, st, 0); cudaStreamSynchronize(st); cudaMemcpy(got.data(), df, got.size() * 4, cudaMemcpyDeviceToHost);
                              uint32_t t; cudaMemcpy(&t, df + (size_t)M * N, 4, cudaMemcpyDeviceToHost); tail = t == 0x55555555u; }  // nothing written past the end
                else { nc_kquant_linear(bl, da, nullptr, lw, db, M, dq, img, st, dqn); cudaStreamSynchronize(st); std::vector<uint16_t> g(got.size()); cudaMemcpy(g.data(), db, g.size() * 2, cudaMemcpyDeviceToHost); for (size_t i = 0; i < g.size(); ++i) got[i] = bf16_to_f32(g[i]); }
                std::vector<double> e2(16, 0), s2(16, 0); std::vector<std::thread> th;
                for (int t = 0; t < 16; ++t) th.emplace_back([&, t] { for (int n = t; n < N; n += 16) for (int m = 0; m < M; ++m) {
                    double r = 0; for (int k = 0; k < K; ++k) r += (double)ar[(size_t)m * K + k] * wf[(size_t)n * K + k];
                    const double d = got[(size_t)m * N + n] - r; e2[t] += d * d; s2[t] += r * r; } });
                for (auto& t : th) t.join();
                double e = 0, s = 0; for (int t = 0; t < 16; ++t) { e += e2[t]; s += s2[t]; }
                if (M == 1) alone = got;
                // a token's bits do not depend on the others in the pass (the wide 6-bit kernel and 8 bits)
                const bool same = M > 6 || bits == 5 || v == 2 || !std::memcmp(alone.data(), got.data(), (size_t)N * 4);
                const double rel = std::sqrt(e / s); const bool good = same && tail && rel < (M <= 6 ? 2e-5 : 6e-3); ok &= good;  // 40 tokens: weights and results are bf16 there
                if (v == 1 && M <= 6) worst6 = std::max(worst6, rel);
                std::printf(" %d:%.1e%s", M, rel, good ? "" : same ? (tail ? "(!)" : "(! past the end)") : "(! not the same bits as alone)");
            }
            std::printf("\n"); cudaFree(dw); cudaFree(img); cudaFree(da); cudaFree(db); cudaFree(df); cudaFree(dq);
        }
    }
    strata::nemochonk::nc_q6_wide = wide0;
    if (do_check) std::printf("  largest difference from the CPU, wide 6-bit kernel, 1 to 6 tokens: %.1e\n", worst6);
    // time on the largest layer, card kept busy so its clocks are up
    if (do_speed) { int N = 18528, K = 3072; if (const char* e = std::getenv("NC_LB_SHAPE")) std::sscanf(e, "%d,%d", &N, &K);  // NC_LB_SHAPE=N,K: another layer
      std::vector<uint8_t> w8((size_t)N * (K / 32) * 34); for (size_t i = 0; i < w8.size(); i += 34) { const uint16_t h = (uint16_t)(0x0400 + rng() % 0x400); std::memcpy(&w8[i], &h, 2); for (int k = 0; k < 32; ++k) w8[i + 2 + k] = (uint8_t)(int8_t)std::clamp((int)(40 * nd(rng)), -127, 127); }
      struct L { NcLinearWeight lw; int bits; }; std::vector<L> ls; uint8_t* img; cudaMalloc(&img, 6 * nc_act_img_col_bytes(K)); __nv_bfloat16 *da, *db; cudaMalloc(&da, (size_t)6 * K * 2); cudaMalloc(&db, (size_t)6 * N * 2);
      std::vector<uint16_t> a((size_t)6 * K); for (auto& v : a) v = f32_to_bf16(nd(rng)); cudaMemcpy(da, a.data(), a.size() * 2, cudaMemcpyHostToDevice);
      const int copies = (double)N * K > 200e6 ? 2 : std::max(8, (int)(400e6 / ((double)N * K)));  // together well past the 96 MB cache
      for (int bits : {8, 6}) { nc_rq::Plan plan; std::string err; plan.parse(("all:" + std::to_string(bits)).c_str(), err); std::vector<uint8_t> w = w8; NcQuantType qt = NcQuantType::Q8_0; plan.convert(nc_rq::GDP_IN, w, N, K, qt, "t", err);
        // several copies, so nothing stays in the caches
        NcLinearWeight lw{}; lw.N = N; lw.K = K; lw.qtype = qt; for (int c = 0; c < copies; ++c) { uint8_t* dw; cudaMalloc(&dw, w.size()); cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice); lw.raw = (decltype(lw.raw))dw; ls.push_back({lw, bits}); } }
      std::vector<int> q6s; { const char* l = std::getenv("NC_LB_Q6"); std::string str = l ? l : "0,1"; size_t p = 0; while (p < str.size()) { q6s.push_back(std::atoi(str.c_str() + p)); p = str.find(',', p); if (p == std::string::npos) break; ++p; } }
      std::vector<std::pair<int, int>> kinds{{8, wide0}}; for (int q : q6s) kinds.push_back({6, q});  // (bits, 6-bit kernel)
      std::printf("  %d x %d, us per layer (best of 3 rounds of 2000), tokens 1 to 5:\n", N, K);
      std::vector<std::vector<double>> best(kinds.size(), std::vector<double>(6, 1e9));
      for (int round = 0; round < 4; ++round) for (int M = 1; M <= 5; ++M) for (size_t f = 0; f < kinds.size(); ++f) {
          strata::nemochonk::nc_q6_wide = kinds[f].second; const int fi = kinds[f].first == 8 ? 0 : 1;
          auto go = [&](int n) { for (int i = 0; i < n; ++i) nc_kquant_linear(bl, da, nullptr, ls[fi * copies + i % copies].lw, db, M, nullptr, img, st, 0); cudaStreamSynchronize(st); };
          go(round ? 200 : 2000); const auto t = std::chrono::steady_clock::now(); go(2000); const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / 2000;
          if (round) best[f][M] = std::min(best[f][M], us);
      }
      for (size_t f = 0; f < kinds.size(); ++f) {
          std::printf("    %d bits%-12s", kinds[f].first, kinds[f].first == 8 ? "" : (" kernel " + std::to_string(kinds[f].second)).c_str());
          for (int M = 1; M <= 5; ++M) std::printf(" %6.1f", best[f][M]);
          std::printf("   GB/s at 1 and 5 tokens: %.0f %.0f\n", N * (double)nc_qtype_row_bytes(ls[(kinds[f].first == 8 ? 0 : 1) * copies].lw.qtype, K) / best[f][1] / 1e3, N * (double)nc_qtype_row_bytes(ls[(kinds[f].first == 8 ? 0 : 1) * copies].lw.qtype, K) / best[f][5] / 1e3);
      }
      strata::nemochonk::nc_q6_wide = wide0;
      for (auto& l : ls) cudaFree((void*)l.lw.raw); cudaFree(img); cudaFree(da); cudaFree(db); }
    cudaStreamDestroy(st); cublasDestroy(bl);
    std::printf("[%s] layers with 6 and 5 bits\n", ok ? "PASS" : "FAIL"); return ok;
}
// Experts in VRAM with w2 by column against the row version: result and time, with 87% zero middle values. NC_TEST_ONLY=gcols.
static bool test_gpu_cols() {
    const int L = 768, I = 4096, EX = 280, TM = 6; const size_t wp = (size_t)I * L / 2, ws = (size_t)I * L / 32, w = wp + ws, total = 2 * w;
    if (!CpuMxfp4Pool::can_use_cols(L, I)) { std::printf("[SKIP] GPU experts by column: no AVX2\n"); return true; }
    std::mt19937_64 rng(5); std::normal_distribution<float> nd(1.f, 1.f);
    std::vector<uint8_t> A(total * EX), B;
    for (size_t i = 0; i + 8 <= A.size(); i += 8) { const uint64_t r = rng(); std::memcpy(&A[i], &r, 8); }
    for (int e = 0; e < EX; ++e) for (int h = 0; h < 2; ++h) {
        uint8_t* p = A.data() + e * total + h * w;
        for (size_t i = 0; i < ws; ++i) p[wp + i] = (uint8_t)(117 + rng() % 7);
        if (h == 0) for (int r = 0; r < I; ++r) { const uint8_t sg = rng() % 100 < 87 ? 0x88 : 0; for (int k = 0; k < L / 2; k += 4) { uint8_t& x = p[(size_t)r * L / 2 + k]; x = (uint8_t)((x & 0x77) | sg); } }
    }
    B = A;
    for (int e = 0; e < EX; ++e) CpuMxfp4Pool::to_cols(&A[e * total + w], &A[e * total + w + wp], &B[e * total + w], &B[e * total + w + wp], L, I);
    uint8_t *d[2]; float *acc, *dwt; __nv_bfloat16 *lat, *inter; const uint8_t** ptr; int32_t* tok; cudaStream_t st; cudaStreamCreate(&st);
    for (int i = 0; i < 2; ++i) { cudaMalloc(&d[i], A.size()); cudaMemcpy(d[i], (i ? B : A).data(), A.size(), cudaMemcpyHostToDevice); }
    const int MT = 40, SETS = 64;
    cudaMalloc(&acc, TM * L * 4); cudaMalloc(&lat, TM * L * 2); cudaMalloc(&inter, (size_t)MT * I * 2); cudaMalloc(&ptr, (size_t)2 * SETS * 4 * MT * 8); cudaMalloc(&tok, MT * 4); cudaMalloc(&dwt, MT * 4);
    std::vector<uint16_t> hl((size_t)TM * L); for (auto& v : hl) v = f32_to_bf16(nd(rng));
    cudaMemcpy(lat, hl.data(), hl.size() * 2, cudaMemcpyHostToDevice);
    bool ok = true; float *prt, *hcpu; __nv_bfloat16 *nrm, *nout; uint8_t* q8;
    cudaMalloc(&prt, (size_t)MT * L * 16 * 4); cudaMalloc(&nrm, L * 2); cudaMalloc(&nout, TM * L * 2); cudaMalloc(&q8, TM * L * 4); cudaMallocHost((void**)&hcpu, TM * L * 4);
    for (int i = 0; i < TM * L; ++i) hcpu[i] = 0.1f * nd(rng);
    { std::vector<uint16_t> v(L); for (auto& x : v) x = f32_to_bf16(1.f); cudaMemcpy(nrm, v.data(), L * 2, cudaMemcpyHostToDevice); }
    for (int n : {1, 7, 8, 14, 32}) {
        const int T = std::min(TM, (n + 6) / 7); std::vector<const uint8_t*> hp((size_t)2 * SETS * 4 * MT); std::vector<int32_t> ht(MT); std::vector<float> hw(MT);
        for (int s = 0; s < SETS; ++s) for (int i = 0; i < n; ++i) { const int e = (s * n + i) % EX; for (int k = 0; k < 2; ++k) { const uint8_t* p = d[k] + e * total; const size_t o = (size_t)(k * SETS + s) * 4 * MT; hp[o + i] = p; hp[o + MT + i] = p + wp; hp[o + 2 * MT + i] = p + w; hp[o + 3 * MT + i] = p + w + wp; } }
        for (int i = 0; i < n; ++i) { ht[i] = i % T; hw[i] = 0.05f + 0.01f * (float)(i % 10); }
        cudaMemcpy(ptr, hp.data(), hp.size() * 8, cudaMemcpyHostToDevice); cudaMemcpy(tok, ht.data(), MT * 4, cudaMemcpyHostToDevice); cudaMemcpy(dwt, hw.data(), MT * 4, cudaMemcpyHostToDevice);
        auto go = [&](int cols, int s, int part) {  // cols 0: the row version
            const uint8_t* const* q = ptr + (size_t)((cols ? SETS : 0) + s) * 4 * MT;
            if (!cols) nc_mxfp4_experts_gpu_batched(lat, q, q + MT, q + 2 * MT, q + 3 * MT, tok, dwt, inter, acc, n, L, I, 8.f, st);
            else nc_mxfp4_experts_gpu_cols(lat, q, q + MT, q + 2 * MT, q + 3 * MT, tok, dwt, inter, acc, n, L, I, 8.f, st, cols, part);
        };
        std::vector<float> ref((size_t)T * L);
        cudaMemset(acc, 0, TM * L * 4); go(0, 3, 3); cudaStreamSynchronize(st); cudaMemcpy(ref.data(), acc, ref.size() * 4, cudaMemcpyDeviceToHost);
        std::vector<uint16_t> mid((size_t)n * I); cudaMemcpy(mid.data(), inter, mid.size() * 2, cudaMemcpyDeviceToHost); size_t zero = 0; for (auto v : mid) zero += (v & 0x7fff) == 0;
        std::printf("  %2d experts, %d tokens, %.0f%% zero, with the norm:", n, T, 100.0 * zero / mid.size());
        double worst = 0;
        auto whole = [&](int cols, bool parts, int s) {  // experts, then the norm that follows, with CPU results added as in the engine
            if (!parts) { go(cols, s, 3); nc_rmsnorm_sum_from_host(acc, hcpu, nrm, nout, T, L, 1e-6f, st, q8); return; }
            const uint8_t* const* q = ptr + (size_t)(SETS + s) * 4 * MT;
            nc_mxfp4_experts_gpu_cols(lat, q, q + MT, q + 2 * MT, q + 3 * MT, tok, dwt, inter, prt, n, L, I, 8.f, st, cols, 7);
            ok &= nc_rmsnorm_parts(acc, hcpu, prt, I / cols, tok, n, nrm, nout, T, L, 1e-6f, st, q8);
        };
        std::vector<uint16_t> nref((size_t)T * L), ngot(nref.size());
        cudaMemset(acc, 0, TM * L * 4); whole(0, false, 3); cudaStreamSynchronize(st); cudaMemcpy(nref.data(), nout, nref.size() * 2, cudaMemcpyDeviceToHost);
        auto clock = [&](auto&& f) {
            std::vector<double> us;
            for (int k = 0; k < 7; ++k) { const auto t0 = std::chrono::steady_clock::now(); for (int i = 0; i < 1000; ++i) f(i % SETS); cudaStreamSynchronize(st); us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 1000); }
            std::sort(us.begin(), us.end()); return us[3];
        };
        std::printf(" rows %.1f us |", clock([&](int s) { whole(0, false, s); }));
        for (auto [cols, parts] : {std::pair<int, bool>{512, false}, {256, true}, {512, true}, {1024, true}}) {
            cudaMemset(acc, 0, TM * L * 4); cudaMemset(nout, 0x55, TM * L * 2); whole(cols, parts, 3); cudaStreamSynchronize(st); cudaMemcpy(ngot.data(), nout, ngot.size() * 2, cudaMemcpyDeviceToHost);
            double e = 0, m = 0; for (size_t i = 0; i < nref.size(); ++i) { const double x = bf16_to_f32(nref[i]), y = bf16_to_f32(ngot[i]); e += (x - y) * (x - y); m += x * x; }
            worst = std::max(worst, m > 0 ? std::sqrt(e / m) : 1.0);
            std::printf(" columns %d%s %.1f us", cols, parts ? " parts" : "", clock([&](int s) { whole(cols, parts, s); }));
        }
        std::printf(" | largest difference %.1e\n", worst); ok &= worst < 2e-4;  // 16-bit output: a few values round the other way
    }
    {   // groups of 1 to 6 tokens, as in shared and guessed passes
        const int NG = 12; std::vector<GpuExpertGroup> hg[2]; std::vector<int32_t> ht; std::vector<float> hw;
        for (int e = 0; e < NG; ++e) {
            const int c = 1 + e % 6;
            for (int k = 0; k < 2; ++k) { const uint8_t* p = d[k] + (size_t)(e * 7) * total; GpuExpertGroup q; q.w1_packed = p; q.w1_scale = p + wp; q.w2_packed = p + w; q.w2_scale = p + w + wp; q.tok_offset = (int)ht.size(); q.count = c; hg[k].push_back(q); }
            for (int j = 0; j < c; ++j) { ht.push_back((e + j) % TM); hw.push_back(0.05f + 0.01f * (float)(ht.size() % 10)); }
        }
        const int nt = (int)ht.size(); GpuExpertGroup* dg; int32_t* dt; float* dw; cudaMalloc(&dg, 2 * NG * sizeof(GpuExpertGroup)); cudaMalloc(&dt, nt * 4); cudaMalloc(&dw, nt * 4);
        __nv_bfloat16* in2; float* pr2; cudaMalloc(&in2, (size_t)nt * I * 2); cudaMalloc(&pr2, (size_t)nt * L * 16 * 4);
        for (int k = 0; k < 2; ++k) cudaMemcpy(dg + k * NG, hg[k].data(), NG * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
        cudaMemcpy(dt, ht.data(), nt * 4, cudaMemcpyHostToDevice); cudaMemcpy(dw, hw.data(), nt * 4, cudaMemcpyHostToDevice);
        std::vector<uint16_t> o[3];
        for (int v = 0; v < 3; ++v) {
            cudaMemset(acc, 0, TM * L * 4);
            if (v == 0) nc_mxfp4_experts_gpu_grouped(lat, dg, NG, dt, dw, in2, acc, L, I, 8.f, st, false);
            else nc_mxfp4_experts_gpu_cols_grouped(lat, dg + NG, NG, 6, dt, dw, in2, v == 1 ? pr2 : acc, L, I, 8.f, st, v == 1);
            if (v == 1) ok &= nc_rmsnorm_parts(acc, nullptr, pr2, 16, dt, nt, nrm, nout, TM, L, 1e-6f, st, q8); else nc_rmsnorm_f32_to_bf16(acc, nrm, nout, TM, L, 1e-6f, st, q8);
            cudaStreamSynchronize(st); o[v].resize((size_t)TM * L); cudaMemcpy(o[v].data(), nout, o[v].size() * 2, cudaMemcpyDeviceToHost);
        }
        for (int v = 1; v < 3; ++v) {
            double e = 0, m = 0; for (size_t i = 0; i < o[0].size(); ++i) { const double x = bf16_to_f32(o[0][i]), y = bf16_to_f32(o[v][i]); e += (x - y) * (x - y); m += x * x; }
            const double q = m > 0 ? std::sqrt(e / m) : 1.0; ok &= q < 2e-4; std::printf("  groups of 1 to 6 tokens, %s: difference %.1e\n", v == 1 ? "parts" : "shared sums", q);
        }
        cudaFree(dg); cudaFree(dt); cudaFree(dw); cudaFree(in2); cudaFree(pr2);
    }
    for (int i = 0; i < 2; ++i) cudaFree(d[i]);
    cudaFree(acc); cudaFree(lat); cudaFree(inter); cudaFree(ptr); cudaFree(tok); cudaFree(dwt); cudaFree(prt); cudaFree(nrm); cudaFree(nout); cudaFree(q8); cudaFreeHost(hcpu); cudaStreamDestroy(st);
    std::printf("[%s] GPU experts by column give the row version's result\n", ok ? "PASS" : "FAIL");
    return ok;
}
static bool test_merged_steps() {
    const int H = 768, E = 512, K = 10, TM = 6;
    std::mt19937 rng(4321); std::normal_distribution<float> nd(0.f, 1.f);
    auto pinned = [](size_t n) {
        void* p = nullptr;
#if defined(STRATA_USE_HIP)
        hipHostMalloc(&p, n, hipHostMallocCoherent);
#else
        cudaMallocHost(&p, n);
#endif
        return p;
    };
    const size_t n = (size_t)TM * H, qb = 4 * n;
    float *ha = (float*)pinned(n * 4), *hb = (float*)pinned(n * 4), *hl = (float*)pinned((size_t)TM * E * 4), *hbi = (float*)pinned(E * 4);
    uint8_t* hr = (uint8_t*)pinned(n * 4 + TM * K * 8);
    std::vector<uint16_t> w(H), in(n);
    for (auto& v : w) v = f32_to_bf16(1.f + 0.2f * nd(rng));
    for (auto& v : in) v = f32_to_bf16(nd(rng));
    float *da, *db, *dl, *dbi, *df, *dz; __nv_bfloat16 *dw, *din, *o[2]; uint8_t* q[2]; uint8_t* dr;
    cudaMalloc(&da, n * 4); cudaMalloc(&db, n * 4); cudaMalloc(&dl, TM * E * 4); cudaMalloc(&dbi, E * 4); cudaMalloc(&df, n * 4); cudaMalloc(&dz, n * 4 + 64);
    cudaMalloc(&dw, H * 2); cudaMalloc(&din, n * 2); cudaMalloc(&dr, TM * K * 8);
    for (int i = 0; i < 2; ++i) { cudaMalloc(&o[i], n * 2); cudaMalloc(&q[i], qb); }
    cudaMemcpy(dw, w.data(), H * 2, cudaMemcpyHostToDevice); cudaMemcpy(din, in.data(), n * 2, cudaMemcpyHostToDevice);
    cudaStream_t st; cudaStreamCreate(&st);
    bool ok = true;
    for (int it = 0; it < 60; ++it) {
        const int T = 1 + it % TM; const size_t m = (size_t)T * H;
        const float sc = std::pow(10.f, (float)(it % 7) - 3.f);
        for (size_t i = 0; i < n; ++i) { ha[i] = it % 10 == 9 ? 0.f : sc * nd(rng); hb[i] = sc * nd(rng); }
        for (int i = 0; i < TM * E; ++i) hl[i] = 3.f * nd(rng);
        for (int i = 0; i < E; ++i) hbi[i] = 0.1f * nd(rng);
        cudaMemcpy(da, ha, n * 4, cudaMemcpyHostToDevice); cudaMemcpy(db, hb, n * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dl, hl, TM * E * 4, cudaMemcpyHostToDevice); cudaMemcpy(dbi, hbi, E * 4, cudaMemcpyHostToDevice);
        for (int i = 0; i < 2; ++i) { cudaMemset(o[i], 0, n * 2); cudaMemset(q[i], 0, qb); }
        ok &= nc_rmsnorm_sum_from_host(da, hb, dw, o[1], T, H, 1e-6f, st, q[1]);
        nc_add_f32(da, db, (int64_t)m, st);
        nc_rmsnorm_f32_to_bf16(da, dw, o[0], T, H, 1e-6f, st, q[0]);
        cudaStreamSynchronize(st);
        std::vector<uint8_t> a0(n * 2), a1(n * 2), q0(qb), q1(qb);
        cudaMemcpy(a0.data(), o[0], n * 2, cudaMemcpyDeviceToHost); cudaMemcpy(a1.data(), o[1], n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(q0.data(), q[0], qb, cudaMemcpyDeviceToHost); cudaMemcpy(q1.data(), q[1], qb, cudaMemcpyDeviceToHost);
        ok &= a0 == a1 && q0 == q1 && std::any_of(a0.begin(), a0.end(), [](uint8_t x) { return x != 0; });
        // router results and the converted input: device memory, then straight to the host
        std::memset(hr, 0x55, n * 4 + TM * K * 8); cudaMemset(dz, 0x55, n * 4 + 64);
        const size_t kb = (size_t)T * K * 4;
        nc_moe_router_topk(dl, dbi, (int32_t*)dr, (float*)(dr + kb), T, E, K, 1.f, it & 1, st);
        nc_bf16_to_f32(din, df, (int64_t)m, st, q[0], H);
        nc_moe_router_topk(dl, dbi, (int32_t*)hr, (float*)(hr + kb), T, E, K, 1.f, it & 1, st);
        nc_bf16_to_f32(din, (float*)(hr + 2 * kb), (int64_t)m, st, q[1], H, dz);
        cudaEvent_t ev; cudaEventCreateWithFlags(&ev, cudaEventDisableTiming); cudaEventRecord(ev, st); cudaEventSynchronize(ev);
        std::vector<uint8_t> seen(hr, hr + 2 * kb + m * 4);  // read right after the event, as the engine does
        cudaEventDestroy(ev);
        std::vector<uint8_t> r(2 * kb), f(m * 4), z(n * 4 + 64);
        cudaMemcpy(r.data(), dr, 2 * kb, cudaMemcpyDeviceToHost); cudaMemcpy(f.data(), df, m * 4, cudaMemcpyDeviceToHost); cudaMemcpy(z.data(), dz, z.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(q0.data(), q[0], qb, cudaMemcpyDeviceToHost); cudaMemcpy(q1.data(), q[1], qb, cudaMemcpyDeviceToHost);
        ok &= !std::memcmp(seen.data(), r.data(), 2 * kb) && !std::memcmp(seen.data() + 2 * kb, f.data(), m * 4) && q0 == q1;
        ok &= std::all_of(z.begin(), z.begin() + m * 4, [](uint8_t x) { return x == 0; }) && std::all_of(z.begin() + m * 4, z.end(), [](uint8_t x) { return x == 0x55; });
    }
    cudaStreamDestroy(st);
    for (void* p : {(void*)ha, (void*)hb, (void*)hl, (void*)hbi, (void*)hr}) cudaFreeHost(p);
    for (void* p : {(void*)da, (void*)db, (void*)dl, (void*)dbi, (void*)df, (void*)dz, (void*)dw, (void*)din, (void*)dr, (void*)o[0], (void*)o[1], (void*)q[0], (void*)q[1]}) cudaFree(p);
    std::printf("[%s] merged steps for writing: %s\n", ok ? "PASS" : "FAIL", ok ? "same bits as the separate steps" : "DIFFERENT");
    return ok;
}

static bool test_w2_cols() {
    const int L = 768, I = 4096, EX = 40;
    const size_t wp = (size_t)I * L / 2, ws = (size_t)I * L / 32, w = wp + ws, total = 2 * w;
    if (!CpuMxfp4Pool::can_use_cols(L, I)) { std::printf("[SKIP] w2 by column: no AVX2\n"); return true; }
    std::mt19937_64 rng(99);
    std::vector<uint8_t> A(total * EX), B;
    for (size_t i = 0; i + 8 <= A.size(); i += 8) { const uint64_t r = rng(); std::memcpy(&A[i], &r, 8); }
    for (int e = 0; e < EX; ++e) for (int h = 0; h < 2; ++h) {
        uint8_t* p = A.data() + e * total + h * w;
        for (size_t i = 0; i < ws; ++i) { const uint32_t r = (uint32_t)rng(); p[wp + i] = (r & 127) == 0 ? (uint8_t)(r >> 8) % 114 : (uint8_t)(117 + (r >> 8) % 7); }
        if (h == 0) for (int r = 0; r < I; ++r) { const uint8_t sg = rng() % 100 < 87 ? 0x88 : 0; for (int k = 0; k < L / 2; k += 4) { uint8_t& x = p[(size_t)r * L / 2 + k]; x = (uint8_t)((x & 0x77) | sg); } }
    }
    B = A;
    for (int e = 0; e < EX; ++e) CpuMxfp4Pool::to_cols(&A[e * total + w], &A[e * total + w + wp], &B[e * total + w], &B[e * total + w + wp], L, I);
    bool ok = true;
    for (int it = 0; it < 200000 && ok; ++it) {
        const int e = (int)(rng() % EX), r = (int)(rng() % L), c = (int)(rng() % I);
        const uint8_t *p = &A[e * total + w], *q = &B[e * total + w];
        ok = ((p[(size_t)r * I / 2 + c / 2] >> (4 * (c & 1))) & 15) == ((q[(size_t)c * L / 2 + r / 64 * 32 + r % 32] >> (4 * ((r % 64) / 32))) & 15) &&
             p[wp + (size_t)r * I / 32 + c / 32] == q[wp + (size_t)(c / 32) * L + r];
    }
    const int N = 19;
    uint8_t *d0, *d1, *d2;
    cudaMalloc(&d0, N * total); cudaMalloc(&d1, N * w); cudaMalloc(&d2, N * total);
    cudaMemcpy(d0, A.data(), N * total, cudaMemcpyHostToDevice);
    cudaMemset(d2, 0, N * total);
    cudaStream_t st; cudaStreamCreate(&st);
    nc_mxfp4_w2_turn(d1, w, d0 + w, total, N, L, I, true, st);
    nc_mxfp4_w2_turn(d2 + w, total, d1, w, N, L, I, false, st);
    cudaStreamSynchronize(st);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto turn_us = [&](bool to_cols) {  // warm first: an idle card runs at a fraction of its clock
        for (int k = 0; k < 2; ++k) {
            if (k) cudaEventRecord(e0, st);
            for (int i = 0; i < (k ? 400 : 1200); ++i) { if (to_cols) nc_mxfp4_w2_turn(d1, w, d0 + w, total, N, L, I, true, st); else nc_mxfp4_w2_turn(d2 + w, total, d1, w, N, L, I, false, st); }
        }
        cudaEventRecord(e1, st); cudaStreamSynchronize(st);
        float ms = 0; cudaEventElapsedTime(&ms, e0, e1); return 1e3f * ms / (400 * N);
    };
    const float us_rows = turn_us(false), us_cols = turn_us(true);
    std::vector<uint8_t> c1(N * w), c2(N * total);
    cudaMemcpy(c1.data(), d1, N * w, cudaMemcpyDeviceToHost); cudaMemcpy(c2.data(), d2, N * total, cudaMemcpyDeviceToHost);
    bool gpu = true, back = true;
    for (int e = 0; e < N; ++e) { gpu &= !std::memcmp(&c1[e * w], &B[e * total + w], w); back &= !std::memcmp(&c2[e * total + w], &A[e * total + w], w); }
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaStreamDestroy(st); cudaFree(d0); cudaFree(d1); cudaFree(d2);
    std::printf("[%s] w2 by column: CPU layout %s, GPU %s the CPU's bytes, turning back %s the original, per expert on the GPU %.2f us to rows, %.2f us to columns\n", ok && gpu && back ? "PASS/CHECK" : "FAIL",
                ok ? "right" : "WRONG", gpu ? "matches" : "DIFFERS FROM", back ? "restores" : "DOES NOT RESTORE", us_rows, us_cols);
    ok &= gpu && back;
    CpuMxfp4Pool pool(8);
    std::normal_distribution<float> nd(1.f, 1.f);
    for (auto [ex, per, T] : {std::array<int, 3>{1, 1, 1}, {3, 1, 1}, {5, 2, 2}, {7, 6, 6}, {12, 8, 64}, {40, 8, 256}}) {
        std::vector<float> lat((size_t)T * L), o[2];
        for (auto& v : lat) v = nd(rng);
        for (int m = 0; m < 2; ++m) {
            std::vector<CpuExpertGroup> g;
            for (int e = 0; e < ex; ++e) {
                CpuExpertGroup c; const uint8_t* p = (m ? B : A).data() + e * total;
                c.w1_packed = p; c.w1_scale = p + wp; c.w2_packed = p + w; c.w2_scale = p + w + wp; c.count = per; c.w2_cols = m == 1;
                for (int i = 0; i < per; ++i) { c.token_idx[i] = (e * 61 + i) % T; c.weight[i] = 0.05f + 0.01f * (float)((e + i) % 10); }
                g.push_back(c);
            }
            o[m].assign((size_t)T * L, 0.f);
            pool.run_groups(g.data(), ex, lat.data(), o[m].data(), T, L, I, 16.f);
        }
        double d = 0, n = 0;
        for (size_t i = 0; i < o[0].size(); ++i) { d += ((double)o[0][i] - o[1][i]) * ((double)o[0][i] - o[1][i]); n += (double)o[0][i] * o[0][i]; }
        const double rel = std::sqrt(d / n);
        const bool same = n > 0 && rel < 1e-3;
        ok &= same;
        std::printf("[%s]   %d experts x %d of %d tokens: relative difference by row / by column %.2g\n", same ? "PASS/CHECK" : "FAIL", ex, per, T, rel);
    }
    return ok;
}

// GDP input convolution for long chunks: straight from the fused rows against split plus convolution, bit for bit, two chunks in a row.
static bool test_gdp_conv_rows() {
    const int dq = 3072, dk = 9216, dv = 4608, dg = 1536, dd = 24, db = 72, F = dq + dk + dv + dg + dd + db;
    std::mt19937 rng(4242); std::normal_distribution<float> nd(0.f, 1.5f);
    std::vector<uint16_t> pool(1 << 20); for (auto& v : pool) v = f32_to_bf16(nd(rng));
    auto make = [&](size_t n, size_t off) { std::vector<uint16_t> h(n); for (size_t i = 0; i < n; ++i) h[i] = pool[(i + off + (i >> 20) * 7919) & (pool.size() - 1)];
        __nv_bfloat16* d; cudaMalloc(&d, n * 2); cudaMemcpy(d, h.data(), n * 2, cudaMemcpyHostToDevice); return d; };
    auto raw = [](size_t n) { __nv_bfloat16* d; cudaMalloc(&d, n * 2); return d; };
    bool ok = true;
    for (int T : {8192, 1001}) {
        const size_t t = (size_t)T; const int C[3] = {dq, dk, dv}, D[3] = {dg, dd, db};
        auto* fused = make(t * F, 5);
        __nv_bfloat16 *sp[3], *co[3], *cn[3], *w[3], *so[3], *sn[3], *to[3], *tn[3];
        for (int i = 0; i < 3; ++i) { sp[i] = raw(t * C[i]); co[i] = raw(t * C[i]); cn[i] = raw(t * C[i]); w[i] = make((size_t)C[i] * 4, 31 + i); so[i] = make((size_t)C[i] * 3, 77 + i); sn[i] = make((size_t)C[i] * 3, 77 + i); to[i] = raw(t * D[i]); tn[i] = raw(t * D[i]); }
        cudaEvent_t e[4]; for (auto& x : e) cudaEventCreate(&x);
        std::vector<float> ms[3];
        size_t differ = 0;
        const bool on = nc_gdp_conv_rows_ok(dq, dk, dv, dg, dd, db, T);
        for (int it = 0; it < 7 && on; ++it) {
            cudaEventRecord(e[0]);
            nc_split_6_bf16(fused, sp[0], dq, sp[1], dk, sp[2], dv, to[0], dg, to[1], dd, to[2], db, T, nullptr);
            cudaEventRecord(e[1]);
            nc_gdp_conv1d_silu_qkv(sp[0], co[0], so[0], w[0], dq, sp[1], co[1], so[1], w[1], dk, sp[2], co[2], so[2], w[2], dv, T, nullptr, nullptr, nullptr, nullptr);
            cudaEventRecord(e[2]);
            nc_gdp_tail_cols(fused + dq + dk + dv, F, tn[0], dg, tn[1], dd, tn[2], db, T, nullptr);
            nc_gdp_conv_rows(fused, cn[0], sn[0], w[0], dq, F, fused + dq, cn[1], sn[1], w[1], dk, F, fused + dq + dk, cn[2], sn[2], w[2], dv, F, T, nullptr);
            cudaEventRecord(e[3]); cudaEventSynchronize(e[3]);
            for (int i = 0; i < 3; ++i) { float x = 0; cudaEventElapsedTime(&x, e[i], e[i + 1]); ms[i].push_back(x); }
            if (it > 1) continue;
            auto cmp = [&](__nv_bfloat16* a, __nv_bfloat16* b, size_t n) { std::vector<uint16_t> x(n), y(n); cudaMemcpy(x.data(), a, n * 2, cudaMemcpyDeviceToHost); cudaMemcpy(y.data(), b, n * 2, cudaMemcpyDeviceToHost); for (size_t i = 0; i < n; ++i) differ += x[i] != y[i]; };
            for (int i = 0; i < 3; ++i) { cmp(co[i], cn[i], t * C[i]); cmp(so[i], sn[i], (size_t)C[i] * 3); cmp(to[i], tn[i], t * D[i]); }
        }
        if (on) {
            for (auto& m : ms) std::sort(m.begin(), m.end());
            ok &= differ == 0;
            std::printf("[%s] GDP split and convolution, %d tokens: split %.3f ms + convolution %.3f ms, in one step %.3f ms, %zu values differ\n", differ == 0 ? "PASS/CHECK" : "FAIL", T, ms[0][3], ms[1][3], ms[2][3], differ);
        }
        for (auto& x : e) cudaEventDestroy(x);
        cudaFree(fused); for (int i = 0; i < 3; ++i) for (auto* p : {sp[i], co[i], cn[i], w[i], so[i], sn[i], to[i], tn[i]}) cudaFree(p);
    }
    return ok;
}

// What the matrix units reach without memory traffic, next to the library's large bf16 multiply. Run with NC_TEST_ONLY=peak.
namespace strata::nemochonk { double nc_hip_wmma_peak(int kind, int ch, bool share, int groups, int iters, float* out);
extern int nc_hip_gemm_mode;
extern long nc_hip_gemm_count; }
static bool test_big_gemm() {  // own bf16 multiply: against an exact CPU reference and the library, odd sizes, nothing written past the end
    bool ok = true; const int old = nc_hip_gemm_mode; cublasHandle_t bl; cublasCreate(&bl);
    for (auto [M, N, K] : {std::array<int, 3>{256, 256, 32}, {257, 1000, 96}, {513, 304, 768}, {1001, 2056, 256}, {300, 768, 3072}}) {
        std::vector<uint16_t> ha((size_t)M * K), hw((size_t)N * K); uint32_t x = 99 + M;
        auto fill = [&](std::vector<uint16_t>& h) { for (auto& v : h) { x = x * 1664525u + 1013904223u; const float u = (float)(int)(x >> 12) * 1e-6f - 0.524f; v = f32_to_bf16(u * ((x >> 8) % 37 == 0 ? 300.f : 1.f)); } };
        fill(ha); fill(hw);
        __nv_bfloat16 *A, *W, *C; float* F; const size_t nc = (size_t)M * N, pad = 4096;
        cudaMalloc(&A, ha.size() * 2); cudaMalloc(&W, hw.size() * 2); cudaMalloc(&C, (nc + pad) * 2); cudaMalloc(&F, (nc + pad) * 4);
        cudaMemcpy(A, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(W, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
        std::vector<float> fa(ha.size()), fw(hw.size()); for (size_t i = 0; i < fa.size(); ++i) fa[i] = bf16_to_f32(ha[i]); for (size_t i = 0; i < fw.size(); ++i) fw[i] = bf16_to_f32(hw[i]);
        std::vector<double> ref(nc); double t = 0;
        for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) { double v = 0; for (int k = 0; k < K; ++k) v += (double)fa[(size_t)m * K + k] * fw[(size_t)n * K + k]; ref[(size_t)m * N + n] = v; t += v * v; }
        double err[2][2]; size_t past = 0;
        for (int mode = 0; mode < 2; ++mode) {
            nc_hip_gemm_mode = mode; cudaMemset(C, 0x5a, (nc + pad) * 2); cudaMemset(F, 0x5a, (nc + pad) * 4);
            nc_bf16_linear(bl, A, W, C, M, N, K, nullptr, nullptr); nc_bf16_linear_f32(bl, A, W, F, M, N, K, nullptr, nullptr); cudaDeviceSynchronize();
            std::vector<uint16_t> c(nc + pad); std::vector<uint32_t> f(nc + pad);
            cudaMemcpy(c.data(), C, c.size() * 2, cudaMemcpyDeviceToHost); cudaMemcpy(f.data(), F, f.size() * 4, cudaMemcpyDeviceToHost);
            double e0 = 0, e1 = 0;
            for (size_t i = 0; i < nc; ++i) { float g; std::memcpy(&g, &f[i], 4); const double a = bf16_to_f32(c[i]) - ref[i], b = g - ref[i]; e0 += a * a; e1 += b * b; }
            for (size_t i = nc; i < nc + pad; ++i) past += (c[i] != 0x5a5a) + (f[i] != 0x5a5a5a5au);
            err[mode][0] = std::sqrt(e0 / t); err[mode][1] = std::sqrt(e1 / t);
        }
        const bool good = past == 0 && err[1][0] <= err[0][0] * 1.02 + 1e-9 && err[1][1] <= err[0][1] * 1.1 + 1e-9 && err[1][0] < 4e-3;
        std::printf("  gemm %dx%dx%d: bf16 error own %.3e library %.3e, f32 own %.3e library %.3e, written past the end %zu%s\n", M, N, K, err[1][0], err[0][0], err[1][1], err[0][1], past, good ? "" : "  FAIL");
        ok = ok && good; cudaFree(A); cudaFree(W); cudaFree(C); cudaFree(F);
    }
    for (auto [M, N, K] : {std::array<int, 3>{1001, 2056, 768}, {2048, 18528, 3072}}) {  // stored as Q8_0, the way the model's layers arrive
        std::vector<uint8_t> raw((size_t)N * K / 32 * 34); uint32_t x = 5; std::vector<uint16_t> ha((size_t)M * K);
        for (size_t i = 0; i < raw.size(); ++i) { x = x * 1664525u + 1013904223u; raw[i] = i % 34 == 0 ? 0 : i % 34 == 1 ? 0x2c + (x >> 30) : (uint8_t)(x >> 24); }
        for (auto& v : ha) { x = x * 1664525u + 1013904223u; v = f32_to_bf16((float)(int)(x >> 12) * 1e-6f - 0.524f); }
        uint8_t* R; __nv_bfloat16 *A, *S, *C; const size_t nc = (size_t)M * N;
        cudaMalloc(&R, raw.size()); cudaMalloc(&A, ha.size() * 2); cudaMalloc(&S, (size_t)N * K * 2); cudaMalloc(&C, nc * 2);
        cudaMemcpy(R, raw.data(), raw.size(), cudaMemcpyHostToDevice); cudaMemcpy(A, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice);
        NcLinearWeight w; w.raw = R; w.N = N; w.K = K; w.qtype = NcQuantType::Q8_0;
        std::vector<uint16_t> o[2]; long used[2];
        for (int mode = 0; mode < 2; ++mode) {
            nc_hip_gemm_mode = mode; const long before = nc_hip_gemm_count; cudaMemset(C, 0, nc * 2);
            nc_linear(bl, A, w, C, M, S, nullptr, nullptr, nullptr, (size_t)N * K); cudaDeviceSynchronize();
            used[mode] = nc_hip_gemm_count - before; o[mode].resize(nc); cudaMemcpy(o[mode].data(), C, nc * 2, cudaMemcpyDeviceToHost);
        }
        double e = 0, t = 0; size_t diff = 0;
        for (size_t i = 0; i < nc; ++i) { const double a = bf16_to_f32(o[0][i]), b = bf16_to_f32(o[1][i]); e += (a - b) * (a - b); t += a * a; diff += o[0][i] != o[1][i]; }
        const bool good = used[0] == 0 && used[1] == 1 && t > 0 && std::sqrt(e / t) < 5e-4;
        std::printf("  gemm, stored as Q8_0, %dx%dx%d: own multiply ran %ld time(s), %zu of %zu values differ from the library, relative difference %.2e%s\n", M, N, K, used[1], diff, nc, std::sqrt(e / t), good ? "" : "  FAIL");
        ok = ok && good; cudaFree(R); cudaFree(A); cudaFree(S); cudaFree(C);
    }
    nc_hip_gemm_mode = old; cublasDestroy(bl);
    return ok;
}
static bool bench_gemm_shapes() {  // NC_TEST_ONLY=gemmbench: own multiply against the library, speed and difference
    cublasHandle_t bl; cublasCreate(&bl); cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    auto run = [&](auto&& f) { std::vector<float> ms; for (int it = 0; it < 7; ++it) { cudaEventRecord(a); f(); cudaEventRecord(b); cudaEventSynchronize(b); float m = 0; cudaEventElapsedTime(&m, a, b); ms.push_back(m); } std::sort(ms.begin(), ms.end()); return ms[3]; };
    for (auto [M, N, K] : {std::array<int, 3>{12288, 18528, 3072}, {12288, 4096, 3072}, {12288, 3072, 12288}, {12288, 768, 3072}, {1001, 18528, 3072}}) {
        __nv_bfloat16 *A, *W, *C; cudaMalloc(&A, (size_t)M * K * 2); cudaMalloc(&W, (size_t)N * K * 2); cudaMalloc(&C, (size_t)M * N * 2);
        std::vector<uint16_t> h((size_t)std::max(M, N) * K), r((size_t)M * N), o((size_t)M * N);
        uint32_t x = 12345; for (auto& v : h) { x = x * 1664525u + 1013904223u; v = f32_to_bf16((float)(int)(x >> 12) * 1e-6f - 0.5f); }
        cudaMemcpy(A, h.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice); cudaMemcpy(W, h.data(), (size_t)N * K * 2, cudaMemcpyHostToDevice);
        NcLinearWeight w; w.bf16 = W; w.N = N; w.K = K; w.qtype = NcQuantType::BF16;
        const double ops = 2.0 * M * N * K;
        nc_hip_gemm_mode = 0;
        float m = run([&] { nc_linear(bl, A, w, C, M, nullptr, nullptr); });
        cudaMemcpy(r.data(), C, r.size() * 2, cudaMemcpyDeviceToHost);
        std::printf("%d tokens, %d -> %d: library %.1f TFLOPS (%.2f ms)\n", M, K, N, ops / m * 1e-9, m);
        nc_hip_gemm_mode = 1; cudaMemset(C, 0, (size_t)M * N * 2);
        m = run([&] { nc_linear(bl, A, w, C, M, nullptr, nullptr); });
        cudaMemcpy(o.data(), C, o.size() * 2, cudaMemcpyDeviceToHost);
        size_t diff = 0; for (size_t i = 0; i < o.size(); ++i) diff += o[i] != r[i];
        std::printf("   own: %.1f TFLOPS (%.2f ms), %zu of %zu values differ\n", ops / m * 1e-9, m, diff, o.size());
        std::fflush(stdout); cudaFree(A); cudaFree(W); cudaFree(C);
    }
    cublasDestroy(bl); cudaEventDestroy(a); cudaEventDestroy(b);
    return true;
}
static bool bench_wmma_peak() {
    float* out; cudaMalloc(&out, 4096 * 4);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    struct { int kind, ch; bool share; } v[] = {{0, 2, false}, {0, 4, false}, {0, 8, false}, {0, 4, true}, {0, 8, true}, {1, 4, false}, {1, 8, false}, {1, 8, true}};
    for (auto& x : v) for (int per : {1, 2, 4}) {
        std::vector<float> ms; double ops = 0;
        for (int it = 0; it < 5; ++it) {
            cudaEventRecord(a); ops = nc_hip_wmma_peak(x.kind, x.ch, x.share, 96 * per * 2, 8192 / x.ch, out); cudaEventRecord(b); cudaEventSynchronize(b);
            float m = 0; cudaEventElapsedTime(&m, a, b); ms.push_back(m);
        }
        std::sort(ms.begin(), ms.end());
        std::printf("peak %s, %d sums per wave%s, %d groups per unit: %.1f TFLOPS (%.2f ms)\n", x.kind ? "f16 " : "bf16", x.ch, x.share ? ", shared input" : "", 2 * per, ops / ms[2] * 1e-9, ms[2]);
    }
    cublasHandle_t bl; cublasCreate(&bl);
    for (auto [M, N, K] : {std::array<int, 3>{12288, 18528, 3072}, {12288, 4096, 3072}, {12288, 3072, 4096}, {12288, 12288, 3072}}) {
        __nv_bfloat16 *A, *W, *C; cudaMalloc(&A, (size_t)M * K * 2); cudaMalloc(&W, (size_t)N * K * 2); cudaMalloc(&C, (size_t)M * N * 2);
        std::vector<uint16_t> h((size_t)std::max(M, N) * K); for (size_t i = 0; i < h.size(); ++i) h[i] = f32_to_bf16((float)((i * 7919) % 1000) * 1e-3f - 0.5f);
        cudaMemcpy(A, h.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice); cudaMemcpy(W, h.data(), (size_t)N * K * 2, cudaMemcpyHostToDevice);
        NcLinearWeight w; w.bf16 = W; w.N = N; w.K = K; w.qtype = NcQuantType::BF16;
        std::vector<float> ms;
        for (int it = 0; it < 7; ++it) { cudaEventRecord(a); nc_linear(bl, A, w, C, M, nullptr, nullptr); cudaEventRecord(b); cudaEventSynchronize(b); float m = 0; cudaEventElapsedTime(&m, a, b); ms.push_back(m); }
        std::sort(ms.begin(), ms.end());
        std::printf("library bf16, %d tokens, %d -> %d: %.1f TFLOPS (%.2f ms)\n", M, K, N, 2.0 * M * N * K / ms[3] * 1e-9, ms[3]);
        cudaFree(A); cudaFree(W); cudaFree(C);
    }
    cublasDestroy(bl); cudaEventDestroy(a); cudaEventDestroy(b); cudaFree(out);
    return true;
}

#if defined(STRATA_USE_HIP)
namespace strata::nemochonk { extern int nc_hip_expert_decode; void nc_hip_expert_decode_table(uint32_t*, uint32_t*); }
// The model's expert shape (768 -> 4096 -> 768), many experts per launch: both weight decoders must agree, and how long each takes.
static bool test_expert_decode_bench() {
    const int L = 768, I = 4096, X = 64;
    bool ok = true;
    {
        uint32_t *d0, *d1; std::vector<uint32_t> h0(65536), h1(65536);
        cudaMalloc(&d0, 65536 * 4); cudaMalloc(&d1, 65536 * 4);
        strata::nemochonk::nc_hip_expert_decode_table(d0, d1);
        cudaDeviceSynchronize();
        cudaMemcpy(h0.data(), d0, 65536 * 4, cudaMemcpyDeviceToHost); cudaMemcpy(h1.data(), d1, 65536 * 4, cudaMemcpyDeviceToHost);
        cudaFree(d0); cudaFree(d1);
        auto half = [](uint32_t b) { b &= 0xffffu; const int ex = (b >> 10) & 31, m = b & 1023; const double v = ex == 31 ? (m ? NAN : INFINITY) : ex ? std::ldexp(1024 + m, ex - 25) : std::ldexp(m, -24); return (b & 0x8000u) ? -v : v; };
        int shown = 0, lo = 256, hi = -1;
        for (int e = 0; e < 256; ++e) {
            int n = 0; double a = 0, b = 0; int yy = 0;
            for (int y = 0; y < 256; ++y) for (int q = 0; q < 2; ++q) {
                const double o = half(h0[e * 256 + y] >> (16 * q)), w = half(h1[e * 256 + y] >> (16 * q));
                if (!(o == w)) { if (!n++) { a = o; b = w; yy = y; } }
            }
            if (n) { ++shown; lo = std::min(lo, e); hi = std::max(hi, e); if (e < 140 || e > 250) std::printf("[CHECK] decode table: scale byte %d: %d of 512 values differ, e.g. pair %d: old %.6g new %.6g\n", e, n, yy, a, b); }
        }
        const bool same = lo >= 140;  // from 140 on (weights of 4,096 and more) the f16 scale overflows; the model's largest sampled scale is 124
        std::printf("[%s] Expert decode table: every weight value equal for scale bytes 0 to %d\n", same ? "PASS/CHECK" : "FAIL", lo - 1);
        ok &= same;
    }
    for (const auto& [cnt, lo] : {std::pair<int, int>{64, 114}, {40, 114}, {12, 114}, {40, 100}}) {  // below 114 weights can be subnormal in f16
        const int G = 8192 / 64, T = G * cnt;
        const size_t pb = (size_t)L * I / 2, sb = (size_t)L * I / 32, eb = 2 * (pb + sb);
        std::mt19937 rng(77);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<uint8_t> hw(eb * X);
        for (size_t i = 0; i + 4 <= hw.size(); i += 4) { const uint32_t r = rng(); std::memcpy(&hw[i], &r, 4); }
        for (int x = 0; x < X; ++x) for (int k = 0; k < 2; ++k) for (size_t i = 0; i < sb; ++i) hw[x * eb + k * (pb + sb) + pb + i] = (uint8_t)(i % 97 == 0 ? 0 : lo + rng() % (122 - lo));
        std::vector<uint16_t> hl((size_t)T * L);
        for (auto& v : hl) v = f32_to_bf16(dist(rng) * 8.0f);
        std::vector<int32_t> ht(T); std::vector<float> hwt(T, 0.25f);
        for (int t = 0; t < T; ++t) ht[t] = t;
        uint8_t* dw; __nv_bfloat16 *dl, *di; float *da, *dwt; int32_t* dt; GpuExpertGroup* dg;
        cudaMalloc(&dw, hw.size()); cudaMalloc(&dl, hl.size() * 2); cudaMalloc(&di, (size_t)T * I * 2);
        cudaMalloc(&da, (size_t)T * L * 4); cudaMalloc(&dt, T * 4); cudaMalloc(&dwt, T * 4); cudaMalloc(&dg, G * sizeof(GpuExpertGroup));
        std::vector<GpuExpertGroup> hg;
        for (int g = 0; g < G; ++g) { const uint8_t* p = dw + (g % X) * eb; hg.push_back({p, p + pb, p + pb + sb, p + 2 * pb + sb, g * cnt, cnt}); }
        cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice); cudaMemcpy(dl, hl.data(), hl.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dt, ht.data(), T * 4, cudaMemcpyHostToDevice); cudaMemcpy(dwt, hwt.data(), T * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dg, hg.data(), G * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
        std::vector<float> out[2]; float ms[2] = {0, 0}; double self[2] = {0, 0};
        const int keep = strata::nemochonk::nc_hip_expert_decode;
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int it = 0; it < 60; ++it) nc_mxfp4_experts_gpu_grouped(dl, dg, G, dt, dwt, di, da, L, I, 16.0f, nullptr, true);  // raise the clocks first
        for (int round = 0; round < 2; ++round) for (int m = 0; m < 2; ++m) {
            strata::nemochonk::nc_hip_expert_decode = m;
            cudaMemset(da, 0, (size_t)T * L * 4);
            std::vector<float> each;
            for (int it = 0; it < 21; ++it) {
                cudaEventRecord(e0);
                nc_mxfp4_experts_gpu_grouped(dl, dg, G, dt, dwt, di, da, L, I, 16.0f, nullptr, true);
                cudaEventRecord(e1); cudaEventSynchronize(e1);
                float one = 0; cudaEventElapsedTime(&one, e0, e1); each.push_back(one);
            }
            std::sort(each.begin(), each.end()); ms[m] = each[10] * 20;  // median
            std::vector<float> now((size_t)T * L); cudaMemcpy(now.data(), da, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
            if (round) for (size_t i = 0; i < now.size(); ++i) self[m] = std::max(self[m], (double)std::abs(now[i] - out[m][i]));
            out[m] = now;
        }
        if (cnt == 40) {  // where do they part? One launch each, first and second matrix apart, against exact sums on the CPU
            std::vector<uint16_t> in[2]; std::vector<float> ac[2];
            for (int m = 0; m < 2; ++m) {
                strata::nemochonk::nc_hip_expert_decode = m;
                cudaMemset(da, 0, (size_t)T * L * 4); cudaMemset(di, 0, (size_t)T * I * 2);
                nc_mxfp4_experts_gpu_grouped(dl, dg, G, dt, dwt, di, da, L, I, 16.0f, nullptr, true);
                cudaDeviceSynchronize();
                in[m].resize((size_t)T * I); ac[m].resize((size_t)T * L);
                cudaMemcpy(in[m].data(), di, in[m].size() * 2, cudaMemcpyDeviceToHost); cudaMemcpy(ac[m].data(), da, ac[m].size() * 4, cudaMemcpyDeviceToHost);
            }
            size_t ni = 0, na = 0; int shown = 0;
            for (size_t i = 0; i < in[0].size(); ++i) ni += bf16_to_f32(in[0][i]) != bf16_to_f32(in[1][i]);
            for (size_t i = 0; i < ac[0].size(); ++i) na += ac[0][i] != ac[1][i];
            std::printf("[CHECK] one launch: first matrix %zu of %zu values differ, second %zu of %zu\n", ni, in[0].size(), na, ac[0].size());
            const double mag[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
            {   // second matrix against exact sums, each version with its own first-matrix output
                double e2[2] = {0, 0}, worst[2] = {0, 0}, ref2 = 0; int n = 0;
                for (int t = 0; t < T; t += 37) for (int r = t % 5; r < L; r += 41, ++n) {
                    const uint8_t* ew = hw.data() + (size_t)((t / cnt) % X) * eb + pb + sb;
                    for (int m = 0; m < 2; ++m) {
                        double sum = 0;
                        for (int k = 0; k < I; ++k) {
                            const int nb = (ew[(size_t)r * I / 2 + k / 2] >> ((k & 1) * 4)) & 15, sc = ew[pb + (size_t)r * I / 32 + k / 32];
                            sum += (nb & 8 ? -1 : 1) * mag[nb & 7] * (sc ? std::ldexp(1.0, sc - 127) : 0.0) * bf16_to_f32(in[m][(size_t)t * I + k]);
                        }
                        const double err = std::abs(ac[m][(size_t)t * L + r] - 0.25 * sum);
                        e2[m] += err * err; worst[m] = std::max(worst[m], err);
                        if (!m) ref2 += 0.0625 * sum * sum;
                    }
                }
                const bool close = e2[1] <= 1.21 * e2[0] && std::sqrt(e2[1] / n) < 1e-5 * std::sqrt(ref2 / n);
                ok &= close;
                std::printf("[%s] Expert decode against exact sums, %d values: old rms error %.4g worst %.4g | new rms %.4g worst %.4g | typical value %.4g\n", close ? "PASS/CHECK" : "FAIL", n, std::sqrt(e2[0] / n), worst[0], std::sqrt(e2[1] / n), worst[1], std::sqrt(ref2 / n));
            }
            for (size_t i = 0; i < in[0].size() && shown < 6; ++i) {
                if (bf16_to_f32(in[0][i]) == bf16_to_f32(in[1][i])) continue;
                const int t = (int)(i / I), r = (int)(i % I); const uint8_t* ew = hw.data() + (size_t)((t / cnt) % X) * eb;
                double sum = 0, big = 0;
                for (int k = 0; k < L; ++k) {
                    const int nb = (ew[(size_t)r * L / 2 + k / 2] >> ((k & 1) * 4)) & 15, sb_ = ew[pb + (size_t)r * L / 32 + k / 32];
                    const double v = (nb & 8 ? -1 : 1) * mag[nb & 7] * (sb_ ? std::ldexp(1.0, sb_ - 127) : 0.0) * bf16_to_f32(hl[(size_t)t * L + k]);
                    sum += v; big = std::max(big, std::abs(v));
                }
                const double c = sum > 0 ? 16.0 * std::tanh(sum / 16.0) : 0.0;
                std::printf("[CHECK]   token %d row %d: exact sum %.9g, before squaring %.9g, squared %.9g | old %.9g new %.9g\n", t, r, sum, c, c * c, bf16_to_f32(in[0][i]), bf16_to_f32(in[1][i]));
                ++shown;
            }
        }
        strata::nemochonk::nc_hip_expert_decode = keep;
        double md = 0, mx = 0;
        for (size_t i = 0; i < out[0].size(); ++i) { md = std::max(md, (double)std::abs(out[0][i] - out[1][i])); mx = std::max(mx, (double)std::abs(out[0][i])); }
        const bool pass = mx > 0 && md < 5e-3 * mx;  // the sums round differently in the last bits, see the exact-sum check
        const double tf = 2.0 * 2 * L * I * T / 1e12;
        std::printf("[%s] Expert decode (%d groups x %d tokens, scales from %d): max diff %.3g of %.3g (old against itself %.3g, new %.3g) | old %.3f ms (%.1f TFLOPS), new %.3f ms (%.1f TFLOPS), %.2fx\n", pass ? "PASS/CHECK" : "FAIL", G, cnt, lo, md, mx, self[0], self[1],
                    ms[0] / 20, tf / (ms[0] / 20e3), ms[1] / 20, tf / (ms[1] / 20e3), ms[0] / ms[1]);
        ok &= pass;
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(dw); cudaFree(dl); cudaFree(di); cudaFree(da); cudaFree(dt); cudaFree(dwt); cudaFree(dg);
    }
    return ok;
}
#endif

static bool test_gdp_warp_fast_paths() {
    bool ok = true;
    /* 1. nc_gdp_recurrence with ssm_hist != nullptr (MTP rollback snapshots) + hh_outer + prebaked A */
    {
        const int T = 4, H = 24, dk = 128, dv = 64, n_hh = 3;
        const float decay_lb = -20.0f;
        std::mt19937 rng(4242);
        std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
        auto mk_bf16 = [&](size_t n) {
            std::vector<uint16_t> v(n);
            for (auto& x : v) x = f32_to_bf16(dist(rng));
            return v;
        };
        auto hq = mk_bf16((size_t)T * H * dk);
        auto hk = mk_bf16((size_t)T * H * n_hh * dk);
        auto hv = mk_bf16((size_t)T * H * n_hh * dv);
        auto hdec = mk_bf16((size_t)T * H);
        auto hbet = mk_bf16((size_t)T * H * n_hh);
        std::vector<float> hA(H), hdt(H), hssm0((size_t)H * dv * dk);
        for (int h = 0; h < H; ++h) { hA[h] = -std::exp(dist(rng)); hdt[h] = dist(rng); }
        for (auto& x : hssm0) x = dist(rng) * 0.25f;

        std::vector<float> ref_s = hssm0;
        std::vector<float> ref_hist((size_t)T * H * dv * dk, 0.0f);
        std::vector<float> ref_o((size_t)T * H * dv, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                float d_in = bf16_to_f32(hdec[(size_t)t * H + h]) + hdt[h];
                float sp = (d_in <= 20.0f) ? std::log1p(std::exp(d_in)) : d_in;
                float dec_f = std::exp(std::max(hA[h] * sp, decay_lb));
                float* S = ref_s.data() + (size_t)h * dv * dk;
                for (int i = 0; i < dv * dk; ++i) S[i] *= dec_f;
                for (int hh = 0; hh < n_hh; ++hh) {
                    size_t kh = ((size_t)t * n_hh + hh) * H + h;
                    double ksq = 0.0;
                    std::vector<double> kf(dk);
                    for (int i = 0; i < dk; ++i) { kf[i] = bf16_to_f32(hk[kh * dk + i]); ksq += kf[i] * kf[i]; }
                    double kinv = 1.0 / std::sqrt(ksq + 1e-6);
                    for (int i = 0; i < dk; ++i) kf[i] *= kinv;
                    double bet = 1.0 / (1.0 + std::exp(-(double)bf16_to_f32(hbet[kh])));
                    for (int r = 0; r < dv; ++r) {
                        double kv = 0.0;
                        for (int i = 0; i < dk; ++i) kv += (double)S[(size_t)r * dk + i] * kf[i];
                        double delta = ((double)bf16_to_f32(hv[kh * dv + r]) - kv) * bet;
                        for (int i = 0; i < dk; ++i) S[(size_t)r * dk + i] = (float)((double)S[(size_t)r * dk + i] + delta * kf[i]);
                    }
                }
                double qsq = 0.0;
                std::vector<double> qf(dk);
                for (int i = 0; i < dk; ++i) { qf[i] = bf16_to_f32(hq[((size_t)t * H + h) * dk + i]); qsq += qf[i] * qf[i]; }
                double qinv = 1.0 / (std::sqrt(qsq + 1e-6) * std::sqrt((double)dk));
                for (int i = 0; i < dk; ++i) qf[i] *= qinv;
                for (int r = 0; r < dv; ++r) {
                    double acc = 0.0;
                    for (int i = 0; i < dk; ++i) acc += (double)S[(size_t)r * dk + i] * qf[i];
                    ref_o[((size_t)t * H + h) * dv + r] = (float)acc;
                }
                std::memcpy(ref_hist.data() + ((size_t)t * H + h) * dv * dk, S, (size_t)dv * dk * sizeof(float));
            }
        }

        __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *dout;
        float *dA, *ddt, *dssm, *dhist;
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
        cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2); cudaMalloc(&dout, ref_o.size() * 2);
        cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4);
        cudaMalloc(&dssm, hssm0.size() * 4); cudaMalloc(&dhist, ref_hist.size() * 4);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dssm, hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);

        nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout,
                          T, H, dk, dv, n_hh, decay_lb, nullptr, dhist, true, true);
        cudaDeviceSynchronize();
        std::vector<uint16_t> go(ref_o.size());
        std::vector<float> gs(ref_s.size()), gh(ref_hist.size());
        cudaMemcpy(go.data(), dout, go.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(gs.data(), dssm, gs.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gh.data(), dhist, gh.size() * 4, cudaMemcpyDeviceToHost);
        double max_o = 0.0, max_s = 0.0, max_h = 0.0;
        for (size_t i = 0; i < go.size(); ++i)
            max_o = std::max(max_o, (double)std::abs(bf16_to_f32(go[i]) - bf16_to_f32(f32_to_bf16(ref_o[i]))));
        for (size_t i = 0; i < gs.size(); ++i) max_s = std::max(max_s, (double)std::abs(gs[i] - ref_s[i]));
        for (size_t i = 0; i < gh.size(); ++i) max_h = std::max(max_h, (double)std::abs(gh[i] - ref_hist[i]));
        bool pass = (max_o <= 1e-2 && max_s < 1e-4 && max_h < 1e-4);
        std::printf("[%s] GDP warp128x8 MTP+ssm_hist+hh_outer (T=4, H=24): max_o=%.6f max_s=%.2e max_hist=%.2e\n",
                    pass ? "PASS/CHECK" : "FAIL", max_o, max_s, max_h);
        ok &= pass;
        cudaFree(dhist); cudaFree(dssm); cudaFree(ddt); cudaFree(dA);
        cudaFree(dout); cudaFree(dbet); cudaFree(ddec); cudaFree(dvp); cudaFree(dkp); cudaFree(dq);
    }

    /* 2. nc_gdp_o_norm_gated prefill warp64 path (T=64, H=24, dv=64, out_act_q8=nullptr) */
    {
        const int T = 64, H = 24, dv = 64;
        const float eps = 1e-5f;
        std::mt19937 rng(5151);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<uint16_t> hx((size_t)T * H * dv), hz((size_t)T * H * dv), hw((size_t)H * dv);
        for (auto& x : hx) x = f32_to_bf16(dist(rng));
        for (auto& x : hz) x = f32_to_bf16(dist(rng));
        for (auto& x : hw) x = f32_to_bf16(dist(rng) + 1.0f);
        __nv_bfloat16 *dx, *dz, *dw, *dout;
        cudaMalloc(&dx, hx.size() * 2); cudaMalloc(&dz, hz.size() * 2);
        cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dout, hx.size() * 2);
        cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dz, hz.data(), hz.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
        nc_gdp_o_norm_gated(dx, dz, dw, dout, T, H, dv, eps, nullptr, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint16_t> go(hx.size());
        cudaMemcpy(go.data(), dout, go.size() * 2, cudaMemcpyDeviceToHost);
        double max_d = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                size_t base = ((size_t)t * H + h) * dv;
                double ss = 0.0;
                double g[64];
                for (int i = 0; i < dv; ++i) {
                    double zv = bf16_to_f32(hz[base + i]);
                    g[i] = bf16_to_f32(hx[base + i]) * (zv / (1.0 + std::exp(-zv)));
                    ss += g[i] * g[i];
                }
                double inv = 1.0 / std::sqrt(ss / (double)dv + (double)eps);
                for (int i = 0; i < dv; ++i) {
                    float ref = bf16_to_f32(f32_to_bf16((float)(g[i] * inv * (double)bf16_to_f32(hw[(size_t)h * dv + i]))));
                    max_d = std::max(max_d, (double)std::abs(bf16_to_f32(go[base + i]) - ref));
                }
            }
        }
        bool pass = (max_d <= 1e-2);
        std::printf("[%s] GDP o_norm_gated warp64 prefill (T=64, H=24, dv=64): max_abs=%.6f\n",
                    pass ? "PASS/CHECK" : "FAIL", max_d);
        ok &= pass;
        cudaFree(dout); cudaFree(dw); cudaFree(dz); cudaFree(dx);
    }
    return ok;
}

static bool test_prefix_split_pos() {
    constexpr int EOS = 2, INST = 3, INST_END = 4, THINK = 34, THINK_END = 35;
    bool ok = true;
    // Turn 1 reasoning_effort=none: ends with [/INST][THINK][/THINK] -> split right after [/INST]
    const std::vector<int> t1_none = {1, INST, 100, 101, INST_END, THINK, THINK_END};
    ok &= (nc_prefix_split_pos(t1_none.data(), (int)t1_none.size(), 0, EOS, INST_END) == 5);
    // Turn 2 reasoning_effort=none: prefers deeper Turn 2 [/INST] over Turn 1 EOS
    const std::vector<int> t2_none = {1, INST, 100, INST_END, 200, EOS, INST, 300, INST_END, THINK, THINK_END};
    ok &= (nc_prefix_split_pos(t2_none.data(), (int)t2_none.size(), 4, EOS, INST_END) == 9);
    // Turn 1 reasoning_effort=low: ends right on [/INST] -> 0 (end-of-prefill checkpoints it)
    const std::vector<int> t1_low = {1, INST, 100, 101, INST_END};
    ok &= (nc_prefix_split_pos(t1_low.data(), (int)t1_low.size(), 0, EOS, INST_END) == 0);
    // Turn 2 reasoning_effort=low: splits right after Turn 1 EOS
    const std::vector<int> t2_low = {1, INST, 100, INST_END, 200, EOS, INST, 300, INST_END};
    ok &= (nc_prefix_split_pos(t2_low.data(), (int)t2_low.size(), 4, EOS, INST_END) == 6);
    // Boundary/empty cases
    ok &= (nc_prefix_split_pos(nullptr, 0, 0, EOS, INST_END) == 0);
    ok &= (nc_prefix_split_pos(t1_low.data(), 2, 0, EOS, INST_END) == 0);
    // New tokens of a turn: from the first [INST] in a new chat, else after the last assistant message
    ok &= (nc_new_tokens(t1_none.data(), (int)t1_none.size(), EOS, INST) == 6);
    ok &= (nc_new_tokens(t2_none.data(), (int)t2_none.size(), EOS, INST) == 5);
    ok &= (nc_new_tokens(t2_low.data(), (int)t2_low.size(), EOS, INST) == 3);
    ok &= (nc_new_tokens(nullptr, 0, EOS, INST) == 0);
    std::printf("[%s] Prefix split boundary (reasoning=none / low, turn 1-2): %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_decode_serve_path() {
    bool ok = true;
    ok &= (nc_decode_serve_path("/tmp/a.png") == "/tmp/a.png");
    ok &= (nc_decode_serve_path("/tmp/my%20pic%251.png") == "/tmp/my pic%1.png");
    // Single-pass decode: `%2520` must become literal `%20`, never a space.
    ok &= (nc_decode_serve_path("a%2520b") == "a%20b");
    ok &= (nc_decode_serve_path("trail%") == "trail%");
    ok &= (nc_decode_serve_path("") == "");
    std::printf("[%s] Serve image path percent-decoding: %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

namespace strata::nemochonk { extern int nc_hip_expert_group; extern int nc_hip_expert_step; }
static bool test_expert_groups() {  // 128 tokens per group against 64: same values bit for bit, and time
    using strata::nemochonk::nc_hip_expert_group; using strata::nemochonk::nc_hip_expert_step;
    const int L = 768, I = 4096, X = 64; bool ok = true; const int keep = nc_hip_expert_group, keeps = nc_hip_expert_step;
    const size_t pb = (size_t)L * I / 2, sb = (size_t)L * I / 32, eb = 2 * (pb + sb);
    std::mt19937 rng(7); std::uniform_real_distribution<float> dist(-8.f, 8.f);
    std::vector<uint8_t> hw(eb * X); for (size_t i = 0; i + 4 <= hw.size(); i += 4) { const uint32_t r = rng(); std::memcpy(&hw[i], &r, 4); }
    for (int x = 0; x < X; ++x) for (int k = 0; k < 2; ++k) for (size_t i = 0; i < sb; ++i) hw[x * eb + k * (pb + sb) + pb + i] = (uint8_t)(114 + rng() % 8);
    for (int each : {240, 128, 100, 20, 0}) {  // tokens per expert; 0 = mixed sizes from 1 to 400
        std::vector<int> cnt(X); int T = 0; for (auto& c : cnt) { c = each ? each : 1 + (int)(rng() % 400); T += c; }
        std::vector<uint16_t> hl((size_t)T * L); for (auto& v : hl) v = f32_to_bf16(dist(rng));
        std::vector<int32_t> ht(T); for (int t = 0; t < T; ++t) ht[t] = t; std::shuffle(ht.begin(), ht.end(), rng);
        std::vector<float> hwt(T); for (auto& v : hwt) v = 0.1f + 0.01f * (rng() % 50);
        uint8_t* dw; __nv_bfloat16 *dl, *di; float *da, *dwt; int32_t* dt; GpuExpertGroup* dg;
        cudaMalloc(&dw, hw.size()); cudaMalloc(&dl, hl.size() * 2); cudaMalloc(&di, (size_t)T * I * 2); cudaMalloc(&da, (size_t)T * L * 4); cudaMalloc(&dt, T * 4); cudaMalloc(&dwt, T * 4); cudaMalloc(&dg, (size_t)T * sizeof(GpuExpertGroup));
        cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice); cudaMemcpy(dl, hl.data(), hl.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(dt, ht.data(), T * 4, cudaMemcpyHostToDevice); cudaMemcpy(dwt, hwt.data(), T * 4, cudaMemcpyHostToDevice);
        std::vector<float> out[3]; float ms[3]; cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int v = 0; v < 3; ++v) {
            const int g = v ? 128 : 64; nc_hip_expert_group = g; nc_hip_expert_step = v == 2 ? 64 : 128;
            std::vector<GpuExpertGroup> hg; int off = 0;
            for (int x = 0; x < X; ++x) { const uint8_t* p = dw + x * eb; for (int i = 0; i < cnt[x]; i += g) { const int c = std::min(g, cnt[x] - i); hg.push_back({p, p + pb, p + pb + sb, p + 2 * pb + sb, off, c}); off += c; } }
            cudaMemcpy(dg, hg.data(), hg.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
            std::vector<float> each_ms;
            for (int it = 0; it < 41; ++it) { cudaMemset(da, 0, (size_t)T * L * 4); cudaEventRecord(e0); nc_mxfp4_experts_gpu_grouped(dl, dg, (int)hg.size(), dt, dwt, di, da, L, I, 16.0f, nullptr, true); cudaEventRecord(e1); cudaEventSynchronize(e1); float one = 0; cudaEventElapsedTime(&one, e0, e1); each_ms.push_back(one); }
            std::sort(each_ms.begin(), each_ms.end()); ms[v] = each_ms[20];
            out[v].resize((size_t)T * L); cudaMemcpy(out[v].data(), da, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
        }
        size_t d1 = 0, d2 = 0, nz = 0; for (size_t i = 0; i < out[0].size(); ++i) { d1 += std::memcmp(&out[0][i], &out[1][i], 4) != 0; d2 += std::memcmp(&out[0][i], &out[2][i], 4) != 0; nz += out[0][i] != 0.f; }
        const bool good = d1 == 0 && d2 == 0 && nz > out[0].size() / 2; ok &= good; const double tf = 4.0 * L * I * T * 1e-9;
        std::printf("[%s] Expert groups, %d tokens per expert (%d in all): 64 %.3f ms (%.1f TFLOPS), 128 %.3f ms (%.1f), 128 in short steps %.3f ms (%.1f) | values that differ: %zu, %zu of %zu\n", good ? "PASS/CHECK" : "FAIL", each, T, ms[0], tf / ms[0], ms[1], tf / ms[1], ms[2], tf / ms[2], d1, d2, out[0].size());
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaFree(dw); cudaFree(dl); cudaFree(di); cudaFree(da); cudaFree(dt); cudaFree(dwt); cudaFree(dg);
    }
    nc_hip_expert_group = keep; nc_hip_expert_step = keeps; return ok;
}

int main() {
    if (const char* only = std::getenv("NC_TEST_ONLY"); only && !std::strcmp(only, "gemmbench")) return bench_gemm_shapes() ? 0 : 1;
    if (const char* only = std::getenv("NC_TEST_ONLY"); only && !std::strcmp(only, "peak")) return bench_wmma_peak() ? 0 : 1;
    if (const char* only = std::getenv("NC_TEST_ONLY"); only && !std::strcmp(only, "conv")) return test_gdp_conv_rows() ? 0 : 1;
    if (const char* only = std::getenv("NC_TEST_ONLY"); only && !std::strcmp(only, "gemm")) return test_big_gemm() ? 0 : 1;
    if (const char* only = std::getenv("NC_TEST_ONLY"); only && !std::strcmp(only, "xgroup")) return test_expert_groups() ? 0 : 1;
    if (const char* only = std::getenv("NC_TEST_ONLY"); only && !std::strcmp(only, "cols")) return test_w2_cols() ? 0 : 1;
    if (const char* only = std::getenv("NC_TEST_ONLY"); only && !std::strcmp(only, "gcols")) return test_gpu_cols() ? 0 : 1;
    if (const char* only = std::getenv("NC_TEST_ONLY"); only && !std::strcmp(only, "layerbits")) return test_layer_bits() ? 0 : 1;
    if (const char* only = std::getenv("NC_TEST_ONLY"); only && !std::strcmp(only, "q8")) return test_q8_whole() ? 0 : 1;
    if (const char* only = std::getenv("NC_TEST_ONLY"); only && !std::strcmp(only, "merge")) return test_merged_steps() ? 0 : 1;
    if (const char* only = std::getenv("NC_TEST_ONLY"); only && !std::strcmp(only, "cpu")) return test_cpu_merge() ? 0 : 1;
    if (const char* only = std::getenv("NC_TEST_ONLY"); only && !std::strcmp(only, "wy")) return (test_gdp_wy_large(0, 8192, true) & test_gdp_wy_large(1, 8192, true) & test_gdp_wy_large(1, 8192, false) & test_gdp_wy_large(1, 4097, true) & test_gdp_wy_large(1, 555, false)) ? 0 : 1;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = true;
    ok &= test_auto_cpu_threads();
    ok &= test_f32_to_bf16_cpu();
    ok &= test_mxfp4_cpu_gpu_parity();
    ok &= test_grouped_gpu_vs_cpu_mxfp4();
    ok &= test_gdp_recurrence_parity();
    ok &= test_gdp_warp_fast_paths();
    ok &= test_gdp_wy_prefill_parity();
    ok &= test_gdp_conv_rows();
    ok &= test_big_gemm();
    ok &= test_expert_groups();
    ok &= test_cpu_merge();
    ok &= test_w2_cols();
    ok &= test_merged_steps();
    ok &= test_q8_whole();
    ok &= test_layer_bits();
    ok &= test_gpu_cols();
    ok &= test_gdp_wy_large(0, 8192, true) & test_gdp_wy_large(1, 8192, true) & test_gdp_wy_large(1, 8192, false) & test_gdp_wy_large(1, 4097, true) & test_gdp_wy_large(1, 555, false);
#if defined(STRATA_USE_HIP)
    ok &= test_expert_decode_bench();
#endif
    ok &= test_dsa_radix_topk_and_mqa();
    ok &= test_fp8_block32_linear();
    ok &= test_prefill_bf16_f16_linear();
    ok &= test_grouped_cpu_mxfp4();
    ok &= test_sk_gpu_vs_cpu_parity();
    ok &= test_parallel_moe_router();
    ok &= test_kquant_cuda_and_cpu_parity();
    ok &= test_fused_q8_epilogues();
    ok &= test_mqa16_and_256k_dsa_topk();
    ok &= test_mqa_tiled_tc_parity();
    ok &= test_peer_direct_signal_mxfp4();
    ok &= test_q8_1_subnormal_zero();
    ok &= test_mxfp4_w1_grouped_non_mult16();
    ok &= test_router_topk_nonfinite_logits();
    ok &= test_prefix_kv_invalidation();
    ok &= test_elastic_vmm();
    ok &= test_eprof_peer_interleave_placement();
    ok &= test_gpu_sampling();
    ok &= test_gumbel_top_draw_clamp();
    ok &= test_gpu_sampler_distribution();
    ok &= test_mxfp4_tc_grouped_parity();
    ok &= test_mmproj_cpu();
    ok &= test_mmproj_gguf();
    ok &= test_dsa_indexer_tc_parity() && test_dsa_indexer_tc_parity(64, 393216) && test_dsa_indexer_tc_parity(40, 3000);
    ok &= test_dense_bf16_prefill_cache();
    ok &= test_dsa_kv_quant_parity();
    ok &= test_sampling_broken_scores();
    ok &= test_mtp_spec_sampling_single_step();
    ok &= test_mtp_spec_sampling_chain();
    ok &= test_tekken_consecutive_turns();
    ok &= test_tekken_available_tools_placement();
    ok &= test_http_json_escape_utf8();
    ok &= test_peer_link_decision();
    ok &= test_max_verify_drafts();
    ok &= test_rollback_copy();
    ok &= test_prefix_split_pos();
    ok &= test_decode_serve_path();
    std::printf("ALL UNIT TESTS: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
