// nc_hip_dsa.inc - local addition: DSA indexer for long prompts on RDNA3 matrix hardware.
// Scores: 64 tokens x 128 keys per workgroup, so each key is read once per 64 tokens. Top-K: three passes over the scores.
// Included by nc_kernels.cu before nc_dsa_indexer_topk.
#if defined(STRATA_USE_HIP)
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
#define NCH_HAVE_WMMA 1
typedef _Float16 nch_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 nch_h8 __attribute__((ext_vector_type(8)));
typedef float nch_f8 __attribute__((ext_vector_type(8)));
#endif
typedef float nch_f4u __attribute__((ext_vector_type(4), aligned(4)));

constexpr int NCI_T = 64, NCI_J = 128, NCI_STR = 128 + 8;

__global__ void __launch_bounds__(256) k_idx_scores_wmma(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ k_cache, float* __restrict__ scores,
    int pos_start, int T, int64_t stride, int heads, float w_scale) {
#if defined(NCH_HAVE_WMMA)
    const int t0 = blockIdx.y * NCI_T, tc = min(NCI_T, T - t0), last = pos_start + t0 + tc - 1;
    const int j0 = blockIdx.x * NCI_J;
    if (tc <= 0 || j0 > last) return;
    __shared__ __align__(16) _Float16 xs[NCI_T * NCI_STR];
    __shared__ float s_w[NCI_T * 8];
    const int tid = threadIdx.x, lane = tid & 31, n = lane & 15, hh = lane >> 4;
    const int j = j0 + (tid >> 5) * 16 + n, ntile = (tc + 15) >> 4;

    auto load8 = [](const __nv_bfloat16* p) {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
        nch_h8 h;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = nc_bf162_to_f32x2_dev(vv[i]);
            h[2 * i] = (_Float16)f.x;
            h[2 * i + 1] = (_Float16)f.y;
        }
        return h;
    };
    const nch_h8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    const nch_f8 zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    nch_h16 b[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const nch_h8 lo = j <= last ? load8(k_cache + (int64_t)j * 128 + k * 16) : zero8;
        const nch_h8 hi = j <= last ? load8(k_cache + (int64_t)j * 128 + k * 16 + 8) : zero8;
        b[k] = __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    }
    #pragma unroll 1
    for (int i = tid; i < tc * heads; i += 256) s_w[(i / heads) * 8 + i % heads] = nc_bf16_to_f32_dev(w_idx[(int64_t)t0 * heads + i]) * w_scale;

    nch_f8 tot[NCI_T / 16];
    #pragma unroll
    for (int t = 0; t < NCI_T / 16; ++t) tot[t] = zero;
    #pragma unroll 1
    for (int h = 0; h < heads; ++h) {
        __syncthreads();
        #pragma unroll 1
        for (int i = tid; i < ntile * 16 * 16; i += 256) {
            const int q = i >> 4, c8 = i & 15;
            *reinterpret_cast<nch_h8*>(&xs[q * NCI_STR + c8 * 8]) = q < tc ? load8(q_idx + ((int64_t)(t0 + q) * heads + h) * 128 + c8 * 8) : zero8;
        }
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < NCI_T / 16; ++t) {
            if (t >= ntile) continue;
            nch_f8 c = zero;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const nch_h8* ap = reinterpret_cast<const nch_h8*>(&xs[(t * 16 + n) * NCI_STR + k * 16]);
                const nch_h8 lo = ap[0], hi = ap[1];
                const nch_h16 a = __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
                c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b[k], c);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) tot[t][i] = fmaf(s_w[(t * 16 + 2 * i + hh) * 8 + h], fmaxf(0.0f, c[i]), tot[t][i]);
        }
    }
    #pragma unroll
    for (int t = 0; t < NCI_T / 16; ++t) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = t * 16 + 2 * i + hh;
            if (m < tc && j <= pos_start + t0 + m) scores[(int64_t)(t0 + m) * stride + j] = tot[t][i];
        }
    }
#endif
}

// One row per workgroup. Two histograms of 11 bits find the threshold to 22 bits, the third pass writes the result and
// ranks the few scores that share those 22 bits. More than 1,024 such ties (equal zeros in practice) are taken as they come.
__global__ void __launch_bounds__(256) k_idx_topk3(const float* __restrict__ scores, int64_t stride,
                                                   int32_t* __restrict__ topk_out, int pos_start, int topk) {
    const int t = blockIdx.x, tid = threadIdx.x, kv_len = pos_start + t + 1;
    int32_t* dst = topk_out + (int64_t)t * topk;
    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += 256) dst[i] = (i < kv_len) ? i : -1;
        return;
    }
    __shared__ uint32_t hist[2048], s_sum[128], s_top[8], s_bin, s_rem, s_out, s_cand;
    const float* row = scores + (int64_t)t * stride;
    auto scan = [&](auto&& f) {  // f(index, ordered key) for every score
        #pragma unroll 1
        for (int j4 = tid; j4 * 4 < kv_len; j4 += 256) {
            if (j4 * 4 + 4 <= kv_len) {
                const nch_f4u v = *reinterpret_cast<const nch_f4u*>(row + j4 * 4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) f(j4 * 4 + i, float_to_ordered_u32(v[i]));
            } else {
                for (int j = j4 * 4; j < kv_len; ++j) f(j, float_to_ordered_u32(row[j]));
            }
        }
    };
    auto clear = [&] { __syncthreads(); for (int i = tid; i < 2048; i += 256) hist[i] = 0; __syncthreads(); };
    auto find = [&] {  // bin holding the s_rem-th largest entry; s_rem becomes the number still wanted from it
        __syncthreads();
        if (tid < 128) { uint32_t a = 0; for (int i = 0; i < 16; ++i) a += hist[tid * 16 + i]; s_sum[tid] = a; }
        __syncthreads();
        if (tid < 8) { uint32_t a = 0; for (int i = 0; i < 16; ++i) a += s_sum[tid * 16 + i]; s_top[tid] = a; }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            int a = 7, b = 15, c = 15;
            for (; a > 0 && s_top[a] < rem; --a) rem -= s_top[a];
            for (; b > 0 && s_sum[a * 16 + b] < rem; --b) rem -= s_sum[a * 16 + b];
            for (; c > 0 && hist[(a * 16 + b) * 16 + c] < rem; --c) rem -= hist[(a * 16 + b) * 16 + c];
            s_bin = (uint32_t)((a * 16 + b) * 16 + c);
            s_rem = rem;
        }
        __syncthreads();
        return s_bin;
    };
    if (tid == 0) { s_rem = (uint32_t)topk; s_out = 0; s_cand = 0; }
    clear();
    scan([&](int, uint32_t k) { atomicAdd(&hist[k >> 21], 1u); });
    const uint32_t b1 = find();
    clear();
    scan([&](int, uint32_t k) { if ((k >> 21) == b1) atomicAdd(&hist[(k >> 10) & 2047u], 1u); });
    const uint32_t pre = (b1 << 11) | find(), rem = s_rem;
    __syncthreads();
    scan([&](int j, uint32_t k) {
        if ((k >> 10) > pre) { const uint32_t p = atomicAdd(&s_out, 1u); if ((int)p < topk) dst[p] = j; }
        else if ((k >> 10) == pre) { const uint32_t p = atomicAdd(&s_cand, 1u); if (p < 1024u) { hist[2 * p] = k; hist[2 * p + 1] = (uint32_t)j; } }
    });
    __syncthreads();
    const uint32_t nc = s_cand;
    __syncthreads();
    if (nc <= 1024u) {
        for (uint32_t i = tid; i < nc; i += 256) {
            const uint32_t k = hist[2 * i], j = hist[2 * i + 1];
            uint32_t rank = 0;
            for (uint32_t o = 0; o < nc && rank < rem; ++o) rank += (hist[2 * o] > k || (hist[2 * o] == k && hist[2 * o + 1] < j)) ? 1u : 0u;
            if (rank < rem) { const uint32_t p = atomicAdd(&s_out, 1u); if ((int)p < topk) dst[p] = (int32_t)j; }
        }
    } else {
        scan([&](int j, uint32_t k) { if ((k >> 10) == pre) { const uint32_t p = atomicAdd(&s_out, 1u); if ((int)p < topk) dst[p] = j; } });
    }
}
#endif
