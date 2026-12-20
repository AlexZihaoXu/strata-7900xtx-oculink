// nc_hip_wy.inc - local addition: the GDP recurrence (32-token WY chunks, 3 householders, 128-wide keys, 64-wide values) on RDNA3 matrix hardware.
// Two kernels replace prepare / gram / factor / wu / seq. Keys enter the matrix units as the original bf16 values (exact); every FP32 factor is split
// into two bf16 parts (about 17 bits together) and sums stay FP32. Per chunk and head, with k^ = k * inv:
//   X = v - G0 * (k^ S)      U = LB X      out = r U + qs (q S)      S' = total * S + K^T (G31 * inv * U)
// Included by nc_kernels.cu before nc_gdp_wy_prefill; uses d_gdp_wy_invert.
#if defined(STRATA_USE_HIP)
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__) && !defined(NCH_HAVE_WMMA)
#define NCH_HAVE_WMMA 1
typedef _Float16 nch_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 nch_h8 __attribute__((ext_vector_type(8)));
typedef float nch_f8 __attribute__((ext_vector_type(8)));
#endif

int nc_hip_wy_mode = [] { const char* e = getenv("STRATA_WY_TC"); return e ? atoi(e) : 1; }();

struct alignas(128) GdpWyTc {
    uint16_t lb[2][21][16][16];  // inverse factor times beta, lower tiles (i(i+1)/2 + j), high and low parts
    uint16_t r[2][32][96];       // output rows
    float a[96], c[96], qs[32];  // row scales: -G0 * inv, G31 * inv, G0 * inv_q / sqrt(128)
    float total;
};

#if defined(NCH_HAVE_WMMA)
typedef __bf16 nch_b16 __attribute__((ext_vector_type(16)));
struct NcwPair { uint4 v[2]; };
__device__ __forceinline__ nch_b16 ncw_ld(const void* p) { const uint4* u = reinterpret_cast<const uint4*>(p); const NcwPair x = {{u[0], u[1]}}; return __builtin_bit_cast(nch_b16, x); }
__device__ __forceinline__ uint32_t ncw_round(float x) { const uint32_t b = __builtin_bit_cast(uint32_t, x); return (b + 0x7fffu + ((b >> 16) & 1u)) >> 16; }
__device__ __forceinline__ float ncw_up(uint32_t h) { return __builtin_bit_cast(float, h << 16); }
__device__ __forceinline__ void ncw_split(float x, uint16_t& hi, uint16_t& lo) { const uint32_t h = ncw_round(x); hi = (uint16_t)h; lo = (uint16_t)ncw_round(x - ncw_up(h)); }
// lane n: row n of a, column n of b; result element i of lane (hh, n) = row 2i + hh, column n
__device__ __forceinline__ nch_f8 ncw_mm(nch_b16 a, nch_b16 b, nch_f8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c); }
__device__ __forceinline__ int64_t ncw_kh(int t, int u, int H, int h, bool outer) { return outer ? (((int64_t)t * 3 + u) * H + h) : ((((int64_t)t * H + h) * 3) + u); }
// 16 rows of 128 raw values: tiles 0-5 are keys, 6-7 queries; lane n holds row n
__device__ __forceinline__ void ncw_rows(nch_b16 (&m)[8], const __nv_bfloat16* q, const __nv_bfloat16* k, int t0, int row, int T, int H, int h, bool outer) {
    const int t = t0 + (row < 96 ? row / 3 : row - 96);
    const nch_b16 z = __builtin_bit_cast(nch_b16, NcwPair{{make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)}});
    const __nv_bfloat16* p = row < 96 ? k + ncw_kh(t, row % 3, H, h, outer) * 128 : q + ((int64_t)t * H + h) * 128;
    #pragma unroll
    for (int d = 0; d < 8; ++d) m[d] = z;
    if (t < T) {
        #pragma unroll
        for (int d = 0; d < 8; ++d) m[d] = ncw_ld(p + d * 16);
    }
}
#endif

__global__ void __launch_bounds__(256) k_gdp_wy_tc_factor(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw, const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    GdpWyTc* __restrict__ blocks, int T, int H, float decay_lower_bound, bool neg_exp_a_prebaked, bool hh_outer) {
#if defined(NCH_HAVE_WMMA)
    __shared__ __align__(16) float L[96][97];
    __shared__ __align__(16) uint16_t K[96][128];
    __shared__ float G[528], inv[128], beta[96];  // G[t(t+1)/2 + j] = product of the decays j..t
    const int b = blockIdx.x, h = b % H, t0 = (b / H) * 32;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, n = lane & 15, hh = lane >> 4, row = w * 16 + n;
    GdpWyTc& z = blocks[b];
    auto gp = [&](int t, int j) { return j > t ? 1.0f : G[t * (t + 1) / 2 + j]; };

    nch_b16 m[8];
    ncw_rows(m, q, k, t0, row, T, H, h, hh_outer);
    float sq = 0.0f;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        struct W { uint32_t x[8]; };
        const W v = __builtin_bit_cast(W, m[d]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float lo = ncw_up(v.x[i] & 0xffffu), hi = __builtin_bit_cast(float, v.x[i] & 0xffff0000u);
            sq = fmaf(hi, hi, fmaf(lo, lo, sq));
        }
        if (w < 6 && (d >> 2) == hh) {
            const NcwPair u = __builtin_bit_cast(NcwPair, m[d]);
            uint4* o = reinterpret_cast<uint4*>(&K[row][d * 16]);
            o[0] = u.v[0];
            o[1] = u.v[1];
        }
    }
    if (hh == 0) {
        inv[row] = rsqrtf(sq + 1e-6f);
        if (w < 6) {
            const int t = t0 + row / 3;
            beta[row] = t < T ? d_sigmoid(nc_bf16_to_f32_dev(beta_raw[ncw_kh(t, row % 3, H, h, hh_outer)])) : 0.0f;
        }
    }
    if (tid < 32) {  // the decays sit on the diagonal first
        const int t = t0 + tid;
        float g = 1.0f;
        if (t < T) {
            const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
            g = expf(fmaxf(neg_exp_a * d_softplus(nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + dt_bias[h]), decay_lower_bound));
        }
        G[tid * (tid + 1) / 2 + tid] = g;
    }
    __syncthreads();
    if (tid < 32) {
        float f = G[tid * (tid + 1) / 2 + tid];
        for (int j = tid - 1; j >= 0; --j) {
            f *= G[j * (j + 1) / 2 + j];
            G[tid * (tid + 1) / 2 + j] = f;
        }
    }
    nch_f8 c[6];
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        c[j] = nch_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (j <= w) {
            #pragma unroll
            for (int d = 0; d < 8; ++d) c[j] = ncw_mm(m[d], ncw_ld(&K[j * 16 + n][d * 16]), c[j]);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int ri = w * 16 + 2 * i + hh;
        const float si = inv[ri];
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
            const int col = j * 16 + n, tc = col / 3;
            if (w < 6) {
                L[ri][col] = col == ri ? 1.0f : (col < ri ? beta[ri] * si * inv[col] * c[j][i] * gp(ri / 3, tc + 1) : 0.0f);
            } else {
                const int t = ri - 96;
                ncw_split(tc <= t ? si * rsqrtf(128.0f) * inv[col] * c[j][i] * gp(t, tc + 1) : 0.0f, z.r[0][t][col], z.r[1][t][col]);
            }
        }
    }
    __syncthreads();
    d_gdp_wy_invert<1>(L);
    d_gdp_wy_invert<2>(L);
    d_gdp_wy_invert<4>(L);
    d_gdp_wy_invert<8>(L);
    d_gdp_wy_invert<16>(L);
    d_gdp_wy_invert<32>(L);
    d_gdp_wy_invert<64>(L);
    #pragma unroll 1
    for (int p = tid; p < 21 * 128; p += 256) {
        const int tile = p >> 7, rr = (p >> 3) & 15, cc = (p & 7) * 2;
        int i = 0;
        while ((i + 1) * (i + 2) / 2 <= tile) ++i;
        const int j = tile - i * (i + 1) / 2;
        uint16_t h0, l0, h1, l1;
        ncw_split(L[i * 16 + rr][j * 16 + cc] * beta[j * 16 + cc], h0, l0);
        ncw_split(L[i * 16 + rr][j * 16 + cc + 1] * beta[j * 16 + cc + 1], h1, l1);
        *reinterpret_cast<uint32_t*>(&z.lb[0][tile][rr][cc]) = h0 | ((uint32_t)h1 << 16);
        *reinterpret_cast<uint32_t*>(&z.lb[1][tile][rr][cc]) = l0 | ((uint32_t)l1 << 16);
    }
    if (tid < 96) {
        z.a[tid] = -gp(tid / 3, 0) * inv[tid];
        z.c[tid] = gp(31, tid / 3 + 1) * inv[tid];
    } else if (tid < 128) {
        z.qs[tid - 96] = gp(tid - 96, 0) * inv[tid] * rsqrtf(128.0f);
    } else if (tid == 128) {
        z.total = gp(31, 0);
    }
#endif
}

// One workgroup = one head and 16 of its 64 value columns, for all chunks. Waves 0-5 own 16 key rows each, waves 6-7 the queries and outputs;
// every wave also owns 16 of the 128 state rows. Outputs of a chunk are finished during the next one, while the other waves solve.
__global__ void __launch_bounds__(256) k_gdp_wy_tc_seq(
    float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, const GdpWyTc* __restrict__ blocks, int nchunks, int T, int H, bool hh_outer) {
#if defined(NCH_HAVE_WMMA)
    constexpr int KS = 128 + 8, XS = 96 + 8;  // padded rows avoid LDS bank conflicts
    __shared__ __align__(16) uint16_t s_k[96][KS];
    __shared__ __align__(16) uint16_t s_s[2][16][KS];
    __shared__ __align__(16) uint16_t s_x[2][16][XS], s_c[2][16][XS], s_u[2][2][16][XS];
    const int h = blockIdx.y, jb = blockIdx.x * 16;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, n = lane & 15, hh = lane >> 4, row = w * 16 + n;
    const nch_f8 zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float* sp = ssm_state + ((int64_t)h * 64 + jb + n) * 128 + w * 16 + hh;

    nch_f8 S, qS = zero;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        S[i] = sp[2 * i];
        const int d = w * 16 + 2 * i + hh;
        ncw_split(S[i], s_s[0][n][d], s_s[1][n][d]);
    }
    auto outputs = [&](int c) {  // waves 6, 7: rows of chunk c
        const GdpWyTc& z = blocks[(int64_t)c * H + h];
        const int rt = row - 96, par = c & 1;
        nch_f8 y = qS;
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
            if (j < 3 || w == 7) {
                const nch_b16 ah = ncw_ld(&z.r[0][rt][j * 16]), al = ncw_ld(&z.r[1][rt][j * 16]);
                const nch_b16 uh = ncw_ld(&s_u[par][0][n][j * 16]), ul = ncw_ld(&s_u[par][1][n][j * 16]);
                y = ncw_mm(ah, uh, ncw_mm(ah, ul, ncw_mm(al, uh, y)));
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = c * 32 + (w - 6) * 16 + 2 * i + hh;
            if (t < T) out[((int64_t)t * H + h) * 64 + jb + n] = nc_f32_to_bf16_dev(y[i]);
        }
    };

    nch_b16 m[8];
    ncw_rows(m, q, k, 0, row, T, H, h, hh_outer);
    #pragma unroll 1
    for (int c = 0; c < nchunks; ++c) {
        const GdpWyTc& z = blocks[(int64_t)c * H + h];
        const float total = z.total;
        if (w < 6) {
            const NcwPair u[4] = {__builtin_bit_cast(NcwPair, hh ? m[4] : m[0]), __builtin_bit_cast(NcwPair, hh ? m[5] : m[1]),
                                  __builtin_bit_cast(NcwPair, hh ? m[6] : m[2]), __builtin_bit_cast(NcwPair, hh ? m[7] : m[3])};
            uint4* o = reinterpret_cast<uint4*>(&s_k[row][hh * 64]);
            #pragma unroll
            for (int d = 0; d < 4; ++d) { o[2 * d] = u[d].v[0]; o[2 * d + 1] = u[d].v[1]; }
        }
        __syncthreads();
        // keys and queries times state
        nch_f8 x = zero;
        #pragma unroll
        for (int d = 0; d < 8; ++d) x = ncw_mm(m[d], ncw_ld(&s_s[0][n][d * 16]), ncw_mm(m[d], ncw_ld(&s_s[1][n][d * 16]), x));
        if (w < 6) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ri = w * 16 + 2 * i + hh, t = c * 32 + ri / 3;
                const float vv = t < T ? nc_bf16_to_f32_dev(v[ncw_kh(t, ri % 3, H, h, hh_outer) * 64 + jb + n]) : 0.0f;
                ncw_split(fmaf(z.a[ri], x[i], vv), s_x[0][n][ri], s_x[1][n][ri]);
            }
        }
        __syncthreads();
        if (w < 6) {
            nch_f8 u = zero;
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                if (j <= w) {
                    const int tile = w * (w + 1) / 2 + j;
                    const nch_b16 ah = ncw_ld(&z.lb[0][tile][n][0]), al = ncw_ld(&z.lb[1][tile][n][0]);
                    const nch_b16 xh = ncw_ld(&s_x[0][n][j * 16]), xl = ncw_ld(&s_x[1][n][j * 16]);
                    u = ncw_mm(ah, xh, ncw_mm(ah, xl, ncw_mm(al, xh, u)));
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ri = w * 16 + 2 * i + hh;
                ncw_split(u[i], s_u[c & 1][0][n][ri], s_u[c & 1][1][n][ri]);
                ncw_split(u[i] * z.c[ri], s_c[0][n][ri], s_c[1][n][ri]);
            }
        } else {
            if (c > 0) outputs(c - 1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) qS[i] = x[i] * z.qs[(w - 6) * 16 + 2 * i + hh];
        }
        if (c + 1 < nchunks) ncw_rows(m, q, k, (c + 1) * 32, row, T, H, h, hh_outer);
        __syncthreads();
        S *= total;
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
            struct H16 { uint16_t x[16]; } kt;
            #pragma unroll
            for (int i = 0; i < 16; ++i) kt.x[i] = s_k[j * 16 + i][row];
            const nch_b16 a = __builtin_bit_cast(nch_b16, kt);
            S = ncw_mm(a, ncw_ld(&s_c[0][n][j * 16]), ncw_mm(a, ncw_ld(&s_c[1][n][j * 16]), S));
        }
        __syncthreads();  // the last user of the old state copy is done
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = w * 16 + 2 * i + hh;
            ncw_split(S[i], s_s[0][n][d], s_s[1][n][d]);
        }
    }
    if (w >= 6) outputs(nchunks - 1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) sp[2 * i] = S[i];
#endif
}

static bool nc_hip_wy_prefill(void* workspace, size_t workspace_bytes, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                              const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw, const float* A_log, const float* dt_bias,
                              float* ssm_state, __nv_bfloat16* out, int T, int H, float decay_lower_bound, cudaStream_t stream,
                              bool neg_exp_a_prebaked, bool hh_outer) {
    const int max_chunks = (int)std::min<size_t>(workspace_bytes / ((size_t)H * sizeof(GdpWyTc)), 1 << 16);
    if (max_chunks < 1) return false;
    static const bool prof = std::getenv("NCX_WY_PROF") != nullptr;
    GdpWyTc* blocks = static_cast<GdpWyTc*>(workspace);
    for (int t_off = 0; t_off < T; t_off += max_chunks * 32) {
        const int sub_T = std::min(T - t_off, max_chunks * 32), nch = (sub_T + 31) / 32;
        const __nv_bfloat16 *qs = q + (int64_t)t_off * H * 128, *ks = k + (int64_t)t_off * 3 * H * 128, *vs = v + (int64_t)t_off * 3 * H * 64;
        cudaEvent_t e[3];
        if (prof) { for (auto& x : e) cudaEventCreate(&x); cudaEventRecord(e[0], stream); }
        k_gdp_wy_tc_factor<<<nch * H, 256, 0, stream>>>(qs, ks, decay_raw + (int64_t)t_off * H, beta_raw + (int64_t)t_off * 3 * H, A_log, dt_bias,
                                                        blocks, sub_T, H, decay_lower_bound, neg_exp_a_prebaked, hh_outer);
        if (prof) cudaEventRecord(e[1], stream);
        k_gdp_wy_tc_seq<<<dim3(4, H), 256, 0, stream>>>(ssm_state, out + (int64_t)t_off * H * 64, qs, ks, vs, blocks, nch, sub_T, H, hh_outer);
        if (prof) {
            cudaEventRecord(e[2], stream);
            cudaEventSynchronize(e[2]);
            float a = 0, b = 0;
            cudaEventElapsedTime(&a, e[0], e[1]);
            cudaEventElapsedTime(&b, e[1], e[2]);
            std::printf("[wytc] T=%d factor %.3f ms, sequential %.3f ms\n", sub_T, a, b);
            for (auto& x : e) cudaEventDestroy(x);
        }
    }
    return true;
}
#endif
