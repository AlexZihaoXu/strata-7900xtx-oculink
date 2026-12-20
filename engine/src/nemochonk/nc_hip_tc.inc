// nc_hip_tc.inc - local addition: MXFP4 grouped experts on RDNA3 matrix hardware (f16 in, f32 accumulate).
// One weight decode serves up to 64 tokens of the same expert. Wave mapping follows ncx_expert_grouped_hip.inc (gfx11).
// Needs rows % 128 == 0 and cols % 256 == 0. Included by nc_kernels.cu inside the namespace.
#if defined(STRATA_USE_HIP)
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__) && !defined(NCH_HAVE_WMMA)
#define NCH_HAVE_WMMA 1
typedef _Float16 nch_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 nch_h8 __attribute__((ext_vector_type(8)));
typedef float nch_f8 __attribute__((ext_vector_type(8)));
#endif

// 0 = one weight at a time through float, 1 = two at a time through a byte table (same values for scale bytes below 140).
int nc_hip_expert_decode = [] { const char* e = getenv("STRATA_EXPERT_DECODE"); return e ? atoi(e) : 1; }();

// Tokens per group (TT) and activation columns held in shared memory at a time (KK). 128 tokens share one weight decode instead of 64; KK is halved so that
// the shared memory stays at 34 KB. Rows are padded by 8 to shift the banks.
int nc_hip_expert_group = [] { const char* e = getenv("STRATA_EXPERT_GROUP"); return e && atoi(e) == 64 ? 64 : 128; }();
int nc_hip_expert_step = [] { const char* e = getenv("STRATA_EXPERT_STEP"); return e && atoi(e) == 64 ? 64 : 128; }();
int nc_expert_group_size() { return nc_hip_expert_group; }

template <bool W1, bool PAIRS, int TT, int KK>
__global__ void __launch_bounds__(256) k_mxfp4_wmma_hip(
    const __nv_bfloat16* __restrict__ act, const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ tok_ids, const float* __restrict__ tok_wts,
    __nv_bfloat16* __restrict__ inter_out, float* __restrict__ latent_accum,
    int rows, int cols, float clamp_scale, float inv_clamp) {
#if defined(NCH_HAVE_WMMA)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    if (cnt <= 0) return;
    __shared__ __align__(16) _Float16 xs[TT * (KK + 8)];
    const int tid = threadIdx.x, lane = tid & 31, n = lane & 15, hh = lane >> 4;
    const int row = blockIdx.x * 128 + (tid >> 5) * 16 + n;
    const int ntile = (cnt + 15) >> 4;
    const uint8_t* wr = (W1 ? grp.w1_packed : grp.w2_packed) + (int64_t)row * (cols >> 1);
    const uint8_t* sr = (W1 ? grp.w1_scale : grp.w2_scale) + (int64_t)row * (cols >> 5);
    nch_f8 c[TT / 16];
    #pragma unroll
    for (int t = 0; t < TT / 16; ++t) c[t] = nch_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int kt = 0; kt < cols / KK; ++kt) {
        __syncthreads();
        #pragma unroll 1
        for (int i = tid; i < ntile * 16 * (KK / 8); i += 256) {
            const int q = i / (KK / 8), c8 = i % (KK / 8);
            nch_h8 h = {0, 0, 0, 0, 0, 0, 0, 0};
            if (q < cnt) {
                const int64_t r = W1 ? (int64_t)tok_ids[grp.tok_offset + q] : (int64_t)(grp.tok_offset + q);
                const uint4 v = *reinterpret_cast<const uint4*>(act + r * cols + kt * KK + c8 * 8);
                const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = nc_bf162_to_f32x2_dev(vv[j]);
                    h[2 * j] = (_Float16)f.x;
                    h[2 * j + 1] = (_Float16)f.y;
                }
            }
            *reinterpret_cast<nch_h8*>(&xs[q * (KK + 8) + c8 * 8]) = h;
        }
        __syncthreads();
        #pragma unroll 1
        for (int blk = 0; blk < KK / 32; ++blk) {
            const uint4 wv = *reinterpret_cast<const uint4*>(wr + (kt * (KK / 32) + blk) * 16);
            const float sc = (PAIRS ? 8.0f : 0.5f) * d_e8m0_to_f32(sr[kt * (KK / 32) + blk]);
            const uint32_t w[4] = {wv.x, wv.y, wv.z, wv.w};
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                nch_h16 b;
                if constexpr (PAIRS) {
                    // The f16 forms of 2|w|/16 = {0,1,2,3,4,6,8,12}/16 have a zero low byte, so one byte permute looks up two of them.
                    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
                    const _Float16 s1 = (_Float16)sc;
                    const h2 s2 = {s1, s1};
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t y = w[half * 2 + (j >> 2)] >> ((j & 3) * 8);
                        const uint32_t sel = ((y << 8) & 0x700u) | ((y << 20) & 0x07000000u) | 0x000c000cu;
                        const uint32_t sg = ((y << 12) & 0x8000u) | ((y << 24) & 0x80000000u);
                        const h2 v = __builtin_bit_cast(h2, __builtin_amdgcn_perm(0x3A383634u, 0x32302C00u, sel) | sg) * s2;
                        b[2 * j] = v[0];
                        b[2 * j + 1] = v[1];
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) b[j] = (_Float16)(d_e2m1_2x_reg(w[half * 2 + (j >> 3)] >> ((j & 7) * 4)) * sc);
                }
                #pragma unroll
                for (int t = 0; t < TT / 16; ++t) {
                    if (t < ntile) {
                        const nch_h8* ap = reinterpret_cast<const nch_h8*>(&xs[(t * 16 + n) * (KK + 8) + blk * 32 + half * 16]);
                        const nch_h8 lo = ap[0], hi = ap[1];
                        const nch_h16 a = __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
                        c[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c[t]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < TT / 16; ++t) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = t * 16 + 2 * i + hh;
            if (m < cnt) {
                if constexpr (W1) {
                    inter_out[(int64_t)(grp.tok_offset + m) * rows + row] = nc_f32_to_bf16_dev(d_clamped_relu2(c[t][i], clamp_scale, inv_clamp));
                } else {
                    atomicAdd(&latent_accum[(int64_t)tok_ids[grp.tok_offset + m] * rows + row], tok_wts[grp.tok_offset + m] * c[t][i]);
                }
            }
        }
    }
#endif
}

// Test helper: f16 bits of both decoders for every scale byte (blockIdx.x) and weight pair (threadIdx.x), low half = first weight.
__global__ void k_expert_decode_table(uint32_t* old_bits, uint32_t* new_bits) {
#if defined(NCH_HAVE_WMMA)
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    const uint32_t y = threadIdx.x, i = blockIdx.x * 256 + y;
    const float e = d_e8m0_to_f32((uint8_t)blockIdx.x);
    const float so = 0.5f * e, sn = 8.0f * e;
    const h2 a = {(_Float16)(d_e2m1_2x_reg(y) * so), (_Float16)(d_e2m1_2x_reg(y >> 4) * so)};
    const _Float16 s1 = (_Float16)sn;
    const h2 s2 = {s1, s1};
    const uint32_t sel = ((y << 8) & 0x700u) | ((y << 20) & 0x07000000u) | 0x000c000cu;
    const uint32_t sg = ((y << 12) & 0x8000u) | ((y << 24) & 0x80000000u);
    const h2 b = __builtin_bit_cast(h2, __builtin_amdgcn_perm(0x3A383634u, 0x32302C00u, sel) | sg) * s2;
    old_bits[i] = __builtin_bit_cast(uint32_t, a);
    new_bits[i] = __builtin_bit_cast(uint32_t, b);
#endif
}
void nc_hip_expert_decode_table(uint32_t* old_bits, uint32_t* new_bits) { k_expert_decode_table<<<256, 256, 0, nullptr>>>(old_bits, new_bits); }

static bool nc_hip_tc_shape(int latent_dim, int inter_dim) {
    const int sm = current_device_sm();
    return sm >= 110 && sm < 120 && (latent_dim & 255) == 0 && (inter_dim & 255) == 0;
}

static void nc_mxfp4_experts_wmma_hip(const __nv_bfloat16* latent_in, const GpuExpertGroup* d_groups, int n_groups,
                                      const int32_t* toks, const float* wts, __nv_bfloat16* inter, float* accum,
                                      int L, int I, float clamp_scale, cudaStream_t stream) {
    dim3 g1(I / 128, n_groups), g2(L / 128, n_groups);
#define NCH_RUN(P, TT, KK) { \
        k_mxfp4_wmma_hip<true, P, TT, KK><<<g1, 256, 0, stream>>>(latent_in, d_groups, toks, wts, inter, accum, I, L, clamp_scale, 1.0f / clamp_scale); \
        k_mxfp4_wmma_hip<false, P, TT, KK><<<g2, 256, 0, stream>>>(inter, d_groups, toks, wts, inter, accum, L, I, clamp_scale, 1.0f / clamp_scale); }
    if (!nc_hip_expert_decode) { if (nc_hip_expert_group == 64) NCH_RUN(false, 64, 256) else NCH_RUN(false, 128, 128) }
    else if (nc_hip_expert_group == 64) NCH_RUN(true, 64, 256)
    else if (nc_hip_expert_step == 64) NCH_RUN(true, 128, 64)
    else NCH_RUN(true, 128, 128)
#undef NCH_RUN
}
#endif

// Test helper: matrix units alone, no memory traffic. CH independent sums per wave; KIND 0 = bf16, 1 = f16; SHARE = all sums use the same a.
#if defined(STRATA_USE_HIP)
template <int KIND, int CH, bool SHARE>
__global__ void k_wmma_peak(float* out, int iters) {
#if defined(NCH_HAVE_WMMA)
    nch_f8 c[CH];
    nch_h16 a[CH], b[CH];
    #pragma unroll
    for (int i = 0; i < CH; ++i) {
        c[i] = nch_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int j = 0; j < 16; ++j) { a[i][j] = (_Float16)(0.01f * (threadIdx.x + i + j)); b[i][j] = (_Float16)(0.02f * (blockIdx.x % 7 + i * j)); }
    }
    #pragma unroll 1
    for (int n = 0; n < iters; ++n) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int i = 0; i < CH; ++i) {
                const nch_h16 &x = a[SHARE ? r % CH : i], &y = b[(i + r) % CH];
                if constexpr (KIND == 0) c[i] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(nch_b16, x), __builtin_bit_cast(nch_b16, y), c[i]);
                else c[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x, y, c[i]);
            }
        }
    }
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < CH; ++i) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) s += c[i][j];
    }
    out[(blockIdx.x * blockDim.x + threadIdx.x) & 4095] = s;
#endif
}
double nc_hip_wmma_peak(int kind, int ch, bool share, int groups, int iters, float* out) {  // floating point operations launched
#define NCP(K, C, S) if (kind == K && ch == C && share == S) k_wmma_peak<K, C, S><<<groups, 256, 0, nullptr>>>(out, iters);
    NCP(0, 2, false) NCP(0, 4, false) NCP(0, 8, false) NCP(0, 4, true) NCP(0, 8, true) NCP(1, 4, false) NCP(1, 8, false) NCP(1, 8, true)
#undef NCP
    return 2.0 * 4096 * 8 * 4 * ch * (double)groups * iters;
}
#endif
