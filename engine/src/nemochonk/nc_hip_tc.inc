// nc_hip_tc.inc - local addition: MXFP4 grouped experts on RDNA3 matrix hardware (f16 in, f32 accumulate).
// One weight decode serves up to 64 tokens of the same expert. Wave mapping follows ncx_expert_grouped_hip.inc (gfx11).
// Needs rows % 128 == 0 and cols % 256 == 0. Included by nc_kernels.cu inside the namespace.
#if defined(STRATA_USE_HIP)
constexpr int NCH_T = 64;          // tokens per group
constexpr int NCH_K = 256;         // activation columns held in shared memory at a time
constexpr int NCH_STR = NCH_K + 8; // row stride, shifted banks
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__) && !defined(NCH_HAVE_WMMA)
#define NCH_HAVE_WMMA 1
typedef _Float16 nch_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 nch_h8 __attribute__((ext_vector_type(8)));
typedef float nch_f8 __attribute__((ext_vector_type(8)));
#endif

template <bool W1>
__global__ void __launch_bounds__(256) k_mxfp4_wmma_hip(
    const __nv_bfloat16* __restrict__ act, const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ tok_ids, const float* __restrict__ tok_wts,
    __nv_bfloat16* __restrict__ inter_out, float* __restrict__ latent_accum,
    int rows, int cols, float clamp_scale, float inv_clamp) {
#if defined(NCH_HAVE_WMMA)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    if (cnt <= 0) return;
    __shared__ __align__(16) _Float16 xs[NCH_T * NCH_STR];
    const int tid = threadIdx.x, lane = tid & 31, n = lane & 15, hh = lane >> 4;
    const int row = blockIdx.x * 128 + (tid >> 5) * 16 + n;
    const int ntile = (cnt + 15) >> 4;
    const uint8_t* wr = (W1 ? grp.w1_packed : grp.w2_packed) + (int64_t)row * (cols >> 1);
    const uint8_t* sr = (W1 ? grp.w1_scale : grp.w2_scale) + (int64_t)row * (cols >> 5);
    nch_f8 c[NCH_T / 16];
    #pragma unroll
    for (int t = 0; t < NCH_T / 16; ++t) c[t] = nch_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int kt = 0; kt < cols / NCH_K; ++kt) {
        __syncthreads();
        #pragma unroll 1
        for (int i = tid; i < ntile * 16 * (NCH_K / 8); i += 256) {
            const int q = i >> 5, c8 = i & 31;
            nch_h8 h = {0, 0, 0, 0, 0, 0, 0, 0};
            if (q < cnt) {
                const int64_t r = W1 ? (int64_t)tok_ids[grp.tok_offset + q] : (int64_t)(grp.tok_offset + q);
                const uint4 v = *reinterpret_cast<const uint4*>(act + r * cols + kt * NCH_K + c8 * 8);
                const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = nc_bf162_to_f32x2_dev(vv[j]);
                    h[2 * j] = (_Float16)f.x;
                    h[2 * j + 1] = (_Float16)f.y;
                }
            }
            *reinterpret_cast<nch_h8*>(&xs[q * NCH_STR + c8 * 8]) = h;
        }
        __syncthreads();
        #pragma unroll 1
        for (int blk = 0; blk < NCH_K / 32; ++blk) {
            const uint4 wv = *reinterpret_cast<const uint4*>(wr + (kt * (NCH_K / 32) + blk) * 16);
            const float sc = 0.5f * d_e8m0_to_f32(sr[kt * (NCH_K / 32) + blk]);
            const uint32_t w[4] = {wv.x, wv.y, wv.z, wv.w};
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                nch_h16 b;
                #pragma unroll
                for (int j = 0; j < 16; ++j) b[j] = (_Float16)(d_e2m1_2x_reg(w[half * 2 + (j >> 3)] >> ((j & 7) * 4)) * sc);
                #pragma unroll
                for (int t = 0; t < NCH_T / 16; ++t) {
                    if (t < ntile) {
                        const nch_h8* ap = reinterpret_cast<const nch_h8*>(&xs[(t * 16 + n) * NCH_STR + blk * 32 + half * 16]);
                        const nch_h8 lo = ap[0], hi = ap[1];
                        const nch_h16 a = __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
                        c[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c[t]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NCH_T / 16; ++t) {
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

static bool nc_hip_tc_shape(int latent_dim, int inter_dim) {
    const int sm = current_device_sm();
    return sm >= 110 && sm < 120 && (latent_dim & 255) == 0 && (inter_dim & 255) == 0;
}

static void nc_mxfp4_experts_wmma_hip(const __nv_bfloat16* latent_in, const GpuExpertGroup* d_groups, int n_groups,
                                      const int32_t* toks, const float* wts, __nv_bfloat16* inter, float* accum,
                                      int L, int I, float clamp_scale, cudaStream_t stream) {
    dim3 g1(I / 128, n_groups), g2(L / 128, n_groups);
    k_mxfp4_wmma_hip<true><<<g1, 256, 0, stream>>>(latent_in, d_groups, toks, wts, inter, accum, I, L, clamp_scale, 1.0f / clamp_scale);
    k_mxfp4_wmma_hip<false><<<g2, 256, 0, stream>>>(inter, d_groups, toks, wts, inter, accum, L, I, clamp_scale, 1.0f / clamp_scale);
}
#endif
