// nc_hip_gemm.inc - local addition: large bf16 matrix multiply for RDNA3 matrix hardware, C[M x N] = A[M x K] * W[N x K]^T.
// The matrix units reach full bf16 speed only when consecutive multiplies share an input, so each wave holds RT x CT tiles of 16 x 16 sums
// and walks them one token tile at a time. Included by nc_kernels.cu before nc_bf16_linear.
#if defined(STRATA_USE_HIP)
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
#define NGM_HAVE_WMMA 1
typedef __bf16 ngm_b16 __attribute__((ext_vector_type(16)));
typedef __bf16 ngm_b8 __attribute__((ext_vector_type(8)));
typedef float ngm_f8 __attribute__((ext_vector_type(8)));
#endif

// GR x GC waves per group. Each group copies KC columns of its rows into shared memory first (16 bytes per lane, laid out so that a tile read
// hits every bank evenly). strip = how many group columns are worked on before moving to the next part of W (keeps W in the cache).
// Tried and slower: reading tiles straight from memory (45 TFLOPS), loading the next step during the multiply (58), 64-column steps (54).
template <int RT, int CT, int GR, int GC, int KC, typename Out>
__global__ void k_bf16_gemm_lds(const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ W, Out* __restrict__ C,
                                int M, int N, int K, int row_groups, int strip) {
#if defined(NGM_HAVE_WMMA)
    constexpr int TA = RT * GR, TW = CT * GC, KB = KC / 8, TH = 32 * GR * GC, LA = TA * 16 * KB, LW = TW * 16 * KB;
    const int per = strip * row_groups, s = blockIdx.x / per, q = blockIdx.x - s * per;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, n = lane & 15, hh = lane >> 4;
    const int grow = (q / strip) * TA * 16, gcol = (s * strip + q % strip) * TW * 16;
    if (grow >= M || gcol >= N) return;
    __shared__ __align__(16) uint4 xs[LA + LW];
    const int tr = (wave / GC) * RT, tc = (wave % GC) * CT;
    ngm_f8 acc[RT][CT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int c = 0; c < CT; ++c) acc[r][c] = ngm_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
    constexpr int NL = (LA + LW) / TH;  // 16-byte loads per lane and step
    static_assert((LA + LW) % TH == 0);
    const __nv_bfloat16* src[NL];
    int dst[NL];
    #pragma unroll
    for (int l = 0; l < NL; ++l) {
        const int i = tid + l * TH;
        const bool isa = i < LA;
        const int j = isa ? i : i - LA, row = j / KB, kb = j % KB;
        src[l] = (isa ? A + (int64_t)min(grow + row, M - 1) * K : W + (int64_t)min(gcol + row, N - 1) * K) + kb * 8;
        dst[l] = (isa ? 0 : LA) + ((row >> 4) * KB + kb) * 16 + (row & 15);
    }
    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KC) {
        __syncthreads();
        #pragma unroll
        for (int l = 0; l < NL; ++l) xs[dst[l]] = *reinterpret_cast<const uint4*>(src[l] + k0);
        __syncthreads();
        #pragma unroll
        for (int kh = 0; kh < KB; kh += 2) {
            auto tile = [&](int t) {
                const ngm_b8 lo = *reinterpret_cast<const ngm_b8*>(&xs[(t * KB + kh) * 16 + n]), hi = *reinterpret_cast<const ngm_b8*>(&xs[(t * KB + kh + 1) * 16 + n]);
                return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            };
            ngm_b16 w[CT];
            #pragma unroll
            for (int c = 0; c < CT; ++c) w[c] = tile(TA + tc + c);
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                const ngm_b16 a = tile(tr + r);
                #pragma unroll
                for (int c = 0; c < CT; ++c) acc[r][c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, w[c], acc[r][c]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = grow + (tr + r) * 16 + 2 * i + hh;
            if (row < M) {
                #pragma unroll
                for (int c = 0; c < CT; ++c) {
                    const int col = gcol + (tc + c) * 16 + n;
                    if (col < N) {
                        if constexpr (sizeof(Out) == 4) C[(int64_t)row * N + col] = acc[r][c][i];
                        else C[(int64_t)row * N + col] = nc_f32_to_bf16_dev(acc[r][c][i]);
                    }
                }
            }
        }
    }
#endif
}

template <int RT, int CT, int GR, int GC, int KC, typename Out>
static void ngm_launch_lds(const __nv_bfloat16* A, const __nv_bfloat16* W, Out* C, int M, int N, int K, int strip_cols, cudaStream_t stream) {
    const int rg = (M + RT * GR * 16 - 1) / (RT * GR * 16), cg = (N + CT * GC * 16 - 1) / (CT * GC * 16);
    const int strip = std::max(1, std::min(cg, strip_cols / (CT * GC * 16)));
    k_bf16_gemm_lds<RT, CT, GR, GC, KC, Out><<<(cg + strip - 1) / strip * strip * rg, 32 * GR * GC, 0, stream>>>(A, W, C, M, N, K, rg, strip);
}

int nc_hip_gemm_mode = [] { const char* e = getenv("STRATA_GEMM_TC"); return e ? atoi(e) : 1; }();  // 0 = library
long nc_hip_gemm_count = 0;  // launches so far, to prove that a run used it

// Only for rounded (bf16) results: with one running sum per value the f32 result is up to 10x less exact than the library's (1e-5 at K = 3072), so the
// router keeps the library. True when the multiply was launched here; false leaves it to the library.
template <typename Out>
static bool nc_hip_gemm(const __nv_bfloat16* A, const __nv_bfloat16* W, Out* C, int M, int N, int K, int sm, cudaStream_t stream) {
    if (!nc_hip_gemm_mode || sm < 110 || sm >= 120 || M < 256 || N < 256 || (K & 31)) return false;
    if ((reinterpret_cast<uintptr_t>(A) | reinterpret_cast<uintptr_t>(W)) & 15) return false;
    if (nc_hip_gemm_count++ == 0) std::fprintf(stderr, "[nc]   Own large matrix multiply in use (first: %d tokens, %d -> %d)\n", M, K, N);
    ngm_launch_lds<4, 4, 4, 2, 32>(A, W, C, M, N, K, 2048, stream);
    return true;
}
bool nc_hip_gemm_bf16(const __nv_bfloat16* A, const __nv_bfloat16* W, __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream) {
    return nc_hip_gemm(A, W, C, M, N, K, current_device_sm(), stream);
}
#endif
