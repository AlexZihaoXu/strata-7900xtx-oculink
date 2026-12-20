// nc_hip_mqa.inc - local addition: attention over the DSA-selected tokens with an int8 KV cache, on RDNA3 matrix hardware.
// One workgroup per token: 8 waves share the keys in tiles of 16, all 16 heads at once, and merge their softmax parts at the end.
// Included by nc_kernels.cu before nc_mqa_attention, after nc_hip_dsa.inc.
#if defined(STRATA_USE_HIP)
typedef uint4 nch_u4u __attribute__((aligned(2)));

constexpr int NCM_QSTR = 256 + 8;   // padded rows avoid LDS bank conflicts
constexpr int NCM_VHALF = 256 + 16;

__global__ void __launch_bounds__(256) k_mqa_wmma_q8(
    const __nv_bfloat16* __restrict__ q, const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const int32_t* __restrict__ sparse_idx, int topk, __nv_bfloat16* __restrict__ out) {
#if defined(NCH_HAVE_WMMA)
    __shared__ __align__(16) _Float16 s_q[16 * NCM_QSTR];
    __shared__ __align__(16) float s_area[8 * 2 * 256];  // value tiles while looping, partial results while merging
    __shared__ float s_m[8 * 16], s_l[8 * 16];
    const int t = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, n = lane & 15, hh = lane >> 4;
    const int32_t* idx = sparse_idx + (int64_t)t * topk;
    _Float16* vs = reinterpret_cast<_Float16*>(s_area) + wid * 2 * NCM_VHALF;

    // queries, scaled by 1 / sqrt(256)
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int e = tid + i * 256, h = e >> 5, d8 = e & 31;
        const uint4 v = reinterpret_cast<const uint4*>(q + ((int64_t)t * 16 + h) * 256)[d8];
        const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
        nch_h8 o;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = nc_bf162_to_f32x2_dev(vv[j]);
            o[2 * j] = (_Float16)(f.x * 0.0625f);
            o[2 * j + 1] = (_Float16)(f.y * 0.0625f);
        }
        *reinterpret_cast<nch_h8*>(&s_q[h * NCM_QSTR + d8 * 8]) = o;
    }
    __syncthreads();

    auto wide = [](nch_h8 a, nch_h8 b) { return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); };
    auto block16 = [](const uint8_t* bp, float s, int half) {  // 16 int8 values of a 32-value block
        const uint4 raw = *reinterpret_cast<const nch_u4u*>(bp + 2 + half * 16);
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        nch_h16 o;
        #pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = (_Float16)(s * (float)(int8_t)(w[i >> 2] >> (8 * (i & 3))));
        return o;
    };
    auto partner = [](float x) { return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0u, __builtin_bit_cast(uint32_t, x), 0x76543210u, 0xfedcba98u, false, false)); };
    auto partner_h2 = [](_Float16 a, _Float16 b) {
        typedef _Float16 h2 __attribute__((ext_vector_type(2)));
        const h2 v = {a, b};
        return __builtin_bit_cast(h2, __builtin_amdgcn_permlanex16(0u, __builtin_bit_cast(uint32_t, v), 0x76543210u, 0xfedcba98u, false, false));
    };
    auto per_head = [&](float x, float f[8]) {  // lane n holds head n's value; result rows are heads 2i+hh
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), 2 * i));
            const float b = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), 2 * i + 1));
            f[i] = hh ? b : a;
        }
    };

    nch_f8 acc[16];
    #pragma unroll
    for (int b = 0; b < 16; ++b) acc[b] = nch_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -FLT_MAX, l = 0.0f;  // head n: running maximum and sum

    #pragma unroll 1
    for (int base = wid * 16; base < topk; base += 128) {
        const int pos = base + n < topk ? idx[base + n] : -1;
        const uint32_t valid = (uint32_t)__builtin_amdgcn_ballot_w32(pos >= 0) & 0xffffu;
        if (!valid) continue;
        const uint8_t* kp = k_cache + (int64_t)max(pos, 0) * 272;
        const uint8_t* vp = v_cache + (int64_t)max(pos, 0) * 272;

        // scores: row = key, column = head
        nch_f8 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll 2
        for (int b = 0; b < 8; ++b) {
            const uint8_t* bp = kp + b * 34;
            const float s = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const nch_h16 a = block16(bp, s, half);
                const nch_h8* qp = reinterpret_cast<const nch_h8*>(&s_q[n * NCM_QSTR + b * 32 + half * 16]);
                z = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, wide(qp[0], qp[1]), z);
            }
        }
        float mx = m;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (!((valid >> (2 * i + hh)) & 1u)) z[i] = -FLT_MAX;
            mx = fmaxf(mx, z[i]);
        }
        mx = fmaxf(mx, partner(mx));
        if (__builtin_amdgcn_ballot_w32(mx > m)) {  // rescale what was summed so far, only when a maximum moved
            const float al = (m == -FLT_MAX) ? 0.0f : __expf(m - mx);
            float f[8];
            per_head(al, f);
            #pragma unroll
            for (int b = 0; b < 16; ++b) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[b][i] *= f[i];
            }
            l *= al;
            m = mx;
        }
        nch_h16 p;  // head n: weights of the 16 keys
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const _Float16 p0 = (_Float16)(z[2 * i] == -FLT_MAX ? 0.0f : __expf(z[2 * i] - mx));
            const _Float16 p1 = (_Float16)(z[2 * i + 1] == -FLT_MAX ? 0.0f : __expf(z[2 * i + 1] - mx));
            const auto o = partner_h2(p0, p1);
            p[4 * i] = hh ? o[0] : p0;
            p[4 * i + 1] = hh ? p0 : o[0];
            p[4 * i + 2] = hh ? o[1] : p1;
            p[4 * i + 3] = hh ? p1 : o[1];
            sum += (float)p0 + (float)p1;
        }
        l += sum + partner(sum);

        // values: turned in LDS so that a lane holds one dimension of all 16 keys
        #pragma unroll 2
        for (int b = 0; b < 8; ++b) {
            const uint8_t* bp = vp + b * 34;
            const float s = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
            const nch_h16 v = block16(bp, s, hh);
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
            #pragma unroll
            for (int d = 0; d < 16; ++d) vs[hh * NCM_VHALF + d * 16 + n] = v[d];
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const nch_h8* r = reinterpret_cast<const nch_h8*>(&vs[half * NCM_VHALF + n * 16]);
                acc[b * 2 + half] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p, wide(r[0], r[1]), acc[b * 2 + half]);
            }
        }
    }

    if (hh == 0) { s_m[wid * 16 + n] = m; s_l[wid * 16 + n] = l; }
    __syncthreads();
    float M = -FLT_MAX, L = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) M = fmaxf(M, s_m[w * 16 + n]);
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (s_m[w * 16 + n] != -FLT_MAX) L += s_l[w * 16 + n] * __expf(s_m[w * 16 + n] - M);
    float f[8];
    per_head((m == -FLT_MAX || !(L > 0.0f)) ? 0.0f : __expf(m - M) / L, f);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        __syncthreads();
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_area[(wid * 2 + b) * 256 + (2 * i + hh) * 16 + n] = acc[2 * r + b][i] * f[i];
        }
        __syncthreads();
        const int b = tid >> 7, h = (tid >> 3) & 15, d = (tid & 7) * 2;
        float x = 0.0f, y = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float2 v = *reinterpret_cast<const float2*>(&s_area[(w * 2 + b) * 256 + h * 16 + d]);
            x += v.x;
            y += v.y;
        }
        *reinterpret_cast<uint32_t*>(out + ((int64_t)t * 16 + h) * 256 + (2 * r + b) * 16 + d) = nc_f32x2_to_bf162_bits(x, y);
    }
#endif
}
#endif
