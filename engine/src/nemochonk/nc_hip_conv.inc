// nc_hip_conv.inc - local addition: the GDP input convolution (4 taps, SiLU) for long chunks, reading straight from the fused projection.
// A thread owns 4 neighbouring channels for 256 tokens, so rows move in whole cache lines. Same arithmetic as k_gdp_conv1d_silu_qkv.
// Included by nc_kernels.cu after nc_gdp_conv1d_silu_qkv.
#if defined(STRATA_USE_HIP)
int nc_hip_conv_mode = [] { const char* e = getenv("STRATA_GDP_CONV"); return e ? atoi(e) : 1; }();
constexpr int NCV_SEG = 256, NCV_TILE = 1024;

__global__ void __launch_bounds__(256) k_gdp_conv_rows(
    const __nv_bfloat16* __restrict__ q_in, __nv_bfloat16* __restrict__ q_out, const __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w, int dq, int sq,
    const __nv_bfloat16* __restrict__ k_in, __nv_bfloat16* __restrict__ k_out, const __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w, int dk, int sk,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ v_out, const __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w, int dv, int sv, int T) {
    int c = blockIdx.x * NCV_TILE + threadIdx.x * 4;
    const __nv_bfloat16 *in, *st, *cw;
    __nv_bfloat16* out;
    int C, S;
    if (c < dq) { in = q_in; out = q_out; st = q_st; cw = q_w; C = dq; S = sq; }
    else if (c < dq + dk) { c -= dq; in = k_in; out = k_out; st = k_st; cw = k_w; C = dk; S = sk; }
    else if (c < dq + dk + dv) { c -= dq + dk; in = v_in; out = v_out; st = v_st; cw = v_w; C = dv; S = sv; }
    else return;
    const int t0 = blockIdx.y * NCV_SEG, t1 = min(T, t0 + NCV_SEG);
    in += c;
    out += c;
    float w[4][4], s[3][4];  // [tap][channel], [age][channel]
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) w[i][j] = nc_bf16_to_f32_dev(cw[(int64_t)(c + j) * 4 + i]);
        #pragma unroll
        for (int i = 0; i < 3; ++i) s[i][j] = nc_bf16_to_f32_dev(t0 == 0 ? st[(int64_t)(c + j) * 3 + i] : in[(int64_t)(t0 - 3 + i) * S + j]);
    }
    #pragma unroll 1
    for (int t = t0; t < t1; t += 8) {
        uint2 x[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) x[u] = t + u < t1 ? *reinterpret_cast<const uint2*>(in + (int64_t)(t + u) * S) : make_uint2(0, 0);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float2 a = nc_bf162_to_f32x2_dev(x[u].x), b = nc_bf162_to_f32x2_dev(x[u].y);
            const float xv[4] = {a.x, a.y, b.x, b.y};
            float y[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                y[j] = d_silu(fmaf(s[0][j], w[0][j], fmaf(s[1][j], w[1][j], fmaf(s[2][j], w[2][j], xv[j] * w[3][j]))));
                s[0][j] = s[1][j];
                s[1][j] = s[2][j];
                s[2][j] = xv[j];
            }
            if (t + u < t1) *reinterpret_cast<uint2*>(out + (int64_t)(t + u) * C) = make_uint2(nc_f32x2_to_bf162_bits(y[0], y[1]), nc_f32x2_to_bf162_bits(y[2], y[3]));
        }
    }
}

// The last 3 input rows become the next chunk's history.
__global__ void k_gdp_conv_state(const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ st, int C, int S, int T) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    #pragma unroll
    for (int i = 0; i < 3; ++i) st[(int64_t)c * 3 + i] = in[(int64_t)(T - 3 + i) * S + c];
}

// Gate, decay and beta columns, 8 values at a time.
__global__ void k_gdp_tail_cols(const __nv_bfloat16* __restrict__ in, int S, __nv_bfloat16* __restrict__ o0, int d0,
                                __nv_bfloat16* __restrict__ o1, int d1, __nv_bfloat16* __restrict__ o2, int d2, int T) {
    const uint32_t n = (uint32_t)(d0 + d1 + d2) / 8, i = blockIdx.x * 256u + threadIdx.x, t = i / n;
    if (t >= (uint32_t)T) return;
    int c = (int)(i % n) * 8;
    const uint4 x = *reinterpret_cast<const uint4*>(in + (int64_t)t * S + c);
    __nv_bfloat16* o;
    if (c < d0) o = o0 + (int64_t)t * d0 + c;
    else if ((c -= d0) < d1) o = o1 + (int64_t)t * d1 + c;
    else { c -= d1; o = o2 + (int64_t)t * d2 + c; }
    *reinterpret_cast<uint4*>(o) = x;
}

bool nc_gdp_conv_rows_ok(int dq, int dk, int dv, int dg, int dd, int db, int T) {
    const int sm = current_device_sm();
    return nc_hip_conv_mode != 0 && sm >= 110 && sm < 120 && T >= 512 && (dq % NCV_TILE) == 0 && (dk % NCV_TILE) == 0 && (dv & 7) == 0 && (dg & 7) == 0 && (dd & 7) == 0 && (db & 7) == 0;
}
void nc_gdp_conv_rows(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq, int sq,
                      const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk, int sk,
                      const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv, int sv, int T, cudaStream_t stream) {
    k_gdp_conv_rows<<<dim3((dq + dk + dv + NCV_TILE - 1) / NCV_TILE, (T + NCV_SEG - 1) / NCV_SEG), 256, 0, stream>>>(
        q_in, q_out, q_st, q_w, dq, sq, k_in, k_out, k_st, k_w, dk, sk, v_in, v_out, v_st, v_w, dv, sv, T);
    k_gdp_conv_state<<<(dq + 255) / 256, 256, 0, stream>>>(q_in, q_st, dq, sq, T);
    k_gdp_conv_state<<<(dk + 255) / 256, 256, 0, stream>>>(k_in, k_st, dk, sk, T);
    k_gdp_conv_state<<<(dv + 255) / 256, 256, 0, stream>>>(v_in, v_st, dv, sv, T);
}
void nc_gdp_tail_cols(const __nv_bfloat16* in, int S, __nv_bfloat16* g, int dg, __nv_bfloat16* d, int dd, __nv_bfloat16* b, int db, int T, cudaStream_t stream) {
    const int64_t n = (int64_t)T * ((dg + dd + db) / 8);
    k_gdp_tail_cols<<<(int)((n + 255) / 256), 256, 0, stream>>>(in, S, g, dg, d, dd, b, db, T);
}
#else
bool nc_gdp_conv_rows_ok(int, int, int, int, int, int, int) { return false; }
void nc_gdp_conv_rows(const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, const __nv_bfloat16*, int, int, const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, const __nv_bfloat16*, int, int,
                      const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, const __nv_bfloat16*, int, int, int, cudaStream_t) {}
void nc_gdp_tail_cols(const __nv_bfloat16*, int, __nv_bfloat16*, int, __nv_bfloat16*, int, __nv_bfloat16*, int, int, cudaStream_t) {}
#endif
