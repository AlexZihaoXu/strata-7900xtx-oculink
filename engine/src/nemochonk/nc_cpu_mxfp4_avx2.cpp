// engine/src/nemochonk/nc_cpu_mxfp4_avx2.cpp - Isolated AVX2+FMA+F16C translation unit for MXFP4 + K-quant CPU experts.
// Compiled ONLY on x86_64 with -mavx2 -mfma -mf16c (/arch:AVX2 on MSVC).
// Zero static initializers, called strictly behind runtime CPUID check (nc_cpu_has_avx2()).
#include "nc_cpu_mxfp4.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#endif

namespace strata::nemochonk {

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
namespace {

inline float hsum256_ps_avx2(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline int hsum128_epi32_avx2(__m128i v) noexcept {
    __m128i t = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1)));
}

inline int hsum256_epi32_avx2(__m256i v) noexcept {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    return hsum128_epi32_avx2(s);
}

inline float fp16_u16_to_f32_avx2(uint16_t h) noexcept {
#if defined(__F16C__) || defined(_MSC_VER)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
#else
    return nc_dq::fp16_to_f32(h);
#endif
}

inline uint16_t rd_u16_avx2(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline float e8m0_to_f32_avx2(uint8_t e) noexcept {
    if (e == 0) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Returns [sum_lo16, sum_hi16] exact int32 dot products of 32 unsigned bytes u and 32 signed bytes s
inline void dot_u8s8_halves_avx2(__m256i u, __m256i s, int& lo16, int& hi16) noexcept {
    __m256i p16 = _mm256_maddubs_epi16(u, s);
    __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    lo16 = hsum128_epi32_avx2(_mm256_castsi256_si128(p32));
    hi16 = hsum128_epi32_avx2(_mm256_extracti128_si256(p32, 1));
}

inline int dot_u8s8_sum32_avx2(__m256i u, __m256i s) noexcept {
    __m256i p16 = _mm256_maddubs_epi16(u, s);
    __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    return hsum256_epi32_avx2(p32);
}

inline void k4_scale_min_avx2(int j, const uint8_t* s, uint8_t& sc, uint8_t& mn) noexcept {
    nc_dq::k4_scale_min(j, s, sc, mn);
}

}  // namespace
#endif

float nc_mxfp4_dot_f32_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                 const float* x, int K) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m256 total_acc = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const float half_scale = 0.5f * e8m0_to_f32_avx2(e);
        const __m256 vscale = _mm256_set1_ps(half_scale);

        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo_idx = _mm_and_si128(raw, mask_lo);
        const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
        const __m128i lo_q = _mm_shuffle_epi8(lut_2x, lo_idx);
        const __m128i hi_q = _mm_shuffle_epi8(lut_2x, hi_idx);
        const __m128i q0 = _mm_unpacklo_epi8(lo_q, hi_q);
        const __m128i q1 = _mm_unpackhi_epi8(lo_q, hi_q);

        const float* xb = x + (b << 5);
        __m256 blk_acc = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), _mm256_loadu_ps(xb + 0));
        blk_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), _mm256_loadu_ps(xb + 8), blk_acc);
        blk_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), _mm256_loadu_ps(xb + 16), blk_acc);
        blk_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), _mm256_loadu_ps(xb + 24), blk_acc);
        total_acc = _mm256_fmadd_ps(blk_acc, vscale, total_acc);
    }
    return hsum256_ps_avx2(total_acc);
#else
    (void)packed_row; (void)scale_row; (void)x; (void)K;
    return 0.0f;
#endif
}

void nc_mxfp4_gemv_4rows_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                   const uint8_t* scale_base,  size_t scale_stride,
                                   const float* x, int K, float out4[4]) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    const uint8_t* p0 = packed_base, *p1 = p0 + packed_stride, *p2 = p1 + packed_stride, *p3 = p2 + packed_stride;
    const uint8_t* s0 = scale_base,  *s1 = s0 + scale_stride,  *s2 = s1 + scale_stride,  *s3 = s2 + scale_stride;

    for (int b = 0; b < n_blocks; ++b) {
        const float* xb = x + (b << 5);
        const __m256 x0 = _mm256_loadu_ps(xb + 0),  x1 = _mm256_loadu_ps(xb + 8);
        const __m256 x2 = _mm256_loadu_ps(xb + 16), x3 = _mm256_loadu_ps(xb + 24);
        auto do_row = [&](const uint8_t* pr, uint8_t e, __m256& acc) {
            if (e == 0) return;
            const __m256 vs = _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e));
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + (b << 4)));
            const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
            const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
            const __m128i q0 = _mm_unpacklo_epi8(lo, hi), q1 = _mm_unpackhi_epi8(lo, hi);
            __m256 ba = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), x0);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), x1, ba);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), x2, ba);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), x3, ba);
            acc = _mm256_fmadd_ps(ba, vs, acc);
        };
        do_row(p0, s0[b], acc0); do_row(p1, s1[b], acc1);
        do_row(p2, s2[b], acc2); do_row(p3, s3[b], acc3);
    }
    out4[0] = hsum256_ps_avx2(acc0); out4[1] = hsum256_ps_avx2(acc1);
    out4[2] = hsum256_ps_avx2(acc2); out4[3] = hsum256_ps_avx2(acc3);
#else
    (void)packed_base; (void)packed_stride; (void)scale_base; (void)scale_stride; (void)x; (void)K;
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
#endif
}

void nc_mxfp4_row_multi_tok_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                      const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc[8];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const __m256 vs = _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
        const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
        const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
        const __m128i q1 = _mm_unpackhi_epi8(lo, hi);

        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), vs);
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), vs);
        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), vs);
        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), vs);

        const int off = b << 5;
        for (int m = 0; m < cnt; ++m) {
            const float* xb = x_ptrs[m] + off;
            __m256 a = acc[m];
            a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 0),  a);
            a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8),  a);
            a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), a);
            a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), a);
            acc[m] = a;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = hsum256_ps_avx2(acc[m]);
#else
    (void)packed_row; (void)scale_row; (void)x_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

// 16-bit path: E2M1 weights times two are small integers, so int16 inputs (one scale per vector) give exact int32
// block sums with about half the instructions of the float path. Inputs are stored as 16 even, then 16 odd columns
// per block of 32, which matches the low and high nibbles of the packed weights.
void nc_mxfp4_quant_i16_avx2_impl(const float* x, int16_t* out, float* scale, int K) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 mx = _mm256_setzero_ps();
    for (int i = 0; i < K; i += 8) mx = _mm256_max_ps(mx, _mm256_and_ps(absmask, _mm256_loadu_ps(x + i)));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    const float m = _mm_cvtss_f32(m4);
    *scale = m / 32767.0f;
    const __m256 inv = _mm256_set1_ps(m > 0.0f ? 32767.0f / m : 0.0f);
    const __m256i even_odd = _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
                                              0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
    auto q16 = [&](const float* p) {  // 16 floats -> int16, as [8 even | 8 odd]
        __m256i v = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p), inv)),
                                       _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p + 8), inv)));
        v = _mm256_shuffle_epi8(_mm256_permute4x64_epi64(v, 0xD8), even_odd);
        return _mm256_permute4x64_epi64(v, 0xD8);
    };
    for (int i = 0; i < K; i += 32) {
        const __m256i a = q16(x + i), b = q16(x + i + 16);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_permute2x128_si256(a, b, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 16), _mm256_permute2x128_si256(a, b, 0x31));
    }
#else
    (void)x; (void)out; (void)K; *scale = 0.0f;
#endif
}

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
namespace {
struct HalfScaleLut {
    alignas(32) float v[256];
    HalfScaleLut() noexcept { v[0] = 0.0f; for (int e = 1; e < 256; ++e) v[e] = 0.5f * e8m0_to_f32_avx2((uint8_t)e); }
};
inline const float* half_scale_lut() noexcept { static const HalfScaleLut l; return l.v; }

template <int N>
inline void mxfp4_row_i16(const uint8_t* packed_row, const uint8_t* scale_row, const int16_t* const* x,
                          const float* x_scale, int K, const float* half, float* out_m) noexcept {
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m256 acc[N];
    for (int m = 0; m < N; ++m) acc[m] = _mm256_setzero_ps();
    for (int b = 0; b < n_blocks; ++b) {
        const __m256 vs = _mm256_broadcast_ss(half + scale_row[b]);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m256i we = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo)));
        const __m256i wo = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo)));
        for (int m = 0; m < N; ++m) {
            const __m256i* xb = reinterpret_cast<const __m256i*>(x[m] + (b << 5));
            const __m256i p = _mm256_add_epi32(_mm256_madd_epi16(we, _mm256_loadu_si256(xb)),
                                               _mm256_madd_epi16(wo, _mm256_loadu_si256(xb + 1)));
            acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), vs, acc[m]);
        }
    }
    for (int m = 0; m < N; ++m) out_m[m] = hsum256_ps_avx2(acc[m]) * x_scale[m];
}
}  // namespace
#endif

// `rows` consecutive rows for cnt (1..8) tokens; out[r * cnt + m].
void nc_mxfp4_rows_i16_avx2_impl(const uint8_t* packed, size_t pstride, const uint8_t* scale, size_t sstride, int rows,
                                 const int16_t* const* x, const float* x_scale, int cnt, int K, float* out) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const float* half = half_scale_lut();
    for (int r = 0; r < rows; ++r, packed += pstride, scale += sstride, out += cnt) {
        switch (cnt) {
            case 1: mxfp4_row_i16<1>(packed, scale, x, x_scale, K, half, out); break;
            case 2: mxfp4_row_i16<2>(packed, scale, x, x_scale, K, half, out); break;
            case 3: mxfp4_row_i16<3>(packed, scale, x, x_scale, K, half, out); break;
            case 4: mxfp4_row_i16<4>(packed, scale, x, x_scale, K, half, out); break;
            case 5: mxfp4_row_i16<5>(packed, scale, x, x_scale, K, half, out); break;
            case 6: mxfp4_row_i16<6>(packed, scale, x, x_scale, K, half, out); break;
            case 7: mxfp4_row_i16<7>(packed, scale, x, x_scale, K, half, out); break;
            default: mxfp4_row_i16<8>(packed, scale, x, x_scale, K, half, out); break;
        }
    }
#else
    (void)packed; (void)pstride; (void)scale; (void)sstride; (void)rows; (void)x; (void)x_scale; (void)cnt; (void)K; (void)out;
#endif
}

// Local addition: one whole expert for up to 32 tokens on one thread. Weights are unpacked once per 4 rows and reused for every token.
// Scales are powers of two, so within 8 blocks they become exact shifts of the integer weights and the sums stay in int32.
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
namespace {
struct Rows4 {
    alignas(32) int16_t w[32 * 4 * 32];  // [block][row][16 even | 16 odd], shifted to the segment's scale
    alignas(32) int16_t ow[128][32];     // blocks whose scale is too small for a shared shift, done one by one
    float scale[4][4], oscale[128];      // [segment of 8 blocks][row]
    int oat[128], orow[128];
    int nblocks, nout;
};

inline void unpack_rows4(const uint8_t* packed, size_t ps, const uint8_t* scale, size_t ss, int b0, int nb, Rows4& o) noexcept {
    const __m128i lut_2x = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F), ones = _mm_set1_epi8(-1), zero = _mm_setzero_si128();
    alignas(32) static const int16_t pow2[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    const float* half = half_scale_lut();
    o.nblocks = nb;
    o.nout = 0;
    for (int s = 0; s < nb; s += 8) {  // whole segments of 8: nb is a multiple of 8
        for (int r = 0; r < 4; ++r) {
            const uint8_t* e = scale + r * ss + b0 + s;
            const uint8_t* pk = packed + r * ps + (static_cast<size_t>(b0 + s) << 4);
            _mm_prefetch(reinterpret_cast<const char*>(pk + 4 * ps), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pk + 4 * ps + 64), _MM_HINT_T0);
            const __m128i ev = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(e));
            const int mx = 255 - (_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_cvtepu8_epi16(_mm_xor_si128(ev, ones)))) & 0xFFFF);
            const int lo = mx > 8 ? mx - 7 : 1;  // 4 * 12 * 32767 * 8 blocks * 2^7 fits in int32
            o.scale[s >> 3][r] = half[lo];
            const __m128i vl = _mm_set1_epi8(static_cast<char>(lo));
            const uint32_t low = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_subs_epu8(vl, ev), zero))) ^ 0xFFFFu;  // scale below the window
            alignas(8) uint8_t sh[8];
            _mm_storel_epi64(reinterpret_cast<__m128i*>(sh), _mm_subs_epu8(ev, vl));
            for (int b = 0; b < 8; ++b) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pk + (b << 4)));
                __m256i we = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo)));
                __m256i wo = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo)));
                int16_t* d = o.w + ((s + b) * 4 + r) * 32;
                if ((low >> b) & 1u) {
                    if (e[b]) {
                        _mm256_store_si256(reinterpret_cast<__m256i*>(o.ow[o.nout]), we);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(o.ow[o.nout] + 16), wo);
                        o.oscale[o.nout] = half[e[b]];
                        o.oat[o.nout] = (s + b) * 32;
                        o.orow[o.nout++] = r;
                    }
                    we = wo = _mm256_setzero_si256();
                } else {
                    const __m256i m = _mm256_set1_epi16(pow2[sh[b]]);
                    we = _mm256_mullo_epi16(we, m);
                    wo = _mm256_mullo_epi16(wo, m);
                }
                _mm256_store_si256(reinterpret_cast<__m256i*>(d), we);
                _mm256_store_si256(reinterpret_cast<__m256i*>(d + 16), wo);
            }
        }
    }
}

// out[t * 4 + r] += rows r times inputs t
template <int NT>
inline void rows4_kernel(const Rows4& q, const int16_t* const* x, float* out) noexcept {
    __m256 f[NT * 4];
    for (int i = 0; i < NT * 4; ++i) f[i] = _mm256_setzero_ps();
    const int16_t* w = q.w;
    for (int s = 0; s < q.nblocks; s += 8) {
        __m256i a[NT * 4];
        const int16_t* x0 = x[0] + s * 32;
#if defined(__GNUC__) && defined(__x86_64__)
        if constexpr (NT == 2) {  // 8 sums, 4 inputs, 1 weight and 1 product: written out, the compiler spills the sums
            const int16_t* x1 = x[1] + s * 32;
            long n = 8;
#define NC_ROW(o0, o1, a0, a1) \
            "vmovdqa " o0 "(%[w]), %%ymm12\n vpmaddwd %%ymm8, %%ymm12, %%ymm13\n vpaddd %%ymm13, %%" a0 ", %%" a0 "\n" \
            "vpmaddwd %%ymm10, %%ymm12, %%ymm13\n vpaddd %%ymm13, %%" a1 ", %%" a1 "\n" \
            "vmovdqa " o1 "(%[w]), %%ymm12\n vpmaddwd %%ymm9, %%ymm12, %%ymm13\n vpaddd %%ymm13, %%" a0 ", %%" a0 "\n" \
            "vpmaddwd %%ymm11, %%ymm12, %%ymm13\n vpaddd %%ymm13, %%" a1 ", %%" a1 "\n"
            __asm__ volatile(
                "vpxor %%ymm0, %%ymm0, %%ymm0\n vpxor %%ymm1, %%ymm1, %%ymm1\n vpxor %%ymm2, %%ymm2, %%ymm2\n vpxor %%ymm3, %%ymm3, %%ymm3\n"
                "vpxor %%ymm4, %%ymm4, %%ymm4\n vpxor %%ymm5, %%ymm5, %%ymm5\n vpxor %%ymm6, %%ymm6, %%ymm6\n vpxor %%ymm7, %%ymm7, %%ymm7\n"
                ".p2align 5\n1:\n"
                "vmovdqu (%[x0]), %%ymm8\n vmovdqu 32(%[x0]), %%ymm9\n vmovdqu (%[x1]), %%ymm10\n vmovdqu 32(%[x1]), %%ymm11\n"
                NC_ROW("0", "32", "ymm0", "ymm4") NC_ROW("64", "96", "ymm1", "ymm5") NC_ROW("128", "160", "ymm2", "ymm6") NC_ROW("192", "224", "ymm3", "ymm7")
                "add $256, %[w]\n add $64, %[x0]\n add $64, %[x1]\n dec %[n]\n jnz 1b\n"
                "vmovdqa %%ymm0, (%[a])\n vmovdqa %%ymm1, 32(%[a])\n vmovdqa %%ymm2, 64(%[a])\n vmovdqa %%ymm3, 96(%[a])\n"
                "vmovdqa %%ymm4, 128(%[a])\n vmovdqa %%ymm5, 160(%[a])\n vmovdqa %%ymm6, 192(%[a])\n vmovdqa %%ymm7, 224(%[a])\n"
                : [w] "+r"(w), [x0] "+r"(x0), [x1] "+r"(x1), [n] "+r"(n)
                : [a] "r"(a)
                : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "cc", "memory");
#undef NC_ROW
        } else
#endif
        {
            const int16_t* xs[2] = {x0, NT == 2 ? x[NT - 1] + s * 32 : x0};
            for (int i = 0; i < NT * 4; ++i) a[i] = _mm256_setzero_si256();
            for (int b = 0; b < 8; ++b, w += 128)
                for (int t = 0; t < NT; ++t) {
                    const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xs[t] + b * 32));
                    const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xs[t] + b * 32 + 16));
                    for (int r = 0; r < 4; ++r) {
                        a[t * 4 + r] = _mm256_add_epi32(a[t * 4 + r], _mm256_madd_epi16(xe, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + r * 32))));
                        a[t * 4 + r] = _mm256_add_epi32(a[t * 4 + r], _mm256_madd_epi16(xo, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + r * 32 + 16))));
                    }
                }
        }
        for (int t = 0; t < NT; ++t)
            for (int r = 0; r < 4; ++r) f[t * 4 + r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a[t * 4 + r]), _mm256_broadcast_ss(&q.scale[s >> 3][r]), f[t * 4 + r]);
    }
    for (int k = 0; k < q.nout; ++k)
        for (int t = 0; t < NT; ++t) {
            const __m256i* xb = reinterpret_cast<const __m256i*>(x[t] + q.oat[k]);
            const __m256i v = _mm256_add_epi32(_mm256_madd_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(q.ow[k])), _mm256_loadu_si256(xb)),
                                               _mm256_madd_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(q.ow[k] + 16)), _mm256_loadu_si256(xb + 1)));
            f[t * 4 + q.orow[k]] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v), _mm256_broadcast_ss(&q.oscale[k]), f[t * 4 + q.orow[k]]);
        }
    for (int t = 0; t < NT; ++t) {
        const __m256 h = _mm256_hadd_ps(_mm256_hadd_ps(f[t * 4], f[t * 4 + 1]), _mm256_hadd_ps(f[t * 4 + 2], f[t * 4 + 3]));
        _mm_storeu_ps(out + t * 4, _mm_add_ps(_mm_loadu_ps(out + t * 4), _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1))));
    }
}

inline __m256 tanh_pos(__m256 x) noexcept {  // x >= 0, Cephes tanhf / expf
    const __m256 z = _mm256_mul_ps(x, x);
    __m256 p = _mm256_set1_ps(-5.70498872745e-3f);
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(2.06390887954e-2f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-5.37397155531e-2f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.33314422036e-1f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-3.33332819422e-1f));
    const __m256 small = _mm256_fmadd_ps(_mm256_mul_ps(p, z), x, x);
    const __m256 big_mask = _mm256_cmp_ps(x, _mm256_set1_ps(0.625f), _CMP_GE_OQ);
    if (_mm256_testz_ps(big_mask, big_mask)) return small;
    const __m256 y = _mm256_min_ps(_mm256_add_ps(x, x), _mm256_set1_ps(80.0f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(y, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 g = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), y);
    g = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), g);
    __m256 e = _mm256_set1_ps(1.9875691500e-4f);
    e = _mm256_fmadd_ps(e, g, _mm256_set1_ps(1.3981999507e-3f));
    e = _mm256_fmadd_ps(e, g, _mm256_set1_ps(8.3334519073e-3f));
    e = _mm256_fmadd_ps(e, g, _mm256_set1_ps(4.1665795894e-2f));
    e = _mm256_fmadd_ps(e, g, _mm256_set1_ps(1.6666665459e-1f));
    e = _mm256_fmadd_ps(e, g, _mm256_set1_ps(5.0000001201e-1f));
    e = _mm256_add_ps(_mm256_fmadd_ps(e, _mm256_mul_ps(g, g), g), _mm256_set1_ps(1.0f));
    e = _mm256_mul_ps(e, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23)));
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 big = _mm256_sub_ps(one, _mm256_div_ps(_mm256_set1_ps(2.0f), _mm256_add_ps(e, one)));
    return _mm256_blendv_ps(small, big, big_mask);
}

inline __m256 bf16_round8(__m256 x) noexcept {
    const __m256i u = _mm256_castps_si256(x);
    const __m256i r = _mm256_add_epi32(_mm256_add_epi32(u, _mm256_set1_epi32(0x7FFF)), _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1)));
    return _mm256_castsi256_ps(_mm256_and_si256(r, _mm256_set1_epi32(static_cast<int>(0xFFFF0000u))));
}

inline void relu2_tanh(float* y, int n, float clamp) noexcept {  // n a multiple of 8
    const __m256 vc = _mm256_set1_ps(clamp), vi = _mm256_set1_ps(1.0f / clamp), zero = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) {
        const __m256 v = _mm256_max_ps(_mm256_loadu_ps(y + i), zero);
        const __m256 c = bf16_round8(_mm256_mul_ps(vc, tanh_pos(_mm256_mul_ps(v, vi))));
        _mm256_storeu_ps(y + i, bf16_round8(_mm256_mul_ps(c, c)));
    }
}

// sums += NP pairs of columns times their values, H rows
template <int NP>
inline void cols_pairs(const uint8_t* const* col, const int32_t* vv, int H, int32_t* sums) noexcept {
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    const __m256i lo4 = _mm256_set1_epi8(0x0F);
    __m256i v[NP];
    for (int k = 0; k < NP; ++k) v[k] = _mm256_set1_epi32(vv[k]);
    for (int r = 0; r < H; r += 64) {
        __m256i a[NP], b[NP];
        for (int k = 0; k < NP; ++k) {
            a[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col[2 * k] + (r >> 1)));
            b[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col[2 * k + 1] + (r >> 1)));
        }
        for (int h = 0; h < 2; ++h) {
            __m256i* d = reinterpret_cast<__m256i*>(sums + r + h * 32);
            __m256i s0 = _mm256_load_si256(d), s1 = _mm256_load_si256(d + 1), s2 = _mm256_load_si256(d + 2), s3 = _mm256_load_si256(d + 3);
            for (int k = 0; k < NP; ++k) {
                const __m256i x = _mm256_shuffle_epi8(lut, _mm256_and_si256(h ? _mm256_srli_epi16(a[k], 4) : a[k], lo4));
                const __m256i y = _mm256_shuffle_epi8(lut, _mm256_and_si256(h ? _mm256_srli_epi16(b[k], 4) : b[k], lo4));
                const __m256i l = _mm256_unpacklo_epi8(x, y), u = _mm256_unpackhi_epi8(x, y);  // rows 0-7 | 16-23 and 8-15 | 24-31
                s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(l)), v[k]));
                s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(u)), v[k]));
                s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(l, 1)), v[k]));
                s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(u, 1)), v[k]));
            }
            _mm256_store_si256(d, s0); _mm256_store_si256(d + 1, s1); _mm256_store_si256(d + 2, s2); _mm256_store_si256(d + 3, s3);
        }
    }
}
}  // namespace
#endif

// inter: M * I floats, inter_q: M * I int16, out: M * H floats (overwritten, not yet weighted). Needs M <= 32, H and I multiples of 256, H <= 1024.
// stats, when given, gains {middle values, zero values, blocks of 32, all-zero blocks}.
void nc_mxfp4_expert_avx2_impl(const uint8_t* w1p, const uint8_t* w1s, const uint8_t* w2p, const uint8_t* w2s,
                               const int16_t* const* x, const float* x_scale, int M, int H, int I, float clamp,
                               float* inter, int16_t* inter_q, float* out, uint64_t* stats, bool w2_cols) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    Rows4 q;
    const size_t p1 = static_cast<size_t>(H >> 1), s1 = static_cast<size_t>(H >> 5), p2 = static_cast<size_t>(I >> 1), s2 = static_cast<size_t>(I >> 5);
    for (int r = 0; r < I; r += 4) {
        unpack_rows4(w1p + r * p1, p1, w1s + r * s1, s1, 0, H >> 5, q);
        for (int m = 0; m < M; m += 2) {
            float o[8] = {};
            const int nt = M - m < 2 ? 1 : 2;
            if (nt == 2) rows4_kernel<2>(q, x + m, o); else rows4_kernel<1>(q, x + m, o);
            for (int t = 0; t < nt; ++t) _mm_storeu_ps(inter + static_cast<size_t>(m + t) * I + r, _mm_mul_ps(_mm_loadu_ps(o + t * 4), _mm_set1_ps(x_scale[m + t])));
        }
    }
    if (w2_cols) {
        std::memset(out, 0, static_cast<size_t>(M) * H * sizeof(float));
        for (int m = 0; m < M; ++m) relu2_tanh(inter + static_cast<size_t>(m) * I, I, clamp);
        for (int c = 0; c < I; c += 128)
            for (int m = 0; m < M; ++m)
                nc_mxfp4_cols_avx2_impl(w2p, w2s, inter + static_cast<size_t>(m) * I + c, c, 128, H, 1.0f, out + static_cast<size_t>(m) * H);
        return;
    }
    float is[32];
    for (int m = 0; m < M; ++m) {
        float* y = inter + static_cast<size_t>(m) * I;
        relu2_tanh(y, I, clamp);
        nc_mxfp4_quant_i16_avx2_impl(y, inter_q + static_cast<size_t>(m) * I, &is[m], I);
        if (stats) {
            stats[0] += static_cast<uint64_t>(I);
            stats[2] += static_cast<uint64_t>(I >> 5);
            for (int i = 0; i < I; i += 32) {
                int nz = 0;
                for (int j = 0; j < 32; ++j) nz += inter_q[static_cast<size_t>(m) * I + i + j] == 0;
                stats[1] += static_cast<uint64_t>(nz);
                stats[3] += nz == 32;
            }
        }
    }
    for (int r = 0; r < H; r += 4) {
        float acc[34 * 4] = {};
        for (int b0 = 0; b0 < (I >> 5); b0 += 32) {
            const int nb = (I >> 5) - b0 < 32 ? (I >> 5) - b0 : 32;
            unpack_rows4(w2p + r * p2, p2, w2s + r * s2, s2, b0, nb, q);
            for (int m = 0; m < M; m += 2) {
                const int16_t* xp[2] = {inter_q + static_cast<size_t>(m) * I + b0 * 32, inter_q + static_cast<size_t>(m + 1) * I + b0 * 32};
                if (M - m < 2) rows4_kernel<1>(q, xp, acc + m * 4); else rows4_kernel<2>(q, xp, acc + m * 4);
            }
        }
        for (int m = 0; m < M; ++m) _mm_storeu_ps(out + static_cast<size_t>(m) * H + r, _mm_mul_ps(_mm_loadu_ps(acc + m * 4), _mm_set1_ps(is[m])));
    }
#else
    (void)w1p; (void)w1s; (void)w2p; (void)w2s; (void)x; (void)x_scale; (void)M; (void)H; (void)I; (void)clamp; (void)inter; (void)inter_q; (void)out; (void)stats; (void)w2_cols;
#endif
}

// ---- w2 stored by column, so the columns of zero middle values (about 87% of them) are never read ----
// Column c takes H / 2 bytes; every 32 bytes hold 64 rows (first 32 in the low nibbles). Scales: [block of 32 columns][row]. Same total size.
void nc_mxfp4_to_cols_avx2_impl(const uint8_t* p, const uint8_t* s, uint8_t* cp, uint8_t* cs, int H, int I) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const size_t ps = static_cast<size_t>(I >> 1), ss = static_cast<size_t>(I >> 5), col = static_cast<size_t>(H >> 1);
    for (int r = 0; r < H; ++r) for (size_t b = 0; b < ss; ++b) cs[b * H + r] = s[r * ss + b];
    const __m256i lo4 = _mm256_set1_epi8(0x0F), hi4 = _mm256_set1_epi8(static_cast<char>(0xF0));
    for (int r0 = 0; r0 < H; r0 += 64)
        for (size_t b = 0; b < ss; ++b) {
            __m128i t[4][16];
            for (int q = 0; q < 4; ++q) {
                __m128i x[16], y[16];
                for (int k = 0; k < 16; ++k) x[k] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + (r0 + q * 16 + k) * ps + b * 16));
                for (int pass = 0; pass < 4; ++pass) {  // 16 x 16 byte transpose
                    for (int k = 0; k < 8; ++k) { y[2 * k] = _mm_unpacklo_epi8(x[k], x[k + 8]); y[2 * k + 1] = _mm_unpackhi_epi8(x[k], x[k + 8]); }
                    std::memcpy(x, y, sizeof x);
                }
                std::memcpy(t[q], x, sizeof x);
            }
            for (int c = 0; c < 16; ++c) {
                const __m256i l = _mm256_set_m128i(t[1][c], t[0][c]), h = _mm256_set_m128i(t[3][c], t[2][c]);
                uint8_t* d = cp + (b * 32 + 2 * c) * col + (r0 >> 1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d), _mm256_or_si256(_mm256_and_si256(l, lo4), _mm256_slli_epi16(_mm256_and_si256(h, lo4), 4)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + col), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l, 4), lo4), _mm256_and_si256(h, hi4)));
            }
        }
#else
    (void)p; (void)s; (void)cp; (void)cs; (void)H; (void)I;
#endif
}

// acc[r] += wt * (sum over columns c of w2[r][c] * v[c - c0]). v >= 0, c0 and nc multiples of 32, nc <= 128, H a multiple of 64 up to 1024.
void nc_mxfp4_cols_avx2_impl(const uint8_t* cp, const uint8_t* cs, const float* v, int c0, int nc, int H, float wt, float* acc) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    __m256 mx = _mm256_setzero_ps();
    for (int i = 0; i < nc; i += 8) mx = _mm256_max_ps(mx, _mm256_loadu_ps(v + i));
    alignas(32) float mf[8];
    _mm256_store_ps(mf, mx);
    float m = 0.0f;
    for (float f : mf) m = f > m ? f : m;
    if (!(m > 0.0f)) return;
    const __m256 inv = _mm256_set1_ps(32767.0f / m), k = _mm256_set1_ps(m / 32767.0f * wt);
    const size_t col = static_cast<size_t>(H >> 1);
    alignas(32) int32_t q[128];
    const uint8_t* at[128 + 8];
    int32_t val[128 + 8];
    int end[4], n = 0;  // columns in use, block by block
    for (int b = 0; b < (nc >> 5); ++b) {
        uint32_t nz = 0;
        for (int i = 0; i < 4; ++i) {
            const __m256i x = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v + b * 32 + i * 8), inv));
            _mm256_store_si256(reinterpret_cast<__m256i*>(q + b * 32 + i * 8), x);
            nz |= static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(x, _mm256_setzero_si256())))) << (i * 8);
        }
        for (; nz; nz &= nz - 1) {
            const int j = b * 32 + static_cast<int>(__builtin_ctz(nz));
            at[n] = cp + static_cast<size_t>(c0 + j) * col;
            val[n++] = q[j];
        }
        end[b] = n;
    }
    auto ahead = [&](int i0, int i1) {
        for (int i = i0; i < (i1 < n ? i1 : n); ++i)
            for (size_t o = 0; o < col + 63; o += 64) _mm_prefetch(reinterpret_cast<const char*>(at[i] + (o < col ? o : col - 1)), _MM_HINT_T0);
    };
    ahead(0, 4);
    alignas(32) int32_t sums[1024];
    for (int b = 0, i = 0; b < (nc >> 5); ++b) {
        if (i == end[b]) continue;
        const uint8_t* e = cs + static_cast<size_t>((c0 >> 5) + b) * H;
        for (int o = 0; o < H; o += 64) _mm_prefetch(reinterpret_cast<const char*>(e + o), _MM_HINT_T0);
        std::memset(sums, 0, static_cast<size_t>(H) * 4);
        while (i < end[b]) {
            const int left = end[b] - i, np = left > 2 ? 2 : 1, take = left < np * 2 ? left : np * 2;
            const uint8_t* c[4];
            int32_t vv[2];
            for (int j = 0; j < np * 2; ++j) c[j] = at[i + (j < take ? j : 0)];
            for (int j = 0; j < np; ++j) vv[j] = static_cast<int32_t>(static_cast<uint32_t>(val[i + 2 * j]) | (2 * j + 1 < take ? static_cast<uint32_t>(val[i + 2 * j + 1]) << 16 : 0u));
            ahead(i + 4, i + 4 + take);
            if (np == 2) cols_pairs<2>(c, vv, H, sums); else cols_pairs<1>(c, vv, H, sums);
            i += take;
        }
        for (int r = 0; r < H; r += 8) {  // scales are powers of two: exponent bits, halved because the weights are doubled
            const __m256i x = _mm256_cvtepu8_epi32(_mm_subs_epu8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(e + r)), _mm_set1_epi8(1)));
            const __m256 sc = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_slli_epi32(x, 23)), k);
            _mm256_storeu_ps(acc + r, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(sums + r))), sc, _mm256_loadu_ps(acc + r)));
        }
    }
#else
    (void)cp; (void)cs; (void)v; (void)c0; (void)nc; (void)H; (void)wt; (void)acc;
#endif
}

void nc_relu2_tanh_avx2_impl(float* y, int n, float clamp) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    relu2_tanh(y, n, clamp);
#else
    (void)y; (void)n; (void)clamp;
#endif
}

// ============================================================================
// Fast AVX2+FMA+F16C K-Quant CPU Activation Quantizer & Multi-Token Row Dots
// ============================================================================

void nc_quant_f32_to_q8_1_avx2_impl(const float* x, NcCpuActQ8_1* out, int K) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 5;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vmax127 = _mm256_set1_ps(127.0f);
    const __m256 vmin127 = _mm256_set1_ps(-127.0f);
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 5);
        __m256 v0 = _mm256_loadu_ps(xb + 0),  v1 = _mm256_loadu_ps(xb + 8);
        __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
        __m256 mx = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v0, absmask), _mm256_and_ps(v1, absmask)),
                                  _mm256_max_ps(_mm256_and_ps(v2, absmask), _mm256_and_ps(v3, absmask)));
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0x4E));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0xB1));
        const float amax = _mm_cvtss_f32(m128);
        if (amax < 1e-30f) {
            out[b].d = 0.0f;
            out[b].s = 0.0f;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[b].qs), _mm256_setzero_si256());
            continue;
        }
        const float d = amax / 127.0f;
        const __m256 vid = _mm256_set1_ps(127.0f / amax);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v0, vid))));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v1, vid))));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v2, vid))));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v3, vid))));
        int sum_q = hsum256_epi32_avx2(_mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
        // Pack 4 x 8 int32 -> 32 int8 in linear lane order
        __m128i p01 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        __m128i p23 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        __m128i p45 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
        __m128i p67 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 0),  _mm_packs_epi16(p01, p23));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 16), _mm_packs_epi16(p45, p67));
        out[b].d = d;
        out[b].s = d * (float)sum_q;
    }
#else
    (void)x; (void)out; (void)K;
#endif
}

void nc_q4k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    float acc[8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 144u;
        const float d = fp16_u16_to_f32_avx2(rd_u16_avx2(p));
        const float dmin = fp16_u16_to_f32_avx2(rd_u16_avx2(p + 2));
        const uint8_t* sc = p + 4;
        const uint8_t* qs = p + 16;

        __m256i wv[8];
        float ds[8], mn[8];
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0, m0, sc1, m1;
            k4_scale_min_avx2(2 * g,     sc, sc0, m0);
            k4_scale_min_avx2(2 * g + 1, sc, sc1, m1);
            ds[2 * g]     = d * (float)sc0; mn[2 * g]     = dmin * (float)m0;
            ds[2 * g + 1] = d * (float)sc1; mn[2 * g + 1] = dmin * (float)m1;
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * g));
            wv[2 * g]     = _mm256_and_si256(raw, m4);
            wv[2 * g + 1] = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
        }
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int j = 0; j < 8; ++j) {
                int dot = dot_u8s8_sum32_avx2(wv[j], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[j].qs)));
                s += (ds[j] * a[j].d) * (float)dot - mn[j] * a[j].s;
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q5k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m1 = _mm256_set1_epi8(0x01);
    float acc[8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 176u;
        const float d = fp16_u16_to_f32_avx2(rd_u16_avx2(p));
        const float dmin = fp16_u16_to_f32_avx2(rd_u16_avx2(p + 2));
        const uint8_t* sc = p + 4;
        const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16));
        const uint8_t* qs = p + 48;

        __m256i wv[8];
        float ds[8], mn[8];
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0, m0, sc1, m1v;
            k4_scale_min_avx2(2 * g,     sc, sc0, m0);
            k4_scale_min_avx2(2 * g + 1, sc, sc1, m1v);
            ds[2 * g]     = d * (float)sc0; mn[2 * g]     = dmin * (float)m0;
            ds[2 * g + 1] = d * (float)sc1; mn[2 * g + 1] = dmin * (float)m1v;
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * g));
            __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2 * g), m1), 4);
            __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2 * g + 1), m1), 4);
            wv[2 * g]     = _mm256_or_si256(_mm256_and_si256(raw, m4), h0);
            wv[2 * g + 1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m4), h1);
        }
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int j = 0; j < 8; ++j) {
                int dot = dot_u8s8_sum32_avx2(wv[j], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[j].qs)));
                s += (ds[j] * a[j].d) * (float)dot - mn[j] * a[j].s;
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q6k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m3 = _mm256_set1_epi8(0x03);
    const __m256i bias = _mm256_set1_epi8(32);
    float acc[8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 210u;
        const float d = fp16_u16_to_f32_avx2(rd_u16_avx2(p + 208));
        const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);

        __m256i qv[8], av[8];
        for (int n = 0; n < 2; ++n) {
            const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64 * n));
            const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64 * n + 32));
            const __m256i qh  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 128 + 32 * n));
            qv[4 * n + 0] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql0, m4),
                _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4)), bias);
            qv[4 * n + 1] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql1, m4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m3), 4)), bias);
            qv[4 * n + 2] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m3), 4)), bias);
            qv[4 * n + 3] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m3), 4)), bias);
        }
        for (int b = 0; b < 8; ++b) av[b] = _mm256_abs_epi8(qv[b]);

        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int b = 0; b < 8; ++b) {
                __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
                int lo16, hi16;
                dot_u8s8_halves_avx2(av[b], _mm256_sign_epi8(aq, qv[b]), lo16, hi16);
                s += (d * a[b].d) * (float)((int)sc[2 * b] * lo16 + (int)sc[2 * b + 1] * hi16);
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q3k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m3 = _mm256_set1_epi8(0x03);
    const __m256i m1 = _mm256_set1_epi8(0x01);
    const __m256i four = _mm256_set1_epi8(4);
    float acc[8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 110u;
        const __m256i hm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        const uint8_t* sc_raw = p + 96;
        const float d = fp16_u16_to_f32_avx2(rd_u16_avx2(p + 108));
        int sc[16];
        for (int t = 0; t < 16; ++t) {
            const int lo4 = (t < 8) ? (sc_raw[t] & 15) : (sc_raw[t - 8] >> 4);
            const int hi2 = (sc_raw[8 + (t & 3)] >> (2 * (t >> 2))) & 3;
            sc[t] = (lo4 | (hi2 << 4)) - 32;
        }
        __m256i qv[8], av[8];
        for (int n = 0; n < 2; ++n) {
            const __m256i qs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32 + 32 * n));
            for (int k = 0; k < 4; ++k) {
                __m256i lo2 = _mm256_and_si256(_mm256_srli_epi16(qs, 2 * k), m3);
                __m256i hb  = _mm256_and_si256(_mm256_srli_epi16(hm, 4 * n + k), m1);
                __m256i sub = _mm256_slli_epi16(_mm256_xor_si256(hb, m1), 2); // 0 if hb==1, 4 if hb==0
                qv[4 * n + k] = _mm256_sub_epi8(lo2, _mm256_and_si256(sub, four));
                av[4 * n + k] = _mm256_abs_epi8(qv[4 * n + k]);
            }
        }
        __m256i scv[8];
        for (int b = 0; b < 8; ++b) {
            // low 128-bit lane = first 16 weights (scale sc[2b]), high lane = next 16 (scale sc[2b+1])
            scv[b] = _mm256_set_m128i(_mm_set1_epi16((short)sc[2 * b + 1]), _mm_set1_epi16((short)sc[2 * b]));
        }
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int b = 0; b < 8; ++b) {
                __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
                const __m256i p16 = _mm256_maddubs_epi16(av[b], _mm256_sign_epi8(aq, qv[b]));
                const int dot = hsum256_epi32_avx2(_mm256_madd_epi16(p16, scv[b]));
                s += (d * a[b].d) * (float)dot;
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q8_0_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                     int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 5;
    float acc[8] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t)b * 34u;
        const float dw = fp16_u16_to_f32_avx2(rd_u16_avx2(p));
        const __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2));
        const __m256i aw = _mm256_abs_epi8(qw);
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1& a = act_ptrs[m][b];
            __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs));
            int dot = dot_u8s8_sum32_avx2(aw, _mm256_sign_epi8(aq, qw));
            acc[m] += (dw * a.d) * (float)dot;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_f32_to_bf16_avx2_impl(const float* src, uint16_t* dst, size_t n) noexcept {
    size_t i = 0;
    const __m256i v_abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i v_exp_mask = _mm256_set1_epi32(0x7F800000);
    const __m256i v_round    = _mm256_set1_epi32(0x7FFF);
    const __m256i v_one      = _mm256_set1_epi32(1);
    const __m256i v_qnan     = _mm256_set1_epi32(0x0040);
    for (; i + 8 <= n; i += 8) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i abs_v = _mm256_and_si256(v, v_abs_mask);
        const __m256i is_nan = _mm256_cmpgt_epi32(abs_v, v_exp_mask);
        const __m256i hi16 = _mm256_srli_epi32(v, 16);
        const __m256i lsb = _mm256_and_si256(hi16, v_one);
        const __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(v, v_round), lsb), 16);
        const __m256i nan_val = _mm256_or_si256(hi16, v_qnan);
        const __m256i res32 = _mm256_blendv_epi8(rounded, nan_val, is_nan);
        const __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(res32, res32), 0xD8);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm256_castsi256_si128(packed));
    }
    for (; i < n; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, src + i, 4);
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
            dst[i] = static_cast<uint16_t>((u >> 16) | 0x0040u);
        } else {
            u += 0x7FFFu + ((u >> 16) & 1u);
            dst[i] = static_cast<uint16_t>(u >> 16);
        }
    }
}

}  // namespace strata::nemochonk
