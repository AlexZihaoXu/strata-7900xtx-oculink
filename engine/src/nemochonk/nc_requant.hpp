// nc_requant.hpp - make Q6_K / Q5_K rows from Q8_0 rows while loading (always-used layers only).
// Default since round 55: all:6. STRATA_LAYER_BITS="all:8" keeps every Q8_0 layer, or a list per group, for example "gdpin:6,shared:5,out:8"; later entries win.
// Groups: gdpin (GDP input), gdpout (GDP output), shared (shared experts), dense, latent, attn (attention), out (output table).
// The search minimises the plain squared error of every block against the Q8_0 values, with the stored (rounded) scales.
#pragma once
#include "nc_gguf.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#if defined(__x86_64__) && defined(__clang__)
#define NC_RQ_FN __attribute__((target("avx2,fma,f16c")))
#else
#define NC_RQ_FN
#endif

namespace strata::nemochonk::nc_rq {

inline uint16_t f32_to_fp16_rn(float f) noexcept {  // round to nearest even, with subnormals, clamped to the largest finite value
    uint32_t u; std::memcpy(&u, &f, 4);
    const uint16_t s = (uint16_t)((u >> 16) & 0x8000u);
    const float a = std::fabs(f);
    if (!(a < 65504.0f)) return (uint16_t)(s | 0x7BFFu);
    if (a < 6.103515625e-05f) return (uint16_t)(s | (uint16_t)std::lrintf(a * 16777216.0f));  // steps of 2^-24
    std::memcpy(&u, &a, 4);
    const uint32_t m = u & 0x7FFFFFu, h = (((u >> 23) - 112u) << 10) | (m >> 13), rest = m & 0x1FFFu;
    return (uint16_t)(s | (h + ((rest > 0x1000u || (rest == 0x1000u && (h & 1u))) ? 1u : 0u)));
}

// error of 16 values at a fixed scale, values -32..31
NC_RQ_FN inline float q6_err(const float* x, float s) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(on) contract(fast)
#endif
    const float is = s != 0.0f ? 1.0f / s : 0.0f;
    float e = 0;
    for (int i = 0; i < 16; ++i) {
        const float l = std::min(31.0f, std::max(-32.0f, __builtin_rintf(x[i] * is))), r = x[i] - s * l;
        e += r * r;
    }
    return e;
}

NC_RQ_FN inline float q6_scale(const float* x) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(on) contract(fast)
#endif
    float m = 0;
    for (int i = 0; i < 16; ++i) if (std::fabs(x[i]) > std::fabs(m)) m = x[i];
    if (std::fabs(m) < 1e-20f) return 0.0f;
    float best = -1, bs = 0;
    for (int c = 0; c < 32; ++c) {
        const float is = -(26.0f + 0.25f * (float)c) / m;
        float lx = 0, ll = 0;
        for (int i = 0; i < 16; ++i) {
            const float l = std::min(31.0f, std::max(-32.0f, __builtin_rintf(x[i] * is)));
            lx += l * x[i]; ll += l * l;
        }
        if (ll > 0 && lx * lx > best * ll) { best = lx * lx / ll; bs = lx / ll; }
    }
    return bs;
}

NC_RQ_FN inline void pack_q6_k_block(const float* x, uint8_t* out) noexcept {
    float sc[16], ms = 0;
    for (int b = 0; b < 16; ++b) { sc[b] = q6_scale(x + 16 * b); if (std::fabs(sc[b]) > std::fabs(ms)) ms = sc[b]; }
    std::memset(out, 0, 210);
    uint8_t L[256];
    std::memset(L, 32, 256);
    const uint16_t dh = f32_to_fp16_rn(ms / -128.0f);
    const float d = nc_dq::fp16_to_f32(dh);
    if (d != 0.0f) for (int b = 0; b < 16; ++b) {
        const int q0 = (int)std::lrintf(sc[b] / d);
        float be = INFINITY; int bq = 0;
        for (int q = q0 - 2; q <= q0 + 2; ++q) {
            if (q < -128 || q > 127) continue;
            const float e = q6_err(x + 16 * b, d * (float)q);
            if (e < be) { be = e; bq = q; }
        }
        out[192 + b] = (uint8_t)(int8_t)bq;
        const float s = d * (float)bq;
        if (bq) for (int i = 0; i < 16; ++i) L[16 * b + i] = (uint8_t)(32 + (int)std::min(31.0f, std::max(-32.0f, std::nearbyint(x[16 * b + i] / s))));
    }
    std::memcpy(out + 208, &dh, 2);
    for (int h = 0; h < 2; ++h) for (int l = 0; l < 32; ++l) {
        const uint8_t* q = L + 128 * h + l;
        const uint8_t a = q[0], b = q[32], c = q[64], e = q[96];
        out[64 * h + l]       = (uint8_t)((a & 15) | ((c & 15) << 4));
        out[64 * h + l + 32]  = (uint8_t)((b & 15) | ((e & 15) << 4));
        out[128 + 32 * h + l] = (uint8_t)((a >> 4) | ((b >> 4) << 2) | ((c >> 4) << 4) | ((e >> 4) << 6));
    }
}

// error of 32 values at a fixed scale and offset (weight = s*l - m, l 0..31)
NC_RQ_FN inline float q5_err(const float* x, float s, float m) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(on) contract(fast)
#endif
    const float is = s > 0.0f ? 1.0f / s : 0.0f;
    float e = 0;
    for (int i = 0; i < 32; ++i) {
        const float l = std::min(31.0f, std::max(0.0f, __builtin_rintf((x[i] + m) * is))), r = x[i] - (s * l - m);
        e += r * r;
    }
    return e;
}

NC_RQ_FN inline void q5_scale(const float* x, float& s_out, float& m_out) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(on) contract(fast)
#endif
    float lo = 0, hi = 0, sx = 0;
    for (int i = 0; i < 32; ++i) { lo = std::min(lo, x[i]); hi = std::max(hi, x[i]); sx += x[i]; }
    s_out = 0; m_out = 0;
    if (hi - lo < 1e-20f) return;
    float be = INFINITY;
    for (int c = 0; c < 28; ++c) {
        const float is = (25.0f + 0.25f * (float)c) / (hi - lo);
        // the window may cut off the low end, the high end or both: three positions
        for (int p = 0; p < 3; ++p) {
            const float cut = std::max(0.0f, (hi - lo) - 31.0f / is), base = lo + 0.5f * (float)p * cut;
            float l1 = 0, l2 = 0, lx = 0;
            for (int i = 0; i < 32; ++i) {
                const float l = std::min(31.0f, std::max(0.0f, __builtin_rintf((x[i] - base) * is)));
                l1 += l; l2 += l * l; lx += l * x[i];
            }
            const float det = 32.0f * l2 - l1 * l1;
            if (!(det > 0)) continue;
            float s = (32.0f * lx - l1 * sx) / det, m = -(l2 * sx - l1 * lx) / det;
            if (m < 0) { m = 0; s = l2 > 0 ? lx / l2 : 0; }
            if (!(s > 0)) continue;
            const float e = q5_err(x, s, m);
            if (e < be) { be = e; s_out = s; m_out = m; }
            if (cut == 0.0f) break;
        }
    }
}

NC_RQ_FN inline void pack_q5_k_block(const float* x, uint8_t* out) noexcept {
    float s[8], m[8], ms = 0, mm = 0;
    for (int j = 0; j < 8; ++j) { q5_scale(x + 32 * j, s[j], m[j]); ms = std::max(ms, s[j]); mm = std::max(mm, m[j]); }
    std::memset(out, 0, 176);
    const uint16_t dh = f32_to_fp16_rn(ms / 63.0f), mh = f32_to_fp16_rn(mm / 63.0f);
    const float d = nc_dq::fp16_to_f32(dh), dm = nc_dq::fp16_to_f32(mh);
    std::memcpy(out, &dh, 2); std::memcpy(out + 2, &mh, 2);
    if (d == 0.0f) return;
    uint8_t* sc = out + 4; uint8_t* qh = out + 16; uint8_t* qs = out + 48;
    for (int j = 0; j < 8; ++j) {
        const int s0 = (int)std::lrintf(s[j] / d), m0 = dm > 0 ? (int)std::lrintf(m[j] / dm) : 0;
        float be = INFINITY; int bs = 0, bm = 0;
        for (int a = std::max(0, s0 - 2); a <= std::min(63, s0 + 2); ++a) for (int b = std::max(0, m0 - 2); b <= std::min(63, m0 + 2); ++b) {
            const float e = q5_err(x + 32 * j, d * (float)a, dm * (float)b);
            if (e < be) { be = e; bs = a; bm = b; }
        }
        if (j < 4) { sc[j] |= (uint8_t)bs; sc[j + 4] |= (uint8_t)bm; }
        else {
            sc[j + 4] = (uint8_t)((bs & 15) | ((bm & 15) << 4));
            sc[j - 4] |= (uint8_t)((bs >> 4) << 6);
            sc[j] |= (uint8_t)((bm >> 4) << 6);
        }
        const float fs = d * (float)bs, fm = dm * (float)bm;
        for (int i = 0; i < 32; ++i) {
            const int l = bs ? (int)std::min(31.0f, std::max(0.0f, std::nearbyint((x[32 * j + i] + fm) / fs))) : 0;
            qs[32 * (j >> 1) + i] |= (uint8_t)((l & 15) << (4 * (j & 1)));
            qh[i] |= (uint8_t)((l >> 4) << j);
        }
    }
}

enum Group { GDP_IN, GDP_OUT, SHARED, DENSE, LATENT, ATTN, OUT, N_GROUPS };
inline const char* group_name(int g) noexcept {
    static const char* n[N_GROUPS] = {"gdpin", "gdpout", "shared", "dense", "latent", "attn", "out"};
    return n[g];
}

struct Plan {
    int bits[N_GROUPS] = {8, 8, 8, 8, 8, 8, 8};
    bool on = false;
    double err2[N_GROUPS] = {}, sum2[N_GROUPS] = {};
    uint64_t from[N_GROUPS] = {}, to[N_GROUPS] = {};

    bool parse(const char* s, std::string& err) {
        if (!s || !*s) s = "all:6";  // default since round 55; "all:8" keeps the Q8_0 layers as they are
        std::string t(s);
        for (size_t p = 0; p < t.size();) {
            size_t e = t.find(',', p); if (e == std::string::npos) e = t.size();
            const std::string it = t.substr(p, e - p); p = e + 1;
            const size_t c = it.find(':');
            const std::string k = it.substr(0, c), v = c == std::string::npos ? "" : it.substr(c + 1);
            if (v != "5" && v != "6" && v != "8") { err = "STRATA_LAYER_BITS: '" + it + "' needs :5, :6 or :8"; return false; }
            bool hit = false;
            for (int g = 0; g < N_GROUPS; ++g) if (k == "all" || k == group_name(g)) { bits[g] = v[0] - '0'; hit = true; }
            if (!hit) { err = "STRATA_LAYER_BITS: unknown group '" + k + "'"; return false; }
        }
        for (int b : bits) on |= b != 8;
        return true;
    }

    // Convert whole Q8_0 rows in place. Every block is unpacked again with the reference unpacker and compared.
    bool convert(Group g, std::vector<uint8_t>& buf, int64_t rows, int K, NcQuantType& qt, const std::string& name, std::string& err) {
        if (bits[g] == 8 || qt != NcQuantType::Q8_0 || K % 256 != 0) return true;
        const NcQuantType nt = bits[g] == 6 ? NcQuantType::Q6_K : NcQuantType::Q5_K;
        const size_t rb0 = nc_qtype_row_bytes(qt, K), rb1 = nc_qtype_row_bytes(nt, K), bb = rb1 / (size_t)(K / 256);
        std::vector<uint8_t> out((size_t)rows * rb1);
        const int nt_cpu = (int)std::min<int64_t>(rows, std::max(1u, std::thread::hardware_concurrency()));
        std::vector<double> e2((size_t)nt_cpu, 0), s2((size_t)nt_cpu, 0);
        std::vector<std::thread> th;
        for (int t = 0; t < nt_cpu; ++t) th.emplace_back([&, t] {
            std::vector<float> x((size_t)K);
            float y[256];
            for (int64_t r = rows * t / nt_cpu; r < rows * (t + 1) / nt_cpu; ++r) {
                const uint8_t* src = buf.data() + (size_t)r * rb0;
                for (int b = 0; b < K / 32; ++b) nc_dq::dequant_q8_0_block(src + 34 * b, x.data() + 32 * b);
                for (int b = 0; b < K / 256; ++b) {
                    uint8_t* o = out.data() + (size_t)r * rb1 + (size_t)b * bb;
                    const float* xb = x.data() + 256 * b;
                    if (nt == NcQuantType::Q6_K) { pack_q6_k_block(xb, o); nc_dq::dequant_q6_k_block(o, y); }
                    else { pack_q5_k_block(xb, o); nc_dq::dequant_q5_k_block(o, y); }
                    double e = 0, s = 0;
                    for (int i = 0; i < 256; ++i) { const double dl = (double)y[i] - xb[i]; e += dl * dl; s += (double)xb[i] * xb[i]; }
                    e2[(size_t)t] += e; s2[(size_t)t] += s;
                }
            }
        });
        for (auto& t : th) t.join();
        double e = 0, s = 0;
        for (int t = 0; t < nt_cpu; ++t) { e += e2[(size_t)t]; s += s2[(size_t)t]; }
        if (!(e <= 0.01 * s)) {  // 10% of the size of the weights: far beyond both formats
            err = "converting " + name + " to " + std::string(nc_qtype_name(nt)) + " changed it by " + std::to_string(100.0 * std::sqrt(e / std::max(s, 1e-30))) + "%";
            return false;
        }
        err2[g] += e; sum2[g] += s; from[g] += buf.size(); to[g] += out.size();
        buf.swap(out);
        qt = nt;
        return true;
    }

    void report() const {
        uint64_t f = 0, t = 0;
        for (int g = 0; g < N_GROUPS; ++g) if (from[g]) {
            std::fprintf(stderr, "[nc] layer bits: %-6s %d-bit, %.0f -> %.0f MiB, error %.3f%% of the 8-bit weights\n", group_name(g), bits[g],
                         from[g] / 1048576.0, to[g] / 1048576.0, 100.0 * std::sqrt(err2[g] / std::max(sum2[g], 1e-30)));
            f += from[g]; t += to[g];
        }
        if (f) std::fprintf(stderr, "[nc] layer bits: %.0f MiB of always-used layers freed\n", (f - t) / 1048576.0);
    }
};

}  // namespace strata::nemochonk::nc_rq
