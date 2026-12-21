// engine/src/nemochonk/nc_mmproj.hpp - Native Pixtral vision encoder (mmproj tensors in a GGUF file) for NemoChonk.
//
// An image is encoded on the GPU: each weight (about 3.2 GiB of BF16 in all) is copied in just before it is used, through
// a ring of three buffers, so the projector holds no VRAM between images and the experts keep it. By default the weights
// are read from the GGUF file for each image, through the page cache (RAM the kernel can take back) and four small pinned
// staging buffers. STRATA_MMPROJ_HOST=pinned keeps all of them in pinned host memory instead (3.2 GiB that cannot be
// given back; faster when the file is not cached). The scratch for one image (activations, attention tiles, the weight ring) is borrowed from the engine's prompt
// buffers when they are idle (NcEngine::encode_image), or allocated for the call.
//
// In the prompt, an image is a run of image tokens: one per merged 28x28 patch, an [IMG_BREAK] row after each patch row
// but the last, then the real [IMG_END] token. Image tokens have ids from NC_IMG_TOKEN_BASE up, derived from a hash of
// the image file's bytes (and of the projector), so prefix reuse and checkpoints tell different images apart.
#pragma once

#include "nc_gguf.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct NcMmprojConfig {
    std::string projector_type = "pixtral";
    int projection_dim = 3072;
    int image_size = 1540;
    int patch_size = 14;
    int hidden_size = 2048;
    int ffn_size = 6144;
    int block_count = 30;
    int head_count = 16;
    int spatial_merge_size = 2;
    float norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    bool use_silu = true;
    float image_mean[3] = {0.48145467f, 0.45782751f, 0.40821072f};
    float image_std[3]  = {0.26862955f, 0.26130259f, 0.27577710f};
};

inline bool parse_mmproj_config(const NcGgufDir& gguf, NcMmprojConfig& cfg, std::string& err) {
    auto get_i = [&](const char* k, int def) -> int {
        const auto* v = gguf.get_meta(k);
        return v ? (int)v->as_i64(def) : def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        const auto* v = gguf.get_meta(k);
        return v ? (float)v->as_f64(def) : def;
    };
    const auto* arch = gguf.get_meta("general.architecture");
    if (!arch || arch->str != "clip") {
        err = "mmproj GGUF missing general.architecture='clip'";
        return false;
    }
    if (const auto* pt = gguf.get_meta("clip.projector_type")) {
        if (!pt->str.empty()) cfg.projector_type = pt->str;
    }
    cfg.projection_dim     = get_i("clip.vision.projection_dim", 3072);
    cfg.image_size         = get_i("clip.vision.preproc_image_size", get_i("clip.vision.image_size", 1540));
    cfg.patch_size         = get_i("clip.vision.patch_size", 14);
    cfg.hidden_size        = get_i("clip.vision.embedding_length", 2048);
    cfg.ffn_size           = get_i("clip.vision.feed_forward_length", 6144);
    cfg.block_count        = get_i("clip.vision.block_count", 30);
    cfg.head_count         = get_i("clip.vision.attention.head_count", 16);
    cfg.spatial_merge_size = get_i("clip.vision.spatial_merge_size", 2);
    cfg.norm_eps           = get_f("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    cfg.rope_freq_base     = get_f("clip.rope.freq_base", 10000.0f);
    cfg.use_silu           = get_i("clip.use_silu", 1) != 0;

    if (const auto* m = gguf.get_meta("clip.vision.image_mean")) {
        if (m->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_mean[c] = (float)m->arr_f64[(size_t)c];
        }
    }
    if (const auto* s = gguf.get_meta("clip.vision.image_std")) {
        if (s->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_std[c] = (float)s->arr_f64[(size_t)c];
        }
    }
    if (cfg.hidden_size <= 0 || cfg.head_count <= 0 || cfg.hidden_size % cfg.head_count != 0 ||
        (cfg.hidden_size / cfg.head_count) % 4 != 0 || cfg.patch_size <= 0 || cfg.spatial_merge_size != 2 || cfg.image_size <= 0) {
        err = "invalid or unsupported mmproj geometry (hidden/heads/patch/merge)";
        return false;
    }
    if (!gguf.has("v.patch_embd.weight") || !gguf.has("mm.patch_merger.weight")) {
        err = "mmproj GGUF missing Pixtral vision/merger tensors";
        return false;
    }
    return true;
}

// ---- image tokens in the prompt

// Ids from here up stand for image rows. They never collide with text (the vocabulary has 262,144 ids) and they are
// positive, so the KV tracker, the checkpoint ring and the disk checkpoints treat them like text tokens.
constexpr int NC_IMG_TOKEN_BASE = 1 << 30;
inline bool nc_is_image_token(int id) { return id >= NC_IMG_TOKEN_BASE; }

// Size of an image after preparation. The longest edge is scaled down to at most image_size (never up), each side is
// rounded and aligned up to patch*merge (28 px). rows x cols merged patches; tokens = rows*cols + (rows-1) breaks;
// the prompt holds tokens + 1 ([IMG_END]).
struct NcImageGeom {
    int src_w = 0, src_h = 0, dst_w = 0, dst_h = 0, rows = 0, cols = 0, tokens = 0;
};
inline NcImageGeom nc_image_geom(const NcMmprojConfig& c, int w, int h) {
    NcImageGeom g;
    g.src_w = w; g.src_h = h;
    if (w <= 0 || h <= 0) return g;
    const int unit = c.patch_size * c.spatial_merge_size;
    const double ratio = std::max(1.0, (double)std::max(w, h) / (double)c.image_size);
    auto align_up = [&](int n) {
        int v = std::max(1, (int)std::nearbyint((double)n / ratio));
        return (v + unit - 1) / unit * unit;
    };
    g.dst_w = align_up(w);
    g.dst_h = align_up(h);
    g.cols = g.dst_w / unit;
    g.rows = g.dst_h / unit;
    g.tokens = g.rows * g.cols + std::max(0, g.rows - 1);
    return g;
}

// The ids of one image's rows: each mixes the image's identity with the row index, so a prefix that ends inside an image
// still names the whole image. 30 bits per row.
inline uint64_t nc_mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
inline void nc_image_token_ids(uint64_t image_id, int n, int* out) {
    for (int k = 0; k < n; ++k) out[k] = NC_IMG_TOKEN_BASE + (int)(nc_mix64(image_id ^ nc_mix64((uint64_t)k + 1)) & 0x3FFFFFFFull);
}

// "data:image/<type>;base64,<data>" -> the file's bytes. Strict: only the standard alphabet, '=' padding at the end only.
inline bool nc_decode_data_url(const std::string& url, std::vector<uint8_t>& out, std::string& err) {
    out.clear();
    // the scheme, media type and ";base64" are case-insensitive (RFC 2397)
    auto lower = [](std::string t) { for (auto& ch : t) ch = (char)std::tolower((unsigned char)ch); return t; };
    if (url.size() < 5 || lower(url.substr(0, 5)) != "data:") {
        err = "image_url must be a data URL (data:image/...;base64,...); remote URLs are not fetched";
        return false;
    }
    const size_t comma = url.find(',');
    if (comma == std::string::npos) { err = "invalid image data URL: no comma"; return false; }
    const std::string head = lower(url.substr(5, comma - 5));
    if (head.rfind("image/", 0) != 0) { err = "invalid image data URL: the media type must be image/..."; return false; }
    if (head.size() < 7 || head.compare(head.size() - 7, 7, ";base64") != 0) { err = "invalid image data URL: not base64"; return false; }
    static const int8_t* T = [] {
        static int8_t t[256];
        std::memset(t, -1, sizeof t);
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) t[(uint8_t)a[i]] = (int8_t)i;
        return t;
    }();
    const char* s = url.data() + comma + 1;
    size_t n = url.size() - comma - 1;
    size_t pad = 0;
    while (n > 0 && s[n - 1] == '=' && pad < 2) { --n; ++pad; }
    if (n == 0 || (n + pad) % 4 != 0 && pad != 0) { err = "invalid image data URL: bad base64 length"; return false; }
    if (n % 4 == 1) { err = "invalid image data URL: bad base64 length"; return false; }
    out.reserve(n * 3 / 4);
    uint32_t val = 0;
    int bits = 0;
    for (size_t i = 0; i < n; ++i) {
        const int8_t d = T[(uint8_t)s[i]];
        if (d < 0) { err = "invalid image data URL: character outside the base64 alphabet"; out.clear(); return false; }
        val = (val << 6) | (uint32_t)d;
        bits += 6;
        if (bits >= 8) { bits -= 8; out.push_back((uint8_t)(val >> bits)); }
    }
    return true;
}

// EXIF orientation (1-8) of a JPEG file, 1 when absent or not a JPEG. Phones store photos as the sensor saw them and
// put the turn in this tag; browsers apply it, stb_image does not.
inline int nc_jpeg_exif_orientation(const uint8_t* p, size_t n) {
    if (n < 4 || p[0] != 0xFF || p[1] != 0xD8) return 1;
    size_t i = 2;
    while (i + 4 <= n) {
        if (p[i] != 0xFF) return 1;
        const uint8_t mk = p[i + 1];
        if (mk == 0xFF) { ++i; continue; }
        if (mk == 0xD8 || (mk >= 0xD0 && mk <= 0xD7) || mk == 0x01) { i += 2; continue; }
        if (mk == 0xDA || mk == 0xD9) return 1;   // image data starts: no tag found
        const size_t len = ((size_t)p[i + 2] << 8) | p[i + 3];
        if (len < 2 || i + 2 + len > n) return 1;
        const uint8_t* a = p + i + 4;
        const size_t an = len - 2;
        if (mk == 0xE1 && an >= 14 && std::memcmp(a, "Exif\0\0", 6) == 0) {
            const uint8_t* t = a + 6;
            const size_t tn = an - 6;
            const bool le = t[0] == 'I' && t[1] == 'I';
            if (!le && !(t[0] == 'M' && t[1] == 'M')) return 1;
            auto u16 = [&](size_t o) -> uint32_t { return le ? (uint32_t)(t[o] | (t[o + 1] << 8)) : (uint32_t)((t[o] << 8) | t[o + 1]); };
            auto u32 = [&](size_t o) -> uint32_t { return le ? (u16(o) | (u16(o + 2) << 16)) : ((u16(o) << 16) | u16(o + 2)); };
            if (u16(2) != 42) return 1;
            const size_t ifd = u32(4);
            if (ifd + 2 > tn) return 1;
            const uint32_t cnt = u16(ifd);
            for (uint32_t e = 0; e < cnt; ++e) {
                const size_t o = ifd + 2 + (size_t)e * 12;
                if (o + 12 > tn) return 1;
                if (u16(o) == 0x0112) {
                    const uint32_t v = u16(o + 8);
                    return v >= 1 && v <= 8 ? (int)v : 1;
                }
            }
            return 1;
        }
        i += 2 + len;
    }
    return 1;
}

// Turns 8-bit RGB (w x h) upright for EXIF orientation 2-8; out gets the new pixels (h x w for 5-8).
inline void nc_apply_orientation(const uint8_t* src, int w, int h, int orient, std::vector<uint8_t>& out) {
    const bool swap = orient >= 5;
    const int ow = swap ? h : w, oh = swap ? w : h;
    out.resize((size_t)ow * oh * 3);
    for (int y = 0; y < oh; ++y)
        for (int x = 0; x < ow; ++x) {
            int sx = x, sy = y;
            switch (orient) {
                case 2: sx = w - 1 - x; break;
                case 3: sx = w - 1 - x; sy = h - 1 - y; break;
                case 4: sy = h - 1 - y; break;
                case 5: sx = y; sy = x; break;
                case 6: sx = y; sy = h - 1 - x; break;
                case 7: sx = w - 1 - y; sy = h - 1 - x; break;
                case 8: sx = w - 1 - y; sy = x; break;
                default: break;
            }
            std::memcpy(&out[((size_t)y * ow + x) * 3], &src[((size_t)sy * w + sx) * 3], 3);
        }
}

// One image of a request: its file bytes, identity and size; the pixels only when it must be read.
struct NcImage {
    std::vector<uint8_t> file;   // the image file's bytes
    uint64_t id = 0;             // hash of file (seeded with the projector's identity)
    int orient = 1;              // EXIF orientation, applied before preparation
    NcImageGeom geom;            // upright size
    std::vector<float> chw;      // prepared pixels [3][dst_h][dst_w], normalised (prepare())
    double prep_ms = 0.0;        // decode and resize time
};

// Bicubic resize (a = -0.75, half-pixel centres, no clipping) of 8-bit RGB to geom's size, normalised, channels first.
void nc_mmproj_prepare_rgb(const NcMmprojConfig& c, const uint8_t* rgb, const NcImageGeom& g, std::vector<float>& chw, int threads);

class NcMmprojEncoder {
public:
    NcMmprojEncoder();
    ~NcMmprojEncoder();
    NcMmprojEncoder(const NcMmprojEncoder&) = delete;
    NcMmprojEncoder& operator=(const NcMmprojEncoder&) = delete;

    // Opens the file and reads the small tensors; with STRATA_MMPROJ_HOST=pinned also every streamed weight into pinned
    // host memory (BF16). The patch embedding stays F32 on the heap.
    bool load(const std::string& path, int cuda_dev, std::string& err);
    void unload();
    bool is_loaded() const;
    const NcMmprojConfig& config() const;
    uint64_t identity() const;          // the projector's fingerprint, seeds image ids
    size_t host_bytes() const;          // pinned host memory held

    // File bytes -> id and size (reads the header only). Refuses formats the decoder does not know and images over
    // STRATA_IMG_MAX_MP megapixels (decoded size; default 100).
    bool inspect(NcImage& img, std::string& err) const;
    // Decodes the pixels and prepares them (img.chw). CPU only; call it outside the engine's turn.
    bool prepare(NcImage& img, std::string& err) const;
    // File mode: reads the weights' pages that are not in the page cache yet (4 threads, CPU only). Call it outside the
    // engine's turn, so that encode() finds the file cached and the other conversation waits only for the GPU work.
    // Nothing to do in pinned mode.
    bool prefetch(double& ms, size_t& read_bytes, std::string& err) const;
    // GPU scratch for one image of this size, in bytes.
    size_t scratch_bytes(const NcImageGeom& g) const;
    // Encodes a prepared image: out = geom.tokens rows of projection_dim BF16 ([IMG_BREAK] rows included, [IMG_END]
    // not). Runs on `stream` of the encoder's device. scratch (optional): borrowed device memory; what does not fit is
    // allocated for the call. Returns when out is filled.
    bool encode(const NcImage& img, std::vector<uint16_t>& out, void* scratch, size_t scratch_size, cudaStream_t stream,
                std::string& err) const;

    // Old interfaces (--image, the --serve protocol): file or data URL in, rows out.
    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const;
    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const;

    struct Times { double gpu_ms = 0; size_t borrowed = 0, allocated = 0; };
    Times last() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

} // namespace strata::nemochonk
