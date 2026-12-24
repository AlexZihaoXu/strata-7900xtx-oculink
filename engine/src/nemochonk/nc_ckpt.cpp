// engine/src/nemochonk/nc_ckpt.cpp - on-disk conversation checkpoints (see nc_ckpt.hpp).
#include "nc_ckpt.hpp"

#include "strata/core/conversation_file.hpp"   // SessionHasher, session_hash64, SessionIdentityBuilder

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <thread>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <set>

#ifdef _WIN32
#error "nc_ckpt: POSIX only for now"
#endif
#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <unistd.h>

static_assert(std::endian::native == std::endian::little, "checkpoint files are little-endian only");
static_assert(sizeof(off_t) >= 8, "checkpoint files need 64-bit file offsets");

namespace strata::nemochonk::ckpt {
using core::SessionHasher;
using core::session_hash64;

namespace {
constexpr char kMagic[8] = {'N', 'C', 'C', 'K', 'P', 'T', '\0', '\x01'};
constexpr char kEnd[8] = {'N', 'C', 'C', 'K', 'E', 'N', 'D', '\x01'};
constexpr uint64_t kMaxMetaBytes = 64ull << 20;     // 16M token ids
constexpr uint64_t kMaxPayloadBytes = 1ull << 40;
constexpr uint64_t kSeedHeader = 0, kSeedMeta = 1, kSeedTable = 3, kSeedBlock = 0x426c6f636b000000ull;  // "Block"

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

Error errno_kind(int e) {
    switch (e) {
        case ENOSPC:
#ifdef EDQUOT
        case EDQUOT:
#endif
        case EFBIG: return Error::storage;
        case ENOMEM: return Error::memory;
        default: return Error::io;
    }
}
void set_err(Error* out, Error e) { if (out) *out = e; }

struct Layout {
    uint64_t meta_off = kHeaderBytes, payload_off = 0, table_off = 0, n_blocks = 0, file_bytes = 0;
};
Layout layout_for(uint64_t meta_bytes, uint64_t payload_bytes) {
    Layout l;
    l.payload_off = align_up(kHeaderBytes + meta_bytes + 8, kAlign);
    l.table_off = align_up(l.payload_off + payload_bytes, 8);
    l.n_blocks = (payload_bytes + kBlockBytes - 1) / kBlockBytes;
    l.file_bytes = l.table_off + l.n_blocks * 8 + kTrailerBytes;
    return l;
}

// header: magic[8] version:u32 kind:u32 identity:u64 meta_bytes:u64 payload_bytes:u64 block:u32 header_bytes:u32
//         reserved:u64 header_hash:u64 (session_hash64 of bytes 0..55)
void header_bytes(uint8_t* h, FileKind kind, uint64_t identity, uint64_t meta_bytes, uint64_t payload_bytes) {
    std::memset(h, 0, kHeaderBytes);
    std::memcpy(h, kMagic, 8);
    const uint32_t version = kFormatVersion, k = (uint32_t)kind, block = kBlockBytes, hb = (uint32_t)kHeaderBytes;
    std::memcpy(h + 8, &version, 4);
    std::memcpy(h + 12, &k, 4);
    std::memcpy(h + 16, &identity, 8);
    std::memcpy(h + 24, &meta_bytes, 8);
    std::memcpy(h + 32, &payload_bytes, 8);
    std::memcpy(h + 40, &block, 4);
    std::memcpy(h + 44, &hb, 4);
    const uint64_t hh = session_hash64(h, 56, kSeedHeader);
    std::memcpy(h + 56, &hh, 8);
}
uint64_t block_hash(const void* p, size_t n, uint64_t index) { return session_hash64(p, n, kSeedBlock + index); }

uint64_t random64() {
    std::random_device rd;
    uint64_t r = (uint64_t(rd()) << 32) ^ rd();
    r ^= (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() * 0x9E3779B185EBCA87ull;
    r ^= (uint64_t)::getpid() * 0xC2B2AE3D27D4EB4Full;
    return r;
}

struct AlignedFree { void operator()(uint8_t* p) const { std::free(p); } };
using Aligned = std::unique_ptr<uint8_t, AlignedFree>;
Aligned aligned_block() { return Aligned(static_cast<uint8_t*>(std::aligned_alloc(kAlign, kBlockBytes))); }

bool buffered_forced() {
    const char* e = std::getenv("STRATA_CKPT_BUFFERED");
    return e && e[0] == '1';
}

// Write side of one temp file: 4 MiB aligned buffer, O_DIRECT when the filesystem takes it.
class Sink {
public:
    Sink(int fd, bool want_direct) : fd_(fd), buf_(aligned_block()) {
        if (want_direct && O_DIRECT != 0) {
            const int fl = ::fcntl(fd_, F_GETFL);
            direct_ = fl >= 0 && ::fcntl(fd_, F_SETFL, fl | O_DIRECT) == 0;
        }
    }
    bool ok() const { return buf_ != nullptr; }
    bool write(const void* p, size_t n) {
        const uint8_t* s = static_cast<const uint8_t*>(p);
        while (n) {
            const size_t c = std::min(n, (size_t)kBlockBytes - used_);
            std::memcpy(buf_.get() + used_, s, c);
            used_ += c; total_ += c; s += c; n -= c;
            if (used_ == kBlockBytes && !drain(used_)) return false;
        }
        return true;
    }
    bool zeros(size_t n) {
        static const uint8_t z[4096] = {};
        while (n) { const size_t c = std::min(n, sizeof z); if (!write(z, c)) return false; n -= c; }
        return true;
    }
    // last block padded for direct I/O, then the file cut to its exact size
    bool finish() {
        const size_t padded = direct_ ? (size_t)align_up(used_, kAlign) : used_;
        std::memset(buf_.get() + used_, 0, padded - used_);
        if (padded && !drain(padded)) return false;
        if (padded != used_ && ::ftruncate(fd_, (off_t)total_) != 0) { err_ = errno; return false; }
        return true;
    }
    int fault = 0;                        // tests: errno injected at the first drain
    int error() const { return err_; }
    uint64_t total() const { return total_; }
private:
    bool drain(size_t n) {
        if (fault) { err_ = fault; return false; }
        const uint8_t* p = buf_.get();
        size_t left = n;
        while (left) {
            const ssize_t w = ::write(fd_, p, left);
            if (w < 0 && errno == EINTR) continue;
            if (w < 0 && errno == EINVAL && direct_) {     // filesystem took O_DIRECT at open but refuses it now
                const int fl = ::fcntl(fd_, F_GETFL);
                if (fl >= 0 && ::fcntl(fd_, F_SETFL, fl & ~O_DIRECT) == 0) { direct_ = false; continue; }
            }
            if (w <= 0) { err_ = w < 0 ? errno : EIO; return false; }
            p += w; left -= (size_t)w;
        }
        used_ = 0;
        return true;
    }
    int fd_;
    Aligned buf_;
    bool direct_ = false;
    size_t used_ = 0;
    uint64_t total_ = 0;
    int err_ = 0;
};

bool name_ok(const std::string& n) {
    if (n.empty() || n.size() > 200 || n[0] == '.') return false;
    for (char c : n) if (c == '/' || c == '\0') return false;
    return true;
}

void put_u32(std::vector<uint8_t>& b, uint32_t v) { const size_t o = b.size(); b.resize(o + 4); std::memcpy(b.data() + o, &v, 4); }
void put_u64(std::vector<uint8_t>& b, uint64_t v) { const size_t o = b.size(); b.resize(o + 8); std::memcpy(b.data() + o, &v, 8); }
void put_id(std::vector<uint8_t>& b, const Id128& id) { put_u64(b, id.lo); put_u64(b, id.hi); }

struct Cursor {
    const std::vector<uint8_t>& b;
    size_t at = 0;
    bool ok = true;
    bool take(void* p, size_t n) {
        if (!ok || n > b.size() - at) { ok = false; return false; }
        std::memcpy(p, b.data() + at, n);
        at += n;
        return true;
    }
    uint32_t u32() { uint32_t v = 0; take(&v, 4); return v; }
    uint64_t u64() { uint64_t v = 0; take(&v, 8); return v; }
    int64_t i64() { int64_t v = 0; take(&v, 8); return v; }
    Id128 id() { Id128 v; v.lo = u64(); v.hi = u64(); return v; }
};
constexpr uint32_t kNodeMetaTag = 0x45444f4e;   // "NODE"
constexpr uint32_t kStateMetaTag = 0x54415453;  // "STAT"
}  // namespace

const char* error_name(Error e) {
    switch (e) {
        case Error::none: return "none";
        case Error::invalid: return "invalid";
        case Error::storage: return "storage";
        case Error::memory: return "memory";
        default: return "io";
    }
}

// ---- ids and hashes

std::string Id128::hex() const {
    char s[33];
    std::snprintf(s, sizeof s, "%016llx%016llx", (unsigned long long)hi, (unsigned long long)lo);
    return s;
}
bool Id128::parse(const std::string& s, Id128& out) {
    if (s.size() != 32) return false;
    uint64_t v[2] = {0, 0};
    for (size_t i = 0; i < 32; ++i) {
        const char c = s[i];
        int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
        if (d < 0) return false;
        v[i / 16] = (v[i / 16] << 4) | (uint64_t)d;
    }
    out.hi = v[0];
    out.lo = v[1];
    return true;
}

struct PrefixHasher::Impl {
    SessionHasher a{0x5052454649584131ull}, b{0x5052454649584232ull};   // "PREFIXA1", "PREFIXB2"
};
PrefixHasher::PrefixHasher() : impl_(std::make_unique<Impl>()) {}
PrefixHasher::~PrefixHasher() = default;
PrefixHasher::PrefixHasher(const PrefixHasher& o) : impl_(std::make_unique<Impl>(*o.impl_)), n_(o.n_) {}
PrefixHasher& PrefixHasher::operator=(const PrefixHasher& o) {
    if (this != &o) { *impl_ = *o.impl_; n_ = o.n_; }
    return *this;
}
void PrefixHasher::add(const int32_t* t, size_t n) {
    if (!n) return;
    impl_->a.update(t, n * 4);
    impl_->b.update(t, n * 4);
    n_ += n;
}
Id128 PrefixHasher::digest() const { return Id128{impl_->a.digest(), impl_->b.digest()}; }
Id128 prefix_hash(const int32_t* tokens, size_t n) {
    PrefixHasher h;
    h.add(tokens, n);
    return h.digest();
}

Id128 node_id(uint64_t identity, int64_t pos0, int64_t pos1, const Id128& prefix) {
    uint64_t w[5] = {identity, (uint64_t)pos0, (uint64_t)pos1, prefix.lo, prefix.hi};
    return Id128{session_hash64(w, sizeof w, 0x4e4f444549443031ull), session_hash64(w, sizeof w, 0x4e4f444549443032ull)};
}

// ---- geometry and identity

uint64_t Geometry::kv_token_bytes_per_layer() const {
    uint64_t s = 0;
    for (uint32_t p : kv_parts) s += p;
    return s;
}
uint64_t Geometry::kv_token_bytes() const { return (uint64_t)dsa_layers * kv_token_bytes_per_layer(); }
uint64_t Geometry::gdp_layer_bytes() const {
    uint64_t s = 0;
    for (uint32_t p : gdp_parts) s += p;
    return s;
}
uint64_t Geometry::state_bytes() const { return last_h_offset() + last_h_bytes; }
uint64_t Geometry::kv_array_offset(int64_t n, int layer, int part) const {
    uint64_t before = 0;
    for (int p = 0; p < part; ++p) before += kv_parts[(size_t)p];
    return (uint64_t)n * ((uint64_t)layer * kv_token_bytes_per_layer() + before);
}
uint64_t Geometry::state_offset(int layer, int part) const {
    uint64_t before = 0;
    for (int p = 0; p < part; ++p) before += gdp_parts[(size_t)p];
    return (uint64_t)layer * gdp_layer_bytes() + before;
}
bool Geometry::valid() const {
    if (dsa_layers < 0 || gdp_layers < 0 || dsa_layers > 1024 || gdp_layers > 1024) return false;
    if (kv_parts.empty() || kv_parts.size() > 8 || gdp_parts.empty() || gdp_parts.size() > 8) return false;
    for (uint32_t p : kv_parts) if (p == 0 || p > (1u << 20)) return false;
    for (uint32_t p : gdp_parts) if (p == 0 || p > (1u << 30)) return false;
    return last_h_bytes <= (1u << 24);
}

Identity make_identity(const IdentityFields& f) {
    core::SessionIdentityBuilder b(0x4e43434b50543031ull);   // "NCCKPT01"
    b.u64("format", kFormatVersion);
    b.u64("model", f.model_fingerprint);
    b.str("backend", f.backend);
    b.str("kv", f.kv_type);
    b.str("layer_bits", f.layer_bits);
    b.str("blocks", f.block_pattern);
    b.str("build", f.build);
    const Geometry& g = f.geometry;
    b.i64("dsa_layers", g.dsa_layers);
    for (uint32_t p : g.kv_parts) b.u64("kv_part", p);
    b.i64("gdp_layers", g.gdp_layers);
    for (uint32_t p : g.gdp_parts) b.u64("gdp_part", p);
    b.u64("last_h", g.last_h_bytes);
    Identity id;
    id.hash = b.digest();
    char model[17];
    std::snprintf(model, sizeof model, "%016llx", (unsigned long long)f.model_fingerprint);
    id.text = "format " + std::to_string(kFormatVersion) + ", model " + model + ", " + f.backend + ", kv " + f.kv_type +
              ", layer bits " + f.layer_bits + ", blocks " + f.block_pattern + ", build " +
              (f.build.empty() ? std::string("(any)") : f.build) + ", " + std::to_string(g.kv_token_bytes()) +
              " B per token, " + std::to_string(g.state_bytes()) + " B state";
    return id;
}

// ---- metadata

std::vector<uint8_t> encode_node_meta(const NodeMeta& m) {
    std::vector<uint8_t> b;
    b.reserve(96 + m.tokens.size() * 4);
    put_u32(b, kNodeMetaTag);
    put_u32(b, (uint32_t)m.kind);
    put_id(b, m.id);
    put_id(b, m.parent);
    put_u64(b, (uint64_t)m.pos0);
    put_u64(b, (uint64_t)m.pos1);
    put_id(b, m.prefix);
    put_u64(b, (uint64_t)m.created_unix);
    put_u64(b, (uint64_t)m.tokens.size());
    const size_t o = b.size();
    b.resize(o + m.tokens.size() * 4);
    if (!m.tokens.empty()) std::memcpy(b.data() + o, m.tokens.data(), m.tokens.size() * 4);
    return b;
}
bool decode_node_meta(const std::vector<uint8_t>& b, NodeMeta& m, std::string& err) {
    Cursor c{b};
    NodeMeta r;
    if (c.u32() != kNodeMetaTag) { err = "not node metadata"; return false; }
    const uint32_t kind = c.u32();
    r.id = c.id();
    r.parent = c.id();
    r.pos0 = c.i64();
    r.pos1 = c.i64();
    r.prefix = c.id();
    r.created_unix = c.i64();
    const uint64_t n = c.u64();
    if (!c.ok) { err = "node metadata too short"; return false; }
    if (kind > (uint32_t)NodeKind::message) { err = "unknown node kind"; return false; }
    r.kind = (NodeKind)kind;
    if (r.pos0 < 0 || r.pos1 <= r.pos0 || (uint64_t)(r.pos1 - r.pos0) != n) { err = "node token range does not match its count"; return false; }
    if (n > (b.size() - c.at) / 4 || c.at + n * 4 != b.size()) { err = "node token list does not match the metadata size"; return false; }
    if ((r.pos0 == 0) != r.parent.zero()) { err = "node parent does not match its start"; return false; }
    r.tokens.resize((size_t)n);
    c.take(r.tokens.data(), (size_t)n * 4);
    for (int32_t t : r.tokens) if (t < 0) { err = "negative token id"; return false; }
    m = std::move(r);
    return true;
}
std::vector<uint8_t> encode_state_meta(const StateMeta& m) {
    std::vector<uint8_t> b;
    put_u32(b, kStateMetaTag);
    put_u32(b, 0);
    put_id(b, m.node);
    put_u64(b, (uint64_t)m.pos);
    put_id(b, m.prefix);
    return b;
}
bool decode_state_meta(const std::vector<uint8_t>& b, StateMeta& m, std::string& err) {
    Cursor c{b};
    StateMeta r;
    if (c.u32() != kStateMetaTag || c.u32() != 0) { err = "not state metadata"; return false; }
    r.node = c.id();
    r.pos = c.i64();
    r.prefix = c.id();
    if (!c.ok || c.at != b.size() || r.pos <= 0) { err = "invalid state metadata"; return false; }
    m = r;
    return true;
}

// ---- writing one file

bool write_file(const std::string& dir, const std::string& name, FileKind kind, uint64_t identity,
                const std::vector<uint8_t>& meta, uint64_t payload_bytes, const PayloadFn& fill,
                uint64_t& bytes, std::string& err, Error* ek, const WriteOptions& opt) {
    set_err(ek, Error::invalid);
    if (!name_ok(name)) { err = "checkpoint file: invalid name '" + name + "'"; return false; }
    if (meta.size() > kMaxMetaBytes || payload_bytes > kMaxPayloadBytes) { err = "checkpoint file: too large"; return false; }
    const Layout L = layout_for(meta.size(), payload_bytes);
    auto fault = [&](const char* step) { return opt.fault ? opt.fault(step) : 0; };

    set_err(ek, Error::io);
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) { set_err(ek, errno_kind(errno)); err = "checkpoint file: cannot open folder " + dir + ": " + std::strerror(errno); return false; }
    struct DirGuard { int fd; ~DirGuard() { ::close(fd); } } dg{dfd};
    if (opt.min_free_bytes) {
        struct statvfs s {};
        if (::fstatvfs(dfd, &s) != 0) { err = "checkpoint file: cannot read free disk space"; return false; }
        const uint64_t avail = (uint64_t)s.f_bavail * (uint64_t)s.f_frsize;
        if (avail < L.file_bytes || avail - L.file_bytes < opt.min_free_bytes) {
            set_err(ek, Error::storage);
            err = "checkpoint file: not enough disk space (" + std::to_string(L.file_bytes >> 20) + " MiB + " +
                  std::to_string(opt.min_free_bytes >> 20) + " MiB reserve needed, " + std::to_string(avail >> 20) + " MiB free)";
            return false;
        }
    }
    std::string temp;
    int fd = -1;
    for (int attempt = 0; attempt < 8 && fd < 0; ++attempt) {
        char hex[17];
        std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long)random64());
        temp = "." + name + "." + hex + ".tmp";
        fd = ::openat(dfd, temp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd < 0 && errno != EEXIST) break;
    }
    if (fd < 0) { set_err(ek, errno_kind(errno)); err = "checkpoint file: cannot create a temp file in " + dir + ": " + std::strerror(errno); return false; }
    bool own_temp = true;
    struct TempGuard {
        int dfd; const std::string& name; bool& own; int& fd;
        ~TempGuard() { if (fd >= 0) ::close(fd); if (own) ::unlinkat(dfd, name.c_str(), 0); }
    } tg{dfd, temp, own_temp, fd};

    Sink sink(fd, !buffered_forced());
    if (!sink.ok()) { set_err(ek, Error::memory); err = "checkpoint file: out of memory for the write buffer"; return false; }
    sink.fault = fault("write");
    uint8_t h[kHeaderBytes];
    header_bytes(h, kind, identity, meta.size(), payload_bytes);
    const uint64_t mh = session_hash64(meta.data(), meta.size(), kSeedMeta);
    bool ok = sink.write(h, sizeof h) && sink.write(meta.data(), meta.size()) && sink.write(&mh, 8) &&
              sink.zeros((size_t)(L.payload_off - (kHeaderBytes + meta.size() + 8)));
    std::vector<uint64_t> table((size_t)L.n_blocks);
    std::string why;
    bool fill_failed = false;
    if (ok && payload_bytes) {
        std::vector<uint8_t> stage(std::min<uint64_t>(payload_bytes, kBlockBytes));
        for (uint64_t b = 0; ok && b < L.n_blocks; ++b) {
            const uint64_t off = b * kBlockBytes;
            const size_t n = (size_t)std::min<uint64_t>(kBlockBytes, payload_bytes - off);
            if (!fill || !fill(off, stage.data(), n, why)) { ok = false; fill_failed = true; break; }
            table[(size_t)b] = block_hash(stage.data(), n, b);
            ok = sink.write(stage.data(), n);
        }
    }
    if (ok) {
        const uint64_t th = session_hash64(table.data(), table.size() * 8, kSeedTable ^ identity);
        ok = sink.zeros((size_t)(L.table_off - (L.payload_off + payload_bytes))) &&
             sink.write(table.data(), table.size() * 8) && sink.write(&th, 8) && sink.write(kEnd, 8) && sink.finish();
    }
    if (ok && sink.total() != L.file_bytes) { ok = false; why = "size mismatch while writing"; }
    if (!ok) {
        if (fill_failed) { set_err(ek, Error::io); err = "checkpoint file: payload source failed" + (why.empty() ? std::string() : ": " + why); }
        else { const int e = sink.error() ? sink.error() : EIO; set_err(ek, errno_kind(e)); err = "checkpoint file: writing " + name + " failed: " + (why.empty() ? std::strerror(e) : why); }
        return false;
    }
    if (opt.durable) {
        int e = fault("file_flush");
        if (!e && ::fsync(fd) != 0) e = errno;
        if (e) { set_err(ek, errno_kind(e)); err = std::string("checkpoint file: flushing failed: ") + std::strerror(e); return false; }
    }
    if (::close(fd) != 0) { const int e = errno; fd = -1; set_err(ek, errno_kind(e)); err = std::string("checkpoint file: close failed: ") + std::strerror(e); return false; }
    fd = -1;
    int e = fault("rename");
    if (!e && ::renameat(dfd, temp.c_str(), dfd, name.c_str()) != 0) e = errno;
    if (e) { set_err(ek, errno_kind(e)); err = std::string("checkpoint file: rename failed: ") + std::strerror(e); return false; }
    own_temp = false;
    if (opt.durable) {
        e = fault("dir_flush");
        if (!e && ::fsync(dfd) != 0) e = errno;
        if (e && e != EINVAL) {   // EINVAL: this filesystem cannot flush a folder
            set_err(ek, errno_kind(e));
            err = std::string("checkpoint file: folder flush failed after the rename (the file exists): ") + std::strerror(e);
            return false;
        }
    }
    bytes = L.file_bytes;
    set_err(ek, Error::none);
    return true;
}

// ---- reading one file

Reader::Reader() = default;
Reader::~Reader() { close(); }
void Reader::close() {
    if (fd_ >= 0) ::close(fd_);
    if (dfd_ >= 0) ::close(dfd_);
    fd_ = dfd_ = -1;
    meta_.clear();
    block_hash_.clear();
    buf_block_ = UINT64_MAX;
}

bool Reader::open(const std::string& path, uint64_t identity, FileKind kind, std::string& err, Error* ek) {
    close();
    set_err(ek, Error::invalid);
    fd_ = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd_ < 0) {
        const int e = errno;
        if (e != ELOOP) set_err(ek, errno_kind(e));
        err = path + ": " + (e == ELOOP ? std::string("a symbolic link, not a file") : std::string(std::strerror(e)));
        return false;
    }
    struct stat st {};
    if (::fstat(fd_, &st) != 0) { set_err(ek, Error::io); err = path + ": " + std::strerror(errno); close(); return false; }
    if (!S_ISREG(st.st_mode)) { err = path + ": not a regular file"; close(); return false; }
    if (st.st_nlink != 1) { err = path + ": the file has more than one name (hard link)"; close(); return false; }
    const int fl = ::fcntl(fd_, F_GETFL);
    if (fl >= 0) ::fcntl(fd_, F_SETFL, fl & ~O_NONBLOCK);
    const uint64_t size = (uint64_t)st.st_size;
    auto fail = [&](const std::string& why) { err = path + ": " + why; close(); return false; };
    auto pread_all = [&](uint64_t off, void* p, size_t n) {
        uint8_t* d = static_cast<uint8_t*>(p);
        while (n) {
            const ssize_t r = ::pread(fd_, d, n, (off_t)off);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return false;
            d += r; n -= (size_t)r; off += (uint64_t)r;
        }
        return true;
    };
    if (size < kHeaderBytes + 8 + kTrailerBytes) return fail("too small for a checkpoint file");
    uint8_t h[kHeaderBytes];
    if (!pread_all(0, h, sizeof h)) { set_err(ek, Error::io); return fail("header read error"); }
    if (std::memcmp(h, kMagic, 8) != 0) return fail("not a checkpoint file (magic)");
    uint64_t hh = 0;
    std::memcpy(&hh, h + 56, 8);
    if (hh != session_hash64(h, 56, kSeedHeader)) return fail("header checksum mismatch");
    uint32_t version = 0, k = 0, block = 0, hb = 0;
    uint64_t id = 0, mb = 0, pb = 0, reserved = 0;
    std::memcpy(&version, h + 8, 4); std::memcpy(&k, h + 12, 4); std::memcpy(&id, h + 16, 8);
    std::memcpy(&mb, h + 24, 8); std::memcpy(&pb, h + 32, 8); std::memcpy(&block, h + 40, 4);
    std::memcpy(&hb, h + 44, 4); std::memcpy(&reserved, h + 48, 8);
    if (version != kFormatVersion) return fail("unsupported format version " + std::to_string(version));
    if (k != (uint32_t)kind) return fail("another kind of checkpoint file");
    if (block != kBlockBytes || hb != kHeaderBytes || reserved != 0) return fail("invalid header fields");
    if (id != identity) return fail("saved with another model or engine setting (identity differs)");
    if (mb > kMaxMetaBytes || pb > kMaxPayloadBytes) return fail("sizes in the header are over the limits");
    const Layout L = layout_for(mb, pb);
    if (size != L.file_bytes) return fail("size " + std::to_string(size) + " does not match the header (" + std::to_string(L.file_bytes) + ")");
    std::vector<uint8_t> meta((size_t)mb);
    uint64_t mh = 0;
    if (!pread_all(kHeaderBytes, meta.data(), meta.size()) || !pread_all(kHeaderBytes + mb, &mh, 8)) { set_err(ek, Error::io); return fail("metadata read error"); }
    if (mh != session_hash64(meta.data(), meta.size(), kSeedMeta)) return fail("metadata checksum mismatch");
    std::vector<uint64_t> table((size_t)L.n_blocks);
    uint8_t t[kTrailerBytes];
    if (!pread_all(L.table_off, table.data(), table.size() * 8) || !pread_all(L.table_off + table.size() * 8, t, sizeof t)) {
        set_err(ek, Error::io);
        return fail("block table read error");
    }
    uint64_t th = 0;
    std::memcpy(&th, t, 8);
    if (th != session_hash64(table.data(), table.size() * 8, kSeedTable ^ identity)) return fail("block table checksum mismatch");
    if (std::memcmp(t + 8, kEnd, 8) != 0) return fail("bad end marker");
    info_.kind = kind;
    info_.identity = id;
    info_.meta_bytes = mb;
    info_.payload_bytes = pb;
    info_.payload_off = L.payload_off;
    info_.file_bytes = size;
    meta_ = std::move(meta);
    block_hash_ = std::move(table);
    set_err(ek, Error::none);
    return true;
}

namespace { std::atomic<uint64_t> g_block_read_us{0}, g_block_hash_us{0}; }
void block_prof_take(double& read_ms, double& hash_ms) {
    read_ms = (double)g_block_read_us.exchange(0) * 1e-3;
    hash_ms = (double)g_block_hash_us.exchange(0) * 1e-3;
}

bool Reader::load_block(uint64_t b, std::string& err) {
    if (buf_block_ == b) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t off = b * kBlockBytes;
    const size_t n = (size_t)std::min<uint64_t>(kBlockBytes, info_.payload_bytes - off);
    buf_.resize(kBlockBytes);
    uint8_t* d = buf_.data();
    size_t left = n;
    uint64_t at = info_.payload_off + off;
    while (left) {
        const ssize_t r = ::pread(fd_, d, left, (off_t)at);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) { err = r < 0 ? std::string(std::strerror(errno)) : std::string("file ends early"); buf_block_ = UINT64_MAX; return false; }
        d += r; left -= (size_t)r; at += (uint64_t)r;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const bool hash_ok = block_hash(buf_.data(), n, b) == block_hash_[(size_t)b];
    g_block_read_us += (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    g_block_hash_us += (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t1).count();
    if (!hash_ok) {
        err = "payload checksum mismatch in block " + std::to_string(b);
        buf_block_ = UINT64_MAX;
        return false;
    }
    buf_block_ = b;
    return true;
}

bool Reader::open_direct() {
    if (fd_ < 0 || O_DIRECT == 0) return false;
    if (dfd_ >= 0) return true;
    char p[64];
    std::snprintf(p, sizeof p, "/proc/self/fd/%d", fd_);
    const int d = ::open(p, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (d < 0) return false;
    struct stat a {}, b {};
    if (::fstat(fd_, &a) != 0 || ::fstat(d, &b) != 0 || a.st_dev != b.st_dev || a.st_ino != b.st_ino || !S_ISREG(b.st_mode)) {
        ::close(d);
        return false;
    }
    dfd_ = d;
    return true;
}

bool Reader::read_block(uint64_t b, uint8_t* dst, size_t& n, std::string& err, double* read_ms, double* hash_ms) const {
    using clk = std::chrono::steady_clock;
    if (fd_ < 0) { err = "not open"; return false; }
    if (b >= block_hash_.size()) { err = "block past the payload"; return false; }
    const uint64_t off = b * kBlockBytes;
    n = (size_t)std::min<uint64_t>(kBlockBytes, info_.payload_bytes - off);
    const uint64_t at0 = info_.payload_off + off;   // kAlign-aligned: payload_off and kBlockBytes are
    const auto t0 = clk::now();
    // O_DIRECT: whole aligned pages (the last read may stop at the end of the file, after the payload)
    auto read_all = [&](int fd, size_t want, bool direct) -> int {
        size_t got = 0;
        while (got < n) {
            const ssize_t r = ::pread(fd, dst + got, want - got, (off_t)(at0 + got));
            if (r < 0 && errno == EINTR) continue;
            if (r < 0) return errno;
            if (r == 0) return -1;
            got += (size_t)r;
            if (direct && got % kAlign) { if (got >= n) break; return EINVAL; }   // short unaligned read mid-file
        }
        return 0;
    };
    int e = dfd_ >= 0 ? read_all(dfd_, (size_t)align_up(n, kAlign), true) : -2;
    if (e == EINVAL || e == -2) e = read_all(fd_, n, false);   // no O_DIRECT here: through the page cache
    if (read_ms) *read_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    if (e) { err = e < 0 ? std::string("file ends early") : std::string(std::strerror(e)); return false; }
    const auto t1 = clk::now();
    const bool ok = block_hash(dst, n, b) == block_hash_[(size_t)b];
    if (hash_ms) *hash_ms += std::chrono::duration<double, std::milli>(clk::now() - t1).count();
    if (!ok) { err = "payload checksum mismatch in block " + std::to_string(b); return false; }
    return true;
}

bool Reader::read_payload(uint64_t off, void* dst, size_t n, std::string& err) {
    if (fd_ < 0) { err = "not open"; return false; }
    if (off > info_.payload_bytes || n > info_.payload_bytes - off) { err = "read past the payload"; return false; }
    uint8_t* d = static_cast<uint8_t*>(dst);
    while (n) {
        const uint64_t b = off / kBlockBytes, in = off % kBlockBytes;
        if (!load_block(b, err)) return false;
        const size_t blen = (size_t)std::min<uint64_t>(kBlockBytes, info_.payload_bytes - b * kBlockBytes);
        const size_t c = std::min(n, blen - (size_t)in);
        std::memcpy(d, buf_.data() + in, c);
        d += c; off += c; n -= c;
    }
    return true;
}

bool Reader::verify_payload(std::string& err) {
    if (fd_ < 0) { err = "not open"; return false; }
    for (uint64_t b = 0; b < block_hash_.size(); ++b) if (!load_block(b, err)) return false;
    return true;
}

// ---- the store

Store::Store() = default;
Store::~Store() { close(); }

void Store::close() {
    std::lock_guard<std::mutex> l(mu_);
    if (lock_fd_ >= 0) ::close(lock_fd_);   // releases the flock
    lock_fd_ = -1;
    nodes_.clear();
    by_pos1_.clear();
    invalid_.clear();
    marks_.clear();
    unsaid_.clear();
    stuck_.clear();
    root_.clear();
    dir_.clear();
}

std::string Store::path_of(const Id128& id, const char* ext) const { return dir_ + "/n-" + id.hex() + ext; }

namespace {
// Makes `p` a private folder: created 0700 when missing; an existing one must be a real folder (not a link) owned by
// this user and not writable by others.
bool private_dir(const std::string& p, std::string& err) {
    if (::mkdir(p.c_str(), 0700) != 0 && errno != EEXIST) { err = "cannot create " + p + ": " + std::strerror(errno); return false; }
    struct stat st {};
    if (::lstat(p.c_str(), &st) != 0) { err = "cannot read " + p + ": " + std::strerror(errno); return false; }
    if (!S_ISDIR(st.st_mode)) { err = p + " is not a folder (or is a link)"; return false; }
    if (st.st_uid != ::geteuid()) { err = p + " belongs to another user"; return false; }
    if (st.st_mode & 0022) { err = p + " is writable by other users"; return false; }
    return true;
}
// The folders of other identities under `root`, with the files that a store writes. Anything else in them stays, and so do they.
void remove_other_stores(const std::string& root, const std::string& mine) {
    DIR* d = ::opendir(root.c_str());
    if (!d) return;
    std::vector<std::string> others;
    while (dirent* e = ::readdir(d)) {
        const std::string n = e->d_name;
        const size_t dash = n.find('-');
        if (n == mine || n.size() < 19 || n[0] != 'v' || dash == std::string::npos || dash < 2 || n.size() - dash - 1 != 16) continue;
        if (n.find_first_not_of("0123456789", 1) != dash || n.find_first_not_of("0123456789abcdef", dash + 1) != std::string::npos) continue;
        struct stat st {};
        if (::fstatat(::dirfd(d), e->d_name, &st, AT_SYMLINK_NOFOLLOW) == 0 && S_ISDIR(st.st_mode) && st.st_uid == ::geteuid()) others.push_back(n);
    }
    ::closedir(d);
    for (const auto& n : others) {
        const std::string p = root + "/" + n;
        DIR* o = ::opendir(p.c_str());
        if (!o) continue;
        std::vector<std::string> files;
        while (dirent* e = ::readdir(o)) {
            const std::string f = e->d_name;
            const bool tmp = f[0] == '.' && f.size() > 4 && f.compare(f.size() - 4, 4, ".tmp") == 0;
            if (tmp || f == "identity.txt" || (f.size() == 2 + 32 + 3 && f.compare(0, 2, "n-") == 0)) files.push_back(f);
        }
        ::closedir(o);
        for (const auto& f : files) ::unlink((p + "/" + f).c_str());
        const bool ok = ::rmdir(p.c_str()) == 0;
        std::fprintf(stderr, "[ckpt] the store of another build or other settings, %s, %s (%zu files)\n", n.c_str(), ok ? "was removed" : "COULD NOT be removed", files.size());
    }
}
bool sync_dir(const std::string& dir) {
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) return false;
    const bool ok = ::fsync(fd) == 0;
    ::close(fd);
    return ok;
}
// n-<id>.ow: "NCOW", version, how many, the node's id, the marks, a hash of all that.
constexpr uint32_t kMarksTag = 0x574f434e;
std::vector<uint8_t> encode_marks(const Id128& node, const std::vector<Owner>& marks) {
    std::vector<uint8_t> b;
    b.reserve(40 + marks.size() * 16);
    put_u32(b, kMarksTag);
    put_u32(b, kFormatVersion);
    put_u64(b, (uint64_t)marks.size());
    put_id(b, node);
    for (const auto& o : marks) put_id(b, o);
    put_u64(b, session_hash64(b.data(), b.size(), 0x4d41524b53ull));
    return b;
}
bool read_marks(const std::string& path, const Id128& node, std::vector<Owner>& out) {
    out.clear();
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return false;
    std::vector<uint8_t> b(40 + kMaxMarks * 16 + 1);
    size_t n = 0;
    for (ssize_t r; n < b.size() && (r = ::read(fd, b.data() + n, b.size() - n)) != 0;) {
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) break;
        n += (size_t)r;
    }
    ::close(fd);
    if (n < 40 || n > 40 + kMaxMarks * 16) return false;
    b.resize(n);
    Cursor c{b};
    if (c.u32() != kMarksTag || c.u32() != kFormatVersion) return false;
    const uint64_t k = c.u64();
    if (n != 40 + k * 16 || c.id() != node) return false;
    for (uint64_t i = 0; i < k; ++i) out.push_back(c.id());
    if (c.u64() == session_hash64(b.data(), n - 8, 0x4d41524b53ull)) return true;
    out.clear();
    return false;
}
int64_t now_unix() {
    return (int64_t)std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}
}  // namespace

bool Store::open(const std::string& root, const Identity& id, const Geometry& g, const StoreOptions& opt, std::string& err) {
    close();
    std::lock_guard<std::mutex> l(mu_);
    if (!g.valid()) { err = "checkpoint store: invalid geometry"; return false; }
    if (root.empty()) { err = "checkpoint store: no folder"; return false; }
    if (!private_dir(root, err)) { err = "checkpoint store: " + err; return false; }
    const std::string lock_path = root + "/.lock";
    lock_fd_ = ::open(lock_path.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (lock_fd_ < 0) { err = "checkpoint store: cannot open " + lock_path + ": " + std::strerror(errno); return false; }
    if (::flock(lock_fd_, LOCK_EX | LOCK_NB) != 0) {
        err = "checkpoint store: " + root + " is in use by another server";
        ::close(lock_fd_);
        lock_fd_ = -1;
        return false;
    }
    char sub[32];
    std::snprintf(sub, sizeof sub, "v%u-%016llx", kFormatVersion, (unsigned long long)id.hash);
    root_ = root;
    dir_ = root + "/" + sub;
    if (!private_dir(dir_, err)) { err = "checkpoint store: " + err; ::close(lock_fd_); lock_fd_ = -1; return false; }
    id_ = id;
    geo_ = g;
    opt_ = opt;
    // the identity in words, for a person looking at the folder (informational, not read back)
    {
        const std::string t = dir_ + "/.identity.txt.tmp", f = dir_ + "/identity.txt";
        if (FILE* fp = std::fopen(t.c_str(), "w")) {
            std::fprintf(fp, "%s\n", id.text.c_str());
            std::fclose(fp);
            ::chmod(t.c_str(), 0600);
            std::rename(t.c_str(), f.c_str());
        }
    }
    if (opt.remove_others) remove_other_stores(root, sub);
    return scan(err);
}

bool Store::scan(std::string& err) {
    nodes_.clear();
    by_pos1_.clear();
    invalid_.clear();
    marks_.clear();
    unsaid_.clear();
    stuck_.clear();
    DIR* d = ::opendir(dir_.c_str());
    if (!d) { err = "checkpoint store: cannot list " + dir_ + ": " + std::strerror(errno); return false; }
    std::vector<std::string> kv_files, st_files, pin_files, mark_files;
    while (dirent* e = ::readdir(d)) {
        const std::string n = e->d_name;
        if (n == "." || n == "..") continue;
        if (n[0] == '.' && n.size() > 4 && n.compare(n.size() - 4, 4, ".tmp") == 0) {   // a save that did not finish
            ::unlinkat(::dirfd(d), n.c_str(), 0);
            continue;
        }
        if (n.size() != 2 + 32 + 3 || n.compare(0, 2, "n-") != 0) continue;
        const std::string ext = n.substr(34);
        if (ext == ".kv") kv_files.push_back(n);
        else if (ext == ".st") st_files.push_back(n);
        else if (ext == ".pn") pin_files.push_back(n);
        else if (ext == ".ow") mark_files.push_back(n);
    }
    ::closedir(d);
    std::set<std::string> bad;   // files that can't be used: removed below

    for (const auto& n : kv_files) {
        Id128 fid;
        if (!Id128::parse(n.substr(2, 32), fid)) continue;
        Reader r;
        std::string why;
        NodeMeta m;
        if (!r.open(dir_ + "/" + n, id_.hash, FileKind::kv, why) || !decode_node_meta(r.meta(), m, why)) {
            invalid_.push_back(n + ": " + why);
            bad.insert(n);
            continue;
        }
        if (m.id != fid || node_id(id_.hash, m.pos0, m.pos1, m.prefix) != m.id) { invalid_.push_back(n + ": id does not match its content"); bad.insert(n); continue; }
        if (r.info().payload_bytes != geo_.kv_payload_bytes(m.pos1 - m.pos0)) { invalid_.push_back(n + ": payload size does not match the token range"); bad.insert(n); continue; }
        NodeInfo ni;
        ni.meta = std::move(m);
        ni.kv_bytes = r.info().file_bytes;
        struct stat st {};
        if (::stat((dir_ + "/" + n).c_str(), &st) == 0) ni.last_use = (int64_t)st.st_mtime;
        nodes_.emplace(fid, std::move(ni));
    }
    // Parents and prefix hashes: walk from the roots, extending the prefix hash node by node. A node is used only
    // when its parent is used, ends where it starts, and its stored prefix hash equals the recomputed one.
    std::map<Id128, std::vector<Id128>> kids;
    std::vector<Id128> roots;
    for (auto& [id, ni] : nodes_) (ni.meta.parent.zero() ? roots.push_back(id) : kids[ni.meta.parent].push_back(id));
    std::set<Id128> good;
    std::vector<std::pair<Id128, PrefixHasher>> stack;
    for (const auto& r : roots) stack.push_back({r, PrefixHasher()});
    while (!stack.empty()) {
        auto [id, h] = std::move(stack.back());
        stack.pop_back();
        NodeInfo& ni = nodes_.at(id);
        if ((int64_t)h.count() != ni.meta.pos0) continue;
        h.add(ni.meta.tokens.data(), ni.meta.tokens.size());
        if (h.digest() != ni.meta.prefix) { invalid_.push_back("n-" + id.hex() + ".kv: token prefix hash mismatch"); continue; }
        good.insert(id);
        for (const auto& c : kids[id]) stack.push_back({c, h});
    }
    for (auto it = nodes_.begin(); it != nodes_.end();) {
        if (good.count(it->first)) { ++it; continue; }
        invalid_.push_back("n-" + it->first.hex() + ".kv: parent missing or not usable");
        bad.insert("n-" + it->first.hex() + ".kv");
        it = nodes_.erase(it);
    }
    for (auto& [id, ni] : nodes_) {
        if (!ni.meta.parent.zero()) nodes_.at(ni.meta.parent).children.push_back(id);
        by_pos1_.emplace(ni.meta.pos1, id);
    }
    for (const auto& n : st_files) {
        Id128 fid;
        if (!Id128::parse(n.substr(2, 32), fid)) continue;
        auto it = nodes_.find(fid);
        if (it == nodes_.end()) { invalid_.push_back(n + ": its node is missing or not usable"); bad.insert(n); continue; }
        Reader r;
        std::string why;
        StateMeta sm;
        if (!r.open(dir_ + "/" + n, id_.hash, FileKind::state, why) || !decode_state_meta(r.meta(), sm, why)) {
            invalid_.push_back(n + ": " + why);
            bad.insert(n);
            continue;
        }
        if (sm.node != fid || sm.pos != it->second.meta.pos1 || sm.prefix != it->second.meta.prefix ||
            r.info().payload_bytes != geo_.state_bytes()) {
            invalid_.push_back(n + ": does not belong to its node");
            bad.insert(n);
            continue;
        }
        it->second.has_state = true;
        it->second.state_bytes = r.info().file_bytes;
    }
    for (const auto& n : pin_files) {
        Id128 fid;
        if (Id128::parse(n.substr(2, 32), fid)) {
            auto it = nodes_.find(fid);
            if (it != nodes_.end()) it->second.pinned = true;
            else bad.insert(n);
        }
    }
    // A link under one of our names isn't ours: it is only taken out of the folder, never followed.
    for (const auto& n : bad) if (::unlink((dir_ + "/" + n).c_str()) != 0 && errno != ENOENT) stuck_.insert(dir_ + "/" + n);
    for (const auto& n : mark_files) {
        Id128 fid;
        auto it = Id128::parse(n.substr(2, 32), fid) ? nodes_.find(fid) : nodes_.end();
        if (it == nodes_.end() || !read_marks(dir_ + "/" + n, fid, it->second.marks)) {
            if (::unlink((dir_ + "/" + n).c_str()) != 0 && errno != ENOENT) stuck_.insert(dir_ + "/" + n);
            continue;
        }
        for (const auto& o : it->second.marks) if (!o.zero()) marks_[o].insert(fid);
    }
    // A mark says enough at the deepest place: one above it is left from a crash between two files.
    for (auto& [who, at] : marks_) {
        std::set<Id128> above;
        for (const auto& n : at) for (Id128 c = nodes_.at(n).meta.parent; !c.zero(); c = nodes_.at(c).meta.parent) if (at.count(c)) above.insert(c);
        for (const auto& n : above) {
            auto& m = nodes_.at(n).marks;
            m.erase(std::remove(m.begin(), m.end(), who), m.end());
            at.erase(n);
            write_marks_locked(n);
        }
    }
    {
        std::vector<Id128> all;
        for (const auto& [id, ni] : nodes_) all.push_back(id);
        Forgotten f;
        remove_bare_locked(std::move(all), &f);
        if (f.nodes) invalid_.push_back(std::to_string(f.nodes) + " points of saves that did not finish");
    }
    // use order from the file times (ties: the shallower one counts as older)
    std::vector<NodeInfo*> order;
    for (auto& [id, ni] : nodes_) order.push_back(&ni);
    std::sort(order.begin(), order.end(), [](const NodeInfo* a, const NodeInfo* b) {
        return a->last_use != b->last_use ? a->last_use < b->last_use : a->meta.pos1 < b->meta.pos1;
    });
    for (NodeInfo* ni : order) ni->use_seq = ++seq_;
    return true;
}

bool Store::write_state_locked(const Id128& node, int64_t pos, const Id128& prefix, const PayloadFn& fill,
                               std::string& err, Error* e) {
    StateMeta sm{node, pos, prefix};
    WriteOptions wo{opt_.durable, opt_.min_free_bytes, opt_.fault};
    uint64_t bytes = 0;
    if (!write_file(dir_, "n-" + node.hex() + ".st", FileKind::state, id_.hash, encode_state_meta(sm), geo_.state_bytes(),
                    fill, bytes, err, e, wo)) {
        if (auto it = nodes_.find(node); it == nodes_.end() || !it->second.has_state) unlink_locked(node, ".st");   // as in add_node
        return false;
    }
    stuck_.erase(path_of(node, ".st"));
    auto it = nodes_.find(node);
    if (it != nodes_.end()) { it->second.has_state = true; it->second.state_bytes = bytes; }
    return true;
}

bool Store::add_node(const Id128& parent, int64_t pos0, const int32_t* all_tokens, int64_t pos1, NodeKind kind,
                     const PayloadFn& kv_fill, const PayloadFn* state_fill, Id128& out, std::string& err, Error* e, const Owner& who) {
    std::unique_lock<std::mutex> l(mu_);
    set_err(e, Error::invalid);
    if (dir_.empty()) { err = "checkpoint store: not open"; return false; }
    if (!all_tokens || pos0 < 0 || pos1 <= pos0) { err = "checkpoint store: empty or invalid token range"; return false; }
    for (int64_t i = 0; i < pos1; ++i) if (all_tokens[i] < 0) { err = "checkpoint store: negative token id"; return false; }
    if (pos0 == 0) {
        if (!parent.zero()) { err = "checkpoint store: a node at position 0 has no parent"; return false; }
    } else {
        auto pit = nodes_.find(parent);
        if (pit == nodes_.end() || pit->second.meta.pos1 != pos0) { err = "checkpoint store: parent missing or does not end at " + std::to_string(pos0); return false; }
        // the parent's whole chain must hold exactly these tokens
        for (Id128 c = parent; !c.zero();) {
            const NodeInfo& ni = nodes_.at(c);
            if (!std::equal(ni.meta.tokens.begin(), ni.meta.tokens.end(), all_tokens + ni.meta.pos0)) {
                err = "checkpoint store: the parent chain holds other tokens";
                return false;
            }
            c = ni.meta.parent;
        }
    }
    NodeMeta m;
    m.parent = parent;
    m.pos0 = pos0;
    m.pos1 = pos1;
    m.prefix = prefix_hash(all_tokens, (size_t)pos1);
    m.id = node_id(id_.hash, pos0, pos1, m.prefix);
    m.created_unix = now_unix();
    m.kind = kind;
    out = m.id;
    auto it = nodes_.find(m.id);
    if (it != nodes_.end()) {   // same prefix cut the same way: already saved
        mark_locked(it->second, who);
        if (state_fill && !it->second.has_state) return write_state_locked(m.id, pos1, m.prefix, *state_fill, err, e);
        set_err(e, Error::none);
        return true;
    }
    m.tokens.assign(all_tokens + pos0, all_tokens + pos1);
    WriteOptions wo{opt_.durable, opt_.min_free_bytes, opt_.fault};
    uint64_t bytes = 0;
    // The big write runs without the lock (a 2 GB node takes seconds); the parent is marked busy so eviction and
    // removal leave it alone meanwhile.
    if (!parent.zero()) busy_.insert(parent);
    l.unlock();
    const bool wrote = write_file(dir_, "n-" + m.id.hex() + ".kv", FileKind::kv, id_.hash, encode_node_meta(m),
                                  geo_.kv_payload_bytes(pos1 - pos0), kv_fill, bytes, err, e, wo);
    l.lock();
    if (!parent.zero()) busy_.erase(busy_.find(parent));
    if (!wrote) {   // it can be there all the same, when only the folder could not be flushed
        if (!nodes_.count(m.id)) unlink_locked(m.id, ".kv");
        return false;
    }
    stuck_.erase(path_of(m.id, ".kv"));   // one with the same name that could not be removed: replaced
    if (!parent.zero() && !nodes_.count(parent)) {
        unlink_locked(m.id, ".kv");
        set_err(e, Error::invalid);
        err = "checkpoint store: the parent was removed during the save";
        return false;
    }
    if (nodes_.count(m.id)) {   // another save of the same node finished first (same bytes by construction)
        mark_locked(nodes_.at(m.id), who);
        if (state_fill && !nodes_.at(m.id).has_state) return write_state_locked(m.id, pos1, m.prefix, *state_fill, err, e);
        set_err(e, Error::none);
        return true;
    }
    NodeInfo ni;
    ni.meta = std::move(m);
    ni.kv_bytes = bytes;
    ni.last_use = now_unix();
    ni.use_seq = ++seq_;
    const Id128 id = ni.meta.id;
    nodes_.emplace(id, std::move(ni));
    by_pos1_.emplace(pos1, id);
    if (!parent.zero()) nodes_.at(parent).children.push_back(id);
    mark_locked(nodes_.at(id), who);
    if (state_fill) return write_state_locked(id, pos1, nodes_.at(id).meta.prefix, *state_fill, err, e);
    set_err(e, Error::none);
    return true;
}

// ---- whose they are

bool Store::marked_below_locked(const Id128& node, const Owner& who) const {
    const auto it = marks_.find(who);
    if (it == marks_.end()) return false;
    for (const auto& n : it->second)
        for (Id128 c = n; !c.zero(); c = nodes_.at(c).meta.parent) if (c == node) return true;
    return false;
}

void Store::unmark_locked(NodeInfo& ni, const Owner& who) {
    ni.marks.erase(std::remove(ni.marks.begin(), ni.marks.end(), who), ni.marks.end());
    if (auto it = marks_.find(who); it != marks_.end()) {
        it->second.erase(ni.meta.id);
        if (it->second.empty()) marks_.erase(it);
    }
}

void Store::mark_locked(NodeInfo& ni, const Owner& who) {
    const Id128 id = ni.meta.id;
    if (std::find(ni.marks.begin(), ni.marks.end(), who) != ni.marks.end() || (!who.zero() && marked_below_locked(id, who))) return;
    ni.marks.push_back(who);
    if (!who.zero()) marks_[who].insert(id);
    if (ni.marks.size() > kMaxMarks) unmark_locked(ni, Owner(ni.marks.front()));
    write_marks_locked(id);
    for (Id128 c = ni.meta.parent; !c.zero();) {   // said here now, and no longer above
        NodeInfo& up = nodes_.at(c);
        if (std::find(up.marks.begin(), up.marks.end(), who) != up.marks.end()) {
            unmark_locked(up, who);
            write_marks_locked(c);
        }
        c = up.meta.parent;
    }
}

bool Store::mark(const Id128& node, const Owner& who) {
    std::lock_guard<std::mutex> l(mu_);
    auto it = nodes_.find(node);
    if (it == nodes_.end()) return false;
    mark_locked(it->second, who);
    return true;
}

// Written beside and renamed. When that fails the old file goes: too few marks only mean that a node is removed too early.
void Store::write_marks_locked(const Id128& node, bool durable) {
    const auto it = nodes_.find(node);
    const std::string path = path_of(node, ".ow"), tmp = dir_ + "/.n-" + node.hex() + ".ow.tmp";
    bool ok = false;
    if (it != nodes_.end() && !it->second.marks.empty() && !(opt_.fault && opt_.fault("mark"))) {
        const std::vector<uint8_t> b = encode_marks(node, it->second.marks);
        const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd >= 0) {
            ok = ::write(fd, b.data(), b.size()) == (ssize_t)b.size() && (!durable || !opt_.durable || ::fsync(fd) == 0);
            ok = ::close(fd) == 0 && ok;
            ok = ok && ::rename(tmp.c_str(), path.c_str()) == 0;
            if (!ok) ::unlink(tmp.c_str());
        }
    }
    if (!ok) ok = !(opt_.fault && opt_.fault("unlink")) && (::unlink(path.c_str()) == 0 || errno == ENOENT);
    if (ok) { unsaid_.erase(node); stuck_.erase(path); }
    else unsaid_.insert(node);
}

void Store::unlink_locked(const Id128& node, const char* ext) {
    const std::string p = path_of(node, ext);
    if ((opt_.fault && opt_.fault("unlink")) || (::unlink(p.c_str()) != 0 && errno != ENOENT)) stuck_.insert(p);
}

void Store::remove_bare_locked(std::vector<Id128> at, Forgotten* out) {
    while (!at.empty()) {
        const Id128 id = at.back();
        at.pop_back();
        const auto it = nodes_.find(id);
        if (it == nodes_.end() || !it->second.marks.empty() || !it->second.children.empty() || busy_.count(id)) continue;
        const Id128 parent = it->second.meta.parent;
        if (out) { ++out->nodes; out->bytes += it->second.kv_bytes + it->second.state_bytes; }
        remove_locked(id);
        if (!parent.zero()) at.push_back(parent);
    }
}

bool Store::forget(const Owner& who, Forgotten& out, std::string& err) {
    std::lock_guard<std::mutex> l(mu_);
    out = {};
    if (dir_.empty()) return true;
    if (who.zero()) { err = "checkpoint store: nobody's can't be forgotten"; return false; }
    if (!busy_.empty()) { err = "checkpoint store: something is being saved"; return false; }
    // What went wrong before, first.
    for (auto it = stuck_.begin(); it != stuck_.end();) {
        if (!(opt_.fault && opt_.fault("unlink")) && (::unlink(it->c_str()) == 0 || errno == ENOENT)) it = stuck_.erase(it);
        else ++it;
    }
    std::vector<Id128> at;
    if (auto it = marks_.find(who); it != marks_.end()) at.assign(it->second.begin(), it->second.end());
    for (const auto& id : at) unmark_locked(nodes_.at(id), who);
    std::set<Id128> say(at.begin(), at.end());
    remove_bare_locked(std::move(at), &out);
    say.insert(unsaid_.begin(), unsaid_.end());
    for (const auto& id : say) if (nodes_.count(id)) write_marks_locked(id, true);
    for (auto it = unsaid_.begin(); it != unsaid_.end();) it = nodes_.count(*it) ? std::next(it) : unsaid_.erase(it);
    if (opt_.durable && !sync_dir(dir_)) { err = "checkpoint store: the folder could not be flushed"; return false; }
    if (!stuck_.empty() || !unsaid_.empty()) {
        err = "checkpoint store: " + std::to_string(stuck_.size() + unsaid_.size()) + " files could not be removed or written";
        return false;
    }
    return true;
}

bool Store::add_state(const Id128& node, const PayloadFn& fill, std::string& err, Error* e) {
    std::lock_guard<std::mutex> l(mu_);
    auto it = nodes_.find(node);
    if (it == nodes_.end()) { set_err(e, Error::invalid); err = "checkpoint store: unknown node"; return false; }
    return write_state_locked(node, it->second.meta.pos1, it->second.meta.prefix, fill, err, e);
}

Match Store::find(const int32_t* tokens, int64_t n, int64_t max_pos) const {
    std::lock_guard<std::mutex> l(mu_);
    Match best;
    if (!tokens || n <= 0) return best;
    const int64_t lim = std::min(n, max_pos);
    PrefixHasher h;
    int64_t at = 0;
    for (auto it = by_pos1_.begin(); it != by_pos1_.end() && it->first <= lim;) {
        const int64_t p = it->first;
        h.add(tokens + at, (size_t)(p - at));
        at = p;
        const Id128 dg = h.digest();
        for (; it != by_pos1_.end() && it->first == p; ++it) {
            const NodeInfo& ni = nodes_.at(it->second);
            if (ni.meta.prefix != dg) continue;
            bool same = true;   // the hash only points; the tokens decide
            for (Id128 c = it->second; same && !c.zero();) {
                const NodeInfo& x = nodes_.at(c);
                same = std::equal(x.meta.tokens.begin(), x.meta.tokens.end(), tokens + x.meta.pos0);
                c = x.meta.parent;
            }
            if (same && p > best.pos) { best.node = it->second; best.pos = p; }
        }
    }
    for (Id128 c = best.node; !c.zero();) {
        const NodeInfo& x = nodes_.at(c);
        if (x.has_state) { best.state_node = c; best.state_pos = x.meta.pos1; break; }
        c = x.meta.parent;
    }
    return best;
}

std::vector<Id128> Store::chain(const Id128& node) const {
    std::lock_guard<std::mutex> l(mu_);
    std::vector<Id128> out;
    for (Id128 c = node; !c.zero();) {
        auto it = nodes_.find(c);
        if (it == nodes_.end()) return {};
        out.push_back(c);
        c = it->second.meta.parent;
    }
    std::reverse(out.begin(), out.end());
    return out;
}

bool Store::get(const Id128& node, NodeInfo& out) const {
    std::lock_guard<std::mutex> l(mu_);
    auto it = nodes_.find(node);
    if (it == nodes_.end()) return false;
    out = it->second;
    return true;
}

std::vector<Id128> Store::nodes() const {
    std::lock_guard<std::mutex> l(mu_);
    std::vector<Id128> out;
    for (const auto& [id, ni] : nodes_) out.push_back(id);
    return out;
}

bool Store::open_kv(const Id128& node, Reader& r, std::string& err) const {
    std::string path;
    {
        std::lock_guard<std::mutex> l(mu_);
        if (!nodes_.count(node)) { err = "checkpoint store: unknown node"; return false; }
        path = path_of(node, ".kv");
    }
    NodeMeta m;
    if (!r.open(path, id_.hash, FileKind::kv, err) || !decode_node_meta(r.meta(), m, err)) return false;
    if (m.id != node) { err = path + ": another node"; r.close(); return false; }
    return true;
}

bool Store::open_state(const Id128& node, Reader& r, std::string& err) const {
    std::string path;
    Id128 prefix;
    int64_t pos = 0;
    {
        std::lock_guard<std::mutex> l(mu_);
        auto it = nodes_.find(node);
        if (it == nodes_.end() || !it->second.has_state) { err = "checkpoint store: no state for this node"; return false; }
        path = path_of(node, ".st");
        prefix = it->second.meta.prefix;
        pos = it->second.meta.pos1;
    }
    StateMeta sm;
    if (!r.open(path, id_.hash, FileKind::state, err) || !decode_state_meta(r.meta(), sm, err)) return false;
    if (sm.node != node || sm.pos != pos || sm.prefix != prefix) { err = path + ": does not belong to its node"; r.close(); return false; }
    return true;
}

bool Store::touch(const Id128& node) {
    std::lock_guard<std::mutex> l(mu_);
    auto it = nodes_.find(node);
    if (it == nodes_.end()) return false;
    const int64_t now = now_unix();
    const uint64_t seq = ++seq_;
    bool ok = true;
    for (Id128 c = node; !c.zero();) {
        auto a = nodes_.find(c);
        if (a == nodes_.end()) break;
        if (c == node || a->second.meta.kind == NodeKind::shared) {
            a->second.last_use = now;
            a->second.use_seq = seq;
            ok &= ::utimensat(AT_FDCWD, path_of(c, ".kv").c_str(), nullptr, AT_SYMLINK_NOFOLLOW) == 0;
        }
        c = a->second.meta.parent;
    }
    return ok;
}

bool Store::pin(const Id128& node, bool on, std::string& err) {
    std::lock_guard<std::mutex> l(mu_);
    auto it = nodes_.find(node);
    if (it == nodes_.end()) { err = "checkpoint store: unknown node"; return false; }
    const std::string p = path_of(node, ".pn");
    if (on) {
        const int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd < 0) { err = "checkpoint store: cannot pin: " + std::string(std::strerror(errno)); return false; }
        ::close(fd);
    } else if (::unlink(p.c_str()) != 0 && errno != ENOENT) {
        err = "checkpoint store: cannot unpin: " + std::string(std::strerror(errno));
        return false;
    }
    it->second.pinned = on;
    return true;
}

void Store::remove_locked(Id128 id) {   // by value: callers may pass a reference into the erased node
    auto it = nodes_.find(id);
    if (it == nodes_.end()) return;
    const std::vector<Id128> kids = it->second.children;
    for (const auto& c : kids) remove_locked(c);   // children first: a crash leaves no node without its parent
    it = nodes_.find(id);
    const Id128 parent = it->second.meta.parent;
    if (!it->second.marks.empty()) {   // those that end here still use what is above: said there first
        const std::vector<Owner> marks = it->second.marks;
        for (const auto& o : marks) unmark_locked(it->second, o);
        if (auto p = nodes_.find(parent); !parent.zero() && p != nodes_.end()) {
            auto& up = p->second.marks;
            const size_t had = up.size();
            for (const auto& o : marks) {
                if (std::find(up.begin(), up.end(), o) != up.end() || (!o.zero() && marked_below_locked(parent, o))) continue;
                up.push_back(o);
                if (!o.zero()) marks_[o].insert(parent);
            }
            const bool more = up.size() != had;
            while (up.size() > kMaxMarks) unmark_locked(p->second, Owner(up.front()));
            if (more) write_marks_locked(parent);
        }
    }
    unlink_locked(id, ".st");
    unlink_locked(id, ".pn");
    unlink_locked(id, ".kv");
    unlink_locked(id, ".ow");   // last: with the mark a node that is still there is still somebody's
    unsaid_.erase(id);
    const int64_t pos1 = it->second.meta.pos1;
    for (auto r = by_pos1_.equal_range(pos1); r.first != r.second; ++r.first) {
        if (r.first->second == id) { by_pos1_.erase(r.first); break; }
    }
    nodes_.erase(it);
    if (!parent.zero()) {
        auto p = nodes_.find(parent);
        if (p != nodes_.end()) {
            auto& ch = p->second.children;
            ch.erase(std::remove(ch.begin(), ch.end(), id), ch.end());
        }
    }
}

bool Store::remove(const Id128& node, std::string& err) {
    std::lock_guard<std::mutex> l(mu_);
    if (!nodes_.count(node)) { err = "checkpoint store: unknown node"; return false; }
    remove_locked(node);
    return true;
}

bool Store::drop_state(const Id128& node, std::string& err) {
    std::lock_guard<std::mutex> l(mu_);
    auto it = nodes_.find(node);
    if (it == nodes_.end()) { err = "checkpoint store: unknown node"; return false; }
    if (::unlink(path_of(node, ".st").c_str()) != 0 && errno != ENOENT) { err = std::strerror(errno); return false; }
    it->second.has_state = false;
    it->second.state_bytes = 0;
    return true;
}

uint64_t Store::total_bytes() const {
    std::lock_guard<std::mutex> l(mu_);
    uint64_t s = 0;
    for (const auto& [id, ni] : nodes_) s += ni.kv_bytes + ni.state_bytes;
    return s;
}

uint64_t Store::evict(uint64_t max_bytes) {
    std::lock_guard<std::mutex> l(mu_);
    uint64_t total = 0, freed = 0;
    for (const auto& [id, ni] : nodes_) total += ni.kv_bytes + ni.state_bytes;
    while (total > max_bytes) {
        const NodeInfo* victim = nullptr;
        for (const auto& [id, ni] : nodes_) {
            if (ni.pinned || !ni.children.empty() || busy_.count(id)) continue;   // a node with children is needed by them
            // a leaf without a state is of no use (a restore needs a state at or above the KV it reads)
            if (!victim || (!ni.has_state && victim->has_state) ||
                (ni.has_state == victim->has_state && (ni.use_seq < victim->use_seq ||
                 (ni.use_seq == victim->use_seq && ni.meta.pos1 < victim->meta.pos1)))) victim = &ni;
        }
        if (!victim) break;
        const uint64_t b = victim->kv_bytes + victim->state_bytes;
        remove_locked(victim->meta.id);
        total -= b;
        freed += b;
    }
    return freed;
}

int Store::thin_states(const Id128& node, int keep_turn, int keep_chunk, int64_t bucket) {
    std::lock_guard<std::mutex> l(mu_);
    std::vector<Id128> with_state;   // deepest first
    for (Id128 c = node; !c.zero();) {
        auto it = nodes_.find(c);
        if (it == nodes_.end()) break;
        if (it->second.has_state) with_state.push_back(c);
        c = it->second.meta.parent;
    }
    int turns = 0, chunks = 0, dropped = 0;
    std::set<int64_t> buckets;
    for (size_t i = 0; i < with_state.size(); ++i) {
        NodeInfo& ni = nodes_.at(with_state[i]);
        const int64_t b = bucket > 0 ? ni.meta.pos1 / bucket : 0;
        bool keep = i == 0 || ni.pinned;
        if (ni.meta.kind == NodeKind::chunk) keep |= chunks++ < keep_chunk;
        else keep |= turns++ < keep_turn;
        if (!keep && bucket > 0 && !buckets.count(b)) keep = true;   // the deepest one of its bucket
        if (bucket > 0) buckets.insert(b);
        if (keep) continue;
        if (::unlink(path_of(with_state[i], ".st").c_str()) != 0 && errno != ENOENT) continue;
        ni.has_state = false;
        ni.state_bytes = 0;
        ++dropped;
    }
    return dropped;
}

int Store::thin(const ThinRule& rule) {
    std::lock_guard<std::mutex> l(mu_);
    std::vector<const NodeInfo*> tips;
    for (const auto& [id, ni] : nodes_) if (ni.children.empty()) tips.push_back(&ni);
    std::sort(tips.begin(), tips.end(), [](const NodeInfo* a, const NodeInfo* b) {
        return a->use_seq != b->use_seq ? a->use_seq > b->use_seq : a->meta.pos1 > b->meta.pos1;
    });
    std::set<Id128> keep, seen;
    int superseded = 0;
    std::vector<const NodeInfo*> own;   // the tip's own part: up to a node a newer tip uses, or a shared start
    for (const NodeInfo* t : tips) {
        const int64_t tip = t->meta.pos1;
        own.clear();
        const NodeInfo* stop = nullptr;
        for (Id128 c = t->meta.id; !c.zero();) {
            const NodeInfo& ni = nodes_.at(c);
            if (seen.count(c) || ni.meta.kind == NodeKind::shared) { stop = &ni; break; }
            own.push_back(&ni);
            c = ni.meta.parent;
        }
        for (const NodeInfo* ni : own) seen.insert(ni->meta.id);
        for (Id128 c = stop ? stop->meta.id : Id128{}; !c.zero() && seen.insert(c).second;) c = nodes_.at(c).meta.parent;
        if (stop && stop->meta.kind != NodeKind::shared && tip - stop->meta.pos1 <= rule.supersede) {
            if (superseded++ < rule.keep_superseded) keep.insert(t->meta.id);
            continue;
        }
        keep.insert(t->meta.id);
        int turns = 0;
        std::set<std::pair<int64_t, int64_t>> cells;   // (cell size, cell index)
        const int64_t band = std::max<int64_t>(rule.band, 2);
        const int64_t per = std::max(1, rule.per_band);
        for (size_t i = 1; i < own.size(); ++i) {   // deepest first, the tip itself excluded
            const NodeInfo& ni = *own[i];
            if (!ni.has_state) continue;
            const NodeKind k = ni.meta.kind;
            if ((k == NodeKind::turn || k == NodeKind::prompt) && turns++ < rule.turn_points) keep.insert(ni.meta.id);
            const int64_t d = tip - ni.meta.pos1;
            if (rule.max_back > 0 && d > rule.max_back) continue;
            int64_t lo = band;   // the band [lo, 2 lo) holding d; cells of lo / per tokens at fixed positions
            while (lo <= d / 2 && lo < (int64_t(1) << 60)) lo *= 2;
            const int64_t cell = std::max<int64_t>(1, lo / per);
            if (cells.insert({cell, ni.meta.pos1 / cell}).second) keep.insert(ni.meta.id);
        }
    }
    int dropped = 0;
    std::vector<Id128> bare;   // leaves without a state
    for (auto& [id, ni] : nodes_) {
        if (ni.has_state && !ni.pinned && ni.meta.kind != NodeKind::shared && !keep.count(id)) {
            if (::unlink(path_of(id, ".st").c_str()) != 0 && errno != ENOENT) continue;
            ni.has_state = false;
            ni.state_bytes = 0;
            ++dropped;
        }
        if (!ni.has_state && ni.children.empty()) bare.push_back(id);
    }
    // they hold KV rows no kept state needs: remove them, and their parents when those become such leaves
    while (!bare.empty()) {
        const Id128 id = bare.back();
        bare.pop_back();
        auto it = nodes_.find(id);
        if (it == nodes_.end() || it->second.has_state || it->second.pinned || !it->second.children.empty() ||
            busy_.count(id)) continue;
        const Id128 parent = it->second.meta.parent;
        remove_locked(id);
        if (!parent.zero()) bare.push_back(parent);
    }
    return dropped;
}

size_t Store::node_count() const {
    std::lock_guard<std::mutex> l(mu_);
    return nodes_.size();
}

std::vector<std::string> Store::invalid_files() const {
    std::lock_guard<std::mutex> l(mu_);
    return invalid_;
}

// ---- KV rows to and from node files

PayloadFn kv_payload_from_rows(const Geometry& g, int64_t pos0, int64_t pos1, RowSource src) {
    const int64_t n = pos1 - pos0;
    // the payload's arrays in order: (layer, part) -> [start, end) bytes
    struct Arr { int layer, part; uint64_t start, row; };
    std::vector<Arr> arrs;
    for (int l = 0; l < g.dsa_layers; ++l)
        for (int p = 0; p < (int)g.kv_parts.size(); ++p) arrs.push_back({l, p, g.kv_array_offset(n, l, p), g.kv_parts[(size_t)p]});
    return [arrs, n, pos0, src = std::move(src), rows = std::vector<uint8_t>()](uint64_t off, void* dst, size_t len,
                                                                                std::string& err) mutable {
        uint8_t* d = static_cast<uint8_t*>(dst);
        size_t ai = 0;
        while (len) {
            while (ai + 1 < arrs.size() && arrs[ai + 1].start <= off) ++ai;
            while (ai > 0 && arrs[ai].start > off) --ai;
            const Arr& a = arrs[ai];
            const uint64_t end = a.start + (uint64_t)n * a.row;
            if (off < a.start || off >= end) { err = "payload offset outside the KV arrays"; return false; }
            const uint64_t take = std::min<uint64_t>(len, end - off);
            const int64_t r0 = (int64_t)((off - a.start) / a.row);
            const int64_t r1 = (int64_t)((off - a.start + take + a.row - 1) / a.row);   // whole rows covering the slice
            rows.resize((size_t)((r1 - r0) * (int64_t)a.row));
            if (!src(a.layer, a.part, pos0 + r0, r1 - r0, rows.data(), err)) return false;
            std::memcpy(d, rows.data() + (off - a.start - (uint64_t)r0 * a.row), (size_t)take);
            d += take; off += take; len -= (size_t)take;
        }
        return true;
    };
}

bool load_kv_rows(const Store& s, const Geometry& g, const Id128& node, int64_t from, const RowSink& sink,
                  std::string& err, uint64_t* bytes) {
    if (bytes) *bytes = 0;
    const std::vector<Id128> chain = s.chain(node);
    if (chain.empty()) { err = "checkpoint: unknown node"; return false; }
    std::vector<uint8_t> buf;
    for (const Id128& c : chain) {
        NodeInfo ni;
        if (!s.get(c, ni)) { err = "checkpoint: node removed while loading"; return false; }
        if (ni.meta.pos1 <= from) continue;
        Reader r;
        if (!s.open_kv(c, r, err)) return false;
        const int64_t n = ni.meta.pos1 - ni.meta.pos0, first = std::max(from, ni.meta.pos0);
        for (int l = 0; l < g.dsa_layers; ++l) {
            for (int p = 0; p < (int)g.kv_parts.size(); ++p) {
                const uint64_t row = g.kv_parts[(size_t)p];
                const int64_t per = std::max<int64_t>(1, (int64_t)(kBlockBytes / row));   // rows per piece
                for (int64_t r0 = first; r0 < ni.meta.pos1; r0 += per) {
                    const int64_t cnt = std::min(per, ni.meta.pos1 - r0);
                    buf.resize((size_t)(cnt * (int64_t)row));
                    const uint64_t off = g.kv_array_offset(n, l, p) + (uint64_t)(r0 - ni.meta.pos0) * row;
                    if (!r.read_payload(off, buf.data(), buf.size(), err)) { err = "n-" + c.hex() + ".kv: " + err; return false; }
                    if (!sink(l, p, r0, cnt, buf.data(), err)) return false;
                    if (bytes) *bytes += buf.size();
                }
            }
        }
    }
    return true;
}

bool load_state(const Store& s, const Id128& node,
                const std::function<bool(uint64_t off, const void* src, size_t n, std::string& err)>& sink,
                std::string& err) {
    Reader r;
    if (!s.open_state(node, r, err)) return false;
    std::vector<uint8_t> buf(kBlockBytes);
    const uint64_t total = r.info().payload_bytes;
    for (uint64_t off = 0; off < total; off += kBlockBytes) {
        const size_t n = (size_t)std::min<uint64_t>(kBlockBytes, total - off);
        if (!r.read_payload(off, buf.data(), n, err) || !sink(off, buf.data(), n, err)) return false;
    }
    return true;
}

bool load_parallel(const Store& s, const Geometry& g, const Id128& node, int64_t from, const ByteSink& kv,
                   const StateSink* state, const ParallelLoad& opt, std::string& err, LoadStats* stats,
                   const std::function<void()>& opened) {
    using clk = std::chrono::steady_clock;
    auto ms_since = [](clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); };
    LoadStats st;
    const auto t_open = clk::now();
    // what each kv file must deliver: per (layer, part) the payload range [lo, hi) and where it goes
    struct Range { int l, p; uint64_t lo, hi, dst; };
    struct File { std::unique_ptr<Reader> r; std::vector<Range> ranges; bool is_state = false; Id128 id; };
    std::vector<File> files;
    struct Job { size_t f; uint64_t b; };
    std::vector<Job> jobs;
    auto open_failed = [&](const std::string& e) { err = e; if (opened) opened(); return false; };
    {
        const std::vector<Id128> chain = s.chain(node);
        if (chain.empty()) return open_failed("checkpoint: unknown node");
        for (const Id128& c : chain) {
            NodeInfo ni;
            if (!s.get(c, ni)) return open_failed("checkpoint: node removed while loading");
            if (ni.meta.pos1 <= from) continue;
            File f;
            f.r = std::make_unique<Reader>();
            f.id = c;
            std::string e;
            if (!s.open_kv(c, *f.r, e)) return open_failed(e);
            const int64_t n = ni.meta.pos1 - ni.meta.pos0, first = std::max(from, ni.meta.pos0);
            if (n <= 0 || f.r->info().payload_bytes != g.kv_payload_bytes(n)) return open_failed("checkpoint: n-" + c.hex() + ".kv: payload size does not match its rows");
            std::set<uint64_t> need;
            for (int l = 0; l < g.dsa_layers; ++l)
                for (int p = 0; p < (int)g.kv_parts.size(); ++p) {
                    const uint64_t row = g.kv_parts[(size_t)p], arr = g.kv_array_offset(n, l, p);
                    Range r{l, p, arr + (uint64_t)(first - ni.meta.pos0) * row, arr + (uint64_t)n * row, (uint64_t)first * row};
                    if (r.lo >= r.hi) continue;
                    f.ranges.push_back(r);
                    for (uint64_t b = r.lo / kBlockBytes; b <= (r.hi - 1) / kBlockBytes; ++b) need.insert(b);
                }
            if (opt.direct) st.direct_files += f.r->open_direct();
            for (uint64_t b : need) jobs.push_back({files.size(), b});
            files.push_back(std::move(f));
        }
        if (state) {
            File f;
            f.r = std::make_unique<Reader>();
            f.is_state = true;
            f.id = node;
            std::string e;
            if (!s.open_state(node, *f.r, e)) return open_failed(e);
            if (f.r->info().payload_bytes != g.state_bytes()) return open_failed("checkpoint: state payload size does not match");
            if (opt.direct) st.direct_files += f.r->open_direct();
            for (uint64_t b = 0; b < f.r->blocks(); ++b) jobs.push_back({files.size(), b});
            files.push_back(std::move(f));
        }
    }
    if (opened) opened();   // every file is open: removing one now does not stop its reads
    st.files = (int)files.size();
    st.open_ms = ms_since(t_open);
    const size_t N = jobs.size(), W = opt.bufs.size();
    if (N && !W) { err = "checkpoint: no load buffers"; return false; }

    struct Res { int state = 0; size_t n = 0; std::string err; };   // 0 queued, 1 ready, 2 failed
    std::vector<Res> res(N);
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::deque<size_t> queue;
    bool stop = false;
    double read_ms = 0, hash_ms = 0;
    auto worker = [&] {
        double rd = 0, hs = 0;
        for (;;) {
            size_t j;
            {
                std::unique_lock<std::mutex> l(mu);
                cv_work.wait(l, [&] { return stop || !queue.empty(); });
                if (stop || queue.empty()) break;
                j = queue.front();
                queue.pop_front();
            }
            size_t n = 0;
            std::string e;
            const bool ok = files[jobs[j].f].r->read_block(jobs[j].b, opt.bufs[j % W], n, e, &rd, &hs);
            {
                std::lock_guard<std::mutex> l(mu);
                res[j].n = n;
                res[j].err = std::move(e);
                res[j].state = ok ? 1 : 2;
            }
            cv_done.notify_all();
        }
        std::lock_guard<std::mutex> l(mu);
        read_ms += rd;
        hash_ms += hs;
    };
    std::vector<std::thread> th;
    const int T = (int)std::clamp<size_t>((size_t)std::max(1, opt.threads), 1, std::min<size_t>(std::max<size_t>(W, 1), std::max<size_t>(N, 1)));
    for (int i = 0; i < T && N; ++i) th.emplace_back(worker);
    bool ok = true;
    size_t issued = 0;
    for (size_t j = 0; ok && j < N; ++j) {
        // keep W blocks in flight; a buffer is read into again only after its earlier block went to the sinks
        while (issued < N && issued < j + W) {
            const int slot = (int)(issued % W);
            if (issued >= W && opt.reuse) {
                const auto t = clk::now();
                ok = opt.reuse(slot, err);
                st.reuse_ms += ms_since(t);
                if (!ok) break;
            }
            {
                std::lock_guard<std::mutex> l(mu);
                queue.push_back(issued++);
            }
            cv_work.notify_one();
        }
        if (!ok) break;
        {
            const auto t = clk::now();
            std::unique_lock<std::mutex> l(mu);
            cv_done.wait(l, [&] { return res[j].state != 0; });
            st.wait_ms += ms_since(t);
            if (res[j].state == 2) {
                const File& f = files[jobs[j].f];
                err = "checkpoint: n-" + f.id.hex() + (f.is_state ? ".st" : ".kv") + " block " + std::to_string(jobs[j].b) + ": " + res[j].err;
                ok = false;
                break;
            }
        }
        const auto t = clk::now();
        const int slot = (int)(j % W);
        const uint8_t* data = opt.bufs[(size_t)slot];
        const File& f = files[jobs[j].f];
        const uint64_t b0 = jobs[j].b * kBlockBytes, b1 = b0 + res[j].n;
        st.bytes_read += res[j].n;
        ++st.blocks;
        if (f.is_state) {
            ok = (*state)(b0, data, res[j].n, slot, err);
            st.bytes_used += res[j].n;
        } else {
            for (const Range& r : f.ranges) {
                const uint64_t x0 = std::max(r.lo, b0), x1 = std::min(r.hi, b1);
                if (x0 >= x1) continue;
                if (!(ok = kv(r.l, r.p, r.dst + (x0 - r.lo), data + (x0 - b0), (size_t)(x1 - x0), slot, err))) break;
                st.bytes_used += x1 - x0;
            }
        }
        if (ok && opt.after) ok = opt.after(slot, err);
        st.sink_ms += ms_since(t);
    }
    {
        std::lock_guard<std::mutex> l(mu);
        stop = true;
        queue.clear();
    }
    cv_work.notify_all();
    for (auto& t : th) t.join();
    st.read_ms = read_ms;
    st.hash_ms = hash_ms;
    if (stats) *stats = st;
    return ok;
}

// ---- Saver

Saver::Saver(Store& store, const Geometry& g, const SaverOptions& o, std::vector<uint8_t*> buffers)
    : store_(store), geo_(g), opt_(o), bufs_(std::move(buffers)), buf_free_(bufs_.size(), true) {
    th_ = std::thread([this] { run(); });
}

Saver::~Saver() {
    {
        std::lock_guard<std::mutex> l(m_);
        stop_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
}

int Saver::take_buffer(int wait_ms) {
    std::unique_lock<std::mutex> l(m_);
    auto find = [&] { return std::find(buf_free_.begin(), buf_free_.end(), true); };
    if (wait_ms > 0) cv_.wait_for(l, std::chrono::milliseconds(wait_ms), [&] { return find() != buf_free_.end(); });
    const auto it = find();
    if (it == buf_free_.end()) return -1;
    *it = false;
    return (int)(it - buf_free_.begin());
}

void Saver::skip() {
    std::lock_guard<std::mutex> l(m_);
    ++st_.skipped;
}

void Saver::submit(SaveJob j) {
    {
        std::lock_guard<std::mutex> l(m_);
        ++pending_[j.slot];
        ++st_.points;
        q_.push_back(std::move(j));
    }
    cv_.notify_all();
}

void Saver::wait_slot(int slot) {
    std::unique_lock<std::mutex> l(m_);
    cv_.wait(l, [&] { auto it = pending_.find(slot); return it == pending_.end() || it->second == 0; });
}

void Saver::wait_slot_rows(int slot, int64_t row) {
    std::unique_lock<std::mutex> l(m_);
    cv_.wait(l, [&] {
        if (run_slot_ == slot && run_pos_ > row) return false;
        for (const auto& j : q_) if (j.slot == slot && (int64_t)j.tokens.size() > row) return false;
        return true;
    });
}

void Saver::drop(const Owner& who) {
    std::unique_lock<std::mutex> l(m_);
    for (auto it = q_.begin(); it != q_.end();) {
        if (it->who != who) { ++it; continue; }
        if (it->buf >= 0) buf_free_[(size_t)it->buf] = true;
        --pending_[it->slot];
        it = q_.erase(it);
    }
    if (run_slot_ >= 0 && run_who_ == who) {
        break_off_ = true;
        cv_.wait(l, [&] { return run_slot_ < 0 || run_who_ != who; });
    }
    l.unlock();
    cv_.notify_all();
}

void Saver::wipe_buffers() {
    std::lock_guard<std::mutex> l(m_);
    for (size_t i = 0; i < bufs_.size(); ++i) if (buf_free_[i]) std::memset(bufs_[i], 0, (size_t)geo_.state_bytes());
}

void Saver::wait_idle() {
    std::unique_lock<std::mutex> l(m_);
    cv_.wait(l, [&] { for (const auto& [s, n] : pending_) if (n) return false; return true; });
}

bool Saver::idle() const {
    std::lock_guard<std::mutex> l(m_);
    for (const auto& [s, n] : pending_) if (n) return false;
    return true;
}

SaverStats Saver::stats() const {
    std::lock_guard<std::mutex> l(m_);
    return st_;
}

void Saver::count_restore(int64_t tokens) {
    std::lock_guard<std::mutex> l(m_);
    ++st_.restores;
    st_.restored_tokens += (uint64_t)tokens;
}

void Saver::count_point_ms(double ms) {
    std::lock_guard<std::mutex> l(m_);
    st_.point_ms += ms;
}

void Saver::run() {
    for (;;) {
        SaveJob j;
        {
            std::unique_lock<std::mutex> l(m_);
            cv_.wait(l, [&] { return stop_ || !q_.empty(); });
            if (q_.empty()) return;   // stop_ and nothing left
            j = std::move(q_.front());
            q_.pop_front();
            run_slot_ = j.slot;
            run_pos_ = (int64_t)j.tokens.size();
            run_who_ = j.who;
            break_off_ = false;
        }
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        bool ok, broken_off;
        {
            std::lock_guard<std::mutex> io(io_);
            ok = !break_off_ && save(j, err);
            broken_off = !ok && break_off_;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        {
            std::lock_guard<std::mutex> l(m_);
            if (j.buf >= 0) buf_free_[(size_t)j.buf] = true;
            --pending_[j.slot];
            run_slot_ = -1;
            st_.write_ms += ms;
            if (!ok && !broken_off) { ++st_.failed; st_.last_error = err; }
        }
        if (!ok && !broken_off) std::fprintf(stderr, "[ckpt] save at %zu failed: %s\n", j.tokens.size(), err.c_str());
        cv_.notify_all();
    }
}

bool Saver::save(SaveJob& j, std::string& err) {
    const int64_t pos = (int64_t)j.tokens.size();
    if (pos <= 0 || j.buf < 0) { err = "empty save point"; return false; }
    if (j.ready && !j.ready(err)) return false;
    const uint8_t* src = bufs_[(size_t)j.buf];
    const uint64_t sb = geo_.state_bytes();
    PayloadFn state = [src, sb](uint64_t off, void* dst, size_t n, std::string& e) {
        if (off + n > sb) { e = "state offset out of range"; return false; }
        std::memcpy(dst, src + off, n);
        return true;
    };
    const RowSource rows_of = [this, &j](int l, int p, int64_t r0, int64_t n, void* dst, std::string& er) {
        if (break_off_) { er = "forgotten"; return false; }
        return j.rows(l, p, r0, n, dst, er);
    };
    Error e = Error::none;
    bool ok = false;
    bool wrote_node = false, wrote_state = false;
    int64_t rows = 0;
    Id128 out;
    for (int attempt = 0; attempt < 2; ++attempt) {
        const Match m = store_.find(j.tokens.data(), pos, pos);
        if (m.pos == pos) {
            out = m.node;
            store_.mark(out, j.who);
            if (m.state_pos == pos) { ok = true; break; }
            ok = store_.add_state(m.node, state, err, &e);
            wrote_state = ok;
        } else {
            ok = store_.add_node(m.node, m.pos, j.tokens.data(), pos, j.kind,
                                 kv_payload_from_rows(geo_, m.pos, pos, rows_of), &state, out, err, &e, j.who);
            wrote_node = wrote_state = ok;
            rows = pos - m.pos;
        }
        if (ok || e != Error::storage || attempt) break;
        // disk full or below the free-space floor: make room (a quarter of the pool) and try once more
        const uint64_t total = store_.total_bytes();
        const uint64_t freed = store_.evict(total - total / 4);
        std::lock_guard<std::mutex> l(m_);
        st_.evicted_bytes += freed;
        if (!freed) break;
    }
    if (!ok) return false;
    store_.touch(out);
    const int thinned = store_.thin(opt_.rule);
    const uint64_t freed = store_.evict(opt_.pool_bytes);
    std::lock_guard<std::mutex> l(m_);
    st_.nodes += wrote_node;
    st_.states += wrote_state;
    if (wrote_node) st_.bytes += geo_.kv_payload_bytes(rows);
    if (wrote_state) st_.bytes += sb;
    st_.thinned += (uint64_t)thinned;
    st_.evicted_bytes += freed;
    return true;
}

}  // namespace strata::nemochonk::ckpt
