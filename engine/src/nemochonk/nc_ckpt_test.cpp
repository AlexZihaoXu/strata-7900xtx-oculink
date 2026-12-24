// engine/src/nemochonk/nc_ckpt_test.cpp - CPU tests of the checkpoint files and store (nc_ckpt.hpp).
// Usage: nc_ckpt_test [scratch folder]   (default: $TMPDIR or /tmp). Creates and removes its own subfolder.
#include "nc_ckpt.hpp"
#include "nc_ckpt_splits.hpp"

#include "strata/core/conversation_file.hpp"   // session_hash64, to forge a header in one test

#include <cerrno>
#include <cmath>
#include <deque>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>
#include <chrono>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace strata::nemochonk::ckpt;
namespace fs = std::filesystem;

static int g_fail = 0, g_pass = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (c) ++g_pass;                                                                 \
        else { ++g_fail; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } \
    } while (0)

static uint8_t pattern(uint64_t seed, uint64_t i) {
    uint64_t x = (i + 1) * 0x9E3779B185EBCA87ull ^ seed * 0xC2B2AE3D27D4EB4Full;
    x ^= x >> 29;
    return (uint8_t)(x * 0xBF58476D1CE4E5B9ull >> 56);
}
static PayloadFn fill_with(uint64_t seed) {
    return [seed](uint64_t off, void* dst, size_t n, std::string&) {
        auto* d = static_cast<uint8_t*>(dst);
        for (size_t i = 0; i < n; ++i) d[i] = pattern(seed, off + i);
        return true;
    };
}
static bool payload_is(Reader& r, uint64_t seed, std::string& err) {
    const uint64_t n = r.info().payload_bytes;
    std::vector<uint8_t> buf(1 << 20);
    for (uint64_t off = 0; off < n; off += buf.size()) {
        const size_t c = (size_t)std::min<uint64_t>(buf.size(), n - off);
        if (!r.read_payload(off, buf.data(), c, err)) return false;
        for (size_t i = 0; i < c; ++i) if (buf[i] != pattern(seed, off + i)) { err = "byte differs at " + std::to_string(off + i); return false; }
    }
    return true;
}
static void flip(const std::string& path, uint64_t off) {
    const int fd = ::open(path.c_str(), O_RDWR);
    uint8_t b = 0;
    if (::pread(fd, &b, 1, (off_t)off) == 1) { b ^= 0x40; (void)!::pwrite(fd, &b, 1, (off_t)off); }
    ::close(fd);
}
static std::vector<std::string> listing(const std::string& dir) {
    std::vector<std::string> out;
    for (const auto& e : fs::directory_iterator(dir)) out.push_back(e.path().filename().string());
    return out;
}
static int count_suffix(const std::string& dir, const std::string& suffix) {
    int n = 0;
    for (const auto& f : listing(dir)) if (f.size() >= suffix.size() && f.compare(f.size() - suffix.size(), suffix.size(), suffix) == 0) ++n;
    return n;
}
static Geometry small_geo() {
    Geometry g;
    g.dsa_layers = 2;
    g.kv_parts = {34, 34, 16};
    g.gdp_layers = 2;
    g.gdp_parts = {48, 96, 64, 4096};
    g.last_h_bytes = 32;
    return g;
}
static Identity ident(const std::string& bits, const Geometry& g) {
    IdentityFields f;
    f.model_fingerprint = 0x1234;
    f.backend = "hip";
    f.kv_type = "q8_0";
    f.layer_bits = bits;
    f.block_pattern = "GGDG";
    f.build = "test";
    f.geometry = g;
    return make_identity(f);
}

static void test_basics() {
    Id128 a{0x0123456789abcdefull, 0xfedcba9876543210ull}, b;
    CHECK(a.hex() == "fedcba98765432100123456789abcdef");
    CHECK(Id128::parse(a.hex(), b) && b == a);
    CHECK(!Id128::parse("xyz", b) && !Id128::parse(std::string(32, 'G'), b));

    std::vector<int32_t> t(1000);
    for (int i = 0; i < 1000; ++i) t[(size_t)i] = i * 7 % 263;
    PrefixHasher h;
    h.add(t.data(), 300);
    h.add(t.data() + 300, 700);
    CHECK(h.digest() == prefix_hash(t.data(), 1000));
    CHECK(prefix_hash(t.data(), 999) != prefix_hash(t.data(), 1000));
    PrefixHasher h2 = h;
    h2.add(t.data(), 1);
    CHECK(h2.digest() != h.digest() && h2.count() == 1001);

    // NemoChonk-Nano-95B-A7B numbers used in DESIGN.md
    Geometry g;
    CHECK(g.kv_token_bytes_per_layer() == 800);
    CHECK(g.kv_token_bytes() == 6400);
    CHECK(g.gdp_layer_bytes() == 887808);
    CHECK(g.state_bytes() == 28409856ull + 6144ull);
    CHECK(g.kv_payload_bytes(307200) == 1966080000ull);
    CHECK(g.kv_array_offset(10, 0, 0) == 0 && g.kv_array_offset(10, 0, 1) == 2720 && g.kv_array_offset(10, 1, 0) == 8000);
    CHECK(g.state_offset(1, 3) == 887808ull + 18432 + 55296 + 27648);

    // identity: every field matters
    const Geometry sg = small_geo();
    CHECK(ident("all:6", sg).hash == ident("all:6", sg).hash);
    CHECK(ident("all:6", sg).hash != ident("all:8", sg).hash);
    Geometry sg2 = sg;
    sg2.kv_parts[2] = 32;
    CHECK(ident("all:6", sg).hash != ident("all:6", sg2).hash);

    NodeMeta m;
    m.id = a; m.parent = Id128{5, 6}; m.pos0 = 10; m.pos1 = 13; m.prefix = Id128{7, 8}; m.created_unix = 99;
    m.kind = NodeKind::prompt; m.tokens = {1, 2, 3};
    NodeMeta m2;
    std::string err;
    CHECK(decode_node_meta(encode_node_meta(m), m2, err) && m2.tokens == m.tokens && m2.pos1 == 13 && m2.kind == NodeKind::prompt);
    auto bad = encode_node_meta(m);
    bad.pop_back();
    CHECK(!decode_node_meta(bad, m2, err));
    m.parent = Id128{};   // pos0 10 without parent
    CHECK(!decode_node_meta(encode_node_meta(m), m2, err));
}

static void test_file(const std::string& dir) {
    std::string err;
    uint64_t bytes = 0;
    const uint64_t idh = 0xabcdef;
    const std::vector<uint8_t> meta = {1, 2, 3, 4, 5};
    const uint64_t payload = (uint64_t)kBlockBytes * 2 + 12345;   // 3 blocks, the last one partial
    CHECK(write_file(dir, "f.bin", FileKind::kv, idh, meta, payload, fill_with(1), bytes, err));
    const std::string p = dir + "/f.bin";
    CHECK(bytes == fs::file_size(p));
    struct stat st {};
    CHECK(::stat(p.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
    Reader r;
    CHECK(r.open(p, idh, FileKind::kv, err));
    CHECK(r.meta() == meta && r.info().payload_bytes == payload && r.info().payload_off % kAlign == 0);
    CHECK(payload_is(r, 1, err));
    std::vector<uint8_t> s(100);
    CHECK(r.read_payload(kBlockBytes - 50, s.data(), 100, err));   // across a block edge
    bool same = true;
    for (int i = 0; i < 100; ++i) same = same && s[(size_t)i] == pattern(1, kBlockBytes - 50 + (uint64_t)i);
    CHECK(same);
    CHECK(!r.read_payload(payload - 10, s.data(), 11, err));
    r.close();

    // refusals: identity, kind
    Error e = Error::none;
    CHECK(!r.open(p, idh + 1, FileKind::kv, err, &e) && e == Error::invalid && err.find("identity") != std::string::npos);
    CHECK(!r.open(p, idh, FileKind::state, err, &e) && e == Error::invalid);

    // damage anywhere is found, at open or when the payload is read
    const uint64_t pay_off = kAlign;   // 64 + 5 + 8 rounds up to 4096
    const uint64_t table_off = pay_off + ((payload + 7) / 8) * 8;
    const std::vector<std::pair<const char*, uint64_t>> spots = {
        {"magic", 2}, {"version", 8}, {"identity", 17}, {"sizes", 33}, {"header hash", 60}, {"meta", 64 + 2},
        {"meta hash", 64 + 5 + 3}, {"payload block 0", pay_off + 10}, {"payload block 1", pay_off + kBlockBytes + 7},
        {"payload block 2", pay_off + 2ull * kBlockBytes + 12000}, {"block table", table_off + 9},
        {"table hash", table_off + 24 + 2}, {"end magic", table_off + 24 + 8 + 3}};
    for (const auto& [what, off] : spots) {
        CHECK(write_file(dir, "d.bin", FileKind::kv, idh, meta, payload, fill_with(1), bytes, err));
        flip(dir + "/d.bin", off);
        Reader d;
        const bool refused = !d.open(dir + "/d.bin", idh, FileKind::kv, err) || !d.verify_payload(err);
        if (!refused) std::fprintf(stderr, "  damage in %s not found\n", what);
        CHECK(refused);
    }
    // cut short and one byte too many
    CHECK(write_file(dir, "d.bin", FileKind::kv, idh, meta, payload, fill_with(1), bytes, err));
    CHECK(::truncate((dir + "/d.bin").c_str(), (off_t)(bytes - 1)) == 0);
    CHECK(!r.open(dir + "/d.bin", idh, FileKind::kv, err));
    CHECK(::truncate((dir + "/d.bin").c_str(), (off_t)(bytes + 1)) == 0);
    CHECK(!r.open(dir + "/d.bin", idh, FileKind::kv, err));
    // another format version, with a correct header hash: refused by version
    {
        CHECK(write_file(dir, "v.bin", FileKind::kv, idh, meta, 0, nullptr, bytes, err));
        const int fd = ::open((dir + "/v.bin").c_str(), O_RDWR);
        uint8_t h[64];
        CHECK(::pread(fd, h, 64, 0) == 64);
        const uint32_t v2 = kFormatVersion + 1;
        std::memcpy(h + 8, &v2, 4);
        const uint64_t hh = strata::core::session_hash64(h, 56, 0);
        std::memcpy(h + 56, &hh, 8);
        CHECK(::pwrite(fd, h, 64, 0) == 64);
        ::close(fd);
        CHECK(!r.open(dir + "/v.bin", idh, FileKind::kv, err) && err.find("version") != std::string::npos);
    }
    // links are refused
    CHECK(::symlink((dir + "/f.bin").c_str(), (dir + "/link.bin").c_str()) == 0);
    CHECK(!r.open(dir + "/link.bin", idh, FileKind::kv, err) && err.find("link") != std::string::npos);
    CHECK(::link((dir + "/f.bin").c_str(), (dir + "/hard.bin").c_str()) == 0);
    CHECK(!r.open(dir + "/f.bin", idh, FileKind::kv, err) && err.find("hard link") != std::string::npos);
    ::unlink((dir + "/hard.bin").c_str());
    CHECK(r.open(dir + "/f.bin", idh, FileKind::kv, err));
    r.close();

    // failures before the rename leave the old file and no temp file; after the rename the new file is there
    for (const char* step : {"write", "file_flush", "rename"}) {
        WriteOptions o;
        o.fault = [step](const char* s) { return std::strcmp(s, step) == 0 ? EIO : 0; };
        CHECK(!write_file(dir, "f.bin", FileKind::kv, idh, meta, payload, fill_with(2), bytes, err, &e, o));
        CHECK(count_suffix(dir, ".tmp") == 0);
        Reader k;
        CHECK(k.open(p, idh, FileKind::kv, err) && payload_is(k, 1, err));   // still the old content
    }
    {
        WriteOptions o;
        o.fault = [](const char* s) { return std::strcmp(s, "dir_flush") == 0 ? EIO : 0; };
        CHECK(!write_file(dir, "f.bin", FileKind::kv, idh, meta, payload, fill_with(2), bytes, err, &e, o));
        Reader k;
        CHECK(k.open(p, idh, FileKind::kv, err) && payload_is(k, 2, err));   // published, flush failed
    }
    {
        WriteOptions o;
        o.fault = [](const char* s) { return std::strcmp(s, "write") == 0 ? ENOSPC : 0; };
        CHECK(!write_file(dir, "g.bin", FileKind::kv, idh, meta, payload, fill_with(2), bytes, err, &e, o) && e == Error::storage);
        CHECK(!fs::exists(dir + "/g.bin") && count_suffix(dir, ".tmp") == 0);
    }
    {   // a source that fails
        PayloadFn bad = [](uint64_t off, void*, size_t, std::string& why) { if (off) { why = "gone"; return false; } return true; };
        CHECK(!write_file(dir, "g.bin", FileKind::kv, idh, meta, payload, bad, bytes, err, &e) && err.find("gone") != std::string::npos);
        CHECK(!fs::exists(dir + "/g.bin") && count_suffix(dir, ".tmp") == 0);
    }
    {   // free-space preflight
        WriteOptions o;
        o.min_free_bytes = UINT64_MAX / 2;
        CHECK(!write_file(dir, "g.bin", FileKind::kv, idh, meta, 10, fill_with(1), bytes, err, &e, o) && e == Error::storage);
    }
    CHECK(!write_file(dir, ".hidden", FileKind::kv, idh, meta, 0, nullptr, bytes, err));
    CHECK(!write_file(dir, "a/b", FileKind::kv, idh, meta, 0, nullptr, bytes, err));
}

// prompt tokens: shared prefix then branch-specific tokens
static std::vector<int32_t> toks(int n, int branch) {
    std::vector<int32_t> t((size_t)n);
    for (int i = 0; i < n; ++i) t[(size_t)i] = i < 100 ? i * 3 % 97 : (i * 11 + branch * 5) % 1009;
    return t;
}

static void test_store(const std::string& root) {
    const Geometry g = small_geo();
    const Identity id = ident("all:6", g);
    StoreOptions so;
    so.min_free_bytes = 0;
    std::string err;
    Store s;
    CHECK(s.open(root, id, g, so, err));
    struct stat st {};
    CHECK(::stat(root.c_str(), &st) == 0 && (st.st_mode & 0777) == 0700);
    {   // one server per folder
        Store s2;
        CHECK(!s2.open(root, id, g, so, err) && err.find("in use") != std::string::npos);
    }
    const auto tb = toks(400, 1), tc = toks(400, 2);   // equal for [0, 100)
    const PayloadFn st_a = fill_with(10), st_b = fill_with(11), st_c = fill_with(12), st_d = fill_with(13);
    Id128 A, B, C, D, X;
    CHECK(s.add_node(Id128{}, 0, tb.data(), 100, NodeKind::turn, fill_with(1), &st_a, A, err));
    CHECK(s.add_node(A, 100, tb.data(), 250, NodeKind::turn, fill_with(2), &st_b, B, err));
    CHECK(s.add_node(A, 100, tc.data(), 180, NodeKind::prompt, fill_with(3), &st_c, C, err));   // a branch
    CHECK(s.add_node(B, 250, tb.data(), 300, NodeKind::turn, fill_with(4), &st_d, D, err));
    CHECK(s.nodes().size() == 4);
    // refused: wrong parent end, parent chain with other tokens, position 0 with a parent
    CHECK(!s.add_node(A, 90, tb.data(), 120, NodeKind::turn, fill_with(5), nullptr, X, err));
    CHECK(!s.add_node(B, 250, tc.data(), 260, NodeKind::turn, fill_with(5), nullptr, X, err));
    CHECK(!s.add_node(A, 0, tb.data(), 10, NodeKind::turn, fill_with(5), nullptr, X, err));
    // the same prefix cut the same way is the same node and is not written again
    const int kv_files = count_suffix(s.dir(), ".kv");
    CHECK(s.add_node(A, 100, tb.data(), 250, NodeKind::turn, fill_with(9), nullptr, X, err) && X == B);
    CHECK(count_suffix(s.dir(), ".kv") == kv_files);

    // prefix matching
    Match m = s.find(tb.data(), 400, 399);
    CHECK(m.node == D && m.pos == 300 && m.state_node == D);
    m = s.find(tb.data(), 400, 299);
    CHECK(m.node == B && m.pos == 250);
    m = s.find(tc.data(), 400, 399);
    CHECK(m.node == C && m.pos == 180);
    auto td = tb;
    td[270] += 1;   // differs inside D's range
    m = s.find(td.data(), 400, 399);
    CHECK(m.node == B);
    td = tb;
    td[5] += 1;     // differs inside the root
    m = s.find(td.data(), 400, 399);
    CHECK(m.node.zero() && m.pos == 0);
    m = s.find(tb.data(), 99, 99);
    CHECK(m.node.zero());
    CHECK((s.chain(D) == std::vector<Id128>{A, B, D}));

    // contents read back
    Reader r;
    CHECK(s.open_kv(B, r, err) && r.info().payload_bytes == g.kv_payload_bytes(150) && payload_is(r, 2, err));
    CHECK(s.open_state(D, r, err) && r.info().payload_bytes == g.state_bytes() && payload_is(r, 13, err));
    r.close();

    // a state can be dropped (thinning): the match falls back to the nearest ancestor with one
    CHECK(s.drop_state(D, err));
    m = s.find(tb.data(), 400, 399);
    CHECK(m.node == D && m.state_node == B && m.state_pos == 250);
    CHECK(s.add_state(D, st_d, err));

    // reopen: the files are the index
    s.close();
    CHECK(s.open(root, id, g, so, err));
    CHECK(s.nodes().size() == 4 && s.invalid_files().empty());
    NodeInfo ni;
    CHECK(s.get(A, ni) && ni.children.size() == 2 && ni.has_state);
    CHECK(s.get(C, ni) && ni.meta.kind == NodeKind::prompt && ni.meta.pos0 == 100 && ni.meta.tokens.size() == 80);
    m = s.find(tb.data(), 400, 399);
    CHECK(m.node == D && m.state_node == D);

    // another identity (8-bit layers) sees nothing and leaves these files alone
    {
        s.close();
        Store o;
        CHECK(o.open(root, ident("all:8", g), g, so, err) && o.nodes().empty());
        o.close();
        CHECK(s.open(root, id, g, so, err) && s.nodes().size() == 4);
    }

    // branch independence: removing branch C keeps B and D intact
    CHECK(s.remove(C, err));
    CHECK(s.find(tc.data(), 400, 399).node == A);
    CHECK(s.open_kv(D, r, err) && payload_is(r, 4, err));
    r.close();

    // damage: payload bytes are found when read; metadata damage drops the node and its children at open
    const std::string b_kv = s.dir() + "/n-" + B.hex() + ".kv";
    flip(b_kv, kAlign + 3);
    CHECK(s.open_kv(B, r, err) && !r.verify_payload(err));
    r.close();
    flip(b_kv, kAlign + 3);   // repaired
    flip(b_kv, 64 + 40);      // metadata
    s.close();
    CHECK(s.open(root, id, g, so, err));
    CHECK(s.nodes().size() == 1 && s.invalid_files().size() >= 3);   // B bad, D orphan, D's state orphan
    m = s.find(tb.data(), 400, 399);
    CHECK(m.node == A && m.state_node == A);
    CHECK(count_suffix(s.dir(), ".kv") == 1 && count_suffix(s.dir(), ".st") == 1 && count_suffix(s.dir(), ".ow") == 1);   // the rest is gone
    s.close();
    CHECK(s.open(root, id, g, so, err) && s.nodes().size() == 1 && s.invalid_files().empty());
    CHECK(s.add_node(A, 100, tb.data(), 250, NodeKind::turn, fill_with(2), &st_b, X, err) && X == B);
    CHECK(s.add_node(B, 250, tb.data(), 300, NodeKind::turn, fill_with(4), &st_d, X, err) && X == D);

    // a crash in the middle of a save leaves only a temp file, which the next open removes
    const std::string vdir = s.dir();
    s.close();
    const pid_t pid = ::fork();
    if (pid == 0) {
        Store c;
        std::string e2;
        if (!c.open(root, id, g, so, e2)) ::_exit(2);
        PayloadFn dies = [](uint64_t off, void* d, size_t n, std::string&) {
            if (off >= kBlockBytes) ::_exit(0);   // killed mid-write
            std::memset(d, 7, n);
            return true;
        };
        const auto big = toks(300 + 30000, 1);
        Id128 out;
        c.add_node(Id128{} , 0, big.data(), 30000, NodeKind::turn, dies, nullptr, out, e2);   // 30000 x 168 B > 4 MiB
        ::_exit(3);
    }
    int status = 0;
    ::waitpid(pid, &status, 0);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(count_suffix(vdir, ".tmp") == 1);
    CHECK(s.open(root, id, g, so, err) && s.nodes().size() == 3);
    CHECK(count_suffix(s.dir(), ".tmp") == 0);

    // eviction: least recently used leaves first; pinned nodes and their ancestors stay
    CHECK(s.add_node(A, 100, tc.data(), 180, NodeKind::prompt, fill_with(3), &st_c, C, err));
    const uint64_t all = s.total_bytes();
    CHECK(s.pin(C, true, err));
    NodeInfo na, nc;
    CHECK(s.get(A, na) && s.get(C, nc));
    const uint64_t keep = na.kv_bytes + na.state_bytes + nc.kv_bytes + nc.state_bytes;
    const uint64_t freed = s.evict(keep);
    CHECK(freed == all - keep && s.total_bytes() == keep);
    CHECK(s.nodes().size() == 2 && s.get(C, nc) && nc.pinned);
    CHECK(s.evict(0) == 0);   // C is pinned, A has a child
    CHECK(s.pin(C, false, err));
    s.close();
    CHECK(s.open(root, id, g, so, err) && s.get(C, nc) && !nc.pinned);
    CHECK(s.evict(0) == keep && s.nodes().empty() && s.total_bytes() == 0);
    s.close();
}

// ---- whose they are (INF-21)

static Owner who(uint64_t i) { return Owner{0x1111 * i + 1, i}; }
static std::set<std::string> files_with(const std::string& dir, int32_t token) {   // the token's four bytes, anywhere
    std::set<std::string> out;
    for (const auto& f : listing(dir)) {
        std::FILE* fp = std::fopen((dir + "/" + f).c_str(), "rb");
        if (!fp) continue;
        std::vector<uint8_t> b((size_t)fs::file_size(dir + "/" + f));
        (void)!std::fread(b.data(), 1, b.size(), fp);
        std::fclose(fp);
        const auto* t = reinterpret_cast<const uint8_t*>(&token);
        if (std::search(b.begin(), b.end(), t, t + 4) != b.end()) out.insert(f);
    }
    return out;
}

static void test_forget(const std::string& root) {
    const Geometry g = small_geo();
    const Identity id = ident("all:6", g);
    StoreOptions so;
    so.min_free_bytes = 0;
    std::string err;
    Forgotten f;
    Store s;
    CHECK(s.open(root, id, g, so, err));
    // three chats with one beginning; the second is also a branch of the first
    auto a = toks(400, 1), b = a, c = toks(400, 2);
    for (size_t i = 100; i < 400; ++i) a[i] = 700001;
    for (size_t i = 0; i < 400; ++i) b[i] = i < 200 ? a[i] : 700002;
    for (size_t i = 100; i < 400; ++i) c[i] = 700003;
    const PayloadFn st = fill_with(10);
    Id128 S, A1, A2, B1, C1, X;
    CHECK(s.add_node({}, 0, a.data(), 100, NodeKind::shared, fill_with(1), &st, S, err, nullptr, who(1)));
    CHECK(s.add_node(S, 100, a.data(), 200, NodeKind::turn, fill_with(1), &st, A1, err, nullptr, who(1)));
    CHECK(s.add_node(A1, 200, a.data(), 300, NodeKind::turn, fill_with(1), &st, A2, err, nullptr, who(1)));
    CHECK(s.add_node(A1, 200, b.data(), 300, NodeKind::turn, fill_with(1), &st, B1, err, nullptr, who(2)));
    CHECK(s.add_node(S, 100, c.data(), 300, NodeKind::turn, fill_with(1), &st, C1, err, nullptr, who(3)));
    NodeInfo ni;
    CHECK(s.get(S, ni) && ni.marks.empty());                     // said at the deepest points only
    CHECK(s.get(A2, ni) && ni.marks == std::vector<Owner>{who(1)});
    CHECK(count_suffix(s.dir(), ".ow") == 3);
    CHECK(files_with(s.dir(), 700001).size() == 2);
    CHECK(s.forget(who(9), f, err) && f.nodes == 0 && s.nodes().size() == 5);      // nobody knows it
    CHECK(!s.forget(Owner{}, f, err));
    CHECK(s.forget(who(1), f, err) && f.nodes == 1 && f.bytes > 0 && s.nodes().size() == 4);
    CHECK(files_with(s.dir(), 700001).size() == 1);              // what the branch has too stays with it
    CHECK(s.find(b.data(), 400, 399).pos == 300 && s.find(a.data(), 400, 399).pos == 200);
    CHECK(s.forget(who(1), f, err) && f.nodes == 0);             // twice
    CHECK(s.forget(who(2), f, err) && f.nodes == 2 && files_with(s.dir(), 700001).empty() && files_with(s.dir(), 700002).empty());
    CHECK(s.get(S, ni) && s.nodes().size() == 2);
    // the same after a restart: the files say it
    s.close();
    CHECK(s.open(root, id, g, so, err) && s.nodes().size() == 2 && s.invalid_files().empty());
    CHECK(s.forget(who(3), f, err) && f.nodes == 2 && s.nodes().empty() && listing(s.dir()) == std::vector<std::string>{"identity.txt"});

    // what is pushed out passes its marks up: the beginning still knows them
    CHECK(s.add_node({}, 0, a.data(), 100, NodeKind::shared, fill_with(1), &st, S, err, nullptr, who(1)));
    CHECK(s.add_node(S, 100, a.data(), 200, NodeKind::turn, fill_with(1), &st, A1, err, nullptr, who(1)));
    CHECK(s.add_node(S, 100, c.data(), 300, NodeKind::turn, fill_with(1), &st, C1, err));   // nobody's
    CHECK(s.get(A1, ni));
    CHECK(s.evict(s.total_bytes() - 1) > 0 && s.nodes().size() == 2 && s.get(S, ni) && ni.marks == std::vector<Owner>{who(1)});
    CHECK(s.forget(who(1), f, err) && f.nodes == 0 && s.get(S, ni) && ni.marks.empty());
    s.close();
    CHECK(s.open(root, id, g, so, err) && s.nodes().size() == 2);                  // nobody's stays, with what is above it
    CHECK(s.evict(0) > 0 && s.nodes().empty());

    // a beginning that very many share: the newest are remembered, and it never stays for one that isn't
    CHECK(s.add_node({}, 0, a.data(), 100, NodeKind::shared, fill_with(1), &st, S, err, nullptr, who(1)));
    const int many = (int)kMaxMarks + 200;
    for (int i = 2; i <= many; ++i) CHECK(s.mark(S, who((uint64_t)i)));
    CHECK(s.get(S, ni) && ni.marks.size() == kMaxMarks && ni.marks.back() == who((uint64_t)many));
    s.close();
    CHECK(s.open(root, id, g, so, err) && s.get(S, ni) && ni.marks.size() == kMaxMarks);
    for (int i = 1; i <= many; ++i) CHECK(s.forget(who((uint64_t)i), f, err) && s.nodes().size() == (i < many ? 1u : 0u));

    // a save that didn't finish: a node without a mark is nobody's business and goes
    CHECK(s.add_node({}, 0, a.data(), 100, NodeKind::turn, fill_with(1), &st, S, err, nullptr, who(1)));
    ::unlink((s.dir() + "/n-" + S.hex() + ".ow").c_str());
    s.close();
    CHECK(s.open(root, id, g, so, err) && s.nodes().empty() && count_suffix(s.dir(), ".kv") == 0 && count_suffix(s.dir(), ".st") == 0);
    CHECK(s.add_node({}, 0, a.data(), 100, NodeKind::turn, fill_with(1), &st, S, err, nullptr, who(1)));
    flip(s.dir() + "/n-" + S.hex() + ".ow", 45);                 // a damaged mark counts as none
    s.close();
    CHECK(s.open(root, id, g, so, err) && s.nodes().empty() && count_suffix(s.dir(), ".ow") == 0);

    // files that can't be removed: it says so, also after nothing is left in memory, until they are gone
    int fail = 0;
    so.fault = [&](const char* step) { return std::string(step) == "unlink" && fail > 0 ? (--fail, EIO) : 0; };
    s.close();
    CHECK(s.open(root, id, g, so, err));
    CHECK(s.add_node({}, 0, a.data(), 100, NodeKind::turn, fill_with(1), &st, S, err, nullptr, who(1)));
    fail = 100;
    CHECK(!s.forget(who(1), f, err) && s.nodes().empty() && count_suffix(s.dir(), ".kv") == 1);
    CHECK(!s.forget(who(1), f, err));
    CHECK(!s.forget(who(5), f, err));
    fail = 0;
    CHECK(s.forget(who(1), f, err) && listing(s.dir()).size() == 1);
    // and one whose name is used again by another one meanwhile isn't removed afterwards
    CHECK(s.add_node({}, 0, a.data(), 100, NodeKind::turn, fill_with(1), &st, S, err, nullptr, who(1)));
    fail = 100;
    CHECK(!s.forget(who(1), f, err));
    fail = 0;
    CHECK(s.add_node({}, 0, a.data(), 100, NodeKind::turn, fill_with(1), &st, X, err, nullptr, who(2)) && X == S);
    CHECK(s.forget(who(1), f, err) && s.nodes().size() == 1 && count_suffix(s.dir(), ".kv") == 1 && count_suffix(s.dir(), ".st") == 1);
    so.fault = nullptr;

    // the stores of other builds and settings go when asked, and nothing else does
    s.close();
    const std::string mine = root + "/keep-me", other = root + "/v1-00000000000000ab";
    fs::create_directory(mine);
    fs::create_directory(other);
    { std::FILE* fp = std::fopen((other + "/n-" + std::string(32, 'a') + ".kv").c_str(), "w"); std::fclose(fp); }
    CHECK(s.open(root, id, g, so, err) && fs::exists(other));
    s.close();
    so.remove_others = true;
    CHECK(s.open(root, id, g, so, err) && !fs::exists(other) && fs::exists(mine) && s.nodes().size() == 1);
    s.close();
    CHECK(s.open(root, ident("all:8", g), g, so, err) && s.nodes().empty());
    int stores = 0;
    for (const auto& n : listing(root)) stores += n[0] == 'v';
    CHECK(stores == 1);
    s.close();
}

// Chats that grow, are cut, branched, saved, pushed out and forgotten in any order, with steps that fail and restarts. What
// is on the disk is always the text of somebody who is still there, and forgetting one costs nobody else a token.
static void test_forget_random(const std::string& root) {
    const Geometry g = small_geo();
    const Identity id = ident("all:6", g);
    std::mt19937_64 rng(11);
    fs::create_directory(root);
    int forgotten = 0, removed = 0, faults = 0, retried = 0;
    for (int round = 0; round < 60; ++round) {
        const std::string dir = root + "/" + std::to_string(round);
        StoreOptions so;
        so.min_free_bytes = 0;
        so.durable = round % 10 == 0;
        double p = 0;
        so.fault = [&](const char*) { if (p > 0 && std::uniform_real_distribution<>(0, 1)(rng) < p) { ++faults; return EIO; } return 0; };
        std::string err;
        Store s;
        CHECK(s.open(dir, id, g, so, err));
        struct Chat { Owner who; std::vector<int32_t> text; std::vector<std::vector<int32_t>> saved; };
        std::vector<Chat> chats;
        uint64_t next = 1;
        const auto start = toks(40, 1);
        auto begins = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) { return a.size() <= b.size() && std::equal(a.begin(), a.end(), b.begin()); };
        auto save = [&](Chat& c) {   // as Saver::save
            const PayloadFn st = fill_with(3);
            const int64_t pos = (int64_t)c.text.size();
            const Match m = s.find(c.text.data(), pos, pos);
            Id128 out;
            std::string e;
            bool ok;
            if (m.pos == pos) { s.mark(m.node, c.who); ok = m.state_pos == pos || s.add_state(m.node, st, e); out = m.node; }
            else ok = s.add_node(m.node, m.pos, c.text.data(), pos, pos == 40 ? NodeKind::shared : rng() % 2 ? NodeKind::turn : NodeKind::chunk, fill_with(4), &st, out, e, nullptr, c.who);
            // also one that failed half-way can have left something
            c.saved.push_back(c.text);
            if (ok) s.touch(out);
        };
        for (int step = 0; step < 150; ++step) {
            p = round % 3 ? 0 : 0.05;
            const int op = (int)(rng() % 20);
            if (chats.size() < 2 || op == 0) {
                chats.push_back({rng() % 6 ? who(next) : Owner{}, start, {}});
                ++next;
                if (rng() % 2) save(chats.back());
            } else if (op == 1 && chats.size() < 12) {
                Chat c = chats[rng() % chats.size()];
                c.who = who(next++);
                c.saved.clear();
                c.text.resize(1 + rng() % c.text.size());
                chats.push_back(std::move(c));
            } else if (op < 12) {
                Chat& c = chats[rng() % chats.size()];
                if (rng() % 4 == 0) c.text.resize(1 + rng() % c.text.size());
                for (int k = 1 + (int)(rng() % 60); k > 0; --k) c.text.push_back(100000 * (int32_t)next + (int32_t)(rng() % 1000));
                ++next;
                save(c);
            } else if (op == 12) {
                ThinRule r;
                r.turn_points = 2; r.band = 32; r.per_band = 2; r.supersede = 100; r.keep_superseded = 1;
                s.thin(r);
            } else if (op == 13) {
                s.evict(s.total_bytes() * (rng() % 4) / 4);
            } else if (op == 14) {
                p = 0;
                s.close();
                CHECK(s.open(dir, id, g, so, err));
            } else if (op < 18) {
                const size_t k = rng() % chats.size();
                const Chat gone = chats[k];
                if (gone.who.zero()) continue;   // nobody's: it stays until it is pushed out
                chats.erase(chats.begin() + (long)k);
                // How far each of the others gets with the points of those who stay.
                auto text_of = [&](const Id128& n) {
                    std::vector<int32_t> text;
                    NodeInfo ni;
                    for (const Id128& c : s.chain(n)) { CHECK(s.get(c, ni)); text.insert(text.end(), ni.meta.tokens.begin(), ni.meta.tokens.end()); }
                    return text;
                };
                auto known = [&](const std::vector<int32_t>& text) {
                    for (const auto& c : chats) for (const auto& t : c.saved) if (begins(text, t)) return true;
                    return false;
                };
                std::set<Id128> needed;
                for (const Id128& n : s.nodes()) {
                    NodeInfo ni;
                    CHECK(s.get(n, ni));
                    for (const Owner& o : ni.marks) if (o != gone.who) for (const Id128& c : s.chain(n)) needed.insert(c);
                }
                std::vector<int64_t> had;
                for (const auto& c : chats) {
                    const auto way = s.chain(s.find(c.text.data(), (int64_t)c.text.size(), (int64_t)c.text.size()).node);
                    int64_t pos = 0;
                    for (const Id128& n : way) if (needed.count(n)) pos = (int64_t)text_of(n).size();
                    had.push_back(pos);
                }
                Forgotten f;
                int tries = 1;
                for (; !s.forget(gone.who, f, err); ++tries) {
                    if (tries > 3) p = 0;
                    if (rng() % 3 == 0) { const double q = p; p = 0; s.close(); CHECK(s.open(dir, id, g, so, err)); p = q; }   // a crash in the middle
                    CHECK(tries < 50);
                }
                retried += tries > 1;
                p = 0;
                ++forgotten;
                removed += f.nodes;
                bool nobody_lost = true;
                if (tries == 1) for (size_t i = 0; i < chats.size(); ++i)
                    nobody_lost &= s.find(chats[i].text.data(), (int64_t)chats[i].text.size(), (int64_t)chats[i].text.size()).pos == had[i];
                CHECK(nobody_lost);
                for (int pass = 0; pass < 2; ++pass) {   // now, and after a restart
                    std::set<std::string> want{"identity.txt"};
                    bool all_known = true;
                    for (const Id128& n : s.nodes()) {
                        NodeInfo ni;
                        CHECK(s.get(n, ni));
                        all_known &= known(text_of(n));
                        want.insert("n-" + n.hex() + ".kv");
                        if (ni.has_state) want.insert("n-" + n.hex() + ".st");
                        if (!ni.marks.empty()) want.insert("n-" + n.hex() + ".ow");
                        CHECK(!ni.children.empty() || !ni.marks.empty());
                    }
                    CHECK(all_known);
                    const auto have = listing(s.dir());
                    std::set<std::string> extra;
                    for (const auto& x : have) if (!want.count(x)) extra.insert(x);
                    CHECK(extra.empty());                        // no file that memory doesn't know
                    if (!extra.empty()) std::fprintf(stderr, "round %d step %d pass %d: %s\n", round, step, pass, extra.begin()->c_str());
                    if (pass) break;
                    s.close();
                    CHECK(s.open(dir, id, g, so, err));
                }
            }
        }
        s.close();
        fs::remove_all(dir);
    }
    CHECK(forgotten > 500 && removed > 500 && faults > 50 && retried > 5);
    std::printf("forgotten: %d chats, %d points removed; %d steps failed on purpose, %d had to be repeated\n", forgotten, removed, faults, retried);
}

// Saves of a forgotten conversation that wait or run: none ends afterwards, and those of others do.
static void test_drop(const std::string& root) {
    const Geometry g = small_geo();
    StoreOptions so;
    so.min_free_bytes = 0;
    so.durable = false;
    std::string err;
    const uint64_t sb = g.state_bytes();
    std::mt19937_64 rng(3);
    int broken_off = 0;
    for (int round = 0; round < 120; ++round) {
        Store s;
        CHECK(s.open(root, ident("all:6", g), g, so, err));
        std::vector<std::vector<uint8_t>> mem(6, std::vector<uint8_t>(sb, 0xEE));
        std::vector<uint8_t*> bufs;
        for (auto& m : mem) bufs.push_back(m.data());
        Forgotten f;
        {
            Saver sv(s, g, SaverOptions{}, bufs);
            std::atomic<int> running{0};
            auto point = [&](int slot, int branch, const Owner& o) {
                const int b = sv.take_buffer(1000);
                CHECK(b >= 0);
                SaveJob j;
                j.slot = slot; j.kind = NodeKind::turn; j.buf = b; j.who = o;
                j.tokens = toks(200, 0);
                for (int i = 0; i < 300; ++i) j.tokens.push_back(800000 + branch);
                j.rows = [&running](int, int, int64_t, int64_t n, void* d, std::string&) { ++running; std::this_thread::sleep_for(std::chrono::microseconds(100)); std::memset(d, 1, 16 * (size_t)n); return true; };
                sv.submit(std::move(j));
            };
            const int first = (int)(rng() % 3);
            for (int i = 0; i < 5; ++i) point(i, i, who(1 + (uint64_t)((i + first) % 3)));
            for (const int at = (int)(rng() % 20); running < at;) std::this_thread::yield();
            sv.drop(who(1));
            { auto hold = sv.hold(); CHECK(s.forget(who(1), f, err)); }
            sv.wait_idle();
            for (int i = 0; i < 5; ++i) CHECK(files_with(s.dir(), 800000 + i).size() == ((i + first) % 3 ? 1u : 0u));
            CHECK(sv.stats().failed == 0);
            broken_off += f.nodes == 0;
            for (int i = 0; i < 6; ++i) CHECK(sv.take_buffer() >= 0);   // each came back
        }
        CHECK(s.forget(who(2), f, err) && s.forget(who(3), f, err) && s.nodes().empty());
        s.close();
    }
    CHECK(broken_off > 5 && broken_off < 115);
}

// Real NemoChonk sizes: a 300-token node and a 27.1 MiB state (7 hash blocks), written and read back.
static void test_real_sizes(const std::string& root) {
    const Geometry g;
    const Identity id = ident("all:6", g);
    StoreOptions so;
    so.min_free_bytes = 0;
    so.durable = false;
    std::string err;
    Store s;
    CHECK(s.open(root, id, g, so, err));
    const auto t = toks(300, 0);
    const PayloadFn st = fill_with(77);
    Id128 a;
    CHECK(s.add_node(Id128{}, 0, t.data(), 300, NodeKind::turn, fill_with(76), &st, a, err));
    NodeInfo ni;
    CHECK(s.get(a, ni) && ni.has_state);
    Reader r;
    CHECK(s.open_kv(a, r, err) && r.info().payload_bytes == 300ull * 6400 && payload_is(r, 76, err));
    CHECK(s.open_state(a, r, err) && r.info().payload_bytes == 28416000ull && payload_is(r, 77, err));
    std::printf("real sizes: node file %llu B for 300 tokens, state file %llu B\n", (unsigned long long)ni.kv_bytes,
                (unsigned long long)ni.state_bytes);
    r.close();
    CHECK(s.evict(0) == ni.kv_bytes + ni.state_bytes);
    s.close();
}

// A fake slot: host arrays per (DSA layer, part), as the engine's KV arrays hold them on the GPU. Saved as a chain of
// three nodes through kv_payload_from_rows, loaded back from the start and from the middle of a node.
static void test_rows(const std::string& root) {
    const Geometry g;   // real sizes: rows of 272, 272 and 256 B do not divide the 4 MiB hash blocks
    const Identity id = ident("all:6", g);
    StoreOptions so;
    so.min_free_bytes = 0;
    so.durable = false;
    std::string err;
    Store s;
    CHECK(s.open(root, id, g, so, err));
    const int64_t N = 5000;
    const int P = (int)g.kv_parts.size();
    auto seed_of = [&](int l, int p) { return (uint64_t)(l * 10 + p + 100); };
    std::vector<std::vector<uint8_t>> slot((size_t)(g.dsa_layers * P));
    for (int l = 0; l < g.dsa_layers; ++l)
        for (int p = 0; p < P; ++p) {
            auto& a = slot[(size_t)(l * P + p)];
            a.resize((size_t)N * g.kv_parts[(size_t)p]);
            for (size_t i = 0; i < a.size(); ++i) a[i] = pattern(seed_of(l, p), i);
        }
    int64_t calls = 0;
    RowSource src = [&](int l, int p, int64_t r0, int64_t n, void* dst, std::string& e) {
        if (r0 < 0 || n <= 0 || r0 + n > N) { e = "row range"; return false; }
        const uint64_t row = g.kv_parts[(size_t)p];
        std::memcpy(dst, slot[(size_t)(l * P + p)].data() + (uint64_t)r0 * row, (size_t)((uint64_t)n * row));
        ++calls;
        return true;
    };
    const auto t = toks((int)N, 3);
    const PayloadFn st = fill_with(55);
    Id128 a, b, c;
    CHECK(s.add_node(Id128{}, 0, t.data(), 1500, NodeKind::turn, kv_payload_from_rows(g, 0, 1500, src), nullptr, a, err));
    CHECK(s.add_node(a, 1500, t.data(), 3700, NodeKind::turn, kv_payload_from_rows(g, 1500, 3700, src), nullptr, b, err));
    CHECK(s.add_node(b, 3700, t.data(), N, NodeKind::turn, kv_payload_from_rows(g, 3700, N, src), &st, c, err));
    CHECK(calls > 0);

    for (int64_t from : {(int64_t)0, (int64_t)2100, (int64_t)3700, (int64_t)4999}) {
        std::vector<std::vector<uint8_t>> back(slot.size());
        for (int l = 0; l < g.dsa_layers; ++l)
            for (int p = 0; p < P; ++p) back[(size_t)(l * P + p)].assign((size_t)N * g.kv_parts[(size_t)p], 0);
        RowSink sink = [&](int l, int p, int64_t r0, int64_t n, const void* s2, std::string& e) {
            if (r0 < from || r0 + n > N) { e = "row range"; return false; }
            const uint64_t row = g.kv_parts[(size_t)p];
            std::memcpy(back[(size_t)(l * P + p)].data() + (uint64_t)r0 * row, s2, (size_t)((uint64_t)n * row));
            return true;
        };
        uint64_t bytes = 0;
        CHECK(load_kv_rows(s, g, c, from, sink, err, &bytes));
        CHECK(bytes == (uint64_t)(N - from) * g.kv_token_bytes());
        bool same = true, untouched = true;
        for (int l = 0; l < g.dsa_layers; ++l)
            for (int p = 0; p < P; ++p) {
                const uint64_t row = g.kv_parts[(size_t)p], cut = (uint64_t)from * row;
                const auto& x = slot[(size_t)(l * P + p)];
                const auto& y = back[(size_t)(l * P + p)];
                same = same && std::equal(x.begin() + (std::ptrdiff_t)cut, x.end(), y.begin() + (std::ptrdiff_t)cut);
                for (uint64_t i = 0; i < cut && untouched; ++i) untouched = y[(size_t)i] == 0;
            }
        CHECK(same);
        CHECK(untouched);
    }
    // the state comes back in order
    uint64_t next = 0;
    bool ok_state = true;
    CHECK(load_state(s, c, [&](uint64_t off, const void* p, size_t n, std::string&) {
        const auto* b2 = static_cast<const uint8_t*>(p);
        ok_state = ok_state && off == next;
        for (size_t i = 0; i < n && ok_state; ++i) ok_state = b2[i] == pattern(55, off + i);
        next += n;
        return true;
    }, err));
    CHECK(ok_state && next == g.state_bytes());
    CHECK(!load_state(s, b, [](uint64_t, const void*, size_t, std::string&) { return true; }, err));   // b has none

    // load_parallel gives the same bytes. The sinks only note their copies; a copy runs when its buffer is about to be
    // reused or at the end (as an async GPU copy would), so a buffer overwritten too early shows up as wrong data.
    auto par = [&](const Id128& node, int64_t from, int threads, int nbuf, bool direct, bool with_state, LoadStats* ls,
                   std::vector<std::vector<uint8_t>>& back, std::vector<uint8_t>& stb, std::string& e) {
        back.assign(slot.size(), {});
        for (int l = 0; l < g.dsa_layers; ++l)
            for (int p = 0; p < P; ++p) back[(size_t)(l * P + p)].assign((size_t)N * g.kv_parts[(size_t)p], 0);
        stb.assign(g.state_bytes(), 0);
        std::vector<uint8_t*> bufs;
        for (int i = 0; i < nbuf; ++i) bufs.push_back(static_cast<uint8_t*>(std::aligned_alloc(kAlign, kBlockBytes)));
        struct Copy { uint8_t* dst; const uint8_t* src; size_t n; };
        std::vector<std::vector<Copy>> pending((size_t)nbuf);
        std::vector<int> state_of((size_t)nbuf, 0);   // 0 free, 1 filled (sinks may run), 2 copies recorded
        bool order_ok = true, range_ok = true;
        auto run = [&](int sl) { for (auto& c : pending[(size_t)sl]) std::memcpy(c.dst, c.src, c.n); pending[(size_t)sl].clear(); };
        ParallelLoad o;
        o.bufs = bufs;
        o.threads = threads;
        o.direct = direct;
        o.reuse = [&](int sl, std::string&) { order_ok &= state_of[(size_t)sl] == 2; run(sl); state_of[(size_t)sl] = 0; return true; };
        o.after = [&](int sl, std::string&) { order_ok &= state_of[(size_t)sl] != 2; state_of[(size_t)sl] = 2; return true; };
        ByteSink kv = [&](int l, int p, uint64_t dst, const void* src, size_t n, int sl, std::string& e2) {
            auto& a = back[(size_t)(l * P + p)];
            if (dst < (uint64_t)from * g.kv_parts[(size_t)p] || dst + n > a.size()) { range_ok = false; e2 = "range"; return false; }
            order_ok &= state_of[(size_t)sl] != 2;
            pending[(size_t)sl].push_back({a.data() + dst, static_cast<const uint8_t*>(src), n});
            return true;
        };
        StateSink sts = [&](uint64_t off, const void* src, size_t n, int sl, std::string& e2) {
            if (off + n > stb.size()) { range_ok = false; e2 = "range"; return false; }
            pending[(size_t)sl].push_back({stb.data() + off, static_cast<const uint8_t*>(src), n});
            return true;
        };
        int opened = 0;
        const bool r = load_parallel(s, g, node, from, kv, with_state ? &sts : nullptr, o, e, ls, [&] { ++opened; });
        for (int i = 0; i < nbuf; ++i) run(i);
        for (auto* b2 : bufs) std::free(b2);
        CHECK(order_ok && range_ok && opened == 1);
        return r;
    };
    for (int64_t from : {(int64_t)0, (int64_t)1499, (int64_t)2100, (int64_t)3700, (int64_t)4999})
        for (auto [threads, nbuf] : {std::pair{1, 1}, std::pair{1, 2}, std::pair{3, 3}, std::pair{4, 16}, std::pair{16, 5}})
            for (bool direct : {false, true}) {
                std::vector<std::vector<uint8_t>> back;
                std::vector<uint8_t> stb;
                LoadStats ls;
                CHECK(par(c, from, threads, nbuf, direct, true, &ls, back, stb, err));
                CHECK(ls.bytes_used == (uint64_t)(N - from) * g.kv_token_bytes() + g.state_bytes());
                CHECK(ls.files == (from >= 3700 ? 2 : from >= 1500 ? 3 : 4));
                bool same = true, untouched = true, st_ok = true;
                for (int l = 0; l < g.dsa_layers; ++l)
                    for (int p = 0; p < P; ++p) {
                        const uint64_t row = g.kv_parts[(size_t)p], cut = (uint64_t)from * row;
                        const auto& x = slot[(size_t)(l * P + p)];
                        const auto& y = back[(size_t)(l * P + p)];
                        same = same && std::equal(x.begin() + (std::ptrdiff_t)cut, x.end(), y.begin() + (std::ptrdiff_t)cut);
                        for (uint64_t i = 0; i < cut && untouched; ++i) untouched = y[(size_t)i] == 0;
                    }
                for (size_t i = 0; i < stb.size() && st_ok; ++i) st_ok = stb[i] == pattern(55, i);
                CHECK(same && untouched && st_ok);
            }
    // Slots of different sizes (--slot-ctx): what was saved from one goes byte for byte into a larger one and one that just
    // fits, also when that one saves it again; one that is too small refuses it, and no byte past a slot's end changes.
    {
        struct Sized {
            int64_t ctx;
            std::vector<std::vector<uint8_t>> kv;   // ctx rows and a guard
            std::vector<uint8_t> state;
        };
        constexpr size_t GUARD = 8192;
        auto sized = [&](int64_t ctx) {
            Sized x{ctx, std::vector<std::vector<uint8_t>>(slot.size()), std::vector<uint8_t>(g.state_bytes(), 0)};
            for (int l = 0; l < g.dsa_layers; ++l)
                for (int p = 0; p < P; ++p) x.kv[(size_t)(l * P + p)].assign((size_t)ctx * g.kv_parts[(size_t)p] + GUARD, 0xA5);
            return x;
        };
        auto load_into = [&](Sized& x, Store& from, const Id128& node, std::string& e) {
            std::vector<uint8_t*> bufs;
            for (int i = 0; i < 4; ++i) bufs.push_back(static_cast<uint8_t*>(std::aligned_alloc(kAlign, kBlockBytes)));
            ParallelLoad o;
            o.bufs = bufs;
            o.threads = 3;
            o.reuse = [](int, std::string&) { return true; };
            o.after = [](int, std::string&) { return true; };
            ByteSink kv = [&](int l, int p, uint64_t dst, const void* p2, size_t n, int, std::string& e2) {   // as the engine's
                if (dst + n > (uint64_t)x.ctx * g.kv_parts[(size_t)p]) { e2 = "KV rows past the end of the slot"; return false; }
                std::memcpy(x.kv[(size_t)(l * P + p)].data() + dst, p2, n);
                return true;
            };
            StateSink sts = [&](uint64_t off, const void* p2, size_t n, int, std::string& e2) {
                if (off + n > x.state.size()) { e2 = "state range"; return false; }
                std::memcpy(x.state.data() + off, p2, n);
                return true;
            };
            const bool r = load_parallel(from, g, node, 0, kv, &sts, o, e, nullptr, [] {});
            for (auto* b2 : bufs) std::free(b2);
            return r;
        };
        auto equal = [&](const Sized& x) {
            bool same = true;
            for (int l = 0; l < g.dsa_layers; ++l)
                for (int p = 0; p < P; ++p) {
                    const auto& want = slot[(size_t)(l * P + p)];
                    const auto& got = x.kv[(size_t)(l * P + p)];
                    same = same && std::equal(want.begin(), want.end(), got.begin());
                    for (size_t i = want.size(); i < got.size() && same; ++i) same = got[i] == 0xA5;
                }
            for (size_t i = 0; i < x.state.size() && same; ++i) same = x.state[i] == pattern(55, i);
            return same;
        };
        Sized small = sized(N), large = sized(2 * N + 7), tiny = sized(N - 1);
        CHECK(load_into(large, s, c, err) && equal(large));
        CHECK(load_into(small, s, c, err) && equal(small));
        err.clear();
        CHECK(!load_into(tiny, s, c, err) && err.find("past the end") != std::string::npos);
        bool guard = true;
        for (const auto& a2 : tiny.kv) for (size_t i = a2.size() - GUARD; i < a2.size() && guard; ++i) guard = a2[i] == 0xA5;
        CHECK(guard);
        // from the large one to disk and back into the small one
        Store s2;
        CHECK(s2.open(root + "2", id, g, so, err));
        RowSource from_large = [&](int l, int p, int64_t r0, int64_t n, void* dst, std::string& e) {
            if (r0 < 0 || r0 + n > large.ctx) { e = "row range"; return false; }
            const uint64_t row = g.kv_parts[(size_t)p];
            std::memcpy(dst, large.kv[(size_t)(l * P + p)].data() + (uint64_t)r0 * row, (size_t)((uint64_t)n * row));
            return true;
        };
        uint64_t at = 0;
        const PayloadFn state_large = [&](uint64_t off, void* dst, size_t n, std::string&) {
            std::memcpy(dst, large.state.data() + off, n);
            at += n;
            return true;
        };
        Id128 d;
        CHECK(s2.add_node(Id128{}, 0, t.data(), N, NodeKind::turn, kv_payload_from_rows(g, 0, N, from_large), &state_large, d, err));
        Sized again = sized(N);
        CHECK(load_into(again, s2, d, err) && equal(again) && at >= g.state_bytes());
        s2.close();
    }
    {   // no state asked: only rows; a node without a state file cannot give one
        std::vector<std::vector<uint8_t>> back;
        std::vector<uint8_t> stb;
        LoadStats ls;
        CHECK(par(b, 0, 4, 4, true, false, &ls, back, stb, err) && ls.bytes_used == 3700 * g.kv_token_bytes());
        CHECK(!par(b, 0, 4, 4, true, true, nullptr, back, stb, err));
    }
    // a damaged middle node stops the load with an error naming it
    uint64_t b_payload = 0;
    {
        Reader rb;
        CHECK(s.open_kv(b, rb, err));
        b_payload = rb.info().payload_off;   // its metadata (2,200 ids) pushes the payload past 4 KiB
    }
    flip(s.dir() + "/n-" + b.hex() + ".kv", b_payload + 5000);
    RowSink any = [](int, int, int64_t, int64_t, const void*, std::string&) { return true; };
    CHECK(!load_kv_rows(s, g, c, 0, any, err) && err.find(b.hex()) != std::string::npos);
    CHECK(load_kv_rows(s, g, c, 3700, any, err));   // rows only from c: b is not read
    for (bool direct : {false, true}) {
        std::vector<std::vector<uint8_t>> back;
        std::vector<uint8_t> stb;
        err.clear();
        CHECK(!par(c, 0, 4, 6, direct, true, nullptr, back, stb, err) && err.find(b.hex()) != std::string::npos &&
              err.find("checksum") != std::string::npos);
        CHECK(par(c, 3700, 4, 6, direct, true, nullptr, back, stb, err));
    }
    // a damaged state file is refused too
    {
        Reader rc;
        CHECK(s.open_state(c, rc, err));
        const uint64_t off = rc.info().payload_off + rc.info().payload_bytes - 3;
        rc.close();
        flip(s.dir() + "/n-" + c.hex() + ".st", off);
        std::vector<std::vector<uint8_t>> back;
        std::vector<uint8_t> stb;
        CHECK(!par(c, 3700, 2, 2, true, true, nullptr, back, stb, err) && err.find(".st") != std::string::npos);
        CHECK(par(c, 3700, 2, 2, true, false, nullptr, back, stb, err));
    }
    s.close();
}

// Saver::wait_slot_rows: only jobs that read rows at or past the given row hold it up.
static void test_wait_rows(const std::string& root) {
    const Geometry g = small_geo();
    const Identity id = ident("all:6", g);
    StoreOptions so;
    so.min_free_bytes = 0;
    so.durable = false;
    std::string err;
    Store s;
    CHECK(s.open(root, id, g, so, err));
    const uint64_t sb = g.state_bytes();
    std::vector<uint8_t> mem(sb, 7);
    const std::vector<int32_t> conv = toks(400, 9);
    RowSource rows = [&g](int, int p, int64_t, int64_t n, void* dst, std::string&) {
        std::memset(dst, 5, (size_t)((uint64_t)n * g.kv_parts[(size_t)p]));
        return true;
    };
    SaverOptions o;
    o.pool_bytes = 1ull << 40;
    Saver sv(s, g, o, {mem.data()});
    std::mutex gm;
    std::condition_variable gcv;
    bool go = false, started = false;
    const int b = sv.take_buffer();
    CHECK(b >= 0);
    SaveJob j;
    j.slot = 0; j.kind = NodeKind::chunk; j.buf = b;
    j.ready = [&](std::string&) {
        std::unique_lock<std::mutex> l(gm);
        started = true;
        gcv.notify_all();
        gcv.wait(l, [&] { return go; });
        return true;
    };
    j.rows = rows;
    j.tokens.assign(conv.begin(), conv.begin() + 300);
    sv.submit(std::move(j));
    {
        std::unique_lock<std::mutex> l(gm);
        gcv.wait(l, [&] { return started; });
    }
    sv.wait_slot_rows(0, 300);   // reads rows below 300 only: no wait
    sv.wait_slot_rows(1, 0);     // another slot: no wait
    std::atomic<bool> done{false};
    std::thread w([&] { sv.wait_slot_rows(0, 299); done = true; });
    CHECK(!sv.idle() && sv.take_buffer() < 0 && sv.take_buffer(30) < 0);   // the only buffer is in use
    std::atomic<int> late{-1};
    std::thread wb([&] { late = sv.take_buffer(20000); });                  // gets it as soon as it is free
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(!done);
    {
        std::lock_guard<std::mutex> l(gm);
        go = true;
    }
    gcv.notify_all();
    w.join();
    CHECK(done);
    sv.wait_slot(0);
    wb.join();
    CHECK(late == b && sv.idle() && sv.stats().failed == 0 && s.node_count() == 1);
}

// The background writer: save points in order, branches share their prefix, thinning, eviction, buffers.
static void test_saver(const std::string& root) {
    const Geometry g = small_geo();
    const Identity id = ident("all:6", g);
    StoreOptions so;
    so.min_free_bytes = 0;
    so.durable = false;
    std::string err;
    Store s;
    CHECK(s.open(root, id, g, so, err));
    const int P = (int)g.kv_parts.size();
    const int64_t N = 1000;
    // one "slot": KV rows by position; row content depends on the token and position, like a real cache
    std::vector<int32_t> conv = toks((int)N, 7);
    auto row_byte = [&](const std::vector<int32_t>& t, int l, int p, int64_t pos, uint64_t i) {
        return (uint8_t)(t[(size_t)pos] * 31 + l * 7 + p * 3 + (int)i + pos);
    };
    std::vector<int32_t> held;   // what the slot holds now
    auto rows_of = [&](std::vector<int32_t> t) {
        return RowSource([&g, t, row_byte](int l, int p, int64_t r0, int64_t n, void* dst, std::string& e) {
            const uint64_t row = g.kv_parts[(size_t)p];
            if (r0 < 0 || r0 + n > (int64_t)t.size()) { e = "rows past the slot"; return false; }
            uint8_t* d = static_cast<uint8_t*>(dst);
            for (int64_t r = r0; r < r0 + n; ++r)
                for (uint64_t i = 0; i < row; ++i) *d++ = row_byte(t, l, p, r, i);
            return true;
        });
    };
    const uint64_t sb = g.state_bytes();
    std::vector<std::vector<uint8_t>> mem(2, std::vector<uint8_t>(sb));
    SaverOptions o;
    o.pool_bytes = 1ull << 40;
    o.rule.turn_points = 1;   // 100 (turn) stays; d < 2000: cells of 500 tokens, the deepest state of each stays
    o.rule.band = 1000;
    o.rule.supersede = 100;   // the branch 250 -> 330 is superseded by the newer 450, the main chain is not
    auto state_of = [&](const std::vector<int32_t>& t) {   // a state that depends on every token
        std::vector<uint8_t> st(sb);
        const Id128 h = prefix_hash(t.data(), t.size());
        for (uint64_t i = 0; i < sb; ++i) st[i] = (uint8_t)((h.lo >> (8 * (i % 8))) + i);
        return st;
    };
    int readies = 0;
    {
        Saver sv(s, g, o, {mem[0].data(), mem[1].data()});
        auto point = [&](std::vector<int32_t> t, NodeKind k) {
            const int b = sv.take_buffer();
            if (b < 0) { sv.skip(); return false; }
            const auto st = state_of(t);
            std::memcpy(sv.buffer(b), st.data(), sb);
            SaveJob j;
            j.slot = 0; j.kind = k; j.buf = b;
            j.ready = [&](std::string&) { ++readies; return true; };
            j.rows = rows_of(t);
            j.tokens = std::move(t);
            sv.submit(std::move(j));
            return true;
        };
        auto pre = [&](int64_t n) { return std::vector<int32_t>(conv.begin(), conv.begin() + n); };
        CHECK(point(pre(100), NodeKind::turn));
        CHECK(point(pre(250), NodeKind::chunk));
        sv.wait_slot(0);
        CHECK(point(pre(400), NodeKind::chunk));
        sv.wait_slot(0);
        CHECK(point(pre(450), NodeKind::turn));
        sv.wait_idle();
        // a third buffer request while both are taken is skipped, not queued
        const int b0 = sv.take_buffer(), b1 = sv.take_buffer();
        CHECK(b0 >= 0 && b1 >= 0 && sv.take_buffer() < 0);
        sv.skip();
        CHECK(sv.stats().skipped == 1);
        // give them back by saving two more points (a branch from 250 and the same point again)
        std::vector<int32_t> br = pre(250);
        for (int i = 0; i < 80; ++i) br.push_back(5000 + i);
        {
            const auto st = state_of(br);
            std::memcpy(sv.buffer(b0), st.data(), sb);
            SaveJob j; j.slot = 1; j.kind = NodeKind::turn; j.buf = b0; j.rows = rows_of(br); j.tokens = br;
            sv.submit(std::move(j));
            const auto st2 = state_of(pre(450));
            std::memcpy(sv.buffer(b1), st2.data(), sb);
            SaveJob j2; j2.slot = 0; j2.kind = NodeKind::turn; j2.buf = b1; j2.rows = rows_of(pre(450)); j2.tokens = pre(450);
            sv.submit(std::move(j2));
        }
        sv.wait_idle();
        const SaverStats st = sv.stats();
        CHECK(st.failed == 0 && st.points == 6 && st.nodes == 5 && readies == 4);
        // chain 100 -> 250 -> 400 -> 450, branch 250 -> 330
        CHECK(s.node_count() == 5);
        Match m = s.find(conv.data(), N, N);
        CHECK(m.pos == 450 && m.state_pos == 450);
        m = s.find(br.data(), (int64_t)br.size(), (int64_t)br.size());
        CHECK(m.pos == 330 && m.state_pos == 330);
        // thinning on the main chain: keep 450 (own), turn 100, 400 (deepest in cell [0, 500)); drop chunk 250
        auto has_state_at = [&](const std::vector<int32_t>& t, int64_t pos) {
            const Match x = s.find(t.data(), pos, pos);
            return x.pos == pos && x.state_pos == pos;
        };
        CHECK(has_state_at(conv, 100) && has_state_at(conv, 400) && !has_state_at(conv, 250));
        CHECK(st.thinned == 1);
        // restore 330 on the branch: rows and state come back exactly
        bool rows_ok = true;
        RowSink sink = [&](int l, int p, int64_t r0, int64_t n, const void* src, std::string&) {
            const uint8_t* q = static_cast<const uint8_t*>(src);
            for (int64_t r = r0; r < r0 + n; ++r)
                for (uint64_t i = 0; i < g.kv_parts[(size_t)p]; ++i) rows_ok &= *q++ == row_byte(br, l, p, r, i);
            return true;
        };
        CHECK(load_kv_rows(s, g, m.node, 0, sink, err) && rows_ok);
        std::vector<uint8_t> back(sb);
        CHECK(load_state(s, m.state_node, [&](uint64_t off, const void* src, size_t n, std::string&) {
            std::memcpy(back.data() + off, src, n); return true; }, err));
        CHECK(back == state_of(br));
        (void)held;
        (void)P;
    }
    // eviction down to a small pool: the leaves go first, the shared prefix stays while a child needs it
    {
        o.pool_bytes = s.total_bytes() - 1;
        Saver sv(s, g, o, {mem[0].data()});
        std::vector<int32_t> t(conv.begin(), conv.begin() + 450);
        const int b = sv.take_buffer();
        const auto st = state_of(t);
        std::memcpy(sv.buffer(b), st.data(), sb);
        SaveJob j; j.slot = 0; j.kind = NodeKind::answer; j.buf = b; j.rows = rows_of(t); j.tokens = t;
        sv.submit(std::move(j));
        sv.wait_idle();
        CHECK(sv.stats().evicted_bytes > 0 && s.total_bytes() <= o.pool_bytes);
        for (const Id128& n : s.nodes()) {
            NodeInfo ni;
            CHECK(s.get(n, ni) && (ni.meta.pos0 == 0 || s.get(ni.meta.parent, ni)));   // no orphan
        }
    }
    // a failing row source fails the job and leaves no node; the buffer comes back
    {
        o.pool_bytes = 1ull << 40;
        Saver sv(s, g, o, {mem[0].data()});
        std::vector<int32_t> t(conv.begin(), conv.begin() + 900);
        const size_t before = s.node_count();
        const int b = sv.take_buffer();
        SaveJob j; j.slot = 3; j.kind = NodeKind::chunk; j.buf = b; j.tokens = t;
        j.rows = [](int, int, int64_t, int64_t, void*, std::string& e) { e = "gpu copy failed"; return false; };
        sv.submit(std::move(j));
        sv.wait_slot(3);
        CHECK(sv.stats().failed == 1 && sv.stats().last_error.find("gpu copy failed") != std::string::npos);
        CHECK(s.node_count() == before && sv.take_buffer() == b);
        CHECK(count_suffix(s.dir(), ".tmp") == 0);
    }
}

// ---- the keep rule (Store::thin) on small hand-made trees

static void test_thin(const std::string& root) {
    const Geometry g = small_geo();
    StoreOptions so;
    so.min_free_bytes = 0;
    so.durable = false;
    std::string err;
    Store s;
    CHECK(s.open(root, ident("all:6", g), g, so, err));
    const PayloadFn zero = [](uint64_t, void* d, size_t n, std::string&) { std::memset(d, 0, n); return true; };
    std::vector<int32_t> a = toks(4000, 1), b = toks(4000, 2);
    for (int i = 0; i < 300; ++i) b[(size_t)i] = a[(size_t)i];   // b shares a's first 300 tokens
    auto save = [&](const std::vector<int32_t>& t, int64_t pos, NodeKind k) {
        const Match m = s.find(t.data(), pos, pos);
        Id128 out;
        if (m.pos == pos) { out = m.node; if (m.state_pos != pos) CHECK(s.add_state(m.node, zero, err)); }
        else CHECK(s.add_node(m.node, m.pos, t.data(), pos, k, zero, &zero, out, err));
        s.touch(out);
        return out;
    };
    auto state_at = [&](const std::vector<int32_t>& t, int64_t pos) {
        const Match m = s.find(t.data(), pos, pos);
        return m.pos == pos && m.state_pos == pos;
    };
    ThinRule r;
    r.turn_points = 1;
    r.band = 100;
    r.per_band = 1;
    r.supersede = 150;
    r.keep_superseded = 1;
    // a: shared 300, then points every 100 up to 1500; turns at 900 and 1200
    save(a, 300, NodeKind::shared);
    for (int64_t p = 400; p <= 1500; p += 100) save(a, p, p == 900 || p == 1200 ? NodeKind::turn : NodeKind::message);
    s.thin(r);
    // tip 1500, d = 1500 - pos: d < 200 cells of 100 (1400, 1300); [200, 400) cells of 200 (1200 is in 1300's cell);
    // [400, 800) cells of 400 (1100); [800, 1600) cells of 800 (700); turn 1200 (the newest one); shared 300
    for (int64_t p : {300, 700, 1100, 1200, 1300, 1400, 1500}) CHECK(state_at(a, p));
    for (int64_t p : {400, 500, 600, 800, 900, 1000}) CHECK(!state_at(a, p));
    // b: a second session on the same shared start (one node, two children)
    const Id128 sh = s.find(a.data(), 300, 300).node;
    save(b, 300, NodeKind::shared);
    CHECK(s.find(b.data(), 300, 300).node == sh);
    save(b, 800, NodeKind::message);
    s.thin(r);
    NodeInfo ni;
    CHECK(s.get(sh, ni) && ni.children.size() == 2);
    CHECK(state_at(a, 1500) && state_at(a, 1300) && state_at(b, 800));   // the other session keeps its states
    // touching b's tip also marks the shared start as used: it is evicted only after both sessions
    NodeInfo t1, t2;
    CHECK(s.get(s.find(b.data(), 800, 800).node, t1) && s.get(sh, t2) && t2.use_seq == t1.use_seq);
    // branches of a after 1400 (a regenerated answer): a's tip 1500 has 100 own tokens, superseded by c
    std::vector<int32_t> c = a;
    for (size_t i = 1400; i < c.size(); ++i) c[i] = 70000 + (int32_t)i;
    save(c, 1550, NodeKind::message);
    s.thin(r);
    CHECK(state_at(a, 1500));                  // superseded, but the newest superseded tip keeps its own state
    std::vector<int32_t> d = a;
    for (size_t i = 1400; i < d.size(); ++i) d[i] = 80000 + (int32_t)i;
    save(d, 1700, NodeKind::message);
    s.thin(r);
    // tips by use: d 1700, c 1550 (superseded by d: 150 own tokens), a 1500 (superseded, the second one: dropped)
    CHECK(state_at(d, 1700) && state_at(c, 1550) && !state_at(a, 1500));
    CHECK(s.find(a.data(), 1500, 1500).pos == 1400);   // a's leaf 1400..1500 had no state left: removed
    // eviction: leaves by use; the shared start goes after everything that needs it
    const uint64_t before = s.total_bytes();
    s.evict(before - 1);
    CHECK(s.find(b.data(), 800, 800).pos == 300);   // b's tip was the least recently used leaf
    s.evict(0);
    CHECK(s.node_count() == 0);
}

// ---- simulated clients: the states the keep rule keeps, and the tokens a rollback re-reads (phase-2 rule vs new)

namespace sim {
constexpr int32_t BOS = 1, EOS = 2, INST = 3, INST_END = 4, TR = 7, TRE = 8, SYS = 17, SYS_END = 18, THINK = 34,
                  THINK_END = 35;
constexpr uint64_t kKvTok = 6400, kState = 28416000;   // NemoChonk-Nano-95B-A7B sizes

struct Msg { int role; int len; uint64_t seed; };   // role 0 user, 1 assistant, 2 tool results; len: content tokens
struct Conv { int sys = 0; uint64_t sys_seed = 1; std::vector<Msg> m; };

static int32_t word(uint64_t seed, uint64_t i) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + (i + 1) * 0xBF58476D1CE4E5B9ull;
    x ^= x >> 31; x *= 0x94D049BB133111EBull; x ^= x >> 29;
    return 1000 + (int32_t)(x % 100000);
}
static void put(std::vector<int32_t>& t, const Msg& m) {
    if (m.role == 0) t.push_back(INST);
    if (m.role == 2) t.push_back(TR);
    for (int i = 0; i < m.len; ++i) t.push_back(word(m.seed, (uint64_t)i));
    t.push_back(m.role == 0 ? INST_END : m.role == 1 ? EOS : TRE);
}
// The history as the client sends it (no generation suffix); `starts`: each message's first position.
static std::vector<int32_t> render(const Conv& c, std::vector<int64_t>* starts = nullptr) {
    std::vector<int32_t> t = {BOS, SYS};
    for (int i = 0; i < c.sys; ++i) t.push_back(word(c.sys_seed, (uint64_t)i));
    t.push_back(SYS_END);
    for (const Msg& m : c.m) {
        if (starts) starts->push_back((int64_t)t.size());
        put(t, m);
    }
    return t;
}
static std::vector<int32_t> prompt_of(const Conv& c) {   // reasoning "none": [THINK][/THINK] after a non-assistant end
    std::vector<int32_t> t = render(c);
    if (c.m.empty() || c.m.back().role != 1) { t.push_back(THINK); t.push_back(THINK_END); }
    return t;
}

struct Session {
    std::vector<int32_t> live;                         // what the slot holds
    std::deque<std::pair<int64_t, Id128>> ring;        // the prefix checkpoint ring (positions and prefix hashes)
    int64_t last_save = 0;
};

// The engine and server as far as save points go (nc_http_server.hpp, nc_engine.cu ckpt_*), with Saver::save
// done inline. New rule: new splits and Store::thin; phase-2 rule: its split and thin_states(32, 4, 16384).
struct Engine {
    Store& s;
    bool fresh;
    ThinRule rule;
    int chunk = 2048, max_chunk = 4096, min_piece = 2048, msgs = 0;   // the engine's defaults
    uint64_t points = 0;
    PayloadFn zero = [](uint64_t, void* d, size_t n, std::string&) { std::memset(d, 0, n); return true; };

    // mode 0: phase-2 rule; 1, 2, 4: new rule with that many states per doubling; 5: 4 per doubling and up to 4
    // message-start splits per request, 512 tokens apart
    Engine(Store& st, int mode) : s(st), fresh(mode > 0) {
        rule.per_band = mode == 5 ? 4 : std::max(1, mode);
        if (mode == 5) { msgs = 4; min_piece = 512; }
    }

    void point(Session& ss, const std::vector<int32_t>& t, int64_t pos, NodeKind k) {
        if (pos < 16 || pos == ss.last_save) return;
        ss.last_save = pos;
        ++points;
        std::string err;
        const Match m = s.find(t.data(), pos, pos);
        Id128 out;
        if (m.pos == pos) {
            out = m.node;
            if (m.state_pos != pos) CHECK(s.add_state(m.node, zero, err));
        } else {
            CHECK(s.add_node(m.node, m.pos, t.data(), pos, k, zero, &zero, out, err));
        }
        s.touch(out);
        if (fresh) s.thin(rule);
        else s.thin_states(out, 32, 4, 16384);
    }
    void ring_add(Session& ss, const std::vector<int32_t>& t, int64_t pos) {
        ss.ring.push_back({pos, prefix_hash(t.data(), (size_t)pos)});
        if (ss.ring.size() > 4) ss.ring.pop_front();
    }
    void forward(Session& ss, const std::vector<int32_t>& t, int64_t a, int64_t b) {   // ckpt_tick at inner chunk ends
        for (int64_t p = a; p < b;) {
            const int64_t q = std::min<int64_t>(b, p + max_chunk);
            if (q < b && q >= ss.last_save + chunk) point(ss, t, q, NodeKind::chunk);
            p = q;
        }
    }
    // One request. disk: tokens loaded from disk (0: none); prefill: tokens read.
    void request(Session& ss, const std::vector<int32_t>& prompt, const std::vector<int32_t>& answer,
                 int64_t* disk = nullptr, int64_t* prefill = nullptr) {
        const int64_t L = (int64_t)prompt.size(), max_match = L - 1;
        int64_t have = 0;
        if ((int64_t)ss.live.size() <= max_match && !ss.live.empty() &&
            std::equal(ss.live.begin(), ss.live.end(), prompt.begin())) {
            have = (int64_t)ss.live.size();
        } else {
            for (const auto& r : ss.ring)
                if (r.first <= max_match && r.first > have && prefix_hash(prompt.data(), (size_t)r.first) == r.second) have = r.first;
        }
        const Match m = s.find(prompt.data(), max_match, max_match);
        int64_t from_disk = 0;
        if (m.state_pos >= have + 64) {
            from_disk = have = m.state_pos;
            s.touch(m.node);
            if (m.state_node != m.node) s.touch(m.state_node);
        }
        if (disk) *disk = from_disk;
        if (prefill) *prefill = L - have;
        ss.last_save = std::min(ss.last_save, have);
        int64_t legacy = 0;
        for (int64_t i = L - 2; i > have; --i)
            if (prompt[(size_t)i] == INST_END || prompt[(size_t)i] == EOS) { legacy = i + 1; break; }
        const int64_t end_msg = (prompt[(size_t)L - 2] == THINK && prompt[(size_t)L - 1] == THINK_END) ? L - 2 : L;
        std::vector<std::pair<int, int>> splits;
        if (fresh) {
            const NcChatIds ci{EOS, INST, INST_END, TR, TRE, THINK, THINK_END};
            splits = nc_ckpt_splits(prompt.data(), (int)L, (int)have, ci, min_piece, msgs);
            if (legacy > have && legacy < L) {
                bool in = false;
                for (const auto& sp : splits) in |= sp.first == legacy;
                if (!in) splits.push_back({(int)legacy, prompt[(size_t)legacy - 1] == INST_END ? 1 : 6});
                std::sort(splits.begin(), splits.end());
            }
        } else if (legacy > have && legacy < L) {
            splits.push_back({(int)legacy, 0});
        }
        int64_t at = have;
        for (const auto& sp : splits) {
            forward(ss, prompt, at, sp.first);
            at = sp.first;
            point(ss, prompt, at, (NodeKind)sp.second);
            if (at == legacy || at == end_msg) ring_add(ss, prompt, at);
        }
        forward(ss, prompt, at, L);
        point(ss, prompt, L, NodeKind::prompt);
        ring_add(ss, prompt, L);
        std::vector<int32_t> live = prompt;
        for (int32_t x : answer) {
            live.push_back(x);
            if ((int64_t)live.size() >= ss.last_save + chunk) point(ss, live, (int64_t)live.size(), NodeKind::chunk);
        }
        point(ss, live, (int64_t)live.size(), NodeKind::answer);
        ring_add(ss, live, (int64_t)live.size());
        ss.live = std::move(live);
    }
};

struct Acc {
    int64_t worst = -1;
    double sum = 0;
    int n = 0;
    void add(int64_t v) { worst = std::max(worst, v); sum += (double)v; ++n; }
    std::string str() const {
        if (!n) return "-";
        char b[64];
        std::snprintf(b, sizeof b, "%lld / %.0f", (long long)worst, sum / n);
        return b;
    }
};
constexpr int kDists = 9;   // 1k .. 256k
struct Report {
    Acc turns, dist[kDists], special;
    size_t nodes = 0, states = 0;
    uint64_t real_bytes = 0;
    uint64_t points = 0;
};
static int64_t reread(const Store& s, const std::vector<int32_t>& h, int64_t t) {
    const Match m = s.find(h.data(), t, t);
    return t - m.state_pos;
}
static void measure_dist(const Store& s, const std::vector<int32_t>& h, int64_t floor, Report& r) {
    for (int i = 0; i < kDists; ++i) {
        const int64_t t = (int64_t)h.size() - (1024ll << i);
        if (t >= floor) r.dist[i].add(reread(s, h, t));
    }
}
static void finish(const Store& s, Report& r, const Engine& e) {
    r.nodes = s.node_count();
    r.states = 0;
    r.real_bytes = 0;
    for (const Id128& id : s.nodes()) {
        NodeInfo ni;
        if (!s.get(id, ni)) continue;
        r.states += ni.has_state;
        r.real_bytes += (uint64_t)(ni.meta.pos1 - ni.meta.pos0) * kKvTok + (ni.has_state ? kState : 0);
    }
    r.points = e.points;
}
static bool open_store(Store& s, const std::string& dir) {
    StoreOptions so;
    so.min_free_bytes = 0;
    so.durable = false;
    so.max_bytes = ~0ull;
    std::string err;
    const Geometry g = small_geo();
    const bool ok = s.open(dir, ident("all:6", g), g, so, err);
    if (!ok) std::fprintf(stderr, "sim store: %s\n", err.c_str());
    return ok;
}
static int log_uniform(std::mt19937_64& rng, int lo, int hi) {
    std::uniform_real_distribution<double> u(std::log((double)lo), std::log((double)hi));
    return (int)std::exp(u(rng));
}

// Web chat: 1k system prompt, 150 turns (user 20-400 tokens, answers 100-2000), 10% regenerate, 15% edits of a
// user message 1-20 turns back. special = tokens re-read from disk for the edits and regenerations.
static Report chat(const std::string& dir, int fresh, bool edits = true) {
    Report r;
    Store s;
    if (!open_store(s, dir)) { CHECK(false); return r; }
    Engine e(s, fresh);
    Session ss;
    Conv c;
    c.sys = 1000;
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> u(0, 1);
    uint64_t seed = 100;
    for (int turn = 0; turn < 150; ++turn) {
        std::vector<int64_t> starts;
        const std::vector<int32_t> h = render(c, &starts);
        std::vector<int64_t> users;
        for (size_t i = 0; i < c.m.size(); ++i) if (c.m[i].role == 0) users.push_back(starts[i]);
        for (int k = 1; k <= 8 && k <= (int)users.size(); ++k) r.turns.add(reread(s, h, users[users.size() - (size_t)k]));
        measure_dist(s, h, c.sys + 3, r);
        const double x = u(rng);
        if (edits && turn > 2 && x < 0.10) {
            c.m.pop_back();   // regenerate the last answer
            r.special.add(reread(s, h, (int64_t)render(c).size()));
        } else if (edits && turn > 2 && x < 0.25) {
            const double y = u(rng);
            const int back = y < 0.6 ? 1 : y < 0.85 ? 2 + (int)(u(rng) * 3) : 5 + (int)(u(rng) * 16);
            const int k = std::min<int>(back, (int)users.size());
            int seen = 0;
            size_t cut = c.m.size();
            for (size_t i = c.m.size(); i-- > 0;) if (c.m[i].role == 0 && ++seen == k) { cut = i; break; }
            r.special.add(reread(s, h, starts[cut]));
            c.m.resize(cut);
            c.m.push_back({0, log_uniform(rng, 20, 400), ++seed});
        } else {
            c.m.push_back({0, log_uniform(rng, 20, 400), ++seed});
        }
        const Msg ans{1, log_uniform(rng, 100, 2000), ++seed};
        std::vector<int32_t> at;
        put(at, ans);
        e.request(ss, prompt_of(c), at);
        c.m.push_back(ans);
    }
    finish(s, r, e);
    return r;
}

// A coding harness: 20k system prompt and tools; each request adds the assistant's tool calls (4-19 calls) and
// their results (20-2500 tokens each), a user message every 8th request; compaction at 150k (history becomes one
// 6k summary message), then on to 300k. "turns" = undo the last 1-8 requests. special = the tokens read for the
// first request after compaction.
static Report harness(const std::string& dir, int fresh) {
    Report r;
    Store s;
    if (!open_store(s, dir)) { CHECK(false); return r; }
    Engine e(s, fresh);
    Session ss;
    Conv c;
    c.sys = 20000;
    std::mt19937_64 rng(7);
    uint64_t seed = 5000;
    c.m.push_back({0, 400, ++seed});
    std::vector<int64_t> ends;   // the history length each request was sent with (since compaction)
    bool compacted = false, after = false;
    for (int req = 0; req < 1000; ++req) {
        const std::vector<int32_t> h = render(c);
        if (!compacted && h.size() >= 150000) {
            c.m.assign(1, {0, 6000, ++seed});
            compacted = after = true;
            ends.clear();
            continue;
        }
        if (h.size() >= 300000) break;
        ends.push_back((int64_t)h.size());
        std::uniform_int_distribution<int> calls(4, 19);
        const int k = calls(rng);
        const Msg ans{1, k * log_uniform(rng, 30, 200), ++seed};
        std::vector<int32_t> at;
        put(at, ans);
        int64_t disk = 0, prefill = 0;
        e.request(ss, prompt_of(c), at, &disk, &prefill);
        if (after) { r.special.add(prefill); after = false; }
        c.m.push_back(ans);
        {   // what the client holds now: rollbacks from here
            const std::vector<int32_t> now = render(c);
            for (int j = 1; j <= 8 && j <= (int)ends.size(); ++j) r.turns.add(reread(s, now, ends[ends.size() - (size_t)j]));
            measure_dist(s, now, c.sys + 3, r);
        }
        for (int i = 0; i < k; ++i) c.m.push_back({2, log_uniform(rng, 20, 2500), ++seed});
        if (req % 8 == 7) c.m.push_back({0, log_uniform(rng, 20, 300), ++seed});
    }
    finish(s, r, e);
    return r;
}

// Two harness sessions on one 20k system prompt, taking turns, each to about 60k; then a restart (the store is
// opened again) and a third session. special = tokens read for the first request of sessions 2 and 3.
static Report two_sessions(const std::string& dir, int fresh) {
    Report r;
    std::mt19937_64 rng(11);
    uint64_t seed = 9000;
    Conv c[3];
    for (int i = 0; i < 3; ++i) { c[i].sys = 20000; c[i].sys_seed = 77; c[i].m.push_back({0, 300, ++seed}); }
    {
        Store s;
        if (!open_store(s, dir)) { CHECK(false); return r; }
        Engine e(s, fresh);
        Session ss[2];
        for (int req = 0; req < 200; ++req) {
            const int w = req % 2;
            const std::vector<int32_t> h = render(c[w]);
            if (h.size() >= 60000) break;
            std::uniform_int_distribution<int> calls(4, 19);
            const int k = calls(rng);
            const Msg ans{1, k * log_uniform(rng, 30, 200), ++seed};
            std::vector<int32_t> at;
            put(at, ans);
            int64_t disk = 0, prefill = 0;
            e.request(ss[w], prompt_of(c[w]), at, &disk, &prefill);
            if (req == 1) r.special.add(prefill);
            c[w].m.push_back(ans);
            measure_dist(s, render(c[w]), c[w].sys + 3, r);
            for (int i = 0; i < k; ++i) c[w].m.push_back({2, log_uniform(rng, 20, 2500), ++seed});
        }
        if (fresh) {   // one node for the shared start, used by both sessions
            const std::vector<int32_t> a = render(c[0]), b = render(c[1]);
            const int64_t sh = c[0].sys + 3;
            const Match ma = s.find(a.data(), sh, sh), mb = s.find(b.data(), sh, sh);
            NodeInfo ni;
            CHECK(ma.pos == sh && ma.state_pos == sh && ma.node == mb.node);
            CHECK(s.get(ma.node, ni) && ni.meta.kind == NodeKind::shared && ni.children.size() == 2);
        }
        finish(s, r, e);
    }
    Store s;   // restart
    if (!open_store(s, dir)) { CHECK(false); return r; }
    Engine e(s, fresh);
    Session cold;
    std::vector<int32_t> at;
    put(at, Msg{1, 300, ++seed});
    int64_t disk = 0, prefill = 0;
    e.request(cold, prompt_of(c[2]), at, &disk, &prefill);
    r.special.add(prefill);
    if (fresh) CHECK(disk == c[2].sys + 3);   // the shared start, loaded after the restart
    return r;
}

static void print(const char* name, const std::vector<Report>& v, const char* special) {
    auto gb = [](uint64_t b) { char x[32]; std::snprintf(x, sizeof x, "%.1f GB", (double)b / 1e9); return std::string(x); };
    auto row = [&](const std::string& label, const std::function<std::string(const Report&)>& f) {
        std::printf("| %-32s |", label.c_str());
        for (const Report& r : v) std::printf(" %-15s |", f(r).c_str());
        std::printf("\n");
    };
    std::printf("\n%s\n| %-32s | phase-2 rule    | new, 1 per band | new, 2 per band | new, 4 per band | 4 + msg splits  |\n|%s|\n",
                name, "", "----------------------------------|-----------------|-----------------|-----------------|-----------------|-----------------");
    row("save points taken", [](const Report& r) { return std::to_string(r.points); });
    row("nodes / states kept", [](const Report& r) { return std::to_string(r.nodes) + " / " + std::to_string(r.states); });
    row("disk (real model sizes)", [&](const Report& r) { return gb(r.real_bytes); });
    row("re-read worst / avg: 1-8 turns", [](const Report& r) { return r.turns.str(); });
    for (int i = 0; i < kDists; ++i)
        if (v[0].dist[i].n) row("  " + std::to_string(1 << i) + "k back", [i](const Report& r) { return r.dist[i].str(); });
    row(special, [](const Report& r) { return r.special.str(); });
}
}  // namespace sim

// ---- where a prompt is split for save points (nc_ckpt_splits.hpp)

static void test_splits() {
    using namespace sim;
    const NcChatIds ci{EOS, INST, INST_END, TR, TRE, THINK, THINK_END};
    Conv c;
    c.sys = 2000;
    c.m = {{0, 100, 1}, {1, 50, 2}, {2, 700, 3}, {2, 20, 4}, {2, 900, 5}, {2, 600, 6}, {2, 30, 7}, {2, 800, 8}};
    std::vector<int64_t> st;
    std::vector<int32_t> p = render(c, &st);
    p.push_back(THINK);
    p.push_back(THINK_END);
    const int L = (int)p.size();
    auto has = [](const std::vector<std::pair<int, int>>& v, int64_t pos, int kind) {
        for (const auto& x : v) if (x.first == pos) return x.second == kind;
        return false;
    };
    // from scratch: shared start, end of the last message, the last user start, and message starts >= 512 apart
    auto v = nc_ckpt_splits(p.data(), L, 0, ci, 512, 4);
    CHECK(has(v, st[0], 5) && has(v, L - 2, 1));
    // --ckpt-shared-min: a 2,000-token shared start is kept from 2,000, dropped from 4,096; 0 follows min_piece
    CHECK(has(nc_ckpt_splits(p.data(), L, 0, ci, 512, 4, 2000), st[0], 5));
    for (const auto& x : nc_ckpt_splits(p.data(), L, 0, ci, 512, 4, 4096)) CHECK(x.second != 5);
    for (const auto& x : nc_ckpt_splits(p.data(), L, 0, ci, 4096, 4, 0)) CHECK(x.second != 5);
    CHECK(has(v, st[7], 6) && has(v, st[5], 6) && has(v, st[4], 6) && !has(v, st[6], 6));   // st[6]: 31 tokens before st[7]
    // st[3] is 22 tokens before st[4], st[2] 153 after the shared start (= the user start), st[1] past the cap
    CHECK(v.size() == 5 && std::is_sorted(v.begin(), v.end()) && !has(v, st[2], 6) && !has(v, st[1], 6));
    int msgs = 0;
    for (const auto& x : v) msgs += x.second == 6 || (x.second == 0);
    CHECK(msgs <= 4);
    // continuing from the end of the previous request: nothing at or before cache_n, no shared start
    v = nc_ckpt_splits(p.data(), L, (int)st[2], ci, 512, 4);
    for (const auto& x : v) CHECK(x.first > st[2] && x.second != 5);
    CHECK(has(v, L - 2, 1));
    // a user message last, reasoning on (no [THINK][/THINK]): its start; the prompt end itself is not a split
    c.m.push_back({0, 40, 9});
    st.clear();
    p = render(c, &st);
    v = nc_ckpt_splits(p.data(), (int)p.size(), (int)st[7], ci, 512, 4);
    CHECK(has(v, st[8], 0) && !has(v, (int64_t)p.size(), 1));
    // no system prompt worth sharing; short prompts
    c.sys = 10;
    p = render(c);
    v = nc_ckpt_splits(p.data(), (int)p.size(), 0, ci, 512, 4);
    for (const auto& x : v) CHECK(x.second != 5);
    CHECK(nc_ckpt_splits(p.data(), 2, 0, ci, 512, 4).empty() && nc_ckpt_splits(nullptr, 10, 0, ci, 512, 4).empty());
}

static void test_sim(const std::string& root) {
    using namespace sim;
    fs::create_directories(root);
    std::vector<Report> c, h, t;
    for (int mode : {0, 1, 2, 4, 5}) {
        const std::string m = "-" + std::to_string(mode);
        c.push_back(chat(root + "/chat" + m, mode));
        h.push_back(harness(root + "/harness" + m, mode));
        t.push_back(two_sessions(root + "/two" + m, mode));
    }
    print("web chat, 150 turns, edits and regenerations", c, "edits + regenerations");
    const Report lin = chat(root + "/chat-linear", 4, false);
    CHECK(lin.turns.n > 0 && lin.turns.worst == 0);   // without edits, the last 8 turns load as they are
    std::printf("(the same chat without edits, new rule: 1-8 turns back re-read %s)\n", lin.turns.str().c_str());
    print("harness, to 300k, compaction at 150k (turns = requests)", h, "first request after compaction");
    print("two harness sessions on one 20k system prompt, then a restart", t, "first request of sessions 2, 3");
    for (size_t i = 1; i < 5; ++i) {
        const int64_t per = i >= 3 ? 4 : (int64_t)i;
        CHECK(c[i].special.n > 0 && h[i].turns.n > 0 && h[i].turns.worst == 0);
        CHECK(h[i].special.worst <= 6003 + 4096);   // the summary (and its generation suffix), not the system prompt
        CHECK(t[i].special.worst <= 400);          // the first message only: the system prompt loads from disk
        CHECK(c[i].states < c[0].states && h[i].states < h[0].states);
        for (const Report* r : {&c[i], &h[i], &t[i]})
            for (int k = 0; k < kDists; ++k)   // a rollback of d tokens re-reads at most about 2 d / per band + a gap
                if (r->dist[k].n) CHECK(r->dist[k].worst <= std::max<int64_t>(2 * (1024ll << k) / per, 2048) + 4096);
    }
}

int main(int argc, char** argv) {
    std::string base = argc > 1 ? argv[1] : (std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp");
    std::string tmpl = base + "/nc_ckpt_test.XXXXXX";
    if (!::mkdtemp(tmpl.data())) { std::perror("mkdtemp"); return 2; }
    const std::string dir = tmpl;
    test_basics();
    test_file(dir);
    test_store(dir + "/store");
    test_real_sizes(dir + "/real");
    test_rows(dir + "/rows");
    test_saver(dir + "/saver");
    test_forget(dir + "/forget");
    test_forget_random(dir + "/random");
    test_drop(dir + "/drop");
    test_wait_rows(dir + "/waitrows");
    test_thin(dir + "/thin");
    test_splits();
    test_sim(dir + "/sim");
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("nc_ckpt_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
