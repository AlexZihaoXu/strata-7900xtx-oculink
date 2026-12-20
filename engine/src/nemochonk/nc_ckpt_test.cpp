// engine/src/nemochonk/nc_ckpt_test.cpp - CPU tests of the checkpoint files and store (nc_ckpt.hpp).
// Usage: nc_ckpt_test [scratch folder]   (default: $TMPDIR or /tmp). Creates and removes its own subfolder.
#include "nc_ckpt.hpp"

#include "strata/core/conversation_file.hpp"   // session_hash64, to forge a header in one test

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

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
        const uint32_t v2 = 2;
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
    flip(b_kv, 64 + 40);      // repaired again
    s.close();
    CHECK(s.open(root, id, g, so, err) && s.nodes().size() == 3 && s.invalid_files().empty());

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
    s.close();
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
    o.keep_turn = 2;
    o.keep_chunk = 1;
    o.bucket = 0;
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
        // thinning on the main chain: keep 450 (own), turn 100 (2 newest turns: 450, 100), chunk 400; drop chunk 250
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
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("nc_ckpt_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
