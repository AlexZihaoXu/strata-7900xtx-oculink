// A pretend engine: NcEngine without a model or a GPU, for trying the slots, the turns and the HTTP server on any computer.
// The next token is a function of everything a real one would need: the state after the last token (the recurrent part) and
// rows of the cache at places that depend on it. A row that is wrong, missing or another conversation's changes the text, so
// a reply that was cut, moved or loaded equals the uncut one only if all of it is right. A write past the end of a slot,
// or two threads in the engine at once, ends the program.
//
//   nc_pretend_server --model GGUF --port N (--slot-ctx A,B,... | --slots N --ctx N) [--seed-loss 0..100] [--step-us N]
//                     [--ckpt 0] [--ckpt-dir DIR] [--ckpt-chunk N] [--ckpt-pool BYTES] [--later 0] [--lookup 1]
// GGUF is only read for its tokenizer. --seed-loss: so many of 100 save points are lost, as if they had not been written.
// Save points go through the real writer into the real store (nc_ckpt.cpp), 8 bytes for each row and state: the state is
// copied at once and the rows some steps later; a row that is another one by then ends the program. --later 0: a save point at
// every pause. Without --ckpt-dir the store is a folder of its own that goes with the program.
#include "nc_engine.hpp"
#include "nc_mmproj.hpp"
#include "nc_slot_pick.hpp"
#include "nc_ckpt.hpp"

#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <thread>

namespace strata::nemochonk {

int g_pretend_loss = 0, g_pretend_step_us = 0;
bool g_pretend_ckpt = true, g_pretend_later = true;
int g_pretend_chunk = 2048;
uint64_t g_pretend_pool = 1ull << 40;
std::string g_pretend_dir;
std::atomic<uint64_t> g_pretend_points{0}, g_pretend_forgotten{0};
std::array<std::atomic<uint64_t>, 5> g_pretend_passes{};   // by the number of conversations
std::atomic<uint64_t> g_pretend_moves{0}, g_pretend_loads{0}, g_pretend_read{0};

namespace {
constexpr uint64_t CANARY = 0xC0DEC0DEC0DEC0DEull, START = 0x1234;
constexpr int GUARD = 256;
[[noreturn]] void die(const char* what) {
    std::fprintf(stderr, "PRETEND ENGINE: %s\n", what);
    std::fflush(stderr);
    std::abort();
}
struct Ring { int pos; uint64_t s; };
struct Slot {
    std::vector<uint64_t> rows;     // [i]: the state after token i; ctx of them, then a guard
    std::vector<int> held;          // the token of each row that holds something
    std::vector<int> toks;          // read by the state
    uint64_t s = START;
    int pos = 0;
    std::vector<Ring> ring;
    std::vector<NcImageRows> images;
    NcStats stats;
    int last_save = 0;
    NcUnsaved unsaved;
    NcSlotTrace trace;
};
ckpt::Geometry geometry() {
    ckpt::Geometry g;
    g.dsa_layers = 1; g.kv_parts = {8};
    g.gdp_layers = 1; g.gdp_parts = {8};
    g.last_h_bytes = 8;
    return g;
}
std::vector<uint64_t> states_of(const std::vector<int>& toks) {
    std::vector<uint64_t> r;
    uint64_t s = START;
    for (const int t : toks) r.push_back(s = nc_mix64(s ^ (uint64_t)(uint32_t)t));
    return r;
}
}  // namespace

struct NcEngine::Impl {
    std::vector<Slot> slots;
    int active = 0;
    std::atomic<int> inside{0};
    std::string own_dir;
    ckpt::Geometry geo = geometry();
    ckpt::Store store;
    std::vector<std::vector<uint8_t>> host;
    std::unique_ptr<ckpt::Saver> saver;   // declared after the store: stops first
    std::mt19937_64 rng{7};
    ~Impl() {
        saver.reset();
        store.close();
        std::error_code ec;
        if (!own_dir.empty()) std::filesystem::remove_all(own_dir, ec);
    }
    void open_store(int n) {
        std::string dir = g_pretend_dir, err;
        if (dir.empty()) {
            dir = (std::filesystem::temp_directory_path() / "nc-pretend-XXXXXX").string();
            if (!::mkdtemp(dir.data())) die("no folder for the store");
            own_dir = dir;
        }
        ckpt::IdentityFields f;
        f.backend = "pretend";
        f.geometry = geo;
        ckpt::StoreOptions so;
        so.min_free_bytes = 0;
        so.durable = false;
        so.remove_others = true;
        if (!store.open(dir, ckpt::make_identity(f), geo, so, err)) die(err.c_str());
        std::vector<uint8_t*> bufs;
        host.assign((size_t)n + 2, std::vector<uint8_t>((size_t)geo.state_bytes()));
        for (auto& h : host) bufs.push_back(h.data());
        ckpt::SaverOptions o;
        o.pool_bytes = g_pretend_pool;
        o.rule.keep_superseded = 1000;   // every state stays until the pool is full
        o.rule.per_band = 1 << 20;
        saver = std::make_unique<ckpt::Saver>(store, geo, o, bufs);
    }
    struct In { std::atomic<int>& n; In(std::atomic<int>& c) : n(c) { if (n++) die("two threads at once"); } ~In() { --n; } };

    void read(int slot, int ctx, const int* ids, int T, std::string& err, bool& ok) {
        Slot& x = slots[(size_t)slot];
        ok = x.pos + T <= ctx;
        if (!ok) { err = "context overflow"; return; }
        for (int i = 0; i < T; ++i) {
            const int t = ids[i], p = x.pos;
            if (nc_is_image_token(t)) {
                bool covered = false;
                for (const auto& r : x.images) covered |= p >= r.pos && p < r.pos + r.n && r.rows && r.rows[p - r.pos] == (uint16_t)t;
                if (!covered) die("an image token without its rows");
            }
            if (p > 0 && x.rows[(size_t)p - 1] != x.s) die("the last row is not this conversation's");
            x.s = nc_mix64(x.s ^ (uint64_t)(uint32_t)t);
            x.rows[(size_t)p] = x.s;
            if ((int)x.held.size() <= p) x.held.resize((size_t)p + 1);
            else if (x.held[(size_t)p] != t) x.held.resize((size_t)p + 1);   // what came after it is gone
            x.held[(size_t)p] = t;
            x.ring.erase(std::remove_if(x.ring.begin(), x.ring.end(), [&](const Ring& r) { return r.pos > p && (int)x.held.size() < r.pos; }), x.ring.end());
            x.toks.push_back(t);
            ++x.pos;
        }
        for (int g = 0; g < GUARD; ++g) if (x.rows[(size_t)(ctx + g)] != CANARY) die("a write past the end of the slot");
        if (g_pretend_step_us) std::this_thread::sleep_for(std::chrono::microseconds(g_pretend_step_us + T / 8));
    }
    // Letters only, so that every token is whole text.
    static int say(const Slot& x) {
        uint64_t h = x.s;
        for (int k = 0; k < 4; ++k) h = nc_mix64(h ^ x.rows[(size_t)(h % (uint64_t)x.pos)]);
        return h % 900 == 0 ? 2 : 1000 + 97 + (int)(h % 26);   // 2: the end; else one of the single bytes a to z
    }
    void check(int slot) const {   // all of it, now and again
        const Slot& x = slots[(size_t)slot];
        uint64_t s = START;
        for (int i = 0; i < x.pos; ++i) {
            s = nc_mix64(s ^ (uint64_t)(uint32_t)x.toks[(size_t)i]);
            if (x.rows[(size_t)i] != s) die("a row is not what its tokens say");
        }
        if (s != x.s) die("the state is not what its tokens say");
    }
    void save(int slot, int kind = 4) {
        Slot& x = slots[(size_t)slot];
        if (!saver || x.pos < 16 || x.pos == x.last_save) return;
        x.last_save = x.pos;
        x.unsaved = {};
        ++g_pretend_points;
        if ((int)(rng() % 100) < g_pretend_loss) return;
        const int b = saver->take_buffer(5000);
        if (b < 0) die("no buffer for a save point");
        const uint64_t both[2] = {x.s, x.s};
        std::memcpy(saver->buffer(b), both, sizeof both);
        ckpt::SaveJob j;
        j.slot = slot;
        j.kind = (ckpt::NodeKind)kind;
        j.buf = b;
        j.tokens.assign(x.toks.begin(), x.toks.end());
        j.who = {x.trace.owner.lo, x.trace.owner.hi};
        j.rows = [rows = x.rows.data(), want = states_of(x.toks), wait = (int)(rng() % 200)](int, int, int64_t r0, int64_t n, void* dst, std::string&) {
            std::this_thread::sleep_for(std::chrono::microseconds(wait));
            if (std::memcmp(rows + r0, want.data() + r0, (size_t)n * 8) != 0) die("a save point reads rows of another conversation");
            std::memcpy(dst, rows + r0, (size_t)n * 8);
            return true;
        };
        saver->submit(std::move(j));
    }
    void flush(int slot) {
        Slot& x = slots[(size_t)slot];
        const NcUnsaved u = x.unsaved;
        x.unsaved = {};
        if (u.at(x.pos)) save(slot, u.kind);
    }
    void wait(int slot) { if (saver) saver->wait_slot(slot); }
    // As NcEngine::wipe_slot of the real one.
    void wipe(int slot, int ctx, bool all) {
        Slot& x = slots[(size_t)slot];
        if (saver) { if (all) saver->wait_slot(slot); else saver->wait_slot_rows(slot, x.pos); }
        if (all) { x.pos = 0; x.s = START; x.toks.clear(); x.images.clear(); x.last_save = 0; x.unsaved = {}; }
        x.held.resize(std::min(x.held.size(), (size_t)x.pos));
        x.ring.erase(std::remove_if(x.ring.begin(), x.ring.end(), [&](const Ring& g) { return g.pos > x.pos || g.s != x.rows[(size_t)g.pos - 1]; }), x.ring.end());
        std::fill(x.rows.begin() + x.pos, x.rows.begin() + ctx, 0);
    }
};

namespace {
std::mutex g_all_m;
std::map<const NcEngine*, void*> g_all;
}

// For tests, in a turn: every row and state that is anywhere in memory, every token beside them, and the store's folder.
void nc_pretend_memory(const NcEngine& e, std::vector<uint64_t>& states, std::vector<int>& toks, std::string& dir) {
    void* p;
    { std::lock_guard<std::mutex> l(g_all_m); p = g_all.at(&e); }
    auto& I = *static_cast<std::pair<std::vector<Slot>*, std::pair<std::vector<std::vector<uint8_t>>*, ckpt::Store*>>*>(p);
    for (const Slot& x : *I.first) {
        states.insert(states.end(), x.rows.begin(), x.rows.end());
        states.push_back(x.s);
        for (const auto& r : x.ring) states.push_back(r.s);
        toks.insert(toks.end(), x.held.begin(), x.held.end());
        toks.insert(toks.end(), x.toks.begin(), x.toks.end());
    }
    for (const auto& h : *I.second.first) for (size_t i = 0; i + 8 <= h.size(); i += 8) { uint64_t v; std::memcpy(&v, h.data() + i, 8); states.push_back(v); }
    dir = I.second.second->dir();
}

NcEngine::NcEngine() : impl_(std::make_unique<Impl>()) {}
NcEngine::~NcEngine() {
    std::lock_guard<std::mutex> l(g_all_m);
    if (auto it = g_all.find(this); it != g_all.end()) {
        delete static_cast<std::pair<std::vector<Slot>*, std::pair<std::vector<std::vector<uint8_t>>*, ckpt::Store*>>*>(it->second);
        g_all.erase(it);
    }
}
bool NcEngine::load(const NcEngineOpts& o, std::string&) {
    opts_ = o;
    kv_token_bytes_ = 6400;
    state_bytes_ = 28416000;
    for (int i = 0; i < std::max(1, o.slots); ++i) {
        impl_->slots.emplace_back();
        impl_->slots.back().rows.assign((size_t)(o.ctx_of(i) + GUARD), CANARY);
    }
    if (g_pretend_ckpt) impl_->open_store(std::max(1, o.slots));
    std::lock_guard<std::mutex> l(g_all_m);
    g_all[this] = new std::pair<std::vector<Slot>*, std::pair<std::vector<std::vector<uint8_t>>*, ckpt::Store*>>(&impl_->slots, {&impl_->host, &impl_->store});
    return true;
}
void NcEngine::reset_state() {
    impl_->flush(active_slot_);
    impl_->wait(active_slot_);
    Slot& x = impl_->slots[(size_t)active_slot_];
    x.last_save = 0;
    x.pos = 0; x.s = START; x.toks.clear();
    cur_pos_ = 0;
}
void NcEngine::select_slot(int i) {
    impl_->slots[(size_t)active_slot_].stats = stats_;
    active_slot_ = i;
    stats_ = impl_->slots[(size_t)i].stats;
    cur_pos_ = impl_->slots[(size_t)i].pos;
}
int NcEngine::slot_match(int i, const int* ids, int n, int* held) const {
    const Slot& x = impl_->slots[(size_t)i];
    if (held) *held = x.pos;
    int k = 0;
    while (k < (int)x.held.size() && k < n - 1 && x.held[(size_t)k] == ids[k]) ++k;
    if (x.pos > 0 && x.pos <= k) return x.pos;
    int best = 0;
    for (const auto& r : x.ring) if (r.pos <= k) best = std::max(best, r.pos);
    return best;
}
bool NcEngine::move_slot_here(int from, std::string& err) {
    Impl::In in(impl_->inside);
    Slot &a = impl_->slots[(size_t)from], &b = impl_->slots[(size_t)active_slot_];
    if (from == active_slot_ || (int)a.held.size() > opts_.ctx_of(active_slot_)) { err = "does not fit"; return false; }
    impl_->flush(from);
    reset_state();
    impl_->check(from);
    b.last_save = a.last_save;
    a.last_save = 0;
    std::copy(a.rows.begin(), a.rows.begin() + (long)a.held.size(), b.rows.begin());
    b.held = std::move(a.held); b.toks = std::move(a.toks); b.ring = std::move(a.ring);
    b.s = a.s; b.pos = a.pos;
    a.held.clear(); a.toks.clear(); a.ring.clear();
    a.s = START; a.pos = 0;
    b.trace.merge(a.trace);
    a.trace.begin({});
    cur_pos_ = b.pos;
    std::fprintf(stderr, "[nc] slot %d -> %d: moved %d tokens\n", from, active_slot_, b.pos);
    impl_->check(active_slot_);
    ++g_pretend_moves;
    return true;
}
int NcEngine::reuse_prefix(const int* ids, int n, std::string& err, const NcKeepId& who) {
    Impl::In in(impl_->inside);
    Slot& x = impl_->slots[(size_t)active_slot_];
    reused_from_disk_ = 0;
    if (!nc_reply_goes_on(x.toks, x.pos, ids, n)) {
        impl_->flush(active_slot_);
        impl_->wait(active_slot_);
    }
    const bool many = x.trace.begin(who);
    int k = 0;
    while (k < (int)x.held.size() && k < n - 1 && x.held[(size_t)k] == ids[k]) ++k;
    int best = x.pos > 0 && x.pos <= k ? x.pos : 0;
    uint64_t bs = best ? x.s : START;
    for (const auto& r : x.ring) if (r.pos <= k && r.pos > best) { best = r.pos; bs = r.s; }
    ckpt::Match m;
    const std::vector<int32_t> want(ids, ids + n);
    // Nothing is pushed out between looking and loading. (The real one looks first, and reads the prompt when that happens.)
    std::unique_lock<std::mutex> hold;
    if (impl_->saver) { impl_->wait(active_slot_); hold = impl_->saver->hold(); }
    if (impl_->saver) m = impl_->store.find(want.data(), n - 1, std::min(n - 1, opts_.ctx_of(active_slot_)));
    const bool disk = !m.state_node.zero() && m.state_pos > best;
    if (disk) {
        const int dn = (int)m.state_pos;
        k = std::min(k, dn);
        x.ring.clear();
        const bool ok = ckpt::load_kv_rows(impl_->store, impl_->geo, m.state_node, k, [&](int, int, int64_t r0, int64_t c, const void* src, std::string&) {
            std::memcpy(x.rows.data() + r0, src, (size_t)c * 8);
            return true;
        }, err) && ckpt::load_state(impl_->store, m.state_node, [&](uint64_t off, const void* src, size_t c, std::string&) {
            if (off == 0 && c >= 8) std::memcpy(&bs, src, 8);
            return true;
        }, err);
        if (!ok) die(err.c_str());
        x.toks.assign(ids, ids + dn); x.held = x.toks;
        best = dn;
        reused_from_disk_ = dn;
        impl_->store.touch(m.state_node);
        ++g_pretend_loads;
    } else {
        x.toks.assign(ids, ids + best);
    }
    if (hold.owns_lock()) hold.unlock();
    if (x.pos != best || disk) x.last_save = best;
    x.pos = best; x.s = best ? bs : START;
    cur_pos_ = best;
    impl_->check(active_slot_);
    if (many) { impl_->wipe(active_slot_, opts_.ctx_of(active_slot_), false); x.trace.before.clear(); }
    return best;
}
bool NcEngine::wipe_slot(int, bool) { return true; }
// The same steps in the same order as the real one.
bool NcEngine::forget(const NcKeepId& who, std::string& err) {
    Impl::In in(impl_->inside);
    if (who.zero()) { err = "no conversation"; return false; }
    const ckpt::Owner o{who.lo, who.hi};
    if (impl_->saver) {
        for (auto& x : impl_->slots) if (x.trace.owner == who) x.unsaved = {};
        impl_->saver->drop(o);
    }
    for (int i = 0; i < (int)impl_->slots.size(); ++i) {
        auto& t = impl_->slots[(size_t)i].trace;
        const bool all = t.owner == who;
        if (!all && !t.had(who)) continue;
        impl_->wipe(i, opts_.ctx_of(i), all);
        impl_->check(i);
        if (all) t = {}; else t.before.clear();
    }
    cur_pos_ = impl_->slots[(size_t)active_slot_].pos;
    bool ok = true;
    if (impl_->saver) {
        { auto hold = impl_->saver->hold(); ckpt::Forgotten f; ok = impl_->store.forget(o, f, err); }
        impl_->saver->wipe_buffers();
    }
    ++g_pretend_forgotten;
    return ok;
}
bool NcEngine::save_prefix_checkpoint(int) {
    Impl::In in(impl_->inside);
    Slot& x = impl_->slots[(size_t)active_slot_];
    impl_->save(active_slot_);
    if (x.pos <= 0) return false;
    if (x.ring.size() >= 4) x.ring.erase(x.ring.begin());
    x.ring.push_back({x.pos, x.s});
    return true;
}
void NcEngine::ckpt_tick(int slot) {
    const Slot& x = impl_->slots[(size_t)slot];
    if (x.pos >= x.last_save + g_pretend_chunk) impl_->save(slot);
}
void NcEngine::ckpt_mark_later(int) {
    Impl::In in(impl_->inside);
    if (!g_pretend_later) return impl_->save(active_slot_);
    Slot& x = impl_->slots[(size_t)active_slot_];
    if (x.pos != x.last_save) x.unsaved = {x.pos, 4};
}
void NcEngine::ckpt_save_all() {
    Impl::In in(impl_->inside);
    for (int i = 0; i < (int)impl_->slots.size(); ++i) { impl_->flush(i); impl_->save(i); }
    if (impl_->saver) impl_->saver->wait_idle();
    std::fprintf(stderr, "[nc] all saved: %llu points, %zu on disk\n", (unsigned long long)g_pretend_points.load(), impl_->store.node_count());
}
bool NcEngine::ckpt_idle() const { return !impl_->saver || impl_->saver->idle(); }
void NcEngine::ckpt_mark(int) { Impl::In in(impl_->inside); impl_->save(active_slot_); }
bool NcEngine::ckpt_on() const { return g_pretend_ckpt; }
std::string NcEngine::ckpt_stats_json() const {
    return "{\"passes\":[" + std::to_string(g_pretend_passes[2].load()) + "," + std::to_string(g_pretend_passes[3].load()) + "," + std::to_string(g_pretend_passes[4].load()) + "],\"points\":" + std::to_string(g_pretend_points.load()) + ",\"files\":" + std::to_string(impl_->store.node_count()) + ",\"forgotten\":" + std::to_string(g_pretend_forgotten.load()) + ",\"moves\":" + std::to_string(g_pretend_moves.load()) + ",\"loads\":" + std::to_string(g_pretend_loads.load()) + ",\"read\":" + std::to_string(g_pretend_read.load()) + "}";
}
bool NcEngine::forward_tokens(const int* ids, int T, bool, std::vector<float>*, int* out, std::string& err) {
    const int me = active_slot_;
    for (int at = 0; at < T;) {
        if (at > 0 && stop_ && stop_()) { err = "stopped"; return false; }
        const int n = std::min(T - at, 128);
        {
            Impl::In in(impl_->inside);
            bool ok = true;
            impl_->read(me, opts_.ctx_of(me), ids + at, n, err, ok);
            if (!ok) return false;
            if (T > 32) g_pretend_read += (uint64_t)n;
        }
        at += n;
        cur_pos_ = impl_->slots[(size_t)me].pos;
        if (at < T && chunk_gap_ && other_work_ && other_work_(T - at) != 0) {
            chunk_gap_();
            if (active_slot_ != me) die("the gap left another conversation in place");
        }
    }
    if (out) *out = Impl::say(impl_->slots[(size_t)me]);
    return true;
}
bool NcEngine::forward_and_sample(const int* ids, int T, float, float, float, int, uint64_t, int* out, std::string& err) {
    return forward_tokens(ids, T, false, nullptr, out, err);
}
// With guesses: some of the next tokens are read already, as after a lookup.
bool NcEngine::step_mtp_greedy(int last, int, std::vector<int>& out, std::string& err) {
    Impl::In in(impl_->inside);
    out.clear();
    bool ok = true;
    const int ctx = opts_.ctx_of(active_slot_);
    impl_->read(active_slot_, ctx, &last, 1, err, ok);
    if (!ok) return false;
    Slot& x = impl_->slots[(size_t)active_slot_];
    for (int g = (int)(impl_->rng() % 5); g > 0 && x.pos + 1 < ctx; --g) {
        const int t = Impl::say(x);
        out.push_back(t);
        impl_->read(active_slot_, ctx, &t, 1, err, ok);
    }
    out.push_back(Impl::say(x));
    cur_pos_ = x.pos;
    return true;
}
bool NcEngine::step_mtp_sample(int last, int d, const NcSamplingParams&, std::mt19937_64&, std::vector<int>& out, std::string& err) {
    return step_mtp_greedy(last, d, out, err);
}
bool NcEngine::step_pair(int b, const int last[2], const NcSamplingParams* sp, const uint64_t* seed, const bool* draft, std::vector<int> out[2], std::string& err) {
    const int slots[2] = {active_slot_, b};
    return step_shared(2, slots, last, sp, seed, draft, out, err);
}
// Guesses like the real one: some right, some wrong; what follows a wrong one is undone in that conversation only.
bool NcEngine::step_shared(int n, const int slots[], const int last[], const NcSamplingParams[], const uint64_t[], const bool draft[],
                           std::vector<int> out[], std::string& err) {
    Impl::In in(impl_->inside);
    if (n < 2 || n > NC_MAX_SHARED || slots[0] != active_slot_) die("a pass of too few or too many, or the selected one is not first");
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < i; ++j) if (slots[i] == slots[j]) die("one conversation twice in a pass");
        if (impl_->slots[(size_t)slots[i]].pos + 1 > opts_.ctx_of(slots[i])) { err = "context overflow"; return false; }   // nothing was changed
    }
    std::vector<int> guess[NC_MAX_SHARED];
    for (int i = 0; i < n; ++i) {   // as many as there is room for, the text goes on from what is said after `last`
        const Slot& x = impl_->slots[(size_t)slots[i]];
        const int room = std::min(5, opts_.ctx_of(slots[i]) - x.pos - 2);
        if (draft[i] && opts_.lookup_min_match > 0 && room > 0) guess[i].assign((size_t)(impl_->rng() % (uint64_t)(room + 1)), 0);
    }
    nc_trim_guesses(guess, n, NC_SHARED_ROWS);
    int rows = n;
    for (int i = 0; i < n; ++i) rows += (int)guess[i].size();
    if (rows > NC_SHARED_ROWS) die("too many tokens in a pass");
    ++g_pretend_passes[(size_t)n];
    for (int i = 0; i < n; ++i) {
        Slot& x = impl_->slots[(size_t)slots[i]];
        const int ctx = opts_.ctx_of(slots[i]);
        bool ok = true;
        out[i].clear();
        impl_->read(slots[i], ctx, &last[i], 1, err, ok);
        if (!ok) die("a conversation of the pass has no room");
        std::pair<int, uint64_t> good{x.pos, x.s};   // after the last right one
        bool right = true;
        for (size_t k = 0; k < guess[i].size(); ++k) {
            const int want = Impl::say(x);
            const int t = impl_->rng() % 3 ? want : 1000 + 97 + (int)(impl_->rng() % 26);
            right = right && t == want;
            impl_->read(slots[i], ctx, &t, 1, err, ok);
            if (!ok) die("a guess past the end of the slot");
            if (right) { out[i].push_back(t); good = {x.pos, x.s}; }
        }
        if (!right) {   // position, state and tokens go back; the rows that were written stay and are written again
            x.pos = good.first; x.s = good.second; x.toks.resize((size_t)x.pos);
        }
        out[i].push_back(Impl::say(x));
    }
    cur_pos_ = impl_->slots[(size_t)active_slot_].pos;
    return true;
}
bool NcEngine::has_mmproj() const { return true; }
// An "image" is any bytes: its size and identity come from them.
bool NcEngine::image_inspect(NcImage& im, std::string& err) const {
    if (im.file.empty()) { err = "empty"; return false; }
    uint64_t h = 99;
    for (const uint8_t c : im.file) h = nc_mix64(h ^ c);
    im.id = h;
    im.geom.tokens = 3 + (int)(h % 40);
    return true;
}
bool NcEngine::image_prepare(NcImage&, std::string&) const { return true; }
bool NcEngine::encode_image(const NcImage& im, std::vector<uint16_t>& out, std::string&) {
    std::vector<int> ids((size_t)im.geom.tokens);
    nc_image_token_ids(im.id, im.geom.tokens, ids.data());
    out.assign(ids.begin(), ids.end());
    return true;
}
bool NcEngine::encode_image_side(const NcImage& im, std::vector<uint16_t>& out, std::string& err) const {
    return const_cast<NcEngine*>(this)->encode_image(im, out, err);
}
bool NcEngine::encode_image_url(const std::string&, std::vector<uint16_t>&, int&, std::string&) const { return false; }
void NcEngine::set_image_rows(std::vector<NcImageRows> rows) { impl_->slots[(size_t)active_slot_].images = std::move(rows); }

}  // namespace strata::nemochonk

#ifdef NC_PRETEND_SERVER
#include "nc_http_server.hpp"
#include <sstream>
int main(int argc, char** argv) {
    using namespace strata::nemochonk;
    NcEngineOpts o;
    NcHttpServerConfig h;
    int port = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--model") o.model_dir = v;
        else if (a == "--port") port = std::atoi(v.c_str());
        else if (a == "--ctx") o.max_ctx = std::atoi(v.c_str());
        else if (a == "--slots") o.slots = std::atoi(v.c_str());
        else if (a == "--slot-ctx") { std::stringstream s(v); std::string x; while (std::getline(s, x, ',')) o.slot_ctx.push_back(std::atoi(x.c_str())); }
        else if (a == "--seed-loss") g_pretend_loss = std::atoi(v.c_str());
        else if (a == "--step-us") g_pretend_step_us = std::atoi(v.c_str());
        else if (a == "--ckpt") g_pretend_ckpt = v != "0";
        else if (a == "--ckpt-dir") g_pretend_dir = v;
        else if (a == "--ckpt-pool") g_pretend_pool = std::strtoull(v.c_str(), nullptr, 10);
        else if (a == "--ckpt-chunk") g_pretend_chunk = std::atoi(v.c_str());
        else if (a == "--later") g_pretend_later = v != "0";
        else if (a == "--lookup") o.lookup_min_match = std::atoi(v.c_str());
        else if (a == "--served-model-name") h.served_model_name = v;
    }
    if (!o.slot_ctx.empty()) { o.slots = (int)o.slot_ctx.size(); o.max_ctx = *std::max_element(o.slot_ctx.begin(), o.slot_ctx.end()); }
    TekkenTokenizer tok;
    std::string err;
    if (!tok.load_auto(o.model_dir, err)) { std::fprintf(stderr, "tokenizer: %s\n", err.c_str()); return 1; }
    NcEngine e;
    e.load(o, err);
    h.port = port;
    return run_openai_http_server(e, tok, o, h, [](const std::vector<float>& l, float t, float p, float m, int k, std::mt19937_64& r) {
        return nc_sample_logits(l.data(), (int)l.size(), NcSamplingParams{t, p, m, k}, r);
    });
}
#endif
