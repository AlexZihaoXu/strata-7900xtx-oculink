// Slots of different sizes (nc_slot_pick.hpp, nc_slots.hpp) on the pretend engine: which slot, who waits, moving, the ends.
#include "nc_slots.hpp"
#include "nc_mmproj.hpp"
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <thread>

using namespace strata::nemochonk;
using namespace std::chrono_literals;
namespace strata::nemochonk { extern bool g_pretend_ckpt, g_pretend_later; extern int g_pretend_chunk, g_pretend_step_us; extern uint64_t g_pretend_pool; extern std::atomic<uint64_t> g_pretend_points, g_pretend_loads, g_pretend_moves;
void nc_pretend_memory(const NcEngine&, std::vector<uint64_t>&, std::vector<int>&, std::string&); }

static std::atomic<int> g_pass{0}, g_fail{0};
#define CHECK(c) do { if (c) ++g_pass; else { ++g_fail; std::fprintf(stderr, "FAILED line %d: %s\n", __LINE__, #c); } } while (0)

static NcEngineOpts sizes(std::vector<int> v) {
    NcEngineOpts o;
    o.slot_ctx = v;
    o.slots = (int)v.size();
    o.max_ctx = *std::max_element(v.begin(), v.end());
    return o;
}
static std::vector<int> prompt(int who, int n) {
    std::vector<int> v((size_t)n, 0);
    for (int i = 0; i < n; ++i) v[(size_t)i] = 10 + (int)(nc_mix64((uint64_t)(who * 100000 + i)) % 900);
    return v;
}

static void test_pick() {
    using S = NcSlotNow;
    const std::vector<S> idle{{100, false, 5}, {100, false, 3}, {100, false, 4}, {400, false, 1}};
    CHECK(nc_pick_slot(idle, {50, 20, 1}).slot == 1);           // a small one, the one used longest ago, not the large one
    CHECK(nc_pick_slot(idle, {80, 20, 1}).slot == 1);           // just fits
    CHECK(nc_pick_slot(idle, {81, 20, 1}).slot == 3);           // no longer
    CHECK(nc_pick_slot(idle, {399, 20, 1}).slot == 3);          // the largest takes everything
    std::vector<S> s = idle;
    s[0].busy = s[1].busy = s[2].busy = true;
    CHECK(nc_pick_slot(s, {10, 20, 1}).slot == 3);              // the small ones are busy: the large one, too
    s[3].busy = true;
    CHECK(nc_pick_slot(s, {10, 20, 1}).slot == -1);
    s = idle;
    s[3].busy = true;
    CHECK(nc_pick_slot(s, {90, 20, 1}).slot == -1);             // waits for the large one though three are free
    CHECK(nc_slots_that_fit(s, {90, 20, 1}) == 1 && nc_slots_that_fit(s, {10, 20, 1}) == 4);
    s = idle;
    s[2].prompt = 60; s[2].match = 60;
    CHECK(nc_pick_slot(s, {70, 20, 1}).slot == 2);              // the one that holds it
    CHECK(nc_pick_slot(s, {95, 20, 5}).slot == 2);              // stays with less room than a new one would want
    NcSlotPick p = nc_pick_slot(s, {96, 20, 5});
    CHECK(p.slot == 3 && p.from == 2);                          // moves
    s[3].busy = true;
    p = nc_pick_slot(s, {96, 20, 5});
    CHECK(p.slot == -1 && p.from == -1);                        // waits, and gives its small slot up
    s[2].match = 20;                                            // only the common start of two conversations
    CHECK(nc_pick_slot(s, {70, 20, 1}).slot == 1);
    // slots of one size: as before, and never a move
    const std::vector<S> equal{{100, false, 2, 80, 80}, {100, false, 1}};
    p = nc_pick_slot(equal, {100, 20, 5});
    CHECK(p.slot == 0 && p.from == -1);

    std::mt19937_64 rng(3);
    for (int k = 0; k < 20000; ++k) {
        std::vector<S> v(1 + rng() % 5);
        for (auto& x : v) {
            x = {100 * (1 + (int)(rng() % 4)), rng() % 2 == 0, rng() % 9, (int)(rng() % 100), 0};
            if (!x.busy && rng() % 3 == 0) x.match = (int)(rng() % 100);
        }
        const int largest = nc_largest_slot(v);
        const NcSlotAsk a{(int)(rng() % (uint64_t)largest), 30, 5};
        const NcSlotPick q = nc_pick_slot(v, a);
        bool any = false, ok = true;
        for (const auto& x : v) any |= !x.busy && nc_slot_fits(x.ctx, a.n, a.room, largest);
        if (any) ok = q.slot >= 0;                              // one that fits is free: nobody waits
        if (q.slot >= 0) ok = ok && !v[(size_t)q.slot].busy && a.n < v[(size_t)q.slot].ctx;
        if (q.from >= 0) ok = ok && q.from != q.slot && !v[(size_t)q.from].busy && v[(size_t)q.from].ctx < v[(size_t)q.slot].ctx;
        if (!ok) { CHECK(ok); break; }
    }
    CHECK(true);
}

static void test_waiting() {
    NcEngine e;
    std::string err;
    e.load(sizes({1000, 1000, 3000}), err);
    NcTurns t(e);
    t.set_wait_word(20ms);
    const auto big = prompt(1, 2000), small = prompt(2, 100);
    const NcSlotAsk ab{2000, 100, 1}, as{100, 100, 1};
    CHECK(t.open(big.data(), ab, 2000).slot == 2);
    std::mutex m;
    std::vector<int> order;
    std::atomic<int> words{0}, last_waiting{0}, over{0};
    std::vector<std::thread> w;
    for (int k = 0; k < 3; ++k) {
        w.emplace_back([&, k] {
            const NcSlotPick p = t.open(big.data(), ab, 2000, [&](bool on, int fits, int waiting) {
                if (on) { ++words; last_waiting = waiting; CHECK(fits == 1); } else ++over;
                return true;
            });
            CHECK(p.slot == 2);
            { std::lock_guard<std::mutex> l(m); order.push_back(k); }
            t.close(p.slot);
        });
        while (t.waiting() <= k) std::this_thread::sleep_for(1ms);
    }
    std::this_thread::sleep_for(60ms);
    CHECK(words > 3 && last_waiting == 3 && over == 0);
    for (int k = 0; k < 10; ++k) {                              // small ones pass those three
        const NcSlotPick p = t.open(small.data(), as, 100, [](bool, int, int) { CHECK(false); return true; });
        CHECK(p.slot == 0 || p.slot == 1);
        t.close(p.slot);
    }
    // a client that is gone: its place in the queue is given up
    int said = 0;
    CHECK(t.open(big.data(), ab, 2000, [&](bool, int, int) { return ++said < 3; }).slot == -1);
    CHECK(said == 3 && t.waiting() == 3);
    t.close(2);
    for (auto& x : w) x.join();
    CHECK(order == (std::vector<int>{0, 1, 2}) && over == 3);
    CHECK(t.waiting() == 0 && t.busy_slots() == 0);
    // gone at the moment it got the slot: the slot is free again
    CHECK(t.open(big.data(), ab, 2000).slot == 2);
    std::thread x([&] { CHECK(t.open(big.data(), ab, 2000, [](bool on, int, int) { return on; }).slot == -1); });
    while (t.waiting() == 0) std::this_thread::sleep_for(1ms);
    std::this_thread::sleep_for(60ms);                          // it has been told that it waits
    t.close(2);
    x.join();
    CHECK(t.busy_slots() == 0);
}

// Two that need the large slot, in many parts, and small ones all the time: each part waits for at most one of the other.
static void test_no_starvation() {
    NcEngine e;
    std::string err;
    e.load(sizes({1000, 1000, 3000}), err);
    NcTurns t(e);
    std::vector<int> parts;
    std::mutex m;
    std::atomic<int> left{2};
    std::vector<std::thread> w;
    for (int k = 0; k < 2; ++k)
        w.emplace_back([&, k] {
            auto ids = prompt(k, 1500);
            for (int part = 0; part < 40; ++part) {
                NcSlotView v(t);
                std::string er;
                const int have = v.reuse_prefix(ids.data(), {(int)ids.size(), 100, 1}, er, 1500);
                CHECK(have >= 0 && v.slot() == 2);
                int next = 0;
                CHECK(v.forward_tokens(ids.data() + have, (int)ids.size() - have, false, nullptr, &next, er));
                v.save_prefix_checkpoint();
                ids.push_back(next);
                { std::lock_guard<std::mutex> l(m); parts.push_back(k); }
                std::this_thread::sleep_for(500us);
            }
            --left;
        });
    int small = 0;
    while (left > 0) {
        const auto ids = prompt(100 + small, 200);
        NcSlotView v(t);
        std::string er;
        CHECK(v.reuse_prefix(ids.data(), {200, 100, 1}, er, 200) >= 0 && v.slot() < 2);
        CHECK(v.forward_tokens(ids.data() + v.cur_pos(), 200 - v.cur_pos(), false, nullptr, nullptr, er));
        ++small;
    }
    for (auto& x : w) x.join();
    int longest = 0, run = 0, a = 0, b = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        run = i && parts[i] == parts[i - 1] ? run + 1 : 1;
        if (a < 40 && b < 40) longest = std::max(longest, run);
        ++(parts[i] ? b : a);
    }
    CHECK(small > 10 && longest <= 3);
    std::printf("two in the large slot: at most %d parts in a row, %d small ones meanwhile\n", longest, small);
}

static void test_move_and_ends() {
    g_pretend_ckpt = false;
    NcEngine e;
    std::string err;
    e.load(sizes({500, 500, 900}), err);
    NcTurns t(e);
    auto ids = prompt(7, 450);
    int next = 0;
    {
        NcSlotView v(t);
        CHECK(v.reuse_prefix(ids.data(), {450, 40, 10}, err, 450) == 0 && v.slot() == 0 && v.ctx() == 500);
        CHECK(v.forward_tokens(ids.data(), 450, false, nullptr, &next, err));
        while (v.cur_pos() < 500) {                             // to the last row of the slot
            ids.push_back(next);
            CHECK(v.forward_and_sample(&ids.back(), 1, 0, 1, 0, 0, 0, &next, err));
        }
        ids.push_back(next);
        CHECK(!v.forward_and_sample(&ids.back(), 1, 0, 1, 0, 0, 0, &next, err));   // and not one further
        CHECK(!v.forward_tokens(ids.data(), 100, false, nullptr, nullptr, err));
    }
    {   // the pretend engine checks every row and the state before and after the move
        NcSlotView v(t);
        CHECK(v.reuse_prefix(ids.data(), {501, 40, 10}, err, 450) == 500 && v.slot() == 2 && v.ctx() == 900);
        const auto u = t.use();
        CHECK(u[0].tokens == 0 && !u[0].busy && u[2].tokens == 500 && u[2].busy);
        CHECK(v.forward_tokens(&ids.back(), 1, false, nullptr, &next, err));
        // the same as one that was in the large slot all the time
        NcEngine one;
        one.load(sizes({900}), err);
        int want = 0;
        CHECK(one.forward_tokens(ids.data(), (int)ids.size(), false, nullptr, &want, err) && want == next);
    }
    {   // the slot it left is taken first by the next one, and has nothing of it
        const auto other = prompt(8, 100);
        NcSlotView v(t);
        CHECK(v.reuse_prefix(other.data(), {100, 40, 10}, err, 100) == 0 && v.slot() == 0);
    }
    e.select_slot(0);
    CHECK(!e.move_slot_here(0, err));
    CHECK(!e.move_slot_here(2, err));                           // from the large one into a small one it does not fit
}

// A reply in parts, written with one view per part like the HTTP server does.
struct Parts {
    std::vector<int> ids;   // read by the model
    int next = 0;           // sampled, not read
    bool ended = false;
    void begin(NcTurns& t, std::vector<int> prompt, int room = 40) {
        ids = std::move(prompt);
        NcSlotView v(t);
        std::string e;
        const int have = v.reuse_prefix(ids.data(), {(int)ids.size(), room, 10}, e, (int)ids.size());
        CHECK(have >= 0 && v.forward_tokens(ids.data() + have, (int)ids.size() - have, false, nullptr, &next, e));
        v.save_prefix_checkpoint(1);
        write(v, 5);
    }
    void write(NcSlotView& v, int n) {
        std::string e;
        for (int i = 0; i < n; ++i) { ids.push_back(next); CHECK(v.forward_and_sample(&ids.back(), 1, 0, 1, 0, 0, 0, &next, e)); }
        v.ckpt_mark_later(4);
    }
    // Goes on; returns the tokens that were there without reading.
    int go_on(NcTurns& t, int n, int room = 10, int* slot = nullptr) {
        auto all = ids;
        all.push_back(next);
        NcSlotView v(t);
        std::string e;
        const int have = v.reuse_prefix(all.data(), {(int)all.size(), room, 10}, e, (int)ids.size());
        if (slot) *slot = v.slot();
        if (have < (int)ids.size()) CHECK(v.forward_tokens(ids.data() + have, (int)ids.size() - have, false, nullptr, nullptr, e));
        write(v, n);
        return have;
    }
};

static void test_saved_later() {
    g_pretend_ckpt = true;
    auto points = [] { return (int)g_pretend_points.load(); };
    for (const bool later : {true, false}) {
        g_pretend_later = later;
        NcEngine e;
        std::string err;
        e.load(sizes({1000, 1000, 3000}), err);
        NcTurns t(e);
        Parts a, b, c, d;
        int p0 = points();
        a.begin(t, prompt(1, 300));
        CHECK(points() - p0 == (later ? 1 : 2));        // the prompt's end; and the pause
        p0 = points();
        for (int i = 0; i < 20; ++i) { const int at = (int)a.ids.size(); CHECK(a.go_on(t, 7) == at); }
        CHECK(points() - p0 == (later ? 0 : 20));       // resumed in its own slot: nothing
        // two others take its slot: saved once, where it stopped, and it goes on from there
        b.begin(t, prompt(2, 300));
        c.begin(t, prompt(3, 300));                     // the third one is the large slot's or a's
        d.begin(t, prompt(4, 300));
        b.go_on(t, 3); c.go_on(t, 3); d.go_on(t, 3);
        const uint64_t loads = g_pretend_loads;
        const int at = (int)a.ids.size();
        CHECK(a.go_on(t, 5) == at);                     // not one token is read again
        CHECK(g_pretend_loads == loads + 1);
        // each as if it had been alone
        NcEngine one;
        one.load(sizes({3000}), err);
        for (Parts* x : {&a, &b, &c, &d}) {
            int want = 0;
            one.reset_state();
            CHECK(one.forward_tokens(x->ids.data(), (int)x->ids.size(), false, nullptr, &want, err) && want == x->next);
        }
        // a pause and a move to a larger slot; then the small one is taken by others at once
        Parts m;
        m.begin(t, prompt(5, 980), 10);
        int slot = -1;
        CHECK(m.go_on(t, 5, 10, &slot) == 985 && slot < 2);
        const uint64_t moves = g_pretend_moves;
        p0 = points();
        CHECK(m.go_on(t, 5, 10, &slot) == 990 && slot == 2 && g_pretend_moves == moves + 1);
        CHECK(points() - p0 == 1);                      // before the move, or at the pause after it
        for (int k = 0; k < 3; ++k) { Parts x; x.begin(t, prompt(10 + k, 200)); }
        CHECK(m.go_on(t, 5, 10, &slot) == 995 && slot == 2);
        // one that is never resumed: its slot is given away like any other, and its last save point is there afterwards
        Parts gone;
        gone.begin(t, prompt(7, 200));
        for (int k = 0; k < 6; ++k) { Parts x; x.begin(t, prompt(20 + k, 150)); }
        CHECK(t.busy_slots() == 0 && t.waiting() == 0);
        const int g = (int)gone.ids.size();
        CHECK(gone.go_on(t, 1) == g);
        // another prompt with the same start is not that reply: saved first, so the reply can still go on where it was
        Parts p;
        p.begin(t, prompt(8, 200));
        auto longer = p.ids;
        longer.push_back(p.next);
        for (int k = 0; k < 40; ++k) longer.push_back(77 + k);
        p0 = points();
        Parts q;
        q.begin(t, longer);
        CHECK(points() - p0 == 2);                      // later: p's pause and q's prompt; else q's prompt and q's pause
        const int pp = (int)p.ids.size();
        CHECK(p.go_on(t, 2) == pp);
        // the engine ends: all that is paused is on disk
        t.save_all();
        CHECK(e.ckpt_idle());
        p0 = points();
        t.save_all();
        CHECK(points() == p0);
    }
    g_pretend_later = true;
    // a long part still gets a save point every so many tokens
    g_pretend_chunk = 50;
    NcEngine e;
    std::string err;
    e.load(sizes({3000}), err);
    NcTurns t(e);
    Parts a;
    a.begin(t, prompt(9, 100));
    const int p0 = points();
    for (int i = 0; i < 30; ++i) a.go_on(t, 10);
    CHECK(points() - p0 == 6);                          // 300 tokens
    g_pretend_chunk = 2048;
}

static void test_trim() {
    // two conversations: as the rule for two always was
    for (int a = 0; a <= 5; ++a) for (int b = 0; b <= 5; ++b) {
        std::vector<int> g[2] = {std::vector<int>((size_t)a), std::vector<int>((size_t)b)}, w[2] = {g[0], g[1]};
        nc_trim_guesses(g, 2, 6);
        while (w[0].size() + w[1].size() > 4) w[w[1].size() >= w[0].size() ? 1 : 0].pop_back();
        CHECK(g[0].size() == w[0].size() && g[1].size() == w[1].size());
    }
    std::mt19937_64 rng(5);
    for (int k = 0; k < 3000; ++k) {
        const int n = 2 + (int)(rng() % 3);
        std::vector<int> g[4], w[4];
        int before = n, after = n;
        for (int i = 0; i < n; ++i) { for (int j = (int)(rng() % 6); j > 0; --j) g[i].push_back((int)rng()); w[i] = g[i]; before += (int)g[i].size(); }
        nc_trim_guesses(g, n, NC_SHARED_ROWS);
        bool ok = true;
        for (int i = 0; i < n; ++i) { after += (int)g[i].size(); ok = ok && std::equal(g[i].begin(), g[i].end(), w[i].begin()); }   // only the last ones go
        if (!ok || after != std::min(before, NC_SHARED_ROWS)) { CHECK(false); break; }
    }
}

// Up to four conversations in a pass: who is in it, one that ends or pauses in the middle, one that is slow, a full slot.
static void test_shared_passes() {
    g_pretend_step_us = 300;                                // a pass takes a moment, so that those that write meet
    for (const int convs : {2, 3, 4}) for (const bool guesses : {false, true}) {
        auto o = sizes({1200, 1200, 1200, 3000});
        o.lookup_min_match = guesses ? 6 : 0;
        NcEngine e;
        std::string err;
        e.load(o, err);
        NcTurns t(e);
        t.set_pass_convs(convs);
        const int len[4] = {900, 300, 600, 60};             // they end at different times
        std::vector<int> got[4];
        std::atomic<int> ready{0};
        std::vector<std::thread> w;
        for (int k = 0; k < 4; ++k) w.emplace_back([&, k] {
            auto ids = prompt(40 + k, 100 + 30 * k);
            const size_t start = ids.size();
            int next = 0;
            std::string er;
            std::mt19937_64 rng(k);
            bool first = true;
            while (ids.size() < start + (size_t)len[k]) {   // in parts of 50: a pause gives the slot back
                NcSlotView v(t);
                auto ask = ids;
                if (!first) ask.push_back(next);
                const int have = v.reuse_prefix(ask.data(), {(int)ask.size(), 1000, 10}, er, (int)start);
                CHECK(have == (first ? 0 : (int)ids.size()));
                if (first) { CHECK(v.forward_tokens(ids.data(), (int)ids.size(), false, nullptr, &next, er)); ++ready; while (ready < 4) std::this_thread::sleep_for(100us); }
                first = false;
                for (size_t part = ids.size() + 50; ids.size() < part;) {
                    std::vector<int> out;
                    ids.push_back(next);
                    const bool ok = guesses ? v.step_mtp_sample(next, 5, NcSamplingParams{}, rng, out, er) : v.forward_and_sample(&next, 1, 0, 1, 0, 0, 0, &next, er);
                    CHECK(ok);
                    if (!ok) return;
                    if (guesses) { ids.insert(ids.end(), out.begin(), out.end() - 1); next = out.back(); }
                    CHECK(v.cur_pos() == (int)ids.size());
                }
                v.ckpt_mark_later(4);
            }
            ids.push_back(next);
            got[k] = std::move(ids);
        });
        for (auto& x : w) x.join();
        CHECK(t.busy_slots() == 0);
        NcEngine one;
        one.load(sizes({3000}), err);
        for (int k = 0; k < 4; ++k) {                       // each as alone, token by token
            const size_t start = 100 + 30 * (size_t)k;
            one.reset_state();
            int next = 0;
            CHECK(one.forward_tokens(got[k].data(), (int)start, false, nullptr, &next, err));
            bool same = true;
            for (size_t i = start; i < got[k].size() && same; ++i) {
                same = got[k][i] == next;
                if (i + 1 < got[k].size()) one.forward_tokens(&got[k][i], 1, false, nullptr, &next, err);
            }
            CHECK(same);
        }
        if (convs > 2) {
            const auto p = t.passes();
            std::printf("up to %d in a pass%s: %llu / %llu / %llu / %llu passes with 1 / 2 / 3 / 4\n", convs, guesses ? ", guesses" : "",
                        (unsigned long long)p[0], (unsigned long long)p[1], (unsigned long long)p[2], (unsigned long long)p[3]);
            CHECK(convs == 4 || p[3] == 0);
            CHECK(p[(size_t)convs - 1] > (guesses ? 10 : 50));
            if (!guesses) CHECK(p[0] + 2 * p[1] + 3 * p[2] + 4 * p[3] == 900 + 300 + 600 + 100);   // 60 are written in two parts
        }
    }
    {   // one whose client is slow: the others wait for it now and then, not at every token; one in a full slot fails alone
        NcEngine e;
        std::string err;
        e.load(sizes({300, 1200, 1200, 3000}), err);
        NcTurns t(e);
        t.set_pass_convs(4);
        std::atomic<int> ready{0}, left{3}, bad{0};
        std::vector<double> took(4);
        std::vector<std::thread> w;
        for (int k = 0; k < 4; ++k) w.emplace_back([&, k] {
            auto ids = prompt(60 + k, k == 0 ? 200 : 100);
            NcSlotView v(t);
            std::string er;
            int next = 0;
            CHECK(v.reuse_prefix(ids.data(), {(int)ids.size(), k == 0 ? 50 : 1000, 10}, er, 100) == 0);
            CHECK(v.forward_tokens(ids.data(), (int)ids.size(), false, nullptr, &next, er));
            ++ready;
            while (ready < 4) std::this_thread::sleep_for(100us);
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < (k == 0 ? 101 : 400); ++i) {
                const bool ok = v.forward_and_sample(&next, 1, 0, 1, 0, 0, 0, &next, er);
                if (!ok) { ++bad; CHECK(k == 0 && i == 100); break; }
                if (k == 3) { std::this_thread::sleep_for(60ms); if (left < 3) break; }
            }
            took[(size_t)k] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (k == 1 || k == 2) --left;
        });
        for (auto& x : w) x.join();
        CHECK(bad == 1);
        CHECK(took[1] < 4.0);                               // 400 passes that each waited 30 ms would be 12 s
        std::printf("beside a slow one: 400 tokens in %.2f s\n", took[1]);
    }
    g_pretend_step_us = 0;
}

// ---- forgetting (INF-21)

static const int MARK = 2000000;   // the words of chat k are MARK + k
static std::vector<int> chat_prompt(int start, int k, int n) {
    auto v = prompt(1000, start);
    for (int i = 0; i < n; ++i) v.push_back(i % 3 ? MARK + k : 10 + i % 900);
    return v;
}
static NcKeepId keep_of(int k) { return nc_keep_id("chat-" + std::to_string(k)); }
// What is left of a text from token `from` on, anywhere: in the slots' rows and lists, the save buffers, or the store's files.
static std::string left_of(NcTurns& t, const std::vector<std::vector<int>>& texts, size_t from, int word) {
    std::set<uint64_t> own;
    for (const auto& text : texts) {
        uint64_t s = 0x1234;
        for (size_t i = 0; i < text.size(); ++i) { s = nc_mix64(s ^ (uint64_t)(uint32_t)text[i]); if (i >= from) own.insert(s); }
    }
    std::vector<uint64_t> states;
    std::vector<int> toks;
    std::string dir, out;
    t.take(0);
    nc_pretend_memory(t.eng, states, toks, dir);
    t.give();
    for (const uint64_t x : states) if (own.count(x)) { out += "a row or state; "; break; }
    if (std::find(toks.begin(), toks.end(), word) != toks.end()) out += "a token; ";
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        std::ifstream f(e.path(), std::ios::binary);
        std::string b((std::istreambuf_iterator<char>(f)), {});
        if (b.find(std::string(reinterpret_cast<const char*>(&word), 4)) != std::string::npos) out += "a token in " + e.path().extension().string() + "; ";
        for (size_t i = 4096; i + 8 <= b.size(); i += 8) {
            uint64_t v;
            std::memcpy(&v, b.data() + i, 8);
            if (own.count(v)) { out += "a row in " + e.path().extension().string() + "; "; break; }
        }
    }
    return out;
}

static void test_forget() {
    g_pretend_ckpt = true;
    NcEngine e;
    std::string err;
    e.load(sizes({1000, 1000, 3000}), err);
    NcTurns t(e);
    auto say = [&](const std::vector<int>& ids, int who, int n, int* slot = nullptr) {   // reads, writes n, returns the whole text
        NcSlotView v(t);
        v.set_keep(who < 0 ? NcKeepId{} : keep_of(who), nullptr);
        std::string er;
        const int have = v.reuse_prefix(ids.data(), {(int)ids.size(), 50, 10}, er, (int)ids.size());
        if (slot) *slot = v.slot();
        auto all = ids;
        int next = 0;
        CHECK(have >= 0 && v.forward_tokens(ids.data() + have, (int)ids.size() - have, false, nullptr, &next, er));
        v.save_prefix_checkpoint(1);
        for (int i = 0; i < n; ++i) { all.push_back(next); CHECK(v.forward_and_sample(&next, 1, 0, 1, 0, 0, 0, &next, er)); }
        v.save_prefix_checkpoint(3);
        return all;
    };
    auto have_of = [&](const std::vector<int>& ids, int who) {   // what is there of it
        NcSlotView v(t);
        v.set_keep(who < 0 ? NcKeepId{} : keep_of(who), nullptr);
        std::string er;
        auto more = ids;
        more.push_back(5);
        return v.reuse_prefix(more.data(), {(int)more.size(), 50, 10}, er, (int)more.size());
    };
    // one that is alone in its slot
    const auto a = say(chat_prompt(60, 1, 200), 1, 30);
    CHECK(!left_of(t, {a}, 61, MARK + 1).empty());              // the test sees what is there
    CHECK(t.forget(keep_of(1), err));
    CHECK(left_of(t, {a}, 0, MARK + 1).empty());                 // nobody else: the beginning went, too
    CHECK(t.forget(keep_of(1), err) && t.forget(keep_of(77), err) && !t.forget({}, err));
    // behind a shorter one with the same start in the same slot; and in its list of save points
    {
        NcEngine one;
        one.load(sizes({1000}), err);
        NcTurns u(one);
        auto read = [&](std::vector<int> ids, int who) {
            NcSlotView v(u);
            v.set_keep(keep_of(who), nullptr);
            std::string er;
            const int have = v.reuse_prefix(ids.data(), {(int)ids.size(), 50, 10}, er, (int)ids.size());
            CHECK(v.forward_tokens(ids.data() + have, (int)ids.size() - have, false, nullptr, nullptr, er));
            v.save_prefix_checkpoint(1);
        };
        const auto all = chat_prompt(60, 2, 700);
        read(std::vector<int>(all.begin(), all.begin() + 300), 2);
        read(all, 2);
        auto part = std::vector<int>(all.begin(), all.begin() + 400);
        read(part, 3);                                           // the same words up to 400: behind them lie the other's
        CHECK(left_of(u, {all}, 400, -1).find("row or") != std::string::npos);
        CHECK(u.forget(keep_of(2), err) && left_of(u, {all}, 400, -1).empty());
        CHECK(one.slot_match(0, all.data(), 700, nullptr) == 400);   // and the other still stands where it did
    }
    const auto b = say(chat_prompt(60, 2, 700), 2, 100);
    int slot = -1;
    auto c0 = chat_prompt(60, 2, 700);
    c0.resize(300);                                              // a branch of it that begins again earlier
    const auto c = say(c0, 3, 5, &slot);
    CHECK(t.forget(keep_of(2), err));
    CHECK(left_of(t, {b}, 306, -1).empty());                     // all that only the first one had
    CHECK(have_of(c, 3) == (int)c.size());                          // the branch goes on where it was
    CHECK(t.forget(keep_of(3), err) && left_of(t, {b, c}, 0, MARK + 2).empty());
    // moved to a larger slot: the rows it left in the small one, too
    const auto d = say(chat_prompt(60, 4, 800), 4, 90);
    auto d2 = d;
    for (int i = 0; i < 60; ++i) d2.push_back(MARK + 4);
    const uint64_t moves = g_pretend_moves;
    const auto d3 = say(d2, 4, 20, &slot);
    CHECK(slot == 2 && g_pretend_moves == moves + 1);
    CHECK(t.forget(keep_of(4), err) && left_of(t, {d3}, 0, MARK + 4).empty());
    // nobody's stays, and what it shares with one that goes
    const auto n = say(chat_prompt(60, 5, 200), -1, 10), m = say(chat_prompt(60, 6, 200), 6, 10);
    CHECK(t.forget(keep_of(6), err) && left_of(t, {m}, 61, MARK + 6).empty());
    CHECK(have_of(n, -1) == (int)n.size());
    // after a hundred conversations in one slot their rests are wiped without being asked
    for (int k = 100; k < 200; ++k) { const auto x = chat_prompt(60, k, 900 - 5 * (k - 100)); (void)x; say(x, k, 2); }
    for (int k = 100; k < 200; ++k) CHECK(t.forget(keep_of(k), err));
    for (int k = 100; k < 200; k += 7) CHECK(left_of(t, {chat_prompt(60, k, 900 - 5 * (k - 100))}, 61, MARK + k).empty());
}

// Many conversations at once, in parts, in slots that don't suffice, some branches of others; some are deleted at any moment:
// while they wait, read, write or are paused. Then nothing of them is left, and the others say what they say alone.
static void test_forget_at_once() {
    std::atomic<int> refused{0}, ended{0}, finished{0};
    double longest = 0;
    for (int round = 0; round < 12; ++round) {
        g_pretend_step_us = round % 2 ? 60 : 20;
        g_pretend_chunk = 100;
        g_pretend_pool = round % 3 == 2 ? 600000 : 1ull << 40;   // also with a pool that is always full
        auto o = sizes({700, 700, 1500, 3000});
        o.lookup_min_match = round % 4 == 3 ? 6 : 0;
        NcEngine e;
        std::string err;
        e.load(o, err);
        NcTurns t(e);
        t.set_pass_convs(round % 4 == 0 ? 2 : 4);
        t.set_wait_word(20ms);
        NcKeepBook book;
        const int N = 14;
        struct Chat { std::vector<int> first; std::vector<std::vector<int>> said; std::vector<int> text; int next = 0; bool deleted = false, done = false; std::mutex m; };
        std::vector<Chat> chats(N);
        std::mt19937_64 rng((uint64_t)round + 5);
        for (int k = 0; k < N; ++k) {
            const int len = 30 + (int)(rng() % 900);
            chats[(size_t)k].first = chat_prompt(60, k, len);
            if (k % 5 == 4) {   // begins as the one before it, with that one's words
                auto v = chats[(size_t)k - 1].first;
                v.resize(60 + (v.size() - 60) / 2);
                for (int i = 0; i < 100; ++i) v.push_back(MARK + k);
                chats[(size_t)k].first = v;
            }
        }
        const uint64_t base = rng();
        std::vector<std::thread> w;
        for (int k = 0; k < N; ++k) w.emplace_back([&, k] {
            Chat& c = chats[(size_t)k];
            std::mt19937_64 r(base + (uint64_t)k);
            auto ids = c.first;
            int next = 0;
            bool begun = false;
            const size_t want = ids.size() + 150 + r() % 500;
            while (ids.size() < want) {
                {
                NcKeepUse use(book);
                NcSlotView v(t);
                if (!use.enter(keep_of(k))) { ++refused; return; }
                v.set_keep(keep_of(k), use.flag());
                auto ask = ids;
                if (begun) ask.push_back(next);
                std::string er;
                const int have = v.reuse_prefix(ask.data(), {(int)ask.size(), 60, 20}, er, (int)c.first.size(), r() % 2 ? NcTurns::OnWait([](bool, int, int) { return true; }) : NcTurns::OnWait());
                if (have < 0) { CHECK(use.gone()); ++ended; return; }
                bool ok = have >= (int)ids.size() || v.forward_tokens(ids.data() + have, (int)ids.size() - have, false, nullptr, begun ? nullptr : &next, er);
                if (ok && !begun) v.save_prefix_checkpoint(1);
                begun = begun || ok;
                std::mt19937_64 g(1);
                for (size_t part = ids.size() + 1 + r() % 80; ok && ids.size() < part;) {
                    if (use.gone()) { ok = false; break; }
                    if (v.cur_pos() + 1 > v.ctx()) break;          // full: it goes on in a larger one
                    ids.push_back(next);
                    if (o.lookup_min_match) {
                        std::vector<int> out;
                        ok = v.step_mtp_sample(next, 5, NcSamplingParams{}, g, out, er);
                        if (ok) { ids.insert(ids.end(), out.begin(), out.end() - 1); next = out.back(); }
                    } else ok = v.forward_and_sample(&next, 1, 0, 1, 0, 0, 0, &next, er);
                }
                { std::lock_guard<std::mutex> l(c.m); c.text = ids; c.next = next; }
                if (!ok || use.gone()) { CHECK(use.gone()); ++ended; return; }
                v.ckpt_mark_later(4);
                }
                if (r() % 2) std::this_thread::sleep_for(std::chrono::microseconds(r() % 6000));   // paused: deleted now, it is refused
            }
            c.done = true;
            ++finished;
        });
        std::set<int> gone;
        for (int d = 0; d < 7; ++d) {
            std::this_thread::sleep_for(std::chrono::milliseconds(rng() % 25));
            const int k = (int)(rng() % N);
            const auto t0 = std::chrono::steady_clock::now();
            book.bury(keep_of(k));
            t.wake();
            CHECK(book.wait_left(keep_of(k), 5000ms));
            std::string er;
            CHECK(t.forget(keep_of(k), er));
            longest = std::max(longest, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            gone.insert(k);
            // its own words: from its first one, or for a branch from where it leaves the other
            const auto& f = chats[(size_t)k].first;
            const size_t from = (size_t)(std::find(f.begin(), f.end(), MARK + k) - f.begin());
            // the words of one that has a living branch stay with the branch
            const bool shared = k % 5 == 3 && !gone.count(k + 1);
            std::vector<int> text;
            { std::lock_guard<std::mutex> l(chats[(size_t)k].m); text = chats[(size_t)k].text; }
            if (text.empty()) text = f;
            const std::string left = left_of(t, {text}, shared ? 60 + (f.size() - 60) / 2 : from, shared ? -1 : MARK + k);
            CHECK(left.empty());
            if (!left.empty()) std::fprintf(stderr, "round %d, chat %d%s: %s\n", round, k, shared ? " (shared)" : "", left.c_str());
        }
        for (auto& x : w) x.join();
        CHECK(t.busy_slots() == 0 && t.waiting() == 0);
        NcEngine one;
        one.load(sizes({3000}), err);
        for (int k = 0; k < N; ++k) {
            Chat& c = chats[(size_t)k];
            CHECK(c.done || gone.count(k));
            if (!c.done) continue;
            one.reset_state();
            int next = 0;
            CHECK(one.forward_tokens(c.first.data(), (int)c.first.size(), false, nullptr, &next, err));
            bool same = true;
            for (size_t i = c.first.size(); i < c.text.size() && same; ++i) { same = c.text[i] == next; one.forward_tokens(&c.text[i], 1, false, nullptr, &next, err); }
            CHECK(same && next == c.next);
        }
        for (int k = 0; k < N; ++k) CHECK(t.forget(keep_of(k), err));
        std::vector<uint64_t> st;
        std::vector<int> tk;
        std::string dir;
        nc_pretend_memory(e, st, tk, dir);
        int files = 0;
        for (const auto& f : std::filesystem::directory_iterator(dir)) files += f.path().filename() != "identity.txt";
        CHECK(files == 0);                                       // all forgotten: an empty store
    }
    g_pretend_step_us = 0;
    g_pretend_chunk = 2048;
    g_pretend_pool = 1ull << 40;
    CHECK(refused + ended > 20 && finished > 60);
    std::printf("deleted at any moment: %d ended early, %d refused later, %d others finished; longest %.0f ms\n", ended.load(), refused.load(), finished.load(), longest);
}

int main() {
    test_pick();
    test_trim();
    test_waiting();
    test_no_starvation();
    test_move_and_ends();
    test_saved_later();
    test_shared_passes();
    test_forget();
    test_forget_at_once();
    std::printf("nc_slots_test: %d passed, %d failed\n", g_pass.load(), g_fail.load());
    return g_fail ? 1 : 0;
}
