// Slots of different sizes (nc_slot_pick.hpp, nc_slots.hpp) on the pretend engine: which slot, who waits, moving, the ends.
#include "nc_slots.hpp"
#include "nc_mmproj.hpp"
#include <atomic>
#include <cstdio>
#include <thread>

using namespace strata::nemochonk;
using namespace std::chrono_literals;
namespace strata::nemochonk { extern bool g_pretend_ckpt; }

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

int main() {
    test_pick();
    test_waiting();
    test_no_starvation();
    test_move_and_ends();
    std::printf("nc_slots_test: %d passed, %d failed\n", g_pass.load(), g_fail.load());
    return g_fail ? 1 : 0;
}
