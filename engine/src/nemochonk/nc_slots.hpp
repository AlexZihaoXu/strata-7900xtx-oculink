// Several conversations on one engine (--slots N). One HTTP worker thread runs the engine at a time: each call takes a
// turn (first come, first served) and puts its own conversation in place first. Between chunks, a long prompt lets a
// prompt with less left to read go first, and leaves a conversation that writes some time before it continues.
#pragma once
#include "nc_engine.hpp"
#include "nc_slot_pick.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace strata::nemochonk {

class NcTurns {
public:
    using Clock = std::chrono::steady_clock;
    enum Phase { IDLE = 0, READING = 1, WRITING = 2 };

    explicit NcTurns(NcEngine& e) : eng(e), slots_((size_t)e.slots()) {
        if (const char* s = std::getenv("STRATA_GAP_SHARE")) share_ = std::max(0.0, std::atof(s));
        if (const char* s = std::getenv("STRATA_PAIR")) pair_ = std::atoi(s) != 0;
        if (const char* s = std::getenv("STRATA_PASS_CONVS")) set_pass_convs(std::atoi(s));
        if (!pair_ || convs_ < 2) { pair_ = false; convs_ = 1; }
        if (e.slots() > 1) e.set_turn_hooks([this](int left) { return other_work(left); }, [this] { gap(); });
        e.set_stop_hook([this] {
            std::lock_guard<std::mutex> l(m_);
            return slots_[(size_t)eng.active_slot()].stopped();
        });
    }
    ~NcTurns() { eng.set_turn_hooks(nullptr, nullptr); eng.set_stop_hook(nullptr); }
    NcTurns(const NcTurns&) = delete;
    NcTurns& operator=(const NcTurns&) = delete;

    // Takes the turn and puts conversation s in place. Slots are only swapped under the lock, so the state of a slot that
    // is not busy can be read under the lock at any time.
    void take(int s) { std::unique_lock<std::mutex> l(m_); take_locked(l, s); }
    void give() {
        { std::lock_guard<std::mutex> l(m_); ++serving_; }
        cv_.notify_all();
    }

    // Said while a request waits for a slot: `fits` slots are large enough for it, and with it `waiting` requests wait for one
    // of them. on = false: it has one now. Also called every few seconds meanwhile (again on = true). false: nobody is there
    // any more, and the request gives up.
    using OnWait = std::function<bool(bool on, int fits, int waiting)>;

    // Waits for a slot that is large enough and returns it, and the slot to move the conversation from, if it is in one that
    // became too small: both belong to the caller then. Requests are served in the order they came, but one that waits for a
    // large slot does not hold up those that fit elsewhere. slot -1: given up.
    // `turn` is the length of the turn's prompt: less than n when a paused reply goes on (its own text counts as written).
    // `stop`: once it is true (and wake() was called) the request gives up as well; it is looked at until the slot is given back.
    using Stop = const std::atomic<bool>*;
    NcSlotPick open(const int* ids, const NcSlotAsk& ask, int turn, const OnWait& on_wait = nullptr, Stop stop = nullptr) {
        std::unique_lock<std::mutex> l(m_);
        Waiter w{ids, ask, turn, {}, false, stop};
        auto over = [&] { return w.served || (stop && *stop); };
        waiters_.push_back(&w);
        serve_locked();
        // The last reply of a slot may still be putting its save point away: that is not worth a word.
        if (!w.served && on_wait) cv_.wait_for(l, std::min(grace_, wait_word_), over);
        bool there = true;
        if (!over() && on_wait) {
            while (!over() && there) {
                const auto now = now_locked(nullptr, 0);
                const int fits = nc_slots_that_fit(now, ask);
                int waiting = 0;
                for (const Waiter* x : waiters_) waiting += nc_slots_that_fit(now, x->ask) <= fits;
                l.unlock();
                there = on_wait(true, fits, waiting);
                l.lock();
                if (there) cv_.wait_for(l, wait_word_, over);
            }
            if (there && w.served) {
                l.unlock();
                there = on_wait(false, 0, 0);
                l.lock();
            }
        }
        if (there) cv_.wait(l, over);
        if (there && !(stop && *stop)) return w.pick;
        if (!w.served) waiters_.erase(std::find(waiters_.begin(), waiters_.end(), &w));
        else {
            free_locked(w.pick.slot, false);
            if (w.pick.from >= 0) free_locked(w.pick.from, false);
            serve_locked();
            cv_.notify_all();
        }
        return {};
    }
    void wake() {
        { std::lock_guard<std::mutex> l(m_); }
        cv_.notify_all();
    }
    // The conversation was deleted; none of its requests has a slot any more.
    bool forget(const NcKeepId& who, std::string& err) {
        take(0);
        const bool ok = eng.forget(who, err);
        {
            std::lock_guard<std::mutex> l(m_);
            for (int i = 0; i < (int)slots_.size(); ++i) {
                auto& x = slots_[(size_t)i];
                int held = 0;
                eng.slot_match(i, nullptr, 0, &held);
                x.tokens = held;
                if (held == 0 && !x.busy) { x.prompt = 0; x.used = 0; }
            }
        }
        give();
        return ok;
    }
    void close(int s) {
        {
            std::lock_guard<std::mutex> l(m_);
            free_locked(s, true);
            serve_locked();
        }
        cv_.notify_all();
    }
    // The conversation was moved out of this slot: it is empty, and the first one to be taken again.
    void emptied(int s) {
        {
            std::lock_guard<std::mutex> l(m_);
            auto& x = slots_[(size_t)s];
            free_locked(s, false);
            x.used = 0;
            x.prompt = x.tokens = 0;
            serve_locked();
        }
        cv_.notify_all();
    }
    // The engine is about to end: saves what is not saved yet, between two steps. Returns before the files are written.
    void save_all() {
        take(0);
        eng.ckpt_save_all();
        give();
    }
    void holds(int s, int tokens) { std::lock_guard<std::mutex> l(m_); slots_[(size_t)s].tokens = tokens; }
    struct SlotUse { int ctx = 0, tokens = 0; bool busy = false; };
    std::vector<SlotUse> use() {
        std::lock_guard<std::mutex> l(m_);
        std::vector<SlotUse> r;
        for (int i = 0; i < (int)slots_.size(); ++i) r.push_back({eng.slot_ctx(i), slots_[(size_t)i].tokens, slots_[(size_t)i].busy});
        return r;
    }
    int waiting() { std::lock_guard<std::mutex> l(m_); return (int)waiters_.size(); }
    // One writing step. Two conversations that write at the same time meet here and share one pass.
    struct Step {
        int slot = 0, tok = 0;
        NcSamplingParams sp;
        uint64_t seed = 0;
        bool reset = false;   // clear the slot's stats first
        bool draft = false;   // may guess from earlier text
        int depth = 0, pos = 0;
        std::vector<int> out;
        bool ok = false, taken = false, done = false;
        std::string err;
        NcStats st;
    };
    void write(Step& r) {
        if (convs_ > 2) return write_shared(r);
        std::unique_lock<std::mutex> l(m_);
        auto& me = slots_[(size_t)r.slot];
        me.phase = WRITING;
        Step* other = nullptr;
        if (pair_) {
            if (waiting_) {
                other = waiting_;
                waiting_ = nullptr;
                other->taken = true;
            } else if (me.skip > 0) {
                --me.skip;
            } else if (other_locked(r.slot) == 2) {
                waiting_ = &r;
                cv_.wait_for(l, std::chrono::milliseconds(30), [&] { return r.taken || other_locked(r.slot) != 2; });
                if (r.taken) {   // the other conversation runs this step too
                    cv_.wait(l, [&] { return r.done; });
                    return;
                }
                waiting_ = nullptr;
                if (other_locked(r.slot) == 2) me.skip = 8;   // the other one is slow: do not wait for it at every token
            }
        }
        take_locked(l, r.slot);
        if (other && other->reset) { eng.select_slot(other->slot); eng.reset_stats(); eng.select_slot(r.slot); }
        if (r.reset) eng.reset_stats();
        l.unlock();
        if (other) {
            const int tok[2] = {r.tok, other->tok};
            const NcSamplingParams sp[2] = {r.sp, other->sp};
            const uint64_t seed[2] = {r.seed, other->seed};
            const bool draft[2] = {r.draft, other->draft};
            std::vector<int> out[2];
            r.ok = other->ok = eng.step_pair(other->slot, tok, sp, seed, draft, out, r.err);
            other->err = r.err;
            r.out = std::move(out[0]);
            other->out = std::move(out[1]);
        } else if (r.draft) {
            std::mt19937_64 rng(r.seed);
            r.ok = r.sp.temp <= 0.0f ? eng.step_mtp_greedy(r.tok, r.depth, r.out, r.err) : eng.step_mtp_sample(r.tok, r.depth, r.sp, rng, r.out, r.err);
        } else {
            r.out.assign(1, 0);
            r.ok = eng.forward_and_sample(&r.tok, 1, r.sp.temp, r.sp.top_p, r.sp.min_p, r.sp.top_k, r.seed, r.out.data(), r.err);
        }
        if (r.ok) {   // --ckpt-dir: a save point every --ckpt-chunk written tokens (no-op when off)
            eng.ckpt_tick(r.slot);
            if (other) eng.ckpt_tick(other->slot);
        }
        l.lock();
        r.st = eng.stats();
        r.pos = eng.cur_pos();
        if (other) {
            eng.select_slot(other->slot);
            other->st = eng.stats();
            other->pos = eng.cur_pos();
            other->done = true;
        }
        me.tokens = r.pos;
        if (other) slots_[(size_t)other->slot].tokens = other->pos;
        ++(other ? shared_steps_ : single_steps_);
        ++serving_;
        l.unlock();
        cv_.notify_all();
    }
    // The same for up to `convs_` conversations (STRATA_PASS_CONVS=3 or 4). Those that write gather here; the pass starts when
    // it is full or all that write are here, else after 30 ms with those that are. Who came first is taken first.
    void write_shared(Step& r) {
        std::unique_lock<std::mutex> l(m_);
        auto& me = slots_[(size_t)r.slot];
        me.phase = WRITING;
        std::vector<Step*> all{&r};
        if (me.tokens + 1 <= eng.slot_ctx(r.slot)) {   // one without room fails alone, not with the others
            here_.push_back(&r);
            auto full = [&] { return (int)here_.size() >= std::min(convs_, writers_locked() - absent_); };
            for (auto since = Clock::now(); !r.taken && !full();) {   // 30 ms, not counting the time that the others are in a pass
                if (in_pass_ > 0) { cv_.wait(l); since = Clock::now(); }
                else if (cv_.wait_until(l, since + std::chrono::milliseconds(30)) == std::cv_status::timeout) break;
            }
            if (r.taken) {   // another conversation's thread runs this step too
                cv_.wait(l, [&] { return r.done; });
                return;
            }
            // Those that did not come are slow (their client is, or a long prompt was read meanwhile): the next 8 passes don't wait for them.
            if (!full()) { absent_ = writers_locked() - (int)here_.size(); absent_for_ = 8; }
            else if (absent_ > 0 && --absent_for_ <= 0) absent_ = 0;
            here_.erase(std::find(here_.begin(), here_.end(), &r));
            r.taken = true;
            join_locked(all);
        }
        in_pass_ += (int)all.size();
        take_locked(l, r.slot);
        if (r.taken) {   // and those that came while it waited for its turn, behind a long prompt
            const int before = (int)all.size();
            join_locked(all);
            in_pass_ += (int)all.size() - before;
        }
        for (Step* x : all) if (x->reset) { eng.select_slot(x->slot); eng.reset_stats(); }
        eng.select_slot(r.slot);
        l.unlock();
        const int n = (int)all.size();
        if (n > 1) {
            int slot[NC_MAX_SHARED], tok[NC_MAX_SHARED];
            NcSamplingParams sp[NC_MAX_SHARED];
            uint64_t seed[NC_MAX_SHARED];
            bool draft[NC_MAX_SHARED];
            std::vector<int> out[NC_MAX_SHARED];
            for (int i = 0; i < n; ++i) { const Step& x = *all[(size_t)i]; slot[i] = x.slot; tok[i] = x.tok; sp[i] = x.sp; seed[i] = x.seed; draft[i] = x.draft; }
            std::string err;
            const bool ok = eng.step_shared(n, slot, tok, sp, seed, draft, out, err);
            for (int i = 0; i < n; ++i) { Step& x = *all[(size_t)i]; x.ok = ok; x.err = err; x.out = std::move(out[i]); }
        } else if (r.draft) {
            std::mt19937_64 rng(r.seed);
            r.ok = r.sp.temp <= 0.0f ? eng.step_mtp_greedy(r.tok, r.depth, r.out, r.err) : eng.step_mtp_sample(r.tok, r.depth, r.sp, rng, r.out, r.err);
        } else {
            r.out.assign(1, 0);
            r.ok = eng.forward_and_sample(&r.tok, 1, r.sp.temp, r.sp.top_p, r.sp.min_p, r.sp.top_k, r.seed, r.out.data(), r.err);
        }
        for (Step* x : all) if (x->ok) eng.ckpt_tick(x->slot);
        l.lock();
        for (Step* x : all) {
            eng.select_slot(x->slot);
            x->st = eng.stats();
            x->pos = slots_[(size_t)x->slot].tokens = eng.cur_pos();
            x->done = true;   // from here on its thread may go on; x is not used again
        }
        in_pass_ -= n;
        ++(n > 1 ? shared_steps_ : single_steps_);
        ++passes_of_[(size_t)n - 1];
        ++serving_;
        l.unlock();
        cv_.notify_all();
    }
    void join_locked(std::vector<Step*>& all) {
        while ((int)all.size() < convs_ && !here_.empty()) {
            all.push_back(here_.front());
            here_.erase(here_.begin());
            all.back()->taken = true;
        }
    }
    int pass_convs() const { return convs_; }
    void set_pass_convs(int n) { convs_ = std::clamp(n, 1, NC_MAX_SHARED); }   // before the first step
    // Writing passes with 1, 2, 3 and 4 conversations (only counted with STRATA_PASS_CONVS=3 or 4).
    std::array<uint64_t, NC_MAX_SHARED> passes() { std::lock_guard<std::mutex> l(m_); return passes_of_; }
    void step_counts(uint64_t& shared, uint64_t& single) { std::lock_guard<std::mutex> l(m_); shared = shared_steps_; single = single_steps_; }
    void set_phase(int s, Phase p) { std::lock_guard<std::mutex> l(m_); slots_[(size_t)s].phase = p; }
    int busy_slots() {
        std::lock_guard<std::mutex> l(m_);
        int n = 0;
        for (const auto& x : slots_) n += x.busy;
        return n;
    }
    void set_wait_word(std::chrono::milliseconds t) { wait_word_ = t; }   // for tests

    NcEngine& eng;

private:
    struct Slot {
        bool busy = false; Phase phase = IDLE; int left = 0, skip = 0, prompt = 0, tokens = 0; uint64_t used = 0;
        Stop stop = nullptr;   // of the request that has it
        bool stopped() const { return stop && *stop; }
    };
    struct Waiter { const int* ids; NcSlotAsk ask; int turn; NcSlotPick pick; bool served; Stop stop; };

    // The slots as they are; with `ids`, how much of that prompt each free one holds. The state of a slot that is not busy
    // can be read under the lock.
    std::vector<NcSlotNow> now_locked(const int* ids, int n) const {
        std::vector<NcSlotNow> r(slots_.size());
        for (int i = 0; i < (int)slots_.size(); ++i) {
            const auto& x = slots_[(size_t)i];
            r[(size_t)i] = {eng.slot_ctx(i), x.busy, x.used, x.prompt, ids && !x.busy ? eng.slot_match(i, ids, n, nullptr) : 0};
        }
        return r;
    }
    // Gives free slots to those who wait, first come, first served; one that no free slot is large enough for is passed over.
    void serve_locked() {
        for (auto it = waiters_.begin(); it != waiters_.end();) {
            Waiter& w = **it;
            bool any = false;
            for (const auto& x : slots_) any |= !x.busy;
            if (!any) return;
            const auto now = now_locked(w.ids, w.ask.n);
            w.pick = nc_pick_slot(now, w.ask);
            if (w.pick.slot < 0) { ++it; continue; }
            auto& x = slots_[(size_t)w.pick.slot];
            const int match = now[(size_t)(w.pick.from >= 0 ? w.pick.from : w.pick.slot)].match;
            x.busy = true;
            x.phase = READING;   // visible to a long prompt while this one waits for its turn
            x.left = w.ask.n - match;
            x.prompt = w.turn;
            x.stop = w.stop;
            if (w.pick.from >= 0) slots_[(size_t)w.pick.from].busy = true;
            w.served = true;
            it = waiters_.erase(it);
        }
    }
    void free_locked(int s, bool used) {
        auto& x = slots_[(size_t)s];
        x.busy = false;
        x.phase = IDLE;
        x.stop = nullptr;
        if (used) x.used = ++clock_;
    }

    void take_locked(std::unique_lock<std::mutex>& l, int s) {
        const uint64_t mine = next_++;
        cv_.wait(l, [&] { return serving_ == mine; });
        eng.select_slot(s);
        turn_start_ = Clock::now();
    }
    // 2 = another conversation writes, 1 = another one has less left to read, 0 = go on.
    int other_locked(int me) const {
        int r = 0;
        for (int i = 0; i < (int)slots_.size(); ++i) {
            if (i == me) continue;
            const auto& x = slots_[(size_t)i];
            if (x.phase == WRITING) return 2;
            if (x.phase == READING && x.left < slots_[(size_t)me].left) r = 1;
        }
        return r;
    }
    int writers_locked() const {
        int n = 0;
        for (const auto& x : slots_) n += x.phase == WRITING;
        return n;
    }
    int other_work(int left) {
        std::lock_guard<std::mutex> l(m_);
        const int me = eng.active_slot();
        slots_[(size_t)me].left = left;
        const int other = other_locked(me);
        return other == 0 && slots_[(size_t)me].stopped() ? 1 : other;   // it ends after this chunk: no work ahead for the next
    }

    void gap() {
        using ms = std::chrono::duration<double, std::milli>;
        const int me = eng.active_slot();
        const double share_ms = share_ * ms(Clock::now() - turn_start_).count();
        give();
        std::unique_lock<std::mutex> l(m_);
        const auto t0 = Clock::now();
        auto last_busy = t0;
        for (;;) {
            const auto now = Clock::now();
            if (next_ != serving_) last_busy = now;   // someone is running or waiting
            const int w = other_locked(me);
            if (w == 0 || ms(now - last_busy).count() > 5.0 || (w == 2 && ms(now - t0).count() >= share_ms)) break;
            cv_.wait_for(l, std::chrono::milliseconds(1));
        }
        take_locked(l, me);
    }

    std::mutex m_;
    std::condition_variable cv_;
    std::vector<Slot> slots_;
    std::vector<Waiter*> waiters_;              // in the order they came
    std::chrono::milliseconds wait_word_{5000}; // a word to those who wait, so often
    std::chrono::milliseconds grace_{200};      // and not before
    uint64_t next_ = 0, serving_ = 0, clock_ = 0;
    Clock::time_point turn_start_{};
    bool pair_ = true;                          // STRATA_PAIR=0: writers take turns
    int convs_ = 2;                             // STRATA_PASS_CONVS: how many may share a pass; above 2: write_shared
    std::vector<Step*> here_;                   // write_shared: steps that wait for a pass, in the order they came
    int in_pass_ = 0;                           // conversations whose pass runs or waits for its turn
    int absent_ = 0, absent_for_ = 0;           // so many of those that write are not waited for, in so many passes
    std::array<uint64_t, NC_MAX_SHARED> passes_of_{};
    Step* waiting_ = nullptr;
    uint64_t shared_steps_ = 0, single_steps_ = 0;
    double share_ = 0.5;   // time left to the others after a chunk, as a share of that chunk's time
};

// One request's view of the engine, with the engine's own method names.
class NcSlotView {
public:
    explicit NcSlotView(NcTurns& t) : t_(t) {}
    // Whose requests come from here, and what ends them early.
    void set_keep(const NcKeepId& who, NcTurns::Stop stop) { who_ = who; stop_ = stop; }
    ~NcSlotView() { close(); }
    NcSlotView(const NcSlotView&) = delete;
    NcSlotView& operator=(const NcSlotView&) = delete;

    void close() {
        if (slot_ < 0) return;
        if (image_rows_) set_image_rows({});   // the rows belong to this request: never leave them in the slot
        t_.close(slot_);
        slot_ = -1;
    }

    // Of the tokens reuse_prefix found, those loaded from disk.
    int reused_from_disk() const { return from_disk_; }
    double waited_ms() const { return waited_ms_; }   // for a slot, the last time
    int ctx() const { return slot_ < 0 ? 0 : t_.eng.slot_ctx(slot_); }
    int slot() const { return slot_; }
    // Takes a slot (waiting for one if need be) and puts there what is known of the prompt. Tokens reused; -1: an error,
    // -2: given up while it waited.
    int reuse_prefix(const int* ids, const NcSlotAsk& ask, std::string& err, int turn, const NcTurns::OnWait& on_wait = nullptr) {
        const int n = ask.n;
        const auto t0 = NcTurns::Clock::now();
        const NcSlotPick p = t_.open(ids, ask, turn, on_wait, stop_);
        waited_ms_ = std::chrono::duration<double, std::milli>(NcTurns::Clock::now() - t0).count();
        if (p.slot < 0) return -2;
        slot_ = p.slot;
        t_.take(slot_);
        if (p.from >= 0) {
            std::string e;   // when it fails, what is saved on disk is loaded, or the prompt is read again
            if (!t_.eng.move_slot_here(p.from, e)) std::fprintf(stderr, "[nc] conversation not moved to the larger slot: %s\n", e.c_str());
            t_.emptied(p.from);
        }
        const int r = t_.eng.reuse_prefix(ids, n, err, who_);
        from_disk_ = t_.eng.reused_from_disk();
        pos_ = t_.eng.cur_pos();
        t_.holds(slot_, pos_);
        t_.give();
        return r;
    }
    bool forward_tokens(const int* ids, int T, bool full, std::vector<float>* lg, int* greedy, std::string& err) {
        Turn r(*this, T);
        return t_.eng.forward_tokens(ids, T, full, lg, greedy, err);
    }
    bool forward_and_sample(const int* ids, int T, float temp, float top_p, float min_p, int top_k, uint64_t seed,
                            int* out, std::string& err) {
        if (T == 1) {
            std::vector<int> o;
            const bool ok = step(ids[0], 0, false, NcSamplingParams{temp, top_p, min_p, top_k}, seed, o, err);
            if (ok) *out = o.back();
            return ok;
        }
        Turn r(*this, T);
        return t_.eng.forward_and_sample(ids, T, temp, top_p, min_p, top_k, seed, out, err);
    }
    bool forward_embeddings_bf16(const uint16_t* e, int T, bool full, std::vector<float>* lg, int* greedy, std::string& err) {
        Turn r(*this, T);
        return t_.eng.forward_embeddings_bf16(e, T, full, lg, greedy, err);
    }
    bool step_mtp_greedy(int last, int depth, std::vector<int>& out, std::string& err) {
        NcSamplingParams sp;
        sp.temp = 0.0f;
        return step(last, depth, true, sp, 0, out, err);
    }
    bool step_mtp_sample(int last, int depth, const NcSamplingParams& sp, std::mt19937_64& rng, std::vector<int>& out, std::string& err) {
        return step(last, depth, true, sp, rng(), out, err);
    }
    bool save_prefix_checkpoint(int ckpt_kind = 1) { Turn r(*this, 0); return t_.eng.save_prefix_checkpoint(ckpt_kind); }
    void ckpt_mark(int ckpt_kind) { Turn r(*this, 0); t_.eng.ckpt_mark(ckpt_kind); }
    void ckpt_mark_later(int ckpt_kind) { Turn r(*this, 0); t_.eng.ckpt_mark_later(ckpt_kind); }
    bool has_mmproj() const { return t_.eng.has_mmproj(); }
    bool encode_image_url(const std::string& u, std::vector<uint16_t>& out, int& n, std::string& err) {
        Turn r(*this, 0);
        return t_.eng.encode_image_url(u, out, n, err);
    }
    // Reads one prepared image on the GPU. First beside the other conversation's work, with no turn (the encoder's own
    // stream and VRAM; STRATA_MMPROJ_SIDE=0 skips this); when VRAM is short, in this conversation's turn with the idle
    // prompt buffers borrowed (the other conversation then waits for the whole image).
    bool encode_image(const NcImage& img, std::vector<uint16_t>& out, std::string& err) {
        static const bool side = [] { const char* v = std::getenv("STRATA_MMPROJ_SIDE"); return !v || std::atoi(v) != 0; }();
        if (side) {
            if (t_.eng.encode_image_side(img, out, err)) return true;
            if (err.rfind("not enough free VRAM", 0) != 0) return false;
            std::fprintf(stderr, "[mmproj] %s: reading it in the turn with borrowed buffers\n", err.c_str());
        }
        Turn r(*this, 0);
        return t_.eng.encode_image(img, out, err);
    }
    void set_image_rows(std::vector<NcImageRows> rows) {
        image_rows_ = !rows.empty();
        Turn r(*this, 0);
        t_.eng.set_image_rows(std::move(rows));
    }
    void reset_stats() { want_reset_ = true; st_.reset(); }
    const NcStats& stats() const { return st_; }
    int cur_pos() const { return pos_; }

private:
    bool step(int tok, int depth, bool draft, const NcSamplingParams& sp, uint64_t seed, std::vector<int>& out, std::string& err) {
        NcTurns::Step r;
        r.slot = slot_; r.tok = tok; r.sp = sp; r.seed = seed; r.reset = want_reset_; r.draft = draft; r.depth = depth;
        want_reset_ = false;
        t_.write(r);
        st_ = r.st; pos_ = r.pos; err = r.err; out = std::move(r.out);
        return r.ok;
    }
    struct Turn {
        NcSlotView& v;
        Turn(NcSlotView& view, int T) : v(view) {
            if (T > 0) v.t_.set_phase(v.slot_, T > 32 ? NcTurns::READING : NcTurns::WRITING);
            v.t_.take(v.slot_);
            if (v.want_reset_) { v.t_.eng.reset_stats(); v.want_reset_ = false; }
        }
        ~Turn() {
            v.st_ = v.t_.eng.stats();
            v.pos_ = v.t_.eng.cur_pos();
            v.t_.holds(v.slot_, v.pos_);
            v.t_.give();
        }
    };
    NcTurns& t_;
    NcKeepId who_;
    NcTurns::Stop stop_ = nullptr;
    int slot_ = -1, pos_ = 0, from_disk_ = 0;
    double waited_ms_ = 0.0;
    bool image_rows_ = false;   // set_image_rows gave this slot rows that point into the request
    bool want_reset_ = false;
    NcStats st_;
};

}  // namespace strata::nemochonk
