// Several conversations on one engine (--slots N). One HTTP worker thread runs the engine at a time: each call takes a
// turn (first come, first served) and puts its own conversation in place first. Between chunks, a long prompt lets a
// prompt with less left to read go first, and leaves a conversation that writes some time before it continues.
#pragma once
#include "nc_engine.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace strata::nemochonk {

class NcTurns {
public:
    using Clock = std::chrono::steady_clock;
    enum Phase { IDLE = 0, READING = 1, WRITING = 2 };

    explicit NcTurns(NcEngine& e) : eng(e), slots_((size_t)e.slots()), free_(e.slots()) {
        if (const char* s = std::getenv("STRATA_GAP_SHARE")) share_ = std::max(0.0, std::atof(s));
        if (const char* s = std::getenv("STRATA_PAIR")) pair_ = std::atoi(s) != 0;
        if (e.slots() > 1) e.set_turn_hooks([this](int left) { return other_work(left); }, [this] { gap(); });
    }
    ~NcTurns() { eng.set_turn_hooks(nullptr, nullptr); }
    NcTurns(const NcTurns&) = delete;
    NcTurns& operator=(const NcTurns&) = delete;

    // Takes the turn and puts conversation s in place. Slots are only swapped under the lock, so the state of a slot that
    // is not busy can be read under the lock at any time.
    void take(int s) { std::unique_lock<std::mutex> l(m_); take_locked(l, s); }
    void give() {
        { std::lock_guard<std::mutex> l(m_); ++serving_; }
        cv_.notify_all();
    }

    // Waits for a free slot and returns it. A prompt that continues most of what a slot holds goes
    // back to that slot; anything else replaces the slot that was used longest ago.
    // `turn` is the length of the turn's prompt: less than n when a paused reply goes on (its own text counts as written).
    int open(const int* ids, int n, int turn) {
        std::unique_lock<std::mutex> l(m_);
        cv_.wait(l, [&] { return free_ > 0; });
        --free_;
        int best = -1, best_match = 0, oldest = -1;
        for (int i = 0; i < (int)slots_.size(); ++i) {
            if (slots_[(size_t)i].busy) continue;
            if (oldest < 0 || slots_[(size_t)i].used < slots_[(size_t)oldest].used) oldest = i;
            // Compared with the slot's last prompt, not with all it holds: the answer is sent back without its
            // thinking, so after a short prompt and a long answer only a small part of the slot can ever match.
            const int match = eng.slot_match(i, ids, n, nullptr);
            if (match > best_match && match >= slots_[(size_t)i].prompt / 2) { best = i; best_match = match; }
        }
        const int s = best >= 0 ? best : oldest;
        slots_[(size_t)s].busy = true;
        slots_[(size_t)s].phase = READING;   // visible to a long prompt while this one waits for its turn
        slots_[(size_t)s].left = n - best_match;
        slots_[(size_t)s].prompt = turn;
        return s;
    }
    void close(int s) {
        {
            std::lock_guard<std::mutex> l(m_);
            auto& x = slots_[(size_t)s];
            x.busy = false;
            x.phase = IDLE;
            x.used = ++clock_;
            ++free_;
        }
        cv_.notify_all();
    }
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
        ++(other ? shared_steps_ : single_steps_);
        ++serving_;
        l.unlock();
        cv_.notify_all();
    }
    void step_counts(uint64_t& shared, uint64_t& single) { std::lock_guard<std::mutex> l(m_); shared = shared_steps_; single = single_steps_; }
    void set_phase(int s, Phase p) { std::lock_guard<std::mutex> l(m_); slots_[(size_t)s].phase = p; }
    int busy_slots() { std::lock_guard<std::mutex> l(m_); return (int)slots_.size() - free_; }

    NcEngine& eng;

private:
    struct Slot { bool busy = false; Phase phase = IDLE; int left = 0, skip = 0, prompt = 0; uint64_t used = 0; };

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
    int other_work(int left) {
        std::lock_guard<std::mutex> l(m_);
        const int me = eng.active_slot();
        slots_[(size_t)me].left = left;
        return other_locked(me);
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
    int free_ = 0;
    uint64_t next_ = 0, serving_ = 0, clock_ = 0;
    Clock::time_point turn_start_{};
    bool pair_ = true;                          // STRATA_PAIR=0: writers take turns
    Step* waiting_ = nullptr;
    uint64_t shared_steps_ = 0, single_steps_ = 0;
    double share_ = 0.5;   // time left to the others after a chunk, as a share of that chunk's time
};

// One request's view of the engine, with the engine's own method names.
class NcSlotView {
public:
    explicit NcSlotView(NcTurns& t) : t_(t) {}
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
    int reuse_prefix(const int* ids, int n, std::string& err, int turn) {
        slot_ = t_.open(ids, n, turn);
        t_.take(slot_);
        const int r = t_.eng.reuse_prefix(ids, n, err);
        from_disk_ = t_.eng.reused_from_disk();
        pos_ = t_.eng.cur_pos();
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
            v.t_.give();
        }
    };
    NcTurns& t_;
    int slot_ = -1, pos_ = 0, from_disk_ = 0;
    bool image_rows_ = false;   // set_image_rows gave this slot rows that point into the request
    bool want_reset_ = false;
    NcStats st_;
};

}  // namespace strata::nemochonk
