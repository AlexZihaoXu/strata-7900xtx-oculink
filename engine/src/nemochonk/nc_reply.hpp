// engine/src/nemochonk/nc_reply.hpp - One reply, from tokens to pieces of text, thinking and tool calls. No GPU, no sockets.
//
// A reply can be paused between two steps of the model and resumed later as if nothing had happened (time slices for long
// replies). Everything that takes is here and testable on the CPU: NcReplyState is all a reply has besides the engine's
// KV cache, nc_write_reply is the writing loop, and NcPausedStore keeps paused replies in RAM for a while.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace strata::nemochonk {

namespace http_detail {

// Split any incomplete trailing UTF-8 multibyte sequence into `pending` so every SSE chunk is 100% valid UTF-8.
static inline std::string flush_complete_utf8(std::string& pending) {
    if (pending.empty()) return {};
    size_t n = pending.size();
    size_t cut = n;
    size_t start = (n >= 3) ? (n - 3) : 0;
    for (size_t i = n; i > start; --i) {
        unsigned char b = (unsigned char)pending[i - 1];
        if ((b & 0x80) == 0) break;
        if ((b & 0xC0) == 0xC0) {
            size_t need = 1;
            if ((b & 0xE0) == 0xC0) need = 2;
            else if ((b & 0xF0) == 0xE0) need = 3;
            else if ((b & 0xF8) == 0xF0) need = 4;
            size_t have = n - (i - 1);
            if (have < need) cut = i - 1;
            break;
        }
    }
    std::string ready = pending.substr(0, cut);
    pending.erase(0, cut);
    return ready;
}

}  // namespace http_detail

// The control tokens a reply is made of.
struct NcReplyIds {
    int eos = 0, think = 0, think_end = 0, tool_calls = 0, args = 0;
};

// Where a reply stands. Plain data: a copy of it (with the token ids and the sampler) is a paused reply.
struct NcReplyState {
    int max_tokens = 0;                   // of the whole reply, over all its parts
    std::vector<std::string> stop_seqs;
    std::vector<int> written;             // the tokens so far, without the end token
    bool in_think = false, in_tool_call = false, in_tool_args = false;
    std::string call_name, call_args;     // the tool call being written
    bool call_sent = false;               // its id and name are out; its arguments follow as they are written
    size_t calls = 0;                     // finished tool calls
    std::string utf8_pending;             // bytes of a character that is not complete yet
    std::string stop_pending;             // text held back because a stop sequence may have begun
    bool stopped = false;                 // the end token or a stop sequence came
    bool hit_stop_seq = false;

    size_t bytes() const {
        size_t n = sizeof(*this) + written.capacity() * sizeof(int) + call_name.capacity() + call_args.capacity() +
                   utf8_pending.capacity() + stop_pending.capacity();
        for (const auto& s : stop_seqs) n += sizeof(s) + s.capacity();
        return n;
    }
};

// Where the pieces go. Both return false when the client is gone.
struct NcReplySink {
    std::function<bool(const std::string& piece, bool thinking)> text;
    // A tool call's first piece has `first` set (send its id and name), the later ones only more of the arguments.
    std::function<bool(size_t index, bool first, const std::string& name, const std::string& args)> tool;
};

class NcReply {
public:
    NcReply(NcReplyState& state, NcReplyIds ids, std::function<std::string(int)> decode, NcReplySink sink)
        : s(state), ids_(ids), decode_(std::move(decode)), sink_(std::move(sink)) {}

    bool alive() const { return alive_; }
    int count() const { return (int)s.written.size(); }
    bool full() const { return count() >= s.max_tokens; }

    // Takes the next token. False: the reply ends here (end token, stop sequence, token limit) or the client is gone.
    bool consume(int tid) {
        if (tid == ids_.eos) {
            s.stopped = true;
            return false;
        }
        s.written.push_back(tid);
        if (tid == ids_.think) {
            if (!s.utf8_pending.empty()) {
                const std::string p = take(s.utf8_pending);
                if (!(s.in_think ? emit(p, true) : feed_visible(p))) return false;
            }
            if (!s.in_think && !flush_stop_pending()) return false;
            s.in_think = true;
            return !full();
        }
        if (tid == ids_.think_end) {
            if (!s.utf8_pending.empty() && !emit(take(s.utf8_pending), s.in_think)) return false;
            s.in_think = false;
            return !full();
        }
        if (!s.in_think && tid == ids_.tool_calls) {
            if (!s.utf8_pending.empty()) {
                const std::string p = take(s.utf8_pending);
                if (s.in_tool_call) {
                    if (!s.in_tool_args) s.call_name += p;
                    else if (!feed_args(p)) return false;
                } else if (!feed_visible(p)) {
                    return false;
                }
            }
            if (!s.in_tool_call && !flush_stop_pending()) return false;
            if (!end_call()) return false;
            s.in_tool_call = true;
            s.in_tool_args = false;
            return !full();
        }
        if (!s.in_think && s.in_tool_call && tid == ids_.args) {
            s.call_name += take(s.utf8_pending);
            s.in_tool_args = true;
            return !full();
        }
        s.utf8_pending += decode_(tid);
        const std::string ready = http_detail::flush_complete_utf8(s.utf8_pending);
        if (!ready.empty()) {
            if (s.in_think) {
                if (!emit(ready, true)) return false;
            } else if (s.in_tool_call) {
                if (!s.in_tool_args) s.call_name += ready;
                else if (!feed_args(ready)) return false;
            } else if (!feed_visible(ready)) {
                return false;
            }
        }
        return !full();
    }

    // The reply is over: sends what was held back and returns the finish reason.
    const char* finish() {
        if (alive_ && !s.hit_stop_seq) {
            if (!s.utf8_pending.empty()) {
                s.utf8_pending.clear();
                const std::string rep = "\xEF\xBF\xBD";
                if (s.in_think) emit(rep, true);
                else if (s.in_tool_call && s.in_tool_args) feed_args(rep);
                else if (s.in_tool_call) s.call_name += rep;
                else feed_visible(rep);
            }
            if (s.in_tool_call) end_call();
            if (alive_ && !s.hit_stop_seq) flush_stop_pending();
        }
        return !s.stopped ? "length" : s.calls > 0 ? "tool_calls" : "stop";
    }

private:
    static std::string take(std::string& from) {
        std::string out = std::move(from);
        from.clear();
        return out;
    }
    bool sent(bool ok) {
        if (!ok) alive_ = false;
        return ok;
    }
    bool emit(const std::string& piece, bool thinking) { return piece.empty() || sent(sink_.text(piece, thinking)); }

    // More of the current call's arguments. Long ones (a whole file) take minutes, so they are sent as they come;
    // that is also how a client that went away is noticed.
    bool feed_args(const std::string& piece) {
        s.call_args += piece;
        if (s.call_name.empty() || piece.empty()) return true;
        const bool first = !s.call_sent;
        s.call_sent = true;
        return sent(sink_.tool(s.calls, first, s.call_name, piece));
    }

    bool end_call() {
        if (!s.in_tool_call) return true;
        const bool named = !s.call_name.empty(), out = s.call_sent;
        const std::string name = take(s.call_name), args = take(s.call_args);
        s.in_tool_call = s.in_tool_args = s.call_sent = false;
        if (!named) return true;
        const size_t index = s.calls++;
        return out || sent(sink_.tool(index, true, name, args.empty() ? "{}" : args));   // a call without arguments
    }

    // Visible text goes through the holdback, so that a stop sequence never leaks. False also when one matched.
    bool feed_visible(const std::string& piece) {
        if (piece.empty()) return true;
        if (s.stop_seqs.empty()) return emit(piece, false);
        s.stop_pending += piece;
        size_t earliest = std::string::npos;
        for (const auto& q : s.stop_seqs) if (!q.empty()) earliest = std::min(earliest, s.stop_pending.find(q));
        if (earliest != std::string::npos) {
            emit(s.stop_pending.substr(0, earliest), false);
            s.stop_pending.clear();
            s.stopped = s.hit_stop_seq = true;
            return false;
        }
        size_t hold = 0;
        for (const auto& q : s.stop_seqs) {
            if (q.size() <= 1) continue;
            for (size_t k = std::min(s.stop_pending.size(), q.size() - 1); k > hold; --k)
                if (s.stop_pending.compare(s.stop_pending.size() - k, k, q, 0, k) == 0) { hold = k; break; }
        }
        size_t n = s.stop_pending.size() - hold;
        // Never split a multi-byte UTF-8 sequence when holding back a suffix
        while (n > 0 && (((unsigned char)s.stop_pending[n] & 0xC0u) == 0x80u)) --n;
        const std::string out = s.stop_pending.substr(0, n);
        s.stop_pending.erase(0, n);
        return emit(out, false);
    }
    bool flush_stop_pending() { return s.stop_pending.empty() || emit(take(s.stop_pending), false); }

    NcReplyState& s;
    NcReplyIds ids_;
    std::function<std::string(int)> decode_;
    NcReplySink sink_;
    bool alive_ = true;
};

// The writing loop. `next` is sampled but not read by the model yet. step(next, out) reads it and gives the tokens that
// follow: guesses that were right (read already) and, last, a new one that is not read yet; false on an engine error.
//
// Returns true when the reply is paused: at least `pause_after` tokens were written (0: never pause) and it is not over.
// It pauses only between two steps, so a part can be a few guessed tokens longer. The model has then read exactly the
// prompt and r's `written`, and `next` is the one token to go on with: nothing is lost and nothing comes twice.
//
// It also returns true once r has `stop_at` tokens (0: no such limit): the slot has no room for more, and the reply has to go on
// in a larger one.
template <class StepFn>
inline bool nc_write_reply(NcReply& r, const NcReplyIds& ids, int& next, int pause_after, StepFn&& step, int stop_at = 0) {
    const int start = r.count();
    std::vector<int> out;
    while (r.alive() && !r.full()) {
        if (next != ids.eos && ((pause_after > 0 && r.count() - start >= pause_after) || (stop_at > 0 && r.count() >= stop_at))) return true;
        if (!r.consume(next)) break;
        out.clear();
        if (!step(next, out) || out.empty()) break;
        bool more = true;
        for (size_t i = 0; more && i + 1 < out.size(); ++i) more = r.consume(out[i]);
        if (!more) break;
        next = out.back();
    }
    return false;
}

// Paused replies, by a random id. An id works once. Whatever is not resumed in time is dropped.
template <class T>
class NcPausedStore {
public:
    using Clock = std::chrono::steady_clock;
    NcPausedStore(size_t max_count, size_t max_bytes, std::chrono::seconds ttl) : max_count_(max_count), max_bytes_(max_bytes), ttl_(ttl) {}

    // "" when there is no room: the reply then has to go on without a pause (the item is left as it was).
    std::string put(T& item, size_t bytes, Clock::time_point now = Clock::now()) {
        std::lock_guard<std::mutex> l(m_);
        sweep(now);
        if (items_.size() >= max_count_ || bytes > max_bytes_ - bytes_) return {};
        std::string id = "rsm_";
        for (int i = 0; i < 4; ++i) {
            char h[9];
            std::snprintf(h, sizeof h, "%08x", (unsigned)rd_());
            id += h;
        }
        bytes_ += bytes;
        items_.emplace(id, Item{std::move(item), bytes, now + ttl_});
        return id;
    }
    bool take(const std::string& id, T& out, Clock::time_point now = Clock::now()) {
        std::lock_guard<std::mutex> l(m_);
        sweep(now);
        auto it = items_.find(id);
        if (it == items_.end()) return false;
        out = std::move(it->second.item);
        erase(it);
        return true;
    }
    bool drop(const std::string& id, Clock::time_point now = Clock::now()) {
        std::lock_guard<std::mutex> l(m_);
        sweep(now);
        auto it = items_.find(id);
        if (it == items_.end()) return false;
        erase(it);
        return true;
    }
    template <class Fn>
    size_t drop_if(Fn&& which) {
        std::lock_guard<std::mutex> l(m_);
        size_t n = 0;
        for (auto it = items_.begin(); it != items_.end();) {
            if (which(it->second.item)) { it = erase(it); ++n; } else ++it;
        }
        return n;
    }
    size_t count(Clock::time_point now = Clock::now()) {
        std::lock_guard<std::mutex> l(m_);
        sweep(now);
        return items_.size();
    }
    size_t bytes() {
        std::lock_guard<std::mutex> l(m_);
        return bytes_;
    }

private:
    struct Item { T item; size_t bytes; Clock::time_point until; };
    using Map = std::map<std::string, Item>;
    typename Map::iterator erase(typename Map::iterator it) {
        bytes_ -= it->second.bytes;
        return items_.erase(it);
    }
    void sweep(Clock::time_point now) {
        for (auto it = items_.begin(); it != items_.end();) it = now >= it->second.until ? erase(it) : std::next(it);
    }
    std::mutex m_;
    Map items_;
    std::random_device rd_;
    size_t max_count_, max_bytes_, bytes_ = 0;
    std::chrono::seconds ttl_;
};

}  // namespace strata::nemochonk
