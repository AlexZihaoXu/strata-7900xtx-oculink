// Whose conversation it is, so that a deleted one leaves nothing behind (INF-21). A request can name its conversation with
// "keep": {"id": "..."}; DELETE /v1/conversations/{id} then forgets it. The engine only keeps a hash of the id. Conversations
// without an id are nobody's (zero): they stay until they are pushed out, as before. Host code only.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct NcKeepId {
    uint64_t lo = 0, hi = 0;
    bool zero() const { return lo == 0 && hi == 0; }
    bool operator==(const NcKeepId& o) const { return lo == o.lo && hi == o.hi; }
    bool operator!=(const NcKeepId& o) const { return !(*this == o); }
    bool operator<(const NcKeepId& o) const { return hi != o.hi ? hi < o.hi : lo < o.lo; }
};

constexpr size_t NC_KEEP_ID_MAX = 128;
inline bool nc_keep_id_ok(const std::string& s) {
    if (s.empty() || s.size() > NC_KEEP_ID_MAX) return false;
    return std::all_of(s.begin(), s.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
    });
}
// Two independent 64-bit mixes over the bytes. The ids are random, so this only has to keep them apart, not hide anything.
inline NcKeepId nc_keep_id(const std::string& s) {
    auto h = [&](uint64_t x) {
        auto mix = [](uint64_t v) {
            v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
            v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
            return v ^ (v >> 31);
        };
        for (const char c : s) x = mix(x ^ (uint8_t)c) + 0x9E3779B97F4A7C15ull;
        return mix(x ^ s.size());
    };
    NcKeepId id{h(0x4b454550494431ull), h(0x4b454550494432ull)};
    if (id.zero()) id.lo = 1;
    return id;
}

// Whose text a slot holds: its conversation, and those before it. Their rows may still lie behind the present one's.
struct NcSlotTrace {
    static constexpr size_t MOST = 64;
    NcKeepId owner;
    std::vector<NcKeepId> before;
    // Another conversation takes the slot. True: so many were here that what is left of them should be wiped now.
    bool begin(const NcKeepId& who) {
        if (who == owner) return false;
        if (!owner.zero() && std::find(before.begin(), before.end(), owner) == before.end()) before.push_back(owner);
        before.erase(std::remove(before.begin(), before.end(), who), before.end());
        owner = who;
        return before.size() > MOST;
    }
    bool had(const NcKeepId& who) const { return std::find(before.begin(), before.end(), who) != before.end(); }
    void merge(const NcSlotTrace& o) {   // o's conversation was moved here
        begin(o.owner);
        for (const auto& k : o.before) if (k != owner && !had(k)) before.push_back(k);
    }
};

// The conversations with a request in the engine, and those that were deleted. An id is random and never used again, so a
// request that comes after its deletion is a late one: it is refused.
class NcKeepBook {
public:
    struct Entry { std::atomic<bool> gone{false}; int running = 0; };
    static constexpr size_t MOST_GONE = 100000;

    // Null: it was deleted.
    std::shared_ptr<Entry> enter(const NcKeepId& id) {
        std::lock_guard<std::mutex> l(m_);
        if (gone_.count(id)) return nullptr;
        auto& e = now_[id];
        if (!e) e = std::make_shared<Entry>();
        ++e->running;
        return e;
    }
    void leave(const NcKeepId& id) {
        {
            std::lock_guard<std::mutex> l(m_);
            auto it = now_.find(id);
            if (it != now_.end() && --it->second->running <= 0) now_.erase(it);
        }
        cv_.notify_all();
    }
    // From here on no request of it begins, and those that run are told to end.
    void bury(const NcKeepId& id) {
        std::lock_guard<std::mutex> l(m_);
        if (gone_.insert(id).second) {
            order_.push_back(id);
            if (order_.size() > MOST_GONE) { gone_.erase(order_.front()); order_.pop_front(); }
        }
        if (auto it = now_.find(id); it != now_.end()) it->second->gone = true;
    }
    bool wait_left(const NcKeepId& id, std::chrono::milliseconds most) {
        std::unique_lock<std::mutex> l(m_);
        return cv_.wait_for(l, most, [&] { return !now_.count(id); });
    }

private:
    std::mutex m_;
    std::condition_variable cv_;
    std::map<NcKeepId, std::shared_ptr<Entry>> now_;
    std::set<NcKeepId> gone_;
    std::deque<NcKeepId> order_;
};

// One request's entry in the book. Declared before the request's slot: the slot is free before it counts as ended.
class NcKeepUse {
public:
    explicit NcKeepUse(NcKeepBook& b) : book_(b) {}
    ~NcKeepUse() { if (e_) { e_.reset(); book_.leave(id_); } }
    NcKeepUse(const NcKeepUse&) = delete;
    NcKeepUse& operator=(const NcKeepUse&) = delete;
    // False: the conversation was deleted. Without an id there is nothing to enter.
    bool enter(const NcKeepId& id) {
        if (id.zero()) return true;
        id_ = id;
        e_ = book_.enter(id);
        return e_ != nullptr;
    }
    bool gone() const { return e_ && e_->gone; }
    const std::atomic<bool>* flag() const { return e_ ? &e_->gone : nullptr; }

private:
    NcKeepBook& book_;
    std::shared_ptr<NcKeepBook::Entry> e_;
    NcKeepId id_;
};

}  // namespace strata::nemochonk
