// Which slot a conversation gets when slots have different sizes (--slot-ctx). No engine in here: nc_slots_test.cpp tries it.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::nemochonk {

// Conversations that can share one writing pass, and the tokens such a pass can have with the guesses (the buffers' size).
constexpr int NC_MAX_SHARED = 4, NC_SHARED_ROWS = 6;

// Every conversation has one token in the pass, guesses fill what is left: the longest list gives up its last ones first,
// among equals the last conversation's.
inline void nc_trim_guesses(std::vector<int> guesses[], int n, int rows) {
    for (;;) {
        int sum = n, most = 0;
        for (int i = 0; i < n; ++i) {
            sum += (int)guesses[i].size();
            if (guesses[i].size() >= guesses[most].size()) most = i;
        }
        if (sum <= rows || guesses[most].empty()) return;
        guesses[most].pop_back();
    }
}

struct NcSlotNow {
    int ctx = 0;          // tokens it has room for
    bool busy = false;
    uint64_t used = 0;    // when it was used last; 0: never
    int prompt = 0;       // the size of its last prompt
    int match = 0;        // tokens of the asking prompt that it holds and could reuse
};
struct NcSlotAsk {
    int n = 0;            // tokens there are already
    int room = 0;         // wanted for the answer when it has to go into another slot anyway
    int stay = 0;         // enough to stay where it is
};
struct NcSlotPick {
    int slot = -1;        // -1: every slot that is large enough is busy
    int from = -1;        // the slot that holds the conversation and is too small for it: to be moved from there
};

inline int nc_largest_slot(const std::vector<NcSlotNow>& s) {
    int m = 0;
    for (const auto& x : s) if (x.ctx > m) m = x.ctx;
    return m;
}
// The largest slot takes every prompt there can be: it ends where the model's context ends.
inline bool nc_slot_fits(int ctx, int n, int room, int largest) { return ctx == largest || (int64_t)n + room <= ctx; }

// The slot that holds the conversation, if it still has room there. Else the smallest free one that is large enough, so that
// the large ones stay free for those that need them, and among equals the one that was used longest ago.
inline NcSlotPick nc_pick_slot(const std::vector<NcSlotNow>& s, const NcSlotAsk& ask) {
    NcSlotPick p;
    const int largest = nc_largest_slot(s);
    int holds = -1;
    for (int i = 0; i < (int)s.size(); ++i) {
        const auto& x = s[(size_t)i];
        // Compared with the slot's last prompt, not with all it holds: the answer is sent back without its thinking, so
        // after a short prompt and a long answer only a small part of the slot can ever match.
        if (!x.busy && x.match > 0 && x.match >= x.prompt / 2 && (holds < 0 || x.match > s[(size_t)holds].match)) holds = i;
    }
    if (holds >= 0 && nc_slot_fits(s[(size_t)holds].ctx, ask.n, ask.stay, largest)) { p.slot = holds; return p; }
    for (int i = 0; i < (int)s.size(); ++i) {
        const auto& x = s[(size_t)i];
        if (x.busy || i == holds || !nc_slot_fits(x.ctx, ask.n, ask.room, largest)) continue;
        if (p.slot >= 0) {
            const auto& b = s[(size_t)p.slot];
            if (x.ctx > b.ctx || (x.ctx == b.ctx && x.used >= b.used)) continue;
        }
        p.slot = i;
    }
    if (p.slot >= 0) p.from = holds;
    return p;
}
inline int nc_slots_that_fit(const std::vector<NcSlotNow>& s, const NcSlotAsk& ask) {
    int k = 0;
    const int largest = nc_largest_slot(s);
    for (const auto& x : s) k += nc_slot_fits(x.ctx, ask.n, ask.room, largest);
    return k;
}

// A paused reply that is not saved yet: where it stands and the kind of its save point. It counts only while the slot still
// stands there, so whatever changes the slot also ends it.
struct NcUnsaved {
    int pos = 0, kind = 0;
    bool at(int p) const { return pos > 0 && pos == p; }
};
// A slot stands at `pos` with these tokens read, and a prompt comes. True when it is the reply written there going on: all
// of the slot's tokens and the one that was sampled last. Anything longer may be another conversation with the same start.
inline bool nc_reply_goes_on(const std::vector<int>& toks, int pos, const int* ids, int n) {
    return ids && pos > 0 && (int)toks.size() == pos && n == pos + 1 && std::equal(toks.begin(), toks.end(), ids);
}

}  // namespace strata::nemochonk
