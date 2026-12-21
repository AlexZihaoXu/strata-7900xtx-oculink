// engine/src/nemochonk/nc_ckpt_splits.hpp - where --ckpt-dir splits a prompt into save points (pure host code).
#pragma once

#include <algorithm>
#include <cstdlib>
#include <utility>
#include <vector>

// --ckpt-dir save points of a prompt: where to split the forward pass of tokens [cache_n, L). Returns (pos, kind)
// pairs in order, all in (cache_n, L), kinds as nc_ckpt.hpp NodeKind:
// - 5 shared: the start of the first message (the system prompt and tools before it are shared by sessions), when
//   at least `shared_min` tokens (0: `min_piece`);
// - 1 prompt: the end of the last message, before a trailing [THINK][/THINK] (the next request continues there);
// - 0 turn: the start of the last user message;
// - 0 turn / 6 message: starts of other messages (user / assistant or tool results), newest first, while fewer than
//   `max_msgs` message starts are taken (the last user start counts), and only when at least `min_piece` tokens
//   from cache_n and from every split already taken.
struct NcChatIds { int eos, inst, inst_end, tool_results, tool_results_end, think, think_end; };
inline std::vector<std::pair<int, int>> nc_ckpt_splits(const int* ids, int L, int cache_n, const NcChatIds& t,
                                                       int min_piece, int max_msgs, int shared_min = 0) {
    std::vector<std::pair<int, int>> out;
    if (!ids || L < 3 || cache_n < 0 || cache_n >= L) return out;
    auto take = [&](int p, int kind) {
        if (p <= cache_n || p >= L) return false;
        for (const auto& s : out) if (s.first == p) return false;
        out.push_back({p, kind});
        return true;
    };
    int shared = -1;
    for (int i = 1; i < L; ++i) {
        if (ids[i] == t.inst || ids[i] == t.tool_results) { shared = i; break; }
        if (ids[i] == t.eos || ids[i] == t.inst_end || ids[i] == t.tool_results_end) break;
    }
    if (shared >= (shared_min > 0 ? shared_min : min_piece) && shared >= 16) take(shared, 5);   // a short system prompt is not worth a split
    const int end_msg = (ids[L - 2] == t.think && ids[L - 1] == t.think_end) ? L - 2 : L;
    take(end_msg, 1);
    std::vector<std::pair<int, int>> starts;   // message starts in (cache_n, end_msg), in order
    for (int i = std::max(cache_n + 1, 1); i < end_msg; ++i) {
        const int a = ids[i - 1], b = ids[i];
        if (b == t.inst) starts.push_back({i, 0});
        else if (b == t.tool_results) starts.push_back({i, 6});
        else if (a == t.inst_end || a == t.tool_results_end || a == t.eos) starts.push_back({i, 6});   // assistant
    }
    int msgs = 0;
    for (auto it = starts.rbegin(); it != starts.rend(); ++it)
        if (it->second == 0) { if (take(it->first, 0)) ++msgs; break; }   // the last user message start
    for (auto it = starts.rbegin(); it != starts.rend() && msgs < max_msgs; ++it) {
        bool far = it->first - cache_n >= min_piece;
        for (const auto& s : out) far &= std::abs(s.first - it->first) >= min_piece;
        if (far && take(it->first, it->second)) ++msgs;
    }
    std::sort(out.begin(), out.end());
    return out;
}
