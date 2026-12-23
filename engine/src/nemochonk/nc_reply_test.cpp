// engine/src/nemochonk/nc_reply_test.cpp - CPU tests of replies, pausing and resuming (nc_reply.hpp).
// A scripted model plays the engine: it checks that it is asked for exactly the tokens it has not read yet, and guesses
// ahead by random amounts like the real one. Every script is cut at every position and must give the uncut events.
#include "nc_reply.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace strata::nemochonk;

static int g_fail = 0, g_pass = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (c) ++g_pass;                                                                 \
        else { ++g_fail; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } \
    } while (0)

enum { EOS = 2, CALLS = 9, ARGS = 32, THINK = 34, THINK_END = 35, BYTE = 100 };
static const NcReplyIds IDS{EOS, THINK, THINK_END, CALLS, ARGS};
static const std::vector<std::string> WORDS = {"hello", " world", "STOP", "ST", "OP", "\n\n", "{\"a\":", "\"\xE4\xBD\xA0\xE5\xA5\xBD\"", "}", "write", "\xF0\x9F"};
enum { WORD = 1000 };
static std::string decode(int t) { return t >= WORD ? WORDS[(size_t)(t - WORD)] : std::string(1, (char)(t - BYTE)); }

// Text as single bytes, so that characters are split between tokens.
static void bytes(std::vector<int>& v, const std::string& s) { for (unsigned char c : s) v.push_back(BYTE + c); }

struct Model {
    const std::vector<int>& prompt;
    const std::vector<int>& script;   // what it writes; the end token follows
    std::vector<int> read;            // its KV cache
    bool bad = false;
    int at(size_t i) const { return i < script.size() ? script[i] : (int)EOS; }
    bool step(int last, std::mt19937_64& rng, std::vector<int>& out) {
        const size_t i = read.size() - prompt.size();
        bad |= last != at(i);         // the one token it has sampled and not read
        read.push_back(last);
        size_t k = i + 1;
        for (size_t g = rng() % 5; g > 0; --g, ++k) { read.push_back(at(k)); out.push_back(at(k)); }
        out.push_back(at(k));
        return true;
    }
};

struct Paused { std::vector<int> prompt; NcReplyState state; int next = 0; std::mt19937_64 rng; };
struct Result { std::vector<std::string> events; std::vector<int> written; std::string finish; int parts = 0, longest = 0; bool bad = false; };

static NcReplySink record(std::vector<std::string>& ev) {
    NcReplySink s;
    s.text = [&ev](const std::string& p, bool th) { ev.push_back((th ? "think:" : "text:") + p); return true; };
    s.tool = [&ev](size_t i, bool first, const std::string& n, const std::string& a) {
        ev.push_back("tool" + std::to_string(i) + (first ? "+" + n : std::string()) + ":" + a);
        return true;
    };
    return s;
}

// Writes the script with pauses: the first after `first` tokens, the later ones after `then` (0: none).
static Result run(const std::vector<int>& script, int max_tokens, const std::vector<std::string>& stops, int first, int then, bool evict) {
    Result res;
    const std::vector<int> prompt = {1, 3, 555, 4};
    Model m{prompt, script, prompt};
    NcPausedStore<Paused> store(4, 1 << 20, std::chrono::seconds(60));
    Paused job{prompt, {}, m.at(0), std::mt19937_64(7)};
    job.state.max_tokens = max_tokens;
    job.state.stop_seqs = stops;
    for (int pause = first;; pause = then) {
        ++res.parts;
        const int before = (int)job.state.written.size();
        NcReply r(job.state, IDS, decode, record(res.events));
        const bool paused = nc_write_reply(r, IDS, job.next, pause, [&](int last, std::vector<int>& out) { return m.step(last, job.rng, out); });
        res.longest = std::max(res.longest, r.count() - before);
        if (!paused) {
            res.finish = r.finish();
            res.written = job.state.written;
            break;
        }
        std::vector<int> have = prompt;
        have.insert(have.end(), job.state.written.begin(), job.state.written.end());
        CHECK(have == m.read);        // read: exactly the prompt and what was written
        CHECK(r.count() - before >= pause);
        const std::string id = store.put(job, job.state.bytes());
        CHECK(!id.empty());
        job = Paused{};
        if (evict) m.read = {9, 9, 9};
        CHECK(store.take(id, job));
        CHECK(!store.take(id, job));  // an id works once
        if (evict) {                  // another conversation had the slot: all is read again
            m.read = job.prompt;
            m.read.insert(m.read.end(), job.state.written.begin(), job.state.written.end());
        }
    }
    res.bad = m.bad;
    return res;
}

static void same_when_cut(const std::vector<int>& script, int max_tokens, const std::vector<std::string>& stops) {
    const Result whole = run(script, max_tokens, stops, 0, 0, false);
    CHECK(whole.parts == 1 && !whole.bad);
    auto same = [&](const Result& r) { return r.events == whole.events && r.written == whole.written && r.finish == whole.finish && !r.bad; };
    bool ok = true;
    for (int n = 1; n <= (int)script.size() + 1; ++n) {
        ok &= same(run(script, max_tokens, stops, n, 0, false));      // one cut, at every position
        ok &= same(run(script, max_tokens, stops, n, n, n % 2 == 0)); // parts of n tokens
        const Result r = run(script, max_tokens, stops, n, n, true);
        ok &= same(r) && r.longest <= std::max(n + 4, 1);             // at most the guesses of one step longer
    }
    CHECK(ok);
}

static std::vector<int> sample_reply() {
    std::vector<int> v = {THINK};
    bytes(v, "Think \xE4\xBD\xA0 \xF0\x9F\x98\x80.");
    v.push_back(THINK_END);
    bytes(v, "Now \xC3\xA9 STO");
    v.push_back(WORD + 5);
    v.push_back(CALLS); v.push_back(WORD + 9); v.push_back(ARGS);
    v.push_back(WORD + 6); v.push_back(WORD + 7); bytes(v, ",\"b\":\"\xE2\x82\xAC\""); v.push_back(WORD + 8);
    v.push_back(CALLS); bytes(v, "ls"); v.push_back(ARGS);          // a call without arguments
    v.push_back(CALLS); bytes(v, "read"); v.push_back(ARGS); bytes(v, "{}");
    return v;
}

static void test_cuts() {
    const auto v = sample_reply();
    const Result r = run(v, 1000, {}, 0, 0, false);
    CHECK(r.finish == "tool_calls");
    CHECK(r.written == v);
    std::string text, think;
    for (const auto& e : r.events) {
        if (e.rfind("text:", 0) == 0) text += e.substr(5);
        if (e.rfind("think:", 0) == 0) think += e.substr(6);
    }
    CHECK(think == "Think \xE4\xBD\xA0 \xF0\x9F\x98\x80.");
    CHECK(text == "Now \xC3\xA9 STO\n\n");
    CHECK(std::count(r.events.begin(), r.events.end(), "tool0+write:{\"a\":") == 1);
    CHECK(std::count(r.events.begin(), r.events.end(), "tool1+ls:{}") == 1);
    same_when_cut(v, 1000, {});
    for (int max = 1; max <= (int)v.size() + 1; ++max) same_when_cut(v, max, {});   // the limit counts over all parts
    CHECK(run(v, 10, {}, 3, 3, true).finish == "length");
    CHECK((int)run(v, 10, {}, 3, 3, true).written.size() == 10);
}

static void test_stop_sequences() {
    std::vector<int> v;
    bytes(v, "one ST");
    v.push_back(WORD + 3); v.push_back(WORD + 0);                   // "ST" + "ST" + "hello": held back, then let go
    bytes(v, "\xE4\xBD\xA0 S");
    v.push_back(WORD + 3); v.push_back(WORD + 4);                   // "S" + "ST" + "OP": stops
    bytes(v, "never");
    const Result r = run(v, 1000, {"STOP", "\xE5\xA5"}, 0, 0, false);
    std::string text;
    for (const auto& e : r.events) text += e.substr(5);
    CHECK(text == "one STSThello\xE4\xBD\xA0 S");
    CHECK(r.finish == "stop");
    same_when_cut(v, 1000, {"STOP", "\xE5\xA5"});
    same_when_cut(v, 9, {"STOP"});                                  // ends while text is held back
    std::vector<int> half;
    bytes(half, "end \xF0\x9F");                                     // ends inside a character
    same_when_cut(half, 1000, {"STOP"});
}

static void test_random() {
    std::mt19937_64 rng(1);
    for (int k = 0; k < 400; ++k) {
        std::vector<int> v;
        for (size_t n = 1 + rng() % 40; n > 0; --n) {
            const int c[] = {THINK, THINK_END, CALLS, ARGS};
            const uint64_t x = rng() % 10;
            v.push_back(x < 2 ? c[rng() % 4] : x < 7 ? WORD + (int)(rng() % WORDS.size()) : BYTE + (int)(rng() % 256));
        }
        const std::vector<std::string> stops = k % 3 == 0 ? std::vector<std::string>{} : std::vector<std::string>{"STOP", "o w", "\n\n{"};
        same_when_cut(v, k % 4 == 0 ? 1 + (int)(rng() % v.size()) : 1000, stops);
    }
}

static void test_client_gone() {
    const auto v = sample_reply();
    NcReplyState st;
    st.max_tokens = 1000;
    int sent = 0;
    NcReplySink s;
    s.text = [&](const std::string&, bool) { return ++sent < 3; };
    s.tool = [&](size_t, bool, const std::string&, const std::string&) { return false; };
    NcReply r(st, IDS, decode, s);
    size_t i = 0;
    int next = v[0];
    CHECK(!nc_write_reply(r, IDS, next, 5, [&](int, std::vector<int>& out) { out.assign(1, v[++i]); return true; }) || r.alive());
    while (r.alive() && nc_write_reply(r, IDS, next, 5, [&](int, std::vector<int>& out) { out.assign(1, v[++i]); return true; })) {}
    CHECK(!r.alive());
    r.finish();
    CHECK(sent == 3);   // nothing is sent after a failed write
}

static void test_engine_error() {
    NcReplyState st;
    st.max_tokens = 1000;
    std::vector<std::string> ev;
    NcReply r(st, IDS, decode, record(ev));
    int next = WORD, steps = 0;
    CHECK(!nc_write_reply(r, IDS, next, 0, [&](int, std::vector<int>& out) { out.assign(1, WORD + 1); return ++steps < 3; }));
    CHECK(std::string(r.finish()) == "length" && r.count() == 3);
}

// A slot that is full (stop_at): the reply stops there, also without pause_after, with every token up to it, and goes on.
static void test_slot_full() {
    for (const int pause : {0, 4}) {
        NcReplyState st;
        st.max_tokens = 20;
        std::vector<std::string> ev;
        std::vector<int> read;
        NcReply r(st, IDS, decode, record(ev));
        int next = WORD, stops = 0;
        auto step = [&](int last, std::vector<int>& out) { read.push_back(last); out.assign(1, WORD); return true; };
        for (int full = 7; nc_write_reply(r, IDS, next, pause, step, full);) {
            CHECK((!full || r.count() <= full) && read == st.written && r.alive());
            if (r.count() == full) { ++stops; full = 0; }
        }
        CHECK(stops == 1 && std::string(r.finish()) == "length" && r.count() == 20);
    }
}

static void test_store() {
    using C = NcPausedStore<Paused>::Clock;
    NcPausedStore<Paused> s(2, 1000, std::chrono::seconds(10));
    const auto t = C::now();
    Paused a, b, c;
    a.next = 1; b.next = 2; c.next = 3;
    const std::string ia = s.put(a, 400, t), ib = s.put(b, 400, t + std::chrono::seconds(5));
    CHECK(ia.size() == 36 && ib.size() == 36 && ia != ib);
    CHECK(s.put(c, 1, t + std::chrono::seconds(6)).empty() && c.next == 3);     // too many: left as it was
    Paused out;
    CHECK(!s.take("rsm_nope", out, t));
    CHECK(s.count(t + std::chrono::seconds(9)) == 2);
    CHECK(!s.take(ia, out, t + std::chrono::seconds(10)));                      // expired
    CHECK(s.bytes() == 400);
    CHECK(s.put(c, 601, t + std::chrono::seconds(11)).empty());                 // too big
    CHECK(!s.put(c, 600, t + std::chrono::seconds(11)).empty());
    CHECK(s.take(ib, out, t + std::chrono::seconds(11)) && out.next == 2);
    CHECK(!s.drop(ib, t + std::chrono::seconds(11)));
    CHECK(s.bytes() == 600);
}

int main() {
    test_cuts();
    test_stop_sequences();
    test_random();
    test_client_gone();
    test_engine_error();
    test_slot_full();
    test_store();
    std::printf("nc_reply_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
