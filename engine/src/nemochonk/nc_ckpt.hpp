// engine/src/nemochonk/nc_ckpt.hpp - on-disk conversation checkpoints for NemoChonk (branch and roll back a session).
//
// A checkpoint ("node") is the conversation state after token pos1. It is stored as two files:
//   n-<id>.kv  the node: parent link, token range [pos0, pos1), its token ids and the DSA KV rows of that range only.
//   n-<id>.st  the GDP recurrent state at pos1 (fixed size; may be missing when thinned out).
// Restoring node X reads the .kv files from the root down to X and the .st of X. Branches share their prefix
// because two children point to the same parent file. The files are the index: Store::open rebuilds the tree from
// their headers and token ids. Pure host code (no CUDA); POSIX only. Design: .experiments/engine/ckpt/DESIGN.md.
//
// Container (both kinds), little-endian:
//   header 64 B | meta | meta hash 8 B | zero pad to 4 KiB | payload | zero pad to 8 B | block hashes (8 B per
//   4 MiB of payload) | trailer 16 B (hash of the block-hash table, end magic)
// The hashes (core SessionHasher) find accidental damage; they do not authenticate. Load only files this engine wrote.
//
// Whose they are (INF-21): n-<id>.ow lists, as hashes, the conversations whose deepest saved point this node is. A
// conversation uses every node above such a point, so a beginning that thousands share lists none of them. When a
// conversation is forgotten, its marks go, and with them every node that nobody below or at it needs any more. A leaf
// always has a mark ("nobody's": a request that named no conversation); one without is of a save that didn't finish, and is
// removed at the next start. Files that can't be used are removed there too: what can't be read can't be forgotten later.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace strata::nemochonk::ckpt {

constexpr uint32_t kFormatVersion = 2;         // 2: marks (.ow); stores without them are refused
constexpr uint32_t kBlockBytes = 4u << 20;     // payload hash block
constexpr uint32_t kAlign = 4096;              // payload start and direct-I/O alignment
constexpr uint64_t kHeaderBytes = 64, kTrailerBytes = 16;

constexpr size_t kMaxMarks = 1024;              // of one node; see Store::mark

enum class FileKind : uint32_t { kv = 1, state = 2 };

// Why a call failed (the server maps it to an HTTP status later).
enum class Error { none, invalid, storage, memory, io };
const char* error_name(Error e);

struct Id128 {
    uint64_t lo = 0, hi = 0;
    bool operator==(const Id128& o) const { return lo == o.lo && hi == o.hi; }
    bool operator!=(const Id128& o) const { return !(*this == o); }
    bool operator<(const Id128& o) const { return hi != o.hi ? hi < o.hi : lo < o.lo; }
    bool zero() const { return lo == 0 && hi == 0; }
    std::string hex() const;                                  // 32 lowercase hex digits, hi first
    static bool parse(const std::string& s, Id128& out);
};

// 128-bit hash of a token prefix, extended token by token (two SessionHasher streams with different seeds).
class PrefixHasher {
public:
    PrefixHasher();
    ~PrefixHasher();
    PrefixHasher(const PrefixHasher& o);
    PrefixHasher& operator=(const PrefixHasher& o);
    void add(const int32_t* tokens, size_t n);
    Id128 digest() const;                                     // hash of every token added so far
    uint64_t count() const { return n_; }
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    uint64_t n_ = 0;
};
Id128 prefix_hash(const int32_t* tokens, size_t n);

// What is saved, in bytes. Defaults: NemoChonk-Nano-95B-A7B (GGUF header): 8 DSA blocks with K, V (q8_0, head dim
// 256: 8 x 34 B) and indexer K (bf16 x 128) rows; 32 GDP blocks with q, k, v conv state (bf16 [3][3072 | 9216 |
// 4608]) and recurrent state (f32 [24][64][128]); the last hidden row (bf16 x 3072).
struct Geometry {
    int dsa_layers = 8;
    std::vector<uint32_t> kv_parts = {272, 272, 256};
    int gdp_layers = 32;
    std::vector<uint32_t> gdp_parts = {18432, 55296, 27648, 786432};
    uint32_t last_h_bytes = 6144;

    uint64_t kv_token_bytes_per_layer() const;     // 800
    uint64_t kv_token_bytes() const;               // 6,400
    uint64_t gdp_layer_bytes() const;              // 887,808
    uint64_t state_bytes() const;                  // 28,416,000 = 32 x 887,808 + 6,144
    // KV payload of n tokens: per DSA layer, per part, n rows. Offset of rows [0, n) of (layer, part).
    uint64_t kv_array_offset(int64_t n, int layer, int part) const;
    uint64_t kv_payload_bytes(int64_t n) const { return (uint64_t)n * kv_token_bytes(); }
    // State payload: per GDP layer its parts in order, then the last hidden row.
    uint64_t state_offset(int layer, int part) const;
    uint64_t last_h_offset() const { return (uint64_t)gdp_layers * gdp_layer_bytes(); }
    bool valid() const;
};

// Everything that changes what saved bytes mean. Two stores with different identity hashes never share files.
struct IdentityFields {
    uint64_t model_fingerprint = 0;   // core session_model_fingerprint over the GGUF shards
    std::string backend;              // "hip" or "cuda"
    std::string kv_type;              // --kv: "q8_0", "bf16", "q4_0"
    std::string layer_bits;           // resolved STRATA_LAYER_BITS plan, e.g. "gdpin:6,gdpout:6,..."
    std::string block_pattern;        // e.g. "GGGDGGGD..." (G = GDP, D = DSA)
    std::string build;                // engine build (git commit); empty = not part of the identity
    Geometry geometry;
};
struct Identity {
    uint64_t hash = 0;
    std::string text;                 // readable summary for logs
};
Identity make_identity(const IdentityFields& f);

// Kind of checkpoint (why it was made).
// turn: a user message starts or ends here; prompt: end of a prompt; answer: end of a written answer; chunk: every
// --ckpt-chunk tokens inside a long prompt or answer; shared: end of the system prompt and tool list (the start of the
// first message, shared by sessions and subagents and kept through compaction); message: another message starts here
// (assistant, tool results).
enum class NodeKind : uint32_t { turn = 0, prompt = 1, manual = 2, answer = 3, chunk = 4, shared = 5, message = 6 };

struct NodeMeta {
    Id128 id, parent;                 // parent zero <=> root (pos0 == 0)
    int64_t pos0 = 0, pos1 = 0;
    Id128 prefix;                     // prefix_hash of tokens [0, pos1)
    int64_t created_unix = 0;
    NodeKind kind = NodeKind::turn;
    std::vector<int32_t> tokens;      // tokens [pos0, pos1)
};
struct StateMeta {
    Id128 node;
    int64_t pos = 0;
    Id128 prefix;
};
// Node id: hash of (identity, pos0, pos1, prefix hash). The same prefix cut the same way gets the same id.
Id128 node_id(uint64_t identity, int64_t pos0, int64_t pos1, const Id128& prefix);

std::vector<uint8_t> encode_node_meta(const NodeMeta& m);
bool decode_node_meta(const std::vector<uint8_t>& b, NodeMeta& m, std::string& err);
std::vector<uint8_t> encode_state_meta(const StateMeta& m);
bool decode_state_meta(const std::vector<uint8_t>& b, StateMeta& m, std::string& err);

// ---- one container file

// Fills payload bytes [off, off + n) into dst. Called in order, n <= kBlockBytes. False stops the write.
using PayloadFn = std::function<bool(uint64_t off, void* dst, size_t n, std::string& err)>;

struct WriteOptions {
    bool durable = true;              // fsync the file before the rename and the folder after it
    uint64_t min_free_bytes = 0;      // refuse when the disk would have less free than this after the write
    // tests: return an errno value to make a step fail ("write", "file_flush", "rename", "dir_flush"), 0 to go on
    std::function<int(const char* step)> fault;
};

// Writes `dir/name` through a hidden temp file (O_EXCL, 0600) + fsync + rename + folder fsync. A failure before
// the rename leaves no new file and removes the temp file. `bytes` = file size on success.
bool write_file(const std::string& dir, const std::string& name, FileKind kind, uint64_t identity,
                const std::vector<uint8_t>& meta, uint64_t payload_bytes, const PayloadFn& fill,
                uint64_t& bytes, std::string& err, Error* kind_of_error = nullptr, const WriteOptions& opt = {});

struct FileInfo {
    FileKind kind = FileKind::kv;
    uint64_t identity = 0, meta_bytes = 0, payload_bytes = 0, payload_off = 0, file_bytes = 0;
};

// Opens and checks a container: a regular file with one link, opened without following a link; header hash,
// version, kind, identity, exact size, meta hash and the block-hash table. The payload is checked block by block
// as it is read.
class Reader {
public:
    Reader();
    ~Reader();
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;
    bool open(const std::string& path, uint64_t identity, FileKind kind, std::string& err, Error* e = nullptr);
    const FileInfo& info() const { return info_; }
    const std::vector<uint8_t>& meta() const { return meta_; }
    // Payload bytes [off, off + n): reads the covering 4 MiB blocks, checks their hashes, copies the slice.
    bool read_payload(uint64_t off, void* dst, size_t n, std::string& err);
    // Reads and checks every payload block (a full check without keeping the data).
    bool verify_payload(std::string& err);
    // Fast loads: a second descriptor on the same file with O_DIRECT (through /proc/self/fd, same inode checked).
    // false: the filesystem refuses it; read_block then reads through the page cache.
    bool open_direct();
    bool direct() const { return dfd_ >= 0; }
    uint64_t blocks() const { return block_hash_.size(); }
    // Payload block `b` into `dst` (kBlockBytes, kAlign-aligned), its hash checked before returning true. `n`: its
    // length. Safe to call from several threads at once (positional reads; nothing in the Reader changes).
    bool read_block(uint64_t b, uint8_t* dst, size_t& n, std::string& err, double* read_ms = nullptr, double* hash_ms = nullptr) const;
    void close();
private:
    bool load_block(uint64_t b, std::string& err);
    int fd_ = -1;
    int dfd_ = -1;
    FileInfo info_;
    std::vector<uint8_t> meta_;
    std::vector<uint64_t> block_hash_;
    std::vector<uint8_t> buf_;
    uint64_t buf_block_ = UINT64_MAX;
};

// ---- the store: one folder per identity under `root`

struct StoreOptions {
    uint64_t max_bytes = 64ull << 30;     // all nodes of this identity (eviction target)
    uint64_t min_free_bytes = 20ull << 30;
    bool durable = true;
    std::function<int(const char* step)> fault;   // tests, passed to write_file; also "mark" (an .ow file), "unlink"
    // Removes the other stores under `root` (another build, other settings): nothing would ever be forgotten in them.
    bool remove_others = false;
};

// A conversation, as the hash of its id; zero: nobody's.
using Owner = Id128;
struct Forgotten {
    int nodes = 0;                    // removed
    uint64_t bytes = 0;
};

struct NodeInfo {
    NodeMeta meta;                    // tokens: the node's own range
    bool has_state = false;
    bool pinned = false;
    uint64_t kv_bytes = 0, state_bytes = 0;
    int64_t last_use = 0;             // unix seconds (file mtime of the .kv file)
    uint64_t use_seq = 0;             // use order (LRU): from the mtimes at open, then every add and touch
    std::vector<Id128> children;
    std::vector<Owner> marks;         // conversations whose deepest point this is (zero: nobody's); the newest last
};

// Which recurrent states to keep (Store::thin). A "tip" is a leaf node: the newest point of a branch. Tips are taken
// newest first (use order); a tip's own part is its chain up to the first node a newer tip already covers, or up to a
// shared start (what lies above a shared start is never a rollback target).
// - every tip keeps its own state;
// - a tip is superseded when its own part ends at a node of a newer tip (not a shared start) at most `supersede`
//   tokens back: a regenerated answer, an edited message, a prompt end the next request does not repeat. Superseded
//   tips keep only their own state, and only the newest `keep_superseded` of them;
// - every other tip keeps, along its own part: the newest `turn_points` states of kind turn or prompt (each user turn
//   gives two: before and after the user message; one more for the newest prompt end, which with reasoning "none"
//   sits after a [THINK][/THINK] the next request does not repeat), and states spaced by distance behind the tip: a state d tokens
//   back (band [lo, 2 lo), lo = band, 2 band, 4 band, ...; d < band counts as the first band) stays when it is the
//   deepest state in its cell of lo / per_band tokens. Cells sit at fixed positions, so a state kept for a far band
//   was kept for every nearer one as the tip moved on: thinning never leaves a hole bigger than the cells. About
//   per_band states per doubling of distance; up to `max_back` tokens back (0: no limit);
// - shared and pinned states are always kept.
// The rest are dropped, and leaves left without a state are removed. A rollback of d tokens on the newest branch
// re-reads at most about 2 d / per_band tokens (and at least up to a cell of band / per_band).
struct ThinRule {
    int turn_points = 17;
    int64_t band = 2048;
    int per_band = 4;
    int64_t max_back = 0;
    int64_t supersede = 16384;
    int keep_superseded = 8;
};

struct Match {
    Id128 node;                       // deepest node whose chain equals the prompt prefix (zero: none)
    int64_t pos = 0;
    Id128 state_node;                 // that node or its nearest ancestor with a state file (zero: none)
    int64_t state_pos = 0;
};

class Store {
public:
    Store();
    ~Store();
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;

    // Creates `root` and `root/v1-<identity>` (0700) when missing, takes an exclusive lock (one server per root),
    // removes this store's leftover temp files and reads every node header. Nodes that fail a check, or whose
    // parent is missing or failed, are not used (`invalid_files()` lists them).
    bool open(const std::string& root, const Identity& id, const Geometry& g, const StoreOptions& opt,
              std::string& err);
    void close();
    const std::string& dir() const { return dir_; }

    // Saves a node: `all_tokens` = tokens [0, pos1); its parent must be the node ending at pos0 (zero for pos0 = 0).
    // `kv_fill` gives the KV payload of rows [pos0, pos1) (Geometry::kv_array_offset layout); `state_fill` the
    // state at pos1 (nullptr: no state file). An existing node with the same id is not written again (its state is
    // added when missing). `out` = the node id. `who` uses it from now on.
    bool add_node(const Id128& parent, int64_t pos0, const int32_t* all_tokens, int64_t pos1, NodeKind kind,
                  const PayloadFn& kv_fill, const PayloadFn* state_fill, Id128& out, std::string& err,
                  Error* e = nullptr, const Owner& who = {});
    bool add_state(const Id128& node, const PayloadFn& state_fill, std::string& err, Error* e = nullptr);

    // `who` uses this node and all above it. A node keeps the marks of the newest kMaxMarks conversations: beyond that a
    // beginning may go although an old one still had it (that one reads it again), and never stay because of one.
    bool mark(const Id128& node, const Owner& who);
    // Removes all that only `who` used, durably. False: something of it may still be there; call it again. Nothing may be
    // saved meanwhile (Saver::hold).
    bool forget(const Owner& who, Forgotten& out, std::string& err);

    // Deepest node whose whole token chain equals tokens[0, pos) with pos <= max_pos.
    Match find(const int32_t* tokens, int64_t n, int64_t max_pos) const;
    // Root .. node, in order (empty when unknown).
    std::vector<Id128> chain(const Id128& node) const;
    bool get(const Id128& node, NodeInfo& out) const;
    std::vector<Id128> nodes() const;

    // Opens a node's files for reading (checked again on open).
    bool open_kv(const Id128& node, Reader& r, std::string& err) const;
    bool open_state(const Id128& node, Reader& r, std::string& err) const;

    bool touch(const Id128& node);                     // marks it and its shared-kind ancestors used now (LRU)
    bool pin(const Id128& node, bool on, std::string& err);
    bool remove(const Id128& node, std::string& err);  // the node and everything below it
    bool drop_state(const Id128& node, std::string& err);
    // (Whatever removes a node that conversations use passes their marks to the node above, which they still use.)
    // Removes unpinned leaves until the store is at most `max_bytes`: leaves without a state first, then the least
    // recently used. A shared start is touched with every use below it, so it goes after everything that needs it.
    // Returns bytes freed.
    uint64_t evict(uint64_t max_bytes);
    // Drops the states `rule` does not keep (whole store), then removes leaves left without a state. KV rows stay
    // while a kept state needs them. Returns states dropped.
    int thin(const ThinRule& rule);
    // The phase-2 rule, for comparison: along `node`'s chain keeps the node's own state, the newest `keep_turn` states
    // of other non-chunk points, the newest `keep_chunk` chunk states, and the deepest state in each `bucket` tokens.
    int thin_states(const Id128& node, int keep_turn, int keep_chunk, int64_t bucket);
    uint64_t total_bytes() const;
    size_t node_count() const;
    std::vector<std::string> invalid_files() const;

private:
    bool scan(std::string& err);
    std::string path_of(const Id128& id, const char* ext) const;
    void remove_locked(Id128 id);
    bool marked_below_locked(const Id128& node, const Owner& who) const;   // at this node or under it
    void mark_locked(NodeInfo& ni, const Owner& who);
    void unmark_locked(NodeInfo& ni, const Owner& who);
    void write_marks_locked(const Id128& node, bool durable = false);      // as they are in memory; `unsaid_` when it fails
    void unlink_locked(const Id128& node, const char* ext);                // `stuck_` when it fails
    void remove_bare_locked(std::vector<Id128> at, Forgotten* out);        // leaves without a mark, and what that leaves bare
    bool write_state_locked(const Id128& node, int64_t pos, const Id128& prefix, const PayloadFn& fill,
                            std::string& err, Error* e);

    mutable std::mutex mu_;
    std::string root_, dir_;
    int lock_fd_ = -1;
    Identity id_;
    Geometry geo_;
    StoreOptions opt_;
    std::map<Id128, NodeInfo> nodes_;
    std::multimap<int64_t, Id128> by_pos1_;
    std::multiset<Id128> busy_;           // parents of saves in progress: not evicted
    std::map<Owner, std::set<Id128>> marks_;   // where each conversation is marked (not nobody's)
    std::set<Id128> unsaid_;              // nodes whose .ow file doesn't say what `marks` does
    std::set<std::string> stuck_;         // files that could not be removed
    uint64_t seq_ = 0;
    std::vector<std::string> invalid_;
};

// ---- KV rows to and from node files. The engine supplies the copies (GPU <-> host); these walk the layout.

// Copies rows [row0, row0 + n) of DSA layer `layer`, part `part` (0 K, 1 V, 2 indexer K) into dst (n * part bytes).
using RowSource = std::function<bool(int layer, int part, int64_t row0, int64_t n, void* dst, std::string& err)>;
// Receives rows [row0, row0 + n) of (layer, part) from src.
using RowSink = std::function<bool(int layer, int part, int64_t row0, int64_t n, const void* src, std::string& err)>;

// The payload of a node file for rows [pos0, pos1), read from `src` (whole rows, at most about 4 MiB per call).
PayloadFn kv_payload_from_rows(const Geometry& g, int64_t pos0, int64_t pos1, RowSource src);

// Loads rows [from, pos1 of `node`) of every layer and part along the node's chain into `sink`, reading only the
// hash blocks that cover them (each is checked). `bytes` = payload bytes delivered.
bool load_kv_rows(const Store& s, const Geometry& g, const Id128& node, int64_t from, const RowSink& sink,
                  std::string& err, uint64_t* bytes = nullptr);

// Loads the whole state payload of `node` into `sink` in pieces of at most 4 MiB, in order.
bool load_state(const Store& s, const Id128& node,
                const std::function<bool(uint64_t off, const void* src, size_t n, std::string& err)>& sink,
                std::string& err);

// Time spent in Reader::read_payload's block reads and hash checks (all readers) since the last call; resets.
void block_prof_take(double& read_ms, double& hash_ms);

// ---- fast loads: the files of a chain read in 4 MiB blocks by a few threads (O_DIRECT where the filesystem takes
// it), several blocks in flight; each block's hash is checked before any byte of it goes to a sink.

struct LoadStats {
    double open_ms = 0, read_ms = 0, hash_ms = 0;   // read and hash: summed over the reader threads
    double wait_ms = 0, sink_ms = 0, reuse_ms = 0;  // on the calling thread: waiting for blocks, in the sinks, in reuse
    uint64_t blocks = 0, bytes_read = 0, bytes_used = 0;
    int files = 0, direct_files = 0;
};
struct ParallelLoad {
    std::vector<uint8_t*> bufs;   // each kBlockBytes, kAlign-aligned (pinned memory for async GPU copies); at least 1
    int threads = 4;
    bool direct = true;           // try O_DIRECT
    // Called before buffer `slot` is read into again: wait until nothing still copies out of it. May be empty.
    std::function<bool(int slot, std::string& err)> reuse;
    // Called after every piece of a block in buffer `slot` went to the sinks (e.g. record a GPU event). May be empty.
    std::function<bool(int slot, std::string& err)> after;
};
// Receives `n` bytes of DSA layer `layer`, part `part` for byte `dst_off` of that part's array (row r starts at
// r * part bytes), from `src` inside buffer `slot`. `src` stays valid until `reuse(slot)` is called.
using ByteSink = std::function<bool(int layer, int part, uint64_t dst_off, const void* src, size_t n, int slot, std::string& err)>;
// Receives `n` bytes of the state payload at `off`, from `src` inside buffer `slot` (valid as for ByteSink).
using StateSink = std::function<bool(uint64_t off, const void* src, size_t n, int slot, std::string& err)>;
// The KV rows [from, pos1 of `node`) along the node's chain (as load_kv_rows) and, when `state` is set, the node's
// state payload (as load_state). Blocks arrive in no fixed order. The files are opened first, under the caller's
// lock if it holds one; after that a removed file stays readable. Returns false on the first error (a sink may have
// received part of the data by then).
bool load_parallel(const Store& s, const Geometry& g, const Id128& node, int64_t from, const ByteSink& kv,
                   const StateSink* state, const ParallelLoad& opt, std::string& err, LoadStats* stats = nullptr,
                   const std::function<void()>& opened = nullptr);

// ---- automatic saving: a background writer thread

struct SaverOptions {
    uint64_t pool_bytes = 64ull << 30;  // evict down to this after each save
    ThinRule rule;                      // Store::thin after each save
};

// One save point. The engine fills it on its own thread; the writer thread saves it.
struct SaveJob {
    int slot = 0;
    NodeKind kind = NodeKind::chunk;
    std::vector<int32_t> tokens;        // the conversation [0, pos): pos = tokens.size()
    int buf = -1;                       // state buffer (Saver::take_buffer), holds Geometry::state_bytes()
    std::function<bool(std::string& err)> ready;   // waits until `buf` holds the state and the KV rows are final
    RowSource rows;                     // KV rows [0, pos) of the slot (any range the writer asks for)
    Owner who;                          // whose conversation it is
};

struct SaverStats {
    uint64_t points = 0, skipped = 0, failed = 0;   // save points taken, dropped (no free buffer), failed
    uint64_t nodes = 0, states = 0, bytes = 0;     // files written by the saver
    uint64_t thinned = 0, evicted_bytes = 0;
    uint64_t restores = 0, restored_tokens = 0;    // filled in by the engine
    double write_ms = 0;
    double point_ms = 0;                           // engine thread time spent making save points (filled by the engine)
    std::string last_error;
};

// Saves jobs in order on one thread: the deepest saved prefix of the job's tokens becomes the parent, the rest of the
// rows become a new node with the state; then thins the chain and evicts down to the pool size.
class Saver {
public:
    Saver(Store& store, const Geometry& g, const SaverOptions& o, std::vector<uint8_t*> buffers);
    ~Saver();                            // finishes the queued jobs, then stops
    Saver(const Saver&) = delete;
    Saver& operator=(const Saver&) = delete;

    int take_buffer(int wait_ms = 0);    // a free state buffer, -1 when all are in use for so long (the point is skipped)
    uint8_t* buffer(int i) const { return bufs_[(size_t)i]; }
    void submit(SaveJob j);
    void skip();                         // counts a skipped point
    void wait_slot(int slot);            // until no job of `slot` is queued or running (its rows may change after)
    // Until no queued or running job of `slot` reads rows at or past `row` (rows below `row` stay as they are).
    void wait_slot_rows(int slot, int64_t row);
    // No save of `who` is queued or running afterwards: a running one is broken off. None may be submitted meanwhile.
    void drop(const Owner& who);
    void wipe_buffers();                 // overwrites the state buffers that no save uses
    void wait_idle();
    bool idle() const;                   // nothing is queued or running
    // Holds the writer between jobs (no save, thinning or eviction runs while the lock is held): for restores.
    std::unique_lock<std::mutex> hold() { return std::unique_lock<std::mutex>(io_); }
    SaverStats stats() const;
    void count_restore(int64_t tokens);
    void count_point_ms(double ms);

private:
    void run();
    bool save(SaveJob& j, std::string& err);

    Store& store_;
    Geometry geo_;
    SaverOptions opt_;
    std::vector<uint8_t*> bufs_;
    std::vector<bool> buf_free_;
    mutable std::mutex m_;
    std::condition_variable cv_;
    std::mutex io_;
    std::deque<SaveJob> q_;
    std::map<int, int> pending_;         // slot -> queued + running jobs
    int run_slot_ = -1;                  // the running job's slot and position (-1: none)
    int64_t run_pos_ = 0;
    Owner run_who_;
    std::atomic<bool> break_off_{false};
    bool stop_ = false;
    SaverStats st_;
    std::thread th_;
};

}  // namespace strata::nemochonk::ckpt
