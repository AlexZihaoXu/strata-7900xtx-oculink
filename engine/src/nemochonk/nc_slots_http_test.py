#!/usr/bin/env python3
"""The real HTTP server on the pretend engine (nc_pretend_engine.cpp), with slots of different sizes: many conversations at once,
cut into parts, moved to larger slots, loaded and read again, must give the same text as each alone and uncut in one big slot.

    nc_slots_http_test.py nc_pretend_server MODEL.gguf [conversations] [seed]"""
import atexit, base64, http.client, json, os, random, shutil, socket, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor

binary, model = sys.argv[1], sys.argv[2]
count, seed = int((sys.argv + ["60"])[3]) if len(sys.argv) > 3 else 60, int(sys.argv[4]) if len(sys.argv) > 4 else 1
SIZES = [700, 700, 1500, 6000]
HOME = tempfile.mkdtemp(prefix="nc-http-")
atexit.register(shutil.rmtree, HOME, True)


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, *args, dir=None):
        self.port = port()
        self.dir = dir or f"{HOME}/{self.port}"
        self.log = open(f"/tmp/nc-pretend-{self.port}.log", "wb+")
        self.p = subprocess.Popen([binary, "--model", model, "--port", str(self.port), "--served-model-name", "m", "--ckpt-dir", self.dir, *args], stderr=self.log, stdout=self.log)
        for _ in range(200):
            try:
                return self.health() and None
            except OSError:
                time.sleep(0.05)
        raise SystemExit("the server didn't start")

    def health(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("GET", "/health")
        return json.loads(c.getresponse().read())

    def stop(self):
        ok = self.p.poll() is None
        self.p.kill()
        self.log.seek(0)
        text = self.log.read().decode(errors="replace")
        return ok, [l for l in text.split("\n") if "PRETEND" in l or "rror" in l or "could not" in l]

    def part(self, body, seen):
        """One streamed response: (text, finish, resume_id, tokens)."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=300)
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(f"{r.status} {r.read()[:300]}")
        out = ["", None, None, 0]
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            e = json.loads(line[5:])
            if "error" in e:
                raise RuntimeError(e["error"])
            if "queued" in e:
                seen.append((time.time(), e))
                continue
            ch = e["choices"][0]
            out[0] += (ch["delta"].get("reasoning_content") or "") + (ch["delta"].get("content") or "")
            if ch["finish_reason"]:
                out[1], out[2], out[3] = ch["finish_reason"], ch.get("resume_id"), e["usage"]["completion_tokens"]
        return out

    def files(self):
        """What is in the store, without the note that says which one it is."""
        return [f for d, _, fs in os.walk(self.dir) for f in fs if f not in (".lock", "identity.txt")]

    def ask(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request(method, path, body and json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, json.loads(r.read() or b"null")

    def forget(self, keep):
        return self.ask("DELETE", "/v1/conversations/" + keep)[0]

    def whole(self, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=300)
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        e = json.loads(r.read())
        if r.status != 200:
            raise RuntimeError(f"{r.status} {e}")
        m = e["choices"][0]
        return [(m["message"].get("reasoning_content") or "") + (m["message"]["content"] or ""), m["finish_reason"], None, e["usage"]["completion_tokens"]]

    def say(self, messages, max_tokens, slice_=0, stream=True, seen=None, parts=None, keep=None):
        seen = [] if seen is None else seen
        body = {"model": "m", "messages": messages, "max_tokens": max_tokens, "reasoning_effort": "none", "stream": stream}
        if keep:
            body["keep"] = {"id": keep}
        if not stream:
            return self.whole(body)[:2]
        if slice_:
            body["pause_after"] = slice_
        body["say_waiting"] = True
        text, tokens = "", 0
        while True:
            t, finish, rid, n = self.part(body, seen)
            text, tokens = text + t, tokens + n
            if parts is not None:
                parts.append((n, time.time()))
            if finish != "paused":
                return [text, finish]
            body = {"model": "m", "stream": True, "resume_id": rid, "pause_after": slice_, "say_waiting": True}


    def leave(self, messages, slice_, parts, free):
        """A reply that is cut a few times and never finished: freed, or just left behind."""
        body = {"model": "m", "messages": messages, "max_tokens": 900, "reasoning_effort": "none", "stream": True, "pause_after": slice_}
        for _ in range(parts):
            _, finish, rid, _ = self.part(body, [])
            if finish != "paused":
                return
            body = {"model": "m", "stream": True, "resume_id": rid, "pause_after": slice_}
        if free:
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
            c.request("DELETE", "/v1/chat/completions/" + rid)
            c.getresponse().read()

    def end(self):
        """SIGTERM, as the node stops the engine: (exit status, seconds, the last lines)."""
        t0 = time.time()
        self.p.terminate()
        status = self.p.wait(20)
        self.log.seek(0)
        return status, time.time() - t0, [l for l in self.log.read().decode(errors="replace").split("\n") if l][-2:]


rng = random.Random(seed)
WORDS = "alpha beta gamma delta river stone cloud paper seven green light north".split()


def words(n):
    return " ".join(rng.choice(WORDS) for _ in range(n))


def picture():
    return "data:image/png;base64," + base64.b64encode(rng.randbytes(40)).decode()


def conversation(k):
    """Its turns: (what the user says, most tokens of the answer, slice or 0, stream)."""
    turns = []
    for _ in range(rng.randint(1, 4)):
        n = rng.choice([5, 30, 120, 300, 900])
        text = f"[{k}] " + words(n)
        content = text if rng.random() < 0.7 else [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": picture()}}]
        turns.append((content, rng.choice([20, 200, 700, 1200]), rng.choice([0, 1, 7, 40, 200]), rng.random() < 0.85))
    return turns


def play(server, turns, cut, seen=None, keep=None):
    messages, out = [], []
    for content, most, slice_, stream in turns:
        messages.append({"role": "user", "content": content})
        text, finish = server.say(messages, most, slice_ if cut else 0, stream if cut else True, seen, keep=keep)
        out.append((text, finish))
        messages.append({"role": "assistant", "content": text})
    return out


failed = 0


def check(name, ok, more=""):
    global failed
    failed += not ok
    print(("ok   " if ok else "FAIL ") + name, more)


plans = [conversation(k) for k in range(count)]
ref = Server("--slots", "1", "--ctx", str(SIZES[-1]))
alone = [play(ref, p, False) for p in plans]
print("alone:", ref.stop()[1] or "no errors", "|", sum(len(t) for c in alone for t, _ in c), "tokens written,", sum(f == "length" for c in alone for _, f in c), "to their limit")

for name, args in {"saved points, a third of them lost": ["--seed-loss", "33"], "without saved points": ["--ckpt", "0"], "with guesses": ["--seed-loss", "10", "--lookup", "3"]}.items():
    s = Server("--slot-ctx", ",".join(map(str, SIZES)), "--step-us", "20", *args)
    seen, done, errors = [], {}, []

    def one(k):
        try:
            done[k] = play(s, plans[k], True, seen)
        except Exception as e:  # noqa: BLE001
            errors.append((k, repr(e)[:300]))

    def leaver(k):   # others come and never finish
        try:
            s.leave([{"role": "user", "content": f"({k}) " + "word " * (20 + 37 * k % 500)}], 1 + 13 * k % 60, 1 + k % 5, k % 2 == 0)
        except Exception as e:  # noqa: BLE001
            errors.append((k, repr(e)[:300]))

    t0 = time.time()
    with ThreadPoolExecutor(14) as pool:
        jobs = [pool.submit(one if k % 3 else leaver, k // 3 if k % 3 == 0 else k - k // 3 - 1) for k in range(count + count // 2)]
        for j in jobs:
            j.result()
    h = s.health()
    same = sum(done.get(k) == alone[k] for k in range(count))
    check(f"{count} conversations at once, {name}: each as alone", same == count and not errors, (same, errors[:3], h["ckpt"], f"{len(seen)} words while waiting, {time.time() - t0:.0f} s"))
    check("  all slots are free again and nobody waits", h["slots_busy"] == 0 and h["waiting"] == 0 and [x["ctx"] for x in h["slot_list"]] == SIZES, h["slot_list"])
    check("  conversations were moved", h["ckpt"]["moves"] > 0)
    alive, bad = s.stop()
    check("  no error in the engine", alive and not bad, bad[:3])

# Two that only the large slot has room for, and short ones meanwhile.
s = Server("--slot-ctx", ",".join(map(str, SIZES)), "--step-us", "300")
big = []
while len(big) < 2:   # two whose answers are long
    m = [{"role": "user", "content": f"<{len(big)}> " + words(1700)}]
    if s.say(m, 1200)[1] == "length":
        big.append(m)
parts, waits = [[], []], [[], []]
ends = [None, None]


def long_one(k):
    ends[k] = s.say(big[k], 1200, 60, True, waits[k], parts[k])


threads = [threading.Thread(target=long_one, args=(k,)) for k in range(2)]
for t in threads:
    t.start()
short = []
while any(t.is_alive() for t in threads):
    w, a = [], time.time()
    s.say([{"role": "user", "content": words(10)}], 30, 0, True, w)
    short.append((time.time() - a, len(w)))
for t in threads:
    t.join()
order = sorted((t, k) for k in range(2) for _, t in parts[k])
until = min(parts[0][-1][1], parts[1][-1][1])
turns = [k for t, k in order if t <= until]
changes = sum(a != b for a, b in zip(turns, turns[1:]))
check("two that need the large slot take turns at the pauses", changes >= 0.9 * (len(turns) - 1), (changes, len(turns)))
check("  and hear how many slots there are for them", all(e["slots"] == 1 and e["waiting"] == 1 for w in waits for _, e in w if e["queued"]), waits[0][:2])
check("short ones go on meanwhile without waiting", len(short) > 5 and all(n == 0 for _, n in short), (len(short), f"longest {max(t for t, _ in short):.2f} s"))

alive, bad = s.stop()
check("  no error in the engine", alive and not bad, bad[:3])

# Save points: replies cut every 40 tokens. With a slot each nothing is saved at the pauses: only the prompt (2), its end and every
# 320 tokens are.
def points(later, at_once):
    s = Server("--slot-ctx", ",".join(map(str, SIZES)), "--step-us", "20", "--ckpt-chunk", "320", "--later", later)
    turns = [[(f"<{k}> " + "stone " * 30, 400, 40, True)] for k in range(at_once)]
    with ThreadPoolExecutor(at_once) as pool:
        out = list(pool.map(lambda t: play(s, t, True), turns))
    n = s.health()["ckpt"]["points"]
    # one that is paused when the engine ends
    s.part({"model": "m", "messages": [{"role": "user", "content": "the end " + "cloud " * 30}], "max_tokens": 900, "reasoning_effort": "none", "stream": True, "pause_after": 30}, [])
    return n, out, s.end()


for at_once in (1, 4, 7):
    (before, a, _), (after, b, end) = points("0", at_once), points("1", at_once)
    written = sum(len(t) for c in b for t, _ in c)
    check(f"{at_once} at once, {written} tokens: {before} save points before, {after} now", a == b and after <= (4 * at_once if at_once <= 4 else before))
check("SIGTERM saves what is paused and ends the program as before", end[0] == -15 and end[1] < 5 and "all is saved" in end[2][-1], end)

# Deleted conversations: at any moment, whatever they are doing; the others don't notice, and nothing of them is left.
for name, args in {"": [], ", a store that is always full": ["--ckpt-pool", "900000"], ", with guesses": ["--lookup", "3"]}.items():
    s = Server("--slot-ctx", ",".join(map(str, SIZES)), "--step-us", "40", "--ckpt-chunk", "200", *args)
    done, errors, told, went = {}, [], [], []
    some = min(count, 40)
    victims = set(random.Random(seed + 1).sample(range(some), some // 3))

    def one(k):
        try:
            done[k] = play(s, plans[k], True, [], keep=f"chat-{k}")
        except Exception as e:  # noqa: BLE001
            (told if k in victims and "conversation_deleted" in repr(e) else went if k in victims and "resume_not_found" in repr(e) else errors).append((k, repr(e)[:200]))

    def deleter(k):
        time.sleep(random.random() * 1.5)
        a = time.time()
        codes.append((s.forget(f"chat-{k}"), time.time() - a))

    codes = []
    with ThreadPoolExecutor(20) as pool:
        for j in [pool.submit(one, k) for k in range(some)] + [pool.submit(deleter, k) for k in victims]:
            j.result()
    others = [k for k in range(some) if k not in victims]
    check(f"{len(victims)} of {some} deleted at any moment{name}: the others as alone", all(done.get(k) == alone[k] for k in others) and not errors, (errors[:2], f"{len(told)} were told, {len(went)} found their pause gone, longest {max(t for _, t in codes):.2f} s"))
    check("  each deletion says it is done", all(c == 200 for c, _ in codes), codes[:3])
    late = [s.ask("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "late"}], "max_tokens": 5, "keep": {"id": f"chat-{k}"}})[0] for k in list(victims)[:3]]
    check("  a request that comes after it is refused", late == [410] * len(late), late)
    left = len(s.files())
    codes = [s.forget(f"chat-{k}") for k in others]
    h = s.health()
    check("  when all are deleted nothing is left: files, pauses, slots", left > 0 and set(codes) == {200} and s.files() == [] and h["paused"] == 0 and all(x["tokens"] == 0 for x in h["slot_list"]), (left, s.files()[:3], h["paused"], h["slot_list"]))
    alive, bad = s.stop()
    check("  no error in the engine", alive and not bad, bad[:3])

s = Server("--slot-ctx", ",".join(map(str, SIZES)), "--step-us", "40")
hello = [{"role": "user", "content": "one " + words(100)}]
check("the capability is there", s.health().get("forget") is True)
bad = [s.ask("POST", "/v1/chat/completions", {"model": "m", "messages": hello, "keep": k})[0] for k in ({}, {"id": ""}, {"id": "a b"}, {"id": "x" * 129}, "x", {"id": 5})]
check("an id of another shape is refused", bad == [400] * 6 and s.forget("a%20b") == 400 and s.forget("") == 400, bad)
check("one that nobody knows is forgotten", s.forget("nobody") == 200)
t, finish, rid, _ = s.part({"model": "m", "messages": hello, "max_tokens": 900, "reasoning_effort": "none", "stream": True, "pause_after": 20, "keep": {"id": "p"}}, [])
whole_text = s.say(hello, 60, 7)
check("a paused reply of a deleted one can't be resumed", finish == "paused" and s.forget("p") == 200 and s.ask("POST", "/v1/chat/completions", {"stream": True, "resume_id": rid})[0] == 404)
check("  the same words of someone without an id stay", len(s.files()) > 0 and s.say(hello, 60, 7) == whole_text)
s.say(hello, 30, 0, True, keep="q")
kept = s.dir
code = s.end()
s = Server("--slot-ctx", ",".join(map(str, SIZES)), dir=kept)
before = len(s.files())
check("after a restart the files still know whose they are", code[0] == -15 and before > 0 and s.forget("q") == 200 and s.say(hello, 60, 7) == whole_text, before)
alive, bad = s.stop()
check("  no error in the engine", alive and not bad, bad[:3])
s = Server("--slot-ctx", ",".join(map(str, SIZES)), "--step-us", "8000")   # a long prompt: it ends between two pieces
got = []
reader = threading.Thread(target=lambda: got.append(s.ask("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": words(4000)}], "max_tokens": 5, "keep": {"id": "long"}})))
reader.start()
time.sleep(0.15)
a = time.time()
code = s.forget("long")
took = time.time() - a
reader.join()
check("one that is deleted while its prompt is read ends there", code == 200 and got[0][0] == 410 and took < 0.2 and s.files() == [], (code, got, f"{took:.2f} s"))
s.stop()

# A client that goes away while it waits.
s = Server("--slot-ctx", ",".join(map(str, SIZES)), "--step-us", "1500")
hold = threading.Thread(target=lambda: s.say(big[0], 1000, 0, True))
hold.start()
time.sleep(0.3)
body = json.dumps({"model": "m", "messages": big[1], "stream": True, "say_waiting": True, "max_tokens": 50}).encode()
c = socket.create_connection(("127.0.0.1", s.port), timeout=5)
c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
got = b""
while b"data:" not in got or b"\n\n" not in got[got.index(b"data:"):]:
    more = c.recv(4096)
    if not more:
        break
    got += more
first = json.loads(got[got.index(b"data:") + 5:].split(b"\n")[0]) if b"data:" in got else got
check("one that has to wait hears it soon", first == {"queued": True, "slots": 1, "waiting": 1}, first)
c.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\1\0\0\0\0\0\0\0")
c.close()
hold.join()
time.sleep(0.5)
h = s.health()
check("one that went away while it waited keeps no slot", h["slots_busy"] == 0 and h["waiting"] == 0, h["slot_list"])
long_prompt = [{"role": "user", "content": words(7000)}]
try:
    s.say(long_prompt, 10)
    check("longer than the largest slot is refused", False)
except RuntimeError as e:
    check("longer than the largest slot is refused", "400" in str(e))
end = s.say([{"role": "user", "content": words(1500)}], 100000, 500)
check("the largest slot's end is the end", True, (end[1], len(end[0])))
alive, bad = s.stop()
check("no error in the engine", alive and not bad, bad[:3])
print("failed:", failed)
sys.exit(1 if failed else 0)
