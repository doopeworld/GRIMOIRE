#!/usr/bin/env python3
"""OpenAI-compatible front end for the Inkling 2 Mini GRIMOIRE engine (`inkling2_gpu MODEL serve SOCKET ...`).

- GET /v1/models, GET /health, POST /v1/chat/completions (stream and non-stream).
- The prompt is chat_template.jinja rendered for text messages (same strings, same order: the thinking-effort
  system line before the first non-system message, default effort 0.9; no generation prompt), encoded with the
  checkpoint's tokenizer.json (HF tokenizers, add_special_tokens=False).
- Output: byte-level BPE decoded per token; special tokens carry no text.  <|content_thinking|> .. <|end_message|>
  is streamed as `reasoning_content`, <|content_text|> .. as `content` (the checkpoint's response_template).
- One engine, one request at a time (requests queue on a lock); temperature 0 = greedy, else temperature / top-k /
  top-p sampled on the engine (exact speculative sampling on the MTP verify rows; top-k above 32 or off -> 32).
"""
import argparse
import queue
import codecs
import json
import os
import random
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model-dir", required=True)
ap.add_argument("--sock", required=True, help="the engine socket; several, comma-separated (INK_REPLICA: one engine a card) -- "
                "each request takes the first free engine")
ap.add_argument("--ctx", type=int, required=True)
ap.add_argument("--mux", action="store_true", help="the engine serves several users at once (INK_USERS): every request goes "
                "out on one connection as it comes, the replies are routed by request id")
ap.add_argument("--mux-users", type=int, default=8, help="with --mux and several engines (INK_REPLICA): requests one engine "
                "serves at once (its INK_USERS); a request goes to the engine with the fewest")
ap.add_argument("--port", type=int, default=6911)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--name", default="inkling-2-mini")
ap.add_argument("--log", default="")
A = ap.parse_args()

TOK = Tokenizer.from_file(os.path.join(A.model_dir, "tokenizer.json"))
TJ = json.load(open(os.path.join(A.model_dir, "tokenizer.json"), encoding="utf-8"))


def _b2u():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


_U2B = {v: k for k, v in _b2u().items()}
ID2BYTES = {}
for _s, _i in TJ["model"]["vocab"].items():
    try:
        ID2BYTES[_i] = bytes(_U2B[c] for c in _s)
    except KeyError:
        ID2BYTES[_i] = _s.encode("utf-8")
SPECIAL = {a["id"] for a in TJ.get("added_tokens", [])}
MSG_MODEL, C_TEXT, C_THINK, END_MSG = 200001, 200004, 200008, 200010
C_TOOL_JSON, C_TOOL_TEXT = 200049, 200057      # a tool call: <|message_model|>NAME<|content_invoke_tool_json|>{"name":..,"args":{..}}
C_CONTENT = {200004, 200022}                   # text, tool error
ROLE = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>", "tool": "<|message_tool|>"}
EFFORT = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}


def _effort_text(eff):
    if eff is None:
        eff = 0.9
    if isinstance(eff, str):
        key = eff.strip()
        if key not in EFFORT:
            raise ValueError("Unknown reasoning_effort: " + eff)
        num = EFFORT[key]
    else:
        num = float(eff)
    if num < 0.0 or num > 0.99:
        raise ValueError("reasoning_effort must be in [0.0, 0.99]")
    return "<|message_system|><|content_text|>Thinking effort level: " + ("0" if num == 0.0 else str(num)) + "<|end_message|>"


def _tool_specs(tools):
    """chat_template.jinja's tool_declare: [{description, name, parameters, type}] sorted keys, compact"""
    specs = []
    for t in tools:
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            raise ValueError("a tool needs a function name")
        specs.append({"description": fn.get("description") or "", "name": fn["name"], "parameters": fn.get("parameters") or {},
                      "type": t.get("type") or "function"})
    return "<|message_system|>tool_declare<|content_xml|>" + json.dumps(specs, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "<|end_message|>"


def _tool_call_text(tc):
    """an assistant tool call as the template renders it (arguments as an object, keys sorted)"""
    fn = tc.get("function") or {}
    name = fn.get("name")
    if not isinstance(name, str):
        raise ValueError("tool call function name must be a string")
    args = fn.get("arguments") or {}
    if isinstance(args, str):   # OpenAI clients send the arguments as a JSON string
        args = json.loads(args) if args.strip() else {}
    if not isinstance(args, dict):
        raise ValueError("tool call arguments must be an object")
    inner = ",".join(json.dumps(k, ensure_ascii=False) + ":" + json.dumps(args[k], ensure_ascii=False, separators=(",", ":")) for k in sorted(args))
    return ("<|message_model|>" + name + "<|content_invoke_tool_json|>" + '{"name":' + json.dumps(name, ensure_ascii=False) +
            ',"args":{' + inner + "}}<|end_message|>")


def render(messages, effort=None, tools=None):
    out = []
    emitted = False
    if tools:
        out.append(_tool_specs(tools))
    calls = {}   # tool_call_id -> function name (a tool result without a name takes its call's)
    for m in messages:
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                if tc.get("id") and isinstance((tc.get("function") or {}).get("name"), str):
                    calls[tc["id"]] = tc["function"]["name"]
    for m in messages:
        role = m.get("role")
        if role not in ROLE:
            raise ValueError("Unknown message role: %s" % role)
        if not emitted and role != "system":
            out.append(_effort_text(effort))
            emitted = True
        rtok = ROLE[role]
        if role in ("tool", "assistant") and m.get("name"):
            rtok += m["name"]
        elif role == "tool" and m.get("tool_call_id") in calls:
            rtok += calls[m["tool_call_id"]]
        rc = m.get("reasoning_content")
        if role == "assistant" and rc:
            out.append(rtok + "<|content_thinking|>" + rc + "<|end_message|>")
        c = m.get("content")
        if isinstance(c, str):
            if c or not (role == "assistant" and (m.get("tool_calls") or rc)):
                out.append(rtok + "<|content_text|>" + c + "<|end_message|>")
        elif c:
            for part in c:
                if isinstance(part, str):
                    out.append(rtok + "<|content_text|>" + part + "<|end_message|>")
                elif part.get("type") in (None, "text", "input_text"):
                    t = part.get("text") if isinstance(part.get("text"), str) else ""
                    out.append(rtok + "<|content_text|>" + t + "<|end_message|>")
                else:
                    raise ValueError("unsupported content part: %s" % part.get("type"))
        if role == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                out.append(_tool_call_text(tc))
        if role == "assistant":
            out.append("<|content_model_end_sampling|>")
    if not emitted:
        out.append(_effort_text(effort))
    return "".join(out)


class Detok:
    """Token ids -> (reasoning, content) text and tool calls, following the response_template channels."""

    def __init__(self):
        self.chan = None
        self.hdr = False
        self.dec = {"r": codecs.getincrementaldecoder("utf-8")("replace"), "c": codecs.getincrementaldecoder("utf-8")("replace")}
        self.name = b""   # the speaker / tool name between <|message_model|> and its content marker
        self.call = b""   # a tool call's JSON

    def _tool(self):
        name = self.name.decode("utf-8", "replace").strip()
        raw = self.call.decode("utf-8", "replace").strip()
        args = raw
        try:
            o = json.loads(raw)
            if isinstance(o, dict) and "args" in o:
                name = name or str(o.get("name") or "")
                args = json.dumps(o["args"], ensure_ascii=False)
            elif isinstance(o, dict):
                args = json.dumps(o, ensure_ascii=False)
        except ValueError:
            pass
        return {"name": name, "arguments": args}

    def feed(self, ids):
        """-> [(channel 'r' | 'c', text) | ('t', {name, arguments})] in generation order"""
        seg = []
        for t in ids:
            if t in SPECIAL:
                if self.chan == "t" and t in (END_MSG, MSG_MODEL, 200006):
                    seg.append(("t", self._tool()))
                    self.call = b""
                if t == MSG_MODEL:
                    self.chan, self.hdr, self.name = None, True, b""
                elif t == C_THINK:
                    self.chan, self.hdr = "r", False
                elif t in (C_TOOL_JSON, C_TOOL_TEXT):
                    self.chan, self.hdr, self.call = "t", False, b""
                elif t in C_CONTENT:
                    self.chan, self.hdr = "c", False
                elif t == END_MSG:
                    self.chan, self.hdr = None, False
                continue
            if self.hdr:   # speaker / tool name between <|message_model|> and its content marker
                self.name += ID2BYTES.get(t, b"")
                continue
            if self.chan == "t":
                self.call += ID2BYTES.get(t, b"")
                continue
            ch = self.chan or "c"
            txt = self.dec[ch].decode(ID2BYTES.get(t, b""), False)
            if not txt:
                continue
            if seg and seg[-1][0] == ch:
                seg[-1] = (ch, seg[-1][1] + txt)
            else:
                seg.append((ch, txt))
        return seg


class Engine:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.s = None
        self.f = None

    def connect(self):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(self.path)
        self.s, self.f = s, s.makefile("rb")

    def run(self, rid, ids, max_new, temp, top_p, top_k, seed):
        """Yields ('tok', [ids]) per decode step, then ('end', fields) or ('err', message)."""
        if self.s is None:
            self.connect()
        line = "GEN %s %d %.6g %.6g %d %d %d %s\n" % (rid, max_new, temp, top_p, top_k, seed, len(ids), " ".join(map(str, ids)))
        self.s.sendall(line.encode())
        while True:
            raw = self.f.readline()
            if not raw:
                self.s = None
                yield ("err", "engine closed the connection")
                return
            p = raw.decode().split()
            if p[0] == "TOK" and p[1] == rid:
                yield ("tok", [int(x) for x in p[3:3 + int(p[2])]])
            elif p[0] == "END" and p[1] == rid:
                e = {"reason": p[2], "prompt": int(p[3]), "gen": int(p[4]), "prefill_ms": float(p[5]), "decode_ms": float(p[6]), "steps": int(p[7])}
                if len(p) > 8:
                    e["hist"] = [int(x) for x in p[8].split(",")]   # decode steps producing 1..8 tokens
                if len(p) > 10:
                    e["rows"] = [int(x) for x in p[9].split(",")]   # decode steps verifying 2..8 rows
                    e["rows_ms"] = [float(x) for x in p[10].split(",")]   # their host wall ms
                yield ("end", e)
                return
            elif p[0] == "ERR":
                yield ("err", raw.decode().split(" ", 2)[2].strip() if len(p) > 2 else "engine error")
                return


class MuxEngine:
    """One engine connection for several users at once (INK_USERS > 1): requests go out as they come; a reader thread
    hands each request its TOK / END / ERR lines by id."""
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.q = {}
        self.s = None

    def connect(self):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(self.path)
        self.s = s
        threading.Thread(target=self._reader, args=(s.makefile("rb"),), daemon=True).start()

    def _reader(self, f):
        for raw in f:
            line = raw.decode()
            p = line.split()
            if len(p) < 2:
                continue
            q = self.q.get(p[1])
            if q is not None:
                q.put(line)
        self.s = None
        for q in list(self.q.values()):
            q.put(None)

    def run(self, rid, ids, max_new, temp, top_p, top_k, seed):
        if self.s is None:
            yield ("err", "engine closed the connection")
            return
        q = queue.Queue()
        self.q[rid] = q
        line = "GEN %s %d %.6g %.6g %d %d %d %s\n" % (rid, max_new, temp, top_p, top_k, seed, len(ids), " ".join(map(str, ids)))
        try:
            with self.lock:
                self.s.sendall(line.encode())
            while True:
                raw = q.get()
                if raw is None:
                    yield ("err", "engine closed the connection")
                    return
                p = raw.split()
                if p[0] == "TOK":
                    yield ("tok", [int(x) for x in p[3:3 + int(p[2])]])
                elif p[0] == "END":
                    yield ("end", {"reason": p[2], "prompt": int(p[3]), "gen": int(p[4]), "prefill_ms": float(p[5]),
                                   "decode_ms": float(p[6]), "steps": int(p[7])})
                    return
                elif p[0] == "ERR":
                    yield ("err", raw.split(" ", 2)[2].strip() if len(p) > 2 else "engine error")
                    return
        finally:
            self.q.pop(rid, None)


class Pool:
    """The engines (one, or one a card in replica mode); a request waits for the first free one, in arrival order.
    mux: each engine serves up to cap requests at once; a request takes the engine with the fewest (one engine: always)."""
    def __init__(self, paths, mux=False, cap=8):
        self.mux = mux
        self.cap = max(1, cap)
        self.engines = [MuxEngine(p) for p in paths] if mux else [Engine(p) for p in paths]
        self.cv = threading.Condition()
        self.free = list(self.engines)
        self.waiting = []   # tickets in arrival order
        self.active = {id(e): 0 for e in self.engines}

    def acquire(self):
        if self.mux and len(self.engines) == 1:
            return self.engines[0]
        if self.mux:
            with self.cv:
                ticket = object()
                self.waiting.append(ticket)
                while True:
                    e = min(self.engines, key=lambda x: self.active[id(x)])
                    if self.waiting[0] is ticket and self.active[id(e)] < self.cap:
                        break
                    self.cv.wait()
                self.waiting.pop(0)
                self.active[id(e)] += 1
                self.cv.notify_all()
                return e
        with self.cv:
            ticket = object()
            self.waiting.append(ticket)
            while not (self.free and self.waiting[0] is ticket):
                self.cv.wait()
            self.waiting.pop(0)
            e = self.free.pop(0)
            self.cv.notify_all()
            return e

    def release(self, e):
        if self.mux and len(self.engines) == 1:
            return
        if self.mux:
            with self.cv:
                self.active[id(e)] -= 1
                self.cv.notify_all()
            return
        with self.cv:
            self.free.insert(0, e) if e is self.engines[0] else self.free.append(e)
            self.cv.notify_all()


POOL = Pool([p for p in A.sock.split(",") if p], A.mux, A.mux_users)
LOGF = open(A.log, "a") if A.log else None
WARNED = set()


def log(rec):
    if LOGF:
        LOGF.write(json.dumps(rec) + "\n")
        LOGF.flush()


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def log_message(self, fmt, *args):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            self._json(200, {"object": "list", "data": [{"id": A.name, "object": "model", "owned_by": "grimoire", "created": 0, "max_model_len": A.ctx}]})
        elif self.path.rstrip("/") in ("/health", "/v1/health"):
            self._json(200, {"status": "ok"})
        else:
            self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        path = self.path.rstrip("/")
        if path not in ("/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions"):
            self._json(404, {"error": {"message": "not found"}})
            return
        # /v1/completions: the prompt as given (a string, tokenized without the chat template, or a list of token
        # ids), the text continued; non-streaming, with the engine's prompt / generation times ("timings")
        raw = path.endswith("/completions") and "chat" not in path
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
            if raw:
                p = body.get("prompt", "")
                ids = [int(x) for x in p] if isinstance(p, list) else TOK.encode(p, add_special_tokens=False).ids
            else:
                ctk = body.get("chat_template_kwargs") or {}
                effort = ctk.get("reasoning_effort", body.get("reasoning_effort"))
                tools = body.get("tools") or None
                if body.get("tool_choice") == "none":
                    tools = None
                text = render(body.get("messages") or [], effort, tools)
                ids = TOK.encode(text, add_special_tokens=False).ids
        except Exception as e:  # noqa: BLE001
            self._json(400, {"error": {"message": "bad request: %s" % e, "type": "invalid_request_error"}})
            return
        if len(ids) + 9 > A.ctx:
            self._json(400, {"error": {"message": "This model's maximum context length is %d tokens. However, you requested %d tokens in the messages. Please reduce the length of the messages." % (A.ctx, len(ids)), "type": "invalid_request_error"}})
            return
        temp = body.get("temperature")
        temp = 1.0 if temp is None else float(temp)
        top_p = body.get("top_p")
        top_p = 1.0 if top_p is None else float(top_p)
        top_k = body.get("top_k")
        top_k = -1 if top_k is None else int(top_k)
        if temp > 0 and (top_k <= 0 or top_k > 32) and "topk" not in WARNED:
            WARNED.add("topk")
            print("note: top_k %d -> 32 candidates (engine keeps 32 per row)" % top_k, flush=True)
        mx = body.get("max_completion_tokens") or body.get("max_tokens") or (A.ctx - len(ids) - 9)
        seed = body.get("seed")
        seed = random.getrandbits(62) if seed is None else int(seed) & ((1 << 62) - 1)
        stream = bool(body.get("stream")) and not raw
        inc_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        rid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        det = Detok()
        t_arrive = time.perf_counter()
        gone = False

        def chunk(delta, finish=None):
            return {"id": rid, "object": "chat.completion.chunk", "created": created, "model": A.name,
                    "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}]}

        def send(obj):
            nonlocal gone
            if gone:
                return
            data = ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode()
            try:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            except OSError:
                gone = True

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
        # the role goes with the first token (not ahead of the prompt pass): clients that time the first chunk
        # (llama-benchy's ttfr / est_ppt) then measure the prompt, not the request's arrival
        role_sent = [not stream]

        def delta(d):
            if not role_sent[0]:
                role_sent[0] = True
                d = dict(role="assistant", **d)
            return d
        rtxt, ctxt = [], []
        tcalls = []
        all_ids = []
        end = None
        err = None
        eng = POOL.acquire()
        try:
            t_start = time.perf_counter()
            for kind, val in eng.run(rid, ids, int(mx), temp, top_p, top_k, seed):
                if kind == "tok":
                    all_ids.extend(val)
                    for ch, txt in det.feed(val):   # one chunk per channel run, in order
                        if ch == "t":   # a whole tool call
                            tc = {"id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": txt}
                            if stream:
                                send(chunk(delta({"tool_calls": [dict(index=len(tcalls), **tc)]})))
                            tcalls.append(tc)
                            continue
                        if stream:
                            send(chunk(delta({"reasoning_content": txt} if ch == "r" else {"content": txt})))
                        (rtxt if ch == "r" else ctxt).append(txt)
                elif kind == "end":
                    end = val
                else:
                    err = val
        finally:
            POOL.release(eng)
        usage = None
        if end:
            usage = {"prompt_tokens": end["prompt"], "completion_tokens": end["gen"], "total_tokens": end["prompt"] + end["gen"]}
        log({"id": rid, "queue_ms": round((t_start - t_arrive) * 1000, 1), "end": end, "err": err, "temp": temp, "top_p": top_p, "top_k": top_k, "max": int(mx)})
        if stream:
            if err:
                send({"error": {"message": err}})
            else:
                send(chunk(delta({}), "tool_calls" if tcalls else ("stop" if end["reason"] == "stop" else "length")))
                if inc_usage:
                    send({"id": rid, "object": "chat.completion.chunk", "created": created, "model": A.name, "choices": [], "usage": usage})
            send_done = b"data: [DONE]\n\n"
            if not gone:
                try:
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(send_done), send_done))
                    self.wfile.write(b"0\r\n\r\n")
                except OSError:
                    pass
            return
        if err:
            self._json(500, {"error": {"message": err}})
            return
        if raw:
            tm = {"prompt_ms": end.get("prefill_ms"), "generation_ms": end.get("decode_ms"), "steps": end.get("steps")} if end else None
            self._json(200, {"id": rid.replace("chatcmpl", "cmpl"), "object": "text_completion", "created": created, "model": A.name,
                             "choices": [{"index": 0, "text": "".join(rtxt) + "".join(ctxt), "finish_reason": "stop" if end["reason"] == "stop" else "length"}],
                             "usage": usage, "timings": tm, **({"token_ids": all_ids} if body.get("debug_ids") else {})})
            return
        msg = {"role": "assistant", "content": "".join(ctxt) if (ctxt or not tcalls) else None}
        if any(rtxt):
            msg["reasoning_content"] = "".join(rtxt)
        if tcalls:
            msg["tool_calls"] = tcalls
        fin = "tool_calls" if tcalls else ("stop" if end["reason"] == "stop" else "length")
        self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": A.name,
                         "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
                         "usage": usage, **({"token_ids": all_ids} if body.get("debug_ids") else {})})


def main():
    for e in POOL.engines:
        for _ in range(600):
            try:
                e.connect()
                break
            except OSError:
                time.sleep(1)
        else:
            print("engine socket not reachable: " + e.path, flush=True)
            sys.exit(1)
    srv = ThreadingHTTPServer((A.host, A.port), H)
    srv.daemon_threads = True
    print("inkling server on http://%s:%d/v1 (model %s, ctx %d, %d engine%s)" % (A.host, A.port, A.name, A.ctx, len(POOL.engines),
          "" if len(POOL.engines) == 1 else "s: each request takes the first free one"), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
