import json, os, sys, time, threading, urllib.request
TEMP = float(os.environ.get("CONC_TEMP", "0"))
# conc.py PORT N...: N parallel chat requests (different prompts, 256 tokens, greedy), streamed; per request the time to
# its first chunk and its end; total generated tokens / wall
port = sys.argv[1]
prompts = [
    "Write a Python function that merges two sorted lists into one sorted list.",
    "Explain in a short paragraph why the sky is blue.",
    "Write a short story opening about a lighthouse keeper.",
    "Write a JavaScript function that debounces another function.",
    "Summarize the causes of the French Revolution in five sentences.",
    "Write a SQL query that finds the top 3 customers by total order value.",
    "Describe how a hash map works, briefly.",
    "Write a C function that reverses a string in place.",
]

def one(i, out, t0):
    body = json.dumps({"model": "x", "messages": [{"role": "user", "content": prompts[i % len(prompts)]}],
                       "max_tokens": 256, "temperature": TEMP, "top_p": 0.95 if TEMP > 0 else 1.0, "seed": i, "stream": True,
                       "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port, body, {"Content-Type": "application/json"})
    first = None; ntok = 0; chunks = 0; text = []
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            d = json.loads(line[5:])
            if d.get("usage"): ntok = d["usage"].get("completion_tokens", ntok)
            ch = d.get("choices") or []
            if ch and (ch[0].get("delta") or {}):
                dl = ch[0]["delta"]
                if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning"):
                    chunks += 1
                    text.append(dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning") or "")
                    if first is None: first = time.perf_counter() - t0
    out[i] = (first, time.perf_counter() - t0, ntok or chunks, "".join(text))

for n in [int(x) for x in sys.argv[2:]]:
    out = {}
    t0 = time.perf_counter()
    th = [threading.Thread(target=one, args=(i, out, t0)) for i in range(n)]
    for t in th: t.start()
    for t in th: t.join()
    wall = time.perf_counter() - t0
    toks = sum(v[2] for v in out.values())
    firsts = sorted(v[0] for v in out.values() if v[0] is not None)
    ends = sorted(v[1] for v in out.values())
    print("users %d: %d tokens in %.2f s -> total %.1f tok/s, per user %.1f tok/s; first chunk min / median / max %.2f / %.2f / %.2f s; done %.2f .. %.2f s"
          % (n, toks, wall, toks / wall, toks / wall / n, firsts[0], firsts[len(firsts) // 2], firsts[-1], ends[0], ends[-1]))
    if os.environ.get("CONC_SHOW"):
        print("   sample (user 0):", repr(out[0][3][:240]))
