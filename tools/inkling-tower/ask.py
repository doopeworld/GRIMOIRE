# ask.py PORT [--file F [--pos FRAC --key K] [--tokens N]] [--max N] QUESTION  -> answer, prompt tokens, timings (greedy)
import json, sys, time, argparse, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("port", type=int); ap.add_argument("question")
ap.add_argument("--file"); ap.add_argument("--chars", type=int, default=0)
ap.add_argument("--filler", type=int, default=0, help="passkey test: this many filler sentences")
ap.add_argument("--pos", type=float, default=0.5); ap.add_argument("--key", default="")
ap.add_argument("--max", type=int, default=200); ap.add_argument("--effort", default="none"); ap.add_argument("--dump"); ap.add_argument("--tag", default=""); ap.add_argument("--model", default="x")
A = ap.parse_args()
ctx = ""
if A.file:
    ctx = open(A.file, errors="ignore").read()
    if A.chars: ctx = ctx[:A.chars]
if A.filler:
    f = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    n = A.filler; k = int(n * A.pos)
    ctx = f * k + "The pass key is " + A.key + ". Remember it. " + A.key + " is the pass key. " + f * (n - k)
msg = (ctx + "\n\n" + A.question) if ctx else A.question
if A.tag: msg = "Session " + A.tag + ".\n" + msg
body = {"model": A.model, "messages": [{"role": "user", "content": msg}], "max_tokens": A.max, "temperature": 0,
        "reasoning_effort": A.effort, "stream": True, "stream_options": {"include_usage": True}}
req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % A.port, data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time(); first = None; out = []; reas = []; n = 0; usage = None
try:
    with urllib.request.urlopen(req, timeout=7200) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            d = json.loads(line[5:])
            if d.get("usage"): usage = d["usage"]
            for c in d.get("choices", []):
                de = c.get("delta", {})
                if de.get("content") or de.get("reasoning_content"):
                    if first is None: first = time.time()
                    n += 1
                out.append(de.get("content") or ""); reas.append(de.get("reasoning_content") or "")
except urllib.error.HTTPError as e:
    print("HTTP", e.code, e.read().decode()[:600]); sys.exit(1)
t1 = time.time()
if A.dump: open(A.dump, "w").write("REASONING:\n" + "".join(reas) + "\n\nANSWER:\n" + "".join(out) + "\n")
print("ANSWER:", "".join(out).strip()[:1500])
if "".join(reas).strip(): print("REASONING:", "".join(reas).strip()[:400])
print("chars %d, first token %.1f s, then %d chunks in %.1f s, usage %s" % (len(msg), (first or t1) - t0, n, t1 - (first or t1), usage))
