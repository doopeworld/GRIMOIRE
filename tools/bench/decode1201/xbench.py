import json, sys, hashlib, urllib.request
# xbench.py PORT FILES...: each file one greedy 256-token raw continuation (after one warm run of the first);
# per file tokens a step / ms a step / tok/s and a text hash, then the sums over all files
port, files = sys.argv[1], sys.argv[2:]
def run(f):
    body = json.dumps({"prompt": open(f, encoding="utf-8").read(), "max_tokens": 256, "temperature": 0}).encode()
    req = urllib.request.Request("http://127.0.0.1:%s/v1/completions" % port, body, {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())
run(files[0])
G = T = S = 0
for f in files:
    r = run(f)
    g, tm = r["usage"]["completion_tokens"], r["timings"]
    st = max(1, tm["steps"])
    G += g - 1; T += tm["generation_ms"]; S += st
    print("  %-10s %.2f tok/step %.2f ms/step %6.1f tok/s %s" % (f.split("/")[-1], (g - 1) / st, tm["generation_ms"] / st,
          1000.0 * (g - 1) / tm["generation_ms"], hashlib.md5(r["choices"][0]["text"].encode()).hexdigest()[:8]))
print("  ALL        %.2f tok/step %.2f ms/step %6.1f tok/s" % (G / S, T / S, 1000.0 * G / T))
