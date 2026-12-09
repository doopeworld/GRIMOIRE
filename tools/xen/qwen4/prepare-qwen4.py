#!/usr/bin/env python3
# GRIMOIRE v1.10.25: build the Qwen4 model folder the Qwen4 engine (GRIMOIRE_QWEN4=1) reads, from
#   SRC  = urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ (the int4 group-64 weights)
#   PLE  = a folder with Xenithium's int8 PLE table files ple-int8-NN.safetensors
#          (xenithium-bake ple --src <Qwen/Qwen4-35B-A3B BF16> --out PLE, or a Xenithium W4A16 bake's folder)
#   OUT  = the new folder: every SRC file linked, the PLE files linked, config.json with
#          text_config.ple_embedding_dtype = "int8", and each SRC shard holding the PLE index tensors
#          (layer_multipliers, ngram_heads_offsets, ngram_heads_vocab_sizes; the PLE files carry them) rewritten without them.
# usage: prepare-qwen4.py SRC PLE OUT        (standard library only)
import json, os, struct, sys

def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return n, json.loads(f.read(n))

def rewrite_without(src, dst, drop):
    n, h = header(src)
    meta = h.pop("__metadata__", None)
    keep = sorted((k for k in h if k not in drop), key=lambda k: h[k]["data_offsets"][0])
    out, off = {}, 0
    for k in keep:
        a, b = h[k]["data_offsets"]
        out[k] = dict(h[k], data_offsets=[off, off + (b - a)])
        off += b - a
    if meta is not None:
        out["__metadata__"] = meta
    hb = json.dumps(out, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        fo.write(struct.pack("<Q", len(hb)))
        fo.write(hb)
        for k in keep:
            a, b = h[k]["data_offsets"]
            fi.seek(8 + n + a)
            left = b - a
            while left:
                chunk = fi.read(min(left, 1 << 24))
                fo.write(chunk)
                left -= len(chunk)

def main():
    if len(sys.argv) != 4:
        sys.exit("usage: prepare-qwen4.py SRC PLE OUT")
    src, ple, out = (os.path.abspath(p) for p in sys.argv[1:])
    ple_files = sorted(f for f in os.listdir(ple) if f.startswith("ple-int8-") and f.endswith(".safetensors"))
    if not ple_files:
        sys.exit(f"no ple-int8-*.safetensors in {ple}")
    index = set()
    for f in ple_files:
        _, h = header(os.path.join(ple, f))
        index |= {k for k in h if k != "__metadata__" and not k.endswith(".weight")}
    os.makedirs(out, exist_ok=True)
    for f in sorted(os.listdir(src)):
        if f in ("config.json", "ple-int8") or f.startswith("ple-int8-"):
            continue
        s, d = os.path.join(src, f), os.path.join(out, f)
        if os.path.lexists(d):
            os.remove(d)
        if f.endswith(".safetensors"):
            _, h = header(s)
            dup = index & set(h)
            if dup:
                print(f"{f}: rewritten without {len(dup)} PLE index tensors")
                rewrite_without(s, d, dup)
                continue
        os.symlink(s, d)
    idx = os.path.join(out, "model.safetensors.index.json")
    if os.path.lexists(idx):  # the index must not name the dropped tensors
        j = json.load(open(os.path.join(src, "model.safetensors.index.json")))
        j["weight_map"] = {k: v for k, v in j["weight_map"].items() if k not in index}
        os.remove(idx)
        json.dump(j, open(idx, "w"), indent=2)
    for f in ple_files:
        d = os.path.join(out, f)
        if os.path.lexists(d):
            os.remove(d)
        os.symlink(os.path.join(ple, f), d)
    c = json.load(open(os.path.join(src, "config.json")))
    c.setdefault("text_config", c)["ple_embedding_dtype"] = "int8"
    json.dump(c, open(os.path.join(out, "config.json"), "w"), indent=2)
    print(f"{out}: ready ({len(ple_files)} PLE files)")

main()
