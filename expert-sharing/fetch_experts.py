"""Download only selected routed-expert tensors (and their scales) from a
sharded safetensors checkpoint on the Hugging Face Hub, using HTTP Range
requests against the shard files.  Nothing is executed from the downloads.

Usage:
  python -I fetch_experts.py --meta META_DIR --out OUT_DIR --layers 2 12 22 32 39 [--headers-only]

Each layer is written as OUT_DIR/layer{L}.npz-like raw files:
  OUT_DIR/L{L}/{name}.bin  (raw bytes)  + OUT_DIR/L{L}/manifest.json (dtype, shape)
"""
import argparse, json, os, struct, sys, time
import requests

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
BASE = f"https://huggingface.co/{REPO}/resolve/main/"

_hdr_cache = {}


def get(url, start, end, tries=40):
    for t in range(tries):
        try:
            r = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
            if r.status_code in (200, 206):
                data = r.content
                if len(data) != end - start + 1:
                    raise IOError(f"short read {len(data)} vs {end-start+1}")
                return data
            raise IOError(f"HTTP {r.status_code}")
        except Exception as e:  # noqa
            print("retry", t, e, file=sys.stderr)
            time.sleep(min(60, 5 + 5 * t))
    raise RuntimeError("download failed")


def header(shard):
    if shard in _hdr_cache:
        return _hdr_cache[shard]
    url = BASE + shard
    n = struct.unpack("<Q", get(url, 0, 7))[0]
    if n > 50_000_000:
        raise ValueError("implausible header size")
    h = json.loads(get(url, 8, 8 + n - 1))
    _hdr_cache[shard] = (h, 8 + n)
    return _hdr_cache[shard]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    ap.add_argument("--headers-only", action="store_true")
    a = ap.parse_args()
    wm = json.load(open(os.path.join(a.meta, "model.safetensors.index.json")))["weight_map"]
    for L in a.layers:
        pre = f"layers.{L}.ffn."
        names = sorted(k for k in wm if k.startswith(pre) and (".experts." in k or ".shared_experts." in k))
        odir = os.path.join(a.out, f"L{L}")
        os.makedirs(odir, exist_ok=True)
        man_path = os.path.join(odir, "manifest.json")
        man = json.load(open(man_path)) if os.path.exists(man_path) else {}
        # group contiguous ranges per shard to reduce request count
        per_shard = {}
        for k in names:
            per_shard.setdefault(wm[k], []).append(k)
        for shard, ks in per_shard.items():
            h, off = header(shard)
            ents = sorted(((h[k]["data_offsets"][0], h[k]["data_offsets"][1], k) for k in ks))
            if a.headers_only:
                for s, e, k in ents[:12]:
                    print(shard, k, h[k]["dtype"], h[k]["shape"], e - s)
                continue
            # merge into chunks of <= 256 MB of contiguous runs
            chunks, cur = [], []
            for s, e, k in ents:
                if cur and (s != cur[-1][1] or e - cur[0][0] > 256 << 20):
                    chunks.append(cur); cur = []
                cur.append((s, e, k))
            if cur:
                chunks.append(cur)
            for ch in chunks:
                if all(k in man for _, _, k in ch):
                    continue
                s0, e0 = ch[0][0], ch[-1][1]
                buf = get(BASE + shard, off + s0, off + e0 - 1)
                for s, e, k in ch:
                    with open(os.path.join(odir, k[len(pre):] + ".bin"), "wb") as f:
                        f.write(buf[s - s0:e - s0])
                    man[k] = {"dtype": h[k]["dtype"], "shape": h[k]["shape"], "file": k[len(pre):] + ".bin"}
                json.dump(man, open(man_path, "w"))
                print(time.strftime("%H:%M:%S"), f"L{L}", shard, f"{(e0-s0)/1e6:.0f} MB", len(man), "/", len(names), flush=True)
        if not a.headers_only:
            print(f"layer {L} done: {len(man)} tensors", flush=True)


if __name__ == "__main__":
    main()
