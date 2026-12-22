"""todo 222 A: every row one3_words trains on gets a caption of its own pixels. The home store's caption text is off
line with the home machine (data v3 on HF holds only the segments' SigLIP2 vectors), so every row is captioned
afresh, whole images included, by the bake-off's pick on Kaggle's free T4s (owner 2026-12-18: caption on Kaggle,
train on Colab).

  rows   (CPU)  -> ORDER.npy: one3.bench's 256 held rows first (the eval reads them from the first run), then the
                encoded training windows and the whole training images interleaved at the pool's share of windows
                (one3.Data.draw keeps it), each kind in a seeded shuffle: any prefix is a sample the run can draw.
                --windows-first puts every window before any whole image; --kept keeps an earlier order's head
  pack   (CPU)  ORDER[a:b] -> DIR/shard_NNN.npz (rows, kind, h, w, off + zlib blob of each map, palettes), the
                bytes a Kaggle dataset carries
  run    (card) caption the shards' rows on one card (CUDA_VISIBLE_DEVICES), every STRIDE-th from START, until a
                deadline: the bake-off's prompt and arm (captioner_bakeoff.prompt / ARMS), NEAREST at an integer
                scale on black, jsonl out, flushed a batch at a time
  merge  (CPU)  the runs' jsonl -> caps.npz beside v3 (pad.gen.words.build: medium words stripped)

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/palette/v3_captions.py rows --data V3 --out ORDER.npy
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/palette/v3_captions.py pack --data V3 --order ORDER.npy \
        --start 0 --count 250000 --out DIR
    python v3_captions.py run --shards 'DIR/shard_*.npz' --out OUT --arm q4 --stride 2 --start 0 --hours 11
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/palette/v3_captions.py merge --runs 'RUNS/*.jsonl' \
        --out V3/caps.npz
"""
import argparse
import glob
import json
import os
import sys
import time
import zlib

import numpy as np

PART = 471859200  # v3's big files sit on HF in 450 MiB parts
SHARD = 25000
K, CLEAR_SHARE, MIN_PX = 64, 0.3, 384  # one3.K; pad.caption.CLEAR and MIN_PX, copied: the card side imports no pad


def order(data, windows_first=False, kept=None):
    """-> the rows to caption, in the order to caption them (rows above). WINDOWS_FIRST: every window before any whole
    image, for when the whole images' captions come from elsewhere (owner 2026-12-18: the home store's, once that
    machine is up). KEPT: an earlier order's rows already handed to a captioner, which keep their places at the head,
    so the shards packed from them stay what they were"""
    sys.path[:0] = ["."]
    from pad.gen import one3 as O
    z = np.load(f"{data}/side.npz")
    keep = ~(z["rej"][z["row_img"]] >= 0.5)
    held, kind = z["held2"], np.load(f"{data}/kind.npy").astype(bool)
    done = np.load(f"{data}/crop_done.npy")
    pool = ~held & keep
    D = type("D", (), {})()
    D.held = np.flatnonzero(held & keep)
    bench = O.bench(D)
    win, whole = np.flatnonzero(pool & kind & done), np.flatnonzero(pool & ~kind)
    share = (pool & kind).sum() / pool.sum()
    rng = np.random.default_rng(0)
    win, whole = rng.permutation(win), rng.permutation(whole)
    # a window at time i / share, a whole image at j / (1 - share): merged by time, each kind at its draw rate
    t = np.concatenate([np.arange(len(win)) / share, np.arange(len(whole)) / (1 - share)])
    rest = np.concatenate([win, whole])
    rest = rest if windows_first else rest[np.argsort(t, kind="stable")]
    print(f"bench {len(bench)}, windows {len(win)} (encoded, of {(pool & kind).sum()}), whole {len(whole)}; "
          f"window share {share:.3f}", flush=True)
    head = bench if kept is None else kept
    assert np.isin(bench, head).all(), "the kept rows must hold the bench"
    return np.concatenate([head, rest[~np.isin(rest, head)]])


class Parts:
    """reads a logical v3 file that HF holds as NAME.partNNN pieces (or whole)"""

    def __init__(s, path):
        s.files = sorted(glob.glob(f"{path}.part*")) or [path]
        s.fh = [open(f, "rb") for f in s.files]

    def read(s, a, n):
        out = b""
        while n:
            pi, off = divmod(a, PART) if len(s.fh) > 1 else (0, a)
            f = s.fh[pi]
            f.seek(off)
            got = f.read(min(n, PART - off) if len(s.fh) > 1 else n)
            out, a, n = out + got, a + len(got), n - len(got)
        return out


def pack(a):
    rows = np.load(a.order)[a.start:a.start + a.count]
    ix, kind = np.load(f"{a.data}/index.npy", mmap_mode="r"), np.load(f"{a.data}/kind.npy")
    maps, pals = Parts(f"{a.maps}/maps.bin"), Parts(f"{a.maps}/pals.npy")
    os.makedirs(a.out, exist_ok=True)
    for k in range(0, len(rows), SHARD):
        r = rows[k:k + SHARD]
        name = f"{a.out}/shard_{(a.start + k) // SHARD:03d}.npz"
        if os.path.exists(name):
            continue
        o = np.asarray(ix[r])
        blob = [maps.read(int(x[0]), int(x[1])) for x in o]
        pal = np.frombuffer(b"".join(pals.read(128 + int(j) * K * 3, K * 3) for j in r), np.uint8).reshape(-1, K, 3)
        np.savez(name, rows=r, kind=kind[r], h=o[:, 2].astype(np.int16), w=o[:, 3].astype(np.int16), pal=pal,
                 off=np.concatenate([[0], np.cumsum([len(b) for b in blob])]),
                 blob=np.frombuffer(b"".join(blob), np.uint8))
        print(name, len(r), flush=True)


def image(z, j):
    """-> (row, PIL image, meta) a shard's row J as the bake-off showed it: the slot map through the palette, a clear
    pixel black, NEAREST at an integer scale to at least MIN_PX on the long side"""
    from PIL import Image
    h, w = int(z["h"][j]), int(z["w"][j])
    m = np.frombuffer(zlib.decompress(z["blob"][z["off"][j]:z["off"][j + 1]].tobytes()), np.uint8).reshape(h, w)
    rgb = z["pal"][j][m.clip(max=K - 1)] * (m < K)[..., None]  # one3.render with alpha dropped onto black
    k = max(1, -(-MIN_PX // max(h, w)))
    return int(z["rows"][j]), Image.fromarray(rgb.astype(np.uint8)).resize((w * k, h * k), Image.NEAREST), \
        dict(kind="window" if z["kind"][j] else "whole", clear=bool((m >= K).mean() > CLEAR_SHARE), tags=[])


def run(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import captioner_bakeoff as B
    end = time.time() + 3600 * a.hours
    model, tags = B.ARMS[a.arm]
    assert not tags, "an arm with tags needs each row's tags in the shard"
    os.makedirs(a.out, exist_ok=True)
    gen = None
    if a.engine == "vllm":
        from vllm import LLM, SamplingParams
        kw = {"mm_encoder_attn_backend": a.mm_attn} if a.mm_attn else {}
        llm = LLM(model, dtype="half", max_model_len=2048, limit_mm_per_prompt={"image": 1}, seed=0,
                  gpu_memory_utilization=0.9, max_num_seqs=a.seqs, **kw)
        sp = SamplingParams(temperature=0, max_tokens=B.MAX_NEW)

        def gen(ims, ps):
            import base64
            import io

            def url(im):
                b = io.BytesIO()
                im.save(b, "PNG")
                return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
            conv = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url(im)}},
                                                  {"type": "text", "text": p}]}] for im, p in zip(ims, ps)]
            return [o.outputs[0].text.strip() for o in llm.chat(conv, sp, use_tqdm=False,
                                                                chat_template_kwargs=B.NOTHINK)]
    n, t0 = 0, time.time()
    for f in sorted(glob.glob(a.shards)):
        out = f"{a.out}/{os.path.basename(f)[:-4]}_{a.start}of{a.stride}.jsonl"
        done = {json.loads(line)["row"] for line in open(out)} if os.path.exists(out) else set()
        z = dict(np.load(f))
        todo = [j for j, r in enumerate(z["rows"]) if j % a.stride == a.start and int(r) not in done]
        with open(out, "a") as fh:
            for i in range(0, len(todo), a.chunk):
                if time.time() > end:
                    print(f"deadline: {n} captions in {(time.time() - t0) / 60:.0f} min", flush=True)
                    return
                rows, ims, meta = zip(*(image(z, j) for j in todo[i:i + a.chunk]))
                ps = [B.prompt(m, False) for m in meta]
                caps = gen(ims, ps) if gen else list(B.hf_chat(model, list(ims), ps, a.batch))
                fh.writelines(json.dumps({"row": r, "cap": c}) + "\n" for r, c in zip(rows, caps))
                fh.flush()
                n += len(caps)
                print(f"{os.path.basename(f)} {i + len(caps)}/{len(todo)}  {n / (time.time() - t0) * 60:.0f} img/min",
                      flush=True)
    print(f"all shards: {n} captions in {(time.time() - t0) / 60:.0f} min", flush=True)


def merge(a):
    sys.path[:0] = ["."]
    from pad.gen.words import build
    caps = {}
    for f in sorted(glob.glob(a.runs)):
        for line in open(f):
            d = json.loads(line)
            caps[d["row"]] = d["cap"]
    build(caps, a.out)
    print(f"{len(caps)} captions -> {a.out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("rows")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--windows-first", action="store_true")
    p.add_argument("--kept", help="OLD.npy:N, an earlier order's first N rows, already handed out")
    p = sub.add_parser("pack")
    p.add_argument("--data", required=True)
    p.add_argument("--maps", help="where maps.bin and pals.npy (or their parts) are; default DATA")
    p.add_argument("--order", required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=250000)
    p.add_argument("--out", required=True)
    p = sub.add_parser("run")
    p.add_argument("--shards", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--arm", default="q4")
    p.add_argument("--engine", default="hf", choices=("hf", "vllm"))
    p.add_argument("--mm-attn", default="", help="vLLM's vision attention backend (TORCH_SDPA on a T4)")
    p.add_argument("--seqs", type=int, default=64)
    p.add_argument("--batch", type=int, default=32, help="hf: rows a generate call")
    p.add_argument("--chunk", type=int, default=256, help="rows between flushes")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--hours", type=float, default=11.0)
    p = sub.add_parser("merge")
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "rows":
        kept = None
        if a.kept:
            f, n = a.kept.rsplit(":", 1)
            kept = np.load(f)[:int(n)]
        np.save(a.out, order(a.data, a.windows_first, kept))
    elif a.cmd == "pack":
        a.maps = a.maps or a.data
        pack(a)
    else:
        {"run": run, "merge": merge}[a.cmd](a)


if __name__ == "__main__":
    main()
