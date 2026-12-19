"""Does a video-capable VLM read a GIF better as frames than as our montage?

Every GIF with >= clean.MIN_KEY keyframes reaches the captioner as one
montage of up to 25 frames (entry 66), so a 64px walk cycle is 25 cells in a
768px image. MiniCPM-V 4.7 takes video natively, so the other arm hands it the
same keyframes as a clip, each frame upscaled on its own by caption.prepare.

Rows are the opus set's GIF montages (hand-labelled subjects), so subj@12 is
paired against the stored qwen3-vl and minicpm montage captions. Whether the
*motion* is right has no label here; the captions are written out to be read.
§ 14jm: the video arm ties (judged +0.000 [-0.094, +0.094], n=96) and its
motion sentences are boilerplate.

  .venv-mcpv/bin/python probes/gif_video.py [repo] [-n 866]
"""
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pad import bench, caption, clean, db as padb

REPO = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") \
    else "openbmb/MiniCPM-V-4.7-1B"
N = int(sys.argv[sys.argv.index("-n") + 1]) if "-n" in sys.argv else 866
OUT = f"probes/gif_video-{REPO.split('/')[-1]}.json"
# the montage's own prompt with the grid sentence gone: what is asked is the
# same, only how the frames arrive differs
ASK = caption.FRAMES["gif"].replace(" Do not count the frames or describe the"
                                    " grid: that is already known.", "")


def frames(path):
    """The montage's keyframes, sampled as clean.montage samples them."""
    with Image.open(path) as im:
        keep = clean.keyframes(im)
    if len(keep) > clean.MAX_CELLS:
        keep = [keep[i] for i in np.linspace(0, len(keep) - 1, clean.MAX_CELLS)
                .round().astype(int)]
    return [caption.prepare(Image.fromarray(a)) for a in keep]


d = padb.connect()
ids, _, truth, _, _ = bench.evalset(d, N, source="opus")
q = ",".join(map(str, ids))
rows = {r[0]: r for r in d.execute(
    f"SELECT i.id, i.path, i.alpha_ratio FROM images i JOIN image_side s"
    f" ON s.image_id = i.id WHERE i.id IN ({q})"
    f" AND s.meta->'grid'->'cells' IS NOT NULL")}
keep = [k for k, i in enumerate(ids) if i in rows and bench.subject_words(truth[k])]

from transformers import AutoModelForImageTextToText, AutoProcessor
model = AutoModelForImageTextToText.from_pretrained(
    REPO, dtype=torch.bfloat16, device_map="cuda").eval()
proc = AutoProcessor.from_pretrained(REPO)

res, t0, nfr = {}, time.time(), 0
for k in keep:
    i = ids[k]
    fr = frames(rows[i][1])
    nfr += len(fr)
    bg = f"{caption.TRANSPARENT} " if (rows[i][2] or 0) > caption.CLEAR else ""
    p = f"This is an animated GIF of {len(fr)} keyframes. {bg}Pixel art, shown enlarged. {ASK}"
    msgs = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": p}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
    b = proc(text=[text], videos=[fr], return_tensors="pt", downsample_mode="16x",
             max_slice_nums=1, use_image_id=False, do_sample_frames=False).to(model.device)
    with torch.inference_mode():
        out = model.generate(**b, downsample_mode="16x", max_new_tokens=160, do_sample=False)
    res[i] = proc.decode(out[0, b["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    print(f"{len(res)}/{len(keep)} {len(fr)}fr {res[i][:100]}", flush=True)
dt = time.time() - t0
print(f"{len(res)} gifs, {nfr} frames, {dt:.0f}s: {60 * len(res) / dt:.1f} gif/min")

got = {m: dict(d.execute(f"SELECT image_id, text FROM captions WHERE model=?"
                         f" AND image_id IN ({q})", (m,)))
       for m in ("qwen3-vl", "minicpm-v4.7-1b")}
got["video"] = res
hit = {m: np.array([float(bench.subject_hit(g.get(ids[k], ""), truth[k], bench.BUDGET))
                    for k in keep]) for m, g in got.items()}
rng = np.random.default_rng(0)
idx = rng.integers(len(keep), size=(10000, len(keep)))
for m in ("minicpm-v4.7-1b", "video"):
    dif = hit[m] - hit["qwen3-vl"]
    lo, hi = np.percentile(dif[idx].mean(1), [2.5, 97.5])
    print(f"{m:18} subj@12 {hit[m].mean():.3f}  d vs qwen3-vl {dif.mean():+.3f}"
          f" [{lo:+.3f}, {hi:+.3f}]")
print(f"{'qwen3-vl':18} subj@12 {hit['qwen3-vl'].mean():.3f}  n={len(keep)}")
json.dump([{"id": ids[k], "path": rows[ids[k]][1], "truth": truth[k],
            **{m: got[m].get(ids[k], "") for m in got}} for k in keep],
          open(OUT, "w"), indent=1)
print("wrote", OUT)
