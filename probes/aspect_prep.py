"""Entry 94: does a non-square sprite lose to SigLIP2's squash, and does NaFlex win?

Four preps, every one from the same `caption.prepare`/native file:

  a  squash   the stored path: prepare, then patch14-384's processor squashes
              to 384x384 (a 4:1 strip is compressed 4x across)
  b  pad      prepare, padded to a square with grey 128 (0 after the
              processor's mean/std of 0.5), then the same processor
  c  naflex   prepare, then the NaFlex processor as benched in August: it
              re-samples BILINEAR to fit 256 patches of 16
  d  naflex_k the native file, NEAREST by the largest integer k whose padded
              sides are whole multiples of 16 within 256 patches, handed over
              with do_resize=False so nothing re-samples. A file that does not
              fit at k=1 (>256 patches native) takes (c)'s path, and is counted.

Retrieval on three sets (bench.evalset): `variants` (proved families, the
only one with non-square images), pixelgpt's test split (24x24) and the asset
directory. Neighbours are found over the whole set; the per-item hits are then
split by aspect (facets' 0.95-1.05 square band, read off the file) and each prep
is paired against (a) with embed_prep.boot. Kill unless a prep beats (a) by
>= +0.02 top-1 with its lower bound above zero on two of the three sets.

CPU, beside the pipeline; vectors are cached per (set, prep), so a rerun resumes:

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu OMP_NUM_THREADS=12 \
        .venv/bin/python probes/aspect_prep.py
"""
import math
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

from pad import bench, embed
from pad.caption import prepare
from pad.db import connect
from probes.embed_prep import _load, boot

OUT = "probes/aspect_prep"
SETS = {"variants": 3000, "pixelgpt": 2000,
        os.path.expanduser("~/Projects/TheKnownWorld/assets"): 500}
GREY = (128, 128, 128)
PATCH, MAXP = 16, 256


def pad_square(im):
    s = max(im.size)
    out = Image.new("RGB", (s, s), GREY)
    out.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return out


def aligned(path):
    """(image, k) for prep d, or (None, 0) when even k=1 needs >256 patches."""
    im = _load(path).convert("RGB")
    w, h = im.size
    for k in range(PATCH * PATCH, 0, -1):
        m = PATCH // math.gcd(k, PATCH)        # native px that make k*w' % 16 == 0
        W, H = -(-w // m) * m, -(-h // m) * m
        if (W * k // PATCH) * (H * k // PATCH) <= MAXP:
            out = Image.new("RGB", (W, H), GREY)
            out.paste(im, ((W - w) // 2, (H - h) // 2))
            return out.resize((W * k, H * k), Image.NEAREST), k
    return None, 0


@torch.inference_mode()
def vectors(name, paths, batch=16):
    model, proc = embed._load("siglip2" if name in "ab" else "naflex")
    out, fell, t0 = [], 0, time.time()
    for i in range(0, len(paths), batch):
        ims = [prepare(p) for p in paths[i:i + batch]]
        if name == "b":
            ims = [pad_square(im) for im in ims]
        if name == "d":
            got = [aligned(p) for p in paths[i:i + batch]]
            fell += sum(k == 0 for _, k in got)
            # one processor call per image: do_resize differs between them
            px = [proc(images=[a], do_resize=False, return_tensors="pt") if k
                  else proc(images=[im], return_tensors="pt")
                  for (a, k), im in zip(got, ims)]
            px = {key: torch.cat([p[key] for p in px]) for key in px[0]}
        else:
            px = proc(images=ims, return_tensors="pt")
        px = {k: (v.to(embed.DEVICE, model.dtype) if v.is_floating_point()
                  else v.to(embed.DEVICE)) for k, v in px.items()}
        out.append(embed._norm(model.get_image_features(**px)))
        if (i // batch) % 20 == 0:
            n = i + len(ims)
            print(f"  {name}: {n}/{len(paths)} {n / (time.time() - t0):.2f} img/s",
                  flush=True)
    if name == "d":
        print(f"  d: {fell} of {len(paths)} took (c)'s path (>256 patches native)")
    return np.vstack(out)


def main():
    db = connect()
    os.makedirs(OUT, exist_ok=True)
    preps = sys.argv[1:] or ["a", "b", "c", "d"]
    for src, n in SETS.items():
        _, paths, _, lab, cat = bench.evalset(db, n, source=src)
        lab = cat if src == "pixelgpt" else lab
        r = np.array([(lambda s: s[0] / s[1])(Image.open(p).size) for p in paths])
        square = (r >= 0.95) & (r <= 1.05)
        tag = os.path.basename(src)
        print(f"== {tag}: {len(paths)} images, {len(set(lab))} classes,"
              f" {(~square).sum()} non-square", flush=True)
        hits = {}
        for name in preps:
            f = f"{OUT}/{tag}-{name}.npy"
            if not os.path.exists(f):
                t = time.time()
                np.save(f, vectors(name, paths))
                print(f"  {name}: {len(paths) / (time.time() - t):.2f} img/s", flush=True)
            hits[name] = bench.retrieval_hits(np.load(f), lab)
        for split, sel in (("all", slice(None)), ("square", square),
                           ("non-square", ~square)):
            if not np.any(np.ones(len(paths), bool)[sel]):
                continue
            for name in preps:
                t1, ap = hits[name][0][sel], hits[name][1][sel]
                s = f"  {split:10} {name}: n={len(t1)} top1 {t1.mean():.4f} mAP@10 {ap.mean():.4f}"
                if name != "a" and "a" in hits:
                    for i, what in ((0, "top1"), (1, "mAP")):
                        d, lo, hi = boot(hits[name][i][sel], hits["a"][i][sel])
                        s += f" | {what} {d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                print(s, flush=True)


if __name__ == "__main__":
    main()
