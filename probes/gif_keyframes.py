#!/usr/bin/env python
"""What MIN_CHANGE to select an animation's keyframes on, and what the montage
looks like at each one.

A keyframe is a frame that differs from the *last kept* frame on at least
MIN_CHANGE of its pixels - one test, which collapses exact duplicates as the
zero case, so there is no second hash pass. The question this probe answers is
the only one a threshold has: at 0.005 a breathing idle animation is sixteen
near-identical cells, at 0.02 a four-frame walk cycle can lose a leg position,
and nothing but a person's eye on the montages tells them apart.

  probes/gif_keyframes.py [n] [--montages m]

Writes `scratchpad/gifkeys/<id>_<thr>.png` for m gifs at each threshold.
"""
import os
import sys
import time

import numpy as np
from PIL import Image, ImageSequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pad import db

THRESHOLDS = (0.005, 0.01, 0.02)
MAX_READ = 400      # frames decoded before a long animation is summarised
FLOOR = 4           # fewer keyframes than this and the file stays a still
CAP = 32            # cells in the montage (the owner, 2026-09-20)
OUT = "scratchpad/gifkeys"


def keyframes(path, thr, max_read=MAX_READ):
    """Indices of the frames worth keeping, and the frames themselves."""
    keep, last = [], None
    with Image.open(path) as im:
        for n, fr in enumerate(ImageSequence.Iterator(im)):
            if n >= max_read:
                break
            # convert per frame, not once: GIF disposal means frame n is a
            # patch over the canvas, and the raw frame is transparent elsewhere.
            a = np.asarray(fr.convert("RGBA"))
            if last is None or (a != last).any(-1).mean() >= thr:
                keep.append((n, a))
                last = a
    return keep


def pick(keep, cap=CAP):
    """`cap` of the kept frames, evenly spaced, first and last always in."""
    if len(keep) <= cap:
        return keep
    idx = np.linspace(0, len(keep) - 1, cap).round().astype(int)
    return [keep[i] for i in idx]


def montage(frames):
    cols = int(np.ceil(np.sqrt(len(frames))))
    rows = int(np.ceil(len(frames) / cols))
    h, w = frames[0][1].shape[:2]
    out = np.zeros((rows * h, cols * w, 4), np.uint8)
    for i, (_, a) in enumerate(frames):
        r, c = divmod(i, cols)
        # a coalesced frame is the canvas size, but a truncated gif can differ
        out[r * h:r * h + a.shape[0], c * w:c * w + a.shape[1]] = a[:h, :w]
    return Image.fromarray(out)


def main(n=200, m=8):
    os.makedirs(OUT, exist_ok=True)
    d = db.connect()
    rows = d.execute(
        "SELECT id, path, n_frames, width, height FROM images WHERE state='live'"
        " AND n_frames>1 ORDER BY random() LIMIT ?", (n,)).fetchall()
    counts = {t: [] for t in THRESHOLDS}
    drawn, t0 = 0, time.monotonic()
    for j, r in enumerate(rows):
        try:
            per = {t: keyframes(r["path"], t) for t in THRESHOLDS}
        except Exception as e:
            print("ERR", r["id"], e)
            continue
        for t, k in per.items():
            counts[t].append(len(k))
        # a gif is only interesting to look at when the thresholds disagree
        if drawn < m and len(per[0.005]) > len(per[0.02]) >= FLOOR:
            for t, k in per.items():
                montage(pick(k)).save(f"{OUT}/{r['id']}_{t}.png")
            print(f"  drew {r['id']} ({r['n_frames']} frames, "
                  + ", ".join(f"{t}:{len(k)}" for t, k in per.items()) + ")")
            drawn += 1
        if (j + 1) % 50 == 0:
            print(f"  {j + 1}/{len(rows)}  {time.monotonic() - t0:.0f}s")
    print(f"\n{len(counts[THRESHOLDS[0]])} gifs, {time.monotonic() - t0:.0f}s"
          f" ({(time.monotonic() - t0) / max(len(rows), 1) * 1000:.0f} ms/gif"
          f" x3 thresholds)")
    for t in THRESHOLDS:
        k = np.array(counts[t])
        print(f"thr {t}: " + "  ".join(f"p{q}={np.percentile(k, q):.0f}"
                                       for q in (25, 50, 75, 90, 99))
              + f"   >=FLOOR {(k >= FLOOR).mean():.1%}"
              + f"   capped {(k > CAP).mean():.1%}"
              + f"   cells/gif {np.minimum(k[k >= FLOOR], CAP).mean():.1f}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(int(args[0]) if args else 200,
         int(sys.argv[sys.argv.index("--montages") + 1]) if "--montages" in sys.argv else 8)
