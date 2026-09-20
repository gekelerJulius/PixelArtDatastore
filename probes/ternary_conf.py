"""Is the ternary 27B a captioner, and does its own confidence mean anything?

Two questions on one pass over the hand-labelled `opus` set: subj@12 against
`qwen3-vl`'s 0.376 (docs/measured/captioners.md § slot 4), and whether the number the
model writes after its caption separates the captions it got right from the
ones it did not. A stated confidence is only worth storing if it does - a
constant 90 is a rate-limited way of writing nothing.

    ./gpu-job.sh ternary-conf env PYTHONPATH=$PWD .venv/bin/python \
        probes/ternary_conf.py 300

Reads PAD_GGUF_HOST (caption.CHALLENGER), so it scores whatever is served
there and never touches the pipeline's endpoint or the store.
"""
import json
import os
import re
import sys
import time

import numpy as np

from pad import bench, caption, db

# The caption prompt plus one line. Deliberately appended rather than rewritten:
# a different caption prompt would make the subj@12 incomparable with the
# incumbent's, and the confidence is the only thing being added.
PROMPT = caption.PROMPT + (
    "\nFinally, on a line of its own, write `confidence: N` where N is 0-100:"
    " how sure you are that the noun phrase you gave is what this actually"
    " depicts. Be honest - a low number is more useful than a wrong high one.")


def split_conf(text):
    """(caption without the confidence line, confidence 0-1 or None)."""
    m = re.search(r"confidence:\s*(\d{1,3})", text, re.I)
    if not m:
        return text.strip(), None
    return (text[:m.start()].strip(), min(int(m.group(1)), 100) / 100)


def main(n=300, model="qwen3.8-27b", workers=None):
    """`model` is served on PAD_GGUF_HOST; pass the incumbent's host to pair."""
    d = db.connect()
    _, paths, truth, _, _ = bench.evalset(d, n, source="opus")
    # keep the truth beside the image: dropping the unreadable ones from the
    # image list alone shifts every caption after the first hole onto the wrong
    # label, and the score that comes out of that is a permutation test.
    keep = [(x, y) for x, y in zip(map(caption.prepare, paths), truth)
            if x is not None]
    t0 = time.time()
    out = list(caption.llamaswap([x for x, _ in keep], model=model, prompt=PROMPT,
                                 host=caption.CHALLENGER,
                                 workers=workers or caption.GGUF_PARALLEL, max_new=200))
    assert len(out) == len(keep)
    rate = len(out) / (time.time() - t0) * 60
    pairs = [(split_conf(t), y) for t, (_, y) in zip(out, keep)
             if bench.subject_words(y)]
    hit = np.array([bench.subject_hit(c, y, bench.BUDGET) for (c, _), y in pairs])
    conf = np.array([x if x is not None else np.nan for (_, x), _ in pairs])
    # per item, so two models scored on the same draw can be paired - a mean
    # with no interval cannot separate "better" from "not measured".
    with open(f"scratchpad/conf-{model}.json", "w") as f:
        json.dump({"hit": hit.tolist(), "conf": conf.tolist(), "rate": rate}, f)
    print(f"{model}: n={len(hit)}  subj@12={hit.mean():.3f}  {rate:.1f} img/min")
    have = ~np.isnan(conf)
    print(f"  stated a confidence on {have.mean():.0%} of them,"
          f" spread {np.nanmin(conf):.2f}-{np.nanmax(conf):.2f},"
          f" sd {np.nanstd(conf):.3f}")
    if have.sum() < 20 or np.nanstd(conf) < 1e-6:
        return print("  no usable spread: the number is not a signal")
    c, h = conf[have], hit[have]
    # Equal-width bins, and the count is printed beside every one: a calibration
    # curve with 3 items in a bin is a curve through noise.
    edges = np.arange(0, 1.01, 0.2)
    ece = 0.0
    print(f"  {'bin':>12}{'n':>6}{'stated':>9}{'actual':>9}")
    for lo, hi in zip(edges, edges[1:]):
        k = (c >= lo) & (c < hi if hi < 1 else c <= 1)
        if k.sum():
            ece += k.sum() / len(c) * abs(c[k].mean() - h[k].mean())
            print(f"  {f'{lo:.1f}-{hi:.1f}':>12}{k.sum():>6}"
                  f"{c[k].mean():>9.3f}{h[k].mean():>9.3f}")
    # AUC by the rank statistic, which is what "does it separate them" means;
    # ECE only says the numbers are on the right scale, and a constant 0.38
    # would be perfectly calibrated and useless.
    from scipy.stats import mannwhitneyu
    auc = (mannwhitneyu(c[h == 1], c[h == 0]).statistic /
           (max((h == 1).sum(), 1) * max((h == 0).sum(), 1))) if 0 < h.mean() < 1 else float("nan")
    print(f"  ECE {ece:.3f}   Brier {np.mean((c - h) ** 2):.3f}   AUC {auc:.3f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300, *sys.argv[2:3],
         *map(int, sys.argv[3:4]))
