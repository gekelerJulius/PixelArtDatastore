"""Strata (Swift-Qwen3.8-Flash-Next IQ2_XS, :8085) as a captioner, on the
hand-written subjects - the teacher question of todo/139.

    strata-up && PAD_LLM_KEY=... .venv/bin/python probes/strata_caption.py -n 200; strata-down

Strata holds the card and ~38 GB of RAM, so the pipeline is down while this
runs. Captions go to scratchpad/strata_caption.jsonl keyed by image id (a
re-run asks only for what is missing) and NOT to `captions`: a row there
clears `aligned_at` and would hand `attrs` a fifth input nobody decided on.

It is given the bare `caption.PROMPT`, not `prompt_for`'s per-row layout and
medium, which the stored qwen3-vl captions did get - so on sheets and GIF
montages the comparison leans against Strata, not for it.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pad import bench, caption, db as dbm  # noqa: E402

HOST = "http://127.0.0.1:8085/v1"
MODEL = "swift-1.5-iq2_xs"
OUT = "scratchpad/strata_caption.jsonl"
STORED = ["merged", "qwen3-vl", "florence2", "wd-tagger"]


def hits(cands, truth, budget):
    """Per-row subject hit, NaN where the label names no subject or there is no caption."""
    return np.array([float(bench.subject_hit(c, t, budget)) if c and bench.subject_words(t)
                     else np.nan for c, t in zip(cands, truth)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    db = dbm.connect()
    ids, paths, truth, _, _ = bench.evalset(db, a.n, source="opus")
    done = {}
    if os.path.exists(OUT):
        done = {r["id"]: r["text"] for r in map(json.loads, open(OUT))}
    todo = [(i, p) for i, p in zip(ids, paths) if i not in done]
    if todo and not a.score_only:
        ims = [(i, caption.prepare(p)) for i, p in todo]
        ims = [(i, im) for i, im in ims if im is not None]
        t0 = time.time()
        with bench.card() as smi, open(OUT, "a") as f:
            gen = caption.llamaswap([im for _, im in ims], model=MODEL, host=HOST,
                                    workers=a.workers)
            for k, ((i, _), text) in enumerate(zip(ims, gen), 1):
                done[i] = text
                f.write(json.dumps({"id": i, "text": text}) + "\n")
                f.flush()
                if k % 20 == 0:
                    print(f"  {k}/{len(ims)}  {k / (time.time() - t0) * 60:.1f} img/min", flush=True)
        print(bench.rate(smi, len(ims), db.execute(
            "SELECT count(*) FROM images WHERE state='live'").fetchone()[0]), flush=True)

    cands = {"strata": [done.get(i, "") for i in ids]}
    for m in STORED:
        got = dict(db.execute("SELECT image_id, text FROM captions WHERE model=?"
                              " AND image_id = ANY(?)", (m, list(ids))))
        cands[m] = [got.get(i, "") for i in ids]
    # the probe's own seed: these intervals are cited (CLAUDE.md, shared helpers)
    rng = np.random.default_rng(139)
    print(f"{'model':12}{'cov':>6}{'words':>7}{'subj':>7}{'subj@12':>9}"
          f"   strata - model on shared rows, subj@12 [95%]")
    hs = hits(cands["strata"], truth, bench.BUDGET)
    for m, c in cands.items():
        h, h12 = hits(c, truth, None), hits(c, truth, bench.BUDGET)
        words = np.mean([len(x.split()) for x in c if x]) if any(c) else 0
        line = (f"{m:12}{np.mean([bool(x) for x in c]):>6.2f}{words:>7.0f}"
                f"{np.nanmean(h):>7.3f}{np.nanmean(h12):>9.3f}")
        if m != "strata":
            d = (hs - h12)[~np.isnan(hs - h12)]
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            line += f"   {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] n={len(d)}"
        print(line)


if __name__ == "__main__":
    main()
