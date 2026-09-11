"""TODO entry 42's second yardstick: does Eagle2.5 move the *merge* on small sprites?

`probes/capgate.py` says Eagle2.5-8B names the subject of a sprite drawn below
32px better than any captioner in the ensemble (+0.103 [+0.037, +0.168] over
qwen3-vl at n=214, docs/measured/captioners.md § 14cd). But the ensemble is what ships:
`attrs` reconciles every caption into `merged`, and § 12b's +0.111 for the
merge is on the same scale. A better input the reconciler ignores is worth
nothing, so the entry's own yardstick is `merged`'s subj@12 on that slice with
and without Eagle as a source.

Two arms over the same rows, `attrs.run(blind=True)` exactly as `pad bench
caption merged` runs it, paired bootstrap over images:

* **without** - `PAD_ATTRS_SKIP=eagle2.5-8b`, i.e. the ensemble the pipeline
  runs on the 99.96% of the corpus that has no Eagle caption.
* **with** - Eagle ranked first below 32px (ahead of qwen3-vl in
  `attrs.SMALL_FIRST`) and described by what capgate measured, which is what
  adopting it as a stage would mean. Patched in here, not in `attrs.py`: the
  ranking is the thing being decided.

The store is left holding the *without* arm's text, merged blind - which is how
`pad bench caption merged` leaves every row it scores, and not the sighted merge
the pipeline writes; `pad attrs --redo` over these ids puts that back.

  .venv/bin/python probes/eagle_merge.py -n 500       # llama-swap must be up
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pad import attrs, bench
from pad import db as padb

N = int(sys.argv[sys.argv.index("-n") + 1]) if "-n" in sys.argv else 500
EAGLE = "eagle2.5-8b"
SMALL = 32


def merge(d, ids, skip):
    """subj@12 of `merged` over `ids`, after re-merging them blind."""
    attrs.SKIP[:] = [EAGLE] if skip else []
    where = f"id IN ({','.join(map(str, ids))})"
    for _ in attrs.run(d, where=where, redo=True, blind=True):
        pass
    return dict(d.execute(f"SELECT image_id, text FROM captions WHERE model = 'merged'"
                          f" AND {where.replace('id IN', 'image_id IN')}"))


def main():
    d = padb.connect()
    ids, _, truth, _, _ = bench.evalset(d, N, source="opus")
    q = ",".join(map(str, ids))
    side = {r[0]: max(r[1] or 0, r[2] or 0) for r in d.execute(
        f"SELECT id, COALESCE(native_w, width), COALESCE(native_h, height)"
        f" FROM images WHERE id IN ({q})")}
    has = {r[0] for r in d.execute(
        f"SELECT image_id FROM captions WHERE model = ? AND image_id IN ({q})", (EAGLE,))}
    keep = [k for k, t in enumerate(truth) if bench.subject_words(t)
            and side.get(ids[k], 0) < SMALL and ids[k] in has]
    rows = [ids[k] for k in keep]
    print(f"{len(rows)} scorable rows below {SMALL}px with an {EAGLE} caption")

    small_first = list(attrs.SMALL_FIRST)
    try:
        attrs.SMALL_FIRST[:] = [m for m in small_first if m not in ("dataset", "neighbours")]
        attrs.SMALL_FIRST[:0] = ["dataset", "neighbours", EAGLE]
        attrs.DESCRIBERS[EAGLE] = (
            "a vision-language model that reads very small sprites better than"
            " any other source here: below 32 pixels across it names the subject"
            " 0.360 of the time against qwen3-vl's 0.257 on hand-labelled sprites.")
        with_ = merge(d, rows, skip=False)
    finally:
        attrs.SMALL_FIRST[:] = small_first
        attrs.DESCRIBERS.pop(EAGLE, None)
    without = merge(d, rows, skip=True)      # last, so the store keeps this arm

    t = {ids[k]: truth[k] for k in keep}
    hit = lambda got: np.array([float(bench.subject_hit(got.get(i, ""), t[i], bench.BUDGET))
                                for i in rows])
    a, b = hit(with_), hit(without)
    rng = np.random.default_rng(0)
    idx = rng.integers(len(rows), size=(10000, len(rows)))
    lo, hi = np.percentile((a - b)[idx].mean(1), [2.5, 97.5])
    null = np.percentile((a - a.mean() + b.mean() - b)[idx].mean(1), [2.5, 97.5])
    print(f"merged subj@12  with {EAGLE} first: {a.mean():.3f}   without: {b.mean():.3f}")
    print(f"paired difference {a.mean() - b.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
          f"  (minimum detectable at this n: +-{(null[1] - null[0]) / 2:.3f})")


if __name__ == "__main__":
    main()
