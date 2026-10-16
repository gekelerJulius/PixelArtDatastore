"""Entry 143's yardstick: the stored noun head's tags against wd-tagger's at its
shipped 0.35 cut, on the owner's content chips.

A tag is a yes/no claim, so the ruler is precision and recall on the judged
chips, not the pair AUC § 14gv ranked the scorers by. wd's side is
`c["wd"][noun] >= 0.35`, read off the card. The head's side is
`pad/nouns.py`'s stored P(yes) head (the file the stage would read) over a
grid of cuts. Its output is a logit, so the cut is on its sigmoid. Only
chips whose noun is in both the card's dealt vocabulary and the head's 2,000
count, which is `content_chips.tally`'s rule plus the head's.

The deck is not a uniform draw. `deal` takes `WD_HI` chips from wd's own
calls above 0.35, so wd's positives are over-sampled and its recall here is
an upper bound. Clearing wd's recall on this deck is the harder test.

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/noun_tags.py
"""
import sys
from pathlib import Path

import numpy as np

from pad import db as dbmod, nouns, suspects

sys.path.insert(0, str(Path(__file__).parent))
import content_chips as cc  # noqa: E402

SHIPPED = 0.35
CUTS = np.round(np.arange(0.05, 0.96, 0.05), 2)
BOOTS = 1000


def chips(db):
    rows = cc.judged(db)
    top, wide = cc.load_vocab(), cc.load_vocab(wide=True)
    known = {len(top): set(top), len(wide): set(wide)}
    V = {w: j for j, w in enumerate(nouns.head()["vocab"])}
    rows = [r for r in rows if r[1] in known[r[3].get("vocab", len(top))] and r[1] in V]
    vec = suspects.vectors(db, sorted({r[0] for r in rows}))
    rows = [r for r in rows if r[0] in vec]
    h = nouns.head()
    ids = sorted({r[0] for r in rows})
    P = 1 / (1 + np.exp(-(np.stack([vec[i] for i in ids]) @ h["W"] + h["b"])))
    at = {i: k for k, i in enumerate(ids)}
    img = np.array([r[0] for r in rows])
    y = np.array([r[2] for r in rows])
    wd = np.array([r[3]["wd"].get(r[1], 0.0) >= SHIPPED for r in rows])
    hp = np.array([P[at[r[0]], V[r[1]]] for r in rows])
    return img, y, wd, hp


def pr(y, t):
    tp = (y & t).sum()
    return tp / max(t.sum(), 1), tp / max(y.sum(), 1)


def main():
    db = dbmod.connect()
    img, y, wd, hp = chips(db)
    print(f"{len(y)} chips on {len(set(img))} images, {y.sum()} present")
    imgs = np.unique(img)
    rng = np.random.default_rng(143)
    idx = {i: np.flatnonzero(img == i) for i in imgs}
    draws = [np.concatenate([idx[i] for i in rng.choice(imgs, len(imgs))]) for _ in range(BOOTS)]

    def ci(f):
        b = np.array([f(d) for d in draws])
        return np.nanpercentile(b, [2.5, 97.5], axis=0)

    wp, wr = pr(y, wd)
    (wplo, wrlo), (wphi, wrhi) = ci(lambda d: pr(y[d], wd[d]))
    print(f"wd-tagger >= {SHIPPED}: precision {wp:.3f} [{wplo:.3f}, {wphi:.3f}],"
          f" recall {wr:.3f} [{wrlo:.3f}, {wrhi:.3f}], {wd.sum()} tags")
    print("  cut   prec [95%]              recall [95%]            tags   "
          "d prec vs wd [95%]   d recall vs wd [95%]")
    for c in CUTS:
        t = hp >= c
        p, r = pr(y, t)
        lo, hi = ci(lambda d: pr(y[d], t[d]))
        dlo, dhi = ci(lambda d: np.subtract(pr(y[d], t[d]), pr(y[d], wd[d])))
        ok = "*" if p >= wp and r >= wr else " "
        print(f"{ok} {c:.2f}  {p:.3f} [{lo[0]:.3f}, {hi[0]:.3f}]   {r:.3f} [{lo[1]:.3f}, {hi[1]:.3f}]"
              f"   {t.sum():5d}  {p - wp:+.3f} [{dlo[0]:+.3f}, {dhi[0]:+.3f}]"
              f"   {r - wr:+.3f} [{dlo[1]:+.3f}, {dhi[1]:+.3f}]")


if __name__ == "__main__":
    main()
