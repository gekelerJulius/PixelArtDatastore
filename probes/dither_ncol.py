"""Does dither's colour-distance limit have to depend on the palette size?

`dither.NEAR` (120) drops every checkerboard whose two colours are far apart,
because in a 64-colour image that is a chequered floor tile. In a 1-bit image
black-against-white is the *only* checkerboard there is, so all 14,236 live
dark+light two-tone images score as undithered however much shading they
carry. The idea is to make the limit a function of the colour count: no limit
at 2-4 colours, a tighter one as the palette grows.

Each labelled image (`image_facts` attr `dither`, source `human`, 'unclear'
dropped) is read the way pixels.py reads it, and two things are kept: the
|dRGB|_1 of every checkerboard window, and the colour count of that array.
Every policy is then scored from those, with no second decode.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/dither_ncol.py [deal]
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from pad import db as dbmod
from pad import dither
from pad.features import small

BINS = np.arange(0, 766, 15)


def read(row):
    i, p = row
    try:
        a = small(Image.open(p).convert("RGB"), dither.MAX_SIDE)
    except Exception:
        return None
    tl, tr, bl, br = a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]
    m = (tl == br).all(-1) & (tr == bl).all(-1) & (tl != tr).any(-1)
    D = np.abs(tl - tr).sum(-1)
    # a 3x3 checker patch: four overlapping windows that all alternate. A 1px
    # diagonal outline makes isolated 2x2 windows and never one of these.
    c = m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]
    ncol = len(np.unique(a.astype(np.int32) @ np.array([65536, 256, 1])))
    return (i, np.histogram(D[m], BINS)[0], m.size, ncol,
            np.histogram(D[:-1, :-1][c], BINS)[0], max(c.size, 1))


def limit(ncol, lo, hi):
    """No limit up to `lo` colours, NEAR from `hi` on, log-linear between."""
    if ncol <= lo:
        return 765
    if ncol >= hi:
        return dither.NEAR
    t = np.log(ncol / lo) / np.log(hi / lo)
    return 765 + t * (dither.NEAR - 765)


def score(h, n, cut):
    return h[:int(np.searchsorted(BINS[1:], cut, side="right"))].sum() / n


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s)


POL = {"NEAR=120 (now)": lambda c: dither.NEAR, "no limit": lambda c: 765,
       **{f"<= {lo} free, 120 from {hi}": (lambda c, lo=lo, hi=hi: limit(c, lo, hi))
          for lo, hi in ((4, 4.01), (4, 16), (4, 64), (4, 256), (8, 64), (16, 256))}}


def scores(got):
    S = {k: np.array([score(h, n, f(c)) for _, h, n, c, _, _ in got]) for k, f in POL.items()}
    S.update({f"3x3, {k}": np.array([score(h, n, f(c)) for _, _, _, c, h, n in got])
              for k, f in POL.items()})
    # the proposal: 3x3 patches with no limit where the palette is <=4 colours
    # (the low-colour deck), today's rule above that (the old deck)
    S["hybrid: <=4 -> 3x3 no limit"] = np.array(
        [score(h3, n3, 765) if c <= 4 else score(h, n, dither.NEAR) for _, h, n, c, h3, n3 in got])
    return S


def main():
    db = dbmod.connect()
    rows = db.execute("SELECT f.image_id, COALESCE(i.clean_path, i.path), f.value = 'dithered'"
                      " FROM image_facts f JOIN images i ON i.id = f.image_id"
                      " WHERE f.attr = 'dither' AND f.source = 'human'"
                      " AND f.value <> 'unclear'").fetchall()
    lab = {i: y for i, _, y in rows}
    with Pool(12) as pool:
        got = [r for r in pool.map(read, [(i, p) for i, p, _ in rows], chunksize=8) if r]
    y = np.array([lab[i] for i, *_ in got])
    nc = np.array([r[3] for r in got])
    print(f"{len(got)} labelled ({y.sum()} dithered); colours <=4: {(nc <= 4).sum()},"
          f" <=16: {(nc <= 16).sum()}, <=64: {(nc <= 64).sum()}")
    S = scores(got)
    rng = np.random.default_rng(0)
    B = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
    base = S["NEAR=120 (now)"]
    for k, s in S.items():
        d = [auc(y[b], s[b]) - auc(y[b], base[b]) for b in B if 0 < y[b].sum() < len(b)]
        print(f"  {k:28s} AUC {auc(y, s):.3f}  vs now {np.mean(d):+.3f}"
              f" [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")
    return got, y, S



# The deck above holds 19 images of <=4 colours, so it cannot see the subgroup
# the change is for. `deal` writes a low-colour yardstick to the /label
# worklist, stratified by where the two rules disagree, and keeps each card's
# cell in DECK so the tally can weight it back to the population.
DECK = "scratchpad/dither_lowcol-deck.json"
CELLS = (("onebit", 25), ("hybrid only", 25), ("outline-like", 25), ("now", 15), ("zero", 10))


def cell(r, onebit):
    i, h, n, nc, h3, n3 = r
    if i in onebit:
        return "onebit"
    if score(h, n, dither.NEAR) > 0:
        return "now"
    if score(h3, n3, 765) > 0:
        return "hybrid only"
    if score(h, n, 765) > 0:
        return "outline-like"     # 2x2 windows with no 3x3 patch: what no-limit alone would credit
    return "zero"


def deal(sample=20_000):
    import json
    from pad import browse_label
    db = dbmod.connect()
    rows = db.execute("SELECT id, COALESCE(clean_path, path) FROM images"
                      " WHERE state = 'live' AND n_frames = 1 AND true_colors BETWEEN 2 AND 4"
                      " AND id NOT IN (SELECT image_id FROM image_facts"
                      "                WHERE attr = 'dither' AND source = 'human')"
                      " ORDER BY md5(id::text) LIMIT ?", (sample,)).fetchall()
    onebit = {i for (i,) in db.execute("SELECT image_id FROM image_facts WHERE attr = 'onebit'")}
    # serial on purpose: a Pool here hung twice with every worker in
    # futex_do_wait at 0% CPU (3h19m under fork, again under forkserver), and
    # one process reads 2,000 of these in 10s, so 20k is under two minutes
    got = []
    for k, row in enumerate(rows):
        if (r := read(row)) and r[3] <= 4:
            got.append(r)
        if k % 2000 == 0:
            print(f"  {k:,}/{len(rows):,} read", flush=True)
    by = {}
    for r in got:
        by.setdefault(cell(r, onebit), []).append(r[0])
    print(f"{len(got):,} of {len(rows):,} read at <=4 colours: "
          + ", ".join(f"{c} {len(by.get(c, [])):,}" for c, _ in CELLS))
    deck = {i: c for c, k in CELLS for i in by.get(c, [])[:k]}
    pop = {c: len(by.get(c, [])) for c, _ in CELLS}
    Path(DECK).write_text(json.dumps({"cells": {str(i): c for i, c in deck.items()}, "pop": pop}))
    # interleaved, so a session that stops at card 40 has every cell in it
    order = sorted(deck, key=lambda i: (i * 2654435761) % 1000003)
    with browse_label.WORKLIST.open("a") as f:
        f.write(f"# probes/dither_ncol.py deal: {len(order)} low-colour dither cards\n")
        f.writelines(f"{i}\tdither\n" for i in order)
    print(f"{len(order)} cards -> {browse_label.WORKLIST}; /label?q=attrs&focus=dither")


def tally(deck=DECK):
    """Score every policy on the owner's answers to the low-colour deck.

    Each card is weighted by its cell's population share over its labelled
    count, so the AUC is the 2-4-colour corpus's and not the stratified
    draw's; the bootstrap resamples within each cell for the same reason.
    "credits" is the population share each rule scores above zero, split by
    the answer - what a filter on dither > 0 would let in."""
    import json
    from sklearn.metrics import roc_auc_score
    d = json.loads(Path(deck).read_text())
    cells, pop = {int(i): c for i, c in d["cells"].items()}, d["pop"]
    db = dbmod.connect()
    rows = db.execute("SELECT f.image_id, COALESCE(i.clean_path, i.path), f.value = 'dithered'"
                      " FROM image_facts f JOIN images i ON i.id = f.image_id"
                      " WHERE f.attr = 'dither' AND f.source = 'human' AND f.value <> 'unclear'"
                      " AND f.image_id = ANY(?)", (list(cells),)).fetchall()
    lab = {i: y for i, _, y in rows}
    got = [r for r in map(read, [(i, p) for i, p, _ in rows]) if r]
    ids = [r[0] for r in got]
    y = np.array([lab[i] for i in ids])
    c = np.array([cells[i] for i in ids])
    n = {k: (c == k).sum() for k in pop}
    w = np.array([pop[k] / n[k] for k in c])
    print(f"{len(got)} answered ({y.sum()} dithered), by cell: "
          + ", ".join(f"{k} {(y[c == k]).sum()}/{n[k]}" for k in pop))
    S = scores(got)
    rng = np.random.default_rng(0)
    idx = {k: np.flatnonzero(c == k) for k in pop}
    B = [np.concatenate([rng.choice(v, len(v)) for v in idx.values()]) for _ in range(2000)]
    base = S["NEAR=120 (now)"]
    wy = w[y].sum()
    for k, s in S.items():
        dd = [roc_auc_score(y[b], s[b], sample_weight=w[b])
              - roc_auc_score(y[b], base[b], sample_weight=w[b]) for b in B]
        tp, fp = w[y & (s > 0)].sum() / wy, w[~y & (s > 0)].sum() / w[~y].sum()
        print(f"  {k:28s} AUC {roc_auc_score(y, s, sample_weight=w):.3f}"
              f"  vs now {np.mean(dd):+.3f} [{np.percentile(dd, 2.5):+.3f},"
              f" {np.percentile(dd, 97.5):+.3f}]  credits {tp:.0%} of dithered,"
              f" {fp:.0%} of not")


DECK2 = "scratchpad/dither_bands-deck.json"


def bands(sample=20_000, per=20):
    """A confirmation deck for the rule as written. A fresh md5 sample of
    unlabelled <=4-colour stills, scored by `dither.of`, with `per` cards from
    each band: score 0, then the four quartiles of the scores above 0. `pop`
    keeps each band's share of the sample, so `tally2` can weight it back."""
    import json
    from pad import browse_label
    db = dbmod.connect()
    rows = db.execute("SELECT id, COALESCE(clean_path, path) FROM images"
                      " WHERE state = 'live' AND n_frames = 1 AND true_colors BETWEEN 2 AND 4"
                      " AND id NOT IN (SELECT image_id FROM image_facts"
                      "                WHERE attr = 'dither' AND source = 'human')"
                      " ORDER BY md5(id::text || 'bands') LIMIT ?", (sample,)).fetchall()
    got = []
    for k, (i, p) in enumerate(rows):   # serial: see deal()
        try:
            got.append((i, dither.score(p)))
        except Exception:
            pass
        if k % 2000 == 0:
            print(f"  {k:,}/{len(rows):,} read", flush=True)
    pos = np.array([s for _, s in got if s > 0])
    q = np.quantile(pos, [0.25, 0.5, 0.75])
    band = lambda s: "zero" if s == 0 else f"q{int(np.searchsorted(q, s, side='right')) + 1}"
    by = {}
    for i, s in got:
        by.setdefault(band(s), []).append(i)
    names = ["zero", "q1", "q2", "q3", "q4"]
    print(f"{len(got):,} scored; positive quartile cuts {np.round(q, 4).tolist()}; "
          + ", ".join(f"{b} {len(by.get(b, [])):,}" for b in names))
    deck = {i: b for b in names for i in by.get(b, [])[:per]}
    Path(DECK2).write_text(json.dumps({"cells": {str(i): b for i, b in deck.items()},
                                       "pop": {b: len(by.get(b, [])) for b in names},
                                       "cuts": q.tolist()}))
    order = sorted(deck, key=lambda i: (i * 2654435761) % 1000003)
    with browse_label.WORKLIST.open("a") as f:
        f.write(f"# probes/dither_ncol.py bands: {len(order)} dither confirmation cards\n")
        f.writelines(f"{i}\tdither\n" for i in order)
    print(f"{len(order)} cards -> {browse_label.WORKLIST}; /label?q=attrs&focus=dither")


def _rescore(row):
    i, p, old = row
    try:
        new = dither.score(p)
    except Exception:
        return i, old, old       # measure already decided what a bad file scores
    return i, old, new


def rescore(top=32, page=20_000):
    """Re-measure `stats.dither` wherever the <=FEW rule can change it.

    `true_colors` counts RGBA on the clean image and `dither.of` counts RGB
    after a NEAREST shrink, and both of those can only remove colours, so
    every row at <=FEW true colours changes rule. Above that, a sample found
    6 of 8,000 rows at 6-256 colours that still read as <=4 (alpha-only
    differences), at true_colors up to 30. Hence `top`. Ordered by colour
    count so that the certain rows land first. Only rows whose score moved
    are written, and a rerun repeats the work but changes nothing it already wrote."""
    from pad.util import imap
    db = dbmod.connect()
    last, seen, moved = (0, 0), 0, 0
    while True:
        rows = db.execute(
            "SELECT i.id, COALESCE(i.clean_path, i.path), s.dither, i.true_colors"
            " FROM images i JOIN image_stats s ON s.image_id = i.id"
            " WHERE i.state = 'live' AND i.true_colors <= ? AND s.dither >= 0"
            " AND (i.true_colors, i.id) > (?, ?) ORDER BY i.true_colors, i.id LIMIT ?",
            (top, *last, page)).fetchall()
        if not rows:
            break
        last = (rows[-1][3], rows[-1][0])
        out = [(n, i) for i, o, n in imap(_rescore, [r[:3] for r in rows], chunksize=64)
               if abs(n - o) > 1e-9]
        for k in range(0, len(out), 500):
            db.executemany("UPDATE image_stats SET dither = ? WHERE image_id = ?", out[k:k + 500])
            db.commit()
        seen, moved = seen + len(rows), moved + len(out)
        print(f"  {seen:,} read, {moved:,} moved; at {last[0]} colours, id {last[1]}", flush=True)


if __name__ == "__main__":
    {"deal": deal, "tally": tally, "rescore": rescore, "bands": bands,
     "tally2": lambda: tally(DECK2)}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
