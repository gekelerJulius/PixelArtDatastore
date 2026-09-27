"""Is there a drawn outline? A pixel measurement against the learned head (TODO entry 104.2).

`outline` is a SigLIP2 logistic on ~180 answers (.7589 accuracy, § 14ey). An
outline is a pixel fact: the ring of foreground pixels that touch the
background is darker than what sits just inside it, and it is drawn in one or
two colours. Background is `groups._bg_mask` (transparent pixels, else the
modal colour); with no alpha, a modal colour that does not own most of the
border is no background at all, and the detector abstains.

Three numbers per image, all on the native grid `clean` restored:
  dark  - share of boundary pixels darker (luma, by > DARK) than the mean of
          their 4-neighbours inside the sprite
  top2  - share of boundary pixels in its two commonest colours
  ring  - boundary pixels over foreground pixels (a thin sprite is all ring)

Leak: 43% of "no outline" answers sit on retired rows against 28% of
"outlined", and `pad purge` took 20 of the 32 retired "outlined" files but 2 of
36 "no outline". Nothing here reads a column a retired row lacks, but the file
itself is missing by class, so both arms are scored on exactly the rows whose
file opens, and `--live` repeats it with no retired row in either class.

Run: taskset -c 8-19 env -u PYTHONPATH .venv/bin/python probes/outline_detector.py [--live]
"""
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, ".")
from pad import db as dbmod, facets, groups, suspects  # noqa: E402

DARK = 16           # luma levels; below this a JPEG ring is noise, not ink
BORDER_BG = 0.5     # no alpha: the modal colour must own this much of the border
MAX_SIDE = 1024     # NEAREST above it, as every measurement here
SEEDS = (0, 1, 2)


def measure(im):
    """(dark, top2, ring), or None where there is no background to stand on."""
    im = im.convert("RGBA")       # a P image's transparency index must not become a colour
    if max(im.size) > MAX_SIDE:
        f = MAX_SIDE / max(im.size)
        im = im.resize((max(1, int(im.width * f)), max(1, int(im.height * f))), Image.NEAREST)
    a = np.asarray(im)
    bg = groups._bg_mask(a)
    if (a[..., 3] == 0).mean() <= 0.02:
        edge = np.r_[bg[0], bg[-1], bg[:, 0], bg[:, -1]]
        if edge.mean() < BORDER_BG:
            return None
    fg = ~bg
    if not 0.01 < fg.mean() < 0.98:
        return None
    luma = a[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    P = np.pad(fg, 1, constant_values=False)
    L = np.pad(luma, 1)
    nb = [(P[:-2, 1:-1], L[:-2, 1:-1]), (P[2:, 1:-1], L[2:, 1:-1]),
          (P[1:-1, :-2], L[1:-1, :-2]), (P[1:-1, 2:], L[1:-1, 2:])]
    ring = fg & ~(nb[0][0] & nb[1][0] & nb[2][0] & nb[3][0])
    inner = fg & ~ring
    Pi, n, s = np.pad(inner, 1), np.zeros(fg.shape), np.zeros(fg.shape)
    for (_, l), m in zip(nb, (Pi[:-2, 1:-1], Pi[2:, 1:-1], Pi[1:-1, :-2], Pi[1:-1, 2:])):
        n += m
        s += np.where(m, l, 0)
    has = ring & (n > 0)
    if has.sum() < 8:
        return None
    dark = float((luma[has] < s[has] / n[has] - DARK).mean())
    from pad.features import _as_uint32
    _, c = np.unique(_as_uint32(a[ring]), return_counts=True)
    top2 = float(np.sort(c)[-2:].sum() / c.sum())
    return dark, top2, float(ring.sum() / fg.sum())


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    db = dbmod.connect()
    live = "--live" in sys.argv
    rows = db.execute(
        "SELECT f.image_id, f.value, i.state, coalesce(i.clean_path, i.path),"
        "       coalesce(m.group_id::text, 'i' || i.id)"
        "  FROM image_facts f JOIN images i ON i.id = f.image_id"
        "  LEFT JOIN (SELECT m.image_id, m.group_id FROM membership m JOIN groups g"
        "              ON g.id = m.group_id AND g.kind IN ('copy', 'variant')) m ON m.image_id = i.id"
        " WHERE f.attr = 'outline' AND f.source = 'human' AND f.value IN ('outlined', 'no outline')"
        ).fetchall()
    rows = [r for r in rows if r[3] and os.path.exists(r[3]) and (not live or r[2] == "live")]
    vec = suspects.vectors(db, [r[0] for r in rows])
    rows = [r for r in rows if r[0] in vec]
    t0 = time.time()
    M = []
    for r in rows:
        try:
            with Image.open(r[3]) as im:
                M.append(measure(im))
        except OSError:      # a file that will not decode abstains; anything else is a bug
            M.append(None)
    dt = (time.time() - t0) / len(rows)
    y = np.array([r[1] == "outlined" for r in rows], int)
    g = np.array([r[4] for r in rows])
    V = np.stack([vec[r[0]] for r in rows]).astype(np.float32)
    cov = np.array([m is not None for m in M])
    D = np.array([m if m else (np.nan,) * 3 for m in M])
    print(f"{len(rows)} answers with a file{' (live only)' if live else ''}: "
          f"{y.sum()} outlined, {(1 - y).sum()} no outline; {dt * 1000:.1f} ms/image")
    print(f"covered {cov.sum()}/{len(rows)} ({cov.mean():.0%}); outlined share covered "
          f"{y[cov].mean():.2f} vs abstained {y[~cov].mean():.2f}")
    for k, n in enumerate(("dark", "top2", "ring")):
        print(f"  {n:5s} AUC on covered {roc_auc_score(y[cov], D[cov, k]):.3f}"
              f"   median outlined {np.median(D[cov & (y == 1), k]):.3f}"
              f" / none {np.median(D[cov & (y == 0), k]):.3f}")

    def logit(X, tr, te, Cs):
        m = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                         {"logisticregression__C": Cs},
                         cv=StratifiedGroupKFold(4, shuffle=True, random_state=1))
        return m.fit(X[tr], y[tr], groups=g[tr]).predict_proba(X[te])[:, 1]

    def arms(idx, D, label):
        """The shipped head's protocol (`facets`, probes/multitask.py `base`),
        the detector, and both, on the same rows and the same folds."""
        P = {k: np.zeros((len(SEEDS), len(idx))) for k in ("head", "detector", "both")}
        for s, sd in enumerate(SEEDS):
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(idx, y[idx], g[idx]):
                tr, te = idx[tr], idx[te]
                at = np.searchsorted(idx, te)
                P["head"][s, at] = logit(V, tr, te, facets.CGRID)
                P["detector"][s, at] = logit(D, tr, te, [0.1, 1.0, 10.0])
                P["both"][s, at] = logit(np.hstack([V, D]), tr, te, facets.CGRID)
        yc, p = y[idx], {k: v.mean(0) for k, v in P.items()}
        acc = {k: np.mean([((q >= 0.5) == yc).mean() for q in v]) for k, v in P.items()}
        hit = {k: ((v >= 0.5) == yc).mean(0) for k, v in P.items()}   # per image, over seeds
        rng = np.random.default_rng(1)
        B = [np.r_[rng.choice(np.flatnonzero(yc == 1), int(yc.sum())),
                   rng.choice(np.flatnonzero(yc == 0), int((1 - yc).sum()))] for _ in range(2000)]
        print(f"{label} ({len(idx)} rows)")
        for k in ("head", "detector", "both"):
            line = f"  {k:8s} acc {acc[k]:.4f}  AUC {roc_auc_score(yc, p[k]):.4f}"
            if k != "head":
                da = [(hit[k][b] - hit["head"][b]).mean() for b in B]
                du = [roc_auc_score(yc[b], p[k][b]) - roc_auc_score(yc[b], p["head"][b]) for b in B]
                line += (f"   acc - head {acc[k] - acc['head']:+.4f} [{np.quantile(da, .025):+.4f}, {np.quantile(da, .975):+.4f}]"
                         f"   AUC - head {roc_auc_score(yc, p[k]) - roc_auc_score(yc, p['head']):+.4f}"
                         f" [{np.quantile(du, .025):+.4f}, {np.quantile(du, .975):+.4f}]")
            print(line)

    arms(np.flatnonzero(cov), D, "covered rows")
    # Abstaining is itself a measurement - no background to stand on is a
    # scene, and scenes are mostly "no outline" - so every row, with the flag
    # as a fourth number and the three filled with their covered medians.
    Df = np.where(np.isnan(D), np.nanmedian(D[cov], 0), D)
    arms(np.arange(len(rows)), np.hstack([Df, (~cov)[:, None]]), "every row, abstention as a feature")

if __name__ == "__main__":
    main()
