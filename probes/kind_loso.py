"""Do the file scalars name the kind on a source the head never saw? (TODO entry 104.4)

`medium_loso.py`'s twin for the kind head (`medium._kind_head` over
`medium._x`), with the scalars a kind should show on any site: transparency,
`sheet`, native size and aspect beside § 14fa's palette and grid columns. Tile
periodicity waits on entry 57. Each source with >= MIN_ROWS kind answers in
>= 2 kinds is held out in turn; the score is accuracy and balanced accuracy on
its rows, and the difference is paired over its images with a bootstrap 95%
interval. Complete-case, and `--live` as § 14fa's control: a retired row keeps
whatever columns it had when it left.

Run (and again with --live): taskset -c 8-19 env -u PYTHONPATH OMP_NUM_THREADS=12 .venv/bin/python probes/kind_loso.py
"""
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "probes")
from pad import db as dbmod, embed, medium, suspects  # noqa: E402
import medium_loso  # noqa: E402

MIN_ROWS = 30
medium_loso.AX["sheet"] = "i.sheet"     # 0 rows were pending `split` on 2026-10-04


def boot(k, a, b, n=2000):
    """Balanced accuracy a minus b, resampled within each true kind."""
    from sklearn.metrics import balanced_accuracy_score
    rng = np.random.default_rng(1)
    by = [np.flatnonzero(k == c) for c in set(k)]
    d = []
    for _ in range(n):
        r = np.concatenate([rng.choice(g, len(g)) for g in by])
        d.append(balanced_accuracy_score(k[r], a[r]) - balanced_accuracy_score(k[r], b[r]))
    return np.quantile(d, [.025, .975])


def main():
    from sklearn.metrics import balanced_accuracy_score
    db = dbmod.connect()
    lab = medium.labels(db, pref=False)
    vec = suspects.vectors(db, list(lab))
    ids = [i for i in sorted(lab) if i in vec]
    kind = np.array([lab[i][1] or "" for i in ids])
    counts = Counter(str(k) for k in kind if k not in ("", medium.TRUE, medium.PIXEL, medium.NOTPIX, "unclear"))
    rows = np.isin(kind, [k for k, n in counts.items() if n >= medium.MIN_KIND])
    ids, kind = [i for i, r in zip(ids, rows) if r], kind[rows]
    V = np.stack([vec[i] for i in ids]).astype(np.float32)
    X0 = medium._x({"text": embed.query_text(medium.prompts())}, V)
    S, names = medium_loso.scalars(db, ids)
    keep = ~np.isnan(S).any(1)
    if "--live" in sys.argv:
        st = dict(db.execute("SELECT id, state FROM images WHERE id = ANY(?)", (ids,)))
        keep &= np.array([st.get(i) == "live" for i in ids])
    print(f"{int((~keep).sum()):,} rows dropped (a scalar missing{', or retired' if '--live' in sys.argv else ''})")
    miss = np.isnan(S).mean(0)
    print("missing share per scalar:", ", ".join(f"{n} {m:.3f}" for n, m in zip(names, miss) if m > 0))
    ids = [i for i, k in zip(ids, keep) if k]
    X0, S, kind = X0[keep], S[keep], kind[keep]
    X1 = np.hstack([X0, S])
    src = dict(db.execute("SELECT id, source FROM images WHERE id = ANY(?)", (ids,)))
    s = np.array([src.get(i, "") for i in ids])
    print(f"{len(ids):,} kind answers, kinds {dict(Counter(kind).most_common())}, "
          f"{X0.shape[1]} features + {len(names)} scalars", flush=True)
    print(f"\n{'held out':28s} {'n':>5s} {'kinds':>5s}  {'acc w/o':>7s} {'acc w':>7s}  "
          f"{'bal w/o':>7s} {'bal w':>7s}  bal diff [95%]")
    out = []
    for name in sorted(set(s)):
        te = s == name
        if te.sum() < MIN_ROWS or len(set(kind[te])) < 2 or te.all():
            continue
        tr = ~te
        p0 = medium._kind_head().fit(X0[tr], kind[tr]).predict(X0[te])
        p1 = medium._kind_head().fit(X1[tr], kind[tr]).predict(X1[te])
        k = kind[te]
        b0, b1 = balanced_accuracy_score(k, p0), balanced_accuracy_score(k, p1)
        lo, hi = boot(k, p1, p0)
        out.append((name, int(te.sum()), b0, b1, lo, hi, (p0 == k), (p1 == k)))
        print(f"{name:28s} {int(te.sum()):5d} {len(set(k)):5d}  {(p0 == k).mean():7.4f} {(p1 == k).mean():7.4f}  "
              f"{b0:7.4f} {b1:7.4f}  {b1 - b0:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
    # pooled over every held-out row: accuracy with minus without, paired per image
    c0 = np.concatenate([r[6] for r in out]).astype(float)
    c1 = np.concatenate([r[7] for r in out]).astype(float)
    rng = np.random.default_rng(1)
    d = [(c1[r] - c0[r]).mean() for r in (rng.integers(0, len(c0), len(c0)) for _ in range(2000))]
    print(f"\npooled held-out accuracy {c0.mean():.4f} -> {c1.mean():.4f}, "
          f"{c1.mean() - c0.mean():+.4f} [{np.quantile(d, .025):+.4f}, {np.quantile(d, .975):+.4f}] on {len(c0):,} rows")
    print("worst three without:", ", ".join(f"{n} {b0:.4f}->{b1:.4f}" for n, _, b0, b1, *_ in sorted(out, key=lambda r: r[2])[:3]))
    print("sources whose interval is below zero:", [r[0] for r in out if r[5] < 0] or "none")
    print("sources whose interval is above zero:", [r[0] for r in out if r[4] > 0] or "none")


if __name__ == "__main__":
    main()
