"""Where does palette live in `emb_image`, and does content need it?

The sharper half of § 14ec. Medium needed a fitted head to name its axes;
colour needs no labels at all, because `variants.py` already proved which live
images are exact recolours of each other: `groups.kind='variant'` is palette
bijection equality, so *everything* that differs inside such a family is
colour, by the definition rather than by a proxy. The within-family residual
`V - mean(V over family)` is therefore a pure colour difference, and its top
singular directions are the colour subspace.

It also gives a signed prediction, which § 14ec did not have. `--set variants`
scores exactly those families, so removing colour should **raise** cat@1 - the
distractors that beat a sibling are other sprites with the same palette. A null
here is a real null; a rise is the axes doing what they claim.

Fit and evaluation use disjoint families (odd/even in the fixed md5 order),
or the subspace would be fitted on the very residuals it is scored on.

    taskset -c 8-19 env PAD_DEVICE=cpu PYTHONPATH=$PWD .venv/bin/python \
        probes/colour_axes.py 20000
"""
import json
import sys

import numpy as np

from pad import bench, db as dbmod, medium, suspects

RANKS = (1, 2, 4, 8, 16, 32, 64)


def families(d, n):
    """Whole recolour families, in the fixed shuffled order, split fit/eval."""
    rows = d.execute(
        "SELECT i.id, m.group_id g FROM membership m"
        " JOIN images i ON i.id = m.image_id JOIN groups g ON g.id = m.group_id"
        " WHERE i.state='live' AND i.clean_path IS NOT NULL AND g.kind='variant'"
        " AND m.group_id IN (SELECT m2.group_id FROM membership m2"
        "  JOIN images i2 ON i2.id=m2.image_id WHERE i2.state='live'"
        "  AND i2.clean_path IS NOT NULL"
        "  GROUP BY m2.group_id HAVING count(*) BETWEEN 2 AND 8)"
        " ORDER BY md5(m.group_id::text), i.id").fetchall()
    out, seen, k = [[], []], None, -1
    for r in rows:
        if r["g"] != seen:
            seen, k = r["g"], k + 1
            if min(len(out[0]), len(out[1])) >= n:
                break
        out[k % 2].append((r["id"], str(r["g"])))
    return out


def load(d, pairs):
    vec = suspects.vectors(d, [i for i, _ in pairs])
    pairs = [(i, g) for i, g in pairs if i in vec]
    fam = np.array([g for _, g in pairs])
    # a family truncated by a missing vector leaves a singleton nothing can win
    _, inv, cnt = np.unique(fam, return_inverse=True, return_counts=True)
    ok = cnt[inv] >= 2
    V = np.stack([vec[i] for i, _ in pairs]).astype(np.float32)[ok]
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    return V, fam[ok]


def colour_axes(V, fam):
    """Right singular vectors of the within-recolour-family residual."""
    u, inv = np.unique(fam, return_inverse=True)
    mean = np.zeros((len(u), V.shape[1]), np.float32)
    np.add.at(mean, inv, V)
    cnt = np.bincount(inv)[:, None]
    R = V - (mean / cnt)[inv]
    _, s, Vt = np.linalg.svd(R, full_matrices=False)
    print("  residual singular values: " + " ".join(f"{x:.1f}" for x in s[:8]))
    print(f"  top-{max(RANKS)} hold {(s[:max(RANKS)]**2).sum() / (s**2).sum():.3f}"
          " of the recolour residual energy")
    return Vt


def drop(V, B):
    out = V - (V @ B.T) @ B
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def keep(V, B):
    """The complement of `drop`: what is left when only B's span survives."""
    out = (V @ B.T) @ B
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def paired(a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = b - a
    boot = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def main(n=20_000):
    d = dbmod.connect()
    fit_p, ev_p = families(d, n)
    Vf, ff = load(d, fit_p)
    Ve, fe = load(d, ev_p)
    print(f"  fit {len(Vf):,} images / {len(set(ff)):,} families;"
          f" eval {len(Ve):,} / {len(set(fe)):,} (disjoint)")
    B = colour_axes(Vf, ff)

    top1, ap = bench.retrieval_hits(Ve, fe)
    print(f"\n  recolour retrieval, eval half (chance is ~0)")
    print(f"    stored vectors      cat@1 {top1.mean():.4f}   mAP {ap.mean():.4f}")
    for r in RANKS:
        e = ((Ve @ B[:r].T) ** 2).sum(1).mean()
        t2, a2 = bench.retrieval_hits(drop(Ve, B[:r]), fe)
        dt, lo, hi = paired(top1, t2)
        da, alo, ahi = paired(ap, a2)
        print(f"    minus {r:2d} axes ({e:.4f}) cat@1 {t2.mean():.4f} "
              f"({dt:+.4f} [{lo:+.4f},{hi:+.4f}])   mAP {a2.mean():.4f} "
              f"({da:+.4f} [{alo:+.4f},{ahi:+.4f}])")

    # control: 52% of the energy leaves with 64 axes, so "removing directions
    # helps" has to be ruled out before "removing *colour* helps" is a claim.
    rng = np.random.default_rng(0)
    Q = np.linalg.qr(rng.standard_normal((Ve.shape[1], max(RANKS))))[0].T.astype(np.float32)
    print("\n  control: the same ranks, random orthonormal directions")
    for r in RANKS:
        t2, a2 = bench.retrieval_hits(drop(Ve, Q[:r]), fe)
        dt, lo, hi = paired(top1, t2)
        print(f"    minus {r:2d} axes        cat@1 {t2.mean():.4f} ({dt:+.4f} [{lo:+.4f},{hi:+.4f}])"
              f"   mAP {a2.mean():.4f}")

    # the other side: medium is not colour, so its head should mostly survive
    m = json.loads((medium.MODELS / "v2.json").read_text())
    T = np.array(m["text"], np.float32)
    coef, scale = np.array(m["coef"], np.float32), np.array(m["scale"], np.float32)
    P = len(m["prompts"])
    W = coef[:, :P] / scale[:P] @ T + coef[:, P:] / scale[P:]
    const = np.array(m["b"], np.float32) - (
        coef * (np.array(m["mean"], np.float32) / scale)).sum(1)
    lab = {i: k for i, k in d.execute(
        "SELECT id, human_medium FROM images WHERE human_medium IS NOT NULL"
        " AND human_medium NOT IN ('unclear', 'pixel art')")}
    vec = suspects.vectors(d, list(lab))
    ids = [i for i in lab if i in vec and lab[i] in m["kinds"]]
    H = np.stack([vec[i] for i in ids]).astype(np.float32)
    H /= np.linalg.norm(H, axis=1, keepdims=True)
    y = np.array([m["kinds"].index(lab[i]) for i in ids])
    acc = lambda X: float(((X @ W.T + const).argmax(1) == y).mean())
    print(f"\n  kind head on {len(ids)} human_medium labels (chance 0.143)")
    print(f"    stored vectors      {acc(H):.3f}")
    for r in RANKS:
        print(f"    minus {r:2d} axes        {acc(drop(H, B[:r])):.3f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20_000)
