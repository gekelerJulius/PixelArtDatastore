"""Entry 148: aa and dither read the RGB under transparent pixels. Which fix?

Each file is scored from one decode five ways: as stored (`convert("RGB")`,
the junk under alpha=0 read as colour), masked (a window touching a non-opaque
pixel is not a hit), masked per opaque window, `features.on_black` (what
shipped) and on grey. The masked scorers live here and not in pad/ because
they lost.

    python -m probes.aa_dither_alpha [N]       # the kill-gate: > 1% of N
                                               # transparent rows move > 0.01
    python -m probes.aa_dither_alpha yardstick # aa AUC on the owner's edges
                                               # answers, paired bootstrap

2026-10-17, n=2,000 transparent live rows, rows moved > 0.01 / aa AUC diff on
293 anti-aliased-vs-hard answers (stored 0.8076):
  masked      aa 9.5%   -0.0564 [-0.1023, -0.0182]   dither 0.20%
  per-opaque  aa 36.9%  -0.0615 [-0.1093, -0.0232]   dither 7.2%
  on black    aa 2.85%  +0.0088 [-0.0015, +0.0297]   dither 0.05%
  on grey 128 aa 4.7%   +0.0102 [-0.0013, +0.0318]   dither 0.25%
"""
import sys

import numpy as np
from PIL import Image

from pad import aa, db as dbmod, dither
from pad.features import on_black, small
from pad.util import ci, tmap

N = int(sys.argv[1]) if sys.argv[1:2] and sys.argv[1].isdigit() else 2000
MOVE, GATE = 0.01, 0.01
VARIANTS = ("masked", "per-opaque", "on black", "on grey")
W = 1 + len(VARIANTS)    # columns per scorer: stored recompute, *VARIANTS


def aa_masked(a, ok, per_opaque=False):
    """aa.of with every triple touching a non-opaque pixel left out."""
    if min(a.shape[:2]) < 3:
        return 0.0
    out = 0.0
    for x, o in ((a, ok), (a.transpose(1, 0, 2), ok.T)):
        if x.shape[1] < 3:
            continue
        l, c, r = x[:, :-2], x[:, 1:-1], x[:, 2:]
        v = o[:, :-2] & o[:, 1:-1] & o[:, 2:]
        d = (r - l).astype(np.float32)
        n = (d * d).sum(-1)
        t = np.where(n > 0, ((c - l) * d).sum(-1) / np.maximum(n, 1e-6), 0.0)
        off = np.abs(c - (l + t[..., None] * d)).sum(-1)
        hit = (t > aa.LO) & (t < aa.HI) & (n > aa.STEP) & (off < aa.OFF) & v
        out = max(out, float(hit.sum() / max(1, v.sum() if per_opaque else v.size)))
    return out


def dither_masked(a, ok, per_opaque=False):
    """dither.of with every window touching a non-opaque pixel left out, and
    the FEW colour count over opaque pixels only."""
    if min(a.shape[:2]) < 2 or not ok.any():
        return 0.0
    tl, tr, bl, br = a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]
    v = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
    m = (tl == br).all(-1) & (tr == bl).all(-1) & (tl != tr).any(-1) & v

    def frac(hit, valid):
        return float(hit.sum() / max(1, valid.sum() if per_opaque else valid.size))
    if Image.fromarray(a[ok][None].astype(np.uint8)).getcolors(dither.FEW) is None:
        return frac(m & (np.abs(tl - tr).sum(-1) <= dither.NEAR), v)
    if min(m.shape) < 2:
        return 0.0
    return frac(m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:],
                v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:])


def scores(args):
    id_, path, saa, sdi = args
    try:
        with Image.open(path) as im:
            black = on_black(im)
            rgba = im.convert("RGBA")
    except Exception:
        return None
    grey = Image.alpha_composite(Image.new("RGBA", rgba.size, (128, 128, 128, 255)), rgba)
    out = [id_, saa, sdi]
    for fn, masked, cap in ((aa.of, aa_masked, aa.MAX_SIDE),
                            (dither.of, dither_masked, dither.MAX_SIDE)):
        a = small(rgba, cap)
        rgb, ok = a[..., :3], a[..., 3] == 255
        out += [fn(small(rgba.convert("RGB"), cap)), masked(rgb, ok), masked(rgb, ok, True),
                fn(small(black, cap)), fn(small(grey.convert("RGB"), cap))]
    return out


def gate():
    db = dbmod.connect()
    rows = db.execute(
        "SELECT i.id, COALESCE(i.clean_path, i.path) p, s.aa, s.dither"
        " FROM images i TABLESAMPLE SYSTEM (0.5) JOIN image_stats s ON s.image_id = i.id"
        " WHERE i.state = 'live' AND i.alpha_ratio > 0 AND s.aa >= 0 AND s.dither >= 0"
        " ORDER BY random() LIMIT ?", (N,)).fetchall()
    r = np.array([x for x in tmap(scores, [tuple(x) for x in rows], workers=8) if x], float)
    print(f"n={len(r)} transparent live rows")
    for name, stored, old in (("aa", 1, 3), ("dither", 2, 3 + W)):
        # the recompute must equal what is stored, or this is not the stage's number
        print(f"  {name}: recompute == stored on {np.isclose(r[:, stored], r[:, old]).mean():.4f}")
    for name, old in (("aa", 3), ("dither", 3 + W)):
        for label, c in zip(VARIANTS, range(old + 1, old + W)):
            d = np.abs(r[:, c] - r[:, old])
            k = int((d > MOVE).sum())
            lo, hi = ci(k, len(r))
            print(f"  {name:6s} {label:10s} moved>{MOVE}: {k}/{len(r)} = {k / len(r):.4f}"
                  f" [{lo:.4f}, {hi:.4f}]  p99 |d| {np.quantile(d, .99):.4f}"
                  f"  -> {'BOOK' if k / len(r) > GATE else 'kill'}")


def yardstick():
    """The deck was score-ordered (§ 14ap), so neither AUC is a corpus AUC;
    their paired difference on the same rows is what the entry asks."""
    from sklearn.metrics import roc_auc_score
    db = dbmod.connect()
    rows = db.execute(
        "SELECT f.value, COALESCE(i.clean_path, i.path) p, i.alpha_ratio > 0 t"
        " FROM image_facts f JOIN images i ON i.id = f.image_id"
        " WHERE f.attr = 'edges' AND f.source = 'human' AND f.value != 'unclear'").fetchall()
    got = []
    for r in rows:
        x = scores((0, r["p"], 0, 0))
        if x:
            got.append((r["value"], r["t"], *x[3:3 + W]))
    v = np.array([g[0] for g in got])
    t = np.array([g[1] for g in got])
    s = np.array([g[2:] for g in got], float)
    rng = np.random.default_rng(0)
    for neg in (("hard pixels",), ("hard pixels", "soft shading only")):
        keep = (v == "anti-aliased") | np.isin(v, neg)
        y, S = v[keep] == "anti-aliased", s[keep]
        print(f"anti-aliased vs {' + '.join(neg)}: n={keep.sum()} ({y.sum()} pos,"
              f" {t[keep].sum()} transparent)")
        base = roc_auc_score(y, S[:, 0])
        for label, c in zip(VARIANTS, range(1, W)):
            d = []
            for _ in range(2000):
                i = rng.integers(0, len(y), len(y))
                if y[i].all() or not y[i].any():
                    continue
                d.append(roc_auc_score(y[i], S[i, c]) - roc_auc_score(y[i], S[i, 0]))
            lo, hi = np.quantile(d, [.025, .975])
            print(f"  stored {base:.4f}  {label:10s} {roc_auc_score(y, S[:, c]):.4f}"
                  f"  diff {roc_auc_score(y, S[:, c]) - base:+.4f} [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    yardstick() if sys.argv[1:] == ["yardstick"] else gate()
