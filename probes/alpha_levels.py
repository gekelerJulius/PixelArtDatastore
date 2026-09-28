"""Is pixel art's transparency 1-bit, and does that separate it from non-pixel art?

For files with any alpha < 255, on the original file (no resample): the share
with any semi-transparent pixel (0 < a < 255), the semi share of visible
pixels, and the number of distinct alpha levels. Live vs the `medium`
(classifier said not pixel art) and `generated` rejects.

    env -u PYTHONPATH PYTHONPATH=. taskset -c 8-19 .venv/bin/python probes/alpha_levels.py [N]
    ... probes/alpha_levels.py labelled   # against the verdicts
    ... probes/alpha_levels.py near [N]   # TODO 88: near-binary on what training reads
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from pad.db import connect


def stats(path):
    try:
        im = Image.open(path)
        im.seek(0)
        a = np.asarray(im.convert("RGBA"))[..., 3]
    except Exception:
        return None
    vis = a > 0
    semi = vis & (a < 255)
    if not (a < 255).any() or not vis.any():
        return None
    # alpha levels excluding 0/255; "edge" = semi pixel touching a transparent one
    t = np.pad(~vis, 1)
    near0 = t[:-2, 1:-1] | t[2:, 1:-1] | t[1:-1, :-2] | t[1:-1, 2:]
    return (semi.any(), semi.sum() / vis.sum(), len(np.unique(a[semi])),
            (semi & near0).sum() / max(semi.sum(), 1))


def main(n=1500):
    db = connect()
    groups = {"live": "state='live'", "medium": "reason LIKE 'medium%'",
              "generated": "reason LIKE 'generated%'",
              "reject_suspect": "reason LIKE 'reject_suspect%'"}
    with ProcessPoolExecutor(12) as ex:
        for name, where in groups.items():
            paths = [r[0] for r in db.execute(
                f"SELECT path FROM images TABLESAMPLE SYSTEM (2) WHERE {where}"
                f" AND has_alpha AND format <> 'JPEG' LIMIT {n * 3}")]
            paths = [p for p in paths if os.path.exists(p)][:n]
            got = [s for s in ex.map(stats, paths, chunksize=16) if s]
            if not got:
                print(f"{name}: no files on disk"); continue
            any_semi, frac, levels, edge = map(np.array, zip(*got))
            s = any_semi
            print(f"{name:15s} n={len(got):5d} any-semi {s.mean():.3f}"
                  f"  >1% of visible semi {(frac > .01).mean():.3f}"
                  f"  >5% {(frac > .05).mean():.3f}"
                  f"  | among semi files: median levels {np.median(levels[s]) if s.any() else 0:.0f}"
                  f", median edge share {np.median(edge[s]) if s.any() else 0:.2f}")




def labelled():
    """Against the people's verdicts: `reject_suspect` (ok = keep) and
    `is_pixel_art` (ok = pixel art), on labelled files that carry alpha."""
    from sklearn.metrics import roc_auc_score
    db = connect()
    for model in ("reject_suspect", "is_pixel_art"):
        rows = db.execute("SELECT DISTINCT ON (i.id) i.path, v.ok FROM verdicts v"
                          " JOIN images i ON i.id = v.image_id WHERE v.model = ?"
                          " AND i.format <> 'JPEG' ORDER BY i.id, v.at DESC",
                          (model,)).fetchall()
        rows = [r for r in rows if os.path.exists(r["path"])]
        with ProcessPoolExecutor(12) as ex:
            got = list(ex.map(stats, [r["path"] for r in rows], chunksize=16))
        ok = np.array([r["ok"] for r, g in zip(rows, got) if g])
        g = [g for g in got if g]
        any_semi, frac, levels, edge = map(np.array, zip(*g))
        print(f"{model}: n={len(rows)} on disk, {len(g)} with transparency,"
              f" ok rate {ok.mean():.3f}")
        for name, x in (("any-semi", any_semi), ("semi frac", frac),
                        ("levels", levels), ("edge share", edge)):
            print(f"  {name:10s} AUC(not ok) {roc_auc_score(~ok, x):.3f}")
        for cut in (0, .01, .05):
            m = frac > cut
            print(f"  semi frac > {cut}: n={m.sum()} ok rate {ok[m].mean():.3f}"
                  f"  vs <= : {ok[~m].mean():.3f}")


def near(n=2000):
    """TODO 88: on live, never-lossy files with alpha, read at `clean_path` (what
    a `gen_set_*` export would copy): the share with a semi pixel that is under
    2% of the visible ones - a stray fringe, not a glow - and where it sits.
    `clean.restore` binarizes lossy alpha only, so these are the ones kept."""
    from pad import util
    db = connect()
    for name, where in (("live", "state='live'"), ("train", "tier='train'")):
        paths = [r[0] for r in db.execute(
            "SELECT clean_path FROM images TABLESAMPLE BERNOULLI (2)"
            f" WHERE {where} AND has_alpha AND NOT was_lossy"
            f" AND clean_path IS NOT NULL ORDER BY random() LIMIT {n}")]
        with ProcessPoolExecutor(12) as ex:
            got = list(ex.map(stats, paths, chunksize=16))
        # stats() is None for a file with no alpha < 255 at all: in the
        # denominator, it is binary by having no alpha to speak of
        rows = [g for g in got if g]
        semi = np.array([g[0] for g in rows], bool)
        frac = np.array([g[1] for g in rows])
        edge = np.array([g[3] for g in rows])
        k = len(paths)
        nb = semi & (frac < .02)
        print(f"{name}: n={k} files, {len(rows)} with any alpha < 255")
        for label, m in (("any semi", semi), ("near-binary (<2% semi)", nb),
                         ("near-binary, semi mostly on the edge", nb & (edge > .5))):
            lo, hi = util.ci(int(m.sum()), k)
            print(f"  {label:38s} {m.sum():5d} {m.sum() / k:.4f} [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    if sys.argv[1:2] == ["labelled"]:
        labelled()
    elif sys.argv[1:2] == ["near"]:
        near(*map(int, sys.argv[2:]))
    else:
        main(*map(int, sys.argv[1:]))
