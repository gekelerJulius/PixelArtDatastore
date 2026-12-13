"""Does the junk under alpha=0 move the reject gate? The kill-gate for fixing
`outliers.measure`'s edge and noise reads before the next reject refit.

`edge_density` and `noise` read the RGB under fully clear pixels, which the
other colour stats mask. On live rows with transparency, recompute both with
that RGB zeroed, put them in place of the stored ones and score the frozen v5
booster both ways: how far p moves, and how many rows it carries across their
source's cut (which is what a retirement is).

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/reject_alpha.py
"""
import numpy as np
from PIL import Image

from pad import db as dbmod, medium, outliers, reject, suspects, util

N = 1500


def both(path):
    """(as measured today, with the RGB under alpha=0 zeroed). Both fresh, so
    a stored stat that is merely stale does not read as the mask's effect."""
    with Image.open(path) as im:
        a = np.array(outliers.fit(im).convert("RGBA"))
    asis = outliers.measure(None, Image.fromarray(a, "RGBA"))
    a[a[..., 3] == 0, :3] = 0
    return asis, outliers.measure(None, Image.fromarray(a, "RGBA"))


def main():
    db = dbmod.connect()
    rows = db.execute(
        "SELECT i.id, i.source, COALESCE(i.clean_path, i.path) p FROM images i"
        " TABLESAMPLE SYSTEM (1) JOIN image_stats s ON s.image_id = i.id"
        " WHERE i.state = 'live' AND i.alpha_ratio > 0 AND i.reject_p IS NOT NULL"
        f" LIMIT {N}").fetchall()
    ids = [r["id"] for r in rows]
    vec = suspects.vectors(db, ids)
    rows = [r for r in rows if r["id"] in vec]
    ids = [r["id"] for r in rows]
    fz = reject.frozen()
    names, F, _, _ = reject.features(db, ids, fz["srcs"], fz["fmts"])
    cols = [names.index("edge_density"), names.index("noise")]
    G = F.copy()
    for k, r in enumerate(rows):
        m0, m1 = both(r["p"])
        F[k, cols] = m0["edge_density"], m0["noise"]
        G[k, cols] = m1["edge_density"], m1["noise"]
        if k % 250 == 0:
            print(f"  {k:,} measured", flush=True)
    V = np.stack([vec[i] for i in ids]).astype(np.float32)
    m = medium.load(fz["medium"])
    p_pix, kinds, notpix = medium.predict(m, V)
    h = np.load(reject.HEAD77)
    head77 = V @ h["coef"][0].astype(np.float32) + float(h["b"][0])
    Xp = medium._x({"text": np.asarray(m["text"], np.float32)}, V)
    rest = [p_pix, notpix, kinds, head77, fz["vec"].decision_function(V), fz["pref"].predict(Xp)]
    p0, p1 = (fz["gbm"].predict_proba(np.column_stack([X] + rest))[:, 1] for X in (F, G))
    cut = np.array([reject.CUT.get((r["source"] or "").split(":")[0], reject.DEFAULT) for r in rows])
    moved = (F[:, cols] != G[:, cols]).any(1)
    cross = (p0 >= cut) != (p1 >= cut)
    d = np.abs(p1 - p0)
    n = len(rows)
    print(f"{n} live transparent rows; inputs change on {moved.sum()} ({moved.mean():.3f})")
    print(f"|dp| median {np.median(d):.4f} p95 {np.percentile(d, 95):.4f} max {d.max():.4f}")
    print(f"cross their source's cut: {cross.sum()} {util.ci(int(cross.sum()), n)}"
          f" ({(cross & (p1 < cut)).sum()} would be kept, {(cross & (p1 >= cut)).sum()} retired)")


if __name__ == "__main__":
    main()
