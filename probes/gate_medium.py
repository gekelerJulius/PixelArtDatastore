"""Do the medium gate and the reject gate v4 make the same call, and does medium
throw away images the owner scores 4-5 (TODO entry 96, 2026-09-23)?

medium retires on P(pixel art) < medium.RETIRE (0.5), once, by hand
(`retire_gate`); v4 retires spriters and pixilart arrivals over reject.CUT on
every chunk, and reads medium's heads among its features, so some agreement is
by construction. Three reads:

  A  a uniform sample of arrivals since SINCE, any state, re-scored by
     v4: the 2x2 of the two calls per source.
  B  every scored image (gate_five.scores): per score 1-5, the share under
     medium's cut, and the share medium actually retired.
  C  a uniform sample of medium's retirements re-scored by v4: how many sit
     where v4 keeps, and where the scored 4-5s sit on v4's p.
"""
import sys

import numpy as np

sys.path.insert(0, ".")
from pad import db as dbmod, medium, reject  # noqa: E402
from probes.gate_five import scores  # noqa: E402

N = 20_000
SEED = "gm1"
# the window v4 was first armed on
SINCE = "2026-09-09"


def pix(db, ids):
    return dict(db.execute("SELECT image_id, conf FROM image_facts WHERE attr = ?"
                           " AND image_id = ANY(?)", (medium.PIX, ids)))


def main():
    db = dbmod.connect()
    fz = reject.frozen()

    print("== A: arrivals since", SINCE, "(any state), medium p<0.5 x v4 over its cut")
    rows = db.execute(
        "SELECT i.id, split_part(i.source, ':', 1) FROM images i JOIN image_facts p"
        " ON p.image_id = i.id AND p.attr = ? WHERE i.added_at >= ?"
        " ORDER BY md5(i.id::text || ?) LIMIT ?", (medium.PIX, SINCE, SEED, N)).fetchall()
    src = dict(rows)
    p4 = reject.score(db, list(src), fz)
    pp = pix(db, list(p4))
    for s in ("spriters", "pixilart", "other"):
        ids = [i for i in p4 if (src[i] if src[i] in ("spriters", "pixilart") else "other") == s]
        cut = reject.CUT.get(s, reject.DEFAULT)
        m = np.array([pp[i] < medium.RETIRE for i in ids])
        v = np.array([p4[i] >= cut for i in ids])
        n = len(ids)
        print(f"{s:9s} n={n:5d} (v4 cut {cut}):"
              f" both {(m & v).mean():.1%}  medium only {(m & ~v).mean():.1%}"
              f"  v4 only {(~m & v).mean():.1%}  neither {(~m & ~v).mean():.1%}"
              f" | v4 retires {(v & m).sum() / max(m.sum(), 1):.1%} of medium's,"
              f" medium {(v & m).sum() / max(v.sum(), 1):.1%} of v4's")

    print("\n== B: scored images, share under medium's cut / retired by medium")
    sc, _ = scores(db)
    ids = [i for i, s in sc.items() if s >= 1]
    pp = pix(db, ids)
    st = dict(db.execute("SELECT id, reason LIKE 'medium:%' FROM images WHERE id = ANY(?)",
                         (ids,)))
    for k in range(1, 6):
        g = [i for i in ids if sc[i] == k and i in pp]
        lo = [i for i in g if pp[i] < medium.RETIRE]
        print(f"score {k}: n={len(g):5d}  p_pix<0.5 {len(lo) / max(len(g), 1):6.1%} ({len(lo)})"
              f"  retired by medium {sum(bool(st.get(i)) for i in g)}")

    print("\n== C: medium's retirements re-scored by v4")
    mids = [i for i, in db.execute(
        "SELECT id FROM images WHERE state <> 'live' AND reason LIKE 'medium:%'"
        " ORDER BY md5(id::text || ?) LIMIT ?", (SEED, N))]
    pm = reject.score(db, mids, fz)
    q = np.array(list(pm.values()))
    z = np.load("probes/gate_five.npz")
    good = (z["s"] >= 4) & ~z["mr"]
    g45 = z["binary"][good]
    for t in (0.05, 0.1, 0.2, 0.5):
        print(f"  v4 p < {t:4.2f}: {(q < t).mean():6.1%} of medium's retirements,"
              f" {(g45 < t).mean():6.1%} of the scored 4-5s (out of fold)")
    print(f"  n={len(q)}, median v4 p {np.median(q):.3f}; scored 4-5s median {np.median(g45):.3f}")
    return pm


if __name__ == "__main__":
    main()
