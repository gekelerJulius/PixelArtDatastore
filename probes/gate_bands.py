"""Read the arrival gate's band deck (`gate_deck.py --bands`): where can it cut.

Per band: answered, bad share (`:notpix` counts as bad), entry 43's one-sided
Clopper-Pearson 95% bound. Cumulative from the top: § 14en's stratified normal
approximation, each band weighted by its share of the scored arrivals (look
one's are 5% slices by construction; look two's, dealt by p range, store it),
and arrival good lost as `share x (1 - prec) / (1 - base)`, with the base rate
from the uniform deck (§ 14es, 0.440). `python probes/gate_bands.py
certify:arrivals:band2` reads look two.

The pref>=4 loss is read from the out-of-fold `combined + MR` score in
`gate_combined.npz` at each band's lower `p` edge: the band cards carry no
pref answer, and the frozen model is in-sample on every pref answer it was fit
with, so re-scoring them would flatter it. The p edges come from each fact's
stored `p` - the first freeze's - never a re-score, so a refit cannot move them.
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from pad import db as dbmod  # noqa: E402
from probes.gate_combined import V2  # noqa: E402
from probes.gate_deck import BAND_ATTR, LOOK3, SPRITERS  # noqa: E402
from probes.reject_head77 import _lb  # noqa: E402

BASE = 0.440


def answers(db, attr):
    """{id: (stratum, p, share, bad)} from the latest reject-deck verdict per card."""
    out = {}
    for i, v, bad in db.execute(
            "SELECT DISTINCT ON (f.image_id) f.image_id, f.value,"
            "  v.model LIKE '%:notpix' OR NOT v.ok"
            " FROM image_facts f JOIN verdicts v ON v.image_id = f.image_id"
            "  AND v.model LIKE 'reject_suspect%'"
            " WHERE f.attr = ? ORDER BY f.image_id, v.at DESC", (attr,)):
        v = json.loads(v)
        s = v["stratum"].rsplit(":", 1)[1]
        share = v.get("share", (int(s.split("-")[1]) - int(s.split("-")[0])) / 100)
        out[i] = (s, v["p"], share, bool(bad))
    return out


def main(attr=BAND_ATTR):
    db = dbmod.connect()
    a = answers(db, attr)
    bands = sorted({s for s, *_ in a.values()}, key=lambda s: int(s.split("-")[0]))
    # look three was dealt from v2, so its edges are v2's p and its loss v2's oof
    z = np.load(V2[1] if attr in (LOOK3[1], SPRITERS[1]) else "probes/gate_combined.npz")
    oof, good = z["combined5"], z["good"] & ~z["mr"]
    print(f"{len(a)} answered cards; goods at pref>=4 n={int(good.sum())}\n")
    print(f"{'band':>6s} {'n':>4s} {'bad':>9s} {'lb95':>6s} {'p edge':>7s} |"
          f" {'p>=':>4s} {'prec':>6s} {'lb95':>6s} {'arrivals':>8s} {'bad caught':>10s} {'keeps lost':>10s}"
          f" {'pref>=4 lost':>12s}")
    ws, ps, vs = [], [], []
    for s in bands:
        c = [(p, w, b) for st, p, w, b in a.values() if st == s]
        n, k = len(c), sum(b for *_, b in c)
        edge = min(p for p, *_ in c)
        ws.append(c[0][1])
        ps.append(k / n)
        vs.append(k / n * (1 - k / n) / n)
        w = np.array(ws)
        share = float(w.sum())
        prec = float(w @ ps / share)
        lb = prec - 1.645 * np.sqrt(w ** 2 @ vs) / share
        kept = share * (1 - prec) / (1 - BASE)
        pl = (oof[good] >= edge).mean()
        print(f"{s:>6s} {n:4d} {k:3d}={k / n:.3f} {_lb(k, n):6.3f} {edge:7.3f} |"
              f" {edge:4.2f} {prec:6.3f} {lb:6.3f} {share:8.0%} {share * prec / BASE:10.1%} {kept:10.1%}"
              f" {pl:12.1%}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else BAND_ATTR)
