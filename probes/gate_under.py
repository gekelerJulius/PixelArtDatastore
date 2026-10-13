"""What the owner scored the under-cut deck (`gate_deck.under`, § 14ie): per
source and band of v5's p, then each candidate cut as the bands above it
weighted by how many live rows v5's p puts in each (a 30k sample per source).

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/gate_under.py
"""
import numpy as np
from pad import db as dbmod, util, reject
db = dbmod.connect()
rows = db.execute(
    "SELECT pad_json(p.value)->>'stratum' s, (pad_json(p.value)->>'p')::float p, i.state, i.reason,"
    " (SELECT a.value FROM answers a WHERE a.image_id = p.image_id AND a.task = 'f:pref' ORDER BY a.id DESC LIMIT 1) v"
    " FROM image_facts p JOIN images i ON i.id = p.image_id"
    " WHERE p.attr = 'readgate:card' AND pad_json(p.value)->>'stratum' LIKE 'gate:under:%'").fetchall()
print(len(rows), "cards", sum(r["v"] is not None for r in rows), "answered")
from collections import Counter
print(Counter((r["state"], r["reason"]) for r in rows if r["v"] is not None).most_common(8))
print(Counter(r["v"] for r in rows).most_common())
import re
def line(k, rs):
    v = [0 if r["v"] == "notpix" else int(float(r["v"])) for r in rs if r["v"] is not None]
    n = len(v)
    if not n: return f"{k:38s} 0"
    b, m, g = sum(x <= 2 for x in v), sum(x == 3 for x in v), sum(x >= 4 for x in v)
    f = lambda c: "{:.2f} [{:.2f}, {:.2f}]".format(c / n, *util.ci(c, n))
    return f"{k:38s} n={n:3d}  1-2 {f(b)}  3 {m/n:.2f}  4-5 {f(g)}  notpix {sum(x==0 for x in v)/n:.2f} ones {sum(x==1 for x in v)/n:.2f}"
by = {}
for r in rows:
    _, _, src, band = r["s"].split(":")
    by.setdefault((src, band), []).append(r)
print("per band (the rows a cut at the band's low edge would newly retire, vs the next band up)")
for k in sorted(by): print(line(f"{k[0]} {k[1]}", by[k]))
print("pooled bands")
for band in sorted({k[1] for k in by}):
    print(line(band, [r for k in by if k[1] == band for r in by[k]]))
# population: v5's own p on ~N live rows per source (every k-th id), scaled to the
# source's live count. The stored reject_p is v4's on rows scored before
# 2026-09-29, and it put 3.48M pixilart rows over 0.55 (§ 14if).
N = 30_000
pop = {}
for src, cut in reject.CUT.items():
    live = db.execute("SELECT count(*) FROM images WHERE state='live' AND split_part(source, ':', 1) = ?", (src,)).fetchone()[0]
    ids = [r[0] for r in db.execute(
        "SELECT id FROM images WHERE state='live' AND split_part(source, ':', 1) = ? AND id % ? = 0",
        (src, max(1, live // N))).fetchall()]
    db.rollback()
    p = np.array(list(reject.score(db, ids).values()))
    old = np.array([r[0] for r in db.execute("SELECT reject_p FROM images WHERE id = ANY(?) AND reject_p IS NOT NULL", (ids,)).fetchall()])
    print(f"{src}: {live:,} live, {len(ids):,} sampled, {len(p):,} scored; over the cut by v5 {np.mean(p >= cut):.4f}, by the stored p {np.mean(old >= cut):.4f}", flush=True)
    for b in sorted(k[1] for k in by if k[0] == src):
        lo, hi = map(float, b.split("-"))
        pop[src, b] = live * ((p >= lo) & (p < hi)).sum() / len(ids)
        print(f"  {b}: v5 {((p >= lo) & (p < hi)).sum() / len(ids):.4f}  stored {((old >= lo) & (old < hi)).sum() / len(ids):.4f}")
    pop[src, "all"] = live
db.rollback()
rng = np.random.default_rng(0)
print("candidate cuts: rows newly retired (v5 p on a sample, scaled), and their make-up, band rates weighted by population [95% bootstrap]")
for src, cut in reject.CUT.items():
    print(f"{src} (now {cut}, {pop[src,'all']:,} live)")
    bands = sorted(k[1] for k in by if k[0] == src)
    for j, b0 in enumerate(bands):
        bs, c = bands[j:], float(b0.split('-')[0])
        w = np.array([pop[src, b] for b in bs], float)
        vs = [np.array([0 if r["v"] == "notpix" else int(float(r["v"])) for r in by[src, b] if r["v"] is not None]) for b in bs]
        if any(len(v) == 0 for v in vs): print(f"  cut {c}: a band has no answers"); continue
        est = lambda vs, f: sum(wi * f(v).mean() for wi, v in zip(w, vs)) / w.sum()
        out = []
        for name, f in (("1-2/notpix", lambda v: v <= 2), ("3", lambda v: v == 3), ("4-5", lambda v: v >= 4)):
            bt = [est([rng.choice(v, len(v)) for v in vs], f) for _ in range(2000)]
            out.append("{} {:.3f} [{:.3f}, {:.3f}]".format(name, est(vs, f), *np.percentile(bt, [2.5, 97.5])))
        g = est(vs, lambda v: v >= 4)
        print(f"  cut {c:.2f}: +{int(w.sum()):,} retired ({w.sum()/pop[src,'all']:.1%} of live), n={sum(map(len, vs))}  " + "  ".join(out) + f"  ~{int(g*w.sum()):,} 4-5s lost")
