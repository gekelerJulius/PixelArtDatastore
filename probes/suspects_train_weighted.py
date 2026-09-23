"""Pooled :train cards, weighted by the population each stands for.

Round r deals its cards uniformly over its own train tier [0, S_r] (today's
share), so the pooled density at s is sum_r n_r/S_r [s <= S_r]; weight 1/density
makes the mean a population mean over [0, S] instead of one tilted to the bottom."""
import json
import numpy as np
from scipy.stats import beta
from pad import db as dbmod

N = 663428
M = "/home/juli/Datasets/PixelArtDatastore/suspect_models/"
db = dbmod.connect()
rows = db.execute(
    "SELECT substr(json_extract(p.value,'$.stratum'),1,instr(json_extract(p.value,'$.stratum'),':')-1),"
    " json_extract(p.value,'$.of') - json_extract(p.value,'$.rank'), v.ok FROM image_probes p"
    " JOIN verdicts v ON v.image_id = p.image_id AND v.model = p.attr"
    " WHERE p.attr = 'reject_suspect' AND json_extract(p.value,'$.stratum') LIKE '%:train'"
    " AND json_extract(p.value,'$.rank') IS NOT NULL").fetchall()
rnd = np.array([r for r, _, _ in rows])
s = np.array([b for _, b, _ in rows], float) / N
bad = np.array([1 - o for _, _, o in rows], float)
# the tier a round dealt :train cards over is the *previous* model's tier
cap = {}
for r in set(rnd):
    k = int(r[1:])
    cap[r] = max(json.load(open(f"{M}v{k - 1}.json")).get("train", 0) / N, s[rnd == r].max())
    print(r, (rnd == r).sum(), "covers %.3f" % cap[r])
count = {r: (rnd == r).sum() for r in cap}
dens = np.array([sum(count[r] / cap[r] for r in cap if x <= cap[r]) for x in s])
w = 1 / dens
print("\n share   tier   cards bad  unweighted  weighted  n_eff  ub(weighted)")
for S in (0.70, 0.75, 0.78, 0.80, 0.82, 0.84, 0.86, 0.872):
    m = s <= S
    k, n = bad[m].sum(), m.sum()
    p = (w[m] * bad[m]).sum() / w[m].sum()
    neff = w[m].sum() ** 2 / (w[m] ** 2).sum()
    ub = beta.ppf(0.975, p * neff + 1, max(neff - p * neff, 1))
    print(f" {S:.3f} {S * N:8,.0f} {n:5d} {k:3.0f}   {k / n:.4f}    {p:.4f}  {neff:5.0f}  {ub:.4f}")
