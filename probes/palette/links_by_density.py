# skill = 1 - disagreement / disagreement of an independent draw at the same link shares (0 = no better than chance placement).
# Test 1 of the plan-resolution question (docs .../8-any-vs-raster/12-model-state-and-options.md): does stage A's link
# error pile up in the detail-dense windows? Per window of a links_<step>.npz dump (drawn, real, valid), score the real
# links' detail density (regions per inside pixel, 1-px-region share) and stage A's error against them (link
# disagreement, regions drawn/real, share bias), then bin by density quintile. CPU only, numpy+scipy.
#   CUDA_VISIBLE_DEVICES= taskset -c 8-19 .venv/bin/python probes/palette/links_by_density.py scratchpad/links2v/links_16278.npz
import sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

G, OFFS = 64, [(0, 1), (1, 0), (1, 1), (1, -1)]


def comps(l, ins):
    idx = np.arange(G * G).reshape(G, G)
    a, b = [], []
    for ch, (dy, dx) in enumerate(OFFS):
        ys, xs = np.nonzero(l[..., ch])
        a.append(idx[ys, xs]); b.append(idx[ys + dy, xs + dx])
    a, b = np.concatenate(a), np.concatenate(b)
    _, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (G * G, G * G)), directed=False)
    return np.bincount(lab[ins.ravel()])[np.unique(lab[ins.ravel()])]


z = np.load(sys.argv[1])
rows = []
for d, r, v in zip(z["drawn"], z["real"], z["valid"]):
    ins = v[..., 0].copy(); ins[:, 1:] |= v[:, :-1, 0]; ins[:-1] |= v[1:, :, 1]; ins[1:] |= v[:-1, :, 1]
    n = ins.sum()
    sr, sd = comps(r & v, ins), comps(d & v, ins)
    pr, pd = r[v].mean(), d[v].mean()
    rows.append(dict(n=n, dd=len(sd) / n, skill=1 - (d != r)[v].mean() / (pr * (1 - pd) + pd * (1 - pr)), dens=len(sr) / n, tiny=(sr == 1).sum() / n, dis=(d != r)[v].mean(),
                     share_bias=d[v].mean() - r[v].mean(), reg_ratio=len(sd) / len(sr),
                     dis_kind=[(d != r)[..., k][v[..., k]].mean() for k in range(4)]))
R = {k: np.array([x[k] for x in rows]) for k in rows[0]}
print(f"{sys.argv[1]}: {len(rows)} windows, inside px median {np.median(R['n']):.0f}")
print(f"corr(real density, drawn density) {np.corrcoef(R['dens'], R['dd'])[0, 1]:+.3f}  (1 = A tracks each window's detail)")
print(f"corr(density, disagreement) {np.corrcoef(R['dens'], R['dis'])[0, 1]:+.3f}   corr(inside px, disagreement) "
      f"{np.corrcoef(R['n'], R['dis'])[0, 1]:+.3f}   corr(density, regions drawn/real) {np.corrcoef(R['dens'], R['reg_ratio'])[0, 1]:+.3f}")
q = np.quantile(R["dens"], [0.2, 0.4, 0.6, 0.8])
b = np.digitize(R["dens"], q)
print("quintile  dens(regions/px)  tiny-region share  disagreement  skill   drawn dens  share bias  regions drawn/real  right/down/dr/dl disagreement")
for i in range(5):
    m = b == i
    print(f"{i + 1}         {R['dens'][m].mean():.4f}           {R['tiny'][m].mean():.4f}            {R['dis'][m].mean():.4f}   {R['skill'][m].mean():+.3f}  {R['dd'][m].mean():.4f}"
          f"        {R['share_bias'][m].mean():+.4f}      {R['reg_ratio'][m].mean():.3f}              "
          + "/".join(f"{np.mean([x['dis_kind'][k] for x, mm in zip(rows, m) if mm]):.3f}" for k in range(4)))
m1, m5 = b == 0, b == 4
print(f"SUMMARY {sys.argv[1].split('/')[-1]}: tracking {np.corrcoef(R['dens'], R['dd'])[0, 1]:+.3f}  regions drawn/real flat "
      f"{R['reg_ratio'][m1].mean():.2f} dense {R['reg_ratio'][m5].mean():.2f}  skill flat {R['skill'][m1].mean():+.3f} "
      f"dense {R['skill'][m5].mean():+.3f}  share bias dense {R['share_bias'][m5].mean():+.3f}")
