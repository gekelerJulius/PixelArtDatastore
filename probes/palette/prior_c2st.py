# Can a linear critic tell the scene prior's palette or plan from the real one, each on its own? (2026-11-23, part 23.)
# The end-to-end sheet (e2e_sheet.py) shows off palettes and plan-cell blocks in the full chain, while the prior's palette
# means match (prior_palette_read: count, L range, chroma all within CI). This reads what the means miss: palette shape
# (Oklab histogram, lightness quantiles, nearest-colour distances = ramps) and plan shape (distinct codes, equal
# neighbours, code-vector mean and spread), as held-out c2st AUCs, folds by scene, on the held scenes, two seeds.
#   taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= [STEPS=32 TEMP=1.0] .venv/bin/python probes/palette/prior_c2st.py
import os
import sys

import numpy as np

sys.path[:0] = [".", "probes/palette"]


def pal_feats(p, KC, UNUSED):
    out = []
    for row in p:
        lab = KC[row[row != UNUSED]]
        if len(lab) == 0:
            lab = np.zeros((1, 3), np.float32)
        h = np.histogramdd(lab, bins=(5, 5, 5), range=((0, 1), (-0.3, 0.3), (-0.3, 0.3)))[0].ravel() / len(lab)
        d = np.sqrt(((lab[:, None] - lab[None]) ** 2).sum(-1))
        nn = np.sort(d + np.eye(len(lab)) * 9, 1)[:, 0] if len(lab) > 1 else np.zeros(1)
        q = [0.1, 0.25, 0.5, 0.75, 0.9]
        out.append(np.r_[h, np.log(len(lab)), np.quantile(lab[:, 0], q), np.quantile(d, q), np.quantile(nn, q),
                         np.quantile(np.linalg.norm(lab[:, 1:], axis=1), q)])
    return np.array(out)


def plan_feats(cells, PKC, PK):
    out = []
    for c in cells:
        g = c.reshape(16, 16)
        v = PKC[c[c < PK]] if (c < PK).any() else np.zeros((1, PKC.shape[1]), np.float32)
        eq = np.r_[(g[:, 1:] == g[:, :-1]).ravel(), (g[1:] == g[:-1]).ravel()].mean()
        _, n = np.unique(c[c < PK], return_counts=True)
        out.append(np.r_[v.mean(0), v.std(0), len(n), eq, (n == 1).sum(), n.max(initial=0)])
    return np.array(out)


def main():
    import torch
    from sklearn.metrics import roc_auc_score
    import scene_prior as SP
    from pad.gen.judges import c2st
    SCENE = os.environ.get("SCENE", "scratchpad/scene_prior/cap")
    torch.set_num_threads(12)
    STEPS, TEMP = int(os.environ.get("STEPS", "32")), float(os.environ.get("TEMP", "1.0"))
    S = SP.Data()
    KC = torch.from_numpy(np.load(f"{SCENE}/colour_k{SP.NK}.npy")).float()
    PKC = np.load("scratchpad/plan_k1024_s64.npy").astype(np.float32)
    PKC /= np.linalg.norm(PKC, axis=1, keepdims=True)
    hv = np.flatnonzero(S.held & S.realcap)
    ev = hv[np.unique(S.row[hv], return_index=True)[1]]
    pal, cells, geo, c, _ = S.batch(ev, KC, "cpu", np.random.default_rng(5), full=True)
    prior = SP.SceneNet().eval()
    ck = torch.load(f"{SCENE}/best.pt", map_location="cpu")["ema"]
    prior.load_state_dict({k[7:]: v for k, v in ck.items() if k.startswith("module.")})
    on = torch.ones(len(ev), dtype=torch.bool)
    P, Q = [pal.numpy()], [cells.numpy()]
    for seed in (1000, 1001):
        with torch.no_grad():
            p, q = (torch.cat(t) for t in zip(*[SP.draw(prior, cells[i:i + 128], geo[i:i + 128], c[i:i + 128],
                                                        on[i:i + 128], seed=seed, steps=STEPS, temp=TEMP)
                                       for i in range(0, len(ev), 128)]))
        P.append(p.numpy()), Q.append(q.reshape(len(ev), -1).numpy())
    n = len(ev)
    lab, grp = np.r_[np.zeros(n), np.ones(2 * n)], np.tile(np.arange(n), 3)
    kc = KC.numpy()
    pf = np.concatenate([pal_feats(x, kc, SP.UNUSED) for x in P])
    qf = np.concatenate([plan_feats(x, PKC, SP.PK) for x in Q])
    print(f"{n} held scenes, real against two prior draws each, {STEPS} steps, temp {TEMP} (AUC 0.5 = indistinguishable)")
    for name, X in (("palette: all", pf), ("palette: Oklab histogram", pf[:, :125]),
                    ("palette: count, L, distances, chroma", pf[:, 125:]), ("palette: nearest-colour distances", pf[:, -10:-5]),
                    ("plan: all", qf), ("plan: shape stats", qf[:, -4:]), ("palette + plan", np.c_[pf, qf])):
        print(f"  {name:38s} AUC {roc_auc_score(lab, c2st(X, lab, grp)):.3f}", flush=True)
    for nm, f in (("plan distinct codes", qf[:, -4]), ("plan equal neighbours", qf[:, -3]), ("plan singleton codes", qf[:, -2]),
                  ("palette nearest-colour dist q10", pf[:, -10]), ("palette nearest-colour dist q90", pf[:, -6])):
        print(f"  {nm:38s} real {np.median(f[:n]):.3f}  drawn {np.median(f[n:]):.3f}")


if __name__ == "__main__":
    main()
