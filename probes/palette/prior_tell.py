# What tells the scene prior's plans from real ones? (2026-11-23, part 24.) prior_order.py: every sampler reads 0.63-0.67
# plan c2st, busy (random T1) or smooth (cold) alike. This splits prior_c2st's plan features into groups and runs the
# c2st on each: which codes a plan uses (mean / spread of their shape embeddings) against how it arranges them (distinct
# codes, equal neighbours, singletons, the largest code's count). If the code groups carry the AUC, the prior picks
# the wrong cell shapes for the caption, and a reward must see content; if the counts do, it is layout statistics.
# Result: random T1's tell is counts (0.75; codes 0.54 / 0.52), the cold sampler's both (codes 0.63, counts 0.62).
# COLD="t:share,..." adds deploy-sampler arms at those settings, between the two, to find one whose counts match real.
#   taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python probes/palette/prior_tell.py [COLD=0.9:0.3,...] [SEEDS=1,2,..] [SCENE=OUT/prior]
import os
import sys

import numpy as np

sys.path[:0] = [".", "probes/palette"]


def main():
    import torch
    from sklearn.metrics import roc_auc_score
    import scene_prior as SP
    from pad.gen import prior as P
    from prior_c2st import plan_feats
    from plan_prior import plan_stats
    from pad.gen.judges import c2st
    torch.set_num_threads(12)
    torch.set_grad_enabled(False)
    S = SP.Data()
    net, KC = P.load(os.environ.get("SCENE", "scratchpad/scene_prior/cap"), "cpu")
    held = np.flatnonzero(S.held)[:512]
    pal, cells, geo, c, _ = S.batch(held, KC, "cpu", np.random.default_rng(5), full=True)
    on = torch.ones(len(held), dtype=torch.bool)
    PKC = np.load("scratchpad/plan_k1024_s64.npy").astype(np.float32)
    PKC /= np.linalg.norm(PKC, axis=1, keepdims=True)
    d = PKC.shape[1]
    qr = plan_feats(cells.numpy(), PKC, SP.PK)
    groups = {"all": slice(None), "code mean": slice(0, d), "code spread": slice(d, 2 * d), "counts": slice(2 * d, None)}
    sl = [slice(i, i + 128) for i in range(0, len(held), 128)]
    arms = {"random T1": lambda s: SP.draw(net, cells[s], geo[s], c[s], on[s], seed=1),
            "cold (deploy)": lambda s: P.redraw(net, torch.full_like(pal[s], P.PMASK), cells[s],
                                                torch.ones(len(cells[s]), P.NS + P.NCELL, dtype=torch.bool), geo[s], c[s], on[s], seed=1)}
    for tc in filter(None, os.environ.get("COLD", "").split(",")):
        t, sh = map(float, tc.split(":"))
        arms[f"cold {tc}"] = lambda s, t=t, sh=sh: P.redraw(net, torch.full_like(pal[s], P.PMASK), cells[s],
                                                            torch.ones(len(cells[s]), P.NS + P.NCELL, dtype=torch.bool),
                                                            geo[s], c[s], on[s], seed=1, cold=(t, sh))
    for sd in filter(None, os.environ.get("SEEDS", "").split(",")):  # the c2st's draw-to-draw noise: the deploy arm reseeded
        arms[f"cold seed {sd}"] = lambda s, sd=int(sd): P.redraw(net, torch.full_like(pal[s], P.PMASK), cells[s],
                                                                 torch.ones(len(cells[s]), P.NS + P.NCELL, dtype=torch.bool),
                                                                 geo[s], c[s], on[s], seed=sd)
    if os.environ.get("SEEDS"):
        arms = {k: v for k, v in arms.items() if k.startswith("cold seed")}
    if os.environ.get("COLD"):
        arms = {k: v for k, v in arms.items() if k.startswith("cold ")}
    lab, grp = np.r_[np.zeros(len(held)), np.ones(len(held))], np.tile(np.arange(len(held)), 2)
    for name, f in arms.items():
        dc = torch.cat([f(s)[1] for s in sl])
        X = np.r_[qr, plan_feats(dc.numpy(), PKC, SP.PK)]
        print(f"  {name:14s} distinct {plan_stats(dc)[1]:.1f} " + "  ".join(f"{g} {roc_auc_score(lab, c2st(X[:, ix], lab, grp)):.3f}" for g, ix in groups.items()), flush=True)


if __name__ == "__main__":
    main()
