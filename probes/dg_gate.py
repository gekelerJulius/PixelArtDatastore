"""Can a discriminator on noisy x_t see the student's layout gap? The kill-gate for discriminator guidance (todo 174).

Discriminator guidance (Kim et al., 2211.17091) adds grad log D/(1-D) of a noisy-x_t classifier to each draw step,
and DiffRS (2405.17880) rejects steps by the same classifier. Neither can move the high-t layout, the gap the hybrid
gate found (time-budget.md), unless the classifier separates fakes from reals at t >= 0.6. DDO's likelihood ratio,
the only x_t discriminator measured so far, got AUC 0.97 at t 0.1 and 0.63 at t 0.9 (ddo_tbins.py).

This builds DG's own discriminator on DG's own recipe, a light head on the generator's frozen features. It uses
mean-pooled image tokens after three of the net's blocks, at each t, for scene128's reals and a model's draws of the
same prompts. It reports the 5-fold cross-fitted AUC of a logistic probe per t and layer. The folds split by prompt,
so a real and its own prompt's fake never sit on opposite sides. Needs no new draws.

    env PYTHONPATH=. .venv/bin/python -m probes.dg_gate NET_CKPT [FAKES_NPZ[:KEY]]
"""
import json
import os
import pickle
import sys

import numpy as np

TS = tuple(float(t) for t in os.environ["TS"].split(",")) if os.environ.get("TS") else (0.1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
K = 2  # noise draws per picture and t, averaged: the probe should read the picture, not one draw's noise
N = int(os.environ.get("N", "128"))


def auc_cv(x, y, groups, seed=0):
    """Cross-fitted AUC of a standardised logistic probe, with folds grouped so that a prompt's pair stays together."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)), x, y,
                          groups=groups, cv=GroupKFold(5), method="decision_function")
    return roc_auc_score(y, p)


def main(net_ck, fakes="scratchpad/student_bench/w3_r/samples.npz"):
    import torch

    from pad import util
    from probes import student as s
    from probes.student_swap import load
    torch.set_float32_matmul_precision("high")
    dev = util.device()
    f, _, key = fakes.partition(":")
    prompts = json.load(open("scratchpad/scene128/prompts.json"))
    reals = [r[1] for r in pickle.load(open("scratchpad/scene128/data.pkl", "rb"))][:N]
    z = np.load(f, allow_pickle=True)
    fake = list(z[key or z.files[0]])[:N]
    tv, toff = s.text_cache([p[0] for p in prompts], "scratchpad/student_bench/swap_text")  # all 128: the cache's key
    net, _ = load(f"{net_ck}:raw", dev)
    taps = sorted({s.REPA_AT - 1, s.DEPTH // 2, s.DEPTH - 1})
    got = {}
    for i in taps:
        net.blocks[i].register_forward_hook(lambda mod, a, out, i=i: got.__setitem__(i, out))
    g = torch.Generator(device=dev).manual_seed(0)

    def feats(a, y, t):
        """-> {block: (D,)} image tokens mean-pooled over the picture, averaged over K noise draws."""
        h, w = a.shape[:2]
        H, W = s.side(h), s.side(w)
        x0 = torch.zeros((K, 3, H, W), device=dev)
        x0[:, :, :h, :w] = torch.from_numpy(a[..., :3]).to(dev).permute(2, 0, 1).float() / 127.5 - 1
        m = torch.zeros((K, 1, H, W), device=dev)
        m[..., :h, :w] = 1
        zt = (1 - t) * x0 + t * torch.randn(x0.shape, generator=g, device=dev)
        with torch.no_grad(), torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            net(zt, m, torch.full((K,), t, device=dev), y.expand(K, -1, -1),
                torch.ones((K, y.shape[1]), dtype=torch.bool, device=dev))
        pm = torch.nn.functional.avg_pool2d(m, s.PATCH).flatten(1)[..., None]  # (K, tokens, 1): a token on the picture
        n = pm.shape[1]
        return {i: ((got[i][:, -n:].float() * pm).sum(1) / pm.sum(1)).mean(0).cpu().numpy() for i in taps}

    lab = np.r_[np.ones(N), np.zeros(N)]  # 1 = real
    grp = np.r_[np.arange(N), np.arange(N)]
    print(f"{'t':>5s} " + " ".join(f"{'AUC blk' + str(i + 1):>10s}" for i in taps), flush=True)
    rep = {}
    for t in TS:
        rows = {i: [] for i in taps}
        for side_ims in (reals, fake):
            for k, a in enumerate(side_ims):
                y = torch.from_numpy(np.asarray(tv[toff[k]:toff[k + 1]], np.float32))[None].to(dev)
                for i, v in feats(a, y, t).items():
                    rows[i].append(v)
        rep[t] = {i + 1: auc_cv(np.stack(rows[i]), lab, grp) for i in taps}
        print(f"{t:5.2f} " + " ".join(f"{rep[t][i + 1]:10.3f}" for i in taps), flush=True)
    print(json.dumps({"net": net_ck, "fakes": fakes, "by_t": rep}))


if __name__ == "__main__":
    main(*sys.argv[1:])
