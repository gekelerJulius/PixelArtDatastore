"""TODO 170(c), widened: is any frozen encoder's real-vs-fake head aimed at SigLIP's gap? dino_resample
found DINOv2-S's best-of-4 pick moves the bench's SigLIP C2ST by -0.016. This puts that number beside its
two bounds on the same 512 samples (W, 4 seeds of drawn128): a single seed (no selection), and the same
cross-fitted pick made by SigLIP itself (the most selection can buy; never a reward we would train on,
since SigLIP scores the bench). An encoder whose pick sits near the single seeds is not worth a DRL run.

Features are dino_c2st's: integer NEAREST past 224, bilinear to 224, mean-pooled patch tokens at four
evenly spaced depths plus the last CLS, each encoder's own normalisation. Reals for the head are realctl,
never the bench's. The pick's SigLIP C2ST is bench.py's probe on its cached reals.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu OMP_NUM_THREADS=12 \\
        .venv/bin/python probes/reward_pick.py facebook/dinov2-base ...

2026-10-22 (single seeds 0.805-0.830, mean 0.820; SigLIP's own pick 0.754): DINOv2-S 0.805 (dino_resample's
0.804), CLIP B/32 0.814, DINOv2-B 0.794, DINOv3-B 0.800, DINOv2-L 0.806, DINOv3-L 0.804:
every frozen head buys <=26% of the 0.066 SigLIP's own pick buys, so none is aimed (past-ddo.md).
"""
import os
import sys

import numpy as np

O, ARM, N = "scratchpad/iris_palsample/d128_r1_s4_pc", "pal_p0006_d80", 128
CACHE = "scratchpad/reward_pick"


def feats(name, arrs):
    path = f"{CACHE}/{name.replace('/', '_')}.npy"
    if os.path.exists(path):
        return np.load(path)
    import torch
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoImageProcessor, AutoModel, CLIPVisionModel
    m = (CLIPVisionModel if "clip" in name else AutoModel).from_pretrained(name, torch_dtype=torch.float32).eval()
    pp = AutoImageProcessor.from_pretrained(name)
    cfg = AutoConfig.from_pretrained(name)
    cfg = getattr(cfg, "vision_config", cfg)
    n = cfg.num_hidden_layers
    layers = [n // 4, n // 2, 3 * n // 4, n]
    skip = 1 + getattr(cfg, "num_register_tokens", 0)  # v3's registers sit after CLS and are not patches
    mean, std = torch.tensor(pp.image_mean)[:, None, None], torch.tensor(pp.image_std)[:, None, None]
    ims = []
    for a in arrs:
        x = torch.from_numpy(np.ascontiguousarray(a[..., :3])).permute(2, 0, 1)[None].float() / 255
        k = -(-224 // max(x.shape[-2:]))
        ims.append(F.interpolate(F.interpolate(x, scale_factor=k, mode="nearest"), size=(224, 224),
                                 mode="bilinear", antialias=True))
    out = []
    with torch.no_grad():
        for i in range(0, len(ims), 32):
            hs = m(pixel_values=(torch.cat(ims[i:i + 32]) - mean) / std, output_hidden_states=True).hidden_states
            out.append(torch.cat([hs[j][:, skip:].mean(1) for j in layers] + [hs[n][:, 0]], 1).numpy())
            print(f"{name} {i + 32}/{len(ims)}", flush=True)
    X = np.concatenate(out)
    os.makedirs(CACHE, exist_ok=True)
    np.save(path, X)
    return X


def pick(Fk, R, seeds):
    """dino_resample's cross-fitted argmax: fold k's prompts are scored by a head that saw none of them."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    prompt = np.arange(len(Fk)) % N
    logit = np.zeros(len(Fk))
    for k in range(4):
        te = prompt % 4 == k
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, C=0.1, class_weight="balanced"))
        m.fit(np.r_[Fk[~te], R], np.r_[np.ones((~te).sum()), np.zeros(len(R))])
        logit[te] = -m.decision_function(Fk[te])
    return logit.reshape(seeds, N).argmax(0) * N + np.arange(N)


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    from probes import bench
    sv = bench.cache()["sv"]

    def auc(F):  # bench.py's SigLIP C2ST
        X, lab = np.concatenate([F, sv]), np.r_[np.ones(len(F)), np.zeros(len(sv))]
        s = cross_val_predict(LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"), X, lab,
                              cv=StratifiedKFold(5, shuffle=True, random_state=0), method="decision_function")
        return roc_auc_score(lab, s)

    V = np.load(f"{O}/vecs.npz")[ARM].astype(np.float32)
    seeds = len(V) // N
    one = [auc(V[k * N:(k + 1) * N]) for k in range(seeds)]
    print(f"single seeds {np.round(one, 4)}  mean {np.mean(one):.4f}", flush=True)
    R = np.load("scratchpad/matched256/realctl/vecs.npz")["ctl"].astype(np.float32)
    print(f"siglip's own pick {auc(V[pick(V, R, seeds)]):.4f}", flush=True)
    fakes = list(np.load(f"{O}/samples.npz", allow_pickle=True)[ARM])
    reals = list(np.load("scratchpad/matched256/realctl/samples.npz", allow_pickle=True)["ctl"])
    for name in sys.argv[1:]:
        X = feats(name, fakes + reals)
        print(f"{name:45s} pick {auc(V[pick(X[:len(fakes)], X[len(fakes):], seeds)]):.4f}", flush=True)


if __name__ == "__main__":
    main()
