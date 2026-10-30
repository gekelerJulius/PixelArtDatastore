"""TODO 170(b)'s kill-gate: can frozen DINOv2-S tell bench256's fakes from their reals? ADT's critic is light
heads on these features, so a linear probe near 0.5 means it has nothing to learn and the run is not booked.
Features are what iris_caption's judge() reads: integer NEAREST past 224, then bilinear to 224, mean-pooled
patch tokens of hidden states 3/6/9/12. Beside the AUC, its per-sample rank against the SigLIP probe's:
a critic that flags other samples than SigLIP does is not aimed at the gap the bench measures.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu OMP_NUM_THREADS=12 \
        .venv/bin/python probes/dino_c2st.py [samples_dir arm]

2026-10-22 on bench256 (W, deployed sampler): DINOv2-S 0.964 [0.950, 0.976], SigLIP 0.859; rho(dino, siglip)
+0.67 overall, +0.29 within fakes, +0.40 within reals. The gate passes (docs/generation/past-ddo.md).
DINOv3 (DINO=...): ViT-S/16 0.966 [0.952, 0.978], rho within fakes +0.28; ViT-B/16 0.976 [0.965, 0.986], +0.32.
v3-S ties v2-S, and B's +0.01 at four times the parameters is no reason to swap the critic.
"""
import json
import os
import pickle
import sys

import numpy as np

S = sys.argv[1] if len(sys.argv) > 1 else "scratchpad/iris_palsample/b256_r1_style6_pc"
ARM = sys.argv[2] if len(sys.argv) > 2 else "pal_p0006_d80"
BENCH = os.environ.get("BENCH", "scratchpad/matched256")
LAYERS = (3, 6, 9, 12)
DINO = os.environ.get("DINO", "facebook/dinov2-small")  # facebook/dinov3-vits16-pretrain-lvd1689m for the v3 A/B


def feats(arrs):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel
    m = AutoModel.from_pretrained(DINO).eval()
    skip = 1 + getattr(m.config, "num_register_tokens", 0)  # v3 carries 4 registers after CLS; they are not patches
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    ims = []
    for a in arrs:
        x = torch.from_numpy(np.ascontiguousarray(a[..., :3])).permute(2, 0, 1)[None].float() / 255
        k = -(-224 // max(x.shape[-2:]))
        ims.append(F.interpolate(F.interpolate(x, scale_factor=k, mode="nearest"), size=(224, 224),
                                 mode="bilinear", antialias=True))
    out = []
    with torch.no_grad():
        for i in range(0, len(ims), 32):  # every input is 224 by now, so it batches
            hs = m(pixel_values=(torch.cat(ims[i:i + 32]) - mean) / std, output_hidden_states=True).hidden_states
            out.append(torch.cat([hs[j][:, skip:].mean(1) for j in LAYERS], 1).numpy())
            print(f"dino {i + 32}/{len(ims)}", flush=True)
    return np.concatenate(out)


def c2st(X, lab):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, C=0.1, class_weight="balanced")),
                             X, lab, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="decision_function")


def main():
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    from pad import db, dupes, util
    fa = list(np.load(f"{S}/samples.npz", allow_pickle=True)[ARM])
    want = json.load(open(f"{BENCH}/real_ids.json"))
    d = {r[0]: r for r in pickle.load(open(f"{BENCH}/data.pkl", "rb"))}
    ids, V = dupes.vectors(db.connect(), device="cpu", where=f"image_id IN ({','.join(map(str, want))})")
    ra = [d[int(i)][1] for i in ids]
    lab = np.r_[np.ones(len(fa)), np.zeros(len(ra))]
    s_d = c2st(feats(fa + ra), lab)
    lo, hi = util.boot(roc_auc_score, lab, s_d)
    print(f"{DINO.split('/')[1][:14]}  n={len(fa)} vs {len(ra)}  AUC {roc_auc_score(lab, s_d):.3f} [{lo:.3f}, {hi:.3f}]", flush=True)
    sv = np.r_[np.load(f"{S}/vecs.npz")[ARM].astype(np.float32), V.float().numpy()]
    s_s = c2st(sv, lab)
    print(f"siglip    AUC {roc_auc_score(lab, s_s):.3f};  rho(dino, siglip) all {spearmanr(s_d, s_s)[0]:+.2f}  "
          f"fakes {spearmanr(s_d[lab == 1], s_s[lab == 1])[0]:+.2f}  reals {spearmanr(s_d[lab == 0], s_s[lab == 0])[0]:+.2f}")


if __name__ == "__main__":
    main()
