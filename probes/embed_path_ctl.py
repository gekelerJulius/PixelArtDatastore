"""Is a SigLIP C2ST reading the embed path? c2st.py --siglip compares fakes embedded here (array ->
PNG -> embed.images, chroma_scale's path) with the reals' stored `emb_image`. This puts reals in the
fakes' seat: c2st_floor's other reals, sent down the fakes' path, against the bench reals' stored
vectors. Beside it, the same reals' stored vectors (the floor). Equal AUCs clear the path.

    BENCH=scratchpad/matched256 taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu \
        .venv/bin/python probes/embed_path_ctl.py

2026-10-22 on bench256: floor 0.475 [0.427, 0.528], via the fakes' path 0.508 [0.459, 0.555], so
bench256's SigLIP 0.850 is the samples, not the pipeline (docs/generation/past-ddo.md).
"""
import json
import os

import numpy as np

BENCH = os.environ.get("BENCH", "scratchpad/matched256")


def main():
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    from pad import db, dupes, embed, util
    out = f"{BENCH}/embed_path_ctl"
    os.makedirs(out, exist_ok=True)
    ctl = np.load(f"{BENCH}/realctl/samples.npz", allow_pickle=True)["ctl"]
    paths = [f"{out}/{j:03d}.png" for j in range(len(ctl))]
    for p, a in zip(paths, ctl):
        Image.fromarray(a[..., :3]).save(p)  # the fakes are RGB arrays
    via = embed.images(paths)
    want = json.load(open(f"{BENCH}/real_ids.json"))
    _, V = dupes.vectors(db.connect(), device="cpu", where=f"image_id IN ({','.join(map(str, want))})")
    real = V.float().numpy()
    for name, f in (("stored (floor)", np.load(f"{BENCH}/realctl/vecs.npz")["ctl"]), ("via fakes' path", via)):
        X = np.concatenate([f.astype(np.float32), real])
        lab = np.r_[np.ones(len(f)), np.zeros(len(real))]
        s = cross_val_predict(LogisticRegression(max_iter=2000, class_weight="balanced"), X, lab,
                              cv=StratifiedKFold(5, shuffle=True, random_state=0), method="decision_function")
        lo, hi = util.boot(roc_auc_score, lab, s)
        print(f"{name:16s} AUC {roc_auc_score(lab, s):.3f} [{lo:.3f}, {hi:.3f}]", flush=True)


if __name__ == "__main__":
    main()
