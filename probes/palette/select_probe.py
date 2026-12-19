# Does picking draws by a non-judge critic move the judges? ConvNeXt-T texture features (convnext_probe.py) give each
# own draw a cross-fitted fake score; the draws split at the median, and each half is probed by the suite's
# clip/dino probes (dump_probe.py) against its own paired reals. A best-of-N lever if the realer half reads much
# lower (08-the-head-s-view.md).
#   CUDA_VISIBLE_DEVICES= taskset -c 8-19 .venv/bin/python probes/palette/select_probe.py 2048 scratchpad/s64r9D3
import pickle, sys
import numpy as np
import torch
import torchvision

sys.path[:0] = [".", "scratchpad", "probes/palette"]
from convnext_probe import feats, full
from dump_probe import probe as judge, rgb
from l4_ar import Clip

if __name__ == "__main__":
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict, GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    torch.set_num_threads(12)
    n, path = int(sys.argv[1]), sys.argv[2]
    d = pickle.load(open(f"{path}/dump_train_66400.pkl", "rb"))
    Ri, Gi = [full(m, v) for m, v in zip(d["real"][:n], d["pv"])], [full(m, v) for m, v in zip(d["own"][:n], d["pv"])]
    net = torchvision.models.convnext_tiny(weights="DEFAULT").eval()
    x = np.concatenate([feats(net, Ri), feats(net, Gi)])
    y, g = np.r_[np.zeros(n), np.ones(n)], np.r_[np.arange(n), np.arange(n)]
    p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced")),
                          x, y, groups=g, cv=GroupKFold(5), method="predict_proba")[:, 1][n:]
    R, G = [rgb(np.asarray(m), np.asarray(v)) for m, v in zip(d["real"][:n], d["pv"])], [rgb(np.asarray(m), np.asarray(v)) for m, v in zip(d["own"][:n], d["pv"])]
    c = Clip("cpu", R)  # the judges see the inside crop, as in the suite
    for name, sel in (("realer half", p <= np.median(p)), ("faker half", p > np.median(p))):
        ix = np.flatnonzero(sel)
        cp, dp = judge(c, [R[i] for i in ix], [G[i] for i in ix])
        print(f"{path}: convnext {name}, {len(ix)} pairs, clip_probe {cp:.3f}, dino_probe {dp:.3f}", flush=True)
