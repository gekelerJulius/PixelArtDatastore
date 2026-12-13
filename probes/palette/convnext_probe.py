# Does a net outside the judges' feature space see the draws' local tell? ImageNet ConvNeXt-T stage features (pooled
# mean + std, NEAREST x4 to 256 px) under dump_probe's logistic probe, folds by scene. If it reads like clip/dino_probe,
# the tell is generic texture and a critic on this net stays clear of rule 18 (08-the-head-s-view.md).
#   CUDA_VISIBLE_DEVICES= taskset -c 8-19 .venv/bin/python probes/palette/convnext_probe.py 2048 scratchpad/s64r9D2 scratchpad/s64r9D3
import pickle, sys
import numpy as np
import torch
import torchvision

sys.path[:0] = [".", "scratchpad"]
import tok as T

OUTT = 64


def feats(net, ims):
    mean, std = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    out = []
    with torch.no_grad():
        for i in range(0, len(ims), 64):
            x = (torch.from_numpy(np.stack(ims[i:i + 64])).permute(0, 3, 1, 2).float() - mean) / std
            x = torch.nn.functional.interpolate(x, scale_factor=4, mode="nearest")  # integer NEAREST: pixel-art rule
            fs = []
            for j, st in enumerate(net.features):
                x = st(x)
                if j in (1, 3, 5):  # stages 1-3: texture, not the head's semantics
                    fs += [x.mean((2, 3)), x.std((2, 3))]
            out.append(torch.cat(fs, 1).numpy())
    return np.concatenate(out)


def full(m, pv):  # the whole 64 px window
    return T.to_rgb(np.asarray(pv, np.float32)[np.where(np.asarray(m) == OUTT, 0, m)])


def probe(R, G):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict, GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    x, y, g = np.concatenate([R, G]), np.r_[np.zeros(len(R)), np.ones(len(G))], np.r_[np.arange(len(R)), np.arange(len(G))]
    p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced")),
                          x, y, groups=g, cv=GroupKFold(5), method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


if __name__ == "__main__":
    torch.set_num_threads(12)
    n = int(sys.argv[1])
    net = torchvision.models.convnext_tiny(weights="DEFAULT").eval()
    for path in sys.argv[2:]:
        d = pickle.load(open(f"{path}/dump_train_66400.pkl", "rb"))
        R = feats(net, [full(m, v) for m, v in zip(d["real"][:n], d["pv"])])
        G = feats(net, [full(m, v) for m, v in zip(d["own"][:n], d["pv"])])
        print(f"{path}: {n} pairs, convnext stage-1-3 probe {probe(R, G):.3f}", flush=True)
