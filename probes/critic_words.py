"""What do the fakes lack, in SigLIP's own words? Pooled image embeddings of DRAWDIR's draws and the held-out reals, the
real-minus-draw direction (mean difference, cross-validated AUC of the projection, and of each top PCA component), and
the caption words nearest that direction in the text tower. The words come from the prompts, so they are things the
generator was asked for; a word that ranks high is one the reals have more of than the draws do. The critics read patch
tokens (critics.sig_logit), not this vector, so this is a view of what separates the sets in the space the bench reads,
not the critic's own weights.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu .venv/bin/python probes/critic_words.py DRAWDIR"""
import collections
import json
import re
import sys

import numpy as np


def main(drawdir, n=128):
    import torch
    import torch.nn.functional as F
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import roc_auc_score
    torch.set_num_threads(12)
    real_autocast = torch.autocast
    torch.autocast = lambda *a, **k: real_autocast("cpu", torch.bfloat16)
    from pad.gen import config, data
    from pad.gen.siglip import Sig, Text
    t = config.load("pad/gen/recipes/duo6.toml", config.Train)
    hold = set(json.load(open(t.hold)))
    held = [r[1] for r in data.load(t.min_side, t.max_side, t.pref) if r[0] in hold][:n]
    z = np.load(f"{drawdir}/samples.npz", allow_pickle=True)
    draws = [np.asarray(a)[..., :3].copy() for a in z["pal"]][:n]
    sig = Sig("cpu")

    def emb(a):
        x = torch.from_numpy(np.ascontiguousarray(a[..., :3])).float() / 127.5 - 1
        with torch.no_grad():
            return F.normalize(sig.m(pixel_values=Sig.prep(x)).pooler_output.float(), dim=-1)[0].numpy()
    X = np.stack([emb(a) for a in held + draws])
    y = np.r_[np.ones(len(held)), np.zeros(len(draws))]
    d = X[y == 1].mean(0) - X[y == 0].mean(0)
    d /= np.linalg.norm(d)
    cv = lambda F_: roc_auc_score(y, cross_val_predict(LogisticRegression(C=1.0, max_iter=2000), F_, y, cv=5,  # noqa: E731
                                                       method="decision_function"))
    print(f"n held {len(held)} draws {len(draws)}; 5-fold AUC of a logistic probe on the 1152-d vector {cv(X):.3f}")
    Xc = X - X.mean(0)
    u, s, vt = np.linalg.svd(Xc, full_matrices=False)
    print("top PCs: variance share, in-sample AUC of the PC alone (sign-free), cos to the mean-difference direction")
    for i in range(8):
        a = roc_auc_score(y, Xc @ vt[i])
        print(f"  PC{i} {s[i] ** 2 / (s ** 2).sum():.3f} AUC {max(a, 1 - a):.3f} cos {abs(vt[i] @ d):.2f}")
    # the words: single caption words and the pair "pixel art of <word>", ranked by the text tower's cosine to d
    caps = json.load(open("scratchpad/scene128_retr/prompts.json"))
    words = collections.Counter(w for c in caps for w in set(re.findall(r"[a-z]{4,}", (c if isinstance(c, str) else c[0]).lower())))
    vocab = [w for w, k in words.items() if k >= 3]
    tx = Text()
    T = torch.stack([tx.m(**{k: v.cpu() for k, v in tx.tok([f"pixel art of {w}"], padding="max_length", max_length=64,
                     return_tensors="pt").items()}).pooler_output.float()[0] for w in vocab])
    T = F.normalize(T, dim=-1).numpy()
    sc = (T - T.mean(0)) @ d  # centred: the modality gap is a constant offset every word shares
    o = np.argsort(sc)
    print(f"{len(vocab)} words. Most REAL-ward (reals have more of it):", ", ".join(vocab[i] for i in o[::-1][:25]))
    print("Most DRAW-ward (draws have more of it):", ", ".join(vocab[i] for i in o[:25]))


if __name__ == "__main__":
    main(sys.argv[1])
