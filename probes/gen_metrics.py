"""The scene generator's metric suite (owner, 2026-11-11: DINO's C2ST AUC sat at ~0.99 for G6, G9 and G9 big and so
could not rank them, while the Frechet distance said G6 -> G9 was a third of the way). Six cheap numbers for every
eval during a run, and an expensive set once or twice a run. How to read each one is in
docs/generation/evaluation.md § "The scene suite".

Every number is quoted beside the same number for 128 *other* reals (the floor): a judge's real-vs-real value is what
"indistinguishable" means at this sample size, and it is not 0.5 or 0.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD:$PWD/scratchpad CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=12 \
        .venv/bin/python probes/gen_metrics.py [--full] name=bench.pkl ...

A bench pickle is {key: [native uint8 arrays]}, one draw per bench real in real_ids.json's order.
"""
import json
import os
import pickle
import sys

import numpy as np

BENCH = os.environ.get("BENCH", "scratchpad/scene128")  # scene64: the 64 px stage, its floor built by s64_data.py
FLOOR = f"{BENCH}/floor.pkl" if "BENCH" in os.environ else "scratchpad/metrics_floor.pkl"
CROP = int(os.environ.get("CROP", "128"))
# 64 spherical k-means centres of the training scenes' stored SigLIP2 vectors (faiss, 6 s; e-means is for the 2M
# table, not this). 128 draws cannot fill thousands of clusters, so the variety numbers pool over 64.
CLUSTERS = "scratchpad/sig_k64.npy"


def _floor():
    """128 reals outside the bench, centre-cropped and tokenised the way the bench reals are; cached, because the
    source is the 10 GB pickle"""
    if os.path.exists(FLOOR):
        return pickle.load(open(FLOOR, "rb"))
    import tok as T
    skip = set(json.load(open(f"{BENCH}/real_ids.json")))
    rows = [r for r in pickle.load(open("scratchpad/iris_caption/data_128_512_4.pkl", "rb"))
            if r[0] not in skip and min(r[1].shape[:2]) >= CROP]
    out = []
    for j in np.random.default_rng(1).choice(len(rows), 128, replace=False):
        a = rows[j][1]
        y, x = (a.shape[0] - CROP) // 2, (a.shape[1] - CROP) // 2
        c = np.ascontiguousarray(a[y:y + CROP, x:x + CROP, :3])
        out.append(T.fill(T.tokens(c)[0], T.tokens(np.ascontiguousarray(a[..., :3]))[1]))
    pickle.dump(out, open(FLOOR, "wb"))
    return out


def bench_reals():
    """(the bench reals as every judge sees them, their captions)"""
    import tok as T
    want = json.load(open(f"{BENCH}/real_ids.json"))
    data = {r[0]: r[1] for r in pickle.load(open(f"{BENCH}/data.pkl", "rb"))}
    reals = []
    for i in want:
        a = data[i]
        y, x = max(0, (a.shape[0] - CROP) // 2), max(0, (a.shape[1] - CROP) // 2)  # a scene under CROP stays whole
        reals.append(T.fill(T.tokens(np.ascontiguousarray(a[y:y + CROP, x:x + CROP, :3]))[0],
                            T.tokens(np.ascontiguousarray(a[..., :3]))[1]))
    caps = [p[0] for p in json.load(open(f"{BENCH}_retr/prompts.json"))][:len(want)]
    return reals, caps


def cooc(ims):
    """Normalised histogram of (token, right or lower neighbour's token) over a set: local structure in the
    palette-blind token space, model-agnostic because every draw is tokenised the same way"""
    import tok as T
    h = np.zeros((T.NT, T.NT))
    for a in ims:
        t = T.tokens(np.ascontiguousarray(a[..., :3]))[0].astype(int)
        np.add.at(h, (t[:, :-1].ravel(), t[:, 1:].ravel()), 1)
        np.add.at(h, (t[:-1].ravel(), t[1:].ravel()), 1)
    h = h + h.T  # order-blind: (a, b) and (b, a) are one edge
    return h / h.sum()


def _auc_ci(lab, d, n=1000):
    from sklearn.metrics import roc_auc_score
    g = np.random.default_rng(0)
    bs = []
    for _ in range(n):
        i = g.integers(0, len(lab), len(lab))
        if lab[i].min() != lab[i].max():
            bs.append(roc_auc_score(lab[i], d[i]))
    return roc_auc_score(lab, d), *np.percentile(bs, [2.5, 97.5])


def c2st(X, lab, grp):
    """dino_c2st.c2st's probe with folds by GRP. A paired bench holds a draw and the real it was drawn from: split
    across folds, a critic learns "this scene is fake" and calls its real fake, which read 0.34 for G6 on the small
    pixel CNN, well under chance (2026-11-11)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, C=0.1, class_weight="balanced")),
                             X, lab, groups=grp, cv=GroupKFold(5), method="decision_function")


def strong_auc(fake, real, grp, dev="cuda", steps=300, seed=0):
    """The strong pixel judge: ImageNet ConvNeXt-T on the whole 128 px image at 2x NEAREST, 5 folds by GRP, flips
    and right-angle turns only. The small CNN read G9 from 8 px, FD32 31.5 and visibly garbled, at 0.49: blind.
    -> (per-image held-out scores, labels)"""
    import timm
    import torch
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(seed)
    X = torch.from_numpy(np.stack([np.ascontiguousarray(a[..., :3]) for a in fake + real])).permute(0, 3, 1, 2)
    y = torch.cat([torch.ones(len(fake)), torch.zeros(len(real))])
    fold = np.random.default_rng(seed).permutation(grp.max() + 1)[grp] % 5
    score = np.zeros(len(y))
    for f in range(5):
        torch.manual_seed(seed + f)
        m = timm.create_model("convnext_tiny", pretrained=True, num_classes=1).to(dev)
        c = m.pretrained_cfg
        mean, std = (torch.tensor(v, device=dev)[:, None, None] for v in (c["mean"], c["std"]))
        fwd = lambda x: m((x.float().to(dev).repeat_interleave(2, 2).repeat_interleave(2, 3) / 255 - mean) / std)[:, 0]
        opt = torch.optim.AdamW(m.parameters(), 1e-4, weight_decay=0.05)
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        m.train()
        for _ in range(steps):
            i = torch.from_numpy(tr[torch.randint(len(tr), (32,), generator=g).numpy()])
            x = torch.rot90(X[i], int(torch.randint(4, (1,), generator=g)), (2, 3))
            if torch.rand(1, generator=g) < 0.5:
                x = x.flip(3)
            with torch.autocast("cuda", torch.bfloat16, enabled=dev != "cpu"):
                o = fwd(x)
            loss = F.binary_cross_entropy_with_logits(o.float(), y[i].to(dev))  # BCE refuses autocast
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=dev != "cpu"):
            score[te] = torch.cat([fwd(X[torch.from_numpy(c_)]).float().cpu() for c_ in np.array_split(te, 4)]).numpy()
        del m, opt
    return score, y.numpy()


class Suite:
    def __init__(s, reals, caps, dev="cpu"):
        import torch
        from sklearn.decomposition import PCA

        from pad.gen import reward
        from pad.gen.evaluate import Reference, pixel_stats
        s.reals, s.dev = reals, dev
        s.f = reward.Feats(dev)
        s.txt = torch.from_numpy(reward.text(caps, dev)).float().cpu()
        s.ref = Reference(reals)
        s.P = s.ref.X
        s.pixel_stats = pixel_stats
        s.S, s.D = s.feats(reals)
        s.pca = PCA(32, random_state=0).fit(s.D)
        s.Z = s.pca.transform(s.D)
        s.H = cooc(reals)
        sim = torch.from_numpy(s.S) @ s.txt.T
        s.sig_cos = float(sim.diag().mean())
        s.sig_r1 = float((sim.argmax(1) == torch.arange(len(sim))).float().mean())  # cap_r1's ceiling
        s.C = np.load(CLUSTERS) if os.path.exists(CLUSTERS) else None
        if s.C is not None:
            s.Sc = s.clusters(s.S)

    def clusters(s, S):
        """-> (nearest SigLIP2 cluster, cosine distance to its centre)"""
        sim = S @ s.C.T
        return sim.argmax(1), 1 - sim.max(1)

    def groups(s, n, paired):
        """fold groups: draw j with bench real j when PAIRED, else every image its own"""
        return np.r_[np.arange(n), np.arange(len(s.reals)) + (0 if paired else n)]

    def feats(s, ims):
        import torch
        S, D = [], []
        with torch.no_grad():
            for i in range(0, len(ims), 32):
                a, b = s.f([torch.from_numpy(np.ascontiguousarray(x[..., :3])).permute(2, 0, 1).float().to(s.dev) / 127.5 - 1
                            for x in ims[i:i + 32]])
                S.append(a.cpu().numpy())
                D.append(b.cpu().numpy())
        return np.concatenate(S), np.concatenate(D)

    def cheap(s, ims, paired=True):
        """IMS one draw per bench real (PAIRED: draw j answers caption j). About 20 s for 128 on 12 cores."""
        import torch
        from scipy import linalg

        from pad.gen.evaluate import STATS
        from sklearn.metrics import roc_auc_score
        S, D = s.feats(ims)
        gap = (np.median([s.pixel_stats(a) for a in ims], 0) - s.ref.med) / s.ref.iqr
        P = np.array([s.pixel_stats(a) for a in ims])
        lab = np.r_[np.ones(len(ims)), np.zeros(len(s.reals))]
        grp = s.groups(len(ims), paired)
        dd = c2st(np.r_[D, s.D], lab, grp)
        Z = s.pca.transform(D)
        c1, c2 = np.cov(Z, rowvar=False), np.cov(s.Z, rowvar=False)
        fd = ((Z.mean(0) - s.Z.mean(0)) ** 2).sum() + np.trace(c1 + c2 - 2 * linalg.sqrtm(c1 @ c2).real)
        out = {"stat_gap": float(np.abs(gap).max()), "worst_stat": STATS[int(np.abs(gap).argmax())],
               "named_auc": roc_auc_score(lab, c2st(np.r_[P, s.P], lab, grp)),
               "cooc_tv": float(0.5 * np.abs(cooc(ims) - s.H).sum()),
               "dino_fd32": float(fd), "dino_margin": float(dd[lab == 1].mean() - dd[lab == 0].mean())}
        if s.C is not None:  # each is draws over reals, so 1 is the target whatever the crop does to the vectors
            a, d = s.clusters(S)
            ar, dr = s.Sc
            out["sig_var"] = float(np.trace(np.cov(S, rowvar=False)) / np.trace(np.cov(s.S, rowvar=False)))
            out["sig_spread"] = float(d.mean() / dr.mean())  # under 1: huddled on cluster centres, too typical
            out["sig_clusters"] = len(set(a)) / len(set(ar))
            top = np.bincount(a, minlength=len(s.C)).argsort()[::-1][:3]  # where the missing variety went
            out["sig_top3"] = ",".join(f"{c}:{(a == c).sum()}/{(ar == c).sum()}" for c in top)
            if paired:
                out["sig_hit"] = float((a == ar[:len(a)]).mean())  # the draw lands in its own real's cluster
        if paired:
            sim = torch.from_numpy(S) @ s.txt.T
            out["cap_cos"] = float(sim.diag().mean()) - s.sig_cos
            out["cap_r1"] = float((sim.argmax(1) == torch.arange(len(S))).float().mean())
        return out, S, D

    def full(s, ims, paired=True):
        """cheap() plus the judges that are worth a pass of their own: a few minutes on the CPU, mostly the CNN"""
        import prdc
        out, S, D = s.cheap(ims, paired)
        lab = np.r_[np.ones(len(ims)), np.zeros(len(s.reals))]
        grp = s.groups(len(ims), paired)
        for name, X, R in (("dino", D, s.D), ("siglip", S, s.S)):
            a, lo, hi = _auc_ci(lab, c2st(np.r_[X, R], lab, grp))
            out[f"{name}_auc"] = f"{a:.3f} [{lo:.3f}, {hi:.3f}]"
        sc, lb = strong_auc(list(ims), list(s.reals), grp, s.dev if s.dev != "cpu" else os.environ.get("STRONG_DEV", "cuda"))
        a, lo, hi = _auc_ci(lb, sc)
        out["pixel_auc"] = f"{a:.3f} [{lo:.3f}, {hi:.3f}]"
        out.update({k: float(v) for k, v in prdc.compute_prdc(s.D, D, nearest_k=5).items()})
        return out


def main():
    full = "--full" in sys.argv
    reals, caps = bench_reals()
    su = Suite(reals, caps)
    print(f"bench reals: caption cos {su.sig_cos:.3f}, R@1 {su.sig_r1:.3f}", flush=True)
    rows = {"floor (other reals)": (_floor(), False)}
    for arg in sys.argv[1:]:
        if arg.startswith("--"):
            continue
        name, path = arg.split("=", 1)
        for t, ims in pickle.load(open(path, "rb")).items():
            rows[f"{name} {t}"] = (ims, True)
    for k, (ims, paired) in rows.items():
        r = su.full(ims, paired) if full else su.cheap(ims, paired)[0]
        print(f"{k:28s} " + "  ".join(f"{a} {b:.3f}" if isinstance(b, float) else f"{a} {b}" for a, b in r.items()),
              flush=True)


if __name__ == "__main__":
    main()
