"""The scene judges every palette eval reads, in one place (until 2026-11-22 they were spread over probes/gen_metrics.Suite,
probes/structure.py and scratchpad/l4_ar.Clip / lone1): fit once on the bench reals, then `Judges(ims)` -> metrics.

  dino_fd32   FD of DINOv2-S (reward.Feats) in the reals' 32 PCs, the run key; dino_margin its linear critic's margin
  clip_fd32   the same on CLIP B/32, the held-out judge; clip_probe / dino_probe a linear probe's AUC on CLIP and DINOv3
  stat_gap    the worst pixel stat's median gap over the reals' IQR (worst_stat names it); named_auc a probe on them
  struct_auc  a probe on drawing-structure stats (strokes, outlines, shape sizes, detail; structure_feats)
  stroke_auc  a probe on the borders' shape: turns, junctions, straight-run lengths, zigzags (stroke_feats)
  cooc_tv     total variation of the token co-occurrence histogram; lone1 the speckle share
  colour_auc  a logistic critic on hue / contrast / count stats (reals vs reals 0.564)
  pixel_auc   a ConvNeXt-T critic fine-tuned on the pixels, the strongest judge (off with pixel=False)

Draw j answers real j (paired), so the folds that need it keep a draw and its real together."""
import numpy as np

CLIP = "openai/clip-vit-base-patch32"
DINO3 = "facebook/dinov3-vitb16-pretrain-lvd1689m"
STRUCT = ("edge", "outline", "ramp", "dot", "stroke", "tiny", "small", "mid", "big", "detail")


def fd(Z, Zr):
    from scipy import linalg
    c1, c2 = np.cov(Z, rowvar=False), np.cov(Zr, rowvar=False)
    return float(((Z.mean(0) - Zr.mean(0)) ** 2).sum() + np.trace(c1 + c2 - 2 * linalg.sqrtm(c1 @ c2).real))


def c2st(X, lab, grp):
    """a linear critic's held-out decision values, folds by GRP: split across folds, a draw and its own real teach the
    critic 'this scene is fake' and read under chance (0.34, 2026-11-11)"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, C=0.1, class_weight="balanced")),
                             X, lab, groups=grp, cv=GroupKFold(5), method="decision_function")


def probe_auc(R, X, C, iters, seed=0, paired=False):
    """5-fold stratified logistic probe, reals 0 against draws 1 -> held-out ROC AUC. PAIRED (draw i made from real i):
    folds keep a draw and its own real together, as c2st; split, the real teaches 'this scene is real' and a draw that
    stays near it reads under chance (B on the real links: 0.23, 2026-12-10)"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    assert not paired or len(R) == len(X), (len(R), len(X))
    x, y = np.concatenate([R, X]), np.r_[np.zeros(len(R)), np.ones(len(X))]
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed) if paired else StratifiedKFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=iters, class_weight=None if C == 1.0 else "balanced")),
                          x, y, groups=np.r_[np.arange(len(R)), np.arange(len(X))] if paired else None, cv=cv,
                          method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def cooc(ims):
    """normalised, order-blind histogram of (token, right or lower neighbour's token)"""
    from pad.gen import tokens as T
    h = np.zeros((T.NT, T.NT))
    for a in ims:
        t = T.tokens(np.ascontiguousarray(a[..., :3]))[0].astype(int)
        np.add.at(h, (t[:, :-1].ravel(), t[:, 1:].ravel()), 1)
        np.add.at(h, (t[:-1].ravel(), t[1:].ravel()), 1)
    h = h + h.T
    return h / h.sum()


def lone1(ims):
    """share of opaque pixels whose colour none of their 4 neighbours has: speckle"""
    n = d = 0
    for x in ims:
        x = np.asarray(x)
        a = x[..., 3] > 0 if x.shape[-1] == 4 else np.ones(x.shape[:2], bool)
        c = np.pad(x[..., :3].astype(np.int32) @ [65536, 256, 1], 1, constant_values=-1)
        c[1:-1, 1:-1][~a] = -2
        m = c[1:-1, 1:-1]
        same = (c[:-2, 1:-1] == m) | (c[2:, 1:-1] == m) | (c[1:-1, :-2] == m) | (c[1:-1, 2:] == m)
        n, d = n + (~same & a).sum(), d + a.sum()
    return float(n / max(d, 1))


def structure_feats(rgb):
    """(h, w, 3) uint8 -> one row of STRUCT, read on the native grid by exact colour (probes/structure.py)"""
    import torch
    from scipy import ndimage
    from pad.gen.colour import SOFT, oklab
    key = (rgb[..., 0].astype(np.int64) << 16) | (rgb[..., 1].astype(np.int64) << 8) | rgb[..., 2]
    lab = oklab(torch.from_numpy(rgb).float() / 127.5 - 1).numpy()
    dh, dv = key[:, 1:] != key[:, :-1], key[1:] != key[:-1]
    de = np.concatenate([np.linalg.norm(lab[:, 1:] - lab[:, :-1], axis=-1)[dh], np.linalg.norm(lab[1:] - lab[:-1], axis=-1)[dv]])
    edge = (dh.sum() + dv.sum()) / (dh.size + dv.size)
    outline = (de > 0.25).mean() if len(de) else 0.0  # a change that reads as a drawn line, not shading
    ramp = (de < SOFT).mean() if len(de) else 0.0
    size, stroke = np.zeros(key.shape), np.zeros(key.shape, bool)
    for c in np.unique(key):
        lb, _ = ndimage.label(key == c, np.ones((3, 3)))
        cnt = np.bincount(lb.ravel())
        size[lb > 0] = cnt[lb[lb > 0]]
        for i, sl in enumerate(ndimage.find_objects(lb), 1):
            area = (sl[0].stop - sl[0].start) * (sl[1].stop - sl[1].start)
            if cnt[i] >= 6 and cnt[i] / area < 0.35 or cnt[i] >= 6 and min(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) <= 2:
                stroke[lb == i] = True  # long and thin, or sparse in its box: a line, not a blob
    dot = (size == 1).mean()
    tiny, small, mid, big = (((size >= lo) & (size < hi)).mean() for lo, hi in ((2, 4), (4, 32), (32, 256), (256, 1 << 30)))
    h, w = (s // 8 * 8 for s in key.shape)
    blk = key[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(h // 8, w // 8, 64)
    detail = 1 - np.mean([np.unique(b, return_counts=True)[1].max() for b in blk.reshape(-1, 64)]) / 64
    return np.array([edge, outline, ramp, dot, stroke.mean(), tiny, small, mid, big, detail], float)


def _split_runs(E, brk):
    """run length per edge along E's rows, a run split where an edge is missing or at a corner in BRK (corner x sits
    between edge x-1 and edge x)"""
    out = np.zeros(E.shape, int)
    for r in range(E.shape[0]):
        x, row, b = 0, E[r], brk[r]
        while x < len(row):
            if row[x]:
                s = x
                x += 1
                while x < len(row) and row[x] and not b[x]:
                    x += 1
                out[r, s:x] = x - s
            else:
                x += 1
    return out


def _run_lengths(E, rl):
    out, x = [], 0
    for row, e in zip(rl, E):
        x = 0
        while x < len(row):
            if e[x]:
                out.append(row[x])
                x += row[x]
            else:
                x += 1
    return np.array(out, int)


STROKE = ("edges_px", "turn", "junction", "dangling", "zigzag", "run_mean", "run1", "run2", "run3", "run4-7", "run8+")


def stroke_feats_links(lk, v):
    """(G, G, >=2) right / down links and their valid mask -> one row of STROKE: the borders (cut links between inside
    pixels) as edges on the pixel-corner lattice. turn = turning corners over pass-through ones, zigzag = turns whose
    two edges both run one edge long, run* = the share of border length in straight runs of that length
    (probes/palette/stroke_stats.py, 2026-11-22: A turns 0.42 against real 0.49, a critic on these reads 0.74)"""
    G0, G1 = lk.shape[:2]
    H, V = np.zeros((G0 + 1, G1 + 1), bool), np.zeros((G0 + 1, G1 + 1), bool)
    H[1:, :G1] = v[..., 1] & ~lk[..., 1]  # the down link (y,x)-(y+1,x) cut: an edge on corner row y+1
    V[:G0, 1:] = v[..., 0] & ~lk[..., 0]  # the right link cut: an edge on corner column x+1
    nh = H.astype(int) + np.pad(H, ((0, 0), (1, 0)))[:, :-1]
    nv = V.astype(int) + np.pad(V, ((1, 0), (0, 0)))[:-1]
    deg = nh + nv
    rh, rv = _split_runs(H, nv > 0), _split_runs(V.T, (nh > 0).T).T
    turn = (nh == 1) & (nv == 1)
    hr = np.where(H, rh, 0)
    vr = np.where(V, rv, 0)
    hrun = np.maximum(hr, np.pad(hr, ((0, 0), (1, 0)))[:, :-1])
    vrun = np.maximum(vr, np.pad(vr, ((1, 0), (0, 0)))[:-1])
    lens = np.concatenate([_run_lengths(H, rh), _run_lengths(V.T, rv.T)])
    tot = max(lens.sum(), 1)
    share = [lens[(lens >= a) & (lens < b)].sum() / tot for a, b in ((1, 2), (2, 3), (3, 4), (4, 8), (8, 1 << 30))]
    return np.array([(H.sum() + V.sum()) / max(v.any(-1).sum(), 1), turn.sum() / max((deg == 2).sum(), 1),
                     (deg >= 3).sum() / max((deg >= 2).sum(), 1), (deg == 1).sum() / max((deg >= 1).sum(), 1),
                     (turn & (hrun == 1) & (vrun == 1)).sum() / max(turn.sum(), 1), lens.mean() if len(lens) else 0.0,
                     *share], float)


def stroke_feats(rgb):
    """(h, w, 3) uint8 -> stroke_feats_links on the image's own links: a link joins two neighbours of one exact colour"""
    key = (rgb[..., 0].astype(np.int64) << 16) | (rgb[..., 1].astype(np.int64) << 8) | rgb[..., 2]
    lk, v = np.zeros(key.shape + (2,), bool), np.zeros(key.shape + (2,), bool)
    lk[:, :-1, 0], v[:, :-1, 0] = key[:, :-1] == key[:, 1:], True
    lk[:-1, :, 1], v[:-1, :, 1] = key[:-1] == key[1:], True
    return stroke_feats_links(lk, v)


def colour_feats(im):
    """per image: 12-bin chroma-weighted hue histogram, mean |dL| and |dchroma-hue| across unlike neighbours, log colour
    count, value range, mean saturation x value (probes/palette/b_colour_read.py)"""
    from matplotlib.colors import rgb_to_hsv
    f = np.asarray(im)[..., :3].astype(np.float64) / 255
    h = rgb_to_hsv(f).reshape(-1, 3)
    w = h[:, 1] * h[:, 2]
    hist = np.histogram(h[:, 0], 12, (0, 1), weights=w)[0] / max(w.sum(), 1e-6)
    lum = f @ [0.299, 0.587, 0.114]
    dl, dc = [], []
    for a, b in ((f[:, 1:], f[:, :-1]), (f[1:], f[:-1])):
        diff = (a != b).any(-1)
        la, lb = a @ [0.299, 0.587, 0.114], b @ [0.299, 0.587, 0.114]
        dl.append(np.abs(la - lb)[diff]); dc.append(np.abs((a - la[..., None]) - (b - lb[..., None])).sum(-1)[diff])
    dl, dc = np.concatenate(dl), np.concatenate(dc)
    nc = len(np.unique(f.reshape(-1, 3), axis=0))
    return np.r_[hist, dl.mean() if len(dl) else 0, dc.mean() if len(dc) else 0, np.log(nc), np.ptp(lum), w.mean()]


def colour_auc(reals, ims):
    """a 5-fold logistic critic on colour_feats: DINO FD barely sees a wrong hue (part 16's colour_blind_probe.py).
    Reals against reals read 0.564"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.array([colour_feats(x) for x in list(reals) + list(ims)])
    y = np.r_[np.zeros(len(reals)), np.ones(len(ims))]
    p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)), X, y, cv=5,
                          method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def pixel_auc(fake, real, dev, steps=300, seed=0):
    """the pixel critic: ImageNet ConvNeXt-T fine-tuned on the raw pixels at 2x NEAREST, 5 folds with draw j and real j
    in one fold, flips and right-angle turns only (probes/gen_metrics.strong_auc). Both sides are zero-padded to the
    largest size; each draw has its own real's size, so the padding is no tell. ~80 s on the card for 256 + 256"""
    import timm
    import torch
    from sklearn.metrics import roc_auc_score
    F_ = torch.nn.functional
    H, W = (max(a.shape[i] for a in [*fake, *real]) for i in (0, 1))
    pad = lambda a: np.pad(np.asarray(a)[..., :3], ((0, H - a.shape[0]), (0, W - a.shape[1]), (0, 0)))  # noqa: E731
    g = torch.Generator().manual_seed(seed)
    X = torch.from_numpy(np.stack([pad(a) for a in fake + real])).permute(0, 3, 1, 2)
    y = torch.cat([torch.ones(len(fake)), torch.zeros(len(real))])
    grp = np.r_[np.arange(len(fake)), np.arange(len(real))]
    fold = np.random.default_rng(seed).permutation(grp.max() + 1)[grp] % 5
    score, bf = np.zeros(len(y)), dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev != "cpu")
    for f in range(5):
        torch.manual_seed(seed + f)
        m = timm.create_model("convnext_tiny", pretrained=True, num_classes=1).to(dev)
        c = m.pretrained_cfg
        mean, std = (torch.tensor(v, device=dev)[:, None, None] for v in (c["mean"], c["std"]))
        fwd = lambda x: m((x.float().to(dev).repeat_interleave(2, 2).repeat_interleave(2, 3) / 255 - mean) / std)[:, 0]  # noqa: E731
        opt = torch.optim.AdamW(m.parameters(), 1e-4, weight_decay=0.05)
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        m.train()
        with torch.enable_grad():  # evals run under no_grad (pad.gen.harness); this probe trains
            for _ in range(steps):
                i = torch.from_numpy(tr[torch.randint(len(tr), (32,), generator=g).numpy()])
                x = torch.rot90(X[i], int(torch.randint(4, (1,), generator=g)), (2, 3))
                if torch.rand(1, generator=g) < 0.5:
                    x = x.flip(3)
                with torch.autocast(**bf):
                    o = fwd(x)
                loss = F_.binary_cross_entropy_with_logits(o.float(), y[i].to(dev))  # BCE refuses autocast
                opt.zero_grad()
                loss.backward()
                opt.step()
        m.eval()
        with torch.no_grad(), torch.autocast(**bf):
            score[te] = torch.cat([fwd(X[torch.from_numpy(c_)]).float().cpu() for c_ in np.array_split(te, 4)]).numpy()
        del m, opt
    if dev != "cpu":
        torch.cuda.empty_cache()
    return float(roc_auc_score(y.numpy(), score))


class _Clip:
    """CLIP B/32 image features and DINOv3's CLS beside its mean patch, at the suite's resize (integer NEAREST past 224,
    then bilinear to 224)"""

    def __init__(s, dev):
        import torch
        from transformers import AutoModel, CLIPModel
        from pad.util import amp_dtype
        s.dev, s.dt = dev, amp_dtype(dev)  # fp16 on a T4: its bf16 is emulated, 10x slower
        s.m = CLIPModel.from_pretrained(CLIP, dtype=s.dt).to(dev).eval().requires_grad_(False)
        s.d = AutoModel.from_pretrained(DINO3, dtype=s.dt).to(dev).eval().requires_grad_(False)
        s.dsk = 1 + getattr(s.d.config, "num_register_tokens", 0)
        t = lambda v: torch.tensor(v, device=dev)[:, None, None]  # noqa: E731
        s.mean, s.std = t([0.48145466, 0.4578275, 0.40821073]), t([0.26862954, 0.26130258, 0.27577711])
        s.dmean, s.dstd = t([0.485, 0.456, 0.406]), t([0.229, 0.224, 0.225])

    def __call__(s, ims, dino=False):
        import torch
        F_ = torch.nn.functional
        out = []
        with torch.no_grad():
            for i in range(0, len(ims), 32):
                x = []
                for a in ims[i:i + 32]:
                    a = torch.from_numpy(np.ascontiguousarray(np.asarray(a)[..., :3])).to(s.dev).permute(2, 0, 1)[None].float() / 255
                    k = -(-224 // max(a.shape[-2:]))
                    x.append(F_.interpolate(a.repeat_interleave(k, 2).repeat_interleave(k, 3), size=(224, 224),
                                            mode="bilinear", antialias=True))
                x = torch.cat(x)
                if dino:
                    hs = s.d(pixel_values=((x - s.dmean) / s.dstd).to(s.dt)).last_hidden_state.float()
                    out.append(torch.cat([hs[:, 0], hs[:, s.dsk:].mean(1)], 1).cpu().numpy())
                    continue
                f = s.m.get_image_features(pixel_values=((x - s.mean) / s.std).to(s.dt))
                out.append((f if torch.is_tensor(f) else f.pooler_output).float().cpu().numpy())
        return np.concatenate(out)


class Judges:
    def __init__(s, reals, dev, real_f=None, pixel=True):
        """REALS [(h, w, 3) uint8]; REAL_F their structure_feats, if already computed; PIXEL runs the ~80 s pixel critic"""
        from sklearn.decomposition import PCA

        from pad.gen import reward
        from pad.gen.evaluate import Reference, pixel_stats
        s.reals, s.dev, s.pixel_stats, s.pixel = reals, dev, pixel_stats, pixel
        s.f, s.clip = reward.Feats(dev), _Clip(dev)
        s.ref = Reference(reals)
        s.D = s._dino(reals)
        s.pca = PCA(32, random_state=0).fit(s.D)
        s.Z = s.pca.transform(s.D)
        s.H = cooc(reals)
        s.C = s.clip(reals)
        s.cpca = PCA(32, random_state=0).fit(s.C)
        s.CZ = s.cpca.transform(s.C)
        s.CD = s.clip(reals, dino=True)
        s.real_f = np.stack([structure_feats(np.asarray(a)[..., :3]) for a in reals]) if real_f is None else real_f
        s.real_s = np.stack([stroke_feats(np.asarray(a)[..., :3]) for a in reals])

    def _dino(s, ims):
        import torch
        D = []
        with torch.no_grad():
            for i in range(0, len(ims), 32):
                D.append(s.f([torch.from_numpy(np.ascontiguousarray(x[..., :3])).permute(2, 0, 1).float().to(s.dev) / 127.5 - 1
                              for x in ims[i:i + 32]])[1].cpu().numpy())
        return np.concatenate(D)

    def __call__(s, ims):
        """IMS one (h, w, 3) uint8 draw per real, in the reals' order -> {metric: value}"""
        from sklearn.metrics import roc_auc_score

        from pad.gen.evaluate import STATS
        ims = [np.asarray(a)[..., :3] for a in ims]
        D = s._dino(ims)
        P = np.array([s.pixel_stats(a) for a in ims])
        gap = (np.median(P, 0) - s.ref.med) / s.ref.iqr
        lab = np.r_[np.ones(len(ims)), np.zeros(len(s.reals))]
        grp = np.r_[np.arange(len(ims)), np.arange(len(s.reals))]
        dd = c2st(np.r_[D, s.D], lab, grp)
        ci, di = s.clip(ims), s.clip(ims, dino=True)
        out = {"dino_fd32": fd(s.pca.transform(D), s.Z), "clip_fd32": fd(s.cpca.transform(ci), s.CZ),
               "struct_auc": round(probe_auc(s.real_f, np.stack([structure_feats(a) for a in ims]), 1.0, 2000), 3),
               "stroke_auc": round(probe_auc(s.real_s, np.stack([stroke_feats(a) for a in ims]), 1.0, 2000), 3),
               "stat_gap": float(np.abs(gap).max()), "lone1": lone1(ims),
               "clip_probe": probe_auc(s.C, ci, 0.01, 3000), "dino_probe": probe_auc(s.CD, di, 0.01, 3000),
               "clip_probe_g": probe_auc(s.C, ci, 0.01, 3000, paired=True),
               "dino_probe_g": probe_auc(s.CD, di, 0.01, 3000, paired=True),
               "named_auc": float(roc_auc_score(lab, c2st(np.r_[P, s.ref.X], lab, grp))),
               "cooc_tv": float(0.5 * np.abs(cooc(ims) - s.H).sum()),
               "dino_margin": float(dd[lab == 1].mean() - dd[lab == 0].mean()),
               "worst_stat": STATS[int(np.abs(gap).argmax())], "colour_auc": colour_auc(s.reals, ims)}
        if s.pixel:
            out["pixel_auc"] = pixel_auc(ims, list(s.reals), s.dev)
        return out


class Heads:
    """The store's heads on SigLIP2's image vector, on draws, from one embedding each (emb_image's: alpha dropped,
    clear pixels black, as convert("RGB") leaves most of them, § 14eo):
      taste   the owner's 1-5 score: pad.pref's inverse-frequency-weighted ridge on every scored card, refit once and
              cached at PATH (MAE 0.576 held out by family, § 14fu); the target is 4 and over
      reject  P(a person throws it away) from reject v5's vector-only head (`frozen()["vec"]`): the full gate also
              reads source, file and upload metadata a draw does not have, and the vector head alone matched it
              (§ 14es). Rank correlation with taste -0.62 on 15,828 gated images: the bottom, where taste ranks the top
      pix     medium's P(pixel art), the corpus gate's head; 0.12 with taste
    Yardsticks, not rewards: a linear head on one vector is easy to game when optimised against."""

    def __init__(s, dev, path="scratchpad/pref_head.pkl"):
        import os
        import pickle

        from pad import medium, reject
        from pad.gen.siglip import Sig
        if not os.path.exists(path):
            from pad import db, pref
            X, y, _, _ = pref.data(db.connect())
            got = (pref.model().fit(X, y, ridgecv__sample_weight=pref.weights(y)),
                   np.asarray(medium.load(medium.models()[-1])["text"], np.float32))
            with open(path, "wb") as f:
                pickle.dump(got, f)
        with open(path, "rb") as f:
            s.mdl, s.text = pickle.load(f)
        fz = reject.frozen()
        s.vec, s.med = fz["vec"], medium.load(fz["medium"])
        s.sig, s.dev = Sig(dev), dev

    def __call__(s, rgbas):
        """[(h, w, 4) or (h, w, 3) uint8] -> {taste, reject, pix: (n,), vec: (n, 1152) unit SigLIP2}"""
        import torch

        from pad import medium
        V = []
        for a in rgbas:
            a = np.asarray(a)
            rgb = (a[..., :3] * (a[..., 3:] >= 128)).astype(np.float32) if a.shape[-1] == 4 else a.astype(np.float32)
            x = torch.from_numpy(rgb).permute(2, 0, 1).to(s.dev) / 127.5 - 1
            V.append(s.sig.vec(x, False).cpu().numpy())
        V = np.stack(V)
        return {"taste": np.clip(s.mdl.predict(np.hstack([V @ s.text.T, V])), 1, 5),
                "reject": s.vec.predict_proba(V)[:, 1], "pix": medium.predict(s.med, V)[0], "vec": V}

    @staticmethod
    def summary(h, pre=""):
        """-> the metrics a read reports: mean taste, share >= 4, share a person would reject, mean P(pixel art)"""
        return {f"{pre}taste_mean": float(h["taste"].mean()), f"{pre}taste_ge4": float((h["taste"] >= 4).mean()),
                f"{pre}reject": float((h["reject"] >= 0.5).mean()), f"{pre}pix": float(h["pix"].mean())}
