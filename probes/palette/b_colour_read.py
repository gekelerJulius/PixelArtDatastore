# Region B's colour read (owner 2026-11-21): B assigns colours, and DINO FD barely sees a wrong hue (part 16's
# colour_blind_probe.py), so B checkpoints are read on colour-sensitive critics, on the CPU, with no training data:
#   held per-region colour CE / accuracy on the 256 bench windows' real links, a share of their regions hidden;
#   B's draw on the real links (plan arm, as mdm.train's eval): CLIP FD, struct AUC, the colour stats' gaps, and a
#   colour critic (5-fold logistic AUC on per-image hue histogram, neighbour contrast, colour count, value range).
# DINO FD is printed as a guard. A ckpt named INIT is the warm start (pixel B in region B's net), i.e. step 0.
# usage (queue_breg2.sh's env, CUDA_VISIBLE_DEVICES= ): b_colour_read.py ck.pt|INIT ... [-- dump.pkl ...]
import os
import sys

import numpy as np
import torch
from torch import nn

os.environ.setdefault("DSTEPS", "16")
sys.path[:0] = [".", "scratchpad", os.path.dirname(os.path.abspath(__file__))]
import b_region as BR  # noqa: E402
import mdm  # noqa: E402


def colour_feats(im):
    """per image: 12-bin chroma-weighted hue histogram, mean |dL| and |dchroma-hue| across unlike neighbours,
    log colour count, value range"""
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
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    X = np.array([colour_feats(x) for x in list(reals) + list(ims)])
    y = np.r_[np.zeros(len(reals)), np.ones(len(ims))]
    p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)), X, y, cv=5,
                          method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def load_net(path):
    net = BR.Net()
    if path == "INIT":  # mdm.train's warm start: the pixel B's EMA, new stem inputs zero
        sd = {k[7:]: v for k, v in torch.load(os.environ["INIT"], map_location="cpu")["ema"].items() if k.startswith("module.")}
        w = net.stem.weight.data.clone().zero_(); w[:, :sd["stem.weight"].shape[1]] = sd["stem.weight"]; sd["stem.weight"] = w
        net.load_state_dict(sd, strict=False)  # region B's new candidate inputs keep their init, as in training
    else:
        ck = torch.load(path, map_location="cpu")
        net.load_state_dict({k[7:]: v for k, v in ck["ema"].items() if k.startswith("module.")})
        print(f"{path}: step {ck['step']}, {ck['t'] / 60:.0f} train-min", flush=True)
    return net.eval()


@torch.no_grad()
def held(net, btk, bpv, bpl, rate):
    """b_region.loss at a fixed hide rate, plus accuracy: one term a hidden region"""
    g = torch.Generator().manual_seed(1)
    ce, acc, n = 0.0, 0.0, 0
    for i in range(0, len(btk), 64):
        m, pv, pl = btk[i:i + 64], bpv[i:i + 64], bpl[i:i + 64]
        ins = m != BR.OUTT
        R = BR.regions(BR.links4(m), ins, g)
        hid = R["isreg"] & (torch.rand(len(R["size"]), generator=g) < rate)
        q = hid.nonzero()[:, 0]
        tcol = torch.zeros(len(R["size"]), dtype=torch.long)
        tcol[R["gl"][ins]] = m[ins]
        lo = net(m, pv, ~hid[R["gl"]], mdm.used(m), pl, R, q).float()
        ce += float(nn.functional.cross_entropy(lo, tcol[q], reduction="sum")); acc += float((lo.argmax(-1) == tcol[q]).sum()); n += len(q)
    return ce / n, acc / n


def main():
    sys.path[:0] = [".", "scratchpad"]  # as mdm.train: b_region put probes/palette first, whose l2_ar / g10e_flow are old
    import l2_ar as L2
    import l4_ar as L4
    import g10e_flow as F
    import tok as T
    import pickle
    from pad.gen.evaluate import Reference
    args = sys.argv[1:]
    cks, dumps = (args[:args.index("--")], args[args.index("--") + 1:]) if "--" in args else (args, [])
    dev = "cpu"
    # the bench and its real plans exactly as mdm.train builds them (lines 175-193)
    import json
    from pad.gen.colour import from_oklab
    G, OUTT = mdm.G, mdm.OUTT
    b, _ = L2.bench(dev)
    reals = [np.asarray(v.convert("RGB") if hasattr(v, "convert") else v)[..., :3] for v in b["real"]]
    clip, ref = L4.Clip(dev, reals), Reference(reals)
    dino = F.Dino(dev)
    KC = nn.functional.normalize(torch.from_numpy(np.load(os.environ["PLAN_K"])).float(), dim=-1)
    data_ = {r_[0]: r_[1] for r_ in pickle.load(open(f"{F.G.BENCH}/data.pkl", "rb"))}
    btk = np.full((len(reals), G, G), OUTT, np.int64)
    for j, i in enumerate(json.load(open(F.G.BENCH_IDS))):
        h, w = data_[i].shape[:2]
        ch, cw = min(h, G) // 2 * 2, min(w, G) // 2 * 2
        y, x = (h - ch) // 2, (w - cw) // 2
        btk[j, :ch, :cw] = T.tokens(np.ascontiguousarray(data_[i][..., :3]))[0][y:y + ch, x:x + cw]
    bins = b["ins"].repeat_interleave(2, 1).repeat_interleave(2, 2)
    btk = torch.where(bins, torch.from_numpy(btk), OUTT)
    bpv = b["pv"][..., 1:].float()

    def plan(tk, ins, pv):
        lab = pv[torch.arange(len(tk))[:, None, None], tk.clamp(max=OUTT - 1)]
        im = torch.where(ins[..., None], (from_oklab(lab) + 1) / 2, 0.5).permute(0, 3, 1, 2)
        c = (nn.functional.normalize(dino(im).float(), dim=-1) @ KC.T).argmax(-1).view(-1, 16, 16)
        return torch.where(nn.functional.avg_pool2d(ins[:, None].float(), G // 16)[:, 0] > 0.5, c, mdm.PK)
    with torch.no_grad():
        bpl = torch.cat([plan(btk[i:i + 64], bins[i:i + 64], bpv[i:i + 64]) for i in range(0, len(btk), 64)])
    ball = mdm.used(btk)

    half = np.random.default_rng(0).permutation(len(reals))
    print(f"real vs real (halves): colour critic AUC {colour_auc([reals[i] for i in half[:128]], [reals[i] for i in half[128:]]):.3f}; "
          f"floors (queue119, n 256): dino_fd32 3.55, clip_fd32 1.21", flush=True)
    COL = ("log_colours", "Lrange", "chroma", "pal_gap", "dither", "soft")

    def read(name, ims):
        s = b["suite"].cheap(ims)[0]
        g = ref.gap(ims)
        cp, dp = clip.probe(ims)
        print(f"{name}: clip_fd32 {clip.fd(ims):.3f}  colour_auc {colour_auc(reals, ims):.3f}  struct_auc "
              f"{F.struct_auc(ims, b['real_f']):.3f}  clip_probe {cp:.3f}  stat_gap {s['stat_gap']:.3f}  | guard dino_fd32 "
              f"{s['dino_fd32']:.3f} dino_probe {dp:.3f}\n    gaps " + "  ".join(f"{k} {g[k]:+.3f}" for k in COL), flush=True)

    for p in cks:
        if p == "REAL":  # the real tokens through the same crop and fill: the encoding's own floor for every stat
            tk = btk.numpy()
            read("REAL tokens", [T.fill(tk[j, :r_.shape[0], :r_.shape[1]].astype(np.uint8), b["own"][j]) for j, r_ in enumerate(reals)])
            continue
        net = load_net(p)
        print(f"{p}: held CE / acc at 10/50/90% hidden " + "  ".join(
            "{:.4f} / {:.3f}".format(*held(net, btk, bpv, bpl, r)) for r in (0.1, 0.5, 0.9)), flush=True)
        for seed in (0, 100):
            dm = torch.cat([BR.draw(net, bpv[i:i + 64], bins[i:i + 64], ball[i:i + 64], bpl[i:i + 64], seed=seed + i,
                                    lk=BR.links4(btk[i:i + 64])) for i in range(0, len(btk), 64)]).numpy()
            ims = [T.fill(dm[j, :r_.shape[0], :r_.shape[1]].astype(np.uint8), b["own"][j]) for j, r_ in enumerate(reals)]
            read(f"  {os.path.basename(p)} draw seed {seed}", ims)
    for p in dumps:
        read(os.path.basename(p), [np.asarray(x)[..., :3] for x in pickle.load(open(p, "rb"))["draw"]])


if __name__ == "__main__":
    main()
