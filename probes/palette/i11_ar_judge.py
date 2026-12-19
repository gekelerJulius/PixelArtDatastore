"""I11 (idea-survey 03, gate G3): is arl1's exact likelihood a judge of hold1's draws? An AR often scores well and
samples badly (exposure bias hits the draw, not the likelihood), so arl1 may know hold1's tell though its own draws
read 15.6 DINO. On pick7's cached bench draws (8 hold1 draws a window, painted by ddo_b2) it reads:
  * the AUC of arl1's per-token NLL as a draw-vs-real classifier (each draw against the bench reals, on real plans);
  * the NLL pick in each window's best-of-8, read by the judges beside pick7's control (draw 0) and its RGB pick;
  * how often the NLL pick is the RGB critic's pick (chance 1/8).
Gate: AUC > 0.8 and a pick that pays make arl1 an energy for I13 and a reward term for I14.

    env -u PYTHONPATH HF_HUB_OFFLINE=1 .venv/bin/python -m probes.palette.i11_ar_judge [OUT] [AR.pt] [POOL]
"""
import json
import os
import pickle
import sys

import numpy as np


def main(out="scratchpad/i11", ar="scratchpad/arl1/best.pt", pool="scratchpad/pick7"):
    import torch
    from PIL import Image
    from sklearn.metrics import roc_auc_score
    from pad.gen import harness, tokens as T
    from pad.gen.edgecol import arlink as R, eval as E, nets as N
    from pad.gen.judges import Judges
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(out, exist_ok=True)
    net, _ = E.load_net(ar, dev)
    bench = E.load_bench(dev)
    C = np.load(f"{pool}/draws.npz")
    K, NB = C["bm"].shape[:2]
    btk, bpl = bench["btk"][:NB], bench["bpl"][:NB]
    v = R.tokens(N.valid(btk, 4))
    ok, w, cnt = R.allowed(v), (v > 0).float(), N.ncol(btk) if net.arch.cnt else None

    def nll(lk):  # (NB, G, G, 4) links on the bench windows -> (NB,) arl1's mean nats a token, loss(per=True) on any links
        t = R.tokens(torch.as_tensor(lk, device=dev))
        o = []
        with torch.no_grad(), torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            for i in range(0, NB, 32):
                lo = net(t[i:i + 32], btk[i:i + 32] != N.OUTT, bpl[i:i + 32], None if cnt is None else cnt[i:i + 32])
                lo = lo.float().masked_fill(~ok[i:i + 32], float("-inf"))
                ce = torch.nn.functional.cross_entropy(lo.permute(0, 3, 1, 2), t[i:i + 32], reduction="none")
                o.append(((ce * w[i:i + 32]).sum((1, 2)) / w[i:i + 32].sum((1, 2)).clamp(min=1)).cpu())
        return torch.cat(o).numpy()

    real = nll(N.alinks(btk, 4))
    S = np.stack([nll(C["blk"][k]) for k in range(K)])  # (K, NB), high = less likely
    aucs = [float(roc_auc_score(np.r_[np.ones(NB), np.zeros(NB)], np.r_[S[k], real])) for k in range(K)]
    pick, rgb = S.argmin(0), pickle.load(open(f"{pool}/rgb_best.pkl", "rb"))["pick"]
    res = {"real_nll": float(real.mean()), "draw_nll": float(S.mean()), "auc": float(np.mean(aucs)),
           "auc_sd": float(np.std(aucs)), "agree_rgb": float((pick == rgb).mean()),
           "paired_win": float((S < real[None]).mean())}  # share of draws arl1 finds likelier than their own real
    print(json.dumps(res), flush=True)
    J = Judges(bench["reals"][:NB], dev, real_f=bench["real_f"][:NB])
    fill = lambda k, j: np.asarray(T.fill(C["bm"][k, j, :J.reals[j].shape[0], :J.reals[j].shape[1]].astype(np.uint8),  # noqa: E731
                                          bench["own"][j]))[..., :3].astype(np.uint8)
    keys = ("dino_fd32", "clip_fd32", "struct_auc", "stroke_auc", "stat_gap", "lone1", "pixel_auc")
    sheet = {"real": bench["reals"][:harness.SHEET_ROWS]}
    for arm, p in (("control", np.zeros(NB, int)), ("nll_best", pick), ("nll_worst", S.argmax(0))):
        ims = [fill(p[j], j) for j in range(NB)]
        m = J(ims)
        res[arm] = {k: float(m[k]) for k in keys if k in m}
        print(f"{arm:9s} " + "  ".join(f"{k} {m[k]:.3f}" for k in keys if k in m), flush=True)
        sheet[arm] = ims[:harness.SHEET_ROWS]
    json.dump(res, open(f"{out}/metrics.json", "w"), indent=1)
    Image.fromarray(harness.tile(sheet)).save(f"{out}/sheet.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
