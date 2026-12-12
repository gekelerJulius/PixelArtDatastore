"""todo/190 gate 3: is a critic on the generator's own noised features (O3, LADD) a direction towards the data?

The critic is a linear head on frozen Turbo trunk tokens (blocks CAP) of x_t = (1 - t) x + t eps at t in TS. It is
fitted on N_REAL training reals (the reward pickle) against Turbo's finished scene128 draws, with TEST and a fifth of
the draws held out. Its image logit is the mean over patch tokens, so canvas size is no tell. On the 8 TEST draws:
d = grad_x of that logit, averaged over N_EPS noises, pooled to the native grid. probes/dmd_dataward.judge then steps,
re-finishes and scores exactly as for O1, so the two tables read the same columns. LADD's claim is that the noise
hides the fine texture P4 games; the hf share and the lo4 row say whether it did.
Caveat: the judge head was fitted on the same 2,048 reals (against the student's draws, in SigLIP's features).
  ./gpu-job.sh o3ward env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/o3_dataward.py"""
import os
import pickle
import time

import numpy as np
import torch
import torch.nn.functional as F

from pad.gen import iris
from probes import dmd_dataward as dw

OUT = os.environ.get("OUT", "scratchpad/o3_dataward")
N_REAL = int(os.environ.get("N_REAL", "400"))
CAP = (6, 12)      # an early and a middle block: the fine structure has to survive to here to be judged at all
N_TOK = 256        # tokens kept per (image, t) for the fit; the head is per-token, so this is plenty of rows
N_EPS = int(os.environ.get("N_EPS", "4"))
# One caption for every image, when set. The first run used each image's own: reals carry their stored captions,
# draws the short scene prompts, the trunk's tokens are caption-conditioned, and the critic scored AUC 1.000 even
# at t 0.7 - so it may have read the caption, not the image.
ONE_CAP = os.environ.get("ONE_CAP", "")
K = dw.K
TS = dw.TS
TEST = dw.TEST


class Stop(Exception):
    """raised after the last captured block: the rest of the trunk and the pixel stage are never read"""


def main():
    iris.DIR = "scratchpad/iris/turbo"
    z = np.load(dw.DRAWS, allow_pickle=True)
    import json
    caps = [p[0] if isinstance(p, list) else p for p in json.load(open(dw.PROMPTS))]
    fakes = [np.asarray(a)[..., :3] for a in z["pal"]]
    fcap = [caps[int(j[0])] for j in z["jobs"]]
    reals = pickle.load(open("scratchpad/eam_reward/reals.pkl", "rb"))
    pick = np.random.default_rng(0).permutation(len(reals))[:N_REAL]
    rims, rcap = [reals[i][1][..., :3] for i in pick], [reals[i][2] for i in pick]
    del reals

    cfg = iris.config()
    enc = iris.encoder(cfg)
    toks = iris.real_tokens(enc, rcap + fcap) if not ONE_CAP else iris.real_tokens(enc, [ONE_CAP]) * (N_REAL + len(fakes))
    del enc
    torch.cuda.empty_cache()
    rtok, ftok = toks[:N_REAL], toks[N_REAL:]
    model = iris.load(cfg, "int8")
    got = {}
    for b in CAP:
        model.blocks[b - 1].register_forward_hook(lambda m, a, o, b=b: got.__setitem__(b, o[0]))

    armed = [False]

    def stop(*_):
        # once per forward: under activation checkpointing the backward re-runs this block, and must not raise there
        if armed[0]:
            armed[0] = False
            raise Stop
    model.blocks[max(CAP) - 1].register_forward_hook(stop)

    def feats(x, t, y):
        """-> (tokens, len(CAP) * 2560) features of x_t; x (1, 3, H, W) display, keeps its graph if x has one"""
        got.clear()
        armed[0] = True
        try:
            iris.forward(model, x, torch.tensor([t], device="cuda"), y.cuda())
        except Stop:
            pass
        return torch.cat([got[b][0] for b in CAP], -1)

    # features for the fit: every real, every non-TEST draw; held-out reals and draws give the critic's AUC
    hold_f = set(TEST) | set(range(4, 128, 16)) | set(range(8, 128, 16))  # 24 draws
    rows, g, t0 = [], torch.Generator("cuda").manual_seed(0), time.time()
    with torch.no_grad():
        for kind, ims, tk in (("r", rims, rtok), ("f", fakes, ftok)):
            for i, a in enumerate(ims):
                x = iris.up(a, K)
                for t in TS:
                    e = torch.randn(x.shape, generator=g, device="cuda")
                    f = feats((1 - t) * x + t * e, t, tk[i])
                    keep = torch.randperm(len(f), generator=g, device="cuda")[:N_TOK]
                    rows.append((kind, i, t, f[keep].half().cpu()))
                if i % 50 == 49:
                    print(f"feats {kind} {i + 1}/{len(ims)} {time.time() - t0:.0f}s", flush=True)

    def held(kind, i):
        return i in hold_f if kind == "f" else i >= int(0.9 * N_REAL)
    fit = [r for r in rows if not held(r[0], r[1])]
    X = torch.cat([r[3] for r in fit]).float()
    Y = torch.cat([torch.full((len(r[3]),), float(r[0] == "r")) for r in fit])
    mu, sd = X.mean(0), X.std(0) + 1e-3
    head = torch.nn.Linear(X.shape[1], 1).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    w = torch.where(Y > 0, 0.5 / Y.mean(), 0.5 / (1 - Y.mean()))  # 360 reals against 104 draws
    Xn = ((X - mu) / sd).half().cuda()  # fp32 would be ~7 GB beside the 3 GB trunk
    Y, w = Y.cuda(), w.cuda()
    for ep in range(4):
        for idx in torch.randperm(len(Xn), device="cuda").split(4096):
            loss = F.binary_cross_entropy_with_logits(head(Xn[idx].float())[:, 0], Y[idx], weight=w[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"head epoch {ep} loss {float(loss):.4f}", flush=True)
    del Xn
    mu, sd = mu.cuda(), sd.cuda()

    def logit(f):
        return head((f.float() - mu) / sd)[:, 0].mean()

    from sklearn.metrics import roc_auc_score
    with torch.no_grad():
        for t in TS:
            ho = [r for r in rows if r[2] == t and held(r[0], r[1])]
            s = [float(logit(r[3].cuda())) for r in ho]
            print(f"critic held-out AUC t{t}: {roc_auc_score([r[0] == 'r' for r in ho], s):.3f} "
                  f"({sum(r[0] == 'r' for r in ho)} reals, {sum(r[0] == 'f' for r in ho)} draws)", flush=True)
    del rows, X
    os.makedirs(OUT, exist_ok=True)
    torch.save({"head": head.state_dict(), "mu": mu, "sd": sd, "cap": CAP}, f"{OUT}/head.pt")

    # the gradient pass through 12 blocks at the largest rendition (496x496 -> 992 display) ran out of the 12 GB card
    # (the flag only acts in training mode; the top-level flag alone, as pad/gen/dg.py sets it)
    model.training, model.activation_checkpointing = True, "full"
    torch.cuda.empty_cache()
    out = {}
    evals = [np.asarray(a)[..., :3] for a in np.load(dw.EVAL_DRAWS, allow_pickle=True)["pal"]] if dw.EVAL_DRAWS else fakes
    for i in TEST:
        x0 = iris.up(evals[i], K)
        ds = {}
        for t in TS:
            acc = torch.zeros_like(x0)
            for k in range(N_EPS):
                e = torch.randn(x0.shape, generator=torch.Generator("cuda").manual_seed(1000 * i + k), device="cuda")
                x = x0.clone().requires_grad_(True)
                logit(feats((1 - t) * x + t * e, t, ftok[i])).backward()
                acc += x.grad
            ds[t] = F.avg_pool2d(acc / N_EPS, K)[0].cpu()
        out[i] = ds
        print(f"draw {i}: |d| by t " + " ".join(f"{t}:{float(d.pow(2).mean().sqrt()):.2e}" for t, d in ds.items()),
              flush=True)
    del model
    torch.cuda.empty_cache()
    if dw.EVAL_DRAWS:
        torch.save(out, f"{OUT}/dirs.pt")
        raise SystemExit("DIRS SAVED")
    dw.OUT = OUT
    dw.judge(fakes, fcap, out)
    print("O3 DATAWARD DONE")


if __name__ == "__main__":
    main()
