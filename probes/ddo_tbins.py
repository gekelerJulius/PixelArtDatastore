"""Where in t does a DDO round separate the student's samples from the reals? (todo 174, 2026-10-26)

DDO's fake term saturated on Iris by round 2 (past-ddo.md: d_fake -12 against d_real -1, so the gradient was MSE on
reals tethered to the reference), and the student's round 1 logged the same shape (d_fake ~ -7, d_real ~ -0.3). The
reading under test: the fakes are separable where pixel-level tells survive the noise, at low t, and the round spends
itself there, while the gap that matters is the layout at high t (Iris's layout to t 0.6 closes 89% of KID,
time-budget.md). This scores d = (err_ref - err) / tau per t on scene128's reals and on the reference's own deploy
draws (CFG 3), and the AUC with which d tells them apart. AUC near 0.5 at t >= 0.6 and high below says to rerun
DDO with T_FLOOR=0.6, drawn HI+LO@0.6 over the reference.

    env PYTHONPATH=. .venv/bin/python -m probes.ddo_tbins REF_CKPT NET_CKPT [FAKES_NPZ]
"""
import json
import os
import pickle
import sys

import numpy as np

TS = tuple(float(t) for t in os.environ["TS"].split(",")) if os.environ.get("TS") else (0.1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
K = 4  # noise draws per image and t: d's per-draw noise is what the AUC has to see through
TAU = 1e-3
N = int(os.environ.get("N", "128"))  # pictures per t; fewer is a smoke test


def main(ref_ck, net_ck, fakes="scratchpad/student_bench/w3_r/samples.npz"):
    import torch
    from sklearn.metrics import roc_auc_score

    from pad import util
    from probes import student as s
    from probes.student_swap import load
    torch.set_float32_matmul_precision("high")
    dev = util.device(fallback=False)
    prompts = json.load(open("scratchpad/scene128/prompts.json"))
    reals = [r[1] for r in pickle.load(open("scratchpad/scene128/data.pkl", "rb"))]
    fake = list(np.load(fakes, allow_pickle=True)["student"])
    tv, toff = s.text_cache([p[0] for p in prompts], "scratchpad/student_bench/swap_text")
    ref, _ = load(f"{ref_ck}:raw", dev)
    net, _ = load(f"{net_ck}:raw", dev)
    assert not s.REG, "a REG net needs its token's noise as well"
    g = torch.Generator(device=dev).manual_seed(0)

    def errs(a, y, t):
        """-> (ref err, net err) per noise draw on one picture at one t, the same z for both (student.loss_of)."""
        h, w = a.shape[:2]
        x0 = torch.zeros((K, 3, s.side(h), s.side(w)), device=dev)
        x0[:, :, :h, :w] = torch.from_numpy(a[..., :3]).to(dev).permute(2, 0, 1).float() / 127.5 - 1
        m = torch.zeros((K, 1, *x0.shape[2:]), device=dev)
        m[..., :h, :w] = 1
        eps = torch.randn(x0.shape, generator=g, device=dev)
        tt = torch.full((K,), t, device=dev)
        z = (1 - t) * x0 + t * eps
        yk, ym = y.expand(K, -1, -1), torch.ones((K, y.shape[1]), dtype=torch.bool, device=dev)
        out = []
        with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
            for n in (ref, net):
                xh = n(z, m, tt, yk, ym).float()
                e = ((z - xh) / max(t, s.T_MIN) - (eps - x0)) ** 2 * m
                out.append((e.sum((1, 2, 3)) / (3 * m.sum((1, 2, 3)))).cpu().numpy())
        return out

    print(f"{'t':>5s} {'d_real':>8s} {'d_fake':>8s} {'AUC(d)':>7s} {'AUC(ref err)':>13s}", flush=True)
    rep = {}
    for t in TS:
        dr, df, er, ef = [], [], [], []
        for k, (cap, _, _) in enumerate(prompts[:N]):
            y = torch.from_numpy(np.asarray(tv[toff[k]:toff[k + 1]], np.float32))[None].to(dev).to(torch.bfloat16)
            (r0, r1), (f0, f1) = errs(reals[k], y, t), errs(fake[k], y, t)
            # one number per picture: the mean over its draws, so the AUC is over pictures and not over noise
            dr.append(((r0 - r1) / TAU).mean()), df.append(((f0 - f1) / TAU).mean())
            er.append(r0.mean()), ef.append(f0.mean())
        lab = np.r_[np.ones(len(dr)), np.zeros(len(df))]
        # d is the net's "this is real" score; ref err alone says how far the reference already tells them apart
        a_d, a_e = roc_auc_score(lab, np.r_[dr, df]), roc_auc_score(lab, np.r_[er, ef])
        rep[t] = {"d_real": float(np.mean(dr)), "d_fake": float(np.mean(df)), "auc_d": a_d, "auc_ref_err": a_e}
        print(f"{t:5.2f} {np.mean(dr):8.2f} {np.mean(df):8.2f} {a_d:7.3f} {a_e:13.3f}", flush=True)
    print(json.dumps({"ref": ref_ck, "net": net_ck, "fakes": fakes, "by_t": rep}))


if __name__ == "__main__":
    main(*sys.argv[1:])
