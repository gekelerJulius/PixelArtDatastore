"""Why does the SigLIP critic's gradient not predict its own logit (probes/snap_efficacy.py: +3.6 predicted, -0.13
realised at an L-inf step of 0.05 with no snap)? On the finished draws, a finite-difference check at L2 steps from
tiny to large: the realised logit change of a step along the plain gradient, along a smoothed gradient (mean over
K shifted+noised copies of the input, SmoothGrad), and along a random direction of the same length. If realised/predicted
goes to 1 as the step shrinks, the gradient is right and the critic is only very curved; if it does not, the
gradient is wrong.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu .venv/bin/python probes/sig_gradient.py CRIT.pt SNAP.npz [N]"""
import sys

import numpy as np

NAME = "sig"
STEPS = (0.01, 0.1, 0.5, 2.0, 8.0)  # L2 length of the step, on images of ~30k values in [-1, 1]
K = 8


def main(crit, path, n=8):
    global NAME
    import contextlib

    import torch
    torch.set_num_threads(12)
    torch.autocast = lambda *a, **k: contextlib.nullcontext()  # DNNL has no bf16 backward on this CPU: fp32 here
    torch.nn.Module.cuda = lambda self, *a: self
    import pad.gen.critics as C
    from pad.gen import config
    from pad.gen.siglip import Sig
    C.Sig = lambda dev: Sig("cpu")
    t = config.load("pad/gen/recipes/duo6.toml", config.Train)
    ck = torch.load(crit, weights_only=False)
    cr = C.Critics(t, ck["state"])
    cr.disc.load_state_dict(ck["disc"])
    cr.sig.m.float()
    z, g = np.load(path, allow_pickle=True), torch.Generator().manual_seed(0)
    for NAME in ("sig", "pix", "full", "col"):
        run(cr, torch, z, g, n)


def run(cr, torch, z, g, n):
    out = {k: [] for k in ("plain", "smooth", "random")}
    for fin in z["fin"][:int(n)]:
        x0 = torch.from_numpy(np.ascontiguousarray(fin[..., :3])).permute(2, 0, 1).float() / 127.5 - 1

        def lg(x, grad=False):  # fixed crops and flips per call, so a step is compared on the same view
            r = np.random.default_rng(0)
            if NAME == "sig":
                return cr.sig_logit([x], grad)[0]
            if NAME == "pix":
                return cr.pix_logit(cr.pix_crops([x], r, 8)).mean()
            return cr.full_logit([x], r)[0] if NAME == "full" else cr.col_logit([x])[0]

        def grad(x):
            x = x.clone().requires_grad_(True)
            lg(x, True).backward()
            return x.grad

        base = float(lg(x0))
        g1 = grad(x0)
        gs = torch.zeros_like(x0)
        for _ in range(K):  # a shift of up to 2 px and noise of 0.02: the input the critic should not care about
            dy, dx = (int(v) for v in torch.randint(-2, 3, (2,), generator=g))
            gs += torch.roll(grad(torch.roll(x0, (dy, dx), (1, 2)) + 0.02 * torch.randn(x0.shape, generator=g)), (-dy, -dx), (1, 2))
        r = torch.randn(x0.shape, generator=g)
        for name, d in (("plain", g1), ("smooth", gs), ("random", r)):
            u = d / d.norm()
            row = []
            for s in STEPS:
                row.append((float(lg(x0 + s * u)) - base, s * float((g1 * u).sum())))  # realised, linear in the plain gradient
            out[name].append(row)
    print(f"[{NAME}] {int(n)} draws; |plain grad|_2 mean {float(g1.norm()):.2f} (last draw). realised change in logit / plain-gradient"
          f" linear prediction, mean over draws, per L2 step {STEPS}:")
    for name, rows in out.items():
        a = np.array(rows)  # (draw, step, 2)
        print(f"{name:7s} realised " + " ".join(f"{v:+7.3f}" for v in a[..., 0].mean(0))
              + "   predicted-by-plain " + " ".join(f"{v:+7.3f}" for v in a[..., 1].mean(0))
              + "   share of draws that rose " + " ".join(f"{(a[:, i, 0] > 0).mean():.2f}" for i in range(len(STEPS))))


if __name__ == "__main__":
    main(*sys.argv[1:4])
