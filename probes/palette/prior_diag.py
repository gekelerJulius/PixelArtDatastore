# Is the scene prior's plan error a fit problem or a sampling problem? (owner, 2026-11-23, part 24.) Before a larger prior:
#   1. fit: the masked-diffusion bound (nats a token) on train and held windows, the same masks and full captions. A big
#      train-held gap is memorising (more scenes or regularisation, not size); none is under-fitting (size can help).
#   2. sampling: the same bound on the prior's own draws of the held windows. Draws scored worse than real windows mean
#      the sampler leaves the model's distribution (parallel commits), not the model; draws scored better mean the model
#      itself prefers them, so the busyness is learned.
# The bound: E over hide rates r of the hidden tokens' CE / r (the linear-schedule MDM ELBO), per window, palette and
# cells reported apart, on a fixed grid of r and fixed masks shared by every arm.
#   taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= [SCENE=scratchpad/scene_prior/cap] .venv/bin/python probes/palette/prior_diag.py
import os
import sys

import numpy as np

sys.path[:0] = [".", "probes/palette"]
RATES = np.linspace(0.05, 1.0, 12)


def bound(SP, net, pal, cells, geo, c, seed=7):
    """-> (palette, cell) bound in nats a token, per window (b,), each r's masks from one seed"""
    import torch
    from torch.nn import functional as Fn
    b = len(pal)
    on = torch.ones(b, dtype=torch.bool)
    tp, tc = torch.zeros(b), torch.zeros(b)
    for k, r in enumerate(RATES):
        g = torch.Generator().manual_seed(seed * 100 + k)
        hp = torch.rand(pal.shape, generator=g) < r
        hc = (torch.rand(cells.shape, generator=g) < r) & (cells != SP.PK)
        lp, lc = net(pal.masked_fill(hp, SP.PMASK), cells.masked_fill(hc, SP.CMASK), geo, c, on)
        ep = Fn.cross_entropy(lp.float().transpose(1, 2), pal, reduction="none") * hp
        ec = Fn.cross_entropy(lc.float().transpose(1, 2), cells.clamp(max=SP.PK - 1), reduction="none") * hc
        tp += ep.sum(1) / r
        tc += ec.sum(1) / r
    return (tp / len(RATES) / SP.NS).numpy(), (tc / len(RATES) / (cells != SP.PK).sum(1).clamp(min=1)).numpy()


def main():
    import torch
    import scene_prior as SP
    from plan_prior import plan_stats
    SCENE = os.environ.get("SCENE", "scratchpad/scene_prior/cap")
    torch.set_num_threads(12)
    S = SP.Data()
    KC = torch.from_numpy(np.load(f"{SCENE}/colour_k{SP.NK}.npy")).float()
    net = SP.SceneNet().eval()
    net.load_state_dict({k[7:]: v for k, v in torch.load(f"{SCENE}/best.pt", map_location="cpu")["ema"].items()
                         if k.startswith("module.")})
    rng = np.random.default_rng(0)
    held = np.flatnonzero(S.held)[:512]
    train = rng.choice(np.flatnonzero(~S.held), 512, replace=False)
    out = {}
    with torch.no_grad():
        for name, ix in (("train", train), ("held", held)):
            pal, cells, geo, c, _ = S.batch(ix, KC, "cpu", np.random.default_rng(5), full=True)
            out[name] = [bound(SP, net, pal[i:i + 128], cells[i:i + 128], geo[i:i + 128], c[i:i + 128])
                         for i in range(0, len(ix), 128)]
            if name == "held":
                hb = pal, cells, geo, c
        pal, cells, geo, c = hb
        on = torch.ones(len(held), dtype=torch.bool)
        for steps in (32, 256):
            dp, dc = (torch.cat(t) for t in zip(*[SP.draw(net, cells[i:i + 128], geo[i:i + 128], c[i:i + 128], on[i:i + 128],
                                                          seed=1, steps=steps) for i in range(0, len(held), 128)]))
            out[f"drawn {steps} steps"] = [bound(SP, net, dp[i:i + 128], dc[i:i + 128], geo[i:i + 128], c[i:i + 128])
                                           for i in range(0, len(held), 128)]
            print(f"drawn at {steps} steps: distinct codes {plan_stats(dc)[1]:.1f} (real {plan_stats(cells)[1]:.1f})", flush=True)
    print(f"bound, nats a token (mean +- 95% CI over {len(held)} windows; lower = the prior finds it likelier)")
    for name, parts in out.items():
        p, q = (np.concatenate(x) for x in zip(*parts))
        ci = lambda v: f"{v.mean():.3f} +- {1.96 * v.std() / np.sqrt(len(v)):.3f}"
        print(f"  {name:18s} palette {ci(p)}  cells {ci(q)}", flush=True)


if __name__ == "__main__":
    main()
