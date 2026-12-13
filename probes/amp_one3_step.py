"""one3_pyr8's training step at full size on synthetic batches, under util.amp_dtype (fp16 + GradScaler on a T4):
the step rate and that the loss stays finite and falls, before a T4 is trusted with the real run. Random weights and
random codes, so it checks the mechanics and the rate, not fp16's range on trained weights.

    on a Colab T4, from a clone of the repo: python -m probes.amp_one3_step
    env -u PYTHONPATH .venv/bin/python -m probes.amp_one3_step [steps]
"""
import sys
import time

import numpy as np
import torch
from torch import nn

from pad.gen import config
from pad.gen import one3 as O
from pad.util import amp_dtype


def synth(b, a, g):
    m = torch.randint(0, 16, (b, O.C, O.C), generator=g)
    m[:, :, 96:] = O.PAD
    pal = torch.randint(0, 256, (b, O.K, 3), generator=g)
    pal[:, 16:] = O.NONE
    sides = [2 ** i for i in range(len(a.pyr))]
    plan = [torch.randint(0, k, (b, s, s), generator=g) for k, s in zip(a.pyr, sides)]
    plan.append(torch.randint(0, a.pk, (b, O.P, O.P), generator=g))
    return m, pal, torch.randn(b, O.SIG, generator=g), torch.full((b,), 3.0), torch.rand(b, 4, generator=g), plan


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def main(steps=60):
    dev = "cuda" if torch.cuda.is_available() else "cpu"  # cpu: a smoke test of the code, no rate
    r = config.load("pad/gen/recipes/one3_pyr8.toml", O.Train, [])
    a, amp = r.arch, amp_dtype(dev)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(0)
    net = O.Net(a).to(dev)
    net.grad_ckpt = 12
    opt = torch.optim.AdamW(net.parameters(), r.lr, betas=r.betas, weight_decay=r.wd, fused=dev == "cuda")
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda" and amp == torch.float16)
    g, rng = torch.Generator().manual_seed(0), np.random.default_rng(0)
    print(torch.cuda.get_device_name() if dev == "cuda" else "cpu", "amp", amp, "batch", r.batch, flush=True)
    los, t0 = [], None
    for i in range(steps):
        if i == min(5, steps - 1):
            sync(dev)
            t0 = time.time()
        m, pal, sig, taste, geo, plan = (x.to(dev) if torch.is_tensor(x) else [p.to(dev) for p in x]
                                         for x in synth(r.batch, a, g))
        x, palx, planx, use = O.hide(m, pal, rng, r.rp, r.pe, plan, r.pp, a.pk, a.pyr, a.pyr_w, a.pal_w, r.phase_a,
                                     r.pal_joint, r.front)
        with torch.autocast(dev, amp, enabled=dev == "cuda"):
            sc = None
            if a.soft and rng.random() < r.self_cond:
                with torch.no_grad():
                    sc = O.soft(*net(x, palx, sig, taste, geo, planx), x, palx, planx, O.allowed(pal))
            lo, _ = O.loss(net, m, pal, x, palx, sig, taste, geo, plan=plan, planx=planx, use=use, lvw=r.lvw, sc=sc)
        opt.zero_grad(set_to_none=True)
        scaler.scale(lo).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), r.clip)
        scaler.step(opt)
        scaler.update()
        los.append(lo.item())
    sync(dev)
    dt = (time.time() - t0) / max(1, steps - 5)
    peak = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0
    print(f"{dt:.3f} s/step, peak {peak:.1f} GiB, "
          f"scale {scaler.get_scale() if scaler.is_enabled() else 'off'}", flush=True)
    print("loss first 5", np.round(los[:5], 3), "last 5", np.round(los[-5:], 3),
          "finite", bool(np.isfinite(los).all()), flush=True)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
