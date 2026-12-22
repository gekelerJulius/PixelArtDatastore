"""one3's training step and eval draw, timed under the speed levers (owner 2026-12-11: train and evaluate as fast as the
card allows). Each config runs WARM steps, then STEPS timed ones, on the real data path (Data.batch on the card,
hide, loss, backward, AdamW, EMA), and reports s a step, rows/s, peak VRAM and the card's mean utilisation over the
timed steps. --draw times one draw of --draw-batch bench rows instead, a config a ';'-separated Draw spec ('eval':
EVAL_DRAW).

    .venv/bin/python probes/palette/one3_speed.py [--configs ckpt,nockpt,...] [--steps 40] [--draw]
config words, joined by '+': ckpt (grad checkpointing; ckptN the first N blocks), b48 (batch), compile (torch.compile the net), fused (AdamW)
"""
import argparse
import sys
import threading
import time

import numpy as np

sys.path[:0] = ["."]


def util_sampler(stop, out):
    import subprocess
    p = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-lms", "200"],
                         stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        out.append(float(line))
        if stop.is_set():
            break
    p.kill()


def main():
    import torch
    from torch import nn
    from pad.gen import config
    from pad.gen import one3 as O
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", default="pad/gen/recipes/one3_pyr.toml")
    ap.add_argument("--configs", default="ckpt,nockpt")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--warm", type=int, default=15)
    ap.add_argument("--draw", action="store_true")
    ap.add_argument("--draw-batch", type=int, default=32)
    ap.add_argument("--compile-draw", action="store_true")
    a = ap.parse_args()
    r = config.load(a.recipe, O.Train, [])
    torch.set_float32_matmul_precision("high")
    dev = "cuda"
    D = O.Data(r.data, dev, r.rej, plan=True, pyr=r.arch.pyr, pk=r.arch.pk)
    ar = r.arch
    if a.draw:
        net = O.Net(ar).to(dev).eval()
        if a.compile_draw:
            net = torch.compile(net, dynamic=False)
            net.arch = ar
            net.levels = net._orig_mod.levels
        rows = O.bench(D)[:a.draw_batch]
        m, pal, sig, taste, geo, plan = D.batch(rows, np.random.default_rng(0), flip=False)
        size = torch.from_numpy(D.ix[rows][:, 2:4]).to(dev)
        for spec in a.configs.split(";"):
            s = O.parse_draw(spec if spec != "eval" else O.EVAL_DRAW, pe=r.pe, pp=r.pp)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                O.draw(net, sig, taste, geo, size, s, seed=0)
                torch.cuda.synchronize()
                t0 = time.time()
                O.draw(net, sig, taste, geo, size, s, seed=1)
                torch.cuda.synchronize()
            print(f"draw '{spec}': {time.time() - t0:.2f} s for {len(rows)} rows"
                  + (" (compiled)" if a.compile_draw else ""), flush=True)
        return
    for cfg in a.configs.split(","):
        w = set(cfg.split("+"))
        torch.manual_seed(0)
        net = O.Net(ar).to(dev)
        ck = [x for x in w if x.startswith("ckpt")]
        net.grad_ckpt = (True if ck[0] == "ckpt" else int(ck[0][4:])) if ck else False
        fwd = torch.compile(net) if "compile" in w else net
        ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(r.ema))
        opt = torch.optim.AdamW(net.parameters(), r.lr, betas=r.betas, weight_decay=r.wd, fused="fused" in w)
        bs = 48 if "b48" in w else 64 if "b64" in w else r.batch
        torch.cuda.reset_peak_memory_stats()

        def step(i):
            rng = np.random.default_rng(i)
            rows = rng.choice(D.pool, bs)
            m, pal, sig, taste, geo, plan = D.batch(rows, rng)
            x, palx, planx, use = O.hide(m, pal, rng, r.rp, r.pe, plan, r.pp, ar.pk, ar.pyr, ar.pyr_w, ar.pal_w,
                                         r.phase_a, r.pal_joint)
            with torch.autocast(dev, torch.bfloat16):
                lo, _ = O.loss(fwd, m, pal, x, palx, sig, taste, geo, plan=plan, planx=planx, use=use)
            opt.zero_grad(set_to_none=True)
            lo.backward()
            nn.utils.clip_grad_norm_(net.parameters(), r.clip)
            opt.step()
            ema.update_parameters(net)

        try:
            for i in range(a.warm):
                step(i)
            torch.cuda.synchronize()
            u, stop = [], threading.Event()
            th = threading.Thread(target=util_sampler, args=(stop, u))
            th.start()
            t0 = time.time()
            for i in range(a.steps):
                step(a.warm + i)
            torch.cuda.synchronize()
            dt = (time.time() - t0) / a.steps
            stop.set()
            th.join()
            print(f"{cfg:<24} batch {bs}: {dt:.3f} s/step  {bs / dt:6.1f} rows/s  peak "
                  f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB  util {np.mean(u):.0f}%", flush=True)
        except torch.OutOfMemoryError:
            print(f"{cfg:<24} batch {bs}: out of memory", flush=True)
        del net, ema, opt, fwd
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
