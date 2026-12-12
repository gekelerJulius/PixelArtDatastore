"""T4 (idea-survey 08), style spread: do A's draws mix line conventions inside one window (H4) where reals keep one?

A small CNN learns, contrastively, which 32 x 32 quadrants of the link map come from the same real training window
(two different quadrants of a window are a positive pair, so no pixel is shared). Its input is the links and the
inside mask, so colour, which B adds, cannot carry the match. Then, on the 256-window bench, each window's four
quadrant embeddings give a within-window style similarity: real links against hold1's drawn links on the same plans
(seeds 100-800, ddo_b2, revise 0.3). Paired per window, draw minus real.

Controls: the same windows with two quadrants taken from another real window (positive control: mixing must show),
and the same-window top-1 retrieval rate among all bench quadrants, which is free of the cosine's scale.

    taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= PAD_DEVICE=cpu .venv/bin/python -m probes.palette.t4_style
"""
import glob
import json
import os
import time

import numpy as np

OUT = "scratchpad/t4_style"
STEPS, BS, TAU = 3000, 256, 0.1
DRAWS = ["scratchpad/lsd1/read/0_*/", "scratchpad/base2/read/7666_*/", "scratchpad/hold1/read2/*/"]
Q = [(0, 0), (0, 32), (32, 0), (32, 32)]


def net():
    from torch import nn
    c = lambda i, o, s: [nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.GELU()]
    return nn.Sequential(*c(5, 64, 1), *c(64, 128, 2), *c(128, 128, 1), *c(128, 256, 2), *c(256, 256, 2),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 128))


def feats(lk, ins):
    """(b, 64, 64, 4) links, (b, 64, 64) inside -> (b, 4 quadrants, 5, 32, 32) float"""
    import torch
    x = torch.cat([torch.as_tensor(lk, dtype=torch.float32), torch.as_tensor(ins, dtype=torch.float32)[..., None]], -1)
    x = x.permute(0, 3, 1, 2)
    return torch.stack([x[:, :, y:y + 32, z:z + 32] for y, z in Q], 1)


def train():
    import torch
    from pad.gen.edgecol import nets as N
    from pad.gen.edgecol.data import Maps, canvas, split
    os.makedirs(OUT, exist_ok=True)
    maps = Maps("scratchpad/s64b")
    _, pool = split("scratchpad/s64b")
    pool = pool[(maps.ix[pool, 2] >= 64) & (maps.ix[pool, 3] >= 64)]  # full windows: every quadrant is inside
    rng, m = np.random.default_rng(0), net()
    # lr 1e-3 collapsed every embedding to one point (loss stuck at ln 256, 2026-11-29); 3e-4 with a warmup learns
    opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 200))
    step, t_save, t0, losses = 0, time.time(), time.time(), []
    if os.path.exists(f"{OUT}/last.pt"):
        ck = torch.load(f"{OUT}/last.pt", weights_only=False)
        m.load_state_dict(ck["net"]), opt.load_state_dict(ck["opt"])
        sch.last_epoch = ck["step"]
        step, rng = ck["step"], np.random.default_rng(ck["step"])
    save = lambda: torch.save({"net": m.state_dict(), "opt": opt.state_dict(), "step": step}, f"{OUT}/last.pt")
    while step < STEPS and not os.path.exists(f"{OUT}/stop"):
        tk, ins, _ = canvas([maps[i] for i in rng.choice(pool, BS)], rng)
        tk = torch.from_numpy(np.where(ins, tk, N.OUTT))
        f = feats(N.alinks(tk, 4), ins)
        a, b = rng.integers(4, size=BS), rng.integers(1, 4, size=BS)
        za = torch.nn.functional.normalize(m(f[np.arange(BS), a]), dim=-1)
        zb = torch.nn.functional.normalize(m(f[np.arange(BS), (a + b) % 4]), dim=-1)
        lo = za @ zb.T / TAU
        y = torch.arange(BS)
        loss = (torch.nn.functional.cross_entropy(lo, y) + torch.nn.functional.cross_entropy(lo.T, y)) / 2
        opt.zero_grad(), loss.backward(), opt.step(), sch.step()
        losses.append(loss.item())
        step += 1
        if step % 100 == 0:
            print(f"step {step} loss {np.mean(losses[-100:]):.3f} top1 {(lo.argmax(1) == y).float().mean():.3f} "
                  f"{time.time() - t0:.0f}s", flush=True)
        if step == 500 and np.mean(losses[-100:]) > np.log(BS) - 0.05:
            raise SystemExit("collapsed: the loss is still at chance at step 500")
        if time.time() - t_save > 1800:  # the 30-minute clock
            save(), (t_save := time.time())
    save()
    return m.eval()


def embed(m, lk, ins):
    import torch
    with torch.no_grad():
        f = feats(lk, ins)
        return torch.nn.functional.normalize(m(f.flatten(0, 1)), dim=-1).view(len(lk), 4, -1).numpy()


def read(m):
    v = np.load(glob.glob(DRAWS[-1])[0] + "links.npz")
    ins = v["valid"].any(-1)
    full = np.flatnonzero(np.array([all(ins[j, y:y + 32, z:z + 32].mean() > 0.9 for y, z in Q) for j in range(len(ins))]))
    ins = ins[full]

    def within(e):  # the mean cosine over a window's six quadrant pairs
        s = np.einsum("bik,bjk->bij", e, e)
        return s[:, np.triu_indices(4, 1)[0], np.triu_indices(4, 1)[1]].mean(1)

    def retrieval(e):  # each quadrant's nearest other quadrant: from its own window?
        f = e.reshape(-1, e.shape[-1])
        s = f @ f.T
        np.fill_diagonal(s, -9)
        return (s.argmax(1) // 4 == np.arange(len(f)) // 4).mean()

    real = v["real"][full]
    er = embed(m, real, ins)
    sw = np.roll(np.arange(len(full)), 1)  # positive control: quadrants 1 and 2 from the next window
    mix = real.copy()
    for y, z in Q[1:3]:
        mix[:, y:y + 32, z:z + 32] = real[sw, y:y + 32, z:z + 32]
    em = embed(m, mix, ins)
    res = {"n": int(len(full)), "real": float(within(er).mean()), "real_top1": float(retrieval(er)),
           "mix_minus_real": float((within(em) - within(er)).mean()), "seeds": {}}
    print(f"{len(full)} full windows; real within {res['real']:.3f}, top1 {res['real_top1']:.3f}; "
          f"mixed-real minus real {res['mix_minus_real']:+.3f}", flush=True)
    for d in sorted(sum((glob.glob(p) for p in DRAWS), [])):
        seed = json.load(open(d + "spec.json"))["spec"]["seed"]
        if not 100 <= seed <= 800:
            continue
        z = np.load(d + "links.npz")
        assert (z["real"][full] == real).all(), "the draws' bench is this bench"
        ed = embed(m, z["drawn"][full], ins)
        dd = within(ed) - within(er)
        res["seeds"][seed] = {"within": float(within(ed).mean()), "diff": float(dd.mean()),
                              "diff_se": float(dd.std(ddof=1) / len(dd) ** 0.5), "top1": float(retrieval(ed))}
        print(f"seed {seed}: within {within(ed).mean():.3f}  draw - real {dd.mean():+.3f} +- {res['seeds'][seed]['diff_se']:.3f}"
              f"  top1 {res['seeds'][seed]['top1']:.3f}", flush=True)
    d = np.array([s["diff"] for s in res["seeds"].values()])
    t = np.array([s["top1"] for s in res["seeds"].values()])
    res["mean_diff"], res["mean_diff_se"] = float(d.mean()), float(d.std(ddof=1) / len(d) ** 0.5)
    res["mean_top1"] = float(t.mean())
    print(f"mean over {len(d)} seeds: draw - real {d.mean():+.4f} +- {res['mean_diff_se']:.4f}; top1 {t.mean():.3f} "
          f"against real {res['real_top1']:.3f}", flush=True)
    json.dump(res, open(f"{OUT}/result.json", "w"), indent=1)


def main():
    import torch
    torch.set_num_threads(12)
    torch.manual_seed(0)
    read(train())


if __name__ == "__main__":
    main()
