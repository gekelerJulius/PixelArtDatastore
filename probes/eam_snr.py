"""todo/186's kill-gate before the run: is an EAM step's direction the reward's, or noise and projection drift?

At init the policy is the teacher, so the regression target differs from v by (a) the self-flow-matching residual
(1-t)^2/D (eps - x1 - v), zero-mean noise apart from what the projected x1 teaches, and (b) the reward term, 0.2-1%
of the target's norm (the 16-x1 smokes). Per (x1, t) the LoRA gradient is split into g_rew (the reward term's
share; the target is linear in it) and g_rest, each sketched to a fixed random 1/64 of the coordinates.

Reports: |mean g_rew| against the per-sample noise, so N* = samples per step for the reward's direction to stand
one sigma above the step's noise; the split-half cosine of g_rew (does the reward agree with itself across x1?);
cos(mean g_rew, mean g_rest) (does the drift fight the reward?); and the between/within-x1 noise split with the
timed rollout and per-t costs, which give the n_t that minimises noise per second (the t-reuse question).

  ./gpu-job.sh eamsnr env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/eam_snr.py HEAD [N_PROMPTS] [N_T]"""
import json
import sys
import time

import numpy as np


def main(head, n_p=8, n_t=4, frac=64, seed=0):
    import torch

    from pad.gen import config, eam, iris
    from pad.gen.distill import Teacher
    from pad.gen.draw import prompts
    from pad.gen.eam_train import Reward, t_pairs
    from pad.gen.palette import budget
    from pad.gen.solver import guide, make
    e = config.load("pad/gen/recipes/eam.toml", config.Eam)
    s, k = e.sampler, e.k
    caps, sizes = prompts(e.prompts)
    E = torch.from_numpy(np.load(e.text)).float().cuda()
    pick = np.random.default_rng(seed).choice(len(caps), n_p, replace=False)
    cfg = iris.config()
    enc = iris.encoder(cfg, "cuda")
    ny = enc.null("").embeddings[0][enc.null("").mask[0].bool()].to(torch.bfloat16)
    ys = iris.real_tokens(enc, [caps[p] for p in pick])
    yns = iris.real_tokens(enc, [caps[p].rsplit("\n\n", 1)[0] for p in pick])
    del enc
    torch.cuda.empty_cache()
    sd = torch.load(e.warm)["lora"]
    model = iris.add_lora(iris.load(cfg, e.quant).cpu(), iris.rank_of(sd), sd).cuda()
    names = [n for n, p in model.named_parameters() if "lora_" in n]
    lora = [p for n, p in model.named_parameters() if "lora_" in n]
    for p in lora:
        p.data = p.data.float()
    model.activation_checkpointing = "full"
    model.train()
    teacher = Teacher(e, names, lora)
    reward = Reward(head)
    g = torch.Generator("cuda").manual_seed(seed)
    idx = [torch.randperm(p.numel(), device="cuda")[:max(1, p.numel() // frac)] for p in lora]

    def sketch():
        out = torch.cat([p.grad.flatten()[i] for p, i in zip(lora, idx)]).cpu()
        for p in lora:
            p.grad = None
        return out

    rows, t_roll, t_t = [], [], []
    for n, p in enumerate(pick):
        y, yn = ys[n].cuda(), yns[n].cuda()
        nh, nw = sizes[p]
        b = e.seeds
        z = torch.randn(b, 3, nh * k, nw * k, generator=g, device="cuda")

        def fn(x, tm, _, b=b, y=y, yn=yn):
            x, tt = x[:b], tm[:b] / 1000
            c = iris.forward(model, x, tt, y).float()
            if len(tm) > b:
                c = guide(iris.forward(model, x, tt, ny).float(), c, iris.forward(model, x, tt, yn).float(), s)
            return c if len(tm) == b else torch.cat([c, c])
        t0 = time.time()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            x1 = make(fn, s, k, budget(caps[p], s)).rollout(z, torch.zeros(b, 1, device="cuda"),
                                                             torch.zeros(b, 1, device="cuda")).float()
        r, gr, _, _ = reward(x1, k, E[p])
        torch.cuda.synchronize()
        t_roll.append((time.time() - t0) / b)
        for j in range(b):
            for tt in t_pairs(n_t, g, s.shift):
                t1 = time.time()
                tt = tt.view(1)
                x = x1[j:j + 1]
                eps = torch.randn(x.shape, generator=g, device="cuda")
                xt = (1 - tt) * x + tt * eps
                v_base = teacher.target(model, xt, tt, y, ny, yn)
                with torch.no_grad():
                    u, m = iris.forward(model, xt, tt, ny).float(), iris.forward(model, xt, tt, yn).float()
                    own = guide(u, iris.forward(model, xt, tt, y).float(), m, s) if e.self_v else None
                tgt, w = eam.target(v_base, x, eps, tt, gr[j:j + 1], e.lam, e.c, self_v=own)
                rest = eam.target(v_base, x, eps, tt, gr[j:j + 1], 0.0, e.c, self_v=own)[0]
                gs = []
                for part in (rest, tgt - rest):  # the target is linear: g(tgt) = g(rest) + g(rew)
                    c = iris.forward(model, xt, tt, y).float()
                    v = guide(u, c.detach(), m, s) if part is rest else 0
                    (w.view(-1, 1, 1, 1) * c * -(part - v) / s.style_cfg).sum().backward()
                    gs.append(sketch())
                torch.cuda.synchronize()
                t_t.append(time.time() - t1)
                rows.append((n * b + j, float(tt), r[j].item(), gs[0], gs[1]))
        print(f"prompt {n + 1}/{n_p} {nw}x{nh} r {r.mean():.3f} {t_roll[-1]:.1f}s/x1 rollout "
              f"{np.mean(t_t[-b * n_t:]):.1f}s/t", flush=True)

    ids = np.array([q[0] for q in rows])
    R = torch.stack([q[4] for q in rows]).double()   # reward share
    G = torch.stack([q[3] for q in rows]).double()   # the rest
    T = G + R
    sig = R.mean(0)
    noise = T.var(0).sum()                            # per-sample trace of the step's covariance
    xs = np.unique(ids)
    per = torch.stack([T[torch.from_numpy(ids == i)].mean(0) for i in xs])
    within = float(np.mean([T[torch.from_numpy(ids == i)].var(0).sum() for i in xs]))
    between = float(per.var(0).sum() - within / n_t)  # between-x1 variance of a single-t gradient's x1 mean
    rng = np.random.default_rng(seed)
    halves = []
    for _ in range(200):
        a = rng.permutation(xs)
        A, B = (R[torch.from_numpy(np.isin(ids, h))].mean(0) for h in (a[:len(a) // 2], a[len(a) // 2:]))
        halves.append(float(torch.nn.functional.cosine_similarity(A, B, dim=0)))
    cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a, b, dim=0))
    Rr, Tt = np.mean(t_roll), np.mean(t_t)
    m_opt = float(np.sqrt(max(within, 0) * Rr / max(between, 1e-30) / Tt))
    out = {"n_x1": len(xs), "n_t": n_t, "head": head, "frac": frac, "self_v": e.self_v,
           "sig_norm": float(sig.norm()), "rest_mean_norm": float(G.mean(0).norm()),
           "noise_per_sample": float(noise.sqrt()), "N_star": float(noise / sig.norm() ** 2),
           "N_star_drift": float(noise / G.mean(0).norm() ** 2),
           # the reward term's own noise: what N* is under eam.target's self_v, where the rest is 0 at init
           "N_star_reward": float(R.var(0).sum() / sig.norm() ** 2),
           "cos_rew_rest": cos(sig, G.mean(0)), "split_half_cos_rew": [float(np.percentile(halves, q)) for q in (5, 50, 95)],
           "var_between_x1": between, "var_within_x1": within, "s_rollout_per_x1": Rr, "s_per_t": Tt,
           "n_t_opt": m_opt, "r_mean": float(np.mean([q[2] for q in rows]))}
    print(json.dumps(out, indent=1), flush=True)
    with open(f"scratchpad/eam_snr_{n_p}x{n_t}{'_rb' if e.self_v else ''}.json", "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
