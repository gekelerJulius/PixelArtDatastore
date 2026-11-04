"""Does the critic's gradient survive the palette snap and finish? The trainer hands the critics' gradient to the model's
pre-palette x0 (`sol.soft`) as if the snap and finish were the identity (straight-through). If a step along it does not
survive them, the pull moves nothing. Per draw: the critic's gradient g on the finished image, soft' = soft + eps g,
re-snap on the draw's own palette, re-finish, and compare the critic's realised logit change with the linear one
(eps |g|^2). Also the share of pixels whose colour changed.

  GPU, once:   python probes/snap_efficacy.py gen LORA.pt OUT.npz [N]       (needs the card: stop the run first)
  CPU, after:  taskset -c 8-19 env PAD_DEVICE=cpu python probes/snap_efficacy.py test CRIT.pt OUT.npz"""
import sys

import numpy as np

PROMPTS = "scratchpad/scene128_retr/prompts.json"
EPS = (0.05, 0.2, 0.8)   # in units of (1 / |g|_inf) x 2 levels: the largest pixel step is EPS x 2/255 x 255 / ... see test()


def gen(lora, out, n=24, m=1):
    import torch
    import torch.nn.functional as F

    from pad.gen import config, draw, iris
    from pad.gen.finish import finish, hold_dither
    from pad.gen.palette import budget
    from pad.gen.solver import guide, make
    d = config.load("pad/gen/recipes/deploy.toml", config.Draw)
    s, k = d.sampler, d.k
    caps, sizes = draw.prompts(PROMPTS)
    pick = list(range(0, len(caps), len(caps) // n))[:n]
    cfg = iris.config()
    enc = iris.encoder(cfg)
    y, ym = draw._encode(enc, caps + [c.rsplit("\n\n", 1)[0] for c in caps])
    (y, ys), (ym, yms) = y.chunk(2), ym.chunk(2)
    nl = enc.null("")
    ny, nm = nl.embeddings.cuda().to(torch.bfloat16), nl.mask.cuda()
    del enc, nl
    torch.cuda.empty_cache()
    ck = torch.load(lora)
    model = iris.add_lora(iris.load(cfg, d.quant), iris.rank_of(ck["lora"]),
                          {a: v.to(torch.bfloat16) for a, v in ck["lora"].items()}).to(torch.bfloat16).eval()
    rec = {"soft": [], "pal": [], "fin": [], "cap": []}
    for i, (p, j) in enumerate((p, j) for p in pick for j in range(m)):  # m seeds a prompt, consecutive in the output
        nh, nw = sizes[p]
        z = torch.randn(1, 3, nh * k, nw * k, generator=torch.Generator("cuda").manual_seed(p + 1000 * j), device="cuda")
        cond, mask = y[[p]].cuda(), ym[[p]].cuda()

        def fn(x, tm, yy, mask=mask, p=p):
            def fwd(x, tm, yy, m):
                return model(x.to(torch.bfloat16), tm, yy, y_mask=m).x.float()
            if x.shape[0] == 1:
                return fwd(x, tm, yy, mask)
            v = fwd(torch.cat([x, x[1:]]), torch.cat([tm, tm[1:]]), torch.cat([yy, ys[[p]].cuda()]),
                    torch.cat([nm.expand(1, -1), mask, yms[[p]].cuda()]))
            g = guide(*v.chunk(3), s)
            return torch.cat([g, g])
        sol = make(fn, s, k, budget(caps[p], s), None)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            x = sol.rollout(z, cond, ny.expand(1, *ny.shape[1:])).float()
        raw = ((F.avg_pool2d(x, k).clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()[0]
        rec["soft"].append(sol.soft[0].cpu().numpy())
        rec["pal"].append(sol.pal[0].detach().cpu().numpy())
        rec["fin"].append(finish(raw, s, hold_dither(caps[p], s)))
        rec["cap"].append(caps[p])
        print(f"{i + 1}/{len(pick) * m}", flush=True)
    o = draw.stack  # ragged canvases: an object array filled by element, np.array(dtype=object) cannot
    np.savez(out, soft=o(rec["soft"]), pal=o(rec["pal"]), fin=o(rec["fin"]), cap=np.array(rec["cap"]))


def test(crit, path):
    import torch
    torch.set_num_threads(12)
    import contextlib
    torch.autocast = lambda *a, **k: contextlib.nullcontext()  # DNNL has no bf16 backward on this CPU: fp32 here
    torch.nn.Module.cuda = lambda self, *a: self
    import pad.gen.critics as C
    from pad.gen import config
    from pad.gen.colour import from_oklab, nearest
    from pad.gen.finish import finish, hold_dither
    from pad.gen.siglip import Sig
    C.Sig = lambda dev: Sig("cpu")
    t = config.load("pad/gen/recipes/duo6.toml", config.Train)
    d = config.load("pad/gen/recipes/deploy.toml", config.Draw)
    ck = torch.load(crit, weights_only=False)
    cr = C.Critics(t, ck["state"])
    cr.disc.load_state_dict(ck["disc"])
    cr.sig.m.float()
    z = np.load(path, allow_pickle=True)
    rng = np.random.default_rng(0)
    from pad.gen.colour import oklab
    res = {}
    for soft, pal, fin, cap in zip(z["soft"], z["pal"], z["fin"], z["cap"]):
        soft, pal = torch.from_numpy(soft).float(), torch.from_numpy(pal).float()[None]

        def recon(step):  # the trainer's own route from x0 to the critic's image: snap on the draw's palette, finish
            s2 = soft if step is None else soft + step
            flat = oklab(s2.permute(1, 2, 0).reshape(1, -1, 3))
            sn = from_oklab(nearest(flat, pal)).reshape(*s2.permute(1, 2, 0).shape)
            u8 = ((sn.clamp(-1, 1) + 1) * 127.5).round().byte().numpy()
            return finish(u8, d.sampler, hold_dither(cap, d.sampler))

        def logit(u8, name, grad=False):
            x = (torch.from_numpy(np.ascontiguousarray(u8)).permute(2, 0, 1).float() / 127.5 - 1).requires_grad_(grad)
            lg = cr.sig_logit([x], grad)[0] if name == "sig" else cr.pix_logit(cr.pix_crops([x], np.random.default_rng(0), 8)).mean()
            return lg, x
        base = recon(None)
        for name in ("sig", "pix"):
            lg, x = logit(base, name, True)
            g, = torch.autograd.grad(lg, x)
            l0 = float(lg)
            res.setdefault((name, "recon vs saved draw"), []).append((0.0, l0 - float(logit(fin, name)[0]), float((base != fin).any(-1).mean())))
            for e in EPS:
                    step = (e * gs / gs.abs().max()).detach()
                    u8 = recon(step)
                    res.setdefault((name, f"{e} tau {tau}"), []).append((float((step * g).sum()), float(logit(u8, name)[0]) - l0,
                                                                         float((u8 != base).any(-1).mean())))
            for e in EPS:
                step = (e * g / g.abs().max()).detach()   # the biggest pixel moves e, in the [-1, 1] range
                u8 = recon(step)
                xb = (torch.from_numpy(np.ascontiguousarray(base)).permute(2, 0, 1).float() / 127.5 - 1) + step
                lg2, _ = logit(((xb.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy(), name)  # no snap, no finish
                res.setdefault((name, f"{e} no-snap"), []).append((float((step * g).sum()), float(lg2) - l0, 0.0))
                res.setdefault((name, e), []).append((float((step * g).sum()), float(logit(u8, name)[0]) - l0,
                                                      float((u8 != base).any(-1).mean())))
    for (name, e), v in res.items():
        v = np.array(v)
        print(f"{name} step {e}  predicted dlogit {v[:, 0].mean():+.3f}  realised {v[:, 1].mean():+.3f} "
              f"(share of draws that improved {np.mean(v[:, 1] > 0):.2f})  pixels changed {v[:, 2].mean():.3f}")


if __name__ == "__main__":
    {"gen": lambda: gen(sys.argv[2], sys.argv[3], *map(int, sys.argv[4:6])), "test": lambda: test(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
