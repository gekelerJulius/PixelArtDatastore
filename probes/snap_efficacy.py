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


def gen(lora, out, n=24):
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
    y, ym = draw._encode(enc, [caps[p] for p in pick] + [caps[p].rsplit("\n\n", 1)[0] for p in pick])
    (y, ys), (ym, yms) = y.chunk(2), ym.chunk(2)
    nl = enc.null("")
    ny, nm = nl.embeddings.cuda().to(torch.bfloat16), nl.mask.cuda()
    del enc, nl
    torch.cuda.empty_cache()
    ck = torch.load(lora)
    model = iris.add_lora(iris.load(cfg, d.quant), iris.rank_of(ck["lora"]),
                          {a: v.to(torch.bfloat16) for a, v in ck["lora"].items()}).to(torch.bfloat16).eval()
    rec = {"soft": [], "pal": [], "fin": [], "cap": []}
    for i, p in enumerate(pick):
        nh, nw = sizes[p]
        z = torch.randn(1, 3, nh * k, nw * k, generator=torch.Generator("cuda").manual_seed(p), device="cuda")

        def fn(x, tm, yy, i=i):
            def fwd(x, tm, yy, m):
                return model(x.to(torch.bfloat16), tm, yy, y_mask=m).x.float()
            if x.shape[0] == 1:
                return fwd(x, tm, yy, ym[i:i + 1].cuda())
            v = fwd(torch.cat([x, x[1:]]), torch.cat([tm, tm[1:]]), torch.cat([yy, ys[i:i + 1].cuda()]),
                    torch.cat([nm, ym[i:i + 1].cuda(), yms[i:i + 1].cuda()]))
            g = guide(*v.chunk(3), s)
            return torch.cat([g, g])
        sol = make(fn, s, k, budget(caps[p], s), None)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            x = sol.rollout(z, ym[i:i + 1].new_zeros(1, 1).cuda(), ny).float()  # cond is unused by fn
        hard = F.avg_pool2d(x, k)[0]
        rec["soft"].append(sol.soft[0].cpu().numpy())
        rec["pal"].append(sol.pal[0].cpu().numpy())
        rec["fin"].append(finish(((hard.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy(), s,
                                 hold_dither(caps[p], s)))
        rec["cap"].append(caps[p])
        print(f"{i + 1}/{len(pick)}", flush=True)
    o = lambda v: np.array(v, dtype=object)  # noqa: E731
    np.savez(out, soft=o(rec["soft"]), pal=o(rec["pal"]), fin=o(rec["fin"]), cap=o(rec["cap"]))


def test(crit, path):
    import torch
    torch.set_num_threads(12)
    ac = torch.autocast
    torch.autocast = lambda *a, **k: ac("cpu", torch.bfloat16)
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
    z = np.load(path, allow_pickle=True)
    rng = np.random.default_rng(0)
    res = {}
    for soft, pal, fin, cap in zip(z["soft"], z["pal"], z["fin"], z["cap"]):
        def logits(u8):
            x = torch.from_numpy(np.ascontiguousarray(u8)).permute(2, 0, 1).float() / 127.5 - 1
            return {"sig": cr.sig_logit([x], False)[0], "pix": cr.pix_logit(cr.pix_crops([x], np.random.default_rng(0), 8)).mean()}, x
        for name in ("sig", "pix"):
            x = (torch.from_numpy(fin).permute(2, 0, 1).float() / 127.5 - 1).requires_grad_(True)
            lg = cr.sig_logit([x], False)[0] if name == "sig" else cr.pix_logit(cr.pix_crops([x], np.random.default_rng(0), 8)).mean()
            g, = torch.autograd.grad(lg, x)
            l0 = float(lg)
            for e in EPS:
                step = e * g / g.abs().max()   # the biggest pixel moves e (in the [-1, 1] range)
                s2 = torch.from_numpy(soft).float() + step.detach()
                from pad.gen.colour import oklab
                flat = oklab(s2.permute(1, 2, 0).reshape(1, -1, 3))
                snapped = from_oklab(nearest(flat, torch.from_numpy(pal).float()[None])).reshape(*s2.permute(1, 2, 0).shape)
                u8 = ((snapped.clamp(-1, 1) + 1) * 127.5).round().byte().numpy()
                u8 = finish(u8, d.sampler, hold_dither(cap, d.sampler))
                l1 = float(logits(u8)[0][name])
                res.setdefault((name, e), []).append((float((step * g).sum()), l1 - l0, float((u8 != fin).any(-1).mean())))
    for (name, e), v in res.items():
        v = np.array(v)
        print(f"{name} step {e:4.2f}  predicted dlogit {v[:, 0].mean():+.3f}  realised {v[:, 1].mean():+.3f} "
              f"(share of draws that improved {np.mean(v[:, 1] > 0):.2f})  pixels changed {v[:, 2].mean():.3f}")


if __name__ == "__main__":
    {"gen": lambda: gen(sys.argv[2], sys.argv[3], *map(int, sys.argv[4:5])), "test": lambda: test(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
