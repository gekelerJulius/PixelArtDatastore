"""Does the critic's gradient hold up when the step is taken in the space the draw lives in, a pixel's palette colour?
snap_efficacy.py (todo/180) found a continuous step of 0.8 worth +2.3 on pix with no snap and +0.2 through snap + finish:
the snap is an argmin, so a small move in x0 flips few pixels and the linear estimate has nothing to say about the
flips it does make. Here the step IS the flips: per pixel the first-order gain of each palette colour, g . (c - x), the
best colour of the top FRAC pixels is taken, and the critic reads the result. Against a random control (the same number
of pixels, each to a random other palette colour). Realised / predicted is the faithfulness a discrete teacher would have.

  taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu python probes/discrete_step.py CRIT.pt DRAWDIR [N]"""
import sys

import numpy as np

FRACS = (0.005, 0.02, 0.05)
ROUNDS = 8   # verified-search rounds on the full critic (0 = off)


def main(crit, drawdir, n=24):
    import torch
    torch.set_num_threads(6)
    import contextlib
    torch.autocast = lambda *a, **k: contextlib.nullcontext()  # fp32: oneDNN has no bf16 backward on this CPU
    torch.nn.Module.cuda = lambda self, *a: self
    import pad.gen.critics as C
    from pad.gen import config
    from pad.gen.siglip import Sig
    C.Sig = lambda dev: Sig("cpu")
    t = config.load("pad/gen/recipes/duo6.toml", config.Train)
    ck = torch.load(crit, weights_only=False)
    cr = C.Critics(t, ck["state"])
    cr.disc.load_state_dict(ck["disc"], strict=False)  # a one-critic checkpoint has no col head
    cr.sig.m.float()
    reads = {"sig": lambda x: cr.sig_logit([x], True)[0],
             "pix": lambda x: cr.pix_logit(cr.pix_crops([x], np.random.default_rng(0), 8)).mean(),
             "full": lambda x: cr.full_logit([x], np.random.default_rng(0))[0]}
    imgs = np.load(f"{drawdir}/samples.npz", allow_pickle=True)["pal"][:n]
    res, g, kept, orig = {}, torch.Generator().manual_seed(0), [], []
    for a in imgs:
        x = torch.from_numpy(np.asarray(a)[..., :3].copy()).permute(2, 0, 1).float() / 127.5 - 1
        flat = x.permute(1, 2, 0).reshape(-1, 3)
        pal = torch.unique(flat, dim=0)
        if len(pal) < 2:
            continue
        for k, f in reads.items():
            leaf = x.clone().requires_grad_(True)
            l0 = f(leaf)
            gr, = torch.autograd.grad(l0, leaf)
            gf = gr.permute(1, 2, 0).reshape(-1, 3)
            gain = (gf @ pal.T) - (gf * flat).sum(1, keepdim=True)  # g.(c - x) per pixel and colour
            best, j = gain.max(1)
            for fr in FRACS:
                m = max(1, int(fr * len(flat)))
                top = best.topk(m).indices
                for name, idx, col in (("grad", top, pal[j[top]]),
                                       ("rand", torch.randperm(len(flat), generator=g)[:m],
                                        pal[torch.randint(len(pal), (m,), generator=g)])):
                    y = flat.clone()
                    y[idx] = col
                    with torch.no_grad():
                        d = float(f(y.reshape(x.shape[1], x.shape[2], 3).permute(2, 0, 1))) - float(l0)
                    res.setdefault((k, fr, name), []).append((d, float(best[top].sum()) if name == "grad" else 0.0))
        if ROUNDS and "full" in reads:  # verified local search: re-gradient each round, keep a flip set only if the real logit rose
            y, f = flat.clone(), reads["full"]
            cur = float(f(x))
            start = cur
            for _ in range(ROUNDS):
                leaf = y.reshape(x.shape[1], x.shape[2], 3).permute(2, 0, 1).clone().requires_grad_(True)
                gr, = torch.autograd.grad(f(leaf), leaf)
                gf = gr.permute(1, 2, 0).reshape(-1, 3)
                best, j = ((gf @ pal.T) - (gf * y).sum(1, keepdim=True)).max(1)
                for fr in (0.05, 0.02, 0.005):
                    top = best.topk(max(1, int(fr * len(y)))).indices
                    z = y.clone()
                    z[top] = pal[j[top]]
                    with torch.no_grad():
                        v = float(f(z.reshape(x.shape[1], x.shape[2], 3).permute(2, 0, 1)))
                    if v > cur:
                        y, cur = z, v
                        break
            res.setdefault(("full", 0, f"search{ROUNDS}"), []).append((cur - start, 0.0))
            ys = y.reshape(x.shape[1], x.shape[2], 3).permute(2, 0, 1)
            with torch.no_grad():  # cross-critic read: a real improvement moves the critics that did not steer
                for k in ("pix", "sig"):
                    res.setdefault((k, 0, f"after full search"), []).append((float(reads[k](ys)) - float(reads[k](x)), 0.0))
            kept.append(((ys.permute(1, 2, 0) + 1) * 127.5).round().clamp(0, 255).byte().numpy())
            orig.append(np.asarray(a)[..., :3])
        print(len(res), flush=True)
    for (k, fr, name), v in sorted(res.items()):
        d = np.array([a for a, _ in v])
        p = np.array([b for _, b in v])
        tail = f"  predicted {p.mean():+.3f}  improved {np.mean(d > 0):.0%}" if name == "grad" else ""
        print(f"{k:5s} {fr:.3f} {name}: realised {d.mean():+.3f} +- {d.std() / len(d) ** 0.5:.3f}{tail}")


    np.savez("scratchpad/discrete_search.npz", kept=np.array(kept, dtype=object), orig=np.array(orig, dtype=object))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 24)
