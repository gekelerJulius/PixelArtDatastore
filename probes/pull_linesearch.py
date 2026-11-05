"""Does a step along the pull's LoRA gradient lower the critic it came from, on the SAME draw? The trainer hands each critic's
gradient back through only adt_k of the sampler's 25 calls (rollout.py), and everything after the palette snap is
straight-through; probes/snap_efficacy.py asked that of the image, this asks it of the weights, where the trainer steps.
Per prompt: one rollout with grad, the gradient of softplus(-logit) of sig / pix / full on the LoRA, then for each
direction (the three, plus a random one of the same norm) and each step size the same seed is drawn again and all three
critics read it. Reported: mean change of each critic's logit against the unstepped draw, per (direction, size).

  GPU, stop the run first:  python probes/pull_linesearch.py LORA.pt CRIT.pt OUT.json [N]"""
import json
import sys

import numpy as np

PROMPTS = "scratchpad/scene128_retr/prompts.json"
SIZES = (0.3, 1.0, 3.0)   # L2 of the LoRA step; Adam at 1e-4 moves ~1.0 (1e-4 x sqrt(106M))


def main(lora, crit, out, n=6):
    import torch
    import torch.nn.functional as F

    from pad.gen import config, draw, iris
    from pad.gen.critics import Critics
    from pad.gen.rollout import rollout
    torch.set_float32_matmul_precision("high")
    t = config.load("pad/gen/recipes/duo6.toml", config.Train)
    caps, sizes = draw.prompts(PROMPTS)
    pick = list(range(0, len(caps), len(caps) // n))[:n]
    cfg = iris.config()
    enc = iris.encoder(cfg, "cpu").to("cuda")
    null = enc.null("")
    ny = null.embeddings[0][null.mask[0].bool()].to(torch.bfloat16).cpu()
    sel = [caps[p] for p in pick]
    ys = iris.real_tokens(enc, sel)
    nys = iris.real_tokens(enc, [c.rsplit("\n\n", 1)[0] for c in sel])
    del enc, null
    torch.cuda.empty_cache()
    model = iris.add_lora(iris.load(cfg, t.quant).cpu(), t.rank)
    ck = torch.load(lora, weights_only=False)
    model.load_state_dict(ck.get("lora_raw", ck["lora"]), strict=False)
    names = [a for a, p in model.named_parameters() if "lora_" in a]
    ps = [p for a, p in model.named_parameters() if "lora_" in a]
    for p in ps:
        p.data = p.data.float()
    model.activation_checkpointing = "full"
    model.cuda().train()  # train mode: activation checkpointing is what fits the card
    cc = torch.load(crit, weights_only=False)
    cr = Critics(t, cc["state"])
    cr.disc.load_state_dict(cc["disc"])
    theta = [p.detach().cpu().clone() for p in ps]
    print(f"|theta| {torch.stack([q.norm() for q in theta]).norm():.2f}", flush=True)

    def draw_(i, grad):
        nh, nw = sizes[pick[i]]
        x = torch.zeros(1, 3, nh * t.k, nw * t.k, device="cuda")
        g = torch.Generator("cuda").manual_seed(500 + i)  # a fresh generator per call: the same keep set and noise
        return rollout(model, t, x, ys[i], ny, nys[i], g, True, sel[i], None)

    def read(fake):
        q, nq = fake[0], 4
        rng = lambda: np.random.default_rng(0)
        with torch.no_grad():
            return {"sig": float(cr.sig_logit([q], False)[0]),
                    "pix": float(cr.pix_logit(cr.pix_crops([q], rng(), nq)).mean()),
                    "full": float(cr.full_logit([q], rng())[0])}

    res = {}
    for i in range(len(pick)):
        fake, _ = draw_(i, True)
        base = read(fake.detach())
        leaf = fake[0].detach().requires_grad_(True)
        lg = {"sig": cr.sig_logit([leaf], True)[0],
              "pix": cr.pix_logit(cr.pix_crops([leaf], np.random.default_rng(0), 4)).mean(),
              "full": cr.full_logit([leaf], np.random.default_rng(0))[0]}
        dirs = {}
        for j, (k, v) in enumerate(lg.items()):
            gx = torch.autograd.grad(F.softplus(-v), leaf, retain_graph=True)[0]
            for p in ps:
                p.grad = None
            (fake[0] * gx).sum().backward(retain_graph=j < 2)
            dirs[k] = [p.grad.cpu() for p in ps]
        fake = leaf = lg = None
        dirs["rand"] = [torch.randn_like(q) for q in theta]
        for d, gs in dirs.items():
            gn = torch.stack([q.norm() for q in gs]).norm()
            for s in SIZES:
                with torch.no_grad():
                    for p, t0, gq in zip(ps, theta, gs):
                        p.copy_(t0.cuda() - s * gq.cuda() / gn)
                f2, _ = draw_(i, True)
                r = read(f2.detach())
                for k in r:  # logit change; the pull LOWERS softplus(-logit), so a faithful step RAISES the logit
                    res.setdefault(f"{d}@{s}", {}).setdefault(k, []).append(r[k] - base[k])
                print(i, d, s, {k: round(r[k] - base[k], 3) for k in r}, flush=True)
        with torch.no_grad():
            for p, t0 in zip(ps, theta):
                p.copy_(t0.cuda())
        dirs = None
        summ = {a: {k: [float(np.mean(v)), float(np.std(v) / np.sqrt(len(v)))] for k, v in b.items()} for a, b in res.items()}
        with open(out, "w") as f:  # per prompt: the largest scene OOMs late and used to take the whole summary with it
            json.dump(summ, f, indent=1)
    for a, b in summ.items():  # last prompt's summary
        print(a, {k: f"{m:+.3f}+-{se:.3f}" for k, (m, se) in b.items()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 6)
