"""todo/190 gate 2: is DMD's score difference a direction towards the data, where every critic gradient was not?

The real score is REAL, by default the scene flow LoRA (scratchpad/iris_scene_k2, 4 h of flow loss on the corpus at K 2, unguided).
The fake score starts as a copy of it and is fitted FAKE_STEPS on 120 of plain Turbo's 128 finished scene128 draws
(DMD2 initialises the fake from the real the same way), so the difference is only what tells Turbo's draws from the
data. On the 8 held-out draws: d = x0_real(x_t) - x0_fake(x_t) at t in {0.3, 0.5, 0.7}, averaged over N_EPS noises,
pooled to the native grid. Each draw is stepped along d, a random direction and d's 4x4 low-pass at RMS 2, 8 and
24/255, re-finished, and scored by the reward head that no part of this saw (probes/head_adversarial.py's yardstick:
the head's own gradient bought +10.8 raw, +1.3 finished at 2/255). Images go to OUT for the eye.
  ./gpu-job.sh dmdward env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/dmd_dataward.py"""
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from pad.gen import iris

OUT = os.environ.get("OUT", "scratchpad/dmd_dataward")
DRAWS = os.environ.get("DRAWS", "scratchpad/iris_palsample/s128_turbo0/samples.npz")
PROMPTS = "scratchpad/scene128_retr/prompts.json"
FAKE_STEPS = int(os.environ.get("FAKE_STEPS", "500"))
N_EPS = int(os.environ.get("N_EPS", "4"))
TS = tuple(float(t) for t in os.environ.get("TS", "0.3,0.5,0.7").split(","))
K = 2
TEST = list(range(0, 128, int(os.environ.get("TEST_EVERY", "16"))))  # held out of the fake's fit
# EVAL_DRAWS=<samples.npz in the same prompt order>: take the directions at those images instead (the positive
# control's renditions, probes/dataward_cos.py), save them to OUT/dirs.pt and skip the judge
EVAL_DRAWS = os.environ.get("EVAL_DRAWS", "")
# REAL=<checkpoint with a "lora" key>: which scene LoRA is the real score. SEED moves the fake fit's draws and noises,
# so a rerun of one REAL gives the fit-to-fit spread that per-image intervals miss (todo/190: >32 px read -0.21, +0.003)
REAL = os.environ.get("REAL", "scratchpad/iris_scene_k2/last.pt")
SEED = int(os.environ.get("SEED", "0"))
RMS = (2, 8, 24)


def shifted(u, s=iris.SHIFT_TRAIN):
    return s * u / (1 + (s - 1) * u)


def x0(model, x, t, y):
    """the denoiser's clean estimate at x_t = (1 - t) x + t eps, with v = eps - x"""
    return x - t * iris.forward(model, x, torch.tensor([t], device="cuda"), y).float()


def directions():
    z = np.load(DRAWS, allow_pickle=True)
    caps = [p[0] if isinstance(p, list) else p for p in json.load(open(PROMPTS))]
    ims = [np.asarray(a)[..., :3] for a in z["pal"]]
    evals = [np.asarray(a)[..., :3] for a in np.load(EVAL_DRAWS, allow_pickle=True)["pal"]] if EVAL_DRAWS else ims
    cap = [caps[int(j[0])] for j in z["jobs"]]
    cfg = iris.config()
    enc = iris.encoder(cfg)
    toks = [y.cuda() for y in iris.real_tokens(enc, cap)]
    del enc
    torch.cuda.empty_cache()
    real = torch.load(REAL, map_location="cuda")["lora"]
    real = {k: v.to(torch.bfloat16) for k, v in real.items()}
    model = iris.add_lora(iris.load(cfg, os.environ.get("QUANT", "int8")), iris.rank_of(real), real)
    model.activation_checkpointing = "full"
    lora = [p for n, p in model.named_parameters() if "lora_" in n]
    for p in lora:
        p.data = p.data.float()
        p.requires_grad_(True)
    opt = torch.optim.AdamW(lora, lr=1e-4, weight_decay=0)
    train = [i for i in range(len(ims)) if i not in TEST]
    g = torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)
    model.train()
    t0, losses = time.time(), []
    for step in range(FAKE_STEPS):
        i = train[int(torch.randint(len(train), (1,), generator=g))]
        x = iris.up(ims[i], K)
        if torch.rand(1, generator=g) < 0.5:
            x = x.flip(3)  # in-medium augmentation: a mirror keeps the grid and the palette
        t = shifted(torch.rand(1, generator=g)).cuda()
        e = torch.randn_like(x)
        v = iris.forward(model, (1 - t) * x + t * e, t, toks[i]).float()
        loss = (v - (e - x)).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss))
        if step % 50 == 49:
            print(f"fake fit {step + 1}/{FAKE_STEPS} loss {np.mean(losses[-50:]):.4f} {time.time() - t0:.0f}s", flush=True)
    model.eval()
    fake = {n: p.detach().to(torch.bfloat16).clone() for n, p in model.named_parameters() if "lora_" in n}

    def use(sd):
        bad = model.load_state_dict(sd, strict=False).unexpected_keys
        assert not bad, bad[:1]

    out = {}
    with torch.no_grad():
        for i in TEST:
            x = iris.up(evals[i], K)
            ds = {}
            for t in TS:
                acc = torch.zeros_like(x)
                for k in range(N_EPS):
                    e = torch.randn(x.shape, generator=torch.Generator("cuda").manual_seed(1000 * i + k), device="cuda")
                    xt = (1 - t) * x + t * e
                    use(real)
                    a = x0(model, xt, t, toks[i])
                    use(fake)
                    b = x0(model, xt, t, toks[i])
                    acc += a - b
                ds[t] = F.avg_pool2d(acc / N_EPS, K)[0].cpu()
            out[i] = ds
            print(f"draw {i}: |d| by t " + " ".join(f"{t}:{float(d.pow(2).mean().sqrt()):.4f}" for t, d in ds.items()),
                  flush=True)
    return ims, cap, out


def judge(ims, cap, out):
    from pad.gen import reward
    from probes import student_swap as sw
    from PIL import Image
    os.makedirs(OUT, exist_ok=True)
    E = torch.from_numpy(reward.text(cap))
    f = reward.Feats("cuda")
    h = reward._head()()
    h.load_state_dict(torch.load("scratchpad/eam_reward/head_fakes_sduo4h2.pt")["head"])
    h = h.cuda().requires_grad_(False)

    def r(x, i):
        with torch.no_grad():
            s, d = f([x.clamp(-1, 1).cuda()])
            return float(h(s, d, E[i][None].cuda())[0])

    def fin(x, i):
        u8 = ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
        return sw.finish([u8], [cap[i]], "cpu")[0][..., :3]

    rows, gen = {}, torch.Generator().manual_seed(0)
    ts = list(next(iter(out.values())))  # the noise levels, or any other names the caller gave its directions
    for i, ds in out.items():
        x = torch.from_numpy(np.ascontiguousarray(ims[i])).permute(2, 0, 1).float() / 127.5 - 1
        r0 = r(x, i)
        for t, d in ds.items():
            lo = F.interpolate(F.avg_pool2d(d[None], 4), size=d.shape[1:], mode="nearest")[0]
            hf = float(1 - lo.pow(2).sum() / d.pow(2).sum())
            rows.setdefault(("hf", t), []).append(hf)
            for nm, dd in (("d", d), ("lo4", lo), ("rand", torch.randn(d.shape, generator=gen))):
                for a in RMS:
                    xa = x + dd / dd.pow(2).mean().sqrt() * a / 127.5
                    fa = fin(xa, i)
                    rows.setdefault((nm, t, a), []).append((r(xa, i) - r0, r(torch.from_numpy(fa).permute(2, 0, 1).float() / 127.5 - 1, i) - r0))
                    if nm == "d" and a == 24:
                        Image.fromarray(fa).save(f"{OUT}/{i:03d}_t{t}_d24.png")
        Image.fromarray(ims[i]).save(f"{OUT}/{i:03d}_orig.png")
    print("hf share of d (finer than 4x4; the head's own gradient: 0.86): "
          + " ".join(f"t{t} {np.mean(rows[('hf', t)]):.2f}" for t in ts))
    print(f"mean head gain (raw / re-finished) over {len(out)} draws, against r of the unperturbed finished draw")
    for nm in ("d", "lo4", "rand"):
        for t in ts:
            print(f"{nm:4s} t{t}  " + "   ".join(
                f"{a}/255 {np.mean([u for u, _ in rows[(nm, t, a)]]):+.2f} / {np.mean([v for _, v in rows[(nm, t, a)]]):+.2f}"
                for a in RMS), flush=True)
    json.dump({"|".join(map(str, k)): v for k, v in rows.items()}, open(f"{OUT}/rows.json", "w"))


if __name__ == "__main__":
    ims, cap, out = directions()
    if EVAL_DRAWS:
        os.makedirs(OUT, exist_ok=True)
        torch.save(out, f"{OUT}/dirs.pt")
        print("DIRS SAVED", flush=True)
        raise SystemExit  # code 0: SystemExit("DIRS SAVED") exited 1, and a chain's `|| exit 1` read it as a failure
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    judge(ims, cap, out)
    print("DATAWARD DONE")
