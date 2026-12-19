"""todo/190 step 4: DMD on Iris-3B Turbo, its gradient band-filtered by what probes/dataward_cos.py measured.

The generator is Turbo (4 calls, no CFG, canvas ~1024^2) with a rank-64 LoRA that starts at zero, so step 0 is plain
Turbo. Each step draws one canvas, takes the gradient through all four calls (GRAD, below), and box-averages the canvas onto its native grid. Box is NEAREST-up's adjoint, so the
gradient reaches every display pixel of a cell. The scores read that native image at K 2, which is what the real
score was trained on and what the alignment probe measured. The real score is the unguided scene LoRA
(scratchpad/iris_scene_k2); dmd1's CFG 3 real score handed over Iris's saturation. The fake score starts as a copy
and fits the generator's own draws by flow loss. Both are adapters on one Iris base, because two 3B bases are the
card.

The generator's gradient is x0_fake - x0_real at x_t, with t in [T_LO, T_HI], normalised by mean |x - x0_real| as in
DMD. Its alignment with real - rendition rises with t: +0.059 at 0.7, +0.130 at 0.8, +0.197 [+0.161, +0.232] at 0.9
and +0.193 at 0.95, against 0.000 +-0.001 for noise and for every critic gradient (probes/dataward_cos.py). Hence the
default range. BAND (off by default) removes the band above BAND native px. A first t 0.7 run put that band at -0.21,
but the rerun read +0.003: its sign depended on the fake score's fit. At t >= 0.9 a fitted weight per band gains
nothing over the raw direction.

Saves on a 30-minute clock of train time (EVAL_S): last.pt, and best.pt when the eval improves. The eval is 16
held-out scene128 prompts at seed 0, finished as deploy finishes them and scored by the reward head. No part of
training sees the head, so it cannot be gamed. A sheet of the 16 goes beside it for the eye. The real yardstick is
probes/bench.py on a full draw of the checkpoint.
  ./gpu-job.sh tdmd env -u PYTHONPATH PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      .venv/bin/python probes/turbo_dmd.py"""
import json
import os
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

from pad.gen import iris

OUT = os.environ.get("OUT", "scratchpad/turbo_dmd/run")
CAPS = "scratchpad/turbo_dmd/caps.json"  # the scene LoRA's training captions, scene128's reals excluded
CACHE = "scratchpad/turbo_dmd/tok"       # fp16 Iris tokens, encoded once: the 8 GB encoder cannot sit beside two bases
N_CAP = int(os.environ.get("N_CAP", "1500"))
EVAL_IDS = list(range(0, 128, 8))
SIG = [1, 0.938, 0.833, 0.625]            # Turbo's own schedule (distill.yaml)
RANK = int(os.environ.get("RANK", "64"))
LR_G = float(os.environ.get("LR_G", "1e-5"))
LR_F = float(os.environ.get("LR_F", "1e-4"))  # the alignment probe's fake: flow loss 0.09-0.16 by step 500
T_LO, T_HI = float(os.environ.get("T_LO", "0.8")), float(os.environ.get("T_HI", "0.95"))
BAND = int(os.environ.get("BAND", "0"))    # native px; 0 keeps every band
FAKE_PER = int(os.environ.get("FAKE_PER", "1"))  # fake steps per generator step (DMD2's TTUR is 5)
WARM = int(os.environ.get("WARM", "100"))  # fake-only steps on Turbo's own draws before the generator moves
EVAL_S = float(os.environ.get("EVAL_S", "1800"))
# per generator step; 0.97 is a half-life of ~23 steps, a fifth of the ~110 steps between a run's start and its peak
EMA = float(os.environ.get("EMA", "0.97"))
EVAL_EMA = int(os.environ.get("EVAL_EMA", "1"))  # 0: the EMA arm is kept in the checkpoints but not drawn at each eval
VAR_SEEDS = int(os.environ.get("VAR_SEEDS", "4"))
MAX_S = float(os.environ.get("MAX_S", str(6 * 3600)))
SCORE_QUANT = os.environ.get("SCORE_QUANT", "int8")
# GRAD=all: the generator's gradient runs through all four calls, not only the last. On plain Iris only 2 of 25
# steps ever saw a gradient, which may be why the tell sat "in every seed". Gate 1: the 4-call backward at 1024^2
# ran out of memory with block checkpointing alone (+1.5 GB a call). Each call is checkpointed whole as well, so
# only its 12 MB input is kept and its blocks are recomputed one call at a time; it costs recompute, not memory.
GRAD = os.environ.get("GRAD", "all")
# weight of |draw - plain Turbo's draw from the same noise|^2: every run without it gained for ~40 generator steps and
# then ran away (dark, oversaturated, cyan by step 278 from +8.65 at 238), with nothing holding it near its start
ANCHOR = float(os.environ.get("ANCHOR", "0"))
REAL = os.environ.get("REAL", "scratchpad/iris_scene_k2/last.pt")  # the real score: a scene LoRA's "lora" (its EMA)
# the training draws' pixel statistics against scene128's reals, as a running median over this many steps and
# printed with each step line: a drift (speckle, colour count) shows minutes after it starts, not at the next eval
DRIFT_N = 50
# GEN=<LoRA .pt>: the generator is that guided LoRA (an Iris DUO checkpoint) on the score's own base instead of Turbo,
# drawn as deploy draws it (pad.gen.rollout: 25 calls at CFG 3 / style 6, palette fit and finish) with the gradient
# through ADT_K random calls, as DUO trained it. todo/190: a fake fitted on pal_33h's draws aligns +0.158 at t 0.9
# against a null of 0.000 +-0.001, and pal_33h is 0.27 SigLIP ahead of Turbo-DMD's best. A frozen copy ("init") is
# the anchor and the variety baseline in Turbo's place.
GEN = os.environ.get("GEN", "")
ADT_K = int(os.environ.get("ADT_K", "2"))


def smi():
    q = "utilization.gpu,power.draw,memory.used"
    return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True).stdout.strip()


def lowpass(d, k):
    return F.interpolate(F.avg_pool2d(d, k, ceil_mode=True), size=d.shape[2:], mode="nearest")


def tokens(caps, cache=CACHE):
    """-> per caption a (L, 12, 2560) fp16 memmap slice; encoded on the first run and reused after"""
    if not os.path.exists(f"{cache}.off.npy"):
        iris.DIR = "scratchpad/iris"
        enc = iris.encoder(iris.config())
        lens, chunks = [0], []
        for i in range(0, len(caps), 64):
            ys = iris.real_tokens(enc, caps[i:i + 64])
            chunks += [y.half().numpy() for y in ys]
            lens += [len(y) for y in ys]
            print(f"encode {i + len(ys)}/{len(caps)}", flush=True)
        off = np.cumsum(lens)
        mm = np.lib.format.open_memmap(f"{cache}.npy", "w+", np.float16, (int(off[-1]), 12, 2560))
        for a, s in zip(chunks, off[:-1]):
            mm[s:s + len(a)] = a
        mm.flush()
        np.save(f"{cache}.off.npy", off)
        del enc, chunks
        torch.cuda.empty_cache()
    off = np.load(f"{cache}.off.npy")
    assert len(off) == len(caps) + 1, "the token cache is for another caption set: delete it"
    mm = np.load(f"{cache}.npy", mmap_mode="r")
    return [mm[a:b] for a, b in zip(off[:-1], off[1:])]


def adapters(model, names):
    from peft.tuners.lora import LoraLayer
    for m in model.modules():
        if isinstance(m, LoraLayer):
            m.set_adapter(names, inference_mode=names == "real")


def main():
    torch.set_float32_matmul_precision("high")
    os.makedirs(OUT, exist_ok=True)
    prompts = [p[0] if isinstance(p, list) else p for p in json.load(open("scratchpad/scene128_retr/prompts.json"))]
    import pickle
    from collections import deque

    from pad.gen import evaluate as ge
    reals = [r[1][..., :3] for r in pickle.load(open("scratchpad/scene128/data.pkl", "rb"))]
    sizes = [a.shape[:2] for a in reals]
    refs = ge.Reference(reals)
    drift = deque(maxlen=DRIFT_N)
    pool = json.load(open(CAPS))
    pool = [pool[i] for i in np.random.default_rng(0).permutation(len(pool))[:N_CAP]]
    caps = [prompts[i] for i in EVAL_IDS] + [p[1] for p in pool]
    hw = [sizes[i] for i in EVAL_IDS] + [tuple(p[2:4]) for p in pool]
    toks = tokens(caps)
    if GEN:
        # the style-less captions for style guidance, and the null caption, cached as the captions are
        toks_ns = tokens([c.rsplit("\n\n", 1)[0] for c in caps], f"{CACHE}_ns")
        if not os.path.exists(f"{CACHE}_null.pt"):
            iris.DIR = "scratchpad/iris"
            enc = iris.encoder(iris.config())
            nl = enc.null("")
            torch.save(nl.embeddings[0][nl.mask[0].bool()].to(torch.bfloat16).cpu(), f"{CACHE}_null.pt")
            del enc
            torch.cuda.empty_cache()
        ny = torch.load(f"{CACHE}_null.pt").cuda()

    # the scores: one Iris base, the scene LoRA as "real" and its trainable copy as "fake"
    iris.DIR = "scratchpad/iris"
    score = iris.load(iris.config(), SCORE_QUANT)
    real = torch.load(REAL, map_location="cpu")["lora"]
    from peft import LoraConfig, inject_adapter_in_model
    r = iris.rank_of(real)
    for name in ("real", "fake"):
        score = inject_adapter_in_model(LoraConfig(r=r, lora_alpha=r, target_modules=iris.TARGETS), score, name)
        sd = {k.replace(".default.", f".{name}."): v.to(torch.bfloat16 if name == "real" else torch.float32)
              for k, v in real.items()}
        bad = score.load_state_dict(sd, strict=False).unexpected_keys
        assert not bad, bad[:1]
    fake_p = [p for n, p in score.named_parameters() if ".fake." in n]
    for p in fake_p:
        p.data = p.data.float()
    score.activation_checkpointing = "full"

    if GEN:
        g0 = torch.load(GEN, map_location="cpu")["lora"]
        r = iris.rank_of(g0)
        for name in ("gen", "init"):
            score = inject_adapter_in_model(LoraConfig(r=r, lora_alpha=r, target_modules=iris.TARGETS), score, name)
            bad = score.load_state_dict({k.replace(".default.", f".{name}."): v.to(torch.bfloat16) for k, v in g0.items()},
                                        strict=False).unexpected_keys
            assert not bad, bad[:1]
        gen = score
        gen_p = [p for n, p in score.named_parameters() if ".gen." in n]
        from types import SimpleNamespace

        from pad.gen import config
        from pad.gen.rollout import rollout
        T = SimpleNamespace(sampler=config.load("pad/gen/recipes/deploy.toml", config.Draw).sampler, k=2, adt_k=ADT_K)
    else:
        iris.DIR = "scratchpad/iris/turbo"
        gen = iris.add_lora(iris.load(iris.config(), "int8"), RANK)
        gen_p = [p for n, p in gen.named_parameters() if "lora_" in n]
    for p in gen_p:
        p.data = p.data.float()
        p.requires_grad_(True)
    gen.activation_checkpointing = "full"
    # 8-bit Adam states: two fp32 states per LoRA were 1.6 GB of a 12 GB card already holding two bases. The
    # masters stay fp32, because a bf16 weight rounds an lr-1e-5 step to nothing.
    import bitsandbytes as bnb
    opt_g = bnb.optim.AdamW8bit(gen_p, lr=LR_G, weight_decay=0)
    opt_f = bnb.optim.AdamW8bit(fake_p, lr=LR_F, weight_decay=0)
    print(f"resident {torch.cuda.memory_allocated() / 2**30:.2f} GB; smi {smi()}", flush=True)
    # an EMA of the generator, on the CPU (the card holds 11.1 of 12 GB): on Iris DUO the EMA benched SigLIP AUC 0.63
    # against the raw weights' 0.96, and DMD's one-sample steps are noisier than its were
    ema = [p.detach().cpu().clone() for p in gen_p]

    state = {"step": 0, "train_s": 0.0, "best": -1e9, "next_eval": 0.0, "log": []}
    if os.path.exists(f"{OUT}/last.pt"):
        # on the CPU and dropped after: loaded to the card, the 1 GB checkpoint stayed resident and every step OOM'd
        ck = torch.load(f"{OUT}/last.pt", map_location="cpu")
        for ps, k in ((gen_p, "gen"), (fake_p, "fake")):
            for p, v in zip(ps, ck[k]):
                p.data.copy_(v)
        opt_g.load_state_dict(ck["opt_g"])
        opt_f.load_state_dict(ck["opt_f"])
        # the optimiser state carries its lr, which would silently override LR_G / LR_F on a resume
        for o, lr in ((opt_g, LR_G), (opt_f, LR_F)):
            for gp in o.param_groups:
                gp["lr"] = lr
        state = ck["state"]
        # a checkpoint from before the EMA starts it at its own weights; built before the load, it was Turbo's
        ema = ck["ema"] if "ema" in ck else [v.clone() for v in ck["gen"]]
        del ck
        print(f"resumed at step {state['step']}, {state['train_s'] / 3600:.2f} h", flush=True)

    frozen = [False]  # GEN: draw from "init", the generator's start

    def draw(i, seed, grad):
        """-> native (1, 3, h, w) image of caption i from noise SEED; with GRAD, the gradient flows through every call
        (GRAD=all) or the last (GRAD=last)"""
        from torch.utils.checkpoint import checkpoint
        h, w = hw[i]
        if GEN:
            # every call re-selects: a fake step or a score read in between leaves another adapter active, and the
            # backward's checkpoint recompute runs on whichever is active then
            adapters(score, "init" if frozen[0] else "gen")
            score.training = grad
            y = torch.from_numpy(np.asarray(toks[i])).cuda().to(torch.bfloat16)
            yn = torch.from_numpy(np.asarray(toks_ns[i])).cuda().to(torch.bfloat16)
            gc = torch.Generator("cuda").manual_seed(seed)
            if not grad:  # rollout draws its kept calls before the noise: this keeps the noise SEED's either way
                torch.randperm(T.sampler.steps, generator=gc, device="cuda")
            return rollout(score, T, torch.empty(1, 3, h * T.k, w * T.k, device="cuda"), y, ny, yn, gc, grad,
                           caps[i])[0], y
        k = max(1, int(1024 / (h * w) ** 0.5))  # floor: round() made 1.3x 1024^2 canvases, which ran out of memory
        y = torch.from_numpy(np.asarray(toks[i])).cuda().to(torch.bfloat16)
        x = torch.randn(1, 3, h * k, w * k, generator=torch.Generator("cuda").manual_seed(seed), device="cuda")
        gen.training = grad  # the DiT reads .training only to pick checkpointing (pad/gen/dg.py)
        for j, (s, t) in enumerate(zip(SIG, SIG[1:] + [0.0])):
            on = grad and (GRAD == "all" or j == len(SIG) - 1)

            def call(x, s=s):
                # padded caption, as Turbo was distilled: real tokens alone drew noise and DMD's first 205 steps went
                # to cleaning it up, darkening every draw. Each x0 onto the native grid (box down, NEAREST up), as
                # deploy's sampler does (iris_palsample's project). The scores stay unpadded, as they trained.
                x0 = x - s * iris.forward(gen, x, torch.tensor([s], device="cuda"), y, pad=True).float()
                return F.interpolate(F.avg_pool2d(x0, k), scale_factor=k, mode="nearest")
            with torch.set_grad_enabled(on):
                x0 = checkpoint(call, x, use_reentrant=False) if on and GRAD == "all" else call(x)
            x = x0 if t == 0 else (1 - t) * x0 + t * (x - (1 - s) * x0) / s
            if not on:
                x = x.detach()
        return F.avg_pool2d(x, k), y

    def sx0(xs, t, y):
        return xs - t * iris.forward(score, xs, torch.tensor([t], device="cuda"), y).float()

    def fake_step(xn, y, g):
        adapters(score, "fake")
        score.training = True
        xs = xn.detach().repeat_interleave(2, 2).repeat_interleave(2, 3)
        if torch.rand(1, generator=g) < 0.5:
            xs = xs.flip(3)  # a mirror keeps the grid and the palette
        u = torch.rand(1, generator=g).cuda()
        t = 4 * u / (1 + 3 * u)  # Iris's training shift, as the probe's fake fit
        e = torch.randn_like(xs)
        v = iris.forward(score, (1 - t) * xs + t * e, t, y).float()
        loss = (v - (e - xs)).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(fake_p, 1.0)
        opt_f.step()
        opt_f.zero_grad(set_to_none=True)
        return float(loss)

    def turbo(on):
        """frozen Turbo while ON: the LoRA's adapters off (GEN: the frozen start)"""
        if GEN:
            frozen[0] = on
            return
        for m in gen.modules():
            if isinstance(m, LoraLayer):
                m.enable_adapters(not on)

    def variety(f, first=None):
        """-> gen.evaluate.variety of raw draws at seeds 0..VAR_SEEDS-1 of every eval prompt. DMD is mode-seeking
        (dmd1 lost a third of its recall in an hour) and every other eval number reads one seed a prompt."""
        from pad.gen.colour import oklab
        from pad.gen.siglip import Sig
        emb, col = [], []
        with torch.no_grad():
            for j in range(len(EVAL_IDS)):
                # seed 0 is the eval's own draw when it is handed in: the same noise, so the same image
                xs = [first[j] if first and sd == 0 else draw(j, sd, False)[0].clamp(-1, 1).cpu() for sd in range(VAR_SEEDS)]
                # SigLIP alone: Feats' DINO half on the cores made this eval 18 minutes
                e = f.sig(pixel_values=torch.cat([Sig.prep(x[0].permute(1, 2, 0)) for x in xs])).pooler_output.float()
                emb.append(e / e.norm(dim=1, keepdim=True))
                col.append(torch.stack([oklab(x[0].permute(1, 2, 0)).mean((0, 1)) for x in xs]))
        return ge.variety(emb, col)

    def evaluate():
        from pad.gen import reward
        from probes import student_swap as sw
        from PIL import Image
        ims, raw0 = [], []
        with torch.no_grad():
            for j in range(len(EVAL_IDS)):
                xn, _ = draw(j, 0, False)
                raw0.append(xn.clamp(-1, 1).cpu())
                ims.append(((xn[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy())
        fin = ims if GEN else sw.finish(ims, caps[:len(EVAL_IDS)], "cpu")  # GEN's draws are finished already
        f = reward.Feats("cpu")  # on the cores: the card holds two bases
        hd = reward._head()()
        hd.load_state_dict(torch.load("scratchpad/eam_reward/head_fakes_sduo4h2.pt", map_location="cpu")["head"])
        E = torch.from_numpy(reward.text(caps[:len(EVAL_IDS)]))
        with torch.no_grad():
            fs = [f([torch.from_numpy(np.ascontiguousarray(a[..., :3])).permute(2, 0, 1).float() / 127.5 - 1]) for a in fin]
            sc = [float(hd(*fs[j], E[j][None])[0]) for j in range(len(fin))]
        # prompt following, because the real score is unguided (dmd1's CFG 3 one brought Iris's saturation) and
        # unguided DMD is known to lose text alignment: SigLIP image-caption cosine and R@1 among the 16 captions
        state["prompt"] = ge.prompt(torch.cat([s for s, _ in fs]), E)
        # the named pixel statistics against the reals', raw and finished, and how much the finish had to repaint
        state["gap"], state["gap_raw"] = refs.gap([b[..., :3] for b in fin]), refs.gap(ims)
        state["shift"] = ge.finish_shift(ims, fin)
        if "var_turbo" not in state:
            turbo(True)
            state["var_turbo"] = variety(f)
            turbo(False)
        state["var"] = variety(f, raw0)
        side = 256
        sheet = Image.new("RGB", (side * 8, side * 4))
        for j, (a, b) in enumerate(zip(ims, fin)):
            for row, im in ((2 * (j // 8), a), (2 * (j // 8) + 1, b[..., :3])):
                p = Image.fromarray(im)
                p.thumbnail((side, side), Image.NEAREST)
                sheet.paste(p, ((j % 8) * side, row * side))
        sheet.save(f"{OUT}/eval_{state['step']:05d}.png")
        return float(np.mean(sc))

    def save(name):
        torch.save({"gen": [p.detach() for p in gen_p], "fake": [p.detach() for p in fake_p],
                    "opt_g": opt_g.state_dict(), "opt_f": opt_f.state_dict(), "state": state, "ema": ema,
                    "lora": {n.replace(".gen.", ".default."): p.detach().to(torch.bfloat16) for n, p in gen.named_parameters()
                            if "lora_" in n and (not GEN or ".gen." in n)}},
                   f"{OUT}/{name}.tmp")
        os.replace(f"{OUT}/{name}.tmp", f"{OUT}/{name}.pt")

    g = torch.Generator().manual_seed(1 + state["step"])
    n_train = len(caps) - len(EVAL_IDS)
    from peft.tuners.lora import LoraLayer
    an = 0.0
    t_last = time.time()
    while state["train_s"] < MAX_S:
        if state["train_s"] >= state["next_eval"]:
            t0 = time.time()
            line = []
            # the raw weights, then the EMA swapped in; best.pt holds whichever scored higher as its `lora`
            raw = [p.detach().cpu().clone() for p in gen_p]
            for arm, ws in (("raw", raw), ("ema", ema))[:1 + EVAL_EMA]:
                for p, w in zip(gen_p, ws):
                    p.data.copy_(w)
                sc = evaluate()
                state["log"].append((state["step"], state["train_s"], sc, arm))
                if sc > state["best"]:
                    state["best"] = sc
                    state["best_arm"] = arm
                    save("best")
                (v, c), (v0, c0) = state["var"], state["var_turbo"]
                line.append(f"{arm} head {sc:+.3f} prompt cos {state['prompt'][0]:.4f} R@1/16 {state['prompt'][1]:.3f} "
                            f"variety siglip {v:.4f} ({v / v0:.2f}x Turbo) colour {c:.4f} ({c / c0:.2f}x) "
                            f"finish repaints {state['shift'][0]:.3f} of pixels, {state['shift'][1]:.4f} Oklab; "
                            f"pixel stats vs reals in IQRs, finished {state['gap']} raw {state['gap_raw']}")
            for p, w in zip(gen_p, raw):
                p.data.copy_(w)
            state["next_eval"] = state["train_s"] + EVAL_S
            save("last")
            print(f"EVAL step {state['step']} {state['train_s'] / 3600:.2f} h: " + " | ".join(line)
                  + f"  (best {state['best']:+.3f} {state.get('best_arm', 'raw')}) {time.time() - t0:.0f}s", flush=True)
            t_last = time.time()
        i = len(EVAL_IDS) + int(torch.randint(n_train, (1,), generator=g))
        seed = int(torch.randint(2**31, (1,), generator=g))
        warm = state["step"] < WARM
        try:
            xn, y = draw(i, seed, not warm)
            dn = gn = 0.0
            if not warm:
                t = T_LO + (T_HI - T_LO) * float(torch.rand(1, generator=g))
                with torch.no_grad():
                    xs = xn.detach().repeat_interleave(2, 2).repeat_interleave(2, 3)
                    e = torch.randn(xs.shape, generator=torch.Generator("cuda").manual_seed(seed + 1), device="cuda")
                    xt = (1 - t) * xs + t * e
                    score.training = False
                    adapters(score, "real")
                    xr = sx0(xt, t, y)
                    adapters(score, "fake")
                    xf = sx0(xt, t, y)
                    d = F.avg_pool2d(xf - xr, 2)  # descending this moves the draw towards the real score
                    if BAND:
                        d = d - lowpass(d, BAND)
                    d = d / (xn.detach() - F.avg_pool2d(xr, 2)).abs().mean().clamp_min(1e-3)
                    dn = float(d.pow(2).mean().sqrt())
                loss = 0.5 * (xn - (xn - d).detach()).square().mean()
                an = 0.0
                if ANCHOR:
                    with torch.no_grad():
                        turbo(True)
                        xb, _ = draw(i, seed, False)
                        turbo(False)
                    loss = loss + ANCHOR * (xn - xb).square().mean()
                    an = float((xn - xb).detach().pow(2).mean().sqrt())
                gen.training = True  # backward re-runs xn's checkpointed calls, which read it
                if GEN:
                    adapters(score, "gen")  # ... on the adapter active now, which the score reads left on "fake"
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(gen_p, 1.0))
                opt_g.step()
                opt_g.zero_grad(set_to_none=True)
                for w, p in zip(ema, gen_p):
                    w.lerp_(p.detach().cpu(), 1 - EMA)
            fl = np.mean([fake_step(xn, y, g) for _ in range(FAKE_PER)])
        except torch.OutOfMemoryError:  # one odd caption must not cost the night; the step is skipped and counted
            opt_g.zero_grad(set_to_none=True)
            opt_f.zero_grad(set_to_none=True)
            xn = y = None
            torch.cuda.empty_cache()
            state["oom"] = state.get("oom", 0) + 1
            print(f"OOM at caption {i}, skipped ({state['oom']} so far)", flush=True)
            continue
        state["step"] += 1
        drift.append(ge.pixel_stats(((xn[0].detach().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()))
        now = time.time()
        state["train_s"] += now - t_last
        t_last = now
        if state["step"] % 10 == 0:
            print(f"step {state['step']}{' warm' if warm else ''} {state['train_s'] / 3600:.2f} h  fake {fl:.4f}  "
                  f"|d| {dn:.4f}  |anchor| {an if not warm else 0:.4f}  |grad| {gn:.3f}  peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB  "
                  f"smi {smi()}  drift (IQRs) " + " ".join(
                      f"{nm} {v:+.2f}" for nm, v in zip(ge.STATS, (np.median(drift, 0) - refs.med) / refs.iqr)
                      if nm in ("isolated", "log_colours", "soft", "chroma", "hf")), flush=True)
            torch.cuda.reset_peak_memory_stats()
    save("last")
    print("TURBO DMD DONE", flush=True)


if __name__ == "__main__":
    # the P-cores only: a host EMA lerp on torch's 20-thread pool was 43x slower beside a CPU side job on cores 8-19
    # (iris_caption.py's entry point has the measurement)
    os.sched_setaffinity(0, range(8))
    torch.set_num_threads(8)
    main()
