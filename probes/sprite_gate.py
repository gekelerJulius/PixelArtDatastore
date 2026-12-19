"""TODO 157's kill-gate: what a from-scratch pixel-space sprite model costs on the 4070, and how far its
loss gets at equal wall-clock. One arm per run, its shape from the environment (DIM, DEPTH, PATCH, BATCH),
so a chain runs the grid and each arm's numbers sit in its own OUT/gate.json.

The model is PixelU's shape (arXiv 2606.27760; the sprite-model.md default): a plain transformer on native
pixels with U-ViT long skips, x-prediction with the loss on v (JiT), adaLN-zero on t and the caption. The
caption is its Qwen3-Embedding vector (`embed.texts`, emb_text's model), pooled, so no encoder runs at train time; the
design's per-token cross-attention and REPA/REG are the next arms, not this one, because the gate's
question is the step's price and whether the loss moves at all.

Data is iris_caption's 26,218 rows (pref >= 4, lossless, native grid), the 59% whose longer side fits the
128 canvas, whole and centred. The pad is masked out of the loss: it is not a target. RGB composited as
iris_caption's (the design's alpha channel is not in the gate). Flips only.

    ./gpu-job.sh gate-s4 env -u PYTHONPATH PYTHONPATH=$PWD DIM=768 DEPTH=12 PATCH=4 \\
        SPRITE_GATE_OUT=scratchpad/sprite_gate/s4 .venv/bin/python probes/sprite_gate.py
"""
import itertools
import json
import math
import os
import subprocess
import time

import numpy as np

DIM, DEPTH, PATCH = (int(os.environ.get(k, d)) for k, d in (("DIM", "768"), ("DEPTH", "12"), ("PATCH", "4")))
BATCH = int(os.environ.get("BATCH", "32"))
TRAIN_S = float(os.environ.get("TRAIN_S", "1500"))
EVAL_S, CKPT_S = float(os.environ.get("EVAL_S", "300")), 1800  # CKPT_S: CLAUDE.md's 30-minute clock
T_MU = float(os.environ.get("T_MU", "0"))  # logit-normal centre on t (1 = noise); the shift sweep is its own bench
LR = float(os.environ.get("LR", "2e-4"))
COMPILE = os.environ.get("COMPILE", "1") == "1"
# REPA: block REPA_AT's tokens, through a projector, pulled toward a frozen encoder's patch features of the
# clean sprite (cosine). Off by default: the gate's first question is the bare step's price. sprite-model.md's
# target bench is this knob (facebook/dinov2-small, ...); REPA aligns early (layer 8 of SiT-XL's 28)
REPA, REPA_W = os.environ.get("REPA"), float(os.environ.get("REPA_W", "0.5"))
REPA_AT = int(os.environ.get("REPA_AT", str(DEPTH // 3)))
OUT = os.environ.get("SPRITE_GATE_OUT", f"scratchpad/sprite_gate/d{DIM}x{DEPTH}p{PATCH}")
CANVAS, N_EVAL, DROP, T_MIN = 128, 256, 0.1, 0.05  # T_MIN: JiT's clamp on the 1/t in v = (z - x)/t
EVAL_T = (0.1, 0.3, 0.5, 0.7, 0.9)


def data():
    """-> (uint8 images (n, 3, C, C), bool masks (n, 1, C, C), caption vectors (n, 1024)), eval rows first."""
    from pad import embed
    from probes import iris_caption
    rows = iris_caption.tagged([r for r in iris_caption.data() if max(r[1].shape[:2]) <= CANVAS])
    # embedded here and not read from emb_text: that table lagged by 5.15M rows with the pipeline down
    # (2026-10-23), and the vector should be of the caption a prompt sends, style line included
    path = f"{os.path.dirname(OUT)}/text.npy"
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, np.stack([np.asarray(v, np.float32) for v in embed.texts([r[2] for r in rows])]))
    vec = np.load(path)
    im = np.full((len(rows), CANVAS, CANVAS, 3), 128, np.uint8)
    mask = np.zeros((len(rows), CANVAS, CANVAS), bool)
    for k, (_, a, _) in enumerate(rows):
        y, x = (CANVAS - a.shape[0]) // 2, (CANVAS - a.shape[1]) // 2
        im[k, y:y + a.shape[0], x:x + a.shape[1]] = a
        mask[k, y:y + a.shape[0], x:x + a.shape[1]] = True
    print(f"{len(rows)} rows fit {CANVAS}, {len(rows) - N_EVAL} train", flush=True)
    return im.transpose(0, 3, 1, 2), mask[:, None], vec


def build(enc_dim=0):
    import torch
    import torch.nn.functional as F
    from torch import nn

    def mod(x, shift, scale):
        return x * (1 + scale[:, None]) + shift[:, None]

    class Block(nn.Module):
        def __init__(s):
            super().__init__()
            s.n1, s.n2 = nn.LayerNorm(DIM, elementwise_affine=False), nn.LayerNorm(DIM, elementwise_affine=False)
            s.qkv, s.proj = nn.Linear(DIM, 3 * DIM), nn.Linear(DIM, DIM)
            s.qn, s.kn = nn.RMSNorm(64), nn.RMSNorm(64)  # qk-norm: bf16 attention logits stay bounded
            s.mlp = nn.Sequential(nn.Linear(DIM, 4 * DIM), nn.GELU(approximate="tanh"), nn.Linear(4 * DIM, DIM))
            s.ada = nn.Linear(DIM, 6 * DIM)
            nn.init.zeros_(s.ada.weight), nn.init.zeros_(s.ada.bias)

        def forward(s, x, c):
            a, b, g1, d, e, g2 = s.ada(c).chunk(6, -1)
            q, k, v = s.qkv(mod(s.n1(x), a, b)).unflatten(-1, (3, DIM // 64, 64)).permute(2, 0, 3, 1, 4)
            h = F.scaled_dot_product_attention(s.qn(q), s.kn(k), v).transpose(1, 2).flatten(2)
            x = x + g1[:, None] * s.proj(h)
            return x + g2[:, None] * s.mlp(mod(s.n2(x), d, e))

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            n = CANVAS // PATCH
            s.inp = nn.Linear(3 * PATCH * PATCH, DIM)
            s.pos = nn.Parameter(torch.randn(1, n * n, DIM) * 0.02)
            s.temb = nn.Sequential(nn.Linear(256, DIM), nn.SiLU(), nn.Linear(DIM, DIM))
            s.cemb = nn.Sequential(nn.Linear(1024, DIM), nn.SiLU(), nn.Linear(DIM, DIM))
            s.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
            s.skip = nn.ModuleList(nn.Linear(2 * DIM, DIM) for _ in range(DEPTH // 2))  # U-ViT's long skips
            s.fn, s.fada = nn.LayerNorm(DIM, elementwise_affine=False), nn.Linear(DIM, 2 * DIM)
            s.out = nn.Linear(DIM, 3 * PATCH * PATCH)
            s.rp = nn.Sequential(nn.Linear(DIM, 2048), nn.SiLU(), nn.Linear(2048, enc_dim)) if enc_dim else None
            for m in (s.fada, s.out):
                nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)

        def forward(s, z, t, y):
            f = torch.exp(-math.log(1e4) * torch.arange(128, device=t.device) / 128) * t[:, None] * 1000
            c = F.silu(s.temb(torch.cat([f.sin(), f.cos()], 1)) + s.cemb(y))
            x = s.inp(F.pixel_unshuffle(z, PATCH).flatten(2).transpose(1, 2)) + s.pos
            hs, feat = [], None
            for i, b in enumerate(s.blocks):
                if i >= DEPTH - DEPTH // 2:
                    x = s.skip[DEPTH - 1 - i](torch.cat([x, hs.pop()], -1))
                x = b(x, c)
                if i == REPA_AT - 1 and s.rp is not None:
                    feat = s.rp(x)
                if i < DEPTH // 2:
                    hs.append(x)
            sh, sc = s.fada(c).chunk(2, -1)
            x = s.out(mod(s.fn(x), sh, sc))
            n = CANVAS // PATCH
            return F.pixel_shuffle(x.transpose(1, 2).reshape(len(z), -1, n, n), PATCH), feat

    return Net()


def smi():
    q = "--query-gpu=utilization.gpu,power.draw,memory.used"
    return subprocess.run(["nvidia-smi", q, "--format=csv,noheader,nounits"], check=False, capture_output=True, text=True).stdout.strip()


def main():
    import torch
    torch.set_float32_matmul_precision("high")
    os.makedirs(OUT, exist_ok=True)
    im, mask, vec = (torch.from_numpy(a).cuda() for a in data())
    import torch.nn.functional as F
    enc = None
    if REPA:
        from transformers import AutoImageProcessor, AutoModel
        enc = AutoModel.from_pretrained(REPA, torch_dtype=torch.bfloat16).cuda().eval().requires_grad_(False)
        pp = AutoImageProcessor.from_pretrained(REPA)
        e_mean, e_std = (torch.tensor(v, device="cuda")[:, None, None] for v in (pp.image_mean, pp.image_std))
        skip = 1 + getattr(enc.config, "num_register_tokens", 0)  # v3's registers sit after CLS

    def target(x0):
        """The encoder's patch grid of the clean sprite, laid on the model's token grid. Integer NEAREST past
        224 and bilinear to it (dino_c2st's way in), from the flipped batch, which is why it is not cached."""
        u = F.interpolate(F.interpolate((x0 + 1) / 2, scale_factor=-(-224 // CANVAS), mode="nearest"),
                          size=(224, 224), mode="bilinear", antialias=True)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            h = enc(pixel_values=(u - e_mean) / e_std).last_hidden_state[:, skip:].float()
        g, n = math.isqrt(h.shape[1]), CANVAS // PATCH
        h = F.interpolate(h.transpose(1, 2).reshape(len(x0), -1, g, g), size=(n, n), mode="bilinear")
        return h.flatten(2).transpose(1, 2)

    net = build(enc.config.hidden_size if enc else 0).cuda()
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.0f}M params, {(CANVAS // PATCH) ** 2} tokens", flush=True)
    fwd = torch.compile(net) if COMPILE else net
    opt = torch.optim.AdamW(net.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0)
    state = {"step": 0, "train_s": 0.0, "best": float("inf"), "evals": [], "smi": []}
    if os.path.exists(f"{OUT}/last.pt"):
        ck = torch.load(f"{OUT}/last.pt")
        net.load_state_dict(ck["net"]), opt.load_state_dict(ck["opt"])
        state = ck["state"]
        print(f"resumed at step {state['step']}, {state['train_s']:.0f}s", flush=True)

    def loss_of(x0, m, y, t, eps):
        z = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
        with torch.autocast("cuda", torch.bfloat16):
            xh, feat = fwd(z, t, y)
            xh = xh.float()
        tt = t.clamp(min=T_MIN)[:, None, None, None]
        err = ((z - xh) / tt - (eps - x0)) ** 2 * m  # v-loss from the x-prediction (JiT)
        return err.sum((1, 2, 3)) / (3 * m.sum((1, 2, 3))), feat

    def batch(idx):
        return im[idx].float() / 127.5 - 1, mask[idx].float(), vec[idx]

    def evaluate():
        g = torch.Generator(device="cuda").manual_seed(0)
        out = []
        with torch.no_grad():
            for t in EVAL_T:
                for i in range(0, N_EVAL, BATCH):
                    x0, m, y = batch(torch.arange(i, min(i + BATCH, N_EVAL), device="cuda"))
                    eps = torch.randn(x0.shape, generator=g, device="cuda")
                    out.append(loss_of(x0, m, y, torch.full((len(x0),), t, device="cuda"), eps)[0].mean().item())
        return float(np.mean(out))

    def save(name):
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "state": state}, f"{OUT}/{name}.pt.tmp")
        os.replace(f"{OUT}/{name}.pt.tmp", f"{OUT}/{name}.pt")

    n_tr, last_eval, last_ck, t_step = len(im) - N_EVAL, state["train_s"], state["train_s"], []
    torch.cuda.reset_peak_memory_stats()
    while state["train_s"] < TRAIN_S:
        t0 = time.time()
        idx = N_EVAL + torch.randint(0, n_tr, (BATCH,), device="cuda")
        x0, m, y = batch(idx)
        flip = torch.rand(BATCH, device="cuda") < 0.5
        x0, m = torch.where(flip[:, None, None, None], x0.flip(-1), x0), torch.where(flip[:, None, None, None], m.flip(-1), m)
        y = y * (torch.rand(BATCH, 1, device="cuda") >= DROP)  # a zero vector is the unconditional branch
        t = torch.sigmoid(torch.randn(BATCH, device="cuda") + T_MU)
        fl, feat = loss_of(x0, m, y, t, torch.randn_like(x0))
        loss = fl.mean()
        if enc is not None:
            cos = F.cosine_similarity(feat.float(), target(x0), -1).mean()
            loss = loss + REPA_W * (1 - cos)
        for gr in opt.param_groups:  # 500 steps of linear warmup, from the step count so a resume keeps it
            gr["lr"] = LR * min(1.0, (state["step"] + 1) / 500)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()
        dt = time.time() - t0
        state["step"] += 1
        state["train_s"] += dt
        if state["step"] > 20:  # compile and autotune sit in the first steps
            t_step.append(dt)
        if state["step"] % 100 == 0:
            state["smi"].append(smi())
            print(f"step {state['step']} {state['train_s']:.0f}s loss {fl.mean().item():.4f} "
                  + (f"repa cos {cos.item():.3f} " if enc is not None else "")
                  + f"{np.mean(t_step[-100:]):.3f}s/step  smi {state['smi'][-1]}", flush=True)
        if state["train_s"] - last_eval >= EVAL_S or state["train_s"] >= TRAIN_S:
            last_eval = state["train_s"]
            ev = evaluate()
            state["evals"].append((state["step"], round(state["train_s"]), ev))
            print(f"eval step {state['step']} {state['train_s']:.0f}s {ev:.4f}", flush=True)
            if ev < state["best"]:
                state["best"] = ev
                save("best")
        if state["train_s"] - last_ck >= CKPT_S:
            last_ck = state["train_s"]
            save("last")
    save("last")
    rep = {"repa": REPA, "repa_w": REPA_W if REPA else None, "dim": DIM, "depth": DEPTH, "patch": PATCH, "batch": BATCH, "t_mu": T_MU, "lr": LR,
           "params_M": round(sum(p.numel() for p in net.parameters()) / 1e6, 1),
           "s_per_step": round(float(np.median(t_step)), 4), "img_per_s": round(BATCH / float(np.median(t_step)), 1),
           "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "smi": state["smi"][-3:],
           "steps": state["step"], "train_s": round(state["train_s"]), "evals": state["evals"]}
    with open(f"{OUT}/gate.json", "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "evals"}), flush=True)
    sample(net, vec[:16])


def sample(net, y, steps=50, cfg=3.0):
    """16 eval captions, Euler on v from the x-prediction, CFG on x: a look, not a score."""
    import torch
    from PIL import Image
    g = torch.Generator(device="cuda").manual_seed(0)
    z = torch.randn((len(y), 3, CANVAS, CANVAS), generator=g, device="cuda")
    ts = torch.linspace(1, 0, steps + 1, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for a, b in itertools.pairwise(ts):
            t = a.expand(len(y))
            xh = net(torch.cat([z, z]), torch.cat([t, t]), torch.cat([y, torch.zeros_like(y)]))[0].float()
            xc, xu = xh.chunk(2)
            x = xu + cfg * (xc - xu)
            z = z + (b - a) * (z - x) / a.clamp(min=T_MIN)
    a = ((z.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    grid = a.reshape(4, 4, CANVAS, CANVAS, 3).transpose(0, 2, 1, 3, 4).reshape(4 * CANVAS, 4 * CANVAS, 3)
    Image.fromarray(grid).resize((8 * CANVAS, 8 * CANVAS), Image.NEAREST).save(f"{OUT}/samples.png")


if __name__ == "__main__":
    main()
