"""A discrete pixel refiner: palette indices from a soft native image, decoded by
masked iterative sampling (MaskGIT, Chang et al. 2022) over the pixels.

Why it exists. The flow model's x0 is an MSE estimate, so where real art dithers it
predicts the dither's mean tone (§ 14jx): 0-3% of generated windows dither against
~17-20% of real ones. A fixed threshold matrix (`iris_palsample.ordered`) puts the
pattern back, but the threshold assumes a phase, and real art has none. Over 598
images with checker dither, the lighter colour sits on (x+y) even in 47.7% of
windows, and 37% of the images mix both phases (scratchpad/dither_vocab/phase.py).
A per-pixel classifier sees a flat mid-tone, finds both phases equally likely, and
can only answer with the mean. Revealing pixels a few at a time breaks that tie.
The first pixels revealed fix the phase locally, and the network has learned from
real art how the rest of the pattern follows from them. The same mechanism covers
what else gets averaged away, like anti-aliasing steps and one-pixel outlines.

Training pairs come from real gated art alone. The target is the image
quantised to a 16-colour Oklab k-means palette, which is what the sampler hands
over. The condition is that image Gaussian-blurred in Oklab, to stand in for the
generator's softness, plus a random subset of the true pixels.

    python probes/pix_render.py train        # 30-min checkpoints in OUT
    python probes/pix_render.py eval         # held-out real: nearest / ordered / render
"""
import math
import os
import pickle
import sys
import time

import numpy as np

DATA = "scratchpad/iris_caption/data.pkl"
OUT = os.environ.get("PIX_RENDER_OUT", "scratchpad/pix_render")
CROP, NCOL, FEAT = 64, 16, 32
WIDTH = int(os.environ.get("WIDTH", "64"))
# gate 2 draws with the prompt's colour budget (8-64), so training on a fixed 16 would meet a palette size it never saw
NCOLS = [int(k) for k in os.environ.get("NCOLS", str(NCOL)).split(",")]
BATCH = int(os.environ.get("BATCH", "16"))
HOURS = float(os.environ.get("HOURS", "2"))
EVAL_S = 1800
ROUNDS = int(os.environ.get("ROUNDS", "8"))
TEMP = float(os.environ.get("TEMP", "1.0"))
# v2's inputs: Iris's own x0 at the decode's t beside the pixels it was noised from
# (`pairs`), because a Gaussian blur is a guess at the generator's softness and the
# refiner meets the real thing - MSE mixtures, not a symmetric kernel
PAIRS = os.environ.get("PIX_PAIRS")
N_PAIRS = int(os.environ.get("N_PAIRS", "3000"))


def net(width=WIDTH):
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, dil):
            super().__init__()
            self.a = nn.Conv2d(width, width, 3, padding=dil, dilation=dil)
            self.b = nn.Conv2d(width, width, 3, padding=1)

        def forward(self, x):
            return x + self.b(nn.functional.gelu(self.a(nn.functional.gelu(x))))

    class Render(nn.Module):
        # in: soft Oklab 3, its two nearest palette colours 6, revealed Oklab 3, revealed mask 1
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv2d(13 + FEAT, width, 3, padding=1)
            # dilations reach ~40 px: a dither's phase has to agree across a whole ramp
            self.body = nn.Sequential(*[Block(d) for d in (1, 2, 4, 8, 1, 2, 4, 8, 1)])
            self.head = nn.Conv2d(width, FEAT, 1)
            self.phi = nn.Sequential(nn.Linear(3, FEAT), nn.GELU(), nn.Linear(FEAT, FEAT))
            self.w = nn.Parameter(torch.tensor(20.0))

        def forward(self, soft, pal, rev, mask):
            """soft/rev (b,3,h,w) Oklab, pal (b,n,3), mask (b,1,h,w) -> logits (b,n,h,w)."""
            b, _, h, w = soft.shape
            x = soft.permute(0, 2, 3, 1).reshape(b, -1, 3)
            d = torch.cdist(x, pal)  # (b, hw, n)
            two = torch.gather(pal, 1, d.topk(2, -1, largest=False).indices.reshape(b, -1, 1).expand(-1, -1, 3))
            two = two.reshape(b, h, w, 6).permute(0, 3, 1, 2)
            ph = self.phi(pal)  # (b, n, F): the palette as a set, so its pooled embedding is the context
            ctx = ph.mean(1)[:, :, None, None].expand(-1, -1, h, w)
            with torch.autocast("cuda", torch.bfloat16, enabled=soft.is_cuda):
                f = self.head(self.body(self.stem(torch.cat([soft, two, rev * mask, mask, ctx], 1)))).float()
            logit = torch.einsum("bfhw,bnf->bnhw", f, ph) / math.sqrt(FEAT)
            # nearest-colour is the zero-feature answer, so the net learns only where to depart from it
            return logit - self.w * (d ** 2).transpose(1, 2).reshape(b, -1, h, w)
    return Render()


def blur(lab, sigma):
    """lab (b,3,h,w); a per-sample Gaussian, reflect-padded."""
    import torch
    import torch.nn.functional as F
    r = 3
    t = torch.arange(-r, r + 1, dtype=lab.dtype, device=lab.device)
    out = []
    for x, s in zip(lab, sigma):
        k = torch.exp(-t ** 2 / (2 * float(s) ** 2))
        k = k / k.sum()
        y = F.conv2d(F.pad(x[:, None], (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
        y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
        out.append(y[:, 0])
    return torch.stack(out)


def quantise(lab, k=NCOL):
    """lab (b,h,w,3) -> palette (b,k,3), indices (b,h,w): the sampler's own palette fit."""
    import torch

    from probes.iris_palsample import kmeans
    b, h, w, _ = lab.shape
    x = lab.reshape(b, -1, 3)
    pal = kmeans(x, k, iters=8)
    return pal, torch.cdist(x, pal).argmin(-1).reshape(b, h, w)


def to_lab(imgs, dev="cpu"):
    import torch

    from probes.iris_palsample import oklab
    return oklab(torch.from_numpy(np.stack(imgs)).to(dev).float() / 127.5 - 1)


def batch(d, rng, n=BATCH, dev="cpu"):
    """-> soft (b,3,h,w), pal, idx (b,h,w), clean lab (b,3,h,w)."""
    import torch
    imgs, softs = [], []
    while len(imgs) < n:
        a = d[rng.integers(len(d))]
        a, s = a if isinstance(a, tuple) else (a, None)
        h, w = a.shape[:2]
        if h < CROP or w < CROP:
            continue
        y, x = rng.integers(0, h - CROP + 1), rng.integers(0, w - CROP + 1)
        k, f = rng.integers(4), rng.integers(2)
        for z, out in ((a, imgs), (s, softs)):
            if z is not None:
                c = np.rot90(z[y:y + CROP, x:x + CROP], k)
                out.append(np.ascontiguousarray(c[:, ::-1] if f else c))
    pal, idx = quantise(to_lab(imgs, dev), int(rng.choice(NCOLS)))
    clean = torch.gather(pal, 1, idx.reshape(n, -1, 1).expand(-1, -1, 3)).reshape(n, CROP, CROP, 3).permute(0, 3, 1, 2)
    if softs:
        soft = torch.from_numpy(np.stack(softs)).float().to(dev).permute(0, 3, 1, 2)
    else:
        soft = blur(clean, rng.uniform(0.4, 1.4, n)) + 0.01 * torch.randn(clean.shape, device=dev)
    return soft, pal, idx, clean


def masked_loss(m, soft, pal, idx, clean, rng):
    import torch
    n = len(soft)
    hide = torch.from_numpy(np.cos(np.pi / 2 * rng.uniform(0, 1, n))).float()  # MaskGIT's cosine schedule
    mask = (torch.rand(n, 1, CROP, CROP, device=soft.device) >= hide[:, None, None, None].to(soft.device)).float()  # 1 = revealed
    logit = m(soft, pal, clean, mask)
    # a crop with fewer colours than k gets k-means' duplicate slots (31% of scene crops at k 16, 76% at 64), which
    # score identically, so per-slot CE paid ln 2 on them for nothing: the target is the colour, any copy of it
    b, k, h, w = logit.shape
    # k-means' duplicates are exact copies; cdist's matmul path put 1.7e-4 on its own diagonal at k 64, so a 1e-6
    # threshold left pixels in no group and CE went NaN in pix_adv's first anchor step
    same = (pal[:, :, None] == pal[:, None]).all(-1)
    grp = same.gather(1, idx.reshape(b, -1, 1).expand(-1, -1, k)).reshape(b, h, w, k).permute(0, 3, 1, 2)
    ce = -torch.logsumexp(torch.log_softmax(logit, 1).masked_fill(~grp, -torch.inf), 1)
    return (ce * (1 - mask[:, 0])).sum() / (1 - mask[:, 0]).sum().clamp(min=1)


def render(m, soft, pal, rounds=None, temp=None, seed=0, record=None):
    """soft (b,3,h,w) Oklab, pal (b,n,3) -> indices (b,h,w). A list in `record` gets each round's inputs and what it
    committed, (rev, mask, new), so pix_adv can replay the rounds with gradients on exactly the draw's sampler."""
    import torch
    rounds, temp = rounds or ROUNDS, temp or TEMP
    dev = soft.device
    g = torch.Generator(dev).manual_seed(seed)
    b, _, h, w = soft.shape
    mask = soft.new_zeros(b, 1, h, w)
    rev = torch.zeros_like(soft)
    idx = torch.zeros(b, h, w, dtype=torch.long, device=dev)
    for r in range(rounds):
        with torch.no_grad():
            logit = m(soft, pal, rev, mask) / temp
        gum = -torch.log(-torch.log(torch.rand(logit.shape, generator=g, device=dev).clamp(1e-9, 1)))
        pick = (logit + gum).argmax(1)
        conf = torch.log_softmax(logit, 1).gather(1, pick[:, None])[:, 0]
        # confidence noise anneals to zero, as in MaskGIT, so early rounds spread out
        conf = conf + (1 - (r + 1) / rounds) * -torch.log(-torch.log(torch.rand(conf.shape, generator=g, device=dev).clamp(1e-9, 1)))
        conf = torch.where(mask[:, 0] > 0, torch.full_like(conf, -1e9), conf)
        keep = round(h * w * (1 - math.cos(math.pi / 2 * (r + 1) / rounds)))
        thr = conf.reshape(b, -1).topk(max(keep - int(mask[0].sum()), 1), -1).values[:, -1:, None]
        new = (conf >= thr.reshape(b, 1, 1)) & (mask[:, 0] == 0)
        if record is not None:
            record.append((rev, mask, new))
        idx = torch.where(new, pick, idx)
        mask = mask + new[:, None].float()
        rev = torch.gather(pal, 1, idx.reshape(b, -1, 1).expand(-1, -1, 3)).reshape(b, h, w, 3).permute(0, 3, 1, 2)
    return idx


def split():
    if PAIRS:
        with open(PAIRS, "rb") as fh:
            d = [(r[1], r[2]) for r in pickle.load(fh)]  # (id, real, x0) or, for scene pairs, (id, real, x0, caption)
        return [a for i, a in enumerate(d) if i % 20], [a for i, a in enumerate(d) if not i % 20]
    with open(DATA, "rb") as fh:
        d = [a for _, a, _ in pickle.load(fh)]
    return [a for i, a in enumerate(d) if i % 20], [a for i, a in enumerate(d) if not i % 20]


def train():
    import torch

    from pad import util
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "12")))
    torch.set_float32_matmul_precision("high")
    dev = torch.device(util.device())
    if dev.type == "cuda" and os.environ.get("VRAM_FRACTION"):
        # beside a LoRA run: an overrun fails this job, not the one that owns the card
        torch.cuda.set_per_process_memory_fraction(float(os.environ["VRAM_FRACTION"]))
    os.makedirs(OUT, exist_ok=True)
    tr, ho = split()
    m = net().to(dev)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    step, spent, best = 0, 0.0, float("inf")
    if os.path.exists(f"{OUT}/last.pt"):
        s = torch.load(f"{OUT}/last.pt", map_location=dev)
        m.load_state_dict(s["m"]); opt.load_state_dict(s["opt"]); step, spent, best = s["step"], s["spent"], s["best"]
    rng, hrng = np.random.default_rng(step), np.random.default_rng(12345)
    held = [batch(ho, hrng, dev=dev) for _ in range(8)]  # fixed held-out batches, so evals compare
    t0, last_eval, run = time.time() - spent, spent, []
    while spent < HOURS * 3600:
        loss = masked_loss(m, *batch(tr, rng, dev=dev), rng)
        # constant 1e-3 unclipped on the SANA pairs: held-out CE 1.38 at 30 min, 2.01 at 1 h (paradigm.md gate 2)
        for gr in opt.param_groups:
            gr["lr"] = 1e-3 * 0.5 * (1 + math.cos(math.pi * min(spent / (HOURS * 3600), 1)))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        step += 1; spent = time.time() - t0; run.append(loss.item())
        if step % 50 == 0:
            print(f"step {step} {spent:.0f}s loss {np.mean(run[-50:]):.4f}", flush=True)
        if spent - last_eval >= EVAL_S or spent >= HOURS * 3600:
            last_eval = spent
            with torch.no_grad():
                hl = float(np.mean([masked_loss(m, *h, np.random.default_rng(k)).item() for k, h in enumerate(held)]))
            state = {"m": m.state_dict(), "opt": opt.state_dict(), "step": step, "spent": spent, "best": min(best, hl)}
            torch.save(state, f"{OUT}/last.pt")
            if hl < best:
                best = hl
                torch.save(state, f"{OUT}/best.pt")
            print(f"eval step {step} {spent:.0f}s held-out masked CE {hl:.4f} best {best:.4f}", flush=True)


def load(path=None):
    import torch
    sd = torch.load(path or f"{OUT}/best.pt", map_location="cpu")["m"]
    m = net(sd["stem.weight"].shape[0])  # the checkpoint's width, not this process's WIDTH env
    m.load_state_dict(sd)
    return m.eval()


def paint(pal, idx):
    import torch

    from probes.iris_palsample import from_oklab
    b, h, w = idx.shape
    lab = torch.gather(pal, 1, idx.reshape(b, -1, 1).expand(-1, -1, 3))
    return ((from_oklab(lab) + 1) * 127.5).round().clamp(0, 255).byte().reshape(b, h, w, 3).numpy()


def evaluate():
    """Held-out real crops blurred at sigma 0.9: which decoder gives pixels a critic
    cannot tell from the real crops' own quantised pixels?"""
    import torch

    from pad import dither
    from probes import c2st
    from probes.iris_palsample import isolated, ordered
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "12")))
    _, ho = split()
    m = load()
    rng = np.random.default_rng(7)
    arms = {"quantised": [], "nearest": [], "ordered": [], "render": []}
    for _ in range(12):
        soft, pal, idx, clean = batch(ho, rng)
        soft = blur(clean, [0.9] * len(clean))
        arms["quantised"] += list(paint(pal, idx))
        lab = soft.permute(0, 2, 3, 1)
        arms["nearest"] += list(paint(pal, torch.cdist(lab.reshape(len(lab), -1, 3), pal).argmin(-1).reshape(idx.shape)))
        o = ordered(lab, pal)
        arms["ordered"] += list(paint(pal, torch.cdist(o.reshape(len(o), -1, 3), pal).argmin(-1).reshape(idx.shape)))
        arms["render"] += list(paint(pal, render(m, soft, pal)))
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(f"{OUT}/eval.npz", **{k: np.stack(v) for k, v in arms.items()})
    real = arms["quantised"]
    for k, v in arms.items():
        acc = np.mean([(a == q).all(-1).mean() for a, q in zip(v, real)])
        dith = np.mean([dither.of(a) for a in v])
        line = f"{k:10s} pixel-exact {acc:.3f}  dither {dith:.4f}  isolated {np.mean([isolated(a) for a in v]):.4f}"
        if k != "quantised":
            # each fake crop against the other crops' real pixels: folds split by crop
            a, _, _ = c2st.auc(v, real[len(real) // 2:] + real[:len(real) // 2], seed=0)
            line += f"  C2ST AUC {a:.3f}"
        print(line, flush=True)


def pairs():
    """-> PIX_PAIRS: (id, native uint8, Oklab float16 x0) for N_PAIRS training images,
    each noised once at t ~ U(0.02, 0.3) - the span where the sampler's palette is
    frozen and the refiner decodes - and denoised by the LoRA in LORA under its caption.
    The matched bench's 64 reals are left out, so the bench stays held out."""
    import json

    import iris3b.text  # noqa: F401  (registers the encoder)
    import torch
    import torch.nn.functional as F
    from iris3b.registry import TEXT_ENCODERS
    from peft import LoraConfig, inject_adapter_in_model

    from probes import iris_caption as ic
    from probes.iris_lora import RANK, TARGETS
    from probes.iris_palsample import oklab
    with open("scratchpad/matched/real_ids.json") as fh:
        bench = set(json.load(fh))
    ds = ic.tagged([r for r in ic.data() if r[1].shape[0] * r[1].shape[1] <= ic.AREA])
    ds = [r for r in ds if r[0] not in bench and min(r[1].shape[:2]) >= CROP]
    rng = np.random.default_rng(0)
    ds = [ds[i] for i in rng.permutation(len(ds))[:N_PAIRS]]
    cfg = ic.config()
    enc = TEXT_ENCODERS.build(cfg.text_encoder.name, cfg.text_encoder, device="cpu")
    model = inject_adapter_in_model(LoraConfig(r=RANK, lora_alpha=RANK, target_modules=TARGETS),
                                    ic.load(cfg).requires_grad_(False).cpu())
    model.load_state_dict({k: v.to(torch.bfloat16) for k, v in torch.load(os.environ["LORA"])["lora"].items()},
                          strict=False)
    model.eval()
    pos = [m._pos_cache for m in model.modules() if hasattr(m, "_pos_cache")]
    out, t0 = [], time.time()
    for c0 in range(0, len(ds), 500):  # 500 captions of tokens is ~3 GB of RAM; the encoder and DiT take turns
        chunk = ds[c0:c0 + 500]
        enc.to("cuda")
        ys = []
        with torch.no_grad():
            for i in range(0, len(chunk), 8):
                e = enc.encode([c for _, _, c in chunk[i:i + 8]])
                ys += [y[m.bool()].to(torch.bfloat16).cpu() for y, m in zip(e.embeddings, e.mask)]
        enc.to("cpu")
        torch.cuda.empty_cache()
        model.cuda()
        with torch.no_grad():
            for (iid, a, _), y in zip(chunk, ys):
                x = torch.from_numpy(a).cuda().permute(2, 0, 1).float() / 127.5 - 1
                x = x.repeat_interleave(ic.K, 1).repeat_interleave(ic.K, 2)[None]
                t = float(rng.uniform(0.02, 0.3))
                xt = (1 - t) * x + t * torch.randn_like(x)
                for c in pos:
                    c.clear()
                with torch.autocast("cuda", torch.bfloat16):
                    v = model(xt, torch.full((1,), t * 1000, device="cuda"), y[None].cuda(),
                              y_mask=torch.ones(1, len(y), dtype=torch.long, device="cuda")).x
                x0 = F.avg_pool2d((xt - t * v.float()).clamp(-1, 1), ic.K)[0].permute(1, 2, 0)
                out.append((iid, a, oklab(x0).half().cpu().numpy()))
        model.cpu()
        torch.cuda.empty_cache()
        print(f"pairs {len(out)}/{len(ds)} {time.time() - t0:.0f}s", flush=True)
    with open(PAIRS, "wb") as fh:
        pickle.dump(out, fh)


if __name__ == "__main__":
    {"train": train, "eval": evaluate, "pairs": pairs}[sys.argv[1]]()
