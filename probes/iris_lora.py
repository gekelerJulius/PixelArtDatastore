"""Gate 3b of docs/generation/first-approach.md: with LoRA training the body,
does the categorical head beat Iris's own MSE head? § 14js showed that a head
on the *frozen* body loses. That probe could not tell "CE is wrong" apart from
"the frozen features do not carry exact colour", and this one can.

Gate 3's head was built to lose, three ways: its weights could not reach the
logit slope that tells two adjacent 8-bit levels apart (AdamW at 1e-3 for
3.7k steps, every weight under 1.2 and p(true level) 0.004 on a flat colour);
it had no timestep; and it read the block-24 tokens, skipping the per-pixel
stage (`pixel_blocks`) that Iris paints its pixels with. So this head is
centred on the stock answer instead of learning one from scratch:

* each channel of an art pixel is a discretised logistic over the 256 levels
  (PixelCNN++'s likelihood, DDPM's decoder term), centred on Iris's own
  x0 = x_t - t v averaged over the k x k block, with log scale a + b log t
  fitted to the stock error before training starts;
* plus logits from the pixel stage's last hidden state (16 display pixels x
  16 channels per art pixel, through Iris's own final RMSNorm), whose last
  layer starts at zero. At step 0 its argmax is the rounded stock answer, so
  training can only add what CE knows.

Three arms on the same crops, steps, t and noise (each step seeds its own
draws, so the arms see identical batches and a resumed run sees what it
would have):

* `mse`: LoRA at r = 64 on every block Linear (§ 14jr's set), trained by
  Iris's own loss, MSE on v = eps - x. It is read the way gate 3 read the
  stock head: x0 = x_t - t v, block-medianed and rounded;
* `head`: the kill-gate. The body is frozen and only the head trains, by CE,
  for 15 minutes. It must beat the modal-colour baseline (0.443 raw exact at
  t = 0.1) before `ce` is booked;
* `ce`: the same LoRA plus the head warm from `head`, trained by MSE + lam CE,
  so the velocity field the sampler follows stays Iris's. lam is fixed at
  step 0 so both losses pull LoRA equally hard (gradient norms over 4
  batches), and it is stored in the checkpoint. Read raw, by argmax.

The win rule (owner, 2026-10-20): both arms are median-cut to the truth's
colour count and scored on the partition that leaves (`partition`), so
neither is handed the true palette and neither is scored on exact values a
quantiser cannot know. `ce` must be within 0.02 of `mse` there (paired lower
bound >= -0.02 at t <= 0.1), and its raw median colour count must be at most
1.5x the truth's. Exact and the true-palette snap (an oracle, so an upper
bound) are reported beside it. The first form of the rule (ce's raw exact
against mse's palette-snapped structure) handed mse the answer's palette.

All three use the empty prompt, which § 14js found enough for CE against MSE.
Training t is logit-normal, the schedule § 14jr's bench used. Gate 3's 256
held-out crops are scored with the same metrics (exact, palette-snapped
structure, colour count), and the comparison is paired per crop across the
arms.

Each arm checkpoints on a 30-minute train-time clock (`last.pt`, plus
`best.pt` on structure at t = 0.1) under OUT/<arm>/, and a rerun resumes.

    systemctl --user stop pad-pipeline.scope
    ./gpu-job.sh iris-lora env -u PYTHONPATH PYTHONPATH=$PWD sh -c \
        '.venv/bin/python probes/iris_lora.py mse && .venv/bin/python probes/iris_lora.py head'
    # head's eval clears 0.443 at t = 0.1, then:
    ./gpu-job.sh iris-lora-ce env -u PYTHONPATH PYTHONPATH=$PWD sh -c \
        '.venv/bin/python probes/iris_lora.py ce && .venv/bin/python probes/iris_lora.py --report'
    # the same noise through stock / mse / ce, into OUT/samples.png:
    .venv/bin/python probes/iris_lora.py --sample
"""
import json
import os
import sys
import time

import numpy as np

from pad import util
from probes.iris_head import EVAL_T, N_EVAL, NATIVE, K, crops, score
from probes.iris_head import OUT as HEAD_OUT
from probes.iris_roundtrip import config, load

OUT = os.environ.get("IRIS_LORA_OUT", "scratchpad/iris_lora")
STEPS = int(os.environ.get("STEPS", "3000"))
EVAL_N = int(os.environ.get("EVAL_N", str(N_EVAL)))  # a smoke run scores fewer
# batch 2: § 14jr's card is saturated at b1 (1.64 -> 1.60 img/s at b2), and two
# crops a step halve the gradient noise for the same images per second
BATCH, EVAL_S = 2, 1800
# not RANK: torch.distributed reads that name as the process rank
RANK = int(os.environ.get("LORA_RANK", "64"))
LR_LORA, LR_HEAD = 1e-4, 1e-3  # the head's rate is gate 3's
HEAD_S = 900  # the kill-gate's budget
# three empty-prompt seeds (the condition every arm trained on), then three text
# prompts to see whether prompt following survived LoRA trained without text
PROMPTS = ["", "", "", "pixel art sprite of a knight in armour", "pixel art forest tile",
           "pixel art icon of a red potion bottle"]
CFG, SHIFT, SAMPLE_STEPS, READ_T = 3.0, 4.0, 50, 0.02  # shift is Iris's config; the head reads at t > 0
MODAL, WIN_MARGIN, COLOUR_X = 0.443, 0.02, 1.5  # § 14js's baseline; the owner's win rule
# gate 4 (owner, 2026-10-20): up to SLOTS colours as tokens, a bigger palette is
# "none" (73.7% of gated rows fit, 58.9% of pref >= 4); each condition is dropped
# to "none" / "unknown" on DROP of steps so the generator also runs without one
SLOTS, DROP, SWAP_T, SWAP_MIN = 64, 0.25, 0.5, 0.3
TARGETS = ["q_proj", "k_proj", "v_proj", "attn_gate", "attn_proj", "q_proj_x", "k_proj_x", "v_proj_x",
           "q_proj_y", "k_proj_y", "v_proj_y", "proj_x", "proj_y", "attn_gate_x", "attn_gate_y",
           "w1", "w2", "w3"]


def partition(truth, pred):
    """The realistic snap, scored without exact values: pred cut to the truth's
    colour count, its groups matched one-to-one to the truth's colours, and the
    share of pixels whose group is right. Exact equality would be unfair to a
    snap, and a palette two levels off is still clean pixel art.

    The cut is median-cut to 256 groups, then single-linkage merges of the
    closest groups down to the count. Median-cut straight to the count was the
    first form and measured the output's noise, not its structure: the truth
    plus sigma = 1 of noise scored 0.467 against 0.983 clean, because the
    background's noise cloud outweighs a 20-pixel colour and takes its boxes
    (k-means++ seeding fails the same way, 0.575 at sigma = 2). Merged, the
    truth plus sigma = 2 keeps 0.992 / 0.955 / 0.917 on crops of < 16 / 16-32 /
    32-64 colours. Crops over 256 colours (25 of 256, up to 10,089) cut to 256
    for both arms. truth, pred: (n, n, 3) uint8."""
    from PIL import Image
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.optimize import linear_sum_assignment
    pal, want = np.unique(truth.reshape(-1, 3), axis=0, return_inverse=True)
    k = min(len(pal), 256)
    q = Image.fromarray(pred).quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    got = np.asarray(q).reshape(-1)
    used = np.unique(got)
    if len(used) > k:
        cent = np.array(q.getpalette()[:768], float).reshape(-1, 3)
        lut = np.zeros(256, np.int64)
        lut[used] = fcluster(linkage(cent[used], "single"), k, "maxclust")
        got = lut[got]
    hits = np.zeros((len(pal), max(len(pal), int(got.max()) + 1)), np.int64)
    np.add.at(hits, (want.reshape(-1), got), 1)
    r, c = linear_sum_assignment(hits, maximize=True)
    return float(hits[r, c].sum() / want.size)


def palette(crop):
    """crop (n, n, 3) uint8 -> its colours by pixel share, padded to SLOTS
    (cols (SLOTS, 3) uint8, share (SLOTS,), valid (SLOTS,) bool), and the count.
    valid is all False past SLOTS colours: that image is the no-palette path."""
    cols, cnt = np.unique(crop.reshape(-1, 3), axis=0, return_counts=True)
    out_c, out_s, valid = np.zeros((SLOTS, 3), np.uint8), np.zeros(SLOTS, np.float32), np.zeros(SLOTS, bool)
    if len(cols) <= SLOTS:
        o = np.argsort(-cnt, kind="stable")
        out_c[:len(cols)], out_s[:len(cols)], valid[:len(cols)] = cols[o], cnt[o] / cnt.sum(), True
    return out_c, out_s, valid, len(cols)


def on_palette(a, ref):
    """Share of a's pixels whose colour is one of ref's. a, ref: (..., 3) uint8."""
    def key(u):
        return u.reshape(-1, 3).astype(np.int32) @ np.array([65536, 256, 1], np.int32)
    return float(np.isin(key(a), key(ref)).mean())


def attach_palette(model, paltok, cap):
    """Appends paltok's tokens (read from cap["pal"]) to Iris's text stream. The
    trunk adds y_pos_embedding[:, :len(y)]: the palette's rows are zeros, so its
    tokens are told apart by content and rope position alone."""
    import torch
    pos = model.y_pos_embedding
    model.y_pos_embedding = torch.nn.Parameter(torch.cat([pos.data, pos.new_zeros(1, 1 + SLOTS, pos.shape[-1])], 1),
                                               requires_grad=False)

    def add(m, i, o):
        tok = cap["pal"].to(o.dtype)
        return torch.cat([o, tok.repeat(o.shape[0] // tok.shape[0], 1, 1)], 1)  # x2 under CFG
    model.y_embedder.register_forward_hook(add)


def joint_readout(logits, cols, valid):
    """The head's three channels scored jointly over a given palette: each
    colour's log-probability is the sum of its channels', so the argmax is a
    colour that exists, which a per-channel argmax need not be. logits
    (b, n, n, 3, 256); cols (b, P, 3) long; valid (b, P) bool -> (b, n, n, 3) uint8.
    A row with no valid slot falls back to the free argmax."""
    import torch
    lp = logits.float().log_softmax(-1)
    b, n = lp.shape[:2]
    sc = sum(lp[..., ch, :].gather(-1, cols[:, None, None, :, ch].expand(b, n, n, -1)) for ch in range(3))
    pick = sc.masked_fill(~valid[:, None, None, :], -torch.inf).argmax(-1)
    got = cols[:, None, None, :, :].expand(b, n, n, -1, 3).gather(3, pick[..., None, None].expand(b, n, n, 1, 3))[..., 0, :]
    return torch.where(valid.any(-1)[:, None, None, None], got, lp.argmax(-1)).byte()


def make_paltok(dim):
    """The palette and the colour count as tokens appended to the text stream:
    Iris's trunk is joint attention over text and image tokens and never masks,
    so a token there is read the way text is. Slot = Fourier(RGB) and its pixel
    share through an MLP; empty slots, "none" and an unknown count are learned
    vectors. Default init, not zero: every block RMS-normalises its input, and
    the norm of a zero token has a 1/sqrt(eps) slope."""
    import math

    import torch
    from torch import nn

    class PalTok(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("freq", 2.0 ** torch.arange(6) * math.pi, persistent=False)
            self.slot = nn.Sequential(nn.Linear(37, 1024), nn.GELU(), nn.Linear(1024, dim))
            self.count = nn.Sequential(nn.Linear(12, 1024), nn.GELU(), nn.Linear(1024, dim))
            self.empty, self.none, self.unknown = (nn.Parameter(torch.randn(dim) * 0.02) for _ in range(3))

        def fourier(self, x):
            a = x[..., None] * self.freq
            return torch.cat([a.sin(), a.cos()], -1).flatten(-2)

        def forward(self, cols, share, valid, count, known):
            """cols (b, P, 3) long, share (b, P), valid (b, P), count (b,), known (b,) -> (b, 1 + P, dim)."""
            f = torch.cat([self.fourier(cols.float() / 127.5 - 1), share[..., None].clamp_min(1e-6).log() / 10], -1)
            slots = torch.where(valid[..., None], self.slot(f), self.empty)
            slots = torch.where(valid.any(-1)[:, None, None], slots, self.none)  # no palette: every slot says so
            c = torch.where(known[:, None], self.count(self.fourier(count.float().log2()[:, None] / 8)), self.unknown)
            return torch.cat([c[:, None], slots], 1)

    return PalTok()


def dlogistic(mu, log_s):
    """Log-probabilities of the 256 levels under a logistic(mu, s) binned on the
    8-bit grid in [-1, 1], the end bins taking the tails. mu, log_s: (...)."""
    import torch
    import torch.nn.functional as F
    inv = torch.exp(-log_s).unsqueeze(-1)
    d = torch.linspace(-1, 1, 256, device=mu.device) - mu.unsqueeze(-1)
    hi, lo = (d + 1 / 255) * inv, (d - 1 / 255) * inv
    # log(sig(hi) - sig(lo)) without the cancellation: sig(hi) sig(-lo) (1 - e^(lo - hi))
    mid = F.logsigmoid(hi) + F.logsigmoid(-lo) + torch.log(-torch.expm1(-2 / 255 * inv))
    return torch.cat([F.logsigmoid(hi[..., :1]), mid[..., 1:-1], F.logsigmoid(-lo[..., -1:])], -1)


def make_head(norm, ab):
    """norm: Iris's final RMSNorm (frozen); ab: the fitted (a, b) of log s."""
    import torch
    from torch import nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = [norm]  # a list, so its frozen weights stay out of this state_dict
            self.ab = nn.Parameter(torch.tensor(ab, dtype=torch.float32))
            self.res = nn.Sequential(nn.Linear(K * K * 16, 256), nn.GELU(), nn.Linear(256, 3 * 256 + 3))
            nn.init.zeros_(self.res[2].weight)
            nn.init.zeros_(self.res[2].bias)

        def forward(self, hid, mu, t):
            """hid: (b, n, n, K*K, 16) pixel-stage states; mu: (b, n, n, 3); t: (b,)."""
            b, n = mu.shape[:2]
            r = self.res(self.norm[0](hid).flatten(3)).float()
            log_s = self.ab[0] + self.ab[1] * torch.log(t).view(-1, 1, 1, 1) + r[..., -3:]
            return dlogistic(mu, log_s) + r[..., :-3].view(b, n, n, 3, 256)

    return Head()


def train(arm):
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, inject_adapter_in_model

    out = f"{OUT}/{arm}"
    os.makedirs(out, exist_ok=True)
    data = crops()  # gate 3's cache: same rows, same split
    ev, tr = data[:N_EVAL][:EVAL_N], data[N_EVAL:]
    cfg = config()
    null = torch.load(f"{HEAD_OUT}/null.pt")
    model = load(cfg).requires_grad_(False)
    groups, lora = [], []
    if arm != "head":
        model = inject_adapter_in_model(LoraConfig(r=RANK, lora_alpha=RANK, target_modules=TARGETS), model)
        lora = [p for n, p in model.named_parameters() if "lora_" in n]
        for p in lora:
            p.data = p.data.float()
        model.activation_checkpointing = "full"  # the only policy that fits (§ 14jr)
        groups.append({"params": lora, "lr": LR_LORA})
    cap = {}
    paltok = None
    if arm == "pal":
        paltok = make_paltok(cfg.model.hidden_size).cuda()
        groups.append({"params": list(paltok.parameters()), "lr": LR_HEAD})
        attach_palette(model, paltok, cap)
    # the input of Iris's output Linear is the per-pixel state it paints from;
    # final_layer sits outside the checkpointed blocks, so the hook sees the live tensor
    model.final_layer.register_forward_hook(lambda m, i, o: cap.__setitem__("h", i[0]))
    patch = cfg.model.patch_size
    head = None
    state = {"step": 0, "train_s": 0.0, "best": -1.0, "evals": [], "lam": None}

    def lora_state():
        return {n: p.detach() for n, p in model.named_parameters() if "lora_" in n}

    def save(name):
        torch.save({"lora": lora_state(), "head": head.state_dict() if head else None,
                    "paltok": paltok.state_dict() if paltok else None,
                    "opt": opt.state_dict(), "state": state}, f"{out}/{name}")

    def forward(xt, t, grad, pal=None):
        """-> v, and the head's logits when there is a head. pal: the palette
        arm's condition, the output of `condition`."""
        b = xt.shape[0]
        if paltok is not None:
            with torch.set_grad_enabled(grad):
                cap["pal"] = paltok(*pal)
        y = null["y"].cuda().to(torch.bfloat16).expand(b, *null["y"].shape[1:])
        m = null["mask"].cuda().expand(b, -1)
        with torch.set_grad_enabled(grad and arm != "head"), torch.autocast("cuda", torch.bfloat16):
            v = model(xt, t * 1000, y, y_mask=m).x
        if head is None:
            return v, None
        g = xt.shape[-1] // patch
        # (b*L, p*p, 16), pixels row-major in their patch -> (b, n, n, K*K, 16)
        h = cap["h"].reshape(b, g, g, patch, patch, -1).permute(0, 1, 3, 2, 4, 5).reshape(b, NATIVE, K, NATIVE, K, -1)
        h = h.permute(0, 1, 3, 2, 4, 5).reshape(b, NATIVE, NATIVE, K * K, -1)
        tv = t.view(-1, 1, 1, 1)
        mu = F.avg_pool2d(xt - tv * v.float(), K).permute(0, 2, 3, 1)
        with torch.set_grad_enabled(grad), torch.autocast("cuda", torch.bfloat16):
            return v, head(h, mu, t)

    def up(u8):
        return (u8.permute(0, 3, 1, 2).float() / 127.5 - 1).repeat_interleave(K, 2).repeat_interleave(K, 3)

    def draw(step):
        """The step's batch, t and noise, the same in every arm."""
        rng = np.random.default_rng(step)
        u8 = torch.from_numpy(tr[rng.integers(0, len(tr), BATCH)]).cuda()
        u8 = torch.rot90(u8, int(rng.integers(4)), (1, 2))  # flips and right angles only
        if rng.random() < 0.5:
            u8 = u8.flip(2)
        g = torch.Generator("cuda").manual_seed(step)
        x = up(u8)
        t = torch.sigmoid(torch.randn(BATCH, generator=g, device="cuda"))
        eps = torch.randn(x.shape, generator=g, device="cuda")
        return u8, x, t, eps, (1 - t.view(-1, 1, 1, 1)) * x + t.view(-1, 1, 1, 1) * eps

    def condition(u8, rng=None):
        """The palette arm's inputs from each crop's own colours; rng drops each
        condition on DROP of crops (training), None keeps them all (eval)."""
        ps = [palette(c) for c in u8.cpu().numpy()]
        cols, share, valid, count = (torch.from_numpy(np.stack(a)).cuda() for a in zip(*ps))
        known = torch.ones(len(ps), dtype=torch.bool, device="cuda")
        if rng is not None:
            valid &= torch.from_numpy(rng.random(len(ps)) >= DROP).cuda()[:, None]
            known &= torch.from_numpy(rng.random(len(ps)) >= DROP).cuda()
        return cols.long(), share, valid, count, known

    def ce_loss(logits, u8):
        # CE in fp32: a bf16 logsumexp over 256 classes is where the error lands
        return F.cross_entropy(logits.float().reshape(-1, 256), u8.long().reshape(-1))

    def fit_scale():
        """(a, b) of log s = a + b log t, from the frozen stock error on 8 batches."""
        ts, ls = [], []
        for step in range(8):
            _, x, _, eps, _ = draw(10**6 + step)  # draws no run trains on
            for t in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8):
                tt = torch.full((BATCH,), t, device="cuda")
                v, _ = forward((1 - t) * x + t * eps, tt, grad=False)
                mu = F.avg_pool2d((1 - t) * x + t * eps - t * v.float(), K)
                err = (mu - F.avg_pool2d(x, K)).float().pow(2).mean().sqrt()
                ts.append(np.log(t))
                ls.append(np.log(float(err) * 3 ** 0.5 / np.pi))  # a logistic's sd is s pi / sqrt 3
        b, a = np.polyfit(ts, ls, 1)
        print(f"{arm}: stock error fits log s = {a:.3f} + {b:.3f} log t", flush=True)
        return float(a), float(b)

    if arm != "mse":
        head = make_head(model.final_layer.norm, (0.0, 0.0)).cuda()
        if arm in ("ce", "pal"):  # warm from the kill-gate's head
            head.load_state_dict(torch.load(f"{OUT}/head/last.pt")["head"])
        elif not os.path.exists(f"{out}/last.pt"):
            head.ab.data = torch.tensor(fit_scale(), device="cuda")
        groups.append({"params": list(head.parameters()), "lr": LR_HEAD})
    opt = torch.optim.AdamW(groups)

    if os.path.exists(f"{out}/last.pt"):
        ck = torch.load(f"{out}/last.pt")
        model.load_state_dict(ck["lora"], strict=False)
        if head:
            head.load_state_dict(ck["head"])
        if paltok:
            paltok.load_state_dict(ck["paltok"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        print(f"{arm}: resumed at step {state['step']}, {state['train_s']:.0f}s", flush=True)

    if arm in ("ce", "pal") and state["lam"] is None:
        def norm(loss):
            opt.zero_grad(set_to_none=True)
            loss.backward()
            return float(torch.cat([p.grad.flatten() for p in lora if p.grad is not None]).norm())
        gm, gc = [], []
        for step in range(4):
            u8, x, t, eps, xt = draw(2 * 10**6 + step)
            model.train()
            pal = condition(u8) if paltok else None
            v, logits = forward(xt, t, grad=True, pal=pal)
            gm.append(norm(F.mse_loss(v.float(), eps - x)))
            v, logits = forward(xt, t, grad=True, pal=pal)
            gc.append(norm(ce_loss(logits, u8)))
        opt.zero_grad(set_to_none=True)
        state["lam"] = float(np.mean(gm) / np.mean(gc))
        print(f"{arm}: lam {state['lam']:.4g} (LoRA grad norm mse {np.mean(gm):.3g}, ce {np.mean(gc):.3g})", flush=True)

    small = [k for k in range(len(ev)) if palette(ev[k])[2].any()]  # crops whose palette is a condition

    def swap(i, u8, x, g):
        """The kill-gate: each crop denoised from SWAP_T given another crop's
        palette, against the same with no palette; the score is the share of
        output pixels on the given palette."""
        donors = [small[(small.index(k) + 1) % len(small)] if k in small else small[k % len(small)]
                  for k in range(i, i + len(u8))]
        given = condition(torch.from_numpy(ev[donors]).cuda())
        none = (given[0], given[1], torch.zeros_like(given[2]), given[3], given[4])
        g.manual_seed(i)
        xt = (1 - SWAP_T) * x + SWAP_T * torch.randn(x.shape, generator=g, device="cuda")
        tt = torch.full((len(u8),), SWAP_T, device="cuda")
        out = []
        for cond in (given, none):  # no name holds the logits, so the second pass reuses the first's memory
            out.append(forward(xt, tt, grad=False, pal=cond)[1].float().argmax(-1).byte().cpu().numpy())
        return [{"given": on_palette(out[0][j], ev[d]), "none": on_palette(out[1][j], ev[d])}
                for j, d in enumerate(donors)]

    def evaluate():
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        model.eval()
        res = {str(t): [] for t in EVAL_T}
        swaps = []
        g = torch.Generator("cuda")
        for i in range(0, len(ev), 8):
            u8 = torch.from_numpy(ev[i:i + 8]).cuda()
            x = up(u8)
            pal = condition(u8) if paltok else None
            for t in EVAL_T:
                g.manual_seed(i)  # gate 3's noise, so the frozen stock numbers line up
                xt = (1 - t) * x + t * torch.randn(x.shape, generator=g, device="cuda")
                v, logits = forward(xt, torch.full((len(u8),), t, device="cuda"), grad=False, pal=pal)
                if paltok:
                    joint = joint_readout(logits, pal[0], pal[2]).cpu().numpy()
                if head:
                    pred = logits.float().argmax(-1).byte()
                else:
                    x0 = ((xt - t * v.float()).clamp(-1, 1) + 1) * 127.5
                    pred = x0.view(len(u8), 3, NATIVE, K, NATIVE, K).median(5).values.median(3).values
                    pred = pred.round().byte().permute(0, 2, 3, 1)
                for j in range(len(u8)):
                    a = pred[j].cpu().numpy()
                    s = score(ev[i + j], a, a)
                    r = ({k[3:]: s[k] for k in ("ce_exact", "ce_structure", "ce_colours")}
                         | {"truth_colours": s["truth_colours"], "partition": partition(ev[i + j], a)})
                    if paltok:  # the palette was given (when it fits), so read it both ways
                        r |= {"joint_exact": float((joint[j] == ev[i + j]).all(-1).mean()),
                              "joint_colours": len(np.unique(joint[j].reshape(-1, 3), axis=0)),
                              "on_palette": on_palette(a, ev[i + j])}
                    res[str(t)].append(r)
            if paltok:
                # the t loop's logits are ~400 MB of fp32 at batch 8; held into swap's two
                # forwards they were the 384 MiB that OOMed gate 4's first eval
                del v, logits
                swaps.extend(swap(i, u8, x, g))
        if arm != "head":
            model.train()
        print(f"\n{arm} step {state['step']}, {state['train_s']:.0f}s, {len(ev)} held-out crops")
        for t, rs in res.items():
            print(f"  t {t:>4}  exact {np.mean([r['exact'] for r in rs]):.3f}"
                  f"  structure {np.mean([r['structure'] for r in rs]):.3f}"
                  f"  partition {np.mean([r['partition'] for r in rs]):.3f}"
                  f"  colours {np.median([r['colours'] for r in rs]):.0f} / truth"
                  f" {np.median([r['truth_colours'] for r in rs]):.0f}"
                  + (f"  joint exact {np.mean([r['joint_exact'] for r in rs]):.3f}"
                     f"  on palette {np.mean([r['on_palette'] for r in rs]):.3f}" if paltok else ""), flush=True)
        if paltok:
            d = np.array([w["given"] - w["none"] for w in swaps])
            print(f"  swap at t {SWAP_T}: on the given palette {np.mean([w['given'] for w in swaps]):.3f}"
                  f" against {np.mean([w['none'] for w in swaps]):.3f} with none, diff {d.mean():+.3f}"
                  f" (kill-gate >= {SWAP_MIN})", flush=True)
        with open(f"{out}/eval.json", "w") as f:
            json.dump({"step": state["step"], "res": res, "swap": swaps}, f)
        # best.pt on what the arm is judged by: snapped for mse, raw for the heads
        return float(np.mean([r["exact" if head else "structure"] for r in res["0.1"]]))

    if "--eval-only" in sys.argv:
        evaluate()
        return
    if arm != "head":
        model.train()
    limit = HEAD_S if arm == "head" or "--gate" in sys.argv else float("inf")
    if arm == "head" and state["step"] == 0:
        evaluate()  # step 0 is the rounded stock answer, and the line the head is read against
    last_ck, t_log = state["train_s"], time.time()
    while state["step"] < STEPS and state["train_s"] < limit:
        t0 = time.time()
        u8, x, t, eps, xt = draw(state["step"])
        # its own stream, so the palette arm's batches, t and noise stay the other arms'
        pal = condition(u8, np.random.default_rng(3 * 10**6 + state["step"])) if paltok else None
        v, logits = forward(xt, t, grad=True, pal=pal)
        if arm == "head":
            loss = ce_loss(logits, u8)
        elif arm in ("ce", "pal"):
            loss = F.mse_loss(v.float(), eps - x) + state["lam"] * ce_loss(logits, u8)
        else:
            loss = F.mse_loss(v.float(), eps - x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        del v, logits  # 400 MB of logits and the LoRA grads carried into evaluate OOMed the ce arm
        state["step"] += 1
        state["train_s"] += time.time() - t0
        if time.time() - t_log > 60:
            print(f"{arm} step {state['step']} {state['train_s']:.0f}s loss {loss.item():.4f}"
                  f" smi {util.smi()}", flush=True)
            t_log = time.time()
        if state["train_s"] - last_ck >= EVAL_S:
            acc = evaluate()
            state["evals"].append((state["step"], acc))
            if acc > state["best"]:
                state["best"] = acc
                save("best.pt")
            save("last.pt")
            last_ck = state["train_s"]
    save("last.pt")
    evaluate()


def report():
    """Paired per crop, under the owner's win rule: both arms median-cut to the
    truth's colour count and scored on the partition, ce within WIN_MARGIN at
    t <= 0.1, and ce's raw colour count at most COLOUR_X of the truth's. Raw
    exact and the true-palette snap are printed beside it, the snap as an
    upper bound no generator can reach."""
    from pathlib import Path
    got = {arm: json.loads(Path(f"{OUT}/{arm}/eval.json").read_text()) for arm in ("mse", "ce")}
    print(f"steps: mse {got['mse']['step']}, ce {got['ce']['step']}")
    print(f"{'t':>5} {'partition ce':>13} {'mse':>6} {'diff [95% CI]':>24}   {'exact ce':>8} {'mse':>6}"
          f"   {'true-palette ce':>15} {'mse':>6}   colours ce / mse / truth   pass")
    wins = []
    for t in got["ce"]["res"]:
        c, m = got["ce"]["res"][t], got["mse"]["res"][t]

        def col(rs, k):
            return np.array([r[k] for r in rs])
        a, b = col(c, "partition"), col(m, "partition")
        lo, hi = util.boot(lambda u, w: float(np.mean(u - w)), a, b)
        cc, tc = np.median(col(c, "colours")), np.median(col(c, "truth_colours"))
        ok = lo >= -WIN_MARGIN and cc <= COLOUR_X * tc
        if float(t) <= 0.1:
            wins.append(ok)
        print(f"{t:>5} {a.mean():13.3f} {b.mean():6.3f} {np.mean(a - b):+.3f} [{lo:+.3f}, {hi:+.3f}]"
              f"   {col(c, 'exact').mean():8.3f} {col(m, 'exact').mean():6.3f}"
              f"   {col(c, 'structure').mean():15.3f} {col(m, 'structure').mean():6.3f}"
              f"   {cc:.0f} / {np.median(col(m, 'colours')):.0f} / {tc:.0f}   {'yes' if ok else 'no'}", flush=True)
    print(f"win rule at t <= 0.1 (partition lower bound >= -{WIN_MARGIN}, raw colours <= {COLOUR_X}x truth):"
          f" {'CE WINS' if all(wins) else 'not met'}")


def report_pal():
    """Gate 4 under the owner's rule: on crops whose palette was given (at most
    SLOTS colours), the palette arm's raw output against mse snapped to that same
    palette (now a legitimate input, not an oracle), paired lower bound >=
    -WIN_MARGIN at t <= 0.1 and raw colours <= COLOUR_X x truth. Read both ways:
    the free argmax (did the head learn to stay in the palette?) and the joint
    readout over the palette (what a generator would emit)."""
    from pathlib import Path
    got = {arm: json.loads(Path(f"{OUT}/{arm}/eval.json").read_text()) for arm in ("mse", "pal")}
    keep = [k for k, r in enumerate(got["pal"]["res"]["0.1"]) if r["truth_colours"] <= SLOTS]
    sw = got["pal"]["swap"]
    print(f"steps: mse {got['mse']['step']}, pal {got['pal']['step']}; {len(keep)} of"
          f" {len(got['pal']['res']['0.1'])} crops carry a palette; swap diff"
          f" {np.mean([w['given'] - w['none'] for w in sw]):+.3f}")
    print(f"{'t':>5} {'mse snap':>9}   {'free exact':>10} {'diff [95% CI]':>24} {'colours':>8}"
          f"   {'joint exact':>11} {'diff [95% CI]':>24} {'colours':>8}   truth   pass free / joint")
    wins = {"free": [], "joint": []}
    for t in got["pal"]["res"]:
        c = [got["pal"]["res"][t][k] for k in keep]
        m = np.array([got["mse"]["res"][t][k]["structure"] for k in keep])
        tc = np.median([r["truth_colours"] for r in c])
        row = f"{t:>5} {m.mean():9.3f}"
        for name, ek, ck in (("free", "exact", "colours"), ("joint", "joint_exact", "joint_colours")):
            a = np.array([r[ek] for r in c])
            lo, hi = util.boot(lambda u, w: float(np.mean(u - w)), a, m)
            cc = np.median([r[ck] for r in c])
            ok = lo >= -WIN_MARGIN and cc <= COLOUR_X * tc
            if float(t) <= 0.1:
                wins[name].append(ok)
            row += f"   {a.mean():10.3f} {np.mean(a - m):+.3f} [{lo:+.3f}, {hi:+.3f}] {cc:8.0f}"
        print(row + f"   {tc:5.0f}", flush=True)
    for name, w in wins.items():
        print(f"win rule at t <= 0.1, {name} readout: {'PALETTE WINS' if all(w) else 'not met'}")


def sample():
    """One grid: rows stock / mse / ce (where it exists), columns PROMPTS, the
    same noise per column. stock and mse are read as the eval reads them (x0
    block-medianed and rounded); ce runs the solver to READ_T and takes the
    head's argmax there. Native 128^2, shown at 2x NEAREST."""
    import iris3b.text  # noqa: F401  (registers the encoder)
    import torch
    import torch.nn.functional as F
    from iris3b.flow.solver import FlowDPMSolver
    from iris3b.registry import TEXT_ENCODERS
    from peft import LoraConfig, inject_adapter_in_model
    from PIL import Image, ImageDraw

    cfg = config()
    # the 4B encoder and the 3B DiT do not share 12 GB: encode, then free the card
    enc = TEXT_ENCODERS.build(cfg.text_encoder.name, cfg.text_encoder, device="cuda")
    text = [p for p in PROMPTS if p]
    e, nl = enc.encode(text), enc.null("")
    y, ym = e.embeddings.cuda().to(torch.bfloat16), e.mask.cuda()
    ny, nm = nl.embeddings.cuda().to(torch.bfloat16), nl.mask.cuda()
    del enc, e, nl
    torch.cuda.empty_cache()

    model = load(cfg).requires_grad_(False)
    model = inject_adapter_in_model(LoraConfig(r=RANK, lora_alpha=RANK, target_modules=TARGETS), model)
    model = model.to(torch.bfloat16).eval()  # lora_B starts at zero, so this is the stock model
    cap = {}
    model.final_layer.register_forward_hook(lambda m, i, o: cap.__setitem__("h", i[0]))
    side, patch = NATIVE * K, cfg.model.patch_size
    noise = torch.stack([torch.randn(3, side, side, generator=torch.Generator("cuda").manual_seed(i), device="cuda")
                         for i in range(len(PROMPTS))])
    n_empty = len(PROMPTS) - len(text)
    rows = []
    ev = crops()[:N_EVAL]
    donors = [k for k in range(len(ev)) if len(np.unique(ev[k].reshape(-1, 3), axis=0)) <= 16][:len(PROMPTS)]
    paltok = pal = None
    for arm in ("stock", "mse", "ce", "pal"):
        head = None
        if arm != "stock":
            if not os.path.exists(f"{OUT}/{arm}/last.pt"):
                continue
            ck = torch.load(f"{OUT}/{arm}/last.pt")
            model.load_state_dict({k: v.to(torch.bfloat16) for k, v in ck["lora"].items()}, strict=False)
            if arm in ("ce", "pal"):
                head = make_head(model.final_layer.norm, (0.0, 0.0)).cuda()
                head.load_state_dict(ck["head"])
            if arm == "pal":  # each column given a real <= 16-colour palette, the count known
                paltok = make_paltok(cfg.model.hidden_size).cuda()
                paltok.load_state_dict(ck["paltok"])
                attach_palette(model, paltok, cap)
                ps = [palette(ev[k]) for k in donors]
                cols, share, valid, count = (torch.from_numpy(np.stack(a)).cuda() for a in zip(*ps))
                pal = (cols.long(), share, valid, count, torch.ones(len(ps), dtype=torch.bool, device="cuda"))

        def run(z, cond, mask, uncond=None, umask=None, head=head, rows=slice(None), paltok=paltok, pal=pal):
            if paltok is not None:
                with torch.no_grad():
                    cap["pal"] = paltok(*(a[rows] for a in pal))

            def fn(x, tm, yy):
                m = mask if yy is cond else torch.cat([umask, mask])
                return model(x.to(torch.bfloat16), tm, yy, y_mask=m).x.float()
            sol = FlowDPMSolver(fn, cfg_scale=CFG if uncond is not None else 1.0, prediction="v")
            grid = FlowDPMSolver.time_grid(SAMPLE_STEPS, SHIFT)
            if head is not None:  # stop at READ_T, where the head is defined
                grid = [g for g in grid if g > READ_T] + [READ_T]
                sol.time_grid = lambda steps, shift, grid=grid: grid
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                x = sol.sample(z, cond, uncond, steps=len(grid) - 1, shift=SHIFT)
                if head is None:
                    x0 = (x.float().clamp(-1, 1) + 1) * 127.5
                    out = x0.view(len(z), 3, NATIVE, K, NATIVE, K).median(5).values.median(3).values
                    return out.round().byte().permute(0, 2, 3, 1)
                t = torch.full((len(z),), READ_T, device="cuda")
                v = model(x.to(torch.bfloat16), t * 1000, cond, y_mask=mask).x.float()
                b, g = len(z), side // patch
                h = cap["h"].reshape(b, g, g, patch, patch, -1).permute(0, 1, 3, 2, 4, 5)
                h = h.reshape(b, NATIVE, K, NATIVE, K, -1).permute(0, 1, 3, 2, 4, 5).reshape(b, NATIVE, NATIVE, K * K, -1)
                mu = F.avg_pool2d(x.float() - READ_T * v, K).permute(0, 2, 3, 1)
                logits = head(h, mu, t)
                if paltok is not None:
                    return joint_readout(logits, pal[0][rows], pal[2][rows])
                return logits.float().argmax(-1).byte()

        a = run(noise[:n_empty], ny.expand(n_empty, *ny.shape[1:]), nm.expand(n_empty, -1), rows=slice(0, n_empty))
        b = run(noise[n_empty:], y, ym, ny.expand(len(text), *ny.shape[1:]), nm.expand(len(text), -1),
                rows=slice(n_empty, None))
        imgs = torch.cat([a, b]).cpu().numpy()
        print(f"{arm}: colours per sample {[len(np.unique(i.reshape(-1, 3), axis=0)) for i in imgs]}", flush=True)
        rows.append((arm, imgs))
    cell, pad = NATIVE * 2, 18
    sheet = Image.new("RGB", (cell * len(PROMPTS), (cell + pad) * len(rows)), "black")
    draw = ImageDraw.Draw(sheet)
    for r, (arm, imgs) in enumerate(rows):
        for c, im in enumerate(imgs):
            sheet.paste(Image.fromarray(im).resize((cell, cell), Image.NEAREST), (c * cell, r * (cell + pad) + pad))
            label = f"{arm}: {PROMPTS[c] or f'empty prompt, seed {c}'}"[:40]
            if arm == "pal":
                label = f"pal (crop {donors[c]}'s colours): {PROMPTS[c] or 'empty'}"[:40]
            draw.text((c * cell + 3, r * (cell + pad) + 3), label, fill="white")
    sheet.save(f"{OUT}/samples.png")
    print(f"wrote {OUT}/samples.png", flush=True)


if __name__ == "__main__":
    if "--report" in sys.argv:
        report_pal() if "pal" in sys.argv else report()
    elif "--sample" in sys.argv:
        sample()
    else:
        train(sys.argv[1])
