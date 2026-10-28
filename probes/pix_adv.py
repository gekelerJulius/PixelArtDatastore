"""D on C (paradigm.md gate 4): the palette-index renderer and its palette trained against the critics.

Why. Gate 2's recon ceiling (scene128's reals -> SANA x0 at t 0.3 -> renderer) keeps the reals' composition and
palette and still reads SigLIP 0.929: masked CE can only restate what the soft image holds, so the detail SigLIP
reads has to come from an objective aimed at the critic (paradigm.md problem 4). The palette moved the pixel
critic most (0.526 with the real's own palette, 0.657 with the x0's), so the palette is learned here too.

What trains. The renderer (pix_render.net, initialised from gate 2's checkpoint) and a palette head that adjusts the
x0's k-means palette (zero-initialised, so step 0 is gate 2's draw with PAL=soft at chroma 1). Inputs are scene
pairs (sana_pairs pairs with DATA=all MIN_LONG=128): a real and SANA's one-step x0 of it at t ~ U(0.2, 0.6).

How the gradient reaches discrete pixels. Each image is drawn with pix_render.render, the draw's own MaskGIT
sampler, and its rounds are recorded. The critics' loss is differentiated w.r.t. the finished image's Oklab pixels
(g). Each pixel came from one round's categorical, so its straight-through gradient is g . (palette colours) through
that round's softmax; replaying SUB of the ROUNDS rounds (reweighted, so unbiased over rounds) costs one forward and
backward each, never the whole unrolled graph. The colours themselves are the palette head's output, so g reaches
the palette exactly. The states are the sampler's own, not CE's random reveals of true pixels.

Why the SigLIP critic cannot starve the generator. SigLIP separates every arm at 0.93-0.99, so a critic that only
says "fake" with confidence would give a saturating loss or a useless gradient field. Here:
  * the heads are linear on frozen SigLIP2 features (pooled vector + mean patch tokens of three layers), so the
    critic is smooth by construction; weight decay on a linear head is exactly R1;
  * the generator loss is non-saturating, softplus(-logit): its gradient tends to grad(logit), not 0, when the head
    is sure, and the logit is unbounded, so samples are still ranked when all of them are caught;
  * an MMD term (KID's cubic kernel on unit pooled vectors, the bench's own KID) needs no discriminator at all: it
    pulls the batch toward the real bank's feature distribution however separable the two are;
  * the heads read a replay buffer of recent fakes, so a linear head on a batch of 8 does not chase noise;
  * the pixel critic on native crops (c2st.net, R1) and the CE anchor keep the generator from paying SigLIP with
    adversarial speckle, which the palette-and-grid output already makes hard.

    DATA=all MIN_LONG=128 LORA=... ./gpu-job.sh scene-pairs .venv/bin/python -m probes.sana_pairs pairs scratchpad/sana_pairs/scenes.pkl
    python -m probes.pix_adv check     # the differentiable SigLIP path against embed.images (GPU)
    ./gpu-job.sh pix-adv .venv/bin/python -m probes.pix_adv train
"""
import math
import os
import pickle
import sys
import time

import numpy as np

PAIRS = os.environ.get("ADV_PAIRS", "scratchpad/sana_pairs/scenes.pkl")
OUT = os.environ.get("ADV_OUT", "scratchpad/pix_adv")
INIT = os.environ.get("ADV_INIT", "scratchpad/pix_render_sana2/best.pt")
REPO = "google/siglip2-so400m-patch14-384"  # emb_image's model, so the critic reads what the bench reads
LAYERS = (8, 16, 24)  # mean patch tokens at these depths beside the pooled vector: texture, not only the summary
HOURS = float(os.environ.get("HOURS", "2"))
EVAL_S = 1800
BATCH = int(os.environ.get("ADV_BATCH", "8"))
ROUNDS = int(os.environ.get("ROUNDS", "32"))  # the draw's
SUB = int(os.environ.get("SUB", "8"))  # rounds replayed with gradients per image
TEMP = float(os.environ.get("TEMP", "0.3"))  # the draw's (g2 T03 arms)
MAX_SIDE = int(os.environ.get("ADV_MAX_SIDE", "512"))
W = {k: float(os.environ.get(f"W_{k.upper()}", v)) for k, v in
     (("sig", "1"), ("mmd", "10"), ("pix", "1"), ("ce", "0.5"), ("pal", "1"))}
LR_G, LR_D = float(os.environ.get("LR_G", "5e-5")), float(os.environ.get("LR_D", "1e-3"))
WD_HEAD, R1 = float(os.environ.get("WD_HEAD", "1e-2")), float(os.environ.get("R1", "0.1"))
DWARM = int(os.environ.get("DWARM", "200"))  # critic-only steps first, so the generator's first gradients mean something
REPLAY = 512
# the first run's pixel critic took one 2e-4 step on 32 fresh crops per 7 s generator step, sat at loss 2 ln 2 for 361
# steps and let SigLIP's gradient paint speckle (eval pixel 0.399 -> 0.655): c2st's own critic sees 8 crops an image
# for 6 epochs at 1e-3. So: crops from a replay of past fakes and a bank of real crops, several steps per G step
CROPS = int(os.environ.get("ADV_CROPS", "16"))  # per image, generator side and replay
PIX_STEPS, PIX_BATCH, PIX_REPLAY = int(os.environ.get("PIX_STEPS", "4")), 128, 8192
N_EVAL = int(os.environ.get("ADV_N_EVAL", "128"))


def to_lab(a):
    import torch

    from probes.pixcolor import oklab
    return oklab(torch.from_numpy(np.ascontiguousarray(a)).float() / 127.5 - 1)


def lab_rgb(lab):
    """Oklab -> [-1, 1] sRGB, differentiable."""
    from probes.pixcolor import from_oklab
    return from_oklab(lab).clamp(-1, 1)


class Sig:
    """Frozen SigLIP2 vision tower on embed's preprocessing, differentiable: caption.prepare's integer NEAREST to at
    least 384 on the long side, then the processor's bilinear squash to 384x384 (PIL BILINEAR, which antialiases on
    a downscale, as torch's antialias=True does), then (x - 0.5) / 0.5, which is the [-1, 1] the pixels are in."""

    def __init__(self, dev):
        import torch
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained(REPO, dtype=torch.bfloat16).vision_model.to(dev).eval().requires_grad_(False)
        self.dev = dev

    @staticmethod
    def prep(x):
        """x (h, w, 3) in [-1, 1] -> (1, 3, 384, 384)."""
        import torch.nn.functional as F
        from pad.caption import MIN_PX
        h, w = x.shape[:2]
        k = max(1, -(-MIN_PX // max(h, w)))
        x = x.permute(2, 0, 1)[None].repeat_interleave(k, 2).repeat_interleave(k, 3)
        return F.interpolate(x, (384, 384), mode="bilinear", antialias=True, align_corners=False)

    def feats(self, xs):
        """[(h, w, 3) in [-1, 1]] -> (b, len(LAYERS) + 1, 1152): mean patch tokens per layer, then the pooled vector."""
        import torch
        px = torch.cat([self.prep(x.to(self.dev).float()) for x in xs])
        with torch.autocast("cuda", torch.bfloat16, enabled=px.is_cuda):
            o = self.m(pixel_values=px, output_hidden_states=True)
        return torch.stack([o.hidden_states[k].mean(1) for k in LAYERS] + [o.pooler_output], 1).float()


def unit(v):
    return v / v.norm(dim=-1, keepdim=True)


def mmd(f, r):
    """Unbiased MMD^2 with KID's cubic kernel between fakes f (b, d) and reals r (m, d), both unit. KID divides x.y
    by d because Inception features have norm ~sqrt(d); on unit vectors that made the kernel 1 + 3 cos / 1152, the
    MMD ~1e-4 and its gradient nil (first run, 2026-10-27), so here it is (x.y + 1)^3."""
    import torch
    k = lambda a, b: (a @ b.T + 1) ** 3  # noqa: E731
    b, m = len(f), len(r)
    kff, krr = k(f, f), k(r, r)
    off = lambda x, n: (x.sum() - torch.diagonal(x).sum()) / (n * (n - 1))  # noqa: E731
    return off(kff, b) + off(krr, m) - 2 * k(f, r).mean()


def chamfer(p, q):
    """Symmetric mean squared nearest-colour distance between palettes p (n, 3) and q (k, 3)."""
    import torch
    d = torch.cdist(p, q) ** 2
    return d.min(1).values.mean() + d.min(0).values.mean()


def pal_head():
    """(palette (n, 3), each colour's pixel share (n,), soft image mean and std (6,)) -> palette + delta. The x0 is
    soft, so its k-means centres are pulled toward mid-tones (§ 14ke: the fakes' big steps are a third of the
    reals'); the head learns where the real ramps end. Last layer zero, so it starts as the identity."""
    import torch
    from torch import nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(nn.Linear(3 + 1 + 6 + 3, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 3))
            nn.init.zeros_(self.f[-1].weight)
            nn.init.zeros_(self.f[-1].bias)

        def forward(self, pal, share, soft):
            ctx = torch.cat([soft.reshape(-1, 3).mean(0), soft.reshape(-1, 3).std(0)])
            x = torch.cat([pal, share[:, None], ctx.expand(len(pal), 6), pal.mean(0).expand(len(pal), 3)], 1)
            return pal + self.f(x)
    return Head()


def palette(head, soft, k):
    """soft (h, w, 3) Oklab -> (1, k, 3): k-means of the x0 at the prompt's budget, then the head."""
    import torch

    from probes.pixcolor import kmeans
    x = soft.reshape(1, -1, 3).float()
    pal0 = kmeans(x, k, iters=8)
    share = torch.bincount(torch.cdist(x, pal0)[0].argmin(-1), minlength=k).float() / x.shape[1]
    return head(pal0[0], share, soft.float())[None] if head is not None else pal0


def load_pal(path):
    """The palette head in a pix_adv checkpoint, or None for a plain pix_render one."""
    import torch
    s = torch.load(path, map_location="cpu")
    if "pal" not in s:
        return None
    h = pal_head()
    h.load_state_dict(s["pal"])
    return h.eval()


def replay_grad(m, soft, pal, rec, g, temp, sub, rng):
    """Backpropagate the straight-through gradient of the finished image into the renderer (and pal, through its
    inputs). rec is render's record; g (1, 3, h, w) is dLoss/d(image Oklab). Each pixel was committed by one round, so
    its colour is onehot(pick) @ pal with d/dlogits = softmax Jacobian applied to pal . g. `sub` of the rounds are
    replayed and reweighted by len(rec) / sub, so the sum over rounds is unbiased."""
    import torch
    rounds = rng.choice(len(rec), size=min(sub, len(rec)), replace=False)
    scale = len(rec) / len(rounds)
    pd = pal.detach()
    for r in rounds:
        rev, mask, new = rec[r]
        if not new.any():
            continue
        p = torch.softmax(m(soft, pal, rev, mask) / temp, 1)  # (1, n, h, w)
        col = torch.einsum("bnhw,bnc->bchw", p, pd)
        (scale * (col * g * new[:, None]).sum()).backward()


class Critics:
    """The SigLIP heads (with the MMD term beside them) and the native-pixel critic."""

    def __init__(self, sig, bank, dev):
        import torch
        from torch import nn

        from probes import c2st
        self.sig, self.dev = sig, dev
        self.bank = bank  # (N, L+1, 1152) real features, on dev
        self.mu, self.sd = bank.mean(0), bank.std(0) + 1e-4  # per-feature standardisation from the reals
        self.heads = nn.ModuleList([nn.Linear(bank.shape[2], 1) for _ in range(bank.shape[1])]).to(dev)
        self.pix = c2st.net().to(dev)
        self.opt = torch.optim.AdamW(list(self.heads.parameters()), LR_D, weight_decay=0)
        self.opt_pix = torch.optim.AdamW(self.pix.parameters(), 1e-3, betas=(0.5, 0.99), weight_decay=0)
        self.replay, self.fake_crops, self.real_crops = [], None, None  # real_crops: (N, 3, 32, 32), set by train

    def logit(self, f):
        z = (f - self.mu) / self.sd
        return sum(h(z[:, k])[:, 0] for k, h in enumerate(self.heads)) / len(self.heads)

    def g_loss(self, rgbs, crops):
        """Generator side, on differentiable images: -> (total, parts dict, detached features)."""
        import torch.nn.functional as F
        f = self.sig.feats(rgbs)
        sig = F.softplus(-self.logit(f)).mean()
        r = self.bank[np.random.randint(len(self.bank), size=256), -1]
        mm = mmd(unit(f[:, -1]), unit(r))
        pix = F.softplus(-self.pix(crops)[:, 0]).mean() if len(crops) else f.new_zeros(())
        return W["sig"] * sig + W["mmd"] * mm + W["pix"] * pix, {"sig": sig.item(), "mmd": mm.item(), "pix": pix.item()}, f.detach()

    def d_step(self, f_fake, fake_crops):
        import torch
        import torch.nn.functional as F
        self.replay = (self.replay + list(f_fake))[-REPLAY:]
        ff = torch.stack(self.replay)
        fr = self.bank[np.random.randint(len(self.bank), size=len(ff))]
        loss = F.softplus(self.logit(ff)).mean() + F.softplus(-self.logit(fr)).mean()
        loss = loss + WD_HEAD * sum((h.weight ** 2).sum() for h in self.heads)  # = R1 for a linear head
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        out = {"d_sig": loss.item()}
        if len(fake_crops):
            fc = fake_crops.detach().half()
            self.fake_crops = fc if self.fake_crops is None else torch.cat([self.fake_crops, fc])[-PIX_REPLAY:]
            for _ in range(PIX_STEPS):
                f_ = self.fake_crops[torch.randint(len(self.fake_crops), (PIX_BATCH,), device=fc.device)].float()
                r_ = self.real_crops[torch.randint(len(self.real_crops), (PIX_BATCH,), device=fc.device)].float()
                xr = r_.requires_grad_(True)
                lr_, lf = self.pix(xr)[:, 0], self.pix(f_)[:, 0]
                lp = F.softplus(-lr_).mean() + F.softplus(lf).mean()
                gr, = torch.autograd.grad(lr_.sum(), xr, create_graph=True)
                lp = lp + R1 / 2 * gr.pow(2).flatten(1).sum(1).mean()
                self.opt_pix.zero_grad(); lp.backward(); self.opt_pix.step()
            out["d_pix"] = lp.item()
            out["acc_pix"] = ((lr_ > 0).float().mean().item() + (lf < 0).float().mean().item()) / 2
        with torch.no_grad():
            out["acc_sig"] = ((self.logit(fr) > 0).float().mean().item() + (self.logit(ff) < 0).float().mean().item()) / 2
        return out


def crop_at(img, rng, n=4):
    """Random 32 px crops of an (h, w, 3) [-1, 1] tensor, positions chosen on the hard pixels with c2st's
    flat-crop rule (a background crop is content, not drawing), right-angle rotations and flips as c2st's."""
    import torch

    from probes import c2st
    h, w = img.shape[:2]
    out = []
    if min(h, w) < c2st.CROP:
        return out
    hard = img.detach()
    for _ in range(4 * n):
        if len(out) == n:
            break
        y, x = rng.integers(0, h - c2st.CROP + 1), rng.integers(0, w - c2st.CROP + 1)
        c = img[y:y + c2st.CROP, x:x + c2st.CROP]
        if len(torch.unique(hard[y:y + c2st.CROP, x:x + c2st.CROP].reshape(-1, 3), dim=0)) < c2st.MINCOL:
            continue
        c = torch.rot90(c, int(rng.integers(4)), (0, 1))
        out.append(c.flip(1) if rng.integers(2) else c)
    return out


def data():
    with open(PAIRS, "rb") as fh:
        d = [r for r in pickle.load(fh) if max(r[1].shape[:2]) <= MAX_SIDE]
    return [r for i, r in enumerate(d) if i % 20], [r for i, r in enumerate(d) if not i % 20][:N_EVAL]


def real_crop_bank(rows, dev, path, per=8):
    """per crops of every training real by crop_at's rule, (N, 3, 32, 32) fp16 on dev: the pixel critic's real side."""
    import torch
    if not os.path.exists(path):
        rng = np.random.default_rng(1)
        out = []
        for r in rows:
            out += crop_at(torch.from_numpy(r[1][..., :3].astype(np.float32) / 127.5 - 1), rng, per)
        torch.save(torch.stack(out).permute(0, 3, 1, 2).half(), path)
        print(f"real crops: {len(out)}", flush=True)
    return torch.load(path, map_location=dev)


def bank_feats(sig, rows, dev, path):
    import torch
    if os.path.exists(path):
        return torch.load(path, map_location=dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 32):
            out.append(sig.feats([torch.from_numpy(r[1].astype(np.float32) / 127.5 - 1) for r in rows[i:i + 32]]))
            if i % 1024 == 0:
                print(f"bank {i}/{len(rows)}", flush=True)
    b = torch.cat(out)
    torch.save(b, path)
    return b


def draw_one(m, head, soft, cap, seed, record=None):
    """One pair's x0 (h, w, 3) Oklab tensor on dev -> (pal (1, k, 3), idx (1, h, w)), as sana_pairs.draw would."""
    import torch

    from probes import pix_render as pr
    from probes.iris_palsample import budget
    pal = palette(head, soft, budget(cap))
    with torch.no_grad():
        idx = pr.render(m, soft.permute(2, 0, 1)[None], pal.detach(), rounds=ROUNDS, temp=TEMP, seed=seed, record=record)
    return pal, idx


def evaluate(m, head, sig, held, real_f, dev, tag):
    """A fresh probe, not the training head: held-out pairs drawn as a draw would, SigLIP's pooled vectors through the
    same path as the reals' (so no path offset), logistic C=1 with each real and its render in one fold; the pixel
    critic as the bench's; KID as the bench's."""
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    from probes import c2st, critic_why, semgap
    from probes import pix_render as pr
    fakes = []
    for k, r in enumerate(held):
        soft = torch.from_numpy(r[2].astype(np.float32)).to(dev)
        with torch.no_grad():
            pal, idx = draw_one(m, head, soft, r[3], seed=k)
            fakes.append(pr.paint(pal.float().cpu(), idx.cpu())[0])
    out = judge(sig, fakes, held, real_f)
    critic_why.sheet(fakes[:8], f"{OUT}/eval_{tag}.png")
    return out


def judge(sig, fakes, held, real_f):
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    from probes import c2st, semgap
    with torch.no_grad():
        F_ = torch.cat([sig.feats([torch.from_numpy(a.astype(np.float32) / 127.5 - 1) for a in fakes[i:i + 32]])[:, -1]
                        for i in range(0, len(fakes), 32)])
    F_, R_ = unit(F_).cpu().numpy(), unit(real_f[:, -1]).cpu().numpy()
    n = len(R_)
    X, y, g = np.concatenate([F_, R_]), np.r_[np.ones(n), np.zeros(n)], np.r_[np.arange(n), np.arange(n)]
    s = np.zeros(2 * n)
    for tr, te in GroupKFold(5).split(X, y, g):
        s[te] = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X[tr], y[tr]).decision_function(X[te])
    return {"siglip": float(roc_auc_score(y, s)), "kid": float(semgap.kid(F_, R_)),
            "pixel": float(c2st.auc(fakes, [r[1] for r in held])[0])}


def train():
    import torch

    from pad import util
    from probes import pix_render as pr
    torch.set_float32_matmul_precision("high")
    dev = torch.device(util.device(fallback=False))
    os.makedirs(OUT, exist_ok=True)
    if not os.environ.get("NCOLS"):
        pr.NCOLS = [8, 16, 32, 64]  # the CE anchor's oracle palettes span the draws' budgets
    tr, held = data()
    print(f"pairs: {len(tr)} train, {len(held)} held out", flush=True)
    sig = Sig(dev)
    bank = bank_feats(sig, tr, dev, f"{OUT}/bank.pt")
    held_f = bank_feats(sig, held, dev, f"{OUT}/held.pt")
    m = pr.load(INIT).to(dev).train()
    head = pal_head().to(dev)
    crit = Critics(sig, bank, dev)
    crit.real_crops = real_crop_bank(tr, dev, f"{OUT}/real_crops.pt")
    opt = torch.optim.AdamW(list(m.parameters()) + list(head.parameters()), LR_G, weight_decay=1e-4)
    step, spent, best = 0, 0.0, float("inf")
    if os.path.exists(f"{OUT}/last.pt"):
        s = torch.load(f"{OUT}/last.pt", map_location=dev)
        m.load_state_dict(s["m"]); head.load_state_dict(s["pal"]); crit.heads.load_state_dict(s["heads"])
        crit.pix.load_state_dict(s["pix"]); opt.load_state_dict(s["opt"]); crit.opt.load_state_dict(s["opt_d"])
        crit.opt_pix.load_state_dict(s["opt_pix"]); step, spent, best = s["step"], s["spent"], s["best"]
    else:
        e = evaluate(m.eval(), head, sig, held, held_f, dev, "init")
        m.train()
        print(f"eval init {e}", flush=True)
    ce_pairs = [(r[1], r[2]) for r in tr]
    rng = np.random.default_rng(step)
    t0, last_eval, run = time.time() - spent, spent, []
    while spent < HOURS * 3600:
        rows = [tr[i] for i in rng.integers(len(tr), size=BATCH)]
        gen = step >= DWARM
        opt.zero_grad()
        imgs, pals, recs, softs, crops_f = [], [], [], [], []
        for r in rows:
            soft = torch.from_numpy(r[2].astype(np.float32)).to(dev)
            rec = []
            pal, idx = draw_one(m, head, soft, r[3], seed=int(rng.integers(1 << 30)), record=rec)
            leaf = torch.gather(pal.detach(), 1, idx.reshape(1, -1, 1).expand(-1, -1, 3)).reshape(1, *idx.shape[1:], 3)
            leaf.requires_grad_(True)
            imgs.append(leaf); pals.append((pal, idx)); recs.append(rec); softs.append(soft)
            crops_f += crop_at(lab_rgb(leaf[0]), rng, CROPS)
        cf = torch.stack(crops_f).permute(0, 3, 1, 2) if crops_f else torch.zeros(0, 3, 32, 32, device=dev)
        with torch.set_grad_enabled(gen):  # the warm-up only trains the critics
            loss, parts, f_det = crit.g_loss([lab_rgb(x[0]) for x in imgs], cf)
        if gen:
            loss.backward()  # x.grad: dLoss/d(image), already averaged over the batch by the loss
            lps = []
            for x, (pal, idx), rec, soft, r in zip(imgs, pals, recs, softs, rows):
                # pal's graph (the head) is walked once per image: every use below reads a leaf copy, whose
                # gradient is handed to pal in one backward with the Chamfer anchor
                pl = pal.detach().requires_grad_(True)
                # the colour path: the image is pal[idx], so its gradient lands on the palette exactly
                (torch.gather(pl, 1, idx.reshape(1, -1, 1).expand(-1, -1, 3)).reshape(x.shape) * x.grad).sum().backward()
                replay_grad(m, soft.permute(2, 0, 1)[None], pl, rec, x.grad.permute(0, 3, 1, 2), TEMP, SUB, rng)
                # anchor: the palette near the real's own k-means at the same budget
                lp = chamfer(pal[0], palette(None, to_lab(r[1]).to(dev), pal.shape[1])[0])
                ((pal * pl.grad).sum() + W["pal"] * lp / BATCH).backward()
                lps.append(lp.item())
            # anchor: the CE the renderer was trained on
            ce = pr.masked_loss(m, *pr.batch(ce_pairs, rng, n=16, dev=dev), rng)
            (W["ce"] * ce).backward()
            gn = torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
            if torch.isfinite(gn):  # one NaN step (the first run's CE) would otherwise poison every weight
                opt.step()
            parts.update(ce=ce.item(), pal=float(np.mean(lps)), skip=float(not torch.isfinite(gn)))
        parts.update(crit.d_step(f_det, cf))
        step += 1; spent = time.time() - t0; run.append(parts)
        if step % 25 == 0:
            avg = {k: np.mean([p[k] for p in run[-25:] if k in p]) for k in run[-1]}
            print(f"step {step} {spent:.0f}s " + " ".join(f"{k} {v:.4f}" for k, v in avg.items()), flush=True)
        if spent - last_eval >= EVAL_S or spent >= HOURS * 3600:
            last_eval = spent
            e = evaluate(m.eval(), head, sig, held, held_f, dev, f"{int(spent)}")
            m.train()
            score = e["siglip"] + e["pixel"]
            state = {"m": m.state_dict(), "pal": head.state_dict(), "heads": crit.heads.state_dict(),
                     "pix": crit.pix.state_dict(), "opt": opt.state_dict(), "opt_d": crit.opt.state_dict(),
                     "opt_pix": crit.opt_pix.state_dict(), "step": step, "spent": spent, "best": min(best, score),
                     "eval": e}
            torch.save(state, f"{OUT}/last.pt")
            if score < best:
                best = score
                torch.save(state, f"{OUT}/best.pt")
            print(f"eval step {step} {spent:.0f}s {e} best siglip+pixel {best:.4f}", flush=True)


def bestof():
    """Kill-gate for a renderer trained on rewards rather than on the critics' input gradients: K draws per held-out
    pair from INIT, scored by a finished run's critics (OUT/last.pt, with its bank.pt and held.pt). A policy
    gradient can at best amortise best-of-K, so if the critics' pick does not beat a random draw on the fresh judge,
    no reward from these critics can move the renderer toward the reals. "random" is a second null draw: the gap
    between it and "first" is the judge's noise at n = N_EVAL."""
    import torch

    from pad import util
    from probes import critic_why
    from probes import pix_render as pr
    k = int(os.environ.get("BO_K", "8"))
    dev = torch.device(util.device(fallback=False))
    _, held = data()
    sig = Sig(dev)
    held_f = bank_feats(sig, held, dev, f"{OUT}/held.pt")
    s = torch.load(f"{OUT}/last.pt", map_location=dev)
    crit = Critics(sig, torch.load(f"{OUT}/bank.pt", map_location=dev), dev)
    crit.heads.load_state_dict(s["heads"]); crit.pix.load_state_dict(s["pix"])
    m = pr.load(INIT).to(dev)
    rng = np.random.default_rng(0)
    n = len(held)
    draws, rs, rp = [], np.zeros((n, k)), np.zeros((n, k))
    for i, r in enumerate(held):
        soft = torch.from_numpy(r[2].astype(np.float32)).to(dev)
        ims = []
        with torch.no_grad():
            for j in range(k):
                pal, idx = draw_one(m, None, soft, r[3], seed=i * k + j)  # None = the zero-initialised head's palette
                ims.append(pr.paint(pal.float().cpu(), idx.cpu())[0])
            x = [torch.from_numpy(a.astype(np.float32) / 127.5 - 1).to(dev) for a in ims]
            rs[i] = crit.logit(sig.feats(x)).cpu().numpy()
            for j, xj in enumerate(x):
                c = crop_at(xj, rng, CROPS)
                rp[i, j] = crit.pix(torch.stack(c).permute(0, 3, 1, 2))[:, 0].mean().item() if c else 0.0
        draws.append(ims)
        if i % 16 == 15:
            print(f"bestof {i + 1}/{n}", flush=True)
    z = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-6)  # noqa: E731
    from scipy.stats import spearmanr
    rho = np.nanmean([spearmanr(a, b)[0] for a, b in zip(rs, rp)])
    print(f"spread within/between: sig {rs.std(1).mean():.3f}/{rs.mean(1).std():.3f} "
          f"pix {rp.std(1).mean():.3f}/{rp.mean(1).std():.3f}; within-pair spearman sig~pix {rho:.3f}", flush=True)
    picks = {"first": np.zeros(n, int), "random": rng.integers(k, size=n), "sig": rs.argmax(1), "pix": rp.argmax(1),
             "both": (z(rs) + z(rp)).argmax(1)}
    for name, p in picks.items():
        fakes = [draws[i][p[i]] for i in range(n)]
        print(f"bestof {name} {judge(sig, fakes, held, held_f)}", flush=True)
        critic_why.sheet(fakes[:8], f"{OUT}/bestof_{name}.png")


def check():
    """The differentiable path's pooled vector against embed.images on 32 of scene128's reals: same model, same
    preprocessing, so cos should sit at the stored path's own 0.996 (§ 14ke)."""
    import tempfile

    import torch
    from PIL import Image

    from pad import embed, util
    from probes import siglip_why
    dev = torch.device(util.device(fallback=False))
    ims = siglip_why.reals()[0][:32]
    sig = Sig(dev)
    with torch.no_grad():
        mine = unit(sig.feats([torch.from_numpy(a.astype(np.float32) / 127.5 - 1) for a in ims])[:, -1]).cpu().numpy()
    with tempfile.TemporaryDirectory() as d:
        paths = [f"{d}/{i}.png" for i in range(len(ims))]
        for p, a in zip(paths, ims):
            Image.fromarray(a).save(p)
        ref = embed.images(paths)
    cos = (mine * ref).sum(1)
    print(f"cos to embed.images: p50 {np.median(cos):.4f} min {cos.min():.4f}")
    assert np.median(cos) > 0.99, "the differentiable path is not the bench's"


if __name__ == "__main__":
    {"train": train, "check": check, "bestof": bestof}[sys.argv[1]]()
