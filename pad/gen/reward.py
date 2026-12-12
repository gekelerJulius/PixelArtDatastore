"""DRL's reward (arXiv 2606.19162) for EAM (todo/186): a logistic head on frozen features of a native drawing, fitted
on training reals against the student's own draws of the same captions. Its logit estimates log p_data / p_model,
so lambda = 1 in eam.target means "tilt to the data".

Features, the same torch code here and inside grad r at EAM time:
  sig   SigLIP2's pooled unit vector on siglip.Sig's preprocessing (what emb_image and the bench read)
  dino  DINOv2-S mean-pooled patch tokens of layers 3/6/9/12 on dino_c2st's preprocessing, standardised, then random
        Fourier features: feature_moments said a mean shift leaves DINO at RBF 0.743, so a linear head on the raw
        layers cannot close it
  e     the title's SigLIP2 text vector, through DRL's projection term, here SigLIP's own cosine reweighted (Head)
The projection term alone learns only the draws' caption-match gap, since reals and fakes share captions. So reals
under a shuffled caption are a third class labelled fake (Reed et al. 2016's matching-aware discriminator, w_mis):
the head then pays for an image that fits its caption better than other captions, which is what CFG's implicit
p(c|x) pays for and what a generic image does not have. It also bends the logit off a pure density ratio, which is
why w_mis is a knob and fit() reports the head with and without it.

Steps, each resumable (chunks already on disk are skipped), CPU unless said:
  prompts  N training rows, never the bench's held reals -> DIR/prompts.json + reals.pkl
  (card)   pad gen-draw of DIR/prompts.json with the student -> the fakes
  feats    features of the reals and of a draw dir's raw arm, in CHUNK-image files
  fit      the head, early-stopped on a held-out fifth of the prompts -> DIR/head.pt and its AUCs"""
import json
import os
import pickle

import numpy as np

DIR = "scratchpad/eam_reward"
CHUNK = 128
DINO = "facebook/dinov2-small"
LAYERS = (3, 6, 9, 12)
RFF = 2048


def prompts(n=2048, seed=0, min_side=128, max_side=512, pref=4.0, hold="scratchpad/scene128/real_ids.json"):
    """Draw sizes are the reals', so a canvas is no tell. Captions are composed as the trainer composes them
    (captions.compose, seeded per id): the head must not learn a caption style the draws were never asked for."""
    from pad.gen import captions, data, style
    os.makedirs(DIR, exist_ok=True)
    held = set(json.load(open(hold)))
    rows = [r for r in data.load(min_side, max_side, pref) if r[0] not in held]
    rows = [rows[i] for i in np.sort(np.random.default_rng(seed).choice(len(rows), n, replace=False))]
    rows = style.tagged(rows)
    ps = captions.parts(rows)
    caps = [captions.compose(ps[r[0]], np.random.default_rng(int(r[0]))) for r in rows]
    json.dump([[c, *r[1].shape[:2]] for c, r in zip(caps, rows)], open(f"{DIR}/prompts.json", "w"))
    pickle.dump([(r[0], r[1], c) for c, r in zip(caps, rows)], open(f"{DIR}/reals.pkl", "wb"))
    print(f"{n} prompts of {len(rows)} -> {DIR}/prompts.json", flush=True)


class Feats:
    """Frozen SigLIP2 vision + DINOv2-S. bf16 on the card, fp32 on the CPU (bf16 matmuls there are slower)."""

    def __init__(self, dev="cpu"):
        import torch
        from transformers import AutoModel

        from pad.gen.siglip import REPO
        dt = torch.bfloat16 if dev != "cpu" else torch.float32
        self.sig = AutoModel.from_pretrained(REPO, dtype=dt).vision_model.to(dev).eval().requires_grad_(False)
        self.dino = AutoModel.from_pretrained(DINO, dtype=dt).to(dev).eval().requires_grad_(False)
        self.dev, self.dt = dev, dt
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]

    def __call__(self, nats):
        """[(3, h, w) in [-1, 1]] -> (sig (b, 1152) unit, dino (b, 1536)); differentiable when grad is on."""
        import torch
        import torch.nn.functional as F

        from pad.gen.siglip import Sig
        s = torch.cat([Sig.prep(x.permute(1, 2, 0)) for x in nats]).to(self.dt)
        d = []
        for x in nats:  # dino_c2st.feats: integer NEAREST past 224, then bilinear to 224
            x = (x[None] + 1) / 2
            k = -(-224 // max(x.shape[-2:]))
            d.append(F.interpolate(x.repeat_interleave(k, 2).repeat_interleave(k, 3), size=(224, 224),
                                   mode="bilinear", antialias=True))
        d = ((torch.cat(d) - self.mean) / self.std).to(self.dt)
        hs = self.dino(pixel_values=d, output_hidden_states=True).hidden_states
        return (F.normalize(self.sig(pixel_values=s).pooler_output.float(), dim=-1),
                torch.cat([hs[j][:, 1:].mean(1) for j in LAYERS], 1).float())


def text(caps, dev="cpu"):
    """Titles -> SigLIP2 text unit vectors (siglip.Text's 64 tokens; the title is the subject). DEV cuda for a caller
    that holds the card: raft_pick's 3,000 titles on the CPU left it idle 10+ min beside a CPU probe (2026-11-09)."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    from pad.gen.siglip import REPO
    m, tok = AutoModel.from_pretrained(REPO).text_model.to(dev).eval(), AutoTokenizer.from_pretrained(REPO)
    out = []
    with torch.no_grad():
        for i in range(0, len(caps), 64):
            b = tok([c.split("\n\n")[0] for c in caps[i:i + 64]], padding="max_length", max_length=64,
                    truncation=True, return_tensors="pt")
            out.append(F.normalize(m(**b.to(dev)).pooler_output.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def feats(kind, src=None, arm="raw_pal"):
    """KIND 'reals' (reals.pkl) or a draw dir's name under DIR/feats/<kind>_*.npz, CHUNK images a file; a chunk on
    disk is skipped, so a stopped pass resumes at its last file. 'text' writes the prompts' text vectors."""
    import time

    import torch
    out = f"{DIR}/feats"
    os.makedirs(out, exist_ok=True)
    if kind == "text":
        caps = [p[0] for p in json.load(open(f"{DIR}/prompts.json"))]
        np.save(f"{out}/text.npy", text(caps))
        return
    arrs = ([r[1] for r in pickle.load(open(f"{DIR}/reals.pkl", "rb"))] if kind == "reals"
            else list(np.load(f"{src}/samples.npz", allow_pickle=True)[arm]))
    f, t0 = None, time.time()
    for c in range(0, len(arrs), CHUNK):
        p = f"{out}/{kind}_{c // CHUNK:03d}.npz"
        if os.path.exists(p):
            continue
        f = f or Feats()
        with torch.no_grad():
            s, d = zip(*(f([torch.from_numpy(np.ascontiguousarray(a[..., :3])).permute(2, 0, 1).float() / 127.5 - 1
                            for a in arrs[i:i + 16]]) for i in range(c, min(c + CHUNK, len(arrs)), 16)))
        with open(p + ".tmp", "wb") as fh:  # a kill mid-write leaves a .tmp, never a short chunk that reads as done
            np.savez(fh, sig=torch.cat(s).numpy(), dino=torch.cat(d).numpy())
        os.replace(p + ".tmp", p)
        print(f"{kind} {min(c + CHUNK, len(arrs))}/{len(arrs)}  {time.time() - t0:.0f}s", flush=True)


def load(kind):
    import glob
    z = [np.load(p) for p in sorted(glob.glob(f"{DIR}/feats/{kind}_[0-9]*.npz"))]
    return np.concatenate([a["sig"] for a in z]), np.concatenate([a["dino"] for a in z])


def _head():
    import torch

    class Head(torch.nn.Module):
        """DRL's projection head over [sig; rff(dino)]: w.[s; z] + <s, g * e> + b. DRL's phi(h(x)) with a linear
        h is one linear map, so it is written as one: the 512-wide h was 1.6M weights to overfit and nothing else. Its buffers carry the DINO
        standardiser and the Fourier draw, so head.pt alone rebuilds r(x) inside eam. DRL's projection is
        <h(x), embed(y)> with a learned class embedding; every caption here is seen once, so a learned map from text
        to h is 1152 x 512 weights on ~1,600 pairs and fits noise. SigLIP already aligns s with e, so the term is
        its cosine reweighted per dimension (g, from 10: SigLIP's own logit scale is ~100 on cosines of ~0.1)."""

        def __init__(self, ds=1152, dd=1536, mask=(1, 1, 1)):
            super().__init__()
            for k, v in dict(mu=torch.zeros(dd), sd=torch.ones(dd), W=torch.zeros(dd, RFF), b=torch.zeros(RFF),
                             mask=torch.tensor(mask, dtype=torch.float32)).items():
                self.register_buffer(k, v)
            self.w = torch.nn.Linear(ds + RFF, 1)
            self.g = torch.nn.Parameter(torch.full((ds,), 10.0))

        def forward(self, s, d, e):
            z = torch.cos(((d - self.mu) / self.sd) @ self.W + self.b) * (2 / RFF) ** 0.5
            return self.w(torch.cat([s * self.mask[0], z * self.mask[1]], 1))[:, 0] + self.mask[2] * (s * self.g * e).sum(1)
    return Head


def _fit_one(R, F, E, tr, va, mask, w_mis, seed):
    """-> (head, val scores {real, fake, mismatched real}) for one mask of (sig, dino, projection)."""
    import torch
    torch.manual_seed(seed)
    m = _head()(mask=mask)
    D = np.r_[R[1][tr], F[1][tr]]
    m.mu.copy_(torch.from_numpy(D.mean(0)))
    m.sd.copy_(torch.from_numpy(D.std(0) + 1e-6))
    from scipy.spatial.distance import pdist
    gam = np.median(pdist((D[:512] - D.mean(0)) / (D.std(0) + 1e-6)))  # the median heuristic for the RBF width
    m.W.copy_(torch.randn(D.shape[1], RFF) / gam)
    m.b.copy_(torch.rand(RFF) * 2 * np.pi)
    T = {k: torch.from_numpy(v) for k, v in dict(Rs=R[0], Rd=R[1], Fs=F[0], Fd=F[1], E=E).items()}
    rng = np.random.default_rng(seed)

    def batch(ix, shuf):
        sh = ix[shuf]  # a real under another prompt's caption
        s = torch.cat([T["Rs"][ix], T["Fs"][ix], T["Rs"][ix]])
        d = torch.cat([T["Rd"][ix], T["Fd"][ix], T["Rd"][ix]])
        e = torch.cat([T["E"][ix], T["E"][ix], T["E"][sh]])
        y = torch.cat([torch.ones(len(ix)), torch.zeros(2 * len(ix))])
        w = torch.cat([torch.ones(2 * len(ix)), torch.full((len(ix),), float(w_mis))])
        return s, d, e, y, w

    def roll(ix):
        p = rng.permutation(len(ix))
        return np.roll(p, 1)[np.argsort(p)]  # a derangement: every row gets someone else's caption

    vs, ts = batch(va, roll(va)), batch(tr, roll(tr))
    init = {k: v.clone() for k, v in m.state_dict().items()}

    def bce(b):
        """Reals against fakes by BCE, and each real under its own caption against the same real under another's
        as a pair. As a third BCE class the mismatched real taught the image terms to mark reals down: the full
        head separated reals from draws at 0.838 against 0.889 for SigLIP alone (512 draws, 2026-11-08). In the
        pair the image terms cancel, so only the projection term learns from it."""
        sp = torch.nn.functional.softplus
        lr, lf, lm = m(*b[:3]).chunk(3)
        return (sp(-lr).sum() + sp(lf).sum() + b[4][-1] * sp(lm - lr).sum()) / (3 * len(lr))

    # Full-batch L-BFGS with an L2 picked on val, not Adam to an early stop: Adam overfit the toy at every step
    # (train 0.03, val 0.85) and crept for 1,500 epochs. The pick reads the val split the AUCs are quoted on,
    # which is four choices' worth of optimism.
    best = (1e9, None, None)
    for l2 in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):  # 1e-3, then 1e-5, was the grid's edge on every arm at 512 draws
        m.load_state_dict(init)
        opt = torch.optim.LBFGS(m.parameters(), max_iter=300, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = bce(ts) + l2 * ((m.w.weight ** 2).sum() + ((m.g - 10) ** 2).sum() / 100)
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            vl = bce(vs).item()
        if os.environ.get("REWARD_LOG"):
            print(f"  l2 {l2:g}  train {bce(ts).item():.4f}  val {vl:.4f}", flush=True)
        if vl < best[0]:
            best = (vl, l2, {k: v.clone() for k, v in m.state_dict().items()})
    # ponytail: no R1. DRL needed it only past lambda 1 (§ I.1); add it on the features when a lambda sweep does
    m.load_state_dict(best[2])
    with torch.no_grad():
        sc = m(*vs[:3]).numpy()
    n = len(va)
    return m, {"real": sc[:n], "fake": sc[n:2 * n], "mis": sc[2 * n:], "l2": best[1], "val_loss": best[0]}


def fit(fakes, w_mis=0.5, seed=0):
    """Fits the full head and its ablations, prints each one's val AUCs with CIs, saves the full head as
    DIR/head_<fakes>.pt: one per generator, since a head estimates log p_data / p_<its fakes' model> (Iris's,
    fitted on fakes_t56c3s6 before this naming, is DIR/head.pt).
    fake AUC: reals against the draws (is there a gap to tilt along?); mis AUC: a real under its own caption
    against the same real under another's (does the reward read the prompt?)."""
    import torch
    from sklearn.metrics import roc_auc_score

    from pad import util
    R, F = load("reals"), load(fakes)
    E = np.load(f"{DIR}/feats/text.npy")
    n = min(len(R[0]), len(F[0]))
    R, F, E = (R[0][:n], R[1][:n]), (F[0][:n], F[1][:n]), E[:n]
    perm = np.random.default_rng(seed).permutation(n)
    va, tr = np.sort(perm[:n // 5]), np.sort(perm[n // 5:])
    print(f"{n} prompts: {len(tr)} train / {len(va)} val, w_mis {w_mis}", flush=True)
    arms = {"all": ((1, 1, 1), w_mis), "all, w_mis 0": ((1, 1, 1), 0.0), "sig + proj": ((1, 0, 1), w_mis),
            "dino": ((0, 1, 0), 0.0), "sig": ((1, 0, 0), 0.0)}
    for name, (mask, wm) in arms.items():
        m, sc = _fit_one(R, F, E, tr, va, mask, wm, seed)
        cells = []
        for k, neg in (("fake", sc["fake"]), ("mis", sc["mis"])):
            lab, s = np.r_[np.ones(len(sc["real"])), np.zeros(len(neg))], np.r_[sc["real"], neg]
            lo, hi = util.boot(roc_auc_score, lab, s)
            cells.append(f"{k} AUC {roc_auc_score(lab, s):.3f} [{lo:.3f}, {hi:.3f}]")
        print(f"{name:14s} " + "   ".join(cells) + f"   l2 {sc['l2']:g}, val loss {sc['val_loss']:.4f}",
              flush=True)
        if name == "all":
            torch.save({"head": m.state_dict(), "fakes": fakes, "w_mis": w_mis, "n": n}, f"{DIR}/head_{fakes}.pt")

