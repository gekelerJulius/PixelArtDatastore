# G2 (owner, 2026-11-10): can a small native model draw real pixel-art texture in palette-blind tokens (tok.py)?
# DINO C2ST has sat at 0.88-0.90 on Iris because it reads texture busyness (edge 0.197 vs 0.130, isolated 0.053 vs
# 0.031, flat runs 4.2 vs 5.3 px). A ~6M MaskGIT over 64 tokens, caption-conditioned, trained 1 h on the scene set
# Iris trained on, drawn at 128x128 and coloured with the matching real's own palette so only the drawing is judged.
# Arms on one footing (128 crop, tokenised, own-palette refill): real crops, Iris s25h crops, this model.
# G4 is REF=1 (G2_OUT=scratchpad/g4): the same model also reads the token map of the real its caption retrieves
# (SigLIP2 text -> emb_image, top 1 among the training rows, its own copies and recolours excluded at image cos
# 0.95), the same retrieval in training and at draw, so objects can come from the corpus instead of from Iris.
# G2p is PAL=1 (owner, 2026-11-10): the palette comes first, from the caption, so the model draws knowing its colours.
# Each of the 64 tokens is one input token: (present, Oklab L, a, b) through an MLP plus a learned token id, appended
# to the sequence - a colour as numbers in the space the tokens were cut in, not as text. Trained on each row's own
# palette, drawn with the caption neighbour's (G1's `cap` donor), against G2 drawn first and coloured after.
# G2s is `pg` (owner, 2026-11-10): G2 fine-tuned by group-relative policy gradient on prompt-matching verdicts, a
# frozen SigLIP2 image-text cosine plus a live SigLIP-feature critic refitted every step (real + caption against draw
# + caption and real + wrong caption), with G2's CE on reals kept as the anchor. Verdicts, not input gradients
# (the-wall.md); DINO stays out of the reward so it can judge.
#   g2_index.py prep | pals | donors | train | pg | draw | score
import json, math, os, pickle, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tok as T
OUT = os.environ.get("G2_OUT", "scratchpad/g2")
CROP, BATCH, TRAIN_S, SAVE_S = int(os.environ.get("CROP", "128")), int(os.environ.get("BATCH", "32")), float(os.environ.get("TRAIN_S", "3600")), 1800
BENCH_IDS = "scratchpad/scene128/real_ids.json"
REF = os.environ.get("REF") == "1"
PAL = os.environ.get("PAL") == "1"
# G3b is LAYOUT=1 (owner, 2026-11-11, after G2 drew no layout): the detail stage. The REF path reads the crop's own
# 32x32 layout (coarse(), the 4x4 mode) in training and g3_layout.py's drawn layout at draw time.
LAYOUT = os.environ.get("LAYOUT") == "1"
LAYOUTS = os.environ.get("LAYOUTS", "scratchpad/g3a/layouts.pkl")
# G3d (2026-11-11): g3b's draws had the layout right and noise or blobs below it. Its transformer sat at 1/4, the
# layout's own resolution, so everything finer than the layout was left to a few 64-channel convs. TRES=2 runs it at
# 1/2. PRES=1 tells the model which tokens the image's palette has (palette first, at its cheapest) and masks the
# rest out of the softmax: restricting the sampler alone took the named-stats C2ST from 0.885 to 0.559.
TRES, D0 = int(os.environ.get("TRES", "4")), int(os.environ.get("D0", "64"))
PRES = os.environ.get("PRES") == "1"
TAG = os.path.basename(OUT.rstrip("/"))
SRC = "scratchpad/g2"  # data.pkl, pals.npy, donors.pkl: one copy, shared by every variant
os.makedirs(OUT, exist_ok=True)


def _tok(a):
    return T.tokens(np.ascontiguousarray(a[..., :3]))[0]


def prep():
    from multiprocessing import Pool
    skip = set(json.load(open(BENCH_IDS)))
    rows = pickle.load(open("scratchpad/iris_caption/data_128_512_4.pkl", "rb"))
    rows = [r for r in rows if r[0] not in skip and min(r[1].shape[:2]) >= CROP]
    print(f"{len(rows)} rows, tokenising", flush=True)
    with Pool(8) as p:
        maps = p.map(_tok, [r[1] for r in rows], chunksize=64)
    caps = [next(x for x in r[2:] if isinstance(x, str)).split("\n\n")[0] for r in rows]
    pickle.dump({"ids": [r[0] for r in rows], "maps": maps, "caps": caps}, open(f"{OUT}/data.pkl", "wb"))
    print("prep done", flush=True)


def _rows():
    """prep's rows, in prep's order."""
    skip = set(json.load(open(BENCH_IDS)))
    rows = pickle.load(open("scratchpad/iris_caption/data_128_512_4.pkl", "rb"))
    return [r for r in rows if r[0] not in skip and min(r[1].shape[:2]) >= CROP]


def pal_vec(mean):
    """{token: Oklab} -> (NT, 4): present, L, a, b."""
    v = np.zeros((T.NT, 4), np.float32)
    for t, c in mean.items():
        v[t] = (1, *c)
    return v


def pal_dict(v):
    return {t: v[t, 1:].astype(np.float32) for t in range(T.NT) if v[t, 0] > 0.5}


def _pal(a):
    return pal_vec(T.tokens(np.ascontiguousarray(a[..., :3]))[1])


def pals():
    """Each training row's whole-image token palette, aligned with data.pkl."""
    from multiprocessing import Pool
    rows = _rows()
    with Pool(8) as p:
        out = p.map(_pal, [r[1] for r in rows], chunksize=64)
    np.save(f"{SRC}/pals.npy", np.stack(out).astype(np.float16))
    print("pals done", len(out), flush=True)


def donors():
    """Per bench prompt, the caption top 200 among gated live rows (G1's search: Qwen3 emb_text of the prompt), each
    as (id, {token: Oklab}, sqrt-area vector). `cap` takes a fixed random one of the top 12, `val` re-ranks by the
    drawn map's token areas."""
    from PIL import Image
    from pad import db as dbmod, embed, pg
    d = dbmod.connect()
    want = set(json.load(open(BENCH_IDS)))
    rows = d.execute(f"SELECT i.id, i.clean_path, t.v FROM images i JOIN emb_text t ON t.image_id = i.id"
                     f" WHERE i.state = 'live' AND {pg.gate_sql()} AND i.clean_path IS NOT NULL"
                     " AND i.width >= 96 AND i.height >= 96").fetchall()
    rows = [r for r in rows if r[0] not in want]
    P = np.stack([r[2].to_numpy().astype(np.float32) for r in rows])
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    Q = np.asarray(embed.texts([p[0] for p in json.load(open("scratchpad/scene128_retr/prompts.json"))]), np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    out = []
    for j, q in enumerate(Q):
        lst = []
        for c in np.argsort(-(P @ q))[:200]:
            try:
                a = np.asarray(Image.open(rows[c][1]).convert("RGBA"))
                _, mean, area = T.tokens(a[..., :3][a[..., 3] > 127][None])
                lst.append((rows[c][0], mean, area))
            except Exception as e:
                print("skip", rows[c][0], e, flush=True)
        out.append(lst)
        if j % 16 == 0:
            print("donors", j, flush=True)
    pickle.dump(out, open(f"{SRC}/donors.pkl", "wb"))
    print("donors done", flush=True)


def area(tmap):
    c = np.bincount(tmap.ravel(), minlength=T.NT)
    return np.sqrt(c / c.sum())


def cap_pick(j, dn):
    return dn[np.random.default_rng(j).integers(min(12, len(dn)))]


def val_pick(tmap, dn):
    a = area(tmap)
    return max(dn, key=lambda x: float(x[2] @ a))


def net(d0=D0, d=int(os.environ.get("D", "256")), depth=int(os.environ.get("DEPTH", "6")), tdim=1152):
    import torch
    from torch import nn

    class Blk(nn.Module):
        def __init__(self, c, dil=1):
            super().__init__()
            self.a, self.b = nn.Conv2d(c, c, 3, padding=dil, dilation=dil), nn.Conv2d(c, c, 3, padding=1)

        def forward(self, x):
            return x + self.b(nn.functional.gelu(self.a(nn.functional.gelu(x))))

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(T.NT + 1, d0)  # NT = the mask token
            self.s0 = nn.Sequential(Blk(d0, 1), Blk(d0, 2))
            self.d1, self.s1 = nn.Conv2d(d0, 2 * d0, 2, 2), nn.Sequential(Blk(2 * d0, 1), Blk(2 * d0, 2))
            self.d2 = nn.Conv2d(2 * d0, d, 2, 2) if TRES == 4 else nn.Conv2d(2 * d0, d, 1)
            self.cpe = nn.Conv2d(d, d, 3, padding=1, groups=d)  # conditional positional encoding (Chu et al. 2021)
            self.txt, self.null = nn.Linear(tdim, d), nn.Parameter(torch.zeros(tdim))
            self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, d // 64, 4 * d, 0.0, "gelu", batch_first=True,
                                                                       norm_first=True), depth)
            self.u2 = nn.ConvTranspose2d(d, 2 * d0, 2, 2) if TRES == 4 else nn.Conv2d(d, 2 * d0, 1)
            self.s1u = nn.Sequential(Blk(2 * d0, 1), Blk(2 * d0, 2))
            self.u1, self.s0u = nn.ConvTranspose2d(2 * d0, d0, 2, 2), nn.Sequential(Blk(d0, 1), Blk(d0, 2), Blk(d0, 4))
            self.head = nn.Conv2d(d0, T.NT, 1)
            if LAYOUT:  # added at the input, pixel-aligned. As appended tokens (G4's path) the first detail run
                self.lemb = nn.Embedding(T.NT, d0)  # read CE 0.896 at 30 min, G2's level: it could not align them
            if PRES:
                self.pres = nn.Linear(T.NT, d0)
            if REF:
                self.remb = nn.Embedding(T.NT, d0)
                self.rdown = nn.Sequential(nn.Conv2d(d0, d, 4, 4), nn.GELU(), nn.Conv2d(d, d, 3, padding=1))
                self.rkind = nn.Parameter(torch.zeros(d))
            if PAL:
                self.pemb = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
                self.pid = nn.Parameter(torch.randn(T.NT, d) * 0.02)

        def forward(self, x, txt, drop=None, ref=None, pal=None):
            """x (b,h,w) long tokens with NT = masked, txt (b,tdim); drop (b,) bool swaps in the null caption."""
            if drop is not None:
                txt = torch.where(drop[:, None], self.null.expand_as(txt), txt)
                if PAL:  # CFG drops caption and palette together; an absent palette is all present = 0
                    pal = torch.where(drop[:, None, None], torch.zeros_like(pal), pal)
            e0 = self.emb(x) + self.lemb(ref) if LAYOUT else self.emb(x)
            if PRES:  # pal is the (b, NT) bool of tokens the palette has
                e0 = e0 + self.pres(pal.to(e0.dtype))[:, None, None]
            h0 = self.s0(e0.permute(0, 3, 1, 2))
            h1 = self.s1(self.d1(h0))
            z = self.d2(h1)
            z = z + self.cpe(z)
            b, c, hh, ww = z.shape
            parts = [self.txt(txt)[:, None], z.flatten(2).transpose(1, 2)]
            if REF:
                r = self.rdown(self.remb(ref).permute(0, 3, 1, 2))
                parts.append((r + self.cpe(r)).flatten(2).transpose(1, 2) + self.rkind)
            if PAL:
                parts.append(self.pemb(pal.to(z.dtype)) + self.pid)
            z = self.tr(torch.cat(parts, 1))[:, 1:1 + hh * ww].transpose(1, 2).reshape(b, c, hh, ww)
            y = self.s1u(self.u2(z) + h1)
            lg = self.head(self.s0u(self.u1(y) + h0)).float()
            return lg.masked_fill(~pal[:, :, None, None], -1e4) if PRES else lg
    return M()


def coarse(x):
    """(b, h, w) tokens -> (b, h/4, w/4), the most common token of each 4x4 block: a layout, not a measurement."""
    import torch
    b, h, w = x.shape  # torch.mode over the 16 values: a one-hot of 500 eval crops was 4 GB
    return torch.mode(x.long().reshape(b, h // 4, 4, w // 4, 4).permute(0, 1, 3, 2, 4).reshape(b, h // 4, w // 4, 16), -1).values


def up(c):
    return c.repeat_interleave(4, 1).repeat_interleave(4, 2)


def crops(maps, rng, n, rot=True):
    # One crop per map, in order. Until 2026-11-11 this drew each crop from a random member of `maps`, so in G2,
    # g3a and g3b crop k was not row idx[k] and every caption was paired with another image's crop: the zero caption
    # gap in all three was this line, not the model.
    assert len(maps) == n
    out = []
    for a in maps:
        h, w = a.shape
        y, x = rng.integers(0, h - CROP + 1), rng.integers(0, w - CROP + 1)
        c = np.rot90(a[y:y + CROP, x:x + CROP], rng.integers(4) if rot else 0)  # flips and right angles: inside the medium
        out.append(np.ascontiguousarray(c[:, ::-1] if rng.integers(2) else c))
    return np.stack(out)


def loss(m, x, e, rng, dev, ref=None, pal=None, null=False):
    import torch
    n = len(x)
    hide = torch.from_numpy(np.cos(np.pi / 2 * rng.uniform(0, 1, n))).float().to(dev)  # MaskGIT's cosine schedule
    masked = torch.rand(x.shape, device=dev) < hide[:, None, None]
    drop = torch.from_numpy(rng.uniform(size=n) < 0.1).to(dev)
    if null:  # the caption's worth: G2 scored 0.336 with and without it, so every eval now prints both
        drop = torch.ones(n, dtype=torch.bool, device=dev)
    with torch.autocast("cuda", torch.bfloat16):
        lg = m(torch.where(masked, T.NT, x), e, drop, ref, pal)
    ce = torch.nn.functional.cross_entropy(lg, x, reduction="none")
    return (ce * masked).sum() / masked.sum().clamp(min=1)


def refs(ids, E, q=None):
    """Each query's retrieved training row: SigLIP2 text (E, or q at draw) against the rows' emb_image. In training
    a row's own copies and recolours (image cos >= 0.95, its own row included) are excluded, or the model learns to
    copy its reference."""
    import torch
    from pad import db as dbmod, suspects
    vec = suspects.vectors(dbmod.connect(), ids)
    V = torch.from_numpy(np.stack([vec.get(i, np.zeros(E.shape[1], np.float32)) for i in ids])).half().cuda()
    V = torch.nn.functional.normalize(V.float(), dim=1).half()
    Q = (E if q is None else q).half()
    out = []
    for i in range(0, len(Q), 2048):
        s = Q[i:i + 2048] @ V.T
        if q is None:
            s = s.masked_fill(V[i:i + 2048] @ V.T >= 0.95, -9)
        out.append(s.argmax(1).cpu().numpy())
    out = np.concatenate(out)
    print(f"refs: {len(out)} queries, {len(set(out.tolist()))} distinct references", flush=True)
    return out


def train():
    import torch
    from pad.gen import reward
    torch.set_float32_matmul_precision("high")
    dev = "cuda"
    D = pickle.load(open(f"{OUT}/data.pkl", "rb"))
    E = torch.from_numpy(reward.text(D["caps"], dev)).to(dev)
    maps = D["maps"]
    nn_ = refs(D["ids"], E) if REF else None
    PL = torch.from_numpy(np.load(f"{SRC}/pals.npy").astype(np.float32)).to(dev) if PAL else None
    if PRES:  # the whole image's tokens, not the crop's: at draw time the palette is chosen for the scene
        PL = torch.from_numpy(np.stack([np.bincount(a.ravel(), minlength=T.NT)[:T.NT] > 0 for a in maps])).to(dev)
    n_ev = max(len(maps) // 100, 64)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(maps))
    ev, tr = perm[:n_ev], perm[n_ev:]
    erng = np.random.default_rng(1)
    ev_x = [crops([maps[i]], erng, 1)[0] for i in ev]
    ev_r = [crops([maps[nn_[i]]], erng, 1)[0] for i in ev] if REF else None
    m = net().to(dev)
    print(f"{sum(p.numel() for p in m.parameters()) / 1e6:.1f}M params, {len(tr)} train, {n_ev} held out", flush=True)
    opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=0.01)
    step, t_train, last_save, best = 0, 0.0, 0.0, 1e9

    def evaluate():
        m.eval()
        out = []
        for null in (False, True):  # the same masks both times (seed 2), so the gap is the caption's alone
            r, tot = np.random.default_rng(2), []
            torch.manual_seed(2)
            with torch.no_grad():
                for i in range(0, n_ev, 64):
                    x = torch.from_numpy(np.stack(ev_x[i:i + 64])).long().to(dev)
                    rf = up(coarse(x)) if LAYOUT else torch.from_numpy(np.stack(ev_r[i:i + 64])).long().to(dev) if REF else None
                    tot.append(float(loss(m, x, E[ev[i:i + 64]], r, dev, rf, None if PL is None else PL[ev[i:i + 64]], null)))
            out.append(float(np.mean(tot)))
        m.train()
        print(f"held-out CE with caption {out[0]:.4f}, null caption {out[1]:.4f}", flush=True)
        return out[0]

    t0 = time.time()
    while t_train < TRAIN_S:
        idx = rng.choice(tr, BATCH)
        x = torch.from_numpy(crops([maps[i] for i in idx], rng, BATCH)).long().to(dev)
        lr = 3e-4 * min(1, (step + 1) / 500)
        if os.environ.get("DECAY") == "1":  # cosine to a tenth over the run
            lr *= 0.55 + 0.45 * math.cos(math.pi * min(t_train / TRAIN_S, 1))
        for g in opt.param_groups:
            g["lr"] = lr
        rf = up(coarse(x)) if LAYOUT else torch.from_numpy(crops([maps[nn_[i]] for i in idx], rng, BATCH)).long().to(dev) if REF else None
        l = loss(m, x, E[idx], rng, dev, rf, None if PL is None else PL[idx])
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 50:  # a sync every step kept the CPU from building the next batch (speed.md)
            continue
        torch.cuda.synchronize()
        t_train += time.time() - t0
        if step % 200 == 0:
            print(f"step {step} train {t_train / 60:.1f} min loss {float(l):.4f}", flush=True)
        t0 = time.time()
        if t_train - last_save >= SAVE_S or t_train >= TRAIN_S:  # the 30-minute clock of train time
            last_save = t_train
            e = evaluate()
            torch.save({"m": m.state_dict(), "step": step, "t": t_train, "ev": e}, f"{OUT}/last.pt")
            if e < best:
                best = e
                torch.save({"m": m.state_dict(), "step": step, "t": t_train, "ev": e}, f"{OUT}/best.pt")
            print(f"save step {step} held-out masked CE {e:.4f} (best {best:.4f})", flush=True)
            t0 = time.time()
    print("train done", flush=True)


def tiled(m, tile=64, stride=32):
    """m run on overlapping tiles with the logits averaged. A model trained on 64 crops and run on 128 in one pass
    speckled (isolated 0.22 against the reals' 0.026): its transformer had never seen 4,096 tokens."""
    import torch

    def f(x, txt, drop=None, ref=None, pal=None):
        b, h, w = x.shape
        ys, xs = sorted({*range(0, h - tile + 1, stride), h - tile}), sorted({*range(0, w - tile + 1, stride), w - tile})
        out, cnt = torch.zeros(b, T.NT, h, w, device=x.device), torch.zeros(h, w, device=x.device)
        for y in ys:
            for c in xs:
                out[:, :, y:y + tile, c:c + tile] += m(x[:, y:y + tile, c:c + tile], txt, drop, None if ref is None else ref[:, y:y + tile, c:c + tile], pal)
                cnt[y:y + tile, c:c + tile] += 1
        return out / cnt
    return f


def sample(m, e, n, rounds, cfg, seed, dev, ref=None, pal=None, hw=CROP, rand=False, ent=False, temp=1.0, gibbs=0, frac=0.15, allow=None):
    # allow (n, NT) bool: palette first at its cheapest - only the tokens the chosen palette has can be drawn
    import torch
    g = torch.Generator(dev).manual_seed(seed)
    h, w = (hw, hw) if isinstance(hw, int) else hw  # a whole scene is not square
    x = torch.full((n, h, w), T.NT, dtype=torch.long, device=dev)
    for r in range(rounds):
        masked = x == T.NT
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            lg = m(x, e, None, ref, pal)
            if cfg != 1:
                lu = m(x, e, torch.ones(n, dtype=torch.bool, device=dev), ref, pal)
                lg = lu + cfg * (lg - lu)
        if allow is not None:
            lg = lg.float().masked_fill(~allow[:, :, None, None], -1e4)
        gum = -torch.log(-torch.log(torch.rand(lg.shape, generator=g, device=dev).clamp(1e-9, 1)))
        pick = (lg / temp + gum).argmax(1)
        conf = torch.log_softmax(lg, 1).gather(1, pick[:, None])[:, 0]
        conf = conf + (1 - (r + 1) / rounds) * -torch.log(-torch.log(torch.rand(conf.shape, generator=g, device=dev).clamp(1e-9, 1)))
        if ent:  # where by entropy, what by sampling: confidence in the *pick* commits only likely picks (flat blobs)
            p_ = torch.softmax(lg.float(), 1)
            conf = (p_ * torch.log(p_.clamp(min=1e-9))).sum(1)
        if rand:  # a random order at temperature 1: ancestral sampling, where confidence order seeks the mode (flat)
            conf = torch.rand(conf.shape, generator=g, device=dev)
        conf = torch.where(masked, conf, torch.full_like(conf, -1e9))
        keep = round(h * w * (1 - math.cos(math.pi / 2 * (r + 1) / rounds)))
        k = max(keep - int((~masked[0]).sum()), 1)
        thr = conf.reshape(n, -1).topk(k, -1).values[:, -1]
        # the last round commits all: k is read off sample 0, and ties (entropy 0 under a palette mask) let it run
        # ahead, which left mask tokens in the others
        new = masked if r == rounds - 1 else (conf >= thr[:, None, None]) & masked
        x = torch.where(new, pick, x)
    for _ in range(gibbs):  # block Gibbs at a low mask ratio, where the conditionals are sharp: tokens committed
        hide = torch.rand(x.shape, generator=g, device=dev) < frac  # early and alone (speckle) get redrawn in context
        xm = torch.where(hide, T.NT, x)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            lg = m(xm, e, None, ref, pal)
            if cfg != 1:
                lu = m(xm, e, torch.ones(n, dtype=torch.bool, device=dev), ref, pal)
                lg = lu + cfg * (lg - lu)
        if allow is not None:
            lg = lg.float().masked_fill(~allow[:, :, None, None], -1e4)
        gum = -torch.log(-torch.log(torch.rand(lg.shape, generator=g, device=dev).clamp(1e-9, 1)))
        x = torch.where(hide, (lg.float() / temp + gum).argmax(1), x)
    return x.cpu().numpy().astype(np.uint8)


def pg():
    """G2s: G2 (INIT) fine-tuned on verdicts. Each step draws G samples for each of B training captions at ROUNDS,
    colours each with its row's own palette, and scores it by a frozen SigLIP2 image-text cosine plus a live critic
    on SigLIP2 features refitted every step. Advantages are z-scores within a caption's group, each term separately,
    then summed. The policy gradient is exact in the token picks given the order (the order's own noise is treated
    as the environment); G2's masked CE on real crops stays on as the anchor at weight LAM."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel
    from pad.gen import reward
    from pad.gen.siglip import REPO, Sig
    torch.set_float32_matmul_precision("high")
    dev = os.environ.get("DEV", "cuda")  # cpu for a smoke test, with PG_N rows
    B, G, ROUNDS = 8, 4, int(os.environ.get("PG_ROUNDS", "8"))
    LR, LAM, WARM = float(os.environ.get("PG_LR", "3e-5")), float(os.environ.get("LAM", "1")), int(os.environ.get("WARM", "200"))
    D = pickle.load(open(f"{SRC}/data.pkl", "rb"))
    n = int(os.environ.get("PG_N", len(D["maps"])))
    D = {k: v[:n] for k, v in D.items()}
    maps, PLn = D["maps"], np.load(f"{SRC}/pals.npy")[:n].astype(np.float32)
    E = torch.from_numpy(reward.text(D["caps"], dev)).to(dev)
    sig = AutoModel.from_pretrained(REPO, dtype=torch.bfloat16).vision_model.to(dev).eval().requires_grad_(False)

    def feat(ims):
        x = torch.from_numpy(np.stack(ims)).to(dev).float() / 127.5 - 1
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            return F.normalize(sig(pixel_values=torch.cat([Sig.prep(i) for i in x])).pooler_output.float(), dim=-1)

    m = net().to(dev)
    m.load_state_dict(torch.load(os.environ.get("INIT", f"{SRC}/best.pt"))["m"])
    head = torch.nn.Sequential(torch.nn.Linear(3 * 1152, 512), torch.nn.GELU(), torch.nn.Linear(512, 1)).to(dev)
    H = lambda f, t: head(torch.cat([f, t, f * t], 1))[:, 0]
    opt = torch.optim.AdamW(m.parameters(), LR, weight_decay=0.01)
    hopt = torch.optim.AdamW(head.parameters(), 1e-4, weight_decay=0.01)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(maps))
    ev, tr = perm[:64], perm[64:]  # held-out captions for the save rule
    paint = lambda tm, i: T.fill(tm, pal_dict(PLn[i]))

    def draws(idx, seed, grad_rounds=None):
        """Sample len(idx) maps at ROUNDS (conditional, no CFG); return the maps and each round's (input, new, pick)."""
        n = len(idx)
        e = E[idx]
        g = torch.Generator(dev).manual_seed(seed)
        x = torch.full((n, CROP, CROP), T.NT, dtype=torch.long, device=dev)
        traj = []
        for r in range(ROUNDS):
            masked = x == T.NT
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                lg = m(x, e)
            gum = -torch.log(-torch.log(torch.rand(lg.shape, generator=g, device=dev).clamp(1e-9, 1)))
            pick = (lg + gum).argmax(1)
            conf = torch.log_softmax(lg, 1).gather(1, pick[:, None])[:, 0]
            conf = conf + (1 - (r + 1) / ROUNDS) * -torch.log(-torch.log(torch.rand(conf.shape, generator=g, device=dev).clamp(1e-9, 1)))
            conf = torch.where(masked, conf, torch.full_like(conf, -1e9))
            keep = round(CROP * CROP * (1 - math.cos(math.pi / 2 * (r + 1) / ROUNDS)))
            k = max(keep - int((~masked[0]).sum()), 1)
            thr = conf.reshape(n, -1).topk(k, -1).values[:, -1]
            new = (conf >= thr[:, None, None]) & masked
            traj.append((x, new, pick))
            x = torch.where(new, pick, x)
        return x, traj

    def isolated(x):  # share of pixels whose four neighbours all hold other tokens: the speckle DINO reads
        c = x[:, 1:-1, 1:-1]
        return float(((c != x[:, :-2, 1:-1]) & (c != x[:, 2:, 1:-1]) & (c != x[:, 1:-1, :-2]) & (c != x[:, 1:-1, 2:])).float().mean())

    def evaluate():
        xs, _ = draws(ev, 12345)
        f = feat([paint(t, i) for t, i in zip(xs.cpu().numpy(), ev)])
        return float((f * E[ev]).sum(1).mean()), isolated(xs)

    c0, i0 = evaluate()
    print(f"start: held-out cos {c0:.4f} isolated {i0:.4f}", flush=True)
    step, t_train, last_save, best = 0, 0.0, 0.0, -1e9
    while t_train < TRAIN_S:
        t0 = time.time()
        idx = rng.choice(tr, B)
        rep_ = np.repeat(idx, G)
        xs, traj = draws(rep_, step)
        fg = feat([paint(t, i) for t, i in zip(xs.cpu().numpy(), rep_)])
        rc = crops([maps[i] for i in idx], rng, B)
        fr = feat([paint(t, i) for t, i in zip(rc, idx)])
        e, er = E[rep_], E[idx]
        r_cos = (fg * e).sum(1)
        with torch.no_grad():
            r_live = H(fg, e)
        lg_h = torch.cat([H(fr, er), H(fg, e), H(fr, er[torch.randperm(B, device=dev)])])
        lab = torch.cat([torch.ones(B), torch.zeros(B * G), torch.zeros(B)]).to(dev)
        wt = torch.cat([torch.full((B,), 2.0), torch.full((B * G,), 1.0 / G), torch.ones(B)]).to(dev)
        hl = (F.binary_cross_entropy_with_logits(lg_h, lab, reduction="none") * wt).mean()
        hopt.zero_grad(set_to_none=True)
        hl.backward()
        hopt.step()
        z = lambda r: ((r - r.view(B, G).mean(1).repeat_interleave(G)) / (r.view(B, G).std(1).repeat_interleave(G) + 1e-6))
        A = (z(r_cos) + z(r_live)).detach() if step >= WARM else None
        opt.zero_grad(set_to_none=True)
        if A is not None:
            for x_in, new, pick in traj:  # one round's graph at a time; the sum of their gradients is the step's
                with torch.autocast("cuda", torch.bfloat16):
                    lg = m(x_in, e)
                lp = torch.log_softmax(lg.float(), 1).gather(1, pick[:, None])[:, 0]
                (-(A * (lp * new).sum((1, 2)) / (CROP * CROP)).mean()).backward()
        xr = torch.from_numpy(crops([maps[i] for i in idx], rng, B)).long().to(dev)
        (LAM * loss(m, xr, er, rng, dev)).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        if A is not None:
            opt.step()
        if dev == "cuda":
            torch.cuda.synchronize()
        t_train += time.time() - t0
        step += 1
        if step % 20 == 0:
            print(f"step {step} train {t_train / 60:.1f} min cos {float(r_cos.mean()):.4f} live {float(r_live.mean()):+.3f}"
                  f" critic {float(hl):.3f} isolated {isolated(xs):.4f}", flush=True)
        if t_train - last_save >= SAVE_S or t_train >= TRAIN_S:  # the 30-minute clock of train time
            last_save = t_train
            c, iso = evaluate()
            ck = {"m": m.state_dict(), "step": step, "t": t_train, "ev": c, "isolated": iso}
            torch.save(ck, f"{OUT}/last.pt")
            if c > best:
                best = c
                torch.save(ck, f"{OUT}/best.pt")
            print(f"save step {step} held-out cos {c:.4f} (best {best:.4f}) isolated {iso:.4f}", flush=True)
    print("pg done", flush=True)


def centre(a):
    h, w = a.shape[:2]
    y, x = (h - CROP) // 2, (w - CROP) // 2
    return np.ascontiguousarray(a[y:y + CROP, x:x + CROP, :3])


def draw():
    import torch
    from pad.gen import reward
    dev = "cuda"
    ck = os.environ.get("CKPT", f"{OUT}/best.pt")
    m = net().to(dev).eval()
    m.load_state_dict(torch.load(ck)["m"])
    want = json.load(open(BENCH_IDS))
    data = {r[0]: r[1] for r in pickle.load(open("scratchpad/scene128/data.pkl", "rb"))}
    caps = [p[0] for p in json.load(open("scratchpad/scene128_retr/prompts.json"))]
    e = torch.from_numpy(reward.text(caps, dev)).to(dev)
    own = [T.tokens(np.ascontiguousarray(data[i][..., :3]))[1] for i in want]
    rmaps = np.stack([T.tokens(centre(data[i]))[0] for i in want])
    arms = {"real": [T.fill(t, o) for t, o in zip(rmaps, own)]}
    iris = list(np.load("scratchpad/iris_palsample/s128_gen33_25h_retr_c3s6/samples.npz", allow_pickle=True)["pal"])
    arms["iris"] = [T.fill(T.tokens(centre(a))[0], o) for a, o in zip(iris, own)]
    R = None
    if REF:  # the same retrieval as training, from the prompt
        D = pickle.load(open(f"{OUT}/data.pkl", "rb"))
        ri = refs(D["ids"], e, q=e)
        rmap = [D["maps"][j] for j in ri]
        def cc(a):
            h, w = a.shape
            return np.ascontiguousarray(a[(h - CROP) // 2:(h - CROP) // 2 + CROP, (w - CROP) // 2:(w - CROP) // 2 + CROP])
        R = torch.from_numpy(np.stack([cc(a) for a in rmap])).long().to(dev)
        arms["ref"] = [T.fill(cc(a), o) for a, o in zip(rmap, own)]  # the retrieved real itself, M3's arm
    refsets = {"": R}
    if LAYOUT:  # g3_layout.py's drawn layouts, and the real's own (an oracle: does the detail stage work at all?)
        refsets = {"": os.path.exists(LAYOUTS) and up(torch.from_numpy(pickle.load(open(LAYOUTS, "rb"))).long().to(dev)),
                   "_lreal": up(coarse(torch.from_numpy(rmaps).long().to(dev))),
                   # Iris's draw as the layout source: its tell is finer than 4x4 (the-wall.md), its content is not
                   "_liris": up(coarse(torch.from_numpy(np.stack([T.tokens(centre(a))[0] for a in iris])).long().to(dev)))}
        if not os.path.exists(LAYOUTS):  # the detail stage runs first (2026-11-11 gate: Iris's layout is near the floor)
            del refsets[""]
    maps = {"real": rmaps}  # the token maps, so score can colour them from the caption donors on the CPU
    if PAL:  # palette first: own = the real's whole-image palette (oracle), cap = G1's caption donor
        dn = pickle.load(open(f"{SRC}/donors.pkl", "rb"))
        capd = [cap_pick(j, d)[1] for j, d in enumerate(dn)]
        conds = {"": own, "_cap": capd}
    else:
        conds = {"": own}
    for rounds in (int(x) for x in os.environ.get("ROUNDS", "8,32").split(",")):
        for cfg in (float(x) for x in os.environ.get("CFG", "1,3").split(",")):
            for (rs, R), (suf, pals_), rand in ((a, b, c) for a in refsets.items() for b in conds.items()
                                                for c in ((False, True) if LAYOUT else (False,))):
                suf = rs + suf + ("_rand" if rand else "")
                PLc = torch.from_numpy(np.stack([pal_vec(q) for q in pals_])).to(dev) if PAL else None
                mp = np.concatenate([sample(m, e[i:i + 32], len(e[i:i + 32]), rounds, cfg, i, dev,
                                            None if R is None else R[i:i + 32], None if PLc is None else PLc[i:i + 32],
                                            rand=rand)
                                     for i in range(0, len(e), 32)])
                name = f"{TAG}_r{rounds}_c{cfg:g}{suf}"
                maps[name] = mp
                arms[name] = [T.fill(t, o) for t, o in zip(mp, pals_)]
    pickle.dump(maps, open(f"{OUT}/maps.pkl", "wb"))
    pickle.dump(arms, open(f"{OUT}/arms.pkl", "wb"))
    from PIL import Image
    sh = Image.new("RGB", (CROP * 8, CROP * len(arms)))
    for r, ims in enumerate(arms.values()):
        for k in range(8):
            sh.paste(Image.fromarray(ims[k]), (CROP * k, CROP * r))
    sh.resize((CROP * 8 * 2, CROP * len(arms) * 2), Image.NEAREST).save(f"{OUT}/sheet.png")
    print("rows:", list(arms), "->", f"{OUT}/sheet.png", flush=True)


def score():
    """DINO C2ST and the named stats of every arm against the real crops (CPU). Every drawing-first map is also
    coloured from the caption donors (`_cap`: G1's random top-12 pick; `_val`: re-ranked by the map's token areas),
    and every arm is written as a samples.npz under arms/ for bench.py (pixel, SigLIP, R@1) and novelty.py."""
    from sklearn.metrics import roc_auc_score
    from probes import dino_c2st as dc
    from pad.gen.evaluate import STATS, pixel_stats
    arms = pickle.load(open(f"{OUT}/arms.pkl", "rb"))
    if os.path.exists(f"{OUT}/maps.pkl") and os.path.exists(f"{SRC}/donors.pkl"):
        dn = pickle.load(open(f"{SRC}/donors.pkl", "rb"))
        for name, mp in pickle.load(open(f"{OUT}/maps.pkl", "rb")).items():
            if PAL and name != "real":
                continue  # its palette came first; colouring it after would undo the arm
            arms[f"{name}_cap"] = [T.fill(t, cap_pick(j, dn[j])[1]) for j, t in enumerate(mp)]
            arms[f"{name}_val"] = [T.fill(t, val_pick(t, dn[j])[1]) for j, t in enumerate(mp)]
    for name, ims in arms.items():
        o = f"{OUT}/arms/{name}"
        os.makedirs(o, exist_ok=True)
        np.savez_compressed(f"{o}/samples.npz", pal=np.stack(ims).astype(np.uint8),  # object dtype broke bench.py's np.unique
                            jobs=np.c_[np.arange(len(ims)), np.zeros(len(ims), int)], cfg=json.dumps({TAG: name}))
    real = arms.pop("real")
    Xr = dc.feats(real)
    Pr = np.array([pixel_stats(a) for a in real])
    print("real    " + " ".join(f"{n} {v:.4f}" for n, v in zip(STATS, np.median(Pr, 0))))
    for name, ims in arms.items():
        X = np.r_[dc.feats(ims), Xr]
        lab = np.r_[np.ones(len(ims)), np.zeros(len(real))]
        P = np.array([pixel_stats(a) for a in ims])
        print(f"{name:18s} DINO {roc_auc_score(lab, dc.c2st(X, lab)):.3f}  named "
              f"{roc_auc_score(lab, dc.c2st(np.r_[P, Pr], lab)):.3f}  " +
              " ".join(f"{n} {v:.4f}" for n, v in zip(STATS, np.median(P, 0))), flush=True)
    print("score done", flush=True)


if __name__ == "__main__":
    {"prep": prep, "pals": pals, "donors": donors, "train": train, "pg": pg, "draw": draw, "score": score}[sys.argv[1]]()
