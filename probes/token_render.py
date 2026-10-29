"""Gate T7: a token renderer. Draw a scene as the owner's fixed-pattern tokens, from a 1/4-scale layout and the
palette. (2026-10-29, docs/generation/multiref-and-tokens.md § T7)

A token is a colour-free 2x2 pattern (15 of them, T5) plus one pointer per slot into the image's palette. The
palette enters as tokens (Oklab and usage share), and a pointer is a dot product against them, so the model never
sees a palette index. A colour's role has to come from what the colour is. The output is discrete, so the palette
and the grid are exact by construction, whatever the model gets wrong.

Why a renderer and not a whole generator: T0 says tokens buy a from-scratch model ~4x in length, against a compute
gap of 100-1000x, so composition stays with Iris. The layout is each 4x4 cell's Oklab mean: a real image's in
training, an Iris draft's at the deploy arm. Decoding is MaskGIT (2202.04200) on a diffusers UNet, because the
work is local and a conv net takes any scene size.

    ./gpu-job.sh t7 env PYTHONPATH=. TRAIN_S=3600 .venv/bin/python probes/token_render.py
    ... RENDER=1 .venv/bin/python probes/token_render.py   # draws the reals and deploy arms from best.pt

T8 (PAIRS=<dir>, the owner's fix for T7's frayed edges): the condition is an Iris draft's own pixels, per 2x2 block,
and the target is the real it was drawn from. PREP=1 picks the training scenes; iris_palsample then redraws each
from its real noised to SDEDIT, under its caption and with the real's palette (GIVEN=real), into the same dir.
"""
import itertools
import json
import os
import pickle
import time

import numpy as np

P_MAX = 256  # palette tokens; 18% of cached scenes have more and are left out of training
CROP = int(os.environ.get("CROP", "128"))
BATCH = int(os.environ.get("BATCH", "32"))
D = 64  # pointer key size
TRAIN_S = float(os.environ.get("TRAIN_S", "3600"))
CKPT_S = 1800  # the 30-minute clock
STEPS = int(os.environ.get("STEPS", "12"))
TEMP = float(os.environ.get("TEMP", "1.0"))
OUT = os.environ.get("OUT", "scratchpad/token_render")
DEPLOY = os.environ.get("DEPLOY", "scratchpad/iris_palsample/s128_ddo_cfg4.5")
BENCH = os.environ.get("BENCH", "scratchpad/scene128")
PAIRS = os.environ.get("PAIRS")
N_PAIRS = int(os.environ.get("N_PAIRS", "1500"))
COND = 12 if PAIRS else 3  # a draft's block pixels, or T7's 4x4 cell mean

# the 15 2x2 patterns: labels in first-occurrence order (restricted growth strings)
PATS = np.array([p for p in itertools.product(range(4), repeat=4)
                 if all(p[i] <= max(p[:i], default=-1) + 1 for i in range(4))])
LUT = np.full(256, -1)
LUT[(PATS * [64, 16, 4, 1]).sum(1)] = np.arange(len(PATS))
NSLOT = PATS.max(1) + 1


def oklab(rgb):
    """(..., 3) uint8 -> (..., 3) float32 Oklab."""
    import torch

    from probes.pixcolor import oklab as ok
    return ok(torch.from_numpy(rgb.reshape(-1, 3).astype(np.float32) / 127.5 - 1)).numpy().reshape(rgb.shape)


def encode(a):
    """(H, W, 3) uint8 -> palette (n, 3) uint8 by use, descending, its use shares, and (H, W) indices. Over P_MAX
    colours, the rest snap to their nearest kept colour in Oklab (bench reals only: 12% of scene128)."""
    flat = a.reshape(-1, 3).astype(np.int64)
    pal, inv, cnt = np.unique(flat[:, 0] << 16 | flat[:, 1] << 8 | flat[:, 2], return_inverse=True, return_counts=True)
    o = np.argsort(-cnt, kind="stable")
    rank = np.empty_like(o)
    rank[o] = np.arange(len(o))
    rgb = np.stack([pal >> 16, pal >> 8 & 255, pal & 255], 1).astype(np.uint8)[o]
    idx, share = rank[inv], cnt[o] / cnt.sum()
    if len(rgb) > P_MAX:
        lab = oklab(rgb)
        near = ((lab[P_MAX:, None] - lab[None, :P_MAX]) ** 2).sum(-1).argmin(1)
        idx = np.where(idx < P_MAX, idx, near[np.maximum(idx - P_MAX, 0)])
        rgb, share = rgb[:P_MAX], np.bincount(idx, minlength=P_MAX) / len(idx)
    return rgb, share.astype(np.float32), idx.reshape(a.shape[:2])


def tokens(idx):
    """(H, W) palette indices, H and W even -> (H/2, W/2) pattern ids and (H/2, W/2, 4) slot pointers (-1 unused)."""
    h, w = idx.shape
    B = idx.reshape(h // 2, 2, w // 2, 2).transpose(0, 2, 1, 3).reshape(-1, 4)
    first = np.argmax(B[:, :, None] == B[:, None, :], 2)
    new = first == np.arange(4)
    lab = np.take_along_axis(np.cumsum(new, 1) - 1, first, 1)
    slots = np.full(B.shape, -1, np.int16)  # idx is uint8 in the encoded cache, where -1 does not fit
    np.put_along_axis(slots, lab, B, 1)  # slot k <- the colour labelled k
    return LUT[(lab * [64, 16, 4, 1]).sum(1)].reshape(h // 2, w // 2), slots.reshape(h // 2, w // 2, 4)


def decode(pat, slots):
    """Inverse of tokens: -> (H, W) palette indices."""
    h, w = pat.shape
    px = np.take_along_axis(slots.reshape(-1, 4), PATS[pat.ravel()], 1)
    return px.reshape(h, w, 2, 2).transpose(0, 2, 1, 3).reshape(2 * h, 2 * w)


def layout(lab):
    """(H, W, 3) Oklab, H and W multiples of 4 -> (H/2, W/2, 3): each 4x4 cell's mean, at block resolution."""
    h, w = lab.shape[:2]
    return lab.reshape(h // 4, 4, w // 4, 4, 3).mean((1, 3)).repeat(2, 0).repeat(2, 1)


class Net:
    """UNet over the block grid, cross-attending to the palette tokens. Per block it emits 15 pattern logits and 4
    slot queries, and a slot's colour logits are its query against the palette's keys."""

    def __new__(cls):
        import torch
        from diffusers import UNet2DConditionModel

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.pal = torch.nn.Sequential(torch.nn.Linear(4, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256))
                self.key = torch.nn.Linear(256, D)
                self.unet = UNet2DConditionModel(
                    in_channels=COND + 12 + 1, out_channels=len(PATS) + 4 * D, block_out_channels=(128, 256, 384),
                    down_block_types=("DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"),
                    up_block_types=("CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"),
                    cross_attention_dim=256, layers_per_block=2, attention_head_dim=32)

            def forward(self, lay, known, mask, r, pal, pmask):
                """lay (B,3,h,w), known (B,12,h,w): the block's pixels' Oklab where unmasked, mask (B,1,h,w),
                r (B,) mask ratio, pal (B,P,4), pmask (B,P) True on real colours."""
                e = self.pal(pal)
                out = self.unet(torch.cat([lay, known * (1 - mask), mask], 1), r * 1000, encoder_hidden_states=e,
                                encoder_attention_mask=pmask.float()).sample
                q = out[:, len(PATS):].unflatten(1, (4, D))
                ptr = torch.einsum("bsdhw,bpd->bsphw", q, self.key(e)) / D ** 0.5
                return out[:, :len(PATS)], ptr.masked_fill(~pmask[:, None, :, None, None], -1e4)
        return M()


def palette_tensor(rgb, share):
    lab = oklab(rgb)
    out = np.zeros((P_MAX, 4), np.float32)
    out[:len(rgb), :3], out[:len(rgb), 3] = lab, np.log(share + 1e-6) / 10
    m = np.zeros(P_MAX, bool)
    m[:len(rgb)] = True
    return out, m


def sample_item(enc, rng):
    """One training crop of an encoded scene: layout, block pixels' Oklab, pattern ids, slot pointers, palette."""
    rgb, share, idx = enc[:3]
    y = rng.integers(0, (idx.shape[0] - CROP) // 4 + 1) * 4
    x = rng.integers(0, (idx.shape[1] - CROP) // 4 + 1) * 4
    k, f = int(rng.integers(4)), bool(rng.integers(2))  # augment inside the medium: right-angle rotations and a flip

    def aug(a):
        a = np.rot90(a[y:y + CROP, x:x + CROP], k)
        return np.ascontiguousarray(a[:, ::-1] if f else a)
    idx = aug(idx)
    lab = oklab(rgb)[idx]
    pat, slots = tokens(idx)
    known = blocks(lab)
    p, m = palette_tensor(rgb, share)
    cond = blocks(oklab(aug(enc[3]))) if PAIRS else layout(lab)
    return cond.transpose(2, 0, 1), known.transpose(2, 0, 1), pat, slots.transpose(2, 0, 1), p, m


def blocks(lab):
    """(H, W, 3) -> (H/2, W/2, 12): each 2x2 block's pixels in raster order."""
    h, w = lab.shape[0] // 2, lab.shape[1] // 2
    return lab.reshape(h, 2, w, 2, 3).transpose(0, 2, 1, 3, 4).reshape(h, w, 12)


def losses(net, batch, rng, dev):
    import torch
    import torch.nn.functional as F
    lay, known, pat, slots, pal, pm = (torch.as_tensor(np.stack(x)).to(dev) for x in zip(*batch))
    b, _, h, w = lay.shape
    r = torch.cos(torch.rand(b, device=dev) * torch.pi / 2).clamp(min=1 / (h * w))  # MaskGIT's cosine schedule
    mask = (torch.rand(b, 1, h, w, device=dev) < r[:, None, None, None]).float()
    with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
        lp, lq = net(lay, known, mask, r, pal, pm)
    m = mask[:, 0].bool()
    l_pat = F.cross_entropy(lp.float().permute(0, 2, 3, 1)[m], pat[m])
    s = slots.permute(0, 2, 3, 1)[m]  # (n, 4)
    q = lq.float().permute(0, 3, 4, 1, 2)[m]  # (n, 4, P)
    use = s >= 0
    l_ptr = F.cross_entropy(q[use], s[use].long())
    return l_pat, l_ptr


def pair_scenes():
    """T8's training pairs: (palette, shares, indices, draft uint8) for each prepped real whose draft exists."""
    import glob
    keep, n = [], 0
    for c in sorted(glob.glob(f"{PAIRS}/c*/")):
        reals = np.load(f"{c}reals.npz", allow_pickle=True)["real"]
        n += len(reals)
        if not os.path.exists(f"{c}samples.npz"):
            continue
        z = np.load(f"{c}samples.npz", allow_pickle=True)
        for (p, _), d in zip(z["jobs"][:, :2], z["given"]):
            rgb, share, idx = encode(reals[p])
            keep.append((rgb, share, idx.astype(np.uint8), d[..., :3]))
    print(f"t8 pairs: {len(keep)} of {n}", flush=True)
    return keep


def prep():
    """PREP=1: N_PAIRS training scenes (bench and its near-dupes out, <= P_MAX colours, sides 128-384 so a draw
    stays seconds) with their style-lined captions -> PAIRS/prompts.json and PAIRS/reals.npz for iris_palsample."""
    from probes import iris_caption as ic
    from probes import student as s
    hold = set(json.load(open(f"{BENCH}/real_ids.json")))
    ban = hold | s.near_hold(hold)
    allr = ic.tagged(ic.data())  # the whole set, so the style line's terciles are the ones the LoRA trained on
    ban |= {r[0] for r in allr[:ic.N_EVAL]}
    ds = []
    for i in np.random.default_rng(0).permutation(len(allr)):
        r = allr[i]
        if (r[0] not in ban and CROP <= min(r[1].shape[:2]) and max(r[1].shape[:2]) <= 384
                and len(np.unique(r[1][..., :3].reshape(-1, 3), axis=0)) <= P_MAX):
            ds.append(r)
            if len(ds) == N_PAIRS:
                break
    # chunks of 200: iris_palsample holds every prompt's encoding in RAM, and 1,500 long captions (twice, for
    # STYLE_CFG) went past the 48 GB scope
    for k in range(0, len(ds), 200):
        part, d = ds[k:k + 200], f"{PAIRS}/c{k // 200:02d}"
        os.makedirs(d, exist_ok=True)
        json.dump([[c, a.shape[0], a.shape[1]] for _, a, c in part], open(f"{d}/prompts.json", "w"))
        real = np.empty(len(part), object)
        real[:] = [a[..., :3] for _, a, _ in part]
        np.savez(f"{d}/reals.npz", real=real, jobs=np.array([[p, 0] for p in range(len(part))]),
                 ids=np.array([i for i, _, _ in part]))
    print(f"t8 prep: {len(ds)} scenes", flush=True)


def scenes():
    """Training scenes, encoded once (a whole-scene np.unique per crop would starve the card): the LoRA's cached
    128-512 scenes, <= P_MAX colours, the bench and its dupe_edges out."""
    from concurrent.futures import ThreadPoolExecutor
    from probes import student as s
    with open(s.SCENES, "rb") as fh:
        rs = pickle.load(fh)
    with open(f"{BENCH}/real_ids.json") as fh:
        hold = set(json.load(fh))
    ban = hold | s.near_hold(hold)
    def enc(a):
        a = a[..., :3]
        flat = a.reshape(-1, 3).astype(np.int64)
        if len(np.unique(flat[:, 0] << 16 | flat[:, 1] << 8 | flat[:, 2])) > P_MAX:
            return None
        rgb, share, idx = encode(a)
        return rgb, share, idx.astype(np.uint8)
    todo = [a for i, a, _ in rs if i not in ban and min(a.shape[:2]) >= CROP]
    n = len(rs)
    del rs
    with ThreadPoolExecutor(12) as ex:
        keep = [e for e in ex.map(enc, todo, chunksize=64) if e is not None]
    print(f"t7 scenes: {len(keep)} of {n} (bench + {len(ban) - len(hold)} near it out, > {P_MAX} colours out)",
          flush=True)
    return keep


def train():
    import torch

    from pad import util
    torch.set_float32_matmul_precision("high")
    dev = util.device()
    os.makedirs(OUT, exist_ok=True)
    data = pair_scenes() if PAIRS else scenes()
    rng = np.random.default_rng(0)
    val = [sample_item(data[i], np.random.default_rng(i)) for i in rng.choice(len(data), 64, replace=False)]
    net = Net().to(dev)
    net.unet.enable_gradient_checkpointing()  # batch 32 at 64x64 blocks peaked past the 12 GB card; 4.0 GiB with it
    print(f"t7 net {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
    step, spent, best, last_ck = 0, 0.0, 9e9, 0.0
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(8)

    def batch(seed):
        r = np.random.default_rng(seed)
        return [sample_item(data[j], r) for j in r.integers(len(data), size=BATCH)]
    nxt = pool.submit(batch, 1)
    while spent < TRAIN_S:
        t0 = time.time()
        b, nxt = nxt.result(), pool.submit(batch, step + 2)  # decode runs ahead of the card
        lp, lq = losses(net, b, rng, dev)
        loss = lp + lq
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        spent += time.time() - t0
        if step % 100 == 0:
            print(f"step {step} {spent:.0f}s pattern {lp.item():.3f} pointer {lq.item():.3f}", flush=True)
        if spent - last_ck >= CKPT_S or spent >= TRAIN_S:
            last_ck = spent
            net.eval()
            with torch.no_grad():
                v = [sum(x.item() for x in losses(net, val[i:i + 16], np.random.default_rng(7), dev))
                     for i in range(0, len(val), 16)]
            net.train()
            v = float(np.mean(v))
            torch.save({"net": net.state_dict(), "step": step, "spent": spent}, f"{OUT}/last.pt")
            if v < best:
                best = v
                torch.save({"net": net.state_dict(), "step": step, "spent": spent}, f"{OUT}/best.pt")
            print(f"eval step {step} {spent:.0f}s val loss {v:.4f} (best {best:.4f})", flush=True)


def render(net, a, dev, rng):
    """Redraw (H, W, 3) uint8 from its own layout and palette by MaskGIT -> (H, W, 3) uint8 at the same size."""
    import torch
    rgb, share, idx = encode(a)
    H, W = a.shape[:2]
    ph, pw = -H % 8, -W % 8  # two UNet downsamples at block resolution
    lab = np.pad(oklab(rgb)[idx], ((0, ph), (0, pw), (0, 0)), mode="edge")
    h, w = lab.shape[0] // 2, lab.shape[1] // 2
    lay = torch.as_tensor((blocks(lab) if PAIRS else layout(lab)).transpose(2, 0, 1))[None].to(dev)
    p, m = (torch.as_tensor(x)[None].to(dev) for x in palette_tensor(rgb, share))
    plab = torch.as_tensor(oklab(rgb)).to(dev)
    pat = torch.zeros(h * w, dtype=torch.long, device=dev)
    slots = torch.zeros(h * w, 4, dtype=torch.long, device=dev)
    masked = torch.ones(h * w, dtype=torch.bool, device=dev)
    pats = torch.as_tensor(PATS).to(dev)
    g = torch.Generator(device=dev).manual_seed(int(rng.integers(1 << 31)))
    for s in range(STEPS):
        px = plab[torch.gather(slots, 1, pats[pat])]  # (n, 4, 3): each block's pixels in raster order
        known = px.reshape(h, w, 12).permute(2, 0, 1)[None]
        mk = masked.float().reshape(1, 1, h, w)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
            lp, lq = net(lay, known, mk, masked.float().mean()[None], p, m)
        lp = lp.float()[0].permute(1, 2, 0).reshape(-1, len(PATS)) / TEMP
        lq = lq.float()[0].permute(2, 3, 0, 1).reshape(-1, 4, P_MAX) / TEMP
        np_ = torch.multinomial(lp.softmax(-1), 1, generator=g)[:, 0]
        nq = torch.multinomial(lq.reshape(-1, P_MAX).softmax(-1), 1, generator=g).reshape(-1, 4)
        conf = lp.log_softmax(-1).gather(1, np_[:, None])[:, 0]
        used = torch.arange(4, device=dev)[None] < torch.as_tensor(NSLOT).to(dev)[np_][:, None]
        conf = conf + (lq.log_softmax(-1).gather(2, nq[..., None])[..., 0] * used).sum(1)
        pat = torch.where(masked, np_, pat)
        slots = torch.where(masked[:, None], nq, slots)
        left = int(h * w * np.cos(np.pi / 2 * (s + 1) / STEPS))  # still masked after this step
        if left == 0:
            break
        gum = -torch.log(-torch.log(torch.rand(h * w, device=dev, generator=g).clamp(1e-9, 1 - 1e-9)))
        c = torch.where(masked, conf + 4.5 * (1 - (s + 1) / STEPS) * gum, torch.full_like(conf, 9e9))
        masked = torch.zeros_like(masked)
        masked[c.argsort()[:left]] = True
    out = decode(pat.reshape(h, w).cpu().numpy(), slots.reshape(h, w, 4).cpu().numpy())
    return rgb[out[:H, :W]]


def draw():
    """RENDER=1: the reals arm (bench reals from their own layout) and the deploy arm (Iris drafts), as bench dirs."""
    import torch

    from pad import util
    dev = util.device()
    net = Net().to(dev).eval()
    net.load_state_dict(torch.load(f"{OUT}/best.pt", map_location=dev)["net"])
    with open(f"{BENCH}/data.pkl", "rb") as fh:
        rows = pickle.load(fh)
    want = set(json.load(open(f"{BENCH}/real_ids.json")))
    reals = [r[1][..., :3] for r in rows if r[0] in want]
    z = np.load(f"{DEPLOY}/samples.npz", allow_pickle=True)
    arms = {"reals": (reals, np.array([[i, 0] for i in range(len(reals))])), "deploy": (list(z["pal"]), z["jobs"])}
    if PAIRS:  # conditioned on its own pixels a real is a copy test, not an arm
        del arms["reals"]
    rng = np.random.default_rng(0)
    for name, (ims, jobs) in arms.items():
        t0 = time.time()
        out = np.empty(len(ims), object)
        for k, a in enumerate(ims):
            out[k] = render(net, a, dev, rng)
        os.makedirs(f"{OUT}/{name}", exist_ok=True)
        np.savez(f"{OUT}/{name}/samples.npz", tok=out, jobs=jobs)
        print(f"t7 {name}: {len(ims)} drawn, {(time.time() - t0) / len(ims):.2f}s each", flush=True)


if __name__ == "__main__":
    prep() if os.environ.get("PREP") == "1" else draw() if os.environ.get("RENDER") == "1" else train()
