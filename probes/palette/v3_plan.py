"""The plan group's codes for data v3 (part 37, one3's plan arm): each 8 px block of the 128 canvas gets the nearest of
PK DINOv3 patch centres, computed once on the image over mid grey (alpha-aware: CLEAR is grey), so a trainer reads
codes and never runs DINO. Per block: the code where at least half its pixels are opaque, CLEAR (= PK) where at
least half are inside the image but fewer opaque, OUT (= PK + 1) where most of it is outside (a known token, never
hidden, as PAD). The 128 canvas at 2x nearest is DINO's 16 x 16 patches at 256, as edgecol.data.Planner reads 64 px
windows; the centres are fitted fresh because a patch here sees 8 px of image, not 4.

  --fit    the centres: spherical k-means on block features of FIT_N train rows -> scratchpad/v3/plan_k{PK}.npy
  (default) every row -> scratchpad/v3/plan.npy (n, 16, 16) uint16, resumable (plan_done.npy)
  ./gpu-job.sh v3-plan sh -c 'python probes/palette/v3_plan.py --fit && python probes/palette/v3_plan.py'"""
import argparse
import os
import sys
import time
import zlib

import numpy as np
import torch
from torch.nn import functional as F

sys.path[:0] = ["."]
ROOT = os.environ.get("OUT", "scratchpad/v3")
DST = os.environ.get("DST", ROOT)   # where the centres and codes go (a test points it elsewhere)
PK, C, B = int(os.environ.get("PK", "1024")), 128, 16   # codes, canvas, blocks a side
DEV = os.environ.get("DEV", "cuda")


def render(ix, blob, pals, npal, r):
    """row r -> ((C, C, 3) uint8 over grey, (B, B) opaque share, (B, B) inside share)"""
    o, n, h, w = ix[r]
    a = np.frombuffer(zlib.decompress(blob[o:o + n]), np.uint8).reshape(h, w)
    im = np.full((C, C, 3), 128, np.uint8)
    op = a < min(int(npal[r]), 64)                      # a slot, not CLEAR
    im[:h, :w] = np.where(op[..., None], pals[r][a.clip(max=63)], 128)
    ins, opq = np.zeros((C, C), np.float32), np.zeros((C, C), np.float32)
    ins[:h, :w], opq[:h, :w] = 1, op
    pool = lambda m: m.reshape(B, C // B, B, C // B).mean((1, 3))
    return im, pool(opq), pool(ins)


class Rows(torch.utils.data.Dataset):
    def __init__(s, rows):
        s.rows = rows

    def __len__(s):
        return len(s.rows)

    def __getitem__(s, i):
        if not hasattr(s, "ix"):  # opened per worker
            s.ix = np.load(f"{ROOT}/index.npy", mmap_mode="r")
            s.blob = np.memmap(f"{ROOT}/maps.bin", np.uint8, "r")
            s.pals, s.npal = np.load(f"{ROOT}/pals.npy", mmap_mode="r"), np.load(f"{ROOT}/npal.npy", mmap_mode="r")
        return render(s.ix, s.blob, s.pals, s.npal, int(s.rows[i]))


class Dino:
    def __init__(s, dev):
        from transformers import AutoModel
        s.m = AutoModel.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m", dtype=torch.bfloat16)
        s.m = s.m.to(dev).eval().requires_grad_(False)
        s.skip, s.dev = 1 + getattr(s.m.config, "num_register_tokens", 0), dev
        s.mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
        s.std = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]

    @torch.no_grad()
    def __call__(s, im):
        """(b, C, C, 3) uint8 -> (b, B * B, 768) unit block features"""
        x = im.to(s.dev).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, scale_factor=256 // C, mode="nearest")
        hs = s.m(pixel_values=((x - s.mean) / s.std).bfloat16()).last_hidden_state.float()[:, s.skip:]
        return F.normalize(hs, dim=-1)


def codes(feat, opq, ins, KC):
    """-> (b, B, B) int: nearest centre, CLEAR (PK) or OUT (PK + 1)"""
    c = (feat @ KC.T).argmax(-1).view(-1, B, B)
    c = torch.where(opq >= 0.5, c, PK)
    return torch.where(ins >= 0.5, c, PK + 1)


def kmeans(x, k, it=25, seed=0):
    """spherical: unit centres, cos assignment (the Planner's argmax over normalised centres)"""
    g = torch.Generator().manual_seed(seed)
    Cn = x[torch.randperm(len(x), generator=g)[:k].to(x.device)].clone()
    for i in range(it):
        a = torch.cat([(x[j:j + 65536] @ Cn.T).argmax(1) for j in range(0, len(x), 65536)])
        n = torch.bincount(a, minlength=k)
        s_ = torch.zeros_like(Cn).index_add_(0, a, x)
        Cn = torch.where(n[:, None] > 0, F.normalize(s_, dim=1), Cn)
        print(f"kmeans it {i}: empty {int((n == 0).sum())}, largest {int(n.max())}", flush=True)
    return Cn


def loader(rows, bs, workers):
    return torch.utils.data.DataLoader(Rows(rows), bs, num_workers=workers, pin_memory=DEV == "cuda")


def fit(n, per, bs, workers):
    held = np.load(f"{ROOT}/side.npz")["held2"]
    rows = np.sort(np.random.default_rng(0).choice(np.flatnonzero(~held), n, replace=False))
    D, out, g = Dino(DEV), [], torch.Generator().manual_seed(1)
    for im, opq, ins in loader(rows, bs, workers):
        f = D(im).cpu()
        for j in range(len(f)):
            ok = torch.from_numpy(np.flatnonzero((opq[j] >= 0.5).flatten().numpy()))
            out.append(f[j, ok[torch.randperm(len(ok), generator=g)[:per]]])
    x = torch.cat(out).to(DEV)
    print(f"fit on {len(x)} block features of {n} rows", flush=True)
    np.save(f"{DST}/plan_k{PK}.npy", kmeans(x, PK).cpu().numpy())


def encode(bs, workers, limit=0):
    n = len(np.load(f"{ROOT}/index.npy", mmap_mode="r")) if not limit else limit
    path, done_p = f"{DST}/plan.npy", f"{DST}/plan_done.npy"
    out = np.lib.format.open_memmap(path, "r+" if os.path.exists(path) else "w+", np.uint16, (n, B, B))
    done = int(np.load(done_p)) if os.path.exists(done_p) else 0
    KC = torch.from_numpy(np.load(f"{DST}/plan_k{PK}.npy")).float().to(DEV)
    D, t0, chunk = Dino(DEV), time.time(), 200_000
    for s in range(done, n, chunk):
        e = min(s + chunk, n)
        k = s
        for im, opq, ins in loader(np.arange(s, e), bs, workers):
            c = codes(D(im), opq.to(DEV), ins.to(DEV), KC)
            out[k:k + len(c)] = c.cpu().numpy().astype(np.uint16)
            k += len(c)
        out.flush()
        np.save(done_p, e)
        print(f"{e}/{n} rows, {(e - done) / (time.time() - t0):.0f} rows/s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--fit-n", type=int, default=60000)
    ap.add_argument("--per", type=int, default=16, help="block features kept a fit row")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="encode only the first N rows (a test)")
    a = ap.parse_args()
    fit(a.fit_n, a.per, a.bs, a.workers) if a.fit else encode(a.bs, a.workers, a.limit)
