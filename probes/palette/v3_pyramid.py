"""The plan pyramid's level centres (one3's coarse-to-fine plan): cells of 1, 2, 4 and 8 a side over the 16 x 16 plan,
each the mean of its blocks' plan centres (one3.pyramid), clustered per level with fewer codes at the coarse end. No
DINO pass: the stored v3_plan codes and their centres are the input.

  --fit      level centres from FIT_N rows -> scratchpad/v3/pyr_k{K}_s{side}.npy
  --look     per-level code statistics and a sheet (real | 1 | 2 | 4 | 8 | 16 a side, codes in random colours)
  --info N   per level, what it adds beyond its parent: H(code | parent cell's code) a cell, Miller-Madow corrected,
             and the bits an image (cells x that), against the windows' shares of one3_pyr's training (CPU)
  --knn N    how well the image vector predicts each level: CE (nats) of N held rows' codes under their 50 nearest
             references' codes (by SigLIP, add-0.5 smoothing over K + 2), against the codes' unigram CE (CPU)
  --resid K2 a second 1 x 1 code (residual VQ): K2 Euclidean centres on what is left of the image's cell vector after
             its first code's centre; on held rows, cos to the image for the first code alone, both codes, and the
             single K 1024 code (10 bits, as 32 x 32), H(code 2 | code 1), and each code's CE under the image
             vector's neighbours as in --knn (CPU)
  --check N  card: on N rows, the codes from the real DINO features pooled per cell against the ones from the
             stored codes' centres (agreement, and the cosine of the two cell vectors)"""
import argparse
import os
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path[:0] = ["."]
from pad.gen.one3 import pyramid, P  # noqa: E402
from probes.palette.v3_plan import ROOT, DST, PK, C, DEV, render, kmeans, Dino, loader  # noqa: E402

LEVELS = tuple(int(k) for k in os.environ.get("PYR", "1024,1024,1024,1024").split(","))  # codes at 1, 2, 4, 8 a side


def files():
    return [f"{DST}/pyr_k{k}_s{2 ** i}.npy" for i, k in enumerate(LEVELS)]


def stored():
    done = int(np.load(f"{DST}/plan_done.npy"))
    plan = np.load(f"{DST}/plan.npy", mmap_mode="r")
    cen = F.normalize(torch.from_numpy(np.load(f"{DST}/plan_k{PK}.npy")).float(), dim=-1)
    return done, plan, cen


def cell_vectors(plan_rows, cen, i):
    """(b, P, P) codes -> (n, D) unit mean-centre vectors of level i's cells that have a code"""
    s, r = 2 ** i, P >> i
    has = plan_rows < PK
    f = cen[plan_rows.clamp(max=PK - 1)] * has[..., None]
    v = f.view(len(f), s, r, s, r, -1).sum((2, 4)).flatten(0, 2)
    return F.normalize(v[has.view(len(f), s, r, s, r).any(4).any(2).flatten()], dim=-1)


def fit(n, per):
    done, plan, cen = stored()
    cen = cen.to(DEV)
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(done, n, replace=False))
    for i, (k, path) in enumerate(zip(LEVELS, files())):
        if os.path.exists(path):  # a run's codes come from these files: never re-fit one under it
            print(f"level {2 ** i} a side: {path} kept", flush=True)
            continue
        xs = []
        for j in range(0, n, 2000):
            v = cell_vectors(torch.from_numpy(plan[rows[j:j + 2000]].astype(np.int64)).to(DEV), cen, i)
            keep = torch.randperm(len(v), generator=torch.Generator().manual_seed(j))[:per * 2000 // n + 1]
            xs.append(v[keep.to(DEV)])
        x = torch.cat(xs)
        print(f"level {2 ** i} a side: {len(x)} cell vectors from {n} of {done} rows, K {k}", flush=True)
        np.save(path, kmeans(x, k).cpu().numpy())


def look(out):
    done, plan, cen = stored()
    lv = [torch.from_numpy(np.load(p)) for p in files()]
    rng = np.random.default_rng(0)
    q = torch.from_numpy(plan[np.sort(rng.choice(done, 20000, replace=False))].astype(np.int64))
    for i, c in enumerate(pyramid(q, cen, lv, PK) + [q]):
        k = LEVELS[i] if i < len(LEVELS) else PK
        n = torch.bincount(c.flatten(), minlength=k + 2).double()
        p = n[:k] / n[:k].sum()
        ppl = float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum()))
        print(f"{c.shape[1]:>2} a side, K {k}: code {float(n[:k].sum() / n.sum()):.3f} CLEAR {float(n[k] / n.sum()):.3f}"
              f" OUT {float(n[k + 1] / n.sum()):.3f}; used {int((n[:k] > 0).sum())}, perplexity {ppl:.0f}", flush=True)
    ix = np.load(f"{ROOT}/index.npy", mmap_mode="r")
    blob = np.memmap(f"{ROOT}/maps.bin", np.uint8, "r")
    pals, npal = np.load(f"{ROOT}/pals.npy", mmap_mode="r"), np.load(f"{ROOT}/npal.npy", mmap_mode="r")
    rows = np.sort(rng.choice(done, 12, replace=False))
    q = torch.from_numpy(plan[rows].astype(np.int64))
    levels = pyramid(q, cen, lv, PK) + [q]
    hue = [np.concatenate([(np.random.default_rng(i).random((k, 3)) * 255), [[128] * 3, [40] * 3]]).astype(np.uint8)
           for i, k in enumerate(list(LEVELS) + [PK])]
    tiles = []
    for j, r in enumerate(rows):
        im = render(ix, blob, pals, npal, int(r))[0]
        row = [im] + [np.repeat(np.repeat(hue[i][c[j].numpy()], C // c.shape[1], 0), C // c.shape[1], 1)
                      for i, c in enumerate(levels)]
        tiles.append(np.concatenate(row, 1))
    from PIL import Image
    g = np.concatenate([np.concatenate(tiles[i:i + 2], 1) for i in range(0, len(tiles), 2)], 0)
    Image.fromarray(g).save(out)


def check(n):
    done, plan, cen = stored()
    lv = [torch.from_numpy(np.load(p)).cuda() for p in files()]
    rows = np.sort(np.random.default_rng(1).choice(done, n, replace=False))
    D, cen = Dino("cuda"), cen.cuda()
    agree, cos, cnt, fine = np.zeros(len(LEVELS)), np.zeros(len(LEVELS)), np.zeros(len(LEVELS)), []
    k0 = 0
    for im, opq, ins in loader(rows, 128, 8):
        q = torch.from_numpy(plan[rows[k0:k0 + len(im)]].astype(np.int64)).cuda()
        k0 += len(im)
        feat = D(im).view(len(im), P, P, -1)
        fine.append(float(((feat @ cen.T).argmax(-1) == q)[q < PK].float().mean()))
        mine = pyramid(q, cen, lv, PK)
        for i, KC in enumerate(lv):
            s, r = 2 ** i, P >> i
            has = q < PK
            real = F.normalize((feat * has[..., None]).view(len(im), s, r, s, r, -1).sum((2, 4)), dim=-1)
            appr = F.normalize((cen[q.clamp(max=PK - 1)] * has[..., None]).view(len(im), s, r, s, r, -1).sum((2, 4)),
                               dim=-1)
            ok = mine[i] < len(KC)
            agree[i] += float(((real @ KC.T).argmax(-1) == mine[i])[ok].sum())
            cos[i] += float((real * appr).sum(-1)[ok].sum())
            cnt[i] += float(ok.sum())
    print(f"{n} rows; the stored fine codes against a fresh DINO pass: {np.mean(fine):.3f} agree")
    for i in range(len(LEVELS)):
        print(f"{2 ** i} a side, K {LEVELS[i]}: real-pooled code = derived code {agree[i] / cnt[i]:.3f}, "
              f"cos(real pooled, mean of centres) {cos[i] / cnt[i]:.3f}")


def info(n):
    done, plan, cen = stored()
    lv = [torch.from_numpy(np.load(p)) for p in files()]
    rows = np.sort(np.random.default_rng(1).choice(done, n, replace=False))
    q = torch.from_numpy(plan[rows].astype(np.int64))
    cs = [torch.cat(c) for c in zip(*(pyramid(q[i:i + 8192], cen, lv, PK) + [q[i:i + 8192]]
                                      for i in range(0, n, 8192)))]

    def h(x):  # Miller-Madow entropy of integer symbols, bits
        c = torch.bincount(x).double()
        c = c[c > 0]
        p = c / c.sum()
        return float(-(p * p.log()).sum() + (len(c) - 1) / (2 * c.sum())) / np.log(2)

    print(f"{n} rows; bits: H(code), H(code | parent), cells x H(code | parent) an image")
    for i, c in enumerate(cs):
        s = c.shape[1]
        if i == 0:
            hc, hcp = h(c.flatten()), h(c.flatten())
        else:
            par = cs[i - 1].repeat_interleave(2, 1).repeat_interleave(2, 2)
            joint = par.flatten() * 2048 + c.flatten()
            hc, hcp = h(c.flatten()), h(joint) - h(par.flatten())
        print(f"{s:>2} a side: {hc:.2f}  {hcp:.2f}  {s * s * hcp:8.1f}")


def kmeans_e(x, k, it=25, seed=0):
    """Euclidean k-means (residuals are not unit vectors)"""
    C = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))[:k]].clone()
    for i in range(it):
        a = torch.cat([(2 * x[j:j + 65536] @ C.T - (C * C).sum(1)).argmax(1) for j in range(0, len(x), 65536)])
        n = torch.bincount(a, minlength=k)
        C = torch.where(n[:, None] > 0, torch.zeros_like(C).index_add_(0, a, x) / n.clamp(min=1)[:, None], C)
    print(f"kmeans_e K {k}: empty {int((n == 0).sum())}, largest share {float(n.max() / len(x)):.3f}", flush=True)
    return C


def nb_ce(c, nb, n, K, k=50):
    """CE (nats) of the first N rows' codes C under their K nearest references' codes, and the unigram's"""
    uni = torch.bincount(c[n:], minlength=K).double() + 0.5
    uni = uni / uni.sum()
    cnt = torch.zeros(n, K, dtype=torch.float64).scatter_add_(1, c[n:][nb], torch.ones(n, k, dtype=torch.float64))
    p = (cnt + 0.5 * uni * K) / (k + 0.5 * K)
    return float(-uni[c[:n]].log().mean()), float(-p.gather(1, c[:n, None]).log().mean())


def resid(k2s, n=20000, refs=200000, k=50):
    done, plan, cen = stored()
    held = np.load(f"{DST}/held.npy", mmap_mode="r")[:done]
    rng = np.random.default_rng(3)
    n = min(n, int(held.sum()))
    rows = np.concatenate([np.sort(rng.choice(np.flatnonzero(held), n, replace=False)),
                           np.sort(rng.choice(np.flatnonzero(~held), refs, replace=False))])
    q = torch.from_numpy(plan[rows].astype(np.int64))
    has = (q < PK).flatten(1).any(1)
    v = torch.cat([(cen[q[i:i + 8192].clamp(max=PK - 1)] * (q[i:i + 8192] < PK)[..., None]).sum((1, 2))
                   for i in range(0, len(q), 8192)])
    keep = has.numpy()
    n = int(keep[:n].sum())
    v, rows = F.normalize(v[has], dim=-1), rows[keep]
    sig = F.normalize(torch.from_numpy(np.load(f"{DST}/sig.npy", mmap_mode="r")[rows].astype(np.float32)), dim=-1)
    nb = torch.cat([(sig[i:min(i + 500, n)] @ sig[n:].T).topk(k, 1).indices for i in range(0, n, 500)])
    l1 = F.normalize(torch.from_numpy(np.load(f"{DST}/pyr_k{LEVELS[0]}_s1.npy")).float(), dim=-1)
    big = F.normalize(torch.from_numpy(np.load(f"{DST}/pyr_k1024_s1.npy")).float(), dim=-1)
    c1, cb = (v @ l1.T).argmax(1), (v @ big.T).argmax(1)
    r = v - l1[c1]
    cos = lambda x: float(F.cosine_similarity(v[:n], x[:n], dim=-1).mean())  # noqa: E731
    u1, n1 = nb_ce(c1, nb, n, len(l1), k)
    ub, nbb = nb_ce(cb, nb, n, len(big), k)
    print(f"{n} held, {len(v) - n} reference rows with a code; cos to the image, unigram CE, neighbours' CE (nats)")
    print(f"code 1 alone (K {len(l1)}): cos {cos(l1[c1]):.3f}  CE {u1:.2f} / {n1:.2f}")
    print(f"single K 1024 code:      cos {cos(big[cb]):.3f}  CE {ub:.2f} / {nbb:.2f}")
    def h(x):  # plug-in entropy, bits
        p = torch.bincount(x).double()
        p = p[p > 0] / len(x)
        return float(-(p * p.log()).sum()) / np.log(2)

    for k2 in k2s:
        C2 = kmeans_e(r[n:], k2)
        c2 = (2 * r @ C2.T - (C2 * C2).sum(1)).argmax(1)
        u2, n2 = nb_ce(c2, nb, n, k2, k)
        uj, nj = nb_ce(c1 * k2 + c2, nb, n, len(l1) * k2, k)
        print(f"+ code 2 (K2 {k2}): cos {cos(l1[c1] + C2[c2]):.3f}  code 2 CE {u2:.2f} / {n2:.2f}  "
              f"pair CE {uj:.2f} / {nj:.2f}  H(c2 | c1) {h(c1 * k2 + c2) - h(c1):.2f} bits of {np.log2(k2):.0f}")


def knn(n, refs=200000, k=50):
    done, plan, cen = stored()
    lv = [torch.from_numpy(np.load(p)) for p in files()]
    held = np.load(f"{DST}/held.npy", mmap_mode="r")[:done]
    rng = np.random.default_rng(2)
    rows = np.concatenate([np.sort(rng.choice(np.flatnonzero(held), n, replace=False)),
                           np.sort(rng.choice(np.flatnonzero(~held), refs, replace=False))])
    q = torch.from_numpy(plan[rows].astype(np.int64))
    cs = [torch.cat(c) for c in zip(*(pyramid(q[i:i + 8192], cen, lv, PK) + [q[i:i + 8192]]
                                      for i in range(0, len(q), 8192)))]
    sig = F.normalize(torch.from_numpy(np.load(f"{DST}/sig.npy", mmap_mode="r")[rows].astype(np.float32)), dim=-1)
    nb = torch.cat([(sig[i:i + 500] @ sig[n:].T).topk(k, 1).indices for i in range(0, n, 500)])
    for c, K in zip(cs[:3], LEVELS[:3]):
        c = c.flatten(1)
        uni = torch.bincount(c[n:].flatten(), minlength=K + 2).double() + 0.5
        uni = uni / uni.sum()
        ce_u = float(-uni[c[:n]].log().mean())
        cnt = torch.zeros(n, c.shape[1], K + 2, dtype=torch.float64)
        for j in range(k):
            cnt.scatter_add_(2, c[n:][nb[:, j]][..., None], torch.ones(n, c.shape[1], 1, dtype=torch.float64))
        p = (cnt + 0.5 * uni * (K + 2)) / (k + 0.5 * (K + 2))
        ce = float(-p.gather(2, c[:n][..., None]).log().mean())
        print(f"{int(c.shape[1] ** 0.5)} a side: unigram CE {ce_u:.2f}, image vector's neighbours {ce:.2f} nats")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--fit-n", type=int, default=100000)
    ap.add_argument("--per", type=int, default=300000, help="cell vectors kept a level for the k-means")
    ap.add_argument("--look", metavar="PNG")
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--info", type=int, default=0)
    ap.add_argument("--knn", type=int, default=0)
    ap.add_argument("--resid", type=int, nargs="*")
    a = ap.parse_args()
    if a.fit:
        fit(a.fit_n, a.per)
    if a.look:
        look(a.look)
    if a.check:
        check(a.check)
    if a.info:
        info(a.info)
    if a.knn:
        knn(a.knn)
    if a.resid:
        resid(a.resid)
