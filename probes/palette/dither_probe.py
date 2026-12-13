# Which dither representation fits the data, and is dither a tell now (docs .../8-any-vs-raster/16-region-b-and-dither.md).
# Input: eval draw dumps ({"draw": [...], "real": [...]}, uint8 RGB). Regions are 8-connected same-colour components,
# the regions of stage A's 4-kind links. A dot is a region of <= 4 px; it is enclosed when every pixel around it
# belongs to one other region, its host. Per image it reads:
#   regions, dot1 (share of px in 1-px regions), enc (share of dots enclosed), coh (share of enclosed dots whose colour
#   is the most common dot colour of their host, hosts with >= 2 dots), saved (colour decisions a two-colour region
#   would save: merged dots minus hosts, over regions), dith (share of 4x4 tiles that are two-colour dither), bayer
#   (share of dither tiles that a 4x4 Bayer threshold at some phase and polarity reproduces exactly), stray (share of
#   dots whose colour appears nowhere within 2 px outside the dot).
# Usage: CUDA_VISIBLE_DEVICES= .venv/bin/python probes/palette/dither_probe.py draws_a.pkl [draws_b.pkl ...]
import pickle
import sys

import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score

B4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])
BAYER = {(np.roll(np.roll(B4, dy, 0), dx, 1) < t).tobytes() for dy in range(4) for dx in range(4) for t in range(1, 16)}
BAYER |= {(~np.frombuffer(p, bool).reshape(4, 4)).tobytes() for p in BAYER}
K8 = np.ones((3, 3), bool)


def regions(im):
    key = (im[..., 0].astype(np.int64) << 16) | (im[..., 1].astype(np.int64) << 8) | im[..., 2]
    lab, n = np.zeros(key.shape, np.int64), 0
    for c in np.unique(key):
        l, k = ndimage.label(key == c, K8)
        lab[l > 0] = l[l > 0] + n
        n += k
    return key, lab, n


def stats(im):
    key, lab, n = regions(im)
    sz = np.bincount(lab.ravel(), minlength=n + 1)
    dots = [r for r in range(1, n + 1) if sz[r] <= 4]
    host_dots, stray = {}, 0
    for r, sl in zip(range(1, n + 1), ndimage.find_objects(lab)):
        if sz[r] > 4:
            continue
        ys, xs = slice(max(sl[0].start - 1, 0), sl[0].stop + 1), slice(max(sl[1].start - 1, 0), sl[1].stop + 1)
        own = lab[ys, xs] == r
        ring = ndimage.binary_dilation(own, K8) & ~own
        nb = np.unique(lab[ys, xs][ring])
        y2, x2 = slice(max(sl[0].start - 2, 0), sl[0].stop + 2), slice(max(sl[1].start - 2, 0), sl[1].stop + 2)
        c = key[sl][lab[sl] == r][0]
        stray += not ((key[y2, x2] == c) & (lab[y2, x2] != r)).any()
        if len(nb) == 1:
            host_dots.setdefault(int(nb[0]), []).append(int(key[ys, xs][own][0]))
    enc = sum(len(v) for v in host_dots.values())
    coh_n = coh_k = merged = hosts = 0
    for v in host_dots.values():
        vals, cnt = np.unique(v, return_counts=True)
        if len(v) >= 2:
            coh_n += len(v); coh_k += cnt.max()
        if cnt.max() >= 2:  # the host + its majority-colour dots become one two-colour region
            merged += cnt.max(); hosts += 1
    h, w = key.shape
    dith = bay = tiles = 0
    for y in range(0, h - 3, 4):
        for x in range(0, w - 3, 4):
            t = key[y:y + 4, x:x + 4]
            tiles += 1
            u = np.unique(t)
            if len(u) != 2:
                continue
            b = t == u[0]
            lone = sum(ndimage.label(b if v else ~b)[1] for v in (0, 1))  # 4-connected pieces of both colours
            if lone >= 4:  # alternating, not two solid halves
                dith += 1
                bay += b.tobytes() in BAYER
    return {"regions": n, "dot1": float((sz[1:] == 1).sum() / key.size), "enc": enc / max(len(dots), 1),
            "coh": coh_k / coh_n if coh_n else np.nan, "saved": (merged - hosts) / n, "dith": dith / max(tiles, 1),
            "bayer": bay / dith if dith else np.nan, "stray": stray / max(len(dots), 1)}


def table(ims):
    return {k: np.array([s[k] for s in ss]) for ss in [[stats(im) for im in ims]] for k in ss[0]}


if __name__ == "__main__":
    real = None
    for p in sys.argv[1:]:
        d = pickle.load(open(p, "rb"))
        if real is None:
            real = table(d["real"])
            print("real   " + "  ".join(f"{k} {np.nanmean(v):.4f}" for k, v in real.items()), flush=True)
        dr = table(d["draw"])
        auc = {k: roc_auc_score(np.r_[np.zeros(len(real[k])), np.ones(len(v))], np.nan_to_num(np.r_[real[k], v]))
               for k, v in dr.items()}
        print(f"{p.split('/')[-2]}/{p.split('/')[-1]}\n  draw " + "  ".join(f"{k} {np.nanmean(v):.4f}" for k, v in dr.items())
              + "\n  auc  " + "  ".join(f"{k} {a:.3f}" for k, a in auc.items()), flush=True)
