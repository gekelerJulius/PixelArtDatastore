# Train/deploy mismatch read (2026-11-21, the audit after A's SELF finding). Two tells no critic was pointed at:
# 1. Codebook: the scene prior draws palette colours as codes of a 1024-entry Oklab k-means, and the chain paints the
#    centroids, so every drawn colour sits on the codebook; B trained on exact real colours. Per image: mean Oklab
#    distance of its distinct colours to the nearest code (real colours: the 0.0116 quantisation error), AUC drawn vs real.
# 2. Merged cuts: B colours A's regions, and on real links touching regions always differ. Where the final image has
#    equal colours across a link A drew as a cut, B merged two regions (same-step draws that cannot see each other, a
#    forced pick when every colour is forbidden, or two palette slots of one colour). Share of A's cuts merged, and of
#    A's joins split (0 by region fill), against the same read of the real links on the real images (0 by construction).
# usage: deploy_gap_read.py KC.npy name ...   (name: a links_<x>.npz / draws_<x>.pkl pair without the prefix)
import pickle
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, ".")
from pad.gen.colour import oklab  # noqa: E402

OFF = [(0, 1), (1, 0), (1, 1), (1, -1)]


def im_links(im, v):
    """(h, w, 3) image, (64, 64, 4) valid links -> (bool links of equal colour, the valid mask) on the image's area"""
    h, w = im.shape[:2]
    a = np.asarray(im)[..., :3].astype(np.int32)
    p = np.pad(a, ((0, 1), (1, 1), (0, 0)), constant_values=-1)
    out = np.zeros((h, w, 4), bool)
    for ch, (dy, dx) in enumerate(OFF):
        out[..., ch] = (p[dy:dy + h, 1 + dx:1 + dx + w] == a).all(-1)
    return out, v[:h, :w]


def code_dist(im, KC):
    c = np.unique(np.asarray(im)[..., :3].reshape(-1, 3), axis=0)
    lab = oklab(torch.from_numpy(c).float() / 127.5 - 1)
    return float(torch.cdist(lab, KC).min(1)[0].mean())


def dups(KC, n=20000):
    """3. Duplicate codes: real s64b palettes quantised to KC, the share of windows with two used colours on one code"""
    P = np.load("scratchpad/s64b/pals.npy", mmap_mode="r")
    p = torch.from_numpy(np.asarray(P[np.sort(np.random.default_rng(0).choice(len(P), n, replace=False))]).astype(np.float32))
    u, code = p[..., 0] > 0.5, torch.cdist(p[..., 1:], KC[None].expand(len(p), -1, -1)).argmin(-1)
    d = np.array([int(u[j].sum()) - len(torch.unique(code[j][u[j]])) for j in range(len(p))])
    print(f"real palettes: windows with a duplicate code {(d > 0).mean():.3f}, duplicate slots {d.mean():.2f} of "
          f"{float(u.sum(1).float().mean()):.1f} used", flush=True)


def main():
    KC = torch.from_numpy(np.load(sys.argv[1])).float()
    dups(KC)
    for name in sys.argv[2:]:
        d, z = pickle.load(open(f"{name.replace('NAME', 'draws')}.pkl", "rb")), np.load(f"{name.replace('NAME', 'links')}.npz")
        dr, rl, va = z["drawn"], z["real"], z["valid"]
        st = {k: [0, 0] for k in ("cut_merged", "join_split", "real_cut_merged", "real_join_split")}
        for j, (im, re) in enumerate(zip(d["draw"], d["real"])):
            for (img, lk, pre) in ((im, dr[j], ""), (re, rl[j], "real_")):
                eq, v = im_links(img, va[j])
                l = lk[:img.shape[0], :img.shape[1]] & v
                st[pre + "cut_merged"][0] += int((eq & ~l & v).sum()); st[pre + "cut_merged"][1] += int((~l & v).sum())
                st[pre + "join_split"][0] += int((~eq & l).sum()); st[pre + "join_split"][1] += int(l.sum())
        cd = np.array([code_dist(im, KC) for im in d["draw"]]); cr = np.array([code_dist(im, KC) for im in d["real"]])
        auc = roc_auc_score(np.r_[np.ones(len(cr)), np.zeros(len(cd))], np.r_[cr, cd])
        print(f"{name}: " + "  ".join(f"{k} {a / max(b, 1):.4f}" for k, (a, b) in st.items())
              + f"  code_dist drawn {cd.mean():.4f} real {cr.mean():.4f} auc {auc:.3f}", flush=True)


if __name__ == "__main__":
    main()
