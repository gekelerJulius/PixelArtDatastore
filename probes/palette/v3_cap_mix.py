"""Which mix of caption parts matches a whole image best (owner 2026-12-12)?

v3_cap_quality.py scored each part against SigLIP2 of the rendered crop, each part on only the rows that have it.
For a whole image the stored sig.npy vector is that crop's (cos 0.988 there), so here every mix is scored on the
same rows with no tower: image -> text retrieval among N held whole rows (rank of a row's own caption), top1 / top5.
Mixes are fixed weights per part (a part's segments averaged, the weighted parts summed, normalised), plus the
trained KEEP sampling (mean of 8 draws). "tags idf" weights each tag by its rarity among the sampled rows' tags, which
tests whether generic body-part nouns (body, head, eye) drown the one telling noun.

    .venv/bin/python probes/palette/v3_cap_mix.py [--n 512] [--reps 4]
"""
import argparse

import numpy as np

R = "scratchpad/v3"
PARTS = ("title", "view", "desc", "tags", "author")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--reps", type=int, default=4, help="disjoint row samples, results averaged")
    a = ap.parse_args()
    from pad.gen.one3 import KEEP
    z, s = np.load(f"{R}/text.npz"), np.load(f"{R}/side.npz")
    vecs, sig = np.load(f"{R}/text_vecs.npy", mmap_mode="r"), np.load(f"{R}/sig.npy", mmap_mode="r")
    nv = np.load(f"{R}/noun_vecs.npy").astype(np.float32)
    kind, off, seg, part = np.load(f"{R}/kind.npy", mmap_mode="r"), z["off"], z["seg"], z["part"]
    row_img, held = s["row_img"], s["held2"]
    rng = np.random.default_rng(0)
    cand = np.flatnonzero(held & (kind[:] == 0))
    cand = cand[np.diff(off)[row_img[cand]] > 0]
    rows_all = rng.choice(cand, a.n * a.reps, replace=False)

    def parts(r):
        u = row_img[r]
        sg, pt = seg[off[u]:off[u + 1]], part[off[u]:off[u + 1]]
        return {k: vecs[sg[pt == k]].astype(np.float32) for k in np.unique(pt)}

    mixes = {
        "tags": {3: 1},
        "tags idf": "idf",
        "desc>title>tags": "pick",
        "KEEP fixed": dict(enumerate(KEEP)),
        "no author": {0: 1, 1: 1, 2: 1, 3: 1},
        "every part": {k: 1 for k in range(5)},
        "t1 v.5 d1 g.5 a.1": {0: 1, 1: .5, 2: 1, 3: .5, 4: .1},
        "t1 v.3 d1.5 g1 a0": {0: 1, 1: .3, 2: 1.5, 3: 1},
        "t1 v.3 d1.5 idf1": "mixidf",
        "KEEP sampled": "keep",
        "KEEP fixed, idf": ("mixidf", {0: .9, 1: .7, 2: .5, 4: .4}, .4),
        "t1 v.3 d1.5 idf1 a.5": ("mixidf", {0: 1, 1: .3, 2: 1.5, 4: .5}, 1),
        "t1 v.3 d1.5 idf1.5 a.5": ("mixidf", {0: 1, 1: .3, 2: 1.5, 4: .5}, 1.5),
    }
    res = {m: [] for m in mixes}
    for rep in range(a.reps):
        rows = rows_all[rep * a.n:(rep + 1) * a.n]
        P = [parts(r) for r in rows]
        # a tag segment is "It shows <noun>.": its noun is the nearest noun vector (v3_noun_vecs: cos 0.9998-1.0002)
        tn = [(p[3] @ nv.T).argmax(1) if 3 in p else np.zeros(0, int) for p in P]
        df = np.bincount(np.concatenate(tn), minlength=len(nv))
        idf = np.log(len(rows) / np.maximum(df, 1))
        V = np.asarray(sig[np.sort(rows)], np.float32)[np.argsort(np.argsort(rows))]
        for m, w in mixes.items():
            T = np.zeros((len(rows), V.shape[1]), np.float32)
            for i, p in enumerate(P):
                if w == "keep":
                    for _ in range(8):
                        have = list(p)
                        kept = [k for k in have if rng.random() < KEEP[k]] or [rng.choice(have)]
                        v = sum(p[k].mean(0) for k in kept)
                        T[i] += v / np.linalg.norm(v)
                    continue
                if w == "pick":
                    k = next((k for k in (2, 0, 3, 1, 4) if k in p), None)
                    T[i] = p[k].mean(0) if k is not None else 0
                    continue
                tg = (idf[tn[i]][:, None] * p[3]).sum(0) / max(idf[tn[i]].sum(), 1e-6) if 3 in p else 0
                if w == "idf":
                    T[i] = tg
                elif w == "mixidf":
                    T[i] = sum(c * p[k].mean(0) for k, c in {0: 1, 1: .3, 2: 1.5}.items() if k in p) + tg
                elif isinstance(w, tuple):
                    T[i] = sum(c * p[k].mean(0) for k, c in w[1].items() if k in p) + w[2] * tg
                else:
                    T[i] = sum(c * p[k].mean(0) for k, c in w.items() if k in p)
            T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
            S = V @ T.T
            rank = (S > S.diagonal()[:, None]).sum(1)
            # text -> image: each caption ranks the images, so a kind of caption that sits closer to every image (desc
            # against tags) cannot steal other rows' ranks as it does image -> text
            rt = (S > S.diagonal()[None, :]).sum(0)
            res[m].append(((rank == 0).mean(), (rank < 5).mean(), S.diagonal().mean(), (rt == 0).mean(), (rt < 5).mean()))
    print(f"whole held rows, image -> text among {a.n}, {a.reps} samples (chance top1 {1 / a.n:.3f})")
    print(f"{'mix':>20} {'i>t1':>6} {'i>t5':>6} {'cos':>6} {'t>i1':>6} {'t>i5':>6}   i>t1 range")
    for m, v in res.items():
        v = np.array(v)
        print(f"{m:>20} {v[:, 0].mean():6.3f} {v[:, 1].mean():6.3f} {v[:, 2].mean():6.3f} {v[:, 3].mean():6.3f} "
              f"{v[:, 4].mean():6.3f}   "
              f"{v[:, 0].min():.3f}-{v[:, 0].max():.3f}")
    have = np.array([[(part[off[row_img[r]]:off[row_img[r] + 1]] == k).any() for k in range(5)] for r in rows_all])
    print("part coverage on these rows:", dict(zip(PARTS, have.mean(0).round(3))))


if __name__ == "__main__":
    main()
