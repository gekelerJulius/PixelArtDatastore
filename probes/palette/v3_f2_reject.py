"""Is a florence2 description that agrees_any rejected still worth having in a caption (owner 2026-12-12)?

v3_side keeps florence2's description only when a title or the noun tags vouch for its subject; the rest (a wrong
franchise, a wrong subject) is left out. Here, on held whole rows, the caption without a description is scored
against the same caption with one, separately for rows whose description was kept and rows whose description was
rejected: text -> image retrieval among N rows of the group (each caption ranks the images, v3_cap_mix's direction),
image vector the stored sig.npy one (the rendered crop's at cos 0.988 for whole rows). If a rejected description
still lifts retrieval, it carries more about its image than it gets wrong, and a lower weight may be the right use.

    .venv/bin/python probes/palette/v3_f2_reject.py [--n 512] [--sample 6000]
"""
import argparse

import numpy as np

R = "scratchpad/v3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=512, help="rows per group and pool")
    ap.add_argument("--sample", type=int, default=6000, help="held whole rows looked up in the store")
    a = ap.parse_args()
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    from pad import db
    from pad.gen import caption_match as cm
    from pad.gen.siglip import REPO
    torch.set_num_threads(12)
    z, s = np.load(f"{R}/text.npz"), np.load(f"{R}/side.npz")
    off, seg, part = z["off"], z["seg"], z["part"]
    vecs, sig = np.load(f"{R}/text_vecs.npy", mmap_mode="r"), np.load(f"{R}/sig.npy", mmap_mode="r")
    nv = np.load(f"{R}/noun_vecs.npy").astype(np.float32)
    kind, ids = np.load(f"{R}/kind.npy", mmap_mode="r"), np.load(f"{R}/ids.npy", mmap_mode="r")
    row_img, held = s["row_img"], s["held2"]
    rng = np.random.default_rng(1)
    cand = np.flatnonzero(held & (kind[:] == 0))
    cand = cand[np.diff(off)[row_img[cand]] > 0]
    rows = np.sort(rng.choice(cand, min(a.sample, len(cand)), replace=False))
    conn = db.connect()
    f2 = dict(conn.execute("SELECT image_id, text FROM captions WHERE model = 'florence2' AND image_id = ANY(?)",
                           ([int(i) for i in ids[rows]],)).fetchall())
    conn.close()
    has_d = np.array([(part[off[row_img[r]]:off[row_img[r] + 1]] == 2).any() for r in rows])
    has_f = np.array([int(ids[r]) in f2 for r in rows])
    print(f"{len(rows)} held whole rows: florence2 {has_f.mean():.3f}, kept as desc {has_d.mean():.3f}, "
          f"rejected {(has_f & ~has_d).mean():.3f} (of florence2: {(has_f & ~has_d).sum() / max(has_f.sum(), 1):.3f})")
    tm, tok = AutoModel.from_pretrained(REPO).text_model.eval(), AutoTokenizer.from_pretrained(REPO)

    @torch.no_grad()
    def enc(strs):
        out = []
        for i in range(0, len(strs), 64):
            b = tok(strs[i:i + 64], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
            out.append(F.normalize(tm(**b).pooler_output.float(), dim=-1))
        return torch.cat(out).numpy()

    for name, g in (("kept", has_d & has_f), ("rejected", has_f & ~has_d)):
        gr = rows[g]
        if len(gr) < a.n:
            print(f"{name}: only {len(gr)} rows, skipped")
            continue
        gr = np.sort(rng.choice(gr, a.n, replace=False))
        D = enc([" ".join(f2[int(ids[r])].split()) for r in gr])
        P = []
        for r in gr:
            u = row_img[r]
            sg, pt = seg[off[u]:off[u + 1]], part[off[u]:off[u + 1]]
            P.append({k: vecs[sg[pt == k]].astype(np.float32) for k in np.unique(pt)})
        tn = [(p[3] @ nv.T).argmax(1) if 3 in p else np.zeros(0, int) for p in P]
        idf = np.log(len(gr) / np.maximum(np.bincount(np.concatenate(tn), minlength=len(nv)), 1))
        V = np.asarray(sig[gr], np.float32)
        V /= np.linalg.norm(V, axis=1, keepdims=True)

        def score(T):
            T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
            S = V @ T.T
            rt = (S > S.diagonal()[None, :]).sum(0)
            return (rt == 0).mean(), (rt < 5).mean()

        base = np.zeros_like(V)
        for i, p in enumerate(P):  # v3_cap_mix's best: title 1, view .3, idf tags 1, author .5 (desc left out here)
            tg = (idf[tn[i]][:, None] * p[3]).sum(0) / max(idf[tn[i]].sum(), 1e-6) if 3 in p else 0
            base[i] = sum(c * p[k].mean(0) for k, c in {0: 1, 1: .3, 4: .5}.items() if k in p) + tg
        print(f"{name} ({a.n} rows, text -> image among them; chance top1 {1 / a.n:.3f})")
        print(f"  {'caption':>24} {'top1':>6} {'top5':>6}")
        for lab, T in (("no desc", base), ("desc alone", D), *((f"with desc x{w}", base + w * D) for w in (.5, 1, 1.5))):
            t1, t5 = score(T)
            print(f"  {lab:>24} {t1:6.3f} {t5:6.3f}")


if __name__ == "__main__":
    main()
