"""Is there anything left for a contrastive image-tower fine-tune to learn?

The positives an image tower would train on are `variants` families (proved
copy/recolour, no human labels needed). A contrastive loss is zero wherever the
positive already outranks every negative, so the entry's kill-gate is the
*margin*: within-family cosine against the best cosine to an image outside the
family. Reads stored vectors only - no card, no forward pass.

    .venv/bin/python -m probes.emb_margin [emb_image|emb_pixel] [n_families]
"""
import sys

import numpy as np

from pad import db as dbmod

BG = 20000   # background sample the "hardest negative" is taken over


def main(table="emb_image", n=400, centre=False):
    import torch
    d = dbmod.connect()
    fam = d.execute(
        "SELECT variant_id, group_concat(id) FROM images WHERE variant_id IS NOT NULL"
        " GROUP BY variant_id HAVING count(*) >= 2 ORDER BY random() LIMIT ?", (n,)).fetchall()
    ids = sorted({int(i) for _, c in fam for i in c.split(",")})
    bg = [r[0] for r in d.execute(
        f"SELECT image_id FROM {table} ORDER BY random() LIMIT {BG}")]

    def load(want):
        rows = d.execute(
            f"SELECT image_id, embedding FROM {table} WHERE image_id IN"
            f" ({','.join('?' * len(want))})", want).fetchall()
        v = np.frombuffer(b"".join(r[1] for r in rows), np.float32).reshape(len(rows), -1)
        v = torch.from_numpy(v.copy()).float()
        return {r[0]: i for i, r in enumerate(rows)}, v / v.norm(dim=1, keepdim=True)

    at, V = load(ids)
    bt, B = load(bg)
    # The corpus mean is a single shared direction of norm 0.8264 (probes/aniso)
    # and subtracting it is free. Whether it also fixes the ranking below is the
    # question - an offset that big can hide the geometry or be irrelevant to it.
    if centre:
        mu = B.mean(0, keepdim=True)
        V, B = V - mu, B - mu
        V = V / V.norm(dim=1, keepdim=True)
        B = B / B.norm(dim=1, keepdim=True)
        print("  (centred on the background mean)")
    print(f"{table}: {len(at)} images in {len(fam)} families, {len(bt)} background")

    pos, neg, fams, worst, side, ink = [], [], [], [], [], []
    for _, c in fam:
        m = [at[int(i)] for i in c.split(",") if int(i) in at]
        if len(m) < 2:
            continue
        S = V[m] @ V[m].T
        S.fill_diagonal_(-2)
        pos.append(float(S.max(1).values.min()))       # the family's weakest link
        # hardest negative: best background cosine, minus any background image
        # that is itself in this family (families are small; the overlap is rare)
        own = {int(i) for i in c.split(",")}
        N = V[m] @ B.T
        for j, b in enumerate(bg):
            if b in own:
                N[:, j] = -2
        neg.append(float(N.max()))
        fams.append(len(m))
        worst.append((m[int(N.max(1).values.argmax())], bg[int(N.max(0).values.argmax())]))
        side.append(min(d.execute(
            "SELECT min(width * height) FROM images WHERE id IN"
            f" ({','.join(str(int(i)) for i in own)})").fetchone()[0], 10 ** 9))
        ink.append(d.execute(
            "SELECT max(1.0 - alpha_ratio) FROM images WHERE id IN"
            f" ({','.join(str(int(i)) for i in own)})").fetchone()[0])

    # How crowded is the neighbourhood? A hardest-negative at 0.99 means one of
    # two things and they call for opposite conclusions: a genuine near-duplicate
    # `variants` did not prove (a false negative, and training on it teaches the
    # wrong thing), or a space so compressed that everything is 0.99 from
    # everything. The count above 0.95 and the background median tell them apart.
    S = V[[at[i] for i in ids[:500]]] @ B.T
    print(f"  background    p50 {float(S.median()):.4f}"
          f"  p99 {float(S.flatten().quantile(0.99)):.4f}"
          f"  #>0.95 per query p50 {float((S > 0.95).sum(1).float().median()):.0f}")

    pos, neg = np.array(pos), np.array(neg)
    print(f"  family size   p50 {np.median(fams):.0f}  max {max(fams)}")
    print(f"  positive cos  p10 {np.percentile(pos, 10):.4f}  p50 {np.median(pos):.4f}")
    print(f"  hardest neg   p50 {np.median(neg):.4f}  p90 {np.percentile(neg, 90):.4f}")
    m = pos - neg
    print(f"  margin        p10 {np.percentile(m, 10):+.4f}  p50 {np.median(m):+.4f}")
    print(f"  violated (margin <= 0): {(m <= 0).sum()} of {len(m)}"
          f"   below 0.05: {(m <= 0.05).sum()}")

    # ...and is the winning "negative" a negative? phash over the violations. A
    # small Hamming distance means `variants` simply did not prove that pair -
    # it proves `copy` and `recolour` exactly and nothing else - so the loss
    # would be pushing apart two crops of one drawing.
    inv = {v: k for k, v in at.items()}
    dist = []
    for (qi, nid), mm in zip(worst, m):
        if mm > 0:
            continue
        a = d.execute("SELECT phash FROM images WHERE id = ?", (inv[qi],)).fetchone()
        b = d.execute("SELECT phash FROM images WHERE id = ?", (nid,)).fetchone()
        if a and b and a[0] is not None and b[0] is not None:
            dist.append(bin(a[0] ^ b[0]).count("1"))
    dist = np.array(dist)
    print(f"  violations' phash distance: p50 {np.median(dist):.0f}"
          f"  <=8: {(dist <= 8).sum()} of {len(dist)}"
          f"  <=16: {(dist <= 16).sum()}")
    # Split by size before quoting any of this. The corpus is half sprite-sheet
    # tiles and SigLIP2 sees a 64x64 six-colour sprite upscaled to 384: the
    # violations are not spread over the corpus, they are that population.
    area = np.array(side)
    for lab, k in (("<= 64x64", area <= 64 * 64), ("64k..256px", (area > 64 * 64) & (area <= 256 * 256)),
                   ("> 256x256", area > 256 * 256)):
        if k.sum():
            print(f"  {lab:<12} n {k.sum():4d}  margin p50 {np.median(m[k]):+.4f}"
                  f"  violated {(m[k] <= 0).sum():4d} ({(m[k] <= 0).mean():.0%})")

    # ...and split by *ink*, not by pixel dimensions. A 64x64 tile that is 95%
    # transparent and a 64x64 dense sprite are different populations, and the
    # area split cannot see the difference: it read 42/40/42% and said the
    # sprite tiles were not the cause. The contact sheet said otherwise
    # (probes/violations.py) - the queries are near-empty sheet cells.
    ig = np.array([0.0 if i is None else i for i in ink])
    for lab, k in (("ink <= 5%", ig <= 0.05), ("5-20%", (ig > 0.05) & (ig <= 0.20)),
                   ("20-50%", (ig > 0.20) & (ig <= 0.50)), ("ink > 50%", ig > 0.50)):
        if k.sum():
            print(f"  {lab:<12} n {k.sum():4d}  margin p50 {np.median(m[k]):+.4f}"
                  f"  violated {(m[k] <= 0).sum():4d} ({(m[k] <= 0).mean():.0%})")

    from collections import Counter
    c = Counter(n for (_, n), mm in zip(worst, m) if mm <= 0)
    print(f"  and they are hubs: {len(c)} distinct negatives for {sum(c.values())}"
          f" violations, top {c.most_common(5)}")
    for nid, k in c.most_common(3):
        r = d.execute("SELECT width, height, n_colors, path FROM images WHERE id=?",
                      (nid,)).fetchone()
        print(f"    {nid} x{k}  {r[0]}x{r[1]} {r[2]}c  {r[3].split('/')[-1]}")


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["emb_image"]), *(int(a) for a in sys.argv[2:3]),
         centre="--centre" in sys.argv)
