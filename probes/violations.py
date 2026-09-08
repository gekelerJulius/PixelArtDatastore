"""Look at the pairs § 14ba is asking a training run to push apart.

The margin says 42% of proved variant families lose to a random negative, and
the case that the negative is a *true* negative rests on phash alone (p50 30 of
64). If these are actually the same drawing, the supervision is false negatives
and both entry 1's image tower and any from-scratch model die here. So: eyes.

    .venv/bin/python -m probes.violations [n] [out.png]
"""
import sys

import numpy as np
from PIL import Image, ImageDraw

from pad import db as dbmod

CELL, BG = 132, (24, 24, 28)


def pairs(d, n, background=20000):
    """(query, negative, positive-cos, negative-cos) for violating families."""
    import torch
    fam = d.execute(
        "SELECT group_concat(id) FROM images WHERE variant_id IS NOT NULL"
        " GROUP BY variant_id HAVING count(*) >= 2 ORDER BY random() LIMIT 400").fetchall()
    ids = sorted({int(i) for c, in fam for i in c.split(",")})
    bg = [r[0] for r in d.execute(
        f"SELECT image_id FROM emb_image ORDER BY random() LIMIT {background}")]

    def load(w):
        rows = d.execute("SELECT image_id, embedding FROM emb_image WHERE image_id IN"
                         f" ({','.join('?' * len(w))})", w).fetchall()
        v = np.frombuffer(b"".join(r[1] for r in rows), np.float32).reshape(len(rows), -1)
        v = torch.from_numpy(v.copy()).float()
        return {r[0]: i for i, r in enumerate(rows)}, v / v.norm(dim=1, keepdim=True)

    at, V = load(ids)
    bt, B = load(bg)
    inv = {v: k for k, v in at.items()}
    out = []
    for c, in fam:
        own = {int(i) for i in c.split(",")}
        m = [at[i] for i in own if i in at]
        if len(m) < 2:
            continue
        S = V[m] @ V[m].T
        S.fill_diagonal_(-2)
        N = V[m] @ B.T
        for j, b in enumerate(bg):
            if b in own:
                N[:, j] = -2
        pos, neg = float(S.max(1).values.min()), float(N.max())
        if pos - neg <= 0:
            out.append((inv[m[int(N.max(1).values.argmax())]],
                        bg[int(N.max(0).values.argmax())], pos, neg))
    return sorted(out, key=lambda r: r[2] - r[3])[:n]


def sheet(d, rows, path):
    """Query and its winning negative side by side, worst margin first."""
    cols = 3
    W = cols * (2 * CELL + 26) + 20
    H = ((len(rows) + cols - 1) // cols) * (CELL + 30) + 20
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    for k, (q, n, pos, neg) in enumerate(rows):
        ox = 20 + (k % cols) * (2 * CELL + 26)
        oy = 20 + (k // cols) * (CELL + 30)
        for j, i in enumerate((q, n)):
            p = d.execute("SELECT clean_path FROM images WHERE id = ?", (i,)).fetchone()[0]
            with Image.open(p) as im:
                im = im.convert("RGBA")
                # nearest, always: a pixel-art thumbnail resampled smoothly is a
                # different question from the one being asked.
                im.thumbnail((CELL - 8, CELL - 8), Image.NEAREST)
                tile = Image.new("RGBA", (CELL - 8, CELL - 8), (48, 48, 54, 255))
                tile.alpha_composite(im, ((CELL - 8 - im.width) // 2,
                                          (CELL - 8 - im.height) // 2))
            img.paste(tile.convert("RGB"), (ox + j * CELL + 4, oy + 4))
        draw.text((ox + 4, oy + CELL + 6),
                  f"{q} vs {n}   pos {pos:.3f}  neg {neg:.3f}", fill=(190, 190, 200))
    img.save(path)
    return path


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    out = sys.argv[2] if len(sys.argv) > 2 else "violations.png"
    db = dbmod.connect()
    r = pairs(db, n)
    print(f"{len(r)} violations, worst margin {r[0][2] - r[0][3]:+.4f}")
    print(sheet(db, r, out))
