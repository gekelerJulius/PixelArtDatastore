"""Score a trained image tower on § 14ba's margin, at § 14ba's scale.

`finetune.margin` runs inside the training loop against a 1,200-image
background, which is what fits between two chunks of gradient. The number the
entry is argued on is a 20,000-image background over corpus-wide families, and
a violation rate falls as the background shrinks - fewer draws, fewer chances
for one to beat the family. So the in-loop metric moving is necessary and not
sufficient, and this is the sufficient version: it embeds live under a named
model, so it can be pointed at siglip2 and at the fine-tune and the two numbers
are commensurable.

    .venv/bin/python -m probes.imgmargin siglip2,pixel_img [n_families] [bg]
"""
import sys

import numpy as np

from pad import db as dbmod
from pad.finetune import MARGIN_MOD


def vectors(paths, model, batch=32):
    import torch

    from pad import embed
    V = torch.as_tensor(np.asarray(embed.images(paths, batch, model)),
                        dtype=torch.float32)
    return V / V.norm(dim=1, keepdim=True)


def main(models="siglip2,pixel_img", n=150, bg=20000):
    import torch
    d = dbmod.connect()
    fam = {}
    for v, i, p in d.execute(
            "SELECT variant_id, id, clean_path FROM images WHERE clean_path IS"
            f" NOT NULL AND variant_id IS NOT NULL AND variant_id % {MARGIN_MOD} = 0"):
        fam.setdefault(v, []).append((i, p))
    fam = [m for m in fam.values() if len(m) >= 2]
    fam = [fam[i] for i in np.random.default_rng(1).permutation(len(fam))[:int(n)]]
    own = {i for m in fam for i, _ in m}
    # A slice *spread across* the id space, not its front. `ORDER BY id LIMIT n`
    # takes the oldest n rows, which is one source's early ingest, and a
    # homogeneous background almost never holds a near-neighbour of a random
    # family: it read **2.7% violating on stock siglip2 where § 14ba measured
    # 42%**, and a verification that makes the untrained model look fixed is
    # measuring its own sample. `id % step = 0` is stable as the corpus grows
    # and spans it.
    n_img = d.execute("SELECT max(id) FROM images").fetchone()[0]
    step = max(1, round(n_img / (int(bg) * 1.3)))
    back = [(i, p) for i, p in d.execute(
        "SELECT id, clean_path FROM images WHERE clean_path IS NOT NULL"
        f" AND id % {step} = 0 ORDER BY id") if i not in own][:int(bg)]

    paths, index = [], []
    for m in fam:
        index.append(list(range(len(paths), len(paths) + len(m))))
        paths += [p for _, p in m]
    nb = len(paths)
    paths += [p for _, p in back]
    print(f"{len(fam)} families, {len(paths) - nb} background, {len(paths)} images")

    for name in models.split(","):
        V = vectors(paths, name)
        B = V[nb:]
        bad, margins = 0, []
        for m in index:
            S = V[m] @ V[m].T
            S.fill_diagonal_(-2)
            pos = float(S.max(1).values.min())
            neg = float((V[m] @ B.T).max())
            bad += pos <= neg
            margins.append(pos - neg)
        margins = np.array(margins)
        print(f"  {name:<12} violating {bad / len(index):.1%}"
              f"   margin p10 {np.percentile(margins, 10):+.4f}"
              f"  p50 {np.median(margins):+.4f}")


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["siglip2,pixel_img"]), *sys.argv[2:4])
