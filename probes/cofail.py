"""Entry 102: do the captioners and SigLIP2 get the same chips wrong?

Every agreement signal here (`align.cos`, the neighbour vote, entry 5's
ensemble, entry 101's agreement weights) treats the captioners and the image
vector as independent witnesses. This reads that assumption off entry 101's
chip deck, the one human truth per (image, noun).

Per judged chip, each witness is right or wrong about presence:

* **VLM** - a captioner names the noun (`merged`, and florence2 / qwen3-vl
  each on the images they captioned).
* **SigLIP2** - two readings of the stored vector, because neither is clean:
  `head` is content_heads' `plain` arm. It is the
  strong one (pair AUC ~0.80) but it was *fit to `merged`'s nouns*, so part of
  any shared error is the head copying its label. `zeroshot` is the cosine to
  "pixel art of a <noun>", which never saw a caption. It is independent by
  construction and weak (pair AUC ~0.6), and a weak probe's errors are mostly
  its own noise, so its OR is pulled to 1 whatever the truth: `ceiling` is
  zeroshot against the head on the *same* vector, the most shared error it
  can show.

Both are cut where their yes-rate equals the deck's present rate (one number
each, fit on the deck). The head's own cut, logit 0, says present on 13% of a
deck that is 50% present, so nearly all its errors were misses of the nouns
`merged` also missed, and the decoys then score S wrong == V wrong exactly:
OR 17.0 pooled, an artefact of the cut and not of the vector.

The number is the odds ratio of the 2x2 (VLM wrong, SigLIP2 wrong) over chips,
with a 95% bootstrap over images (chips on one image share its difficulty).
OR = 1 is independence. Split by chip source (a decoy nobody named is a chip
the VLM can only get wrong by missing it), native size and scrape source, so
a pooled number is not a mix of strata (method lesson one).

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/cofail.py
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from pad import db as dbmod

sys.path.insert(0, str(Path(__file__).parent))
from content_chips import heads, judged, load_vocab  # noqa: E402

BOOTS = 2000
SIZE = ((0, 32, "<=32"), (33, 64, "33-64"), (65, 128, "65-128"), (129, 1 << 30, ">128"))


def table(v, s, w):
    """Weighted 2x2 counts [both, vlm only, siglip only, neither]."""
    return np.array([(w * (v & s)).sum(), (w * (v & ~s)).sum(),
                     (w * (~v & s)).sum(), (w * (~v & ~s)).sum()])


def odds(t):
    # Haldane's +0.5: a stratum with an empty cell still gets a finite ratio
    a, b, c, d = t + 0.5
    return a * d / (b * c)


def read(img, v, s, imgs, label):
    """Print OR, P(S wrong | V wrong) and P(S wrong), bootstrapped over images."""
    if not v.any() or len(imgs) < 10:
        return
    idx = {i: k for k, i in enumerate(imgs)}
    col = np.array([idx[i] for i in img])
    rng = np.random.default_rng(0)

    def point(w):
        t = table(v, s, w)
        return odds(t), t[0] / max(t[0] + t[1], 1e-9), (t[0] + t[2]) / max(t.sum(), 1e-9)

    p = point(np.ones(len(v)))
    bs = np.array([point(np.bincount(rng.integers(0, len(imgs), len(imgs)),
                                     minlength=len(imgs))[col]) for _ in range(BOOTS)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    n = len(v)
    print(f"  {label:26s} chips {n:5d} imgs {len(imgs):4d}  V wrong {v.mean():.3f}"
          f"  S wrong {p[2]:.3f}  S|V {p[1]:.3f} [{lo[1]:.3f}, {hi[1]:.3f}]"
          f"  OR {p[0]:5.2f} [{lo[0]:.2f}, {hi[0]:.2f}]")


def main():
    db = dbmod.connect()
    top, wide = load_vocab(), load_vocab(wide=True)
    known = {k: set(wide[:k]) for k in (len(top), len(wide))}
    rows = [r for r in judged(db) if r[1] in known[r[3].get("vocab", len(top))]]
    heads(db, rows)
    rows = [r for r in rows if "heads" in r[3]]
    col = {w: j for j, w in enumerate(load_vocab(wide=True))}
    meta = {i: (s, max(w or 0, h or 0)) for i, s, w, h in db.execute(
        "SELECT id, source, native_w, native_h FROM images WHERE id = ANY(?)",
        (list({r[0] for r in rows}),))}
    img = np.array([r[0] for r in rows])
    y = np.array([r[2] for r in rows])
    cut = lambda a: (z := np.array([r[3]["heads"][a][col[r[1]]] for r in rows])) > np.quantile(z, 1 - y.mean())
    head, zs = cut("plain"), cut("zeroshot")
    decoy = np.array([r[3]["tags"].get(r[1]) == ["decoy"] for r in rows])
    size = np.array([meta[i][1] for i in img])
    src = np.array([(meta[i][0] or "?").split(":")[0] for i in img])
    print(f"{len(rows)} chips on {len(set(img))} images, {y.mean():.3f} present;"
          f" head says present {head.mean():.3f}, zeroshot {zs.mean():.3f}")
    print("ceiling: zeroshot wrong given head wrong, same vector")
    read(img, head != y, zs != y, sorted(set(img)), "all")
    for name in ("merged", "florence2", "qwen3-vl"):
        has = np.array([name in r[3]["cap"] for r in rows])
        said = np.array([r[1] in r[3]["cap"].get(name, ()) for r in rows])
        vw = said != y
        for sname, s in (("head", head), ("zeroshot", zs)):
            sw = s != y
            print(f"{name} x {sname}")
            m = has
            read(img[m], vw[m], sw[m], sorted(set(img[m])), "all")
            for lab, k in (("named chips", ~decoy), ("decoys", decoy)):
                read(img[m & k], vw[m & k], sw[m & k], sorted(set(img[m & k])), lab)
            if name != "merged":
                continue
            for lo, hi, lab in SIZE:
                k = m & (size >= lo) & (size <= hi)
                read(img[k], vw[k], sw[k], sorted(set(img[k])), f"native {lab}")
            for s_, n in Counter(src[m]).most_common(4):
                k = m & (src == s_)
                read(img[k], vw[k], sw[k], sorted(set(img[k])), f"source {s_}")


if __name__ == "__main__":
    main()
