"""Fit the content subspace positively, from captions, instead of by subtraction (TODO 81).

Today "content" is a complement: `emb_image` minus the colour axes (§ 14ed)
minus the medium head's span (§ 14ec). § 14ee is the first measurement that
shows what that costs - projecting colour out moved neighbour material
+0.005 [-0.027,+0.037] on a 0.464 base, flat, where the identical projection is
worth +0.2796 on recolour retrieval. A complement is not a definition.

The positive version needs no annotation. `captions.model='merged'` already
says what each image is *of*; strip the enumerable medium/style vocabulary from
it (STOP below, which is medium.py's own prompt vocabulary plus the phrases
`attrs` writes), encode the remainder with the SigLIP2 text tower that `align`
already runs, and fit a closed-form ridge map W: emb_image -> that text vector.
The row space of W is then the part of the image vector that predicts what the
image is of - named positively, fitted, not subtracted.

Three things come out, in order of what they can kill:

  1. **Does W generalise at all?** Held-out cos(Wx, y) against two controls -
     the identity map (the stored vector already lives in the text space) and
     W fitted on shuffled targets. A ridge that does not beat shuffle is a
     memorised one and everything below is void.
  2. **Does it agree with subtraction?** Principal angles between W's row space
     and the complement of colour+medium. Agreement licenses the cheap version
     corpus-wide; disagreement names what subtraction was throwing away.
  3. The basis is written to scratchpad as `content_basis.npy`, which is what
     the eval arms (KnownWorld cat@1, probes/content_neighbours.py) project on.

Fit and eval are split on `md5(id)`, so no image scores a map it trained.

    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 PYTHONPATH=$PWD \
        .venv/bin/python probes/content_ridge.py 40000
"""
import json
import os
import re
import sys

import numpy as np

from pad import db as dbmod, embed, medium, suspects

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import colour_axes as ca  # noqa: E402
import medium_axes as ma  # noqa: E402

CACHE = os.environ.get("PAD_SCRATCH", "scratchpad") + "/content_ridge"
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
RANKS = (16, 64, 128, 256)

# The medium/style vocabulary, and only that: a word that names *what the
# picture is of* has to survive or the target is the thing being predicted from.
# Colour words are deliberately left in - colour is a separate named axis set
# (§ 14ed) and stripping it here would confound the two questions.
STOP = [
    r"pixel(?:ated|[- ]art)?", r"\d+[- ]bit", r"sprite(?: sheet)?", r"tile ?set",
    r"low[- ]res(?:olution)?", r"high[- ]res(?:olution)?", r"retro", r"8bit",
    r"digital painting", r"oil painting", r"watercolou?r", r"concept art",
    r"vector illustration", r"flat illustration", r"3d render(?:ing)?", r"voxel",
    r"low[- ]poly", r"screenshot", r"render(?:ed|ing)?", r"dither(?:ed|ing)?",
    r"anti[- ]alias(?:ed|ing)?", r"isometric", r"mock ?up", r"upscaled",
    r"illustration", r"artwork", r"drawing", r"depiction", r"image", r"picture",
    r"video ?game", r"game", r"icon", r"emoji", r"logo", r"photo(?:graph)?",
    r"cartoon", r"anime", r"sketch", r"doodle", r"ink", r"style", r"styled",
]
RX = re.compile(r"\b(?:" + "|".join(STOP) + r")\b", re.I)
LEAD = re.compile(r"^\W*(?:a|an|the|of|in|with)\b[\s,]*", re.I)


def strip(text):
    """The caption with its medium words removed, tidied enough to encode."""
    t = RX.sub(" ", text)
    t = re.sub(r"\s{2,}", " ", t)
    t = re.sub(r"\s+([,.])", r"\1", t)
    t = re.sub(r"[,\s]*([,.])", r"\1", t).strip()
    while True:  # the stripped head usually leaves "A  of a knight..."
        t2 = LEAD.sub("", t)
        if t2 == t:
            return t
        t = t2


def rows(d, n):
    """(ids, stripped captions), in a fixed shuffled order, longest-lived first."""
    out = d.execute(
        "SELECT c.image_id, c.text FROM captions c JOIN images i ON i.id = c.image_id"
        " WHERE c.model='merged' AND i.state='live' AND i.clean_path IS NOT NULL"
        " ORDER BY md5(c.image_id::text) LIMIT ?", (n,)).fetchall()
    ids, txt = [], []
    for r in out:
        s = strip(r[1])
        if len(s.split()) >= 3:  # nothing left to predict otherwise
            ids.append(r[0])
            txt.append(s)
    return ids, txt


def encode(ids, txt):
    """Text vectors, cached - 5 minutes of CPU text tower per run otherwise."""
    key = f"{CACHE}-{len(ids)}.npz"
    if os.path.exists(key):
        z = np.load(key, allow_pickle=True)
        if list(z["ids"]) == list(ids):
            return z["y"]
    y = embed.query_text(txt)
    os.makedirs(os.path.dirname(key), exist_ok=True)
    np.savez(key, ids=np.array(ids), y=y)
    return y


def ridge(X, Y, lam):
    """Closed form; X is 1152-d so this is a 1152x1152 solve, not a training run."""
    G = X.T @ X
    G[np.diag_indices_from(G)] += lam * np.trace(G) / len(G)
    return np.linalg.solve(G, X.T @ Y).T


def cos(A, B):
    A = A / np.linalg.norm(A, axis=1, keepdims=True)
    B = B / np.linalg.norm(B, axis=1, keepdims=True)
    return np.einsum("ij,ij->i", A, B)


def main(n=40_000, fit_n=20_000):
    d = dbmod.connect()
    ids, txt = rows(d, n)
    vec = suspects.vectors(d, ids)
    keep = [j for j, i in enumerate(ids) if i in vec]
    ids, txt = [ids[j] for j in keep], [txt[j] for j in keep]
    print(f"  {len(ids):,} merged captions with a stored vector")
    print("  example: " + txt[0][:140])
    X = np.stack([vec[i] for i in ids]).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Y = encode(ids, txt).astype(np.float32)

    h = len(ids) // 2  # the SELECT was already md5-ordered
    Xf, Yf, Xe, Ye = X[:h], Y[:h], X[h:], Y[h:]
    print(f"\n  held-out cos(prediction, caption vector) on {len(Xe):,} images")
    print(f"    stored vector as-is   {cos(Xe, Ye).mean():.4f}")
    best = (None, -1)
    for lam in LAMBDAS:
        W = ridge(Xf, Yf, lam)
        c = cos(Xe @ W.T, Ye).mean()
        print(f"    ridge lambda={lam:<6g}     {c:.4f}")
        if c > best[1]:
            best = (W, c, lam)
    rng = np.random.default_rng(0)
    Ws = ridge(Xf, Yf[rng.permutation(len(Yf))], best[2])
    print(f"    shuffled targets      {cos(Xe @ Ws.T, Ye).mean():.4f}   (the floor)")

    W = best[0]
    u, s, Vt = np.linalg.svd(W, full_matrices=False)
    print(f"\n  W's row space (lambda={best[2]}): top-64 hold "
          f"{(s[:64]**2).sum() / (s**2).sum():.3f} of its energy")

    # 2. does it agree with subtraction? Principal angles between the fitted
    # content directions and what colour+medium leave behind.
    fit_p, _ = ca.families(d, fit_n)
    Vf_, ff = ca.load(d, fit_p)
    B = ca.colour_axes(Vf_, ff)
    _, M = ma.axes(json.loads((medium.MODELS / "v2.json").read_text()))
    for r in RANKS:
        R = Vt[:r]
        e_col = ((R @ B[:64].T) ** 2).sum()
        e_med = ((R @ M.T) ** 2).sum()
        ang = np.degrees(np.arccos(np.clip(
            np.linalg.svd(R @ np.vstack([B[:64], M]).T, compute_uv=False), 0, 1)))
        print(f"    top-{r:3d} content axes: {e_col / r:.3f} of their energy in the 64"
              f" colour axes, {e_med / r:.3f} in medium;"
              f" principal angles min {ang.min():.1f} deg, median {np.median(ang):.1f}")

    np.save(f"{CACHE}-basis.npy", Vt[:max(RANKS)])
    print(f"\n  wrote {CACHE}-basis.npy ({max(RANKS)} x {Vt.shape[1]})")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40_000)
