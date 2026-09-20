"""Is "what medium this is" a small subspace of `emb_image`, and does content survive removing it?

`medium.py`'s kind head is linear in the stored vector all the way through -
the prompt-cosine block is `V @ text.T` and the scaler is affine - so the whole
head collapses to one 1152-d direction per kind:

    W_k = text.T @ (coef_k[:P] / scale[:P]) + coef_k[P:] / scale[P:]

Centred over the kinds (softmax is shift-invariant) that is a rank<=6 subspace,
and it is the only *named* axis set we have in this space. Two questions, both
answerable from vectors already stored:

  1. Is it really the medium information? Project it out and the head must stop
     working. If it does not, the head was reading something else.
  2. Is medium entangled with content? Re-run the `--set variants` retrieval on
     the projected vectors. Families are recolours and frames of one sprite, so
     the class is content and medium is constant inside a family - a drop means
     the content signal *lives in* the medium axes, a hold means they separate.

Paired bootstrap over items, because the two encoders see the same sprites.

    taskset -c 8-19 env PAD_DEVICE=cpu PYTHONPATH=$PWD .venv/bin/python \
        probes/medium_axes.py 20000
"""
import json
import sys

import numpy as np

from pad import bench, db as dbmod, medium, suspects


def axes(m):
    """(W, B) - the per-kind directions and an orthonormal basis for their span."""
    T = np.array(m["text"], dtype=np.float32)
    coef = np.array(m["coef"], dtype=np.float32)
    scale = np.array(m["scale"], dtype=np.float32)
    P = len(m["prompts"])
    W = coef[:, :P] / scale[:P] @ T + coef[:, P:] / scale[P:]
    Wc = W - W.mean(0)
    U, s, Vt = np.linalg.svd(Wc, full_matrices=False)
    print("  singular values of the centred kind directions: "
          + " ".join(f"{x:.3f}" for x in s))
    return W, Vt[s > 1e-6 * s[0]]


def drop(V, B, r):
    out = V - (V @ B[:r].T) @ B[:r]
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def paired(a, b, n=2000, seed=0):
    """95% interval on mean(b - a) over items."""
    rng = np.random.default_rng(seed)
    d = b - a
    boot = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def main(n=20_000):
    d = dbmod.connect()
    m = json.loads((medium.MODELS / "v2.json").read_text())
    W, B = axes(m)
    print(f"  medium subspace: rank {len(B)} of {W.shape[1]}")

    # 1. the head must die when its own subspace is removed
    lab = {i: k for i, k in d.execute(
        "SELECT id, human_medium FROM images WHERE human_medium IS NOT NULL"
        " AND human_medium NOT IN ('unclear', 'pixel art')")}
    vec = suspects.vectors(d, list(lab))
    ids = [i for i in lab if i in vec and lab[i] in m["kinds"]]
    H = np.stack([vec[i] for i in ids]).astype(np.float32)
    H /= np.linalg.norm(H, axis=1, keepdims=True)
    y = np.array([m["kinds"].index(lab[i]) for i in ids])
    b = np.array(m["b"], dtype=np.float32)
    const = b - (np.array(m["coef"], np.float32)
                 * (np.array(m["mean"], np.float32) / np.array(m["scale"], np.float32))).sum(1)
    acc = lambda X: float(((X @ W.T + const).argmax(1) == y).mean())
    print(f"\n  kind head on {len(ids)} human_medium labels (7 kinds, chance 0.143)")
    print(f"    stored vectors      {acc(H):.3f}")
    for r in range(1, len(B) + 1):
        print(f"    minus {r} axes        {acc(drop(H, B, r)):.3f}")

    # 2. does content retrieval survive
    eids, _, _, fam, _ = bench.evalset(d, n, source="variants")
    vec = suspects.vectors(d, eids)
    keep = [j for j, i in enumerate(eids) if i in vec]
    V = np.stack([vec[eids[j]] for j in keep]).astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    fam = fam[keep]
    # a family truncated by a missing vector leaves a singleton that cannot be won
    _, inv, cnt = np.unique(fam, return_inverse=True, return_counts=True)
    ok = cnt[inv] >= 2
    V, fam = V[ok], fam[ok]
    print(f"\n  variants retrieval: {len(V):,} images, {len(set(fam)):,} families")
    energy = ((V @ B.T) ** 2).sum(1).mean()
    print(f"  the medium subspace holds {energy:.4f} of a unit vector's energy")
    top1, ap = bench.retrieval_hits(V, fam)
    print(f"    stored vectors      cat@1 {top1.mean():.4f}   mAP {ap.mean():.4f}")
    for r in range(1, len(B) + 1):
        t2, a2 = bench.retrieval_hits(drop(V, B, r), fam)
        dt, lo, hi = paired(top1, t2)
        da, alo, ahi = paired(ap, a2)
        print(f"    minus {r} axes        cat@1 {t2.mean():.4f} ({dt:+.4f} [{lo:+.4f},{hi:+.4f}])"
              f"   mAP {a2.mean():.4f} ({da:+.4f} [{alo:+.4f},{ahi:+.4f}])")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20_000)
