"""How far is `emb_image` from the isotropic Gaussian LeJEPA optimises toward?

SIGReg's whole claim is that an isotropic embedding distribution minimises
downstream risk, and that the heuristics in every other SSL recipe exist only to
approximate it. That makes the question cheap to ask *before* any training: if
our stored vectors are already near-isotropic, the mechanism has nothing here to
fix; if they sit in a narrow cone, the cone is measurable and so is its cost.

Stored vectors only - no card, no forward pass.

    .venv/bin/python -m probes.aniso [emb_image|emb_naflex] [n]
"""
import sys

import numpy as np

from pad import db as dbmod


def main(table="emb_image", n=40000):
    d = dbmod.connect()
    rows = d.execute(f"SELECT embedding FROM {table} ORDER BY random() LIMIT {int(n)}").fetchall()
    V = np.frombuffer(b"".join(r[0] for r in rows), np.float32).reshape(len(rows), -1)
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    N, D = V.shape
    print(f"{table}: {N} vectors, {D} dims")

    # The cone. Isotropic unit vectors in D dims have mean pairwise cosine 0 and
    # a mean-vector norm of 1/sqrt(N); anything else is a shared direction.
    mu = V.mean(0)
    print(f"  ||mean vector||    {np.linalg.norm(mu):.4f}   (isotropic: {1 / np.sqrt(N):.4f})")
    idx = np.random.default_rng(0).integers(0, N, (20000, 2))
    cos = (V[idx[:, 0]] * V[idx[:, 1]]).sum(1)
    print(f"  pairwise cosine    p50 {np.median(cos):+.4f}  p99 {np.percentile(cos, 99):+.4f}"
          f"   (isotropic: 0 +- {1 / np.sqrt(D):.4f})")

    # The spectrum. Effective rank is exp(entropy of the normalised eigenvalues)
    # - the number of directions the data actually uses. Isotropic is D.
    ev = np.linalg.eigvalsh(np.cov(V.T, bias=True))[::-1].clip(1e-12)
    p = ev / ev.sum()
    print(f"  effective rank     {np.exp(-(p * np.log(p)).sum()):.1f} of {D}"
          f"   participation {1 / (p ** 2).sum():.1f}")
    print(f"  top eigenvalue     {p[0]:.1%} of variance;"
          f" top 10 {p[:10].sum():.1%}; top 50 {p[:50].sum():.1%}")
    print(f"  dims for 90%       {int(np.searchsorted(np.cumsum(p), 0.90) + 1)}")

    # Centring is the free half of the fix, and it is worth knowing how much of
    # the crowding is just the shared direction before anyone trains anything.
    C = V - mu
    C = C / np.linalg.norm(C, axis=1, keepdims=True)
    cc = (C[idx[:, 0]] * C[idx[:, 1]]).sum(1)
    print(f"  centred cosine     p50 {np.median(cc):+.4f}  p99 {np.percentile(cc, 99):+.4f}")


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["emb_image"]), *(int(a) for a in sys.argv[2:3]))
