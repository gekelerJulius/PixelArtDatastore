"""Does the caption-vs-image cosine rank a right caption above a wrong one once
the named axes are projected out of the image side? (TODO 83)

`caption_cos_gate.py` answered the unprojected version and got **AUC 0.378 -
below chance** - so best-of-n reranking is dead as it stands. The hypothesis
this probe tests: the 64 colour axes carry 0.526 of a unit vector's energy
(§ 14ed) and a caption never names the palette, so that half of the dot product
is noise against the text tower; a medium word matches every image about
equally, so § 14ec's subspace is noise too. § 14ee only asked the image-image
question, and it came back flat there - which says nothing about image-*text*.

Same pairs, same `subject_hit` labels, matched ranks against a random
orthonormal control, so "removing directions helps" cannot pass for "removing
*colour* helps". Only the image side is projected: the text vector's components
in a removed direction then multiply zero, which is the whole point.

Kill-gate: above ~0.7 and best-of-n is free quality on the serving path; still
below chance at every rank and the reranking idea is ruled out.

    taskset -c 8-19 env PAD_DEVICE=cpu PYTHONPATH=$PWD .venv/bin/python \
        probes/caption_cos_projected.py 800 20000
"""
import json
import sys

import numpy as np
from scipy.stats import mannwhitneyu

from pad import bench, db as dbmod, embed, medium, suspects

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import colour_axes as ca  # noqa: E402  - the fitted colour subspace, verbatim
import medium_axes as ma  # noqa: E402

RANKS = (16, 64, 128, 192, 256, 384, 512)


def auc(cos, hit):
    """AUC plus a bootstrap interval over items - a bare AUC on ~300 pairs has
    an interval wide enough to contain both 'dead' and 'ship it'."""
    a, b = cos[hit == 1], cos[hit == 0]
    u = mannwhitneyu(a, b).statistic / (len(a) * len(b))
    rng = np.random.default_rng(0)
    boot = [mannwhitneyu(a[rng.integers(0, len(a), len(a))],
                         b[rng.integers(0, len(b), len(b))]).statistic / (len(a) * len(b))
            for _ in range(1000)]
    return u, np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def main(n=800, fit_n=20_000):
    d = dbmod.connect()

    # the pairs: the same hand-labelled subjects `subj@12` is scored on
    ids, _, truth, _, _ = bench.evalset(d, n, source="opus")
    caps = dict(d.execute(
        "SELECT image_id, COALESCE(max(text) FILTER (WHERE model='merged'),"
        " string_agg(text, ' ')) FROM captions WHERE image_id = ANY(?)"
        " GROUP BY image_id", (list(ids),)).fetchall())
    vec = suspects.vectors(d, [i for i in ids if caps.get(i)])
    keep = [(i, y) for i, y in zip(ids, truth)
            if caps.get(i) and i in vec and bench.subject_words(y)]
    text = [caps[i] for i, _ in keep]
    V = np.stack([vec[i] for i, _ in keep]).astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    T = embed.query_text(text)
    hit = np.array([bench.subject_hit(c, y, bench.BUDGET) for c, (_, y) in zip(text, keep)])
    print(f"  {len(keep)} captioned subjects, {int(hit.sum())} right / "
          f"{int((hit == 0).sum())} wrong")

    u, lo, hi = auc(np.einsum("ij,ij->i", V, T), hit)
    print(f"\n  stored vectors          AUC {u:.3f} [{lo:.3f},{hi:.3f}]")

    # colour: fitted on recolour families, which never touch this eval set
    fit_p, _ = ca.families(d, fit_n)
    Vf, ff = ca.load(d, fit_p)
    print(f"\n  colour axes fitted on {len(Vf):,} images / {len(set(ff)):,} families")
    B = ca.colour_axes(Vf, ff)
    for r in RANKS:
        u, lo, hi = auc(np.einsum("ij,ij->i", ca.drop(V, B[:r]), T), hit)
        print(f"    minus {r:2d} colour axes  AUC {u:.3f} [{lo:.3f},{hi:.3f}]")

    # control: half the energy leaves with 64 axes either way
    rng = np.random.default_rng(0)
    Q = np.linalg.qr(rng.standard_normal((V.shape[1], max(RANKS))))[0].T.astype(np.float32)
    print("\n  control: the same ranks, random orthonormal directions")
    for r in RANKS:
        u, lo, hi = auc(np.einsum("ij,ij->i", ca.drop(V, Q[:r]), T), hit)
        print(f"    minus {r:2d} axes         AUC {u:.3f} [{lo:.3f},{hi:.3f}]")

    # medium, and both together
    m = json.loads((medium.MODELS / "v2.json").read_text())
    _, M = ma.axes(m)
    u, lo, hi = auc(np.einsum("ij,ij->i", ca.drop(V, M), T), hit)
    print(f"\n  minus the medium subspace (rank {len(M)})  AUC {u:.3f} [{lo:.3f},{hi:.3f}]")
    for r in (16, 64):
        BM = np.linalg.qr(np.vstack([B[:r], M]).T)[0].T.astype(np.float32)
        u, lo, hi = auc(np.einsum("ij,ij->i", ca.drop(V, BM), T), hit)
        print(f"  minus medium + {r:2d} colour (rank {len(BM)})   AUC {u:.3f} [{lo:.3f},{hi:.3f}]")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 800,
         int(sys.argv[2]) if len(sys.argv) > 2 else 20_000)
