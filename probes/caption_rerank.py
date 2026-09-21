"""Can the projected cosine pick the right caption *for one image*? (TODO 83)

`caption_cos_projected.py` answered the across-image question - is a right
caption's cosine higher than a wrong one's, on different images - and it
plateaus at AUC 0.66 once ~256 colour axes are gone. That is the wrong
question for best-of-n, which never compares two images: it compares n
candidates **for the same image** and keeps one. A monotone per-image bias
(dark sprites score low whatever the caption says) destroys the first number
and is entirely harmless to the second.

The candidates already exist and are better than n samples of one model: 285
of the hand-labelled subjects carry 4-9 captions from different captioners, so
this measures cross-model routing, which is what a picker would be used for.

Scored only on images where the choice is real - at least one candidate hits
`subject_hit` and at least one misses - against picking uniformly at random
among that image's candidates, which is the accuracy of the first sample
`caption` takes today. `gt-opus`/`gt-human` are excluded: they *are* the label,
and a picker scored on them measures the label (§ 14u).

    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 PYTHONPATH=$PWD \
        .venv/bin/python probes/caption_rerank.py 800 20000
"""
import os
import sys

import numpy as np

from pad import bench, db as dbmod, embed, suspects

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import colour_axes as ca  # noqa: E402

RANKS = (0, 16, 64, 128, 256, 512)
BASIS = os.environ.get("PAD_SCRATCH", "scratchpad") + "/content_ridge-basis.npy"
SKIP = ("gt-opus", "gt-human", "neighbours")


def pick_by(score, off, hits, name, models=None):
    """Pick-rate of argmax `score` per image, paired against the random-choice base.

    `score` is flat over candidates, so the cosine arms and the text-only ones
    are scored by the same code and their numbers are comparable."""
    pick, base, chosen = [], [], []
    for _, (s, e) in enumerate(off):
        j2 = int(np.argmax(score[s:e]))
        pick.append(hits[s:e][j2])
        base.append(hits[s:e].mean())
        if models is not None:
            chosen.append(models[s + j2])
    pick, base = np.array(pick, float), np.array(base, float)
    d, lo, hi = ca.paired(base, pick)
    print(f"    {name:<22} picks right {pick.mean():.3f}  vs random {base.mean():.3f}"
          f"  ({d:+.3f} [{lo:+.3f},{hi:+.3f}])")
    if models is not None:
        import collections
        print("      picked: " + ", ".join(
            f"{m} {c}" for m, c in collections.Counter(chosen).most_common()))
    return pick


def arm(V, T, off, hits, name, models=None):
    """The cosine picker: score each candidate by cos(text, its own image)."""
    score = np.empty(len(hits), np.float32)
    for j, (s, e) in enumerate(off):
        score[s:e] = T[s:e] @ V[j]
    return pick_by(score, off, hits, name, models)


def agree(texts, off):
    """bench.agreement per candidate against the *other* candidates for its image.

    Content-word overlap, never the label, so it is non-circular (§ 14u) - and
    `bench.FILLER` holds every colour name, so this is the content-only score
    the embedding could not give: a palette disagreement costs nothing here and
    a wrong subject costs everything.
    """
    out = np.zeros(len(texts))
    for s, e in off:  # indexed absolutely: `off` is not cumulative once a model is dropped
        for i in range(s, e):
            out[i] = bench.agreement(texts[i], [texts[j] for j in range(s, e) if j != i])
    return out


def main(n=800, fit_n=20_000):
    d = dbmod.connect()
    ids, _, truth = bench.evalset(d, n, source="opus")[:3]
    want = {i: y for i, y in zip(ids, truth) if bench.subject_words(y)}
    cands = {}
    for iid, model, text in d.execute(
            "SELECT image_id, model, text FROM captions WHERE image_id = ANY(?)",
            (list(want),)):
        if model not in SKIP and text and text.strip():
            cands.setdefault(iid, []).append((model, text))

    vec = suspects.vectors(d, list(cands))
    rows, texts, hits, off, mods = [], [], [], [], []
    for i, cs in cands.items():
        if i not in vec or len(cs) < 2:
            continue
        h = [bench.subject_hit(c, want[i], bench.BUDGET) for _, c in cs]
        if 0 < sum(h) < len(h):  # no choice to make otherwise
            off.append((len(texts), len(texts) + len(cs)))
            rows.append(i)
            texts += [c for _, c in cs]
            mods += [m for m, _ in cs]
            hits += h
    hits = np.array(hits)
    V = np.stack([vec[i] for i in rows]).astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    T = embed.query_text(texts)
    print(f"  {len(rows)} images with a real choice, {len(texts)} candidates"
          f" ({len(texts) / len(rows):.1f} each), {hits.mean():.3f} of them right")

    fit_p, _ = ca.families(d, fit_n)
    Vf, fam = ca.load(d, fit_p)
    B = ca.colour_axes(Vf, fam)
    rng = np.random.default_rng(0)
    Q = np.linalg.qr(rng.standard_normal((V.shape[1], max(RANKS))))[0].T.astype(np.float32)
    print("\n  per-image pick, colour axes removed from the image side")
    for r in RANKS:
        arm(V if r == 0 else ca.drop(V, B[:r]), T, off, hits,
            f"minus {r:3d} colour axes", mods if r == 0 else None)
    print("\n  without `merged` (it is derived from the other candidates)")
    k = [j for j, m in enumerate(mods) if m != "merged"]
    ren, off2, hits2, keep2 = {j: n for n, j in enumerate(k)}, [], hits[k], []
    for j, (s_, e_) in enumerate(off):
        idx = [ren[x] for x in range(s_, e_) if x in ren]
        if idx and 0 < hits2[idx].sum() < len(idx):
            off2.append((idx[0], idx[-1] + 1))
            keep2.append(j)
    if off2:
        arm(V[keep2], T[k], off2, hits2, f"{len(off2)} images, no merged")

    # The embedding could not be split into a colour half and a content half:
    # dropping colour axes and dropping the same rank of leading PCA directions
    # break the picker identically (0.437 both at 256), and keeping only entry
    # 81's content basis leaves nothing (+0.012 [-0.053,+0.072] at 256 axes).
    # So the content-vs-colour weighting the owner asked for cannot be built on
    # `emb_image`. It can be built on the *text*, where the two are separable by
    # vocabulary, and the score for it already exists and costs no model at all.
    print("\n  text only: bench.agreement among an image's own candidates")
    ag, cos_s = agree(texts, off), np.empty(len(hits), np.float32)
    for j, (s_, e_) in enumerate(off):
        cos_s[s_:e_] = T[s_:e_] @ V[j]
    pick_by(ag, off, hits, "agreement", mods)
    # 0.4 < 1 keeps the cosine strictly inside a tie, so this is "agreement,
    # ties broken by the cosine" and not a blend whose weight would need fitting.
    pick_by(ag + 0.4 * cos_s, off, hits, "agreement + cos tiebreak")
    if off2:
        ag2 = agree([texts[j] for j in k], off2)
        pick_by(ag2, off2, hits2, f"agreement, no merged ({len(off2)})")

    print("\n  control: the same ranks, random orthonormal directions")
    for r in RANKS[1:]:
        arm(ca.drop(V, Q[:r]), T, off, hits, f"minus {r:3d} axes")

    # A random 512-of-1152 subspace takes 44% of the energy uniformly, which a
    # cosine ranking does not feel; the colour axes are top-variance directions
    # and take far more. So "colour carries the signal" is only a claim once
    # removing the *same amount of variance* without regard to colour is shown
    # to be harmless. Leading PCA directions of emb_image are that control, and
    # they are as label-free as the colour axes.
    print("\n  control: the same ranks, leading PCA directions of emb_image")
    P = np.linalg.svd(Vf - Vf.mean(0), full_matrices=False)[2][:max(RANKS)].astype(np.float32)
    for r in RANKS[1:]:
        arm(ca.drop(V, P[:r]), T, off, hits, f"minus {r:3d} PCA axes")

    # The PCA control above came back indistinguishable from the colour arm at
    # every rank (0.434 vs 0.434 at 256), so removing colour is not what breaks
    # the picker - removing top-variance energy is, and colour axes are simply
    # top-variance. That kills "colour carries the signal" and reopens the
    # question the owner asked: score the *content* and let a palette
    # disagreement cost less than a wrong subject. Entry 81's ridge basis is
    # content that is not colour by construction (0.095 of its energy in the
    # 64 colour axes, principal angles median 53.6 deg), so the arm to run is
    # keeping only its span on both sides, not dropping axes from the whole
    # vector. Both towers share the space, so the text side projects the same.
    try:
        C = np.load(BASIS).astype(np.float32)
    except OSError:
        print(f"\n  no content basis at {BASIS}; run probes/content_ridge.py first")
        return
    print("\n  content only: entry 81's ridge basis kept on both sides")
    for r in (16, 64, 128, 256):
        if r <= len(C):
            arm(ca.keep(V, C[:r]), ca.keep(T, C[:r]), off, hits, f"content {r:3d} axes")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 800,
         int(sys.argv[2]) if len(sys.argv) > 2 else 20_000)
