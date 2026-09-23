"""Entry 37's kill-gate: what `emb_pixel_img` does to every cut read off `emb_image`.

`pixel_img` moved the vision tower only (`finetune --image`, LoRA on
`vision_model`), so a cutover moves every image-image cosine *and* every
image-text one - `align` reads `emb_pixel`'s text tower against the stored image
vectors. Each cut is re-read here by the method that set it, on both towers, so
the siglip2 column is the check that the method reproduces the shipped number:

* `align.GATE` (0.109): an image's own ground-truth caption against another
  image's from the same set, balanced-accuracy optimum, the lower of pixelgpt
  and gt:knownworld (§ 1, § 4c).
* `attrs.ARTIST_GATE` (0.148): does the artist's text name the hand-written
  subject (`bench.subject_hit`), balanced-accuracy optimum (§ 2f, § 4c).
* `neighbors.FLOOR` (0.15) and `groups.SHEETNESS_MIN` (0.02): neither has a
  labelled set left to re-read on (sheetness' 118 hand-checked images were
  never stored), so they are carried as the same corpus quantile - a stand-in,
  and reported as one.
* `dupes.VETO`: `probes/dupes_sep.py --pop proved --heldout`, which already
  scores both towers.

The per-image heads (suspects, medium, the SEEN probes) are entry 51's harness
with the vectors swapped: `probes/multitask.py --extra pixel_img_labelled.npz
--replace`. Nothing here writes to the store's tables.

    ./gpu-job.sh pixgate env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.pixel_img_gate
"""
import time

import numpy as np

from pad import align, attrs, bench, embed, groups, neighbors
from pad import db as dbmod

OUT = dbmod.STORE / "pixel_img_labelled.npz"
TEXT = align.MODEL          # "pixel": the text tower align and attrs read today


def stored(db, ids):
    got = {}
    for k in range(0, len(ids), 900):
        part = ids[k:k + 900]
        for i, e in db.execute("SELECT image_id, embedding FROM emb_image WHERE image_id IN (%s)"
                               % ",".join(map(str, part))):
            got[i] = np.frombuffer(e, np.float32)
    return got


def fresh(paths):
    t0 = time.time()
    V = embed.images(paths, batch=64, model_name="pixel_img")
    print(f"  pixel_img: {len(paths):,} images, {len(paths) / (time.time() - t0):.1f} img/s", flush=True)
    return V


def optimum(pos, neg):
    """(AUC, balanced-accuracy optimum, balanced accuracy there)."""
    from sklearn.metrics import roc_auc_score
    s = np.concatenate([pos, neg])
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    best = max(((np.mean(pos >= t) + np.mean(neg < t)) / 2, t) for t in np.unique(s))
    return roc_auc_score(y, s), best[1], best[0]


def own_vs_other(ids, paths, caps, V):
    """§ 1's split: own caption against another's from the same set."""
    T = embed.query_text([align.phrase("dataset", c) for c in caps], TEXT)
    other = np.roll(np.arange(len(caps)), 1 + len(caps) // 2)
    keep = np.array([caps[i] != caps[j] for i, j in enumerate(other)])
    own = (V * T).sum(1)[keep]
    neg = (V * T[other]).sum(1)[keep]
    return optimum(own, neg)


def main():
    db = dbmod.connect()

    # 1. the labelled set entry 51's harness reads, for the swapped-vector run
    from probes import multitask as mt
    from probes.pixels_dino import paths as files
    d = mt.load(db)
    if OUT.exists() and np.array_equal(np.load(OUT)["ids"], d["ids"]):
        D = np.load(OUT)["D"]           # a re-run after a later section failed
    else:
        D = fresh(files(db, d["ids"]))
        np.savez(OUT, ids=d["ids"], D=D.astype(np.float32))
        print(f"  wrote {OUT}", flush=True)

    # 2. align.GATE on its own question
    print("\nalign.GATE (shipped %.3f): own caption vs another's" % align.GATE)
    gates = {}
    for name, src in (("pixelgpt", "pixelgpt"), ("knownworld", "gt:knownworld")):
        ids, paths, caps, _, _ = bench.evalset(db, 500, "test", src)
        old = stored(db, ids)
        k = [j for j, i in enumerate(ids) if i in old]
        ids, paths, caps = [ids[j] for j in k], [paths[j] for j in k], [caps[j] for j in k]
        for tower, V in (("siglip2", np.stack([old[i] for i in ids])), ("pixel_img", fresh(paths))):
            a, t, ba = own_vs_other(ids, paths, caps, V)
            gates.setdefault(tower, []).append(t)
            print(f"  {name:<10} {tower:<9} n {len(ids)}  AUC {a:.4f}  optimum {t:.4f} (bal. acc. {ba:.3f})")
    for tower, ts in gates.items():
        print(f"  GATE on {tower}: {min(ts):.4f} (the lower of the two sets)")

    # 3. attrs.ARTIST_GATE on its own question
    print("\nattrs.ARTIST_GATE (shipped %.3f): does the artist's text name the subject" % attrs.ARTIST_GATE)
    ids, paths, caps, _, _ = bench.evalset(db, 10_000, source="opus")
    art = dict(db.execute("SELECT id, artist_text FROM images WHERE artist_text IS NOT NULL"
                          " AND artist_text <> '' AND id IN (%s)" % ",".join(map(str, ids))))
    k = [j for j, i in enumerate(ids) if i in art and bench.subject_words(caps[j])]
    old = stored(db, [ids[j] for j in k])
    k = [j for j in k if ids[j] in old]
    hit = np.array([bench.subject_hit(art[ids[j]], caps[j]) for j in k], bool)
    T = embed.query_text([art[ids[j]] for j in k], TEXT)
    for tower, V in (("siglip2", np.stack([old[ids[j]] for j in k])), ("pixel_img", fresh([paths[j] for j in k]))):
        c = (V * T).sum(1)
        a, t, ba = optimum(c[hit], c[~hit])
        print(f"  {tower:<9} n {len(k)} ({hit.sum()} name it)  AUC {a:.4f}  optimum {t:.4f} (bal. acc. {ba:.3f})"
              f"  | right at >= shipped {hit[c >= attrs.ARTIST_GATE].mean():.3f},"
              f" below {hit[c < attrs.ARTIST_GATE].mean():.3f}")

    # 4. the two cuts with no labels left: the same corpus quantile on both towers
    print("\nneighbors.FLOOR (%.2f) and groups.SHEETNESS_MIN (%.2f), carried as quantiles"
          % (neighbors.FLOOR, groups.SHEETNESS_MIN))
    old = stored(db, [int(i) for i in d["ids"]])
    have = np.array([int(i) in old for i in d["ids"]])
    Vs = np.stack([old[int(i)] for i in d["ids"][have]])
    Vp = D[have] / np.linalg.norm(D[have], axis=1, keepdims=True)
    rng = np.random.default_rng(0)
    q = rng.choice(len(Vs), 2000, replace=False)
    for tower, V in (("siglip2", Vs), ("pixel_img", Vp)):
        S = V[q] @ V.T
        S[np.arange(len(q)), q] = -1
        kth = np.sort(S, 1)[:, -neighbors.K]              # the 16th neighbour's cosine
        pos, neg = groups._prompt_vectors()
        sheet = (V @ pos.T).max(1) - (V @ neg.T).max(1)
        print(f"  {tower:<9} 16th-neighbour cos: share below FLOOR {np.mean(kth < neighbors.FLOOR):.4f}"
              f"  | sheetness: share below SHEETNESS_MIN {np.mean(sheet < groups.SHEETNESS_MIN):.4f}")
        if tower == "siglip2":
            fq, sq = np.mean(kth < neighbors.FLOOR), np.mean(sheet < groups.SHEETNESS_MIN)
        else:
            print(f"  carried: FLOOR -> {np.quantile(kth, fq):.4f}, SHEETNESS_MIN -> {np.quantile(sheet, sq):.4f}")


if __name__ == "__main__":
    main()
