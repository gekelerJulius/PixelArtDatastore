"""Entry 36's second instrument: does `emb_pixel_img` separate pair classes
where `emb_image` does not?

docs/measured/duplicates.md § 13 is the baseline - copy, recolour, frame and
different-sprite all sit at cosine p50 0.98980 and p10 0.98964, so nothing
decides a duplicate by threshold. The image-tower fine-tune (§ 14bi) was
trained to pull variant families *together*, so the honest expectation is that
related pairs get closer, not further apart; both directions are reported.

**The population is the whole question here, so there are three of them.**

`--pop band` (default) is § 13's own: the dhash pairs whose stored cosine is
above 0.98, classified by `variants.relation()`, which proves `copy` and
`recolour` from the files rather than guessing. That band is *selected* by the
old model's cosine, which is exactly why the four classes read identically
there - and it is still a fair question to ask of the new model, because the
population is fixed by the old one and both are then scored on it. Anything
the new vectors spread apart here is spread the old ones did not have.

`--pop proved` is the complement and free: equal `pix_sha` is a copy, equal
`shape_sha` with a different `pix_sha` is a recolour, and `different` is a
random pair with every relation we can name excluded. No cosine anywhere in
the selection - but a `pix_sha` copy is byte-identical *after cleaning*, so its
cosine is 1.0 for any model by construction. That class is a wiring check, not
a measurement.

**`--heldout` is not optional for a number about `pixel_img`.** That model was
trained on `variants` positives - proved copies and recolours - so a `recolour`
class drawn from the corpus at large is largely its own training set, and the
AUC it earns there is measuring the training objective rather than a stage.
The flag keeps only pairs whose two sides are both outside the families the run
could have seen: `variant_id % finetune.MARGIN_MOD = 0`, the slice `families()`
drops and `marginset()` keeps, or no `variant_id` at all, which `families()`
cannot select either way. 12,345 of the band's 100,530 pairs qualify.

There is no `frame` class in either population, and the columns cannot supply
one: a GIF is one images row, so an animation-frame pair is not written down
anywhere except the 166 hand-typed `pair_verdicts`, where 16 of the 17 `frame`
pairs have both sides live and vectors on both. That arm is scored in
`probes/pairs_sep.py`, not here - it is 23 pairs with `different`, which needs
its interval read before its point estimate.

(This docstring said "3 of the 108 have both sides live" and concluded the
labels were unusable as vectors. The join was matching `images.path` against a
key that /pairs writes as `coalesce(clean_path, path)`, so it missed every
image that had been cleaned. § 14bj.)

CPU only: the old vectors are stored, and the new ones come from
PAD_DEVICE=cpu on cores 8-19 (§ 14b, 55.9 img/min), so this runs beside the
pipeline.

  taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 \
      .venv/bin/python -m probes.dupes_sep -n 200
"""
import argparse
import sys

import numpy as np

from pad import db as _db
from pad import embed
from pad.dupes import VETO
from pad.finetune import MARGIN_MOD

# what relation() proves, and what it rules out. Everything else is an unknown
# and scores in neither arm - see report().
POSITIVE = ("copy", "recolour", "recolour-merged")
NEGATIVE = ("different", "moved")
RECOLOUR = ("recolour", "recolour-merged")


def _band_pairs(db, n, seed=0, heldout=False, strat=True):
    """§ 13's population: strong dhash pairs, classed by the exact test.

    `relation()` decodes both files, so this is ~2n decodes - seconds, and the
    only part of the classification that is not a column.

    `strat` splits the draw in three, one part of it restricted to pairs with
    an equal `shape_sha`. A proved relation is only ~9% of the held-out band,
    so an unstratified 400 pairs is 36 positives and an AUC whose CI spans
    chance - and the images are the cost here, at 55.9 img/min. Stratifying
    the *sampling* does not touch the labels, which still come from
    `relation()` on the files, and an AUC does not move with the class ratio.
    """
    from pad import variants

    where = ("d.method='dhash' AND d.cos > 0.98"
             " AND x.clean_path IS NOT NULL AND y.clean_path IS NOT NULL"
             + (f" AND (x.variant_id IS NULL OR x.variant_id % {MARGIN_MOD} = 0)"
                f" AND (y.variant_id IS NULL OR y.variant_id % {MARGIN_MOD} = 0)"
                if heldout else ""))
    sql = ("SELECT d.a, d.b, x.clean_path pa, y.clean_path pb FROM dupes d"
           " JOIN images x ON x.id = d.a JOIN images y ON y.id = d.b WHERE ")
    rng = np.random.default_rng(seed)
    rows, seen = [], set()
    # the enriched third first, so the plain draw's duplicates fall out of it
    # rather than the other way round.
    for extra, take in ((" AND x.shape_sha = y.shape_sha", n // 3) if strat
                        else (None, 0), ("", n)):
        if take:
            got = db.execute(sql + where + extra).fetchall()
            for i in rng.permutation(len(got))[:take]:
                if (got[i]["a"], got[i]["b"]) not in seen:
                    seen.add((got[i]["a"], got[i]["b"]))
                    rows.append(got[i])
    out = {}
    for r in rows:
        kind, _, _ = variants.relation(r["pa"], r["pb"])
        # `None` is § 13's bottom two rows at once - a frame, a pose, or a
        # different sprite from the same pack. The exact test cannot split
        # those and neither can this probe; they are one class, `moved`.
        out.setdefault(kind or "moved", []).append((r["a"], r["b"]))
    return out


def _pairs(db, n, seed=0, heldout=False):
    """{class: [(id_a, id_b), ...]} proved from the signatures.

    `heldout` was accepted by the CLI and ignored here until § 14dm, so § 14dl's
    "--pop proved --heldout" recolours were drawn from all 11,691 proved
    signatures - 98% of them families pixel_img trained on - and its recolour
    placement was the training objective's. 230 signatures are held out.
    """
    rng = np.random.default_rng(seed)
    held = (f" AND (variant_id IS NULL OR variant_id % {MARGIN_MOD} = 0)"
            if heldout else "")
    out = {}
    # one pair per signature, not every pair in it: a 400-copy group would
    # otherwise be the whole sample. min/max over id is the same two rows for a
    # given signature every run, which is what makes the two models comparable.
    for name, col, extra in (("copy", "pix_sha", ""),
                             ("recolour", "shape_sha",
                              " AND min(pix_sha) <> max(pix_sha)")):
        rows = db.execute(
            "SELECT min(id) a, max(id) b FROM images"
            f" WHERE {col} IS NOT NULL AND clean_path IS NOT NULL{held}"
            f" GROUP BY {col} HAVING count(*) > 1{extra}"
            f" LIMIT {n * 4}").fetchall()
        pick = rng.permutation(len(rows))[:n]
        out[name] = [(rows[i]["a"], rows[i]["b"]) for i in pick]
    # a random pair, with every relation we can name excluded. `pix_sha` is
    # NULL on the rows the re-clean re-pended (§ 14bf), so the two-sided IS NOT
    # DISTINCT FROM would call two of those a copy; hence the explicit NULL.
    out["different"] = [
        (r["a"], r["b"]) for r in db.execute(
            "SELECT x.id a, y.id b FROM images x, images y"
            " WHERE x.id < y.id AND x.clean_path IS NOT NULL"
            " AND y.clean_path IS NOT NULL"
            " AND (x.group_id IS NULL OR x.group_id <> y.group_id)"
            " AND (x.variant_id IS NULL OR x.variant_id <> y.variant_id)"
            " AND (x.pix_sha IS NULL OR x.pix_sha <> y.pix_sha)"
            " AND (x.shape_sha IS NULL OR x.shape_sha <> y.shape_sha)"
            f" AND x.id IN (SELECT id FROM images WHERE 1{held} ORDER BY random() LIMIT ?)"
            f" AND y.id IN (SELECT id FROM images WHERE 1{held} ORDER BY random() LIMIT ?)"
            f" LIMIT {n}", (n * 3, n * 3)).fetchall()]
    return out


def stored(db, ids):
    """{id: unit vector} from `emb_image`. Missing ids are simply absent."""
    v = {}
    for r in db.execute("SELECT image_id, embedding FROM emb_image"
                        f" WHERE image_id IN ({','.join(map(str, ids))})"):
        x = np.frombuffer(r["embedding"], np.float32)
        v[r["image_id"]] = x / np.linalg.norm(x)
    return v


def fresh(db, ids, model):
    """{id: unit vector} by running `model` over the cleaned files."""
    rows = db.execute("SELECT id, clean_path FROM images"
                      f" WHERE id IN ({','.join(map(str, ids))})").fetchall()
    m = embed.images([r["clean_path"] for r in rows], model_name=model)
    return {r["id"]: x / np.linalg.norm(x) for r, x in zip(rows, m)}


def cosines(pairs, vecs):
    return {k: np.array([float(vecs[a] @ vecs[b]) for a, b in p
                         if a in vecs and b in vecs])
            for k, p in pairs.items()}


def auc(pos, neg, boot=2000, seed=0):
    """Mann-Whitney P(a positive scores above a negative), and its 95% CI.

    The CI is not decoration: the held-out band has ~60 positives per 400
    pairs, so an AUC quoted bare from it says nothing about whether the classes
    separate. Bootstrapped over both arms rather than Hanley-McNeil, which
    assumes an exponential score distribution these cosines do not have - they
    are packed into the top 2% by the selection that built the band.

    One thing it cannot do, and it is the case TODO.md already names twice: a
    resample of a *perfectly* separated arm is still perfectly separated, so a
    small clean split reports [1.0, 1.0] rather than the wide interval it has
    earned. Neither arm of § 14bg is near that, but read the n before the
    brackets on any run that is.
    """
    if not len(pos) or not len(neg):
        return float("nan"), (float("nan"), float("nan"))
    from scipy.stats import mannwhitneyu
    one = lambda a, b: mannwhitneyu(a, b, alternative="greater").statistic / (len(a) * len(b))
    rng = np.random.default_rng(seed)
    bs = [one(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(boot)]
    return one(pos, neg), tuple(np.percentile(bs, [2.5, 97.5]))


def arms(cos):
    """(positives, negatives, how many scored in neither).

    `different canvas` is in neither arm. It is what relation() says when it
    could not compare the files at all - the shapes differ and `_unscale` found
    no integer factor - so it is an unknown, not a negative and certainly not a
    proved relation. Counting it positive was worth 27 of 63 "positives" on the
    first held-out draw, i.e. a third of that arm was noise.
    """
    grade = lambda k: "pos" if k in POSITIVE else "neg" if k in NEGATIVE else None
    pick = lambda want: np.concatenate(
        [c for k, c in cos.items() if grade(k) == want and len(c)] or [np.array([])])
    return (pick("pos"), pick("neg"),
            sum(len(c) for k, c in cos.items() if grade(k) is None))


def recolours(cos):
    return np.concatenate([cos[k] for k in RECOLOUR if len(cos.get(k, []))] or [np.array([])])


def matched(old, new, veto=VETO, boot=2000, seed=0):
    """(share of `old` at or above `veto`, the cut on `new` that keeps that
    share, its 95% interval) - `old` and `new` the same pairs in the same order.

    Entry 37's yardstick for carrying `VETO`: the cut that vetoes today's share
    of recolours. Paired resampling, so one draw is the same recolours on both
    towers; the interval is wide at 230 held-out pairs, and it is the number.
    """
    old, new = np.asarray(old), np.asarray(new)
    cut = lambda o, n: float(np.quantile(n, 1 - np.mean(o >= veto)))
    rng = np.random.default_rng(seed)
    bs = [cut(old[j], new[j]) for j in (rng.integers(0, len(old), len(old)) for _ in range(boot))]
    return float(np.mean(old >= veto)), cut(old, new), tuple(np.percentile(bs, [2.5, 97.5]))


def report(name, cos):
    print(f"\n{name}")
    print(f"  {'class':<12} {'n':>4}  {'p25':>8} {'p50':>8} {'p75':>8}  >= {VETO}")
    for k, c in cos.items():
        if not len(c):
            print(f"  {k:<12} {0:>4}")
            continue
        p25, p50, p75 = np.percentile(c, [25, 50, 75])
        print(f"  {k:<12} {len(c):>4}  {p25:>8.5f} {p50:>8.5f} {p75:>8.5f}  {np.mean(c >= VETO):.3f}")
    # the two questions, in the order they matter to a stage. `dupes` vetoes a
    # candidate on related-vs-not; § 13's claim is the other one, that no
    # threshold tells a copy from a recolour from a frame.
    rel, diff, skipped = arms(cos)
    if skipped:
        print(f"  ({skipped} pairs in neither arm:"
              " relation() could not compare them)")
    a, (lo, hi) = auc(rel, diff)
    print(f"  AUC exact-relation vs not : {a:.4f} [{lo:.4f}, {hi:.4f}]"
          f"   (n {len(rel)} vs {len(diff)})")
    a, (lo, hi) = auc(cos.get("copy", []), cos.get("recolour", []))
    print(f"  AUC copy vs recolour      : {a:.4f} [{lo:.4f}, {hi:.4f}]")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=200, help="pairs per class")
    ap.add_argument("--models", default="pixel_img",
                    help="comma-separated, on top of stored emb_image")
    ap.add_argument("--pop", default="band", choices=["band", "proved"],
                    help="which population - see the module docstring")
    ap.add_argument("--heldout", action="store_true",
                    help="only pairs the image tower cannot have trained on."
                         " Required for any number quoted about pixel_img")
    ap.add_argument("--no-strat", action="store_true",
                    help="draw the band uniformly instead of enriching for"
                         " proved relations - see _band_pairs")
    a = ap.parse_args(argv)

    db = _db.connect()
    pairs = (_band_pairs(db, a.n, heldout=a.heldout, strat=not a.no_strat)
             if a.pop == "band"
             else _pairs(db, a.n, heldout=a.heldout))
    ids = sorted({i for p in pairs.values() for pair in p for i in pair})
    print(f"{sum(len(p) for p in pairs.values())} pairs, {len(ids)} images: "
          + ", ".join(f"{k} {len(p)}" for k, p in pairs.items()), flush=True)

    old = stored(db, ids)
    new = {}
    for m in [x for x in a.models.split(",") if x]:
        print(f"embedding {len(ids)} images with {m}...", flush=True)
        new[m] = fresh(db, ids, m)
    # one pair set for every tower, so `matched` resamples the same recolours
    # on each: a pair missing a vector anywhere is dropped everywhere
    pairs = {k: [(x, y) for x, y in p if all(x in v and y in v for v in (old, *new.values()))]
             for k, p in pairs.items()}
    base = cosines(pairs, old)
    report("emb_image (stored, SigLIP2)", base)
    for m, vecs in new.items():
        cos = cosines(pairs, vecs)
        report(f"{m} (fresh)", cos)
        share, cut, (lo, hi) = matched(recolours(base), recolours(cos))
        print(f"\n  VETO carried: siglip2 has {share:.3f} of {len(recolours(base))} recolours at >= {VETO};"
              f" the same share on {m} is >= {cut:.5f} [{lo:.5f}, {hi:.5f}]")
        for k in cos:
            if len(cos[k]):
                print(f"    {k:<16} siglip2 >= {VETO} {np.mean(base[k] >= VETO):.3f}"
                      f"   {m} >= {cut:.5f} {np.mean(cos[k] >= cut):.3f}")


if __name__ == "__main__":
    sys.exit(main())
