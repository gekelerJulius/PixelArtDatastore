"""What we want to know about an image, sorted by who can answer it.

The old `attrs` schema asked one 0.96s VLM call for ten free-form fields and
measured none of them. Collected, it turned out to be answering "not
applicable" 98% of the time (`time_of_day`), "no setting - isolated subject"
97% (`setting`), and "digital painting" 99.1% (`medium`); `style` was eleven
synonyms whose every discriminative word is already in wd-tagger's tags, and
only `perspective` carried anything a cheaper instrument could not reproduce
(docs/measured/captioners.md § 12d).

Meanwhile five axes with real spread over the corpus - canvas size, colour
discipline, sheet role, transparency, aspect - are exact, free, already stored
on every one of 845,330 rows, and were in no schema at all.

So the split here is by *instrument*, not by what sounds useful:

  MEASURED  arithmetic over columns that exist. Never ask a model. `measured()`.
  SEEN      genuinely visual, not derivable from stats or from any caption.
            `ASKED` - the only bucket that needs a human answer key and a
            classifier scored against it.
  SAID      the caption sentence. Mood, setting and time of day are not bad
            concepts, they are bad *fields*: "a knight in a night-time forest"
            costs nothing in a sentence and applies only when it applies,
            instead of making 97% of the corpus answer "not applicable".

The consumer is generator conditioning first, search second - search already
has wd-tagger's tags at 100% coverage, the caption, and the embedding.
"""
from . import util
from .db import utcnow

# --------------------------------------------------------------- MEASURED
#
# Bands rather than raw numbers because conditioning wants a token, and the
# boundaries are the ones the corpus actually falls on (§ the distributions in
# TODO entry 30): 26.2% of images are <=16 drawn pixels and 22.0% are over 256,
# so this is not a uniform cut of a continuum, it is where the mass is.
SIZES = ((17, "icon"), (33, "tiny"), (65, "small"), (129, "medium"),
         (257, "large"), (10 ** 9, "scene"))
# 5-16 colours is 42.1% of the corpus on its own - the console palettes - and
# the tail above 256 is 7.9% and mostly not pixel art at all.
COLOURS = ((3, "1-bit"), (5, "4-colour"), (17, "16-colour"), (65, "64-colour"),
           (257, "256-colour"), (10 ** 9, "unrestricted"))
CUTOUT_ALPHA = 0.2      # the knee: 60.3% of the corpus is above it


def drawn(row):
    """Longest side in *drawn* pixels - the native size before any upscale.

    `native_w` is already the grid `clean` restored and `pixel_scale` is the
    original's, so dividing one by the other banded a 1200px upload of a 100px
    drawing as an 8px icon - 4.52M live rows (TODO 89). `width // scale` still
    answers when `clean` found no grid and the exact detector did (34k rows).
    """
    scale = max(row["pixel_scale"] or 1, 1)
    w = min(row["native_w"] or row["width"], row["width"] // scale)
    h = min(row["native_h"] or row["height"], row["height"] // scale)
    return max(w, h)


def _band(v, table):
    return next(name for hi, name in table if v < hi)


def measured(row, sheet_of=None):
    """The five free axes, as tokens. `row` is an `images` row.

    `sheet_of` is the parent id from `meta` when the caller already parsed it;
    passing it avoids a second json decode per row in a 845k-row pass.
    """
    w = row["native_w"] or row["width"]
    h = row["native_h"] or row["height"]
    ratio = w / max(h, 1)
    return {
        "size": _band(drawn(row), SIZES),
        "colours": _band(row["true_colors"] or row["n_colors"] or 1, COLOURS),
        # a sheet is provenance, not a training unit: the generator should draw
        # one sprite, not a contact sheet. Cells are first-class, and a cell can
        # take its parent's SEEN answers the way a recolour takes its family's.
        "sheet_role": ("sheet" if (row["sheet"] or 0) > 0 else
                       "cell" if sheet_of is not None else "standalone"),
        "cutout": (row["alpha_ratio"] or 0) > CUTOUT_ALPHA,
        "aspect": ("square" if 0.95 <= ratio <= 1.05 else
                   "wide" if ratio > 1.6 else "tall" if ratio < 0.625 else "off"),
    }


# ------------------------------------------------------------------ SEEN
#
# One question per card, one keystroke, and every one of them has an "unclear"
# - a forced answer is a poisoned key, and `attrs`' own escape hatches are the
# evidence that a model given no way out will invent one. The order is the
# order they are asked in.
#
# `viewpoint` merges what `attrs` split into "flat/no perspective" and
# "front-facing", which were 38-52% and 33-43% of the faceted rows: an icon and
# a face-on sprite are the same answer to "what projection is this", and no
# labeller will divide them the same way twice.
def ask_sql():
    """The current attribute names as a SQL literal list.

    A retired attribute keeps its rows - nothing here deletes an answer - so
    every "has this image been answered" count has to be over `ASKED` and not
    over the whole table, or `edges@v1` holds 93 images out of the deck for
    good.
    """
    return ", ".join("'%s'" % a for a in ASKED)


# Answers that are not a disagreement. A fishbowl drawn straight on is flat
# *and* a side elevation, and there is no fact that decides between them - so
# scoring an instrument strictly against one of them measures the coin flip,
# not the instrument. Every scorer reports both: strict, and lenient over
# these pairs. `unclear` is deliberately not alike to anything - "I cannot
# tell" and "it is flat" are a real disagreement.
ALIKE = (
    frozenset(("flat / no projection", "side view")),
    frozenset(("three-quarter", "isometric")),
    frozenset(("outlined", "partial")),
)


def agree(a, b):
    """Do these two answers count as the same? See ALIKE."""
    return a == b or frozenset((a, b)) in ALIKE


ASKED = {
    "viewpoint": (
        # "front-on with no depth is flat" is in the question because it is the
        # boundary that actually gets missed: a clock and a fishbowl drawn
        # straight on read as "side view" to anyone answering fast, and both are
        # flat. The blind trial got viewpoint 9/20 and every miss was here or on
        # a sheet. "perspective" is the value the old set had no room for -
        # 3D renders, photographs and vanishing-point scenes were all being
        # answered "unclear", which is 31% of the column.
        "What viewpoint is this drawn from (front-on with no depth is flat)?",
        ("flat / no projection", "side view", "top-down", "three-quarter",
         "isometric", "perspective", "unclear"),
    ),
    "outline": (
        "Does the subject have a drawn outline?",
        ("outlined", "no outline", "partial", "unclear"),
    ),
    "dither": (
        "Is there visible dithering?",
        ("dithered", "no dithering", "unclear"),
    ),
    "edges": (
        # Three values, because two were measuring a mixture. The v2 question
        # asked one thing and got answered as two: a gradient sky behind a
        # hard-outlined cloud was being called "anti-aliased", and splitting
        # the blend pixels by run length proves it - `iso` (runs <= 2, the
        # actual edge blend) as a *share* of the blend scores AUC 0.311
        # [0.204, 0.428] against those labels, **below chance**. The more of an
        # image's softness was edge and not shading, the more likely it was
        # called hard (docs/measured/attributes.md § 14ap).
        #
        # So the question names the place to look, and the values separate
        # boundary from interior. Check the boundary first and only fall
        # through to the interior if it steps cleanly - that ordering is what
        # makes the three exclusive. The 5x loupe (long press) is the tool:
        # 1-2 in-between tones on a silhouette is anti-aliasing, tones that run
        # for ten pixels is shading.
        #
        # The 116 `anti-aliased` and 73 `unclear` answers are parked in
        # `edges@v2` and come back: 71 of the 116 contain *both* an isolated
        # edge blend and a long ramp, so no rule re-derives which one the
        # labeller meant. The 54 `hard pixels` are kept - v2-hard implies
        # v3-hard, and 47 of them have neither phenomenon at all (3 have a
        # ramp above 0.05 and are the known impurity). `edges@v1` holds the
        # first 93, from before the notpix gate.
        "Do the colour boundaries have in-between tones?",
        ("hard pixels", "anti-aliased", "soft shading only", "unclear"),
    ),
}

# ------------------------------------------------------- settled groups
#
# A group whose answer is already paid for is a group the deck must stop
# asking about. The gate is § 14au's and it is a high bar - a clean sweep
# certifies far less than it reads, and 19 of 20 sources cannot clear their own
# corpus rate - but `hf:lpc-4view` clears it twice over on `edges`: **44 of 44
# `soft shading only`** (plus one `unclear`), a one-sided 95% bound of **0.93**
# against a 0.440 corpus rate for that value, p < 1e-4, over 248,798 images
# (docs/measured/attributes.md § 14bm, probes/groupprop.py). It was costing 132 of the 410
# cards in the `edges` deck - a third of that labelling re-confirming a number
# already in hand.
#
# Nothing here writes a `human` fact. The answer key stays human-only, or the
# next probe scored against it is scored against its own prior; this only
# removes the question from the deck.
SETTLED = {"edges": {"hf:lpc-4view": "soft shading only"}}


def settled(source):
    """The ASKED attributes this image's group already answers."""
    return [a for a, g in SETTLED.items() if a in ASKED and source in g]


def settled_sql(col="i.source", focus=None):
    """How many of the asked attributes `col`'s group answers, as SQL."""
    # ::int on each term: an IN is a boolean here, and summing booleans is a
    # sqlite idiom Postgres will not do.
    return " + ".join(
        "(%s IN (%s))::int" % (col, ", ".join("'%s'" % s for s in sorted(g)))
        for a, g in SETTLED.items() if a in ASKED and focus in (None, a)) or "0"


# An answer that says the instrument declined. Kept out of accuracy denominators
# for the same reason `verify.decided` exists: a silent instrument is not a
# wrong one, and counting it as one flatters whatever guesses instead.
UNCLEAR = "unclear"


def values(attr):
    return ASKED[attr][1]


def question(attr):
    return ASKED[attr][0]


# ---------------------------------------------------------------- the probe
#
# Two of the four SEEN attributes ship off vectors the corpus already holds,
# and neither needs a card or another label (docs/measured/attributes.md § 14af). The
# yardstick is precision at a coverage, not accuracy: the alternative to a
# wrong conditioning token is *no* token, so a probe that answers half the
# corpus at 0.891 beats one that answers all of it at 0.71, and full-coverage
# accuracy scores the second higher. The bar is inter-annotator agreement -
# 0.86 off the contact sheets (§ 14ab) - because a probe cannot beat its labels.
#
# `edges` and `dither` are absent, for two different reasons now. `dither` is
# below chance on the minority class on every backbone tried (§ 14ad).
# `edges` was too, until its card was rewritten to three values: the same
# vectors then scored 0.681 against a 0.418 majority, so the invariance was in
# the key and not the embedding (§ 14az). It stays out, and at 528 answers the
# reason is no longer "short on labels": the probe is 0.634 pooled against 0.574
# for `images.source` alone, and **inside r/PixelArt - 253k images and the only
# big source whose answer is not a constant - it is 0.440 against a 0.568
# within-source majority** (§ 14bn). The pooled cov-0.40 precision (0.844
# [0.790, 0.888]) is bought on opengameart and LPC, which a source lookup
# already answers. The bar to add it here is now the within-source one.
PROBES = {"outline": "siglip2"}

# `viewpoint` was the other half of § 14af and it does not ship. Its precision
# does climb with abstention - 0.662 at full coverage to 0.853 at half - but the
# rows it keeps are not the confident ones, they are the *flat* ones: the
# answered set is 92% "flat / no projection" at full coverage and **100% of it
# by cov 0.60**, so the column would state one value for every row it states
# anything about. That is `medium`'s failure exactly (99.1% one value, § 12d)
# and a constant conditions nothing. § 14af could not see it because it scored
# precision on 68 key rows and never looked at what the corpus was answered.
# Asked again at 264 answers as the generator's prefix field, per claimed value:
# side view 0.655 [0.457, 0.821] and perspective 0.548 [0.360, 0.727], and
# neither § 14ff's 70 directions nor `attrs`' own labels as teacher do better
# (docs/measured/attributes.md § 14in).
NOT_SHIPPED = {"viewpoint": "naflex"}

# Applied as a *quantile of the corpus's own confidences*, never as the
# threshold the key produced: a coverage transfers between the two
# distributions because it is a rank, a threshold does not, and the corpus is
# the less confident of the two (mean 0.710 against a key threshold of 0.755 at
# the same coverage). § 14af closed by asking for exactly this re-measurement
# before a pass wrote 422k rows.
#
# 0.60, where `outline` peaks at 0.830 [0.702, 0.919] over 622,421 rows; it
# falls away on both sides - 0.795 at cov 0.50, 0.727 at 0.25 - so this is a
# maximum and not a corner of a plateau. § 14af's 0.891 at cov 0.50 was one
# point of a 20-point CI on 92 images and did not reproduce, which is what that
# section predicted about itself. The bar is 0.86 (§ 14ab), so this sits *at*
# the bar within CI rather than above it, and the CI is 22 points wide because
# the key is 89 rows: the limit is still the key, not the vectors (§ 14ae).
COVERAGE = {"outline": 0.60, "viewpoint": 0.60}

# n=92 against d=1152, so C decides the calibration and calibration is the
# whole result: at the default C=1.0 the mean confidence is 0.887, precision at
# 50% coverage equals accuracy, and abstention buys nothing (§ 14af). Chosen on
# the inner folds, never on the folds a number is reported from.
CGRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def _fit(db, attr, model):
    """Fit the probe on the answer key and report what it is worth out of fold.

    Returns (pipeline, oof_conf, oof_hit). `unclear` rows are dropped rather
    than made a class - it is the answerer declining, not a property of the
    image - and folds are grouped by `variant_id`, because a recolour family
    shares these answers by construction and ungrouped folds scored `outline`
    off wd-tagger tags at 0.652 where the truth was 0.554 (§ 14ad).
    """
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold,
                                         cross_val_predict)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from pad import embed

    key = {r["image_id"]: r["value"] for r in db.execute(
        "SELECT image_id, value FROM image_facts WHERE attr=? AND source='human'"
        " AND value<>?", (attr, UNCLEAR))}
    tbl = embed.table_of(model)
    vec = {r["image_id"]: r["v"].to_numpy().astype(np.float32)
           for r in db.execute(f"SELECT image_id, v FROM {tbl}"
                               " WHERE image_id = ANY(?)", (sorted(key),))}
    # the variant family, through `membership` - `variant_id` was a column
    fam = dict(db.execute(
        "SELECT m.image_id, m.group_id FROM membership m JOIN groups g"
        " ON g.id = m.group_id AND g.kind IN ('copy', 'variant')"))
    ids = sorted(i for i in key if i in vec)
    y = np.array([key[i] for i in ids])
    # a class the CV cannot put in every fold is not being measured
    keep = np.isin(y, [v for v in set(y) if (y == v).sum() >= 5])
    ids = [i for i, k in zip(ids, keep) if k]
    y = y[keep]
    X = _unit(np.vstack([vec[i] for i in ids]).astype(np.float32))
    g = np.array([fam.get(i) or -i for i in ids])
    m = GridSearchCV(make_pipeline(StandardScaler(),
                                   LogisticRegression(max_iter=5000)),
                     {"logisticregression__C": CGRID},
                     cv=StratifiedGroupKFold(4, shuffle=True, random_state=1))
    P = cross_val_predict(m, X, y, groups=g, method="predict_proba",
                          cv=StratifiedGroupKFold(5, shuffle=True,
                                                  random_state=0),
                          params={"groups": g})
    classes = np.array(sorted(set(y)))
    return (m.fit(X, y, groups=g), np.array(y), classes,
            P.max(1), classes[P.argmax(1)] == y)


def _unit(X):
    import numpy as np
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def probe(db, attr, model=None, cov=None, chunk=50_000, dry=False):
    """Write one SEEN attribute for the whole corpus, abstaining below `cov`.

    Minutes of CPU over vectors that are already stored, against 5.4 days of
    card for the VLM pass that was measured *unable* to answer the same
    questions at all (§ 14ac). Yields progress lines; a pass this long says
    where it is.
    """
    import numpy as np
    from pad import embed, pg

    model = model or {**PROBES, **NOT_SHIPPED}[attr]
    cov = COVERAGE[attr] if cov is None else cov
    fitted, y, classes, oof_conf, oof_hit = _fit(db, attr, model)
    n = len(y)
    k = max(5, int(round(cov * n)))
    key_thr = np.sort(oof_conf)[::-1][k - 1]
    sel = oof_conf >= key_thr
    lo, hi = util.ci(oof_hit[sel].sum(), sel.sum())
    yield (f"{attr} / {model}: n={n}, accuracy {oof_hit.mean():.3f}, "
           f"precision at cov {sel.mean():.2f} "
           f"{oof_hit[sel].mean():.3f} [{lo:.3f}, {hi:.3f}]")

    tbl = embed.table_of(model)
    # two passes over the vectors rather than one, because the operating point
    # is a quantile of the *corpus* distribution and cannot be known until the
    # corpus has been scored. Confidences are one float per row - 4MB at 1M
    # rows - so the first pass keeps them and the second only re-reads what it
    # is about to write.
    ids, conf, pred = [], [], []
    for i, (batch_ids, X) in enumerate(_stream(db, tbl, chunk)):
        P = fitted.predict_proba(_unit(X))
        ids.extend(batch_ids)
        conf.append(P.max(1))
        pred.append(classes[P.argmax(1)])
        yield f"  scored {len(ids)}"
    conf, pred = np.concatenate(conf), np.concatenate(pred)
    thr = np.quantile(conf, 1 - cov)
    yield (f"  corpus n={len(ids)} mean conf {conf.mean():.3f}; threshold "
           f"{thr:.3f} at cov {cov:.2f} (the key said {key_thr:.3f})")
    for c in classes:
        yield f"    {c:<24} {(pred[conf >= thr] == c).mean():.3f} of answered"
    if dry:
        return
    at, wrote = utcnow(), 0
    for j in range(0, len(ids), chunk):
        s = slice(j, j + chunk)
        rows = [(i, attr, f"probe:{model}", v, float(p), at)
                for i, v, p in zip(ids[s], pred[s], conf[s]) if p >= thr]
        db.executemany(pg.FACT, rows)
        db.commit()          # per batch: several writers share this store
        wrote += len(rows)
        yield f"  wrote {wrote}"
    yield f"{attr}: {wrote} rows of {len(ids)} ({wrote / len(ids):.1%})"


def _stream(db, tbl, chunk):
    """Vectors in id order, `chunk` at a time. 1.03M x 1152 float32 is 4.8GB
    and this box is already holding a pipeline; nothing here needs them all."""
    import numpy as np
    cur = db.cursor()
    cur.itersize = chunk
    cur.execute(f"SELECT image_id, v FROM {tbl} ORDER BY image_id")
    while rows := cur.fetchmany(chunk):
        yield ([r["image_id"] for r in rows],
               np.vstack([r["v"].to_numpy().astype(np.float32) for r in rows]))
