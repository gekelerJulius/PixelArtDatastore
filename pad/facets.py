"""What we want to know about an image, sorted by who can answer it.

The old `attrs` schema asked one 0.96s VLM call for ten free-form fields and
measured none of them. Collected, it turned out to be answering "not
applicable" 98% of the time (`time_of_day`), "no setting - isolated subject"
97% (`setting`), and "digital painting" 99.1% (`medium`); `style` was eleven
synonyms whose every discriminative word is already in wd-tagger's tags, and
only `perspective` carried anything a cheaper instrument could not reproduce
(docs/measured.md § 12d).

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
    """Longest side in *drawn* pixels - the native size before any upscale."""
    w = row["native_w"] or row["width"]
    h = row["native_h"] or row["height"]
    return max(w, h) // max(row["pixel_scale"] or 1, 1)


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
ASKED = {
    "viewpoint": (
        "What viewpoint is this drawn from?",
        ("flat / no projection", "side view", "top-down", "three-quarter",
         "isometric", "unclear"),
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
        "Are the pixel edges hard, or softened?",
        ("hard pixels", "anti-aliased", "unclear"),
    ),
}

# An answer that says the instrument declined. Kept out of accuracy denominators
# for the same reason `verify.decided` exists: a silent instrument is not a
# wrong one, and counting it as one flatters whatever guesses instead.
UNCLEAR = "unclear"


def values(attr):
    return ASKED[attr][1]


def question(attr):
    return ASKED[attr][0]
