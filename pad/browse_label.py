"""`/label`: one image, one question, one keystroke.

The nine decks, their queues, what each answer writes, and the undo for it.
`browse.py` is the server and the module docstring.

Every deck renders as one card - question, image, a row of big answer buttons
(`label.js` `layout()`), rarer answers in a smaller row under it - because the
labelling is done on a phone, and the old side panel of chips left the image a
third of the screen and the answers too small to hit without looking. Focus
mode (`f`, the corner button; on by default without hover, remembered in
localStorage) drops everything but the card; the tally, glossary and scoring
notes sit in one closed "stats & help" under it.
"""
from functools import lru_cache
from pathlib import Path
import json
import math
import os
import datetime
import threading
from collections import Counter
import time
import urllib.parse


from . import db as dbmod
from . import answers, facets, pg
from . import variants
from .db import utcnow

from .browse_util import HIDDEN, e, q, shell, writer



# --------------------------------------------------------------- labelling

# The proposals, in the order they are shown. Short first, so the eye lands on
# something readable: this is not a ranking of the models, it is how long each
# one takes to read. 'title' is the author's own words (artist_text, or the raw
# meta title when the focus pass has not run).
PROPOSERS = ["title", "dataset", "qwen3-vl", "merged", "joycaption",
             "wd-tagger", "florence2"]
QUEUE_N = 400
# Every deck this view can serve. Anything else in `?q=` is the subject deck:
# `?q=dither` was a live url after its sub-deck was folded into `attrs`, and it
# silently served a differently-drawn queue under the old name.
MODES = ("deck", "subject", "members", "attrs", "tags", "notpix", "medium", "gate",
         "rejectlike", "suspects", "again", "holdout", "tagconf", "pref", "prefhi",
         "readgate", "bg", "fg", "obj", "objb", "objj", "objp", "content", "parts", "hand", "style", "pair", "ab")

# the object decks that are one card of pieces, by their label folder under
# the store's obj/ (`objects.B`, `objects.J`)
OBJ = {"obj": "", "objb": "b", "objj": "j"}

# The one deck /label serves unless `?q=` names another (TODO entry 99):
# (priority, sub-deck, task, target, why).
#
# PRIORITY IS THE ONLY THING THAT PLACES A SUB-DECK IN THE DEFAULT DECK. The
# highest priority with a card left is served, until it has none; then the
# next. To move a deck, change its number - the order of the rows below, a
# target and what was served last all decide nothing. Priorities are unique
# (asserted), so there is no tie to break.
#
#   0     not in the default deck. Still served by name (`?q=<deck>`).
#   1     `random`, the floor: never empty, so nothing under it is ever reached.
#   2..   higher is served first. Leave gaps; the tens are free.
#
# Choosing the number, in this order:
#   1. what the labels are worth to the pipeline: what reads them (a stage's
#      gate, an entry's yardstick, a head's training set) and how much one
#      card moves it. A flat learning curve is a 0 (§ 14ez).
#   2. work that is waiting on the answers right now goes above everything
#      that is not, with a dated comment saying what waits. When it has its
#      answers, lower it back or let it deal out.
#
# The only way a deck leaves the default deck without an edit here is by
# running out of cards. `task` and `target` are the dashboard's progress line
# ("have / target met") and schedule nothing: a met target is a prompt to set
# the priority to 0, which an earlier version did by itself and, with the
# 100-card runs it needed, made the position of a deck three rules deep.
QUEUE = (
    # entry 127's tree labels. The two decks they replace, `obj` and `objb`
    # ("is each coloured piece one object?"), left this list with 449 and 55
    # cards open: what counts as one object was the owner's intuition on the
    # day, and a yes/no on a cut says nothing about what composes into what
    # (owner, 2026-10-07). Their cards and answers are untouched and both
    # still open by name.
    # ahead of the pairs: one join card labels every piece of an image, and
    # the model chose its pieces, not a rule (owner, 2026-10-08)
    # work waiting: readgate leads while the under-cut decks are open (§ 14id, § 14ie): 1,400 live rows under
    # each source's cut decide how far the cuts can drop, and the disk is what
    # is waiting on it (owner, 2026-10-11). Dealt out, it drops out on its own.
    # work waiting: todo/139 step 7 - whether the prefix student writes the
    # scene backlog's paragraphs (3.5 h of card against 46 h) is these cards'
    # call, since its subject TOST failed (§ 14iz) (owner, 2026-10-14).
    # Off 2026-10-16: 24 of 73 decided, 0.33 [0.22, 0.45], and the bar needed
    # 45 of the 68 cards left, so the rest would not have moved it
    (0, "ab:student", None, None, "todo/139: the vector's captioner against qwen3-vl, whole caption"),
    # work waiting: todo/139 - the 4B captioner is level on the subject at
    # 1.49x the 8B (probes/cheap_teacher.py); the whole caption is these
    # cards' call, behind the student's deck (owner, 2026-10-15). Off
    # 2026-10-16: passed, 25 of 43 decided, 0.58 [0.42, 0.73], and no card left
    # could have failed it
    (0, "ab:teacher4b", None, None, "todo/139: qwen3-vl 4B against the 8B, whole caption"),
    (200, "readgate", None, None, "the reject gate's cards, scored 1-5: what it retired, and what a lower cut would"),
    # Every label task the owner has is in this deck, whatever other page
    # also serves it: /label is the one place they go (owner, 2026-10-10).
    # todo/140's chips: every caption arm of § 14hy is read off them
    # (the judge edited three of the arms itself), and the deck's own query
    # serves the newest deal first, so entry 101's older chips follow them
    # here (owner, 2026-10-10). Entry 101's ruler: no noun had a human answer,
    # so no content tagger had a score (probes/content_chips.py).
    (190, "content", None, None, "is this noun in the image? the captions' and the content tagger's truth"),
    # todo/139's cards decide what `attrs` becomes.
    (180, "ab:caption", None, None, "todo/139: which of two captions describes the image better"),
    (170, "objj", None, None, "tap three times in each part of an object: the object tree's part labels"),
    (160, "objp", None, None, "how two pieces of a cut relate: the object tree's labels"),
    # entry 119's kill-gate, under the object tree's two decks as it is in
    # TODO.md: the parts model (days of card) waits on these 300 answers
    (155, "parts", None, None, "entry 119: is this what the cut-out part shows? three namers on trial"),
    (150, "gate", None, None, "entry 76's cohort: the gate's own yardstick"),
    (140, "again", None, None, "entry 100: dealt re-asks, the flip rate's sample"),
    # two dealt cohorts that are each a whole entry's yardstick and nothing
    # else (109: 500 cards decide whether the author merge ships; 103: 360
    # decide which style arm wins), in TODO rank order. They lived on their own
    # pages, which is why they sat unopened (entry 123).
    (130, "hand", None, None, "entry 109: did one artist draw both?"),
    (120, "style", None, None, "entry 103: which of two is closer in style"),
    # 300 cards dealt to /ab and never opened there (0 judged, 2026-10-10)
    (110, "ab:sheet", None, None, "a sheet captioned whole or by its cells: which text is better"),
    # two small cohorts that decide whether a stage gets built: whether a
    # scene answer is separable enough to train (bg), and whether a learned
    # subject mask - ToonOut's first, now its distilled student's - can be
    # trusted corpus-wide (fg). Ahead of the attrs four, whose best gain is
    # .0185 per 100 cards.
    (100, "bg", None, None, "canvas fill: scene or canvas on the image, then the strike"),
    (90, "fg", None, None, "a model's backdrop behind a main subject"),
    # entry 107's low-colour deck, the worklist's dither head and nothing behind
    # it: 100 cards decide the `dither.of` change, and as attrs:dither's head
    # they sat behind ~2,000 viewpoint cards (2026-10-01)
    (80, "worklist:dither", None, None, "entry 107: dither on 2-4 colour images"),
    # entry 39 wants ~100 more frame/different verdicts, and every answer also
    # releases a suspected duplicate to the captioners or keeps it held
    (70, "pair", None, None, "entry 39: a suspected duplicate - same drawing or not"),
    # flat, so priority 0 (§ 14ez): +.0000-.0005 per 100 cards. Kept rather
    # than deleted so the dashboard says why, and a re-read curve that climbs
    # again is one number.
    (0, "medium", "medium", 0, "flat: pixel AUC .958 -> .963, kind .453 -> .472 over 4x"),
    (0, "suspects", "reject", 0, "flat: AUC .982 -> .986 over 4x"),
    (0, "prefhi", "pref", 0, "flat: weighted macro F1 .535 -> .565 over 4x"),
    (1, "random", None, None, "the medium question on a uniform draw; never empty"),
    # the SEEN four, steepest first: gain per 100 cards now .0185, .0144,
    # .0075, .0048 (§ 14ez). `attrs:<a>` is the attrs deck focused on one.
    # Priority 0, so served only when asked for by name: entry 30 is low
    # priority (owner, 2026-10-04) and in front they held entry 76's 200
    # `:random` cards behind ~7,800 of theirs. Give them a number above
    # `random`'s once 76 has its cards.
    (0, "attrs:viewpoint", "viewpoint", 2439, "exact agreement .607 -> .665 over 4x its labels"),
    (0, "attrs:outline", "outline", 1501, "exact agreement .689 -> .716 over 4x its labels"),
    (0, "attrs:edges", "edges", 1956, "exact agreement .620 -> .658 over 4x its labels"),
    (0, "attrs:dither", "dither", 1934, "exact agreement .753 -> .791 over 4x its labels"),
)
QUEUE = tuple(sorted(QUEUE, key=lambda r: -r[0]))
assert len({r[0] for r in QUEUE if r[0]}) == sum(1 for r in QUEUE if r[0]), "two sub-decks share a priority"
# what the default deck serves, first to last
DECK = tuple(d for p, d, *_ in QUEUE if p)
# The chip decks: the card each draws from, and the prefix its verdicts carry.
CHIPS = {"tagconf": ("tagconf:card", "tagc:"), "content": ("content:card", "noun:"),
         "parts": ("parts:card", "part:")}


def have_counts():
    """{task: images a person answered}, what each target is compared against."""
    return answers.counts(dbmod.connect())


# The counts are 1-8s scans on a corpus under load, and the card fetch must
# not wait on them every twelve cards: they are the dashboard's progress line
# and five minutes stale is fine.
HAVE_TTL = 300
_have = {"at": 0.0, "n": {}}

# The personal-preference deck: one discrete score per image, written to
# `attributes` under `pref`. Deliberately *not* in `facets.ASKED` - it is a
# taste, not an attribute of the image, and nothing scores an instrument
# against it yet. `notpix` is the sixth answer, the same escape hatch the
# suspects deck has: an image that is not pixel art is not on this scale at
# all, and forcing a 1-5 onto it would teach the preference model the wrong
# thing. It still leaves the deck, which is why it writes a `pref` row.
PREF = ("1", "2", "3", "4", "5")
PREF_MEANS = {"1": "trash - rejected on sight, and this card retires it",
              "2": "weak - would not train on it",
              "3": "fine - ordinary, keep",
              "4": "good - the kind of thing I want more of",
              "5": "favourite - generate images like this"}

# The facet deck's stratification. A row sits in one cell per axis; the cell's
# entitlement is its quota share of the deck and its spend is the answers
# already in it, so `spend / entitlement` summed over the axes is how starved
# this row's neighbourhood is. Smallest first (docs/measured/attributes.md § 14av).
#
# Two quota rules, because the axes answer different questions. **Provenance
# axes get sqrt of the candidate count**: opengameart's 390k rows stay ahead of
# r/blender's 110 without taking 40% of every deck, which is what a corpus-level
# prevalence needs and what round-robin over `source` got wrong by a factor of
# six on `outline` (§ 14au). **Score and probe axes get a flat quota**: those
# cells exist to resolve P(answer | score), and a bin holding a million rows is
# no more informative there than one holding four hundred (§ 14aq).
#
# A NULL cell is never a free ride. Every expression names a cell for every row
# - 'ditherz' for "the detector scored zero", 'p?' for "no probe" - because a
# missing axis would otherwise subtract a term and make the row cheaper: 214 of
# 400 cards came back scoreless on the cut that used NULL.
BIN = ("CASE WHEN st.{c} > 0 THEN '{c}' || greatest(0, least(15,"
       " cast((log10(st.{c}) + 4) * 4 AS int))) ELSE '{c}z' END")
AXES = (("src", "coalesce(i.source, '?')", "sqrt"),
        ("pal", "'c' || least(15, cast(log(2.0, greatest(2, coalesce(i.true_colors,"
                " i.n_colors, 2))) AS int))", "sqrt"),
        ("bdi", BIN.format(c="dither"), "flat"),
        ("baa", BIN.format(c="aa"), "flat"),
        ("prb", "coalesce('p' || cast(pr.conf * 10 AS int), 'p?')", "flat"))
# The hash prefilter. The draw only ever serves QUEUE_N rows and orders by the
# same hash inside a cell anyway, so taking a fifth of the corpus costs nothing
# and is 5x off the five window sorts: 3.8s against 19s.
SLICE = 200000
# The hand-written override, read at the front of the attributes deck:
# `<image id><tab><attribute>` per line, in the order they are to be asked.
# `#` starts a comment. Set PAD_WORKLIST to point somewhere else.
WORKLIST = Path(os.environ.get("PAD_WORKLIST")
                or dbmod.STORE / "worklist.tsv")


@lru_cache(maxsize=4)
def _worklist(stamp):
    """The file parsed, keyed by (mtime, size) so an edit is picked up.

    `stamp is None` means there is no file, which is the normal state and not
    an error."""
    out = {}
    if stamp is None:
        return out
    for line in WORKLIST.read_text().splitlines():
        bits = line.split("#")[0].split()
        # a line naming an attribute nothing asks is skipped rather than
        # raised: the file is written by hand and by one-liners, and a typo
        # must not take the whole deck down mid-session.
        if len(bits) == 2 and bits[0].isdigit() and bits[1] in facets.ASKED:
            out.setdefault(int(bits[0]), []).append(bits[1])
    return out


def worklist():
    """{image_id: [attr, ...]} to ask first, in file order.

    The draw is a stratified sample over a million rows and a quota has no way
    to express "these 183, this question, now" - which is the one thing a
    person picking rows out by hand always wants. So the deck reads a list
    instead of growing a branch: the `edges@v2` images whose question changed
    under them (docs/measured/attributes.md § 14ap) are a file, and the next re-ask is
    another file rather than another special case in the SQL.

    Re-read whenever it changes, because a session runs for hours and whatever
    produced the list may write it again. Nothing has to remove a finished row:
    an entry drops out as soon as its attribute has an answer, so a spent list
    is an empty override rather than a stale one.
    """
    return _worklist(worklist_stamp())


def worklist_stamp():
    """The file's identity, or None. Also `label_queue`'s cache key: the draw
    is memoised per (mode, focus) and the head is computed inside it, so
    without this an edit is invisible until the cached 400 run short - which is
    hours, and the docstring above promises the opposite."""
    try:
        st = WORKLIST.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def worklist_head(focus=None):
    """The override's ids that still have a question left, in file order."""
    wl = worklist()
    if not wl:
        return []
    ids = list(wl)
    held = {}
    # live rows only, and their answers in one pass: a retired or mistyped id
    # would otherwise sit at the head of every fetch for the rest of the
    # session, handing back one card fewer each time and nothing to say why.
    for r in q("SELECT i.id, f.attr FROM images i LEFT JOIN image_facts f"
               " ON f.image_id = i.id AND f.source = 'human'"
               " WHERE i.state = 'live' AND i.id = ANY(?)", (ids,)):
        held.setdefault(r[0], set()).add(r[1])
    # `held` is keyed by every id the join found, so its keys are the live
    # ones: a retired id is filtered out and must be dropped, not treated as an
    # image holding no answers. It read as the latter, and 6 rejects out of the
    # first list sat at the head of every fetch handing back one card fewer.
    return [i for i, attrs in wl.items() if i in held
            and any(a not in held[i] for a in attrs
                    if not focus or a == focus)]


# ids with nothing left to ask about, answered in this process. label_queue()
# is one 1.5M-row scan, so it is cached for the process and this is what keeps
# the cached list honest. It is *not* "answered once": a card settles one
# question, and an image with four left has to come back or the queue would
# empty itself after one keystroke per image.
JUDGED = set()
# the decks with several cards an image, each its own fact (alias p) keyed by
# `source`: a pair of pieces (`objects.PAIR`), a crop of a join card
# (`objects.CARD_J`)
KEYED = ("objp", "objj")


def key_open(mode):
    """SQL: the keyed card p has no answer since it was dealt."""
    return ("NOT EXISTS (SELECT 1 FROM answers a WHERE a.image_id = p.image_id"
            f" AND a.task = 'f:{mode}:' || p.source AND a.at >= p.at)")


# Where entry 13's review queue starts. `notpix.FLOOR` (+0.049) is documented
# as a floor under any rule and catches 17% of real negatives; r/PixelArt sits
# at p50 -0.045 / p95 +0.002, so a queue at 0.000 catches 77% of them while
# flagging 6% of that source (docs/measured/embedder.md § 4e). It is a review queue and
# not a cutoff: what comes back from it is the precision the cutoff needs.
NOTPIX_QUEUE = 0.0


ROUND_AT = {}


def deal_round(cmd):
    """An answered-out deck deals its next round: `pad <cmd> --round`, for the
    medium deck. The suspects deck did too until its round loop was retired
    (todo/done/136); it serves the cards already dealt and then stays empty.

    Through gpu-job.sh rather than as a child: this server lives in its own
    scope, and `restart-browse.sh` would take a round down with it. The round
    locks and re-checks for unanswered cards itself, so asking twice is
    harmless; the ten minutes only stop a crashing round being relaunched on
    every poll of an empty queue.
    """
    import subprocess
    import sys

    if time.time() - ROUND_AT.get(cmd, 0.0) < 600:
        return
    ROUND_AT[cmd] = time.time()
    root = Path(__file__).parent.parent
    subprocess.Popen(
        [str(root / "gpu-job.sh"), f"{cmd}-round", "taskset", "-c", "8-19", "env",
         "PAD_DEVICE=cpu", "OMP_NUM_THREADS=12", sys.executable, "-m", "pad", cmd,
         "--round"], cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@lru_cache(maxsize=64)  # one entry per queue in the switch below, per focus, per epoch
def label_queue(mode="subject", focus=None, stamp=None, epoch=0):
    """Unjudged image ids, in the § 2c draw order, round-robin over sources.

    The same deterministic hash the montage sampling used
    (docs/measured/README.md, "Growing the hand-labelled set"), so labels written here
    extend the existing 826 instead of forming a second sample with its own
    weighting.

    Judged means "somebody answered *every* question about it": the view asks
    one thing per card, so an image with a verdict on two of its five captions
    still has three questions left and has to come back. Only a `no` on
    `is_pixel_art` takes a row out for good - nothing is arguing about the
    captions on a photograph. The count is over caption verdicts against the
    caption count, plus `human_medium`; a tag question rides along on an image
    the other two brought back rather than holding it in the queue on its own.

    Restricted to images carrying a third caption beyond the two every image
    has: a verdict on a row whose only proposals are florence2 and wd-tagger
    scores nothing anyone is arguing about, and the qwen3-vl pass is filling
    that in as it runs. That is a bias towards the slices entry 0 has reached,
    and it is the point.

    mode="members" is the subject queue restricted to non-representative
    members of a variant family - entry 17's question, which cannot be asked
    of the ruler as drawn: 102 of the 866 `opus` rows are in a family at all
    and 5 are members (docs/measured/duplicates.md § 13d), and manufacturing the arm
    costs 0.96s a row. It is the same draw and the same questions, so what it
    collects pools with everything else entry 14 gathers; all it changes is
    where the labels land.

    mode="attrs" is not that draw at all: it is the facet answer key, drawn by
    the AXES deficit above, and everything it writes is a stratum row. It used
    to be five decks - the § 2c one plus `?q=<facet>` plus two score-first
    sub-decks - and they are one query now.

    Both are preceded by `worklist()`, if there is one: an explicit list of
    (image, attribute) the deck asks before it draws anything.

    `focus` is that draw narrowed to one attribute (`?q=attrs&focus=edges`),
    which is the single-attribute deck back without a second query: the
    candidates become the rows lacking *that* answer, and the spend term counts
    *that* attribute's answers. Pooling was wrong the moment a column was
    short: an image answered on `dither` paid off its `edges` cell too, so the
    deck read a starved neighbourhood as fed and served it nothing.

    mode="notpix" is the other queue: worst-scoring first from `stats.notpix`,
    for entry 13. Deliberately *not* the § 2c draw - it is a different question
    ("is this pixel art at all", one `n` keystroke) asked of a deliberately
    biased sample, and mixing the two would poison the subject ruler with 400
    photographs. The third-caption restriction goes for the same reason:
    nothing in this queue is arguing about a caption.
    """
    if mode == "attrs":
        # The SEEN attributes' answer key (facets.ASKED), drawn by the deficit
        # over AXES above rather than by the § 2c hash. The hash draw is still
        # in here - it is the within-cell order - but the cells decide what gets
        # asked, because the § 2c draw is round-robin over `source` and that
        # spent 87% of the corpus's entitlement on 13% of it (§ 14au).
        #
        # **Every label this deck writes is a stratum row.** So was every label
        # the score-first and balanced sub-decks wrote; what changes is that
        # there is no unstratified deck left to pool with, and a corpus number
        # off these answers is the per-cell rate reweighted by the corpus
        # histogram, never the raw count. All five axes are stored columns, so
        # the stratum stays exactly reconstructible - that is the whole reason
        # the draw is allowed to be this opinionated.
        #
        # The four facets share one draw and one set of cells: the card asks
        # every question the image still lacks, because the cost of a label is
        # the decode and the look and not the keystroke, so their coverage moves
        # together and a per-attribute axis would buy resolution nothing spends.
        #
        # Three exclusions the subject ruler does not need: whole sheets, which
        # are provenance rather than a training unit and have no viewpoint of
        # their own; known non-pixel-art, which nothing here is arguing about;
        # and family members, because a recolour inherits its representative's
        # answers the way `variants.SHARED` already works.
        #
        # `notpix < 0` is the bottom 90% of that score: "anti-aliased" is
        # trivially true of a photograph, and 5 of the 12 first anti-aliased
        # answers were >20k colours. The gate takes 14% -> 5% unclear on `edges`
        # for 18% of the rows, and is deliberately not the is_pixel_art verdict,
        # which exists for 75 images.
        # One attribute or all four, in the two places the draw asks about
        # them: what counts as unanswered, and what counts as spent.
        only = f"'{focus}'" if focus else facets.ask_sql()
        cols = ", ".join(f"{e} {k}" for k, e, _ in AXES)
        frm = ("  FROM images i LEFT JOIN image_stats st ON st.image_id = i.id"
               "  LEFT JOIN image_facts pr ON pr.image_id = i.id"
               "   AND pr.attr = 'outline'")
        cand = (
            f"SELECT i.id id, {cols}{frm}"
            "  LEFT JOIN (SELECT image_id, count(*) n FROM image_facts"
            f"              WHERE source = 'human' AND attr IN ({only})"
            "               GROUP BY 1) a"
            "         ON a.image_id = i.id"
            " WHERE i.state = 'live' AND i.clean_path IS NOT NULL AND coalesce(i.sheet, 0) <= 0"
            "   AND coalesce(st.notpix, 1) < 0.0"
            f"  AND {variants.not_inherited('i')}"
            # ...minus what this row's group already answers (facets.SETTLED):
            # under a focus that is `0 < 1 - 1`, which drops the group from the
            # deck outright. An image of a settled group that carries a *hand*
            # answer to the settled attribute loses one question early, because
            # this counts it twice - 44 rows of 248,798, against a second count
            # subquery in a CTE referenced sixteen times.
            f"  AND coalesce(a.n, 0) < {1 if focus else len(facets.ASKED)}"
            f"      - ({facets.settled_sql('i.source', focus)})"
            "   AND NOT EXISTS (SELECT 1 FROM verdicts v WHERE v.image_id = i.id"
            "                    AND v.model = 'is_pixel_art' AND NOT v.ok)"
            f"  AND (i.id * 2654435761) % 1000003 < {SLICE}")
        lab = (f"SELECT i.id id, {cols}{frm}"
               "  JOIN image_facts a ON a.image_id = i.id AND a.source = 'human'"
               f" WHERE a.attr IN ({only}) AND a.value <> 'unclear'")
        # MATERIALIZED is load-bearing: `cand` is referenced sixteen times and
        # the planner inlines a CTE by default, re-running the whole scan for
        # each reference - 3.8s against minutes.
        cte = [f"cand AS MATERIALIZED ({cand})", f"lab AS MATERIALIZED ({lab})"]
        for k, _, w in AXES:
            e = "sqrt(count(*))" if w == "sqrt" else "1.0"
            cte += [f"q_{k} AS (SELECT {k} c, {e} e FROM cand GROUP BY 1)",
                    f"t_{k} AS (SELECT sum(e) s FROM q_{k})",
                    f"l_{k} AS (SELECT {k} c, count(*) n FROM lab GROUP BY 1)"]
        # `+ row_number()` is what keeps a cell level *within* one deck: on the
        # stored count alone every empty cell ties and the hash then serves them
        # in proportion to cell size, which is the unbiased draw again with
        # extra steps.
        need = " + ".join(
            f"(coalesce(l_{k}.n, 0) + row_number() OVER (PARTITION BY c.{k}"
            f"   ORDER BY (c.id * 2654435761) % 1000003)) * t_{k}.s / q_{k}.e"
            for k, _, _ in AXES)
        # CROSS JOIN t_{k}, spelled out: it is a one-row total and sqlite took
        # a bare `JOIN` with no ON as one. Postgres does not.
        joins = "".join(f" JOIN q_{k} ON q_{k}.c = c.{k} CROSS JOIN t_{k}"
                        f" LEFT JOIN l_{k} ON l_{k}.c = c.{k}" for k, _, _ in AXES)
        # the override first, the draw behind it. Not merged into the SQL: a
        # hand-picked row has no business competing with a quota, and keeping
        # the list out of the query is what lets it be a file somebody edits
        # while the deck is open.
        head = worklist_head(focus)
        drawn = [r[0] for r in q(
            "WITH " + ", ".join(cte)
            + f" SELECT id FROM (SELECT id, {need} k FROM cand c{joins}) _d"
            " ORDER BY k LIMIT ?", (QUEUE_N,))]
        return head + [i for i in drawn if i not in set(head)]
    if mode == "tags":
        # the tag count is read out of wd-tagger's own comma list rather than
        # from a table of tags, because there is no such table: the chips have
        # always split that one caption. Comparing it against the `tag:%`
        # verdict count is what "has a tag left to judge" means, and it is a
        # scalar per row instead of a split-and-compare in Python over 400 rows.
        return [r[0] for r in q(
            "WITH t AS (SELECT image_id, length(x) - length(replace(x, ',', '')) + 1 n"
            "             FROM (SELECT image_id, btrim(text, ' ,') x FROM captions"
            "                    WHERE model = 'wd-tagger') _x WHERE x <> '')"
            " SELECT i.id FROM images i JOIN t ON t.image_id = i.id"
            " WHERE i.state = 'live' AND i.clean_path IS NOT NULL"
            "   AND (SELECT count(*) FROM verdicts v WHERE v.image_id = i.id"
            "         AND v.model LIKE 'tag:%') < t.n"
            "   AND NOT EXISTS (SELECT 1 FROM verdicts v WHERE v.image_id = i.id"
            "                    AND v.model = 'is_pixel_art' AND NOT v.ok)"
            # the same § 2c draw as every other queue here, so per-tag precision
            # measured from this deck pools with the 450 verdicts entry 14's
            # labelling already produced as a side effect.
            " ORDER BY (i.id * 2654435761) % 1000003 LIMIT ?", (QUEUE_N,))]
    if mode in CHIPS:
        # entry 12's deck (probes/tag_confidence.py): chips drawn to fill
        # wd-tagger probability bands, below the stage's 0.35 cut as well; and
        # entry 101's (probes/content_chips.py), nouns. The cards are
        # materialised first, and the cast is `pad_json`: the 622k `outline`
        # rows are not JSON, and a bare `::jsonb` fails the scan. Pending is a
        # chip with no verdict, not a count: a noun typed in on the content
        # card is a verdict no chip asked for.
        attr, prefix = CHIPS[mode]
        return [r[0] for r in q(
            "WITH c AS MATERIALIZED (SELECT image_id, value, at FROM image_facts"
            "                         WHERE attr = ?)"
            " SELECT c.image_id FROM c JOIN images i ON i.id = c.image_id"
            " WHERE i.state = 'live' AND EXISTS (SELECT 1 FROM"
            "   jsonb_object_keys(pad_json(c.value)->'tags') k"
            "   WHERE NOT EXISTS (SELECT 1 FROM verdicts v WHERE v.image_id = c.image_id"
            "                      AND v.model = ? || k))"
            # the newest deal first: a deck dealt today is the one wanted now,
            # and entry 140's 200 cards sat interleaved with 288+ of entry
            # 101's still pending, past QUEUE_N
            " ORDER BY c.at::date DESC, (c.image_id * 2654435761) % 1000003 LIMIT ?",
            (attr, prefix, QUEUE_N))]
    if mode == "rejectlike":
        # entry 35: `pad reject-like`'s ranking, closest to a manual reject
        # first, minus what has an answer. Not a sample and not meant to be one:
        # the yardstick is precision at the top of exactly this order, so the
        # deck serves it in that order and nothing else.
        return [r[0] for r in q(
            "SELECT p.image_id FROM image_facts p JOIN images i ON i.id = p.image_id"
            " WHERE p.attr = 'reject_like' AND i.state = 'live'"
            "   AND NOT EXISTS (SELECT 1 FROM verdicts v"
            "   WHERE v.image_id = p.image_id AND v.model = 'reject_like')"
            " ORDER BY p.conf DESC LIMIT ?", (QUEUE_N,))]
    if mode == "suspects":
        # every round and `--certify` cohort, in the shuffled order each wrote
        # as `conf`; an image in two cohorts is one card, because one verdict
        # answers all of them
        ids = [r[0] for r in q(
            "SELECT p.image_id FROM image_facts p JOIN images i ON i.id = p.image_id"
            # same state filter, same reason, as the medium branch below: a
            # card whose image was retired by another path renders "0x0" and
            # could never leave the deck. 99 of the suspects backlog were that.
            " WHERE i.state = 'live' AND ((p.attr = 'reject_suspect' OR p.attr LIKE 'certify:%')"
            "   AND NOT EXISTS (SELECT 1 FROM verdicts v"
            "     WHERE v.image_id = p.image_id AND v.model = 'reject_suspect'))"
            # an old keep asked again (`suspects.draw_reask`), shuffled in by
            # its conf: a person asked for a few per session, not their own
            # deck. Answered once the log holds an answer given after the deal
            # - the key already had one, which is why it was dealt.
            "  OR (p.attr = 'reject_suspect:again' AND NOT EXISTS (SELECT 1 FROM answers a"
            "     WHERE a.image_id = p.image_id AND a.task = 'v:reject_suspect'"
            "       AND a.at >= p.at))"
            # the certification cohorts ahead of the round backlog: they are
            # what an entry's yardstick is read off, and the backlog is 13k
            # cards deep, so by `conf` alone a fresh cohort waits behind it
            " GROUP BY p.image_id"
            " ORDER BY bool_or(p.attr LIKE 'certify:%') DESC, min(p.conf) LIMIT ?",
            (QUEUE_N,))]
        return ids
    if mode in ("medium", "gate"):
        # `medium.next_round`'s cards, in the shuffled order it wrote as conf.
        # `gate` is entry 76's cohort split off as its own sub-deck rather than
        # ordered first inside this one: under DECK it has to outrank the
        # suspects backlog, and ordering cannot reach across two decks.
        only = " AND p.value LIKE '%:gate%'" if mode == "gate" else ""
        # Answered means `human_medium` is set, however it got set - the fit
        # reads that column, so an image a chip elsewhere named is not asked twice.
        ids = [r[0] for r in q(
            "SELECT p.image_id FROM image_facts p JOIN images i ON i.id = p.image_id"
            " WHERE p.attr = 'medium:card' AND i.human_medium IS NULL"
            # a card whose image has since been retired - by the gate, by a
            # dupe, or by the person pressing reject on the card itself, which
            # writes no `human_medium` - was dealt forever: 83 of one 210-card
            # deck, rendering "0x0" because a retired row is unmeasured.
            " AND i.state = 'live'" + only +
            " ORDER BY p.conf LIMIT ?", (QUEUE_N,))]
        if not ids and mode == "medium":
            deal_round("medium")
        return ids
    if mode == "again":
        # `pad reask --deal`'s cards, `reask:<task>`, in the shuffled order it
        # wrote as conf. No state filter: a re-ask is drawn from retired images
        # too (entry 100), and the point is to ask about them again.
        return [r[0] for r in q(
            "SELECT p.image_id FROM image_facts p WHERE p.attr LIKE 'reask:%%'"
            " AND NOT EXISTS (SELECT 1 FROM answers a WHERE a.image_id = p.image_id"
            "   AND a.task = substr(p.attr, 7) AND a.at >= p.at)"
            " GROUP BY p.image_id ORDER BY min(p.conf) LIMIT ?", (QUEUE_N,))]
    if mode == "readgate":
        # entry 96: a sample of what the v4 gate retired, per source and band,
        # scored on the pref scale - `pad reask --readgate` moved entry 76's
        # unanswered `gate:v4` cards here. Retired by construction, so no
        # state filter, and answered by any pref score given after the deal.
        return [r[0] for r in q(
            "SELECT p.image_id FROM image_facts p WHERE p.attr = 'readgate:card'"
            " AND NOT EXISTS (SELECT 1 FROM answers a WHERE a.image_id = p.image_id"
            "   AND a.task = 'f:pref' AND a.at >= p.at)"
            " ORDER BY p.conf LIMIT ?", (QUEUE_N,))]
    if mode in KEYED:
        # an image is in the deck while one of its pairs has no answer since
        # its deal; `label_items` puts the first such pair on the card
        return [r[0] for r in q(
            "SELECT p.image_id FROM image_facts p JOIN images i ON i.id = p.image_id"
            f" WHERE p.attr = '{mode}:card' AND i.state = 'live' AND {pg.gate_sql()} AND {key_open(mode)}"
            " GROUP BY p.image_id ORDER BY min(p.conf) LIMIT ?", (QUEUE_N,))]
    if mode in ("bg", "fg", "obj", "objb"):
        # `pad bg --deal` / `--deal-fg`'s cards, in the shuffled order it wrote
        # as conf. A bg card judged before `scene` was an answer holds a `v:bg`
        # answer instead: a right one is not asked twice, but a wrong one is,
        # because 16 of those 40 were a painted sky that `scene` now names.
        # Only an answer after the deal counts, so re-stamping a card's `at`
        # asks it again: entry 106's 18 owner-right, second-wrong cards,
        # re-read under the moon/window/halo clause added after the first read.
        # An object card is a training label, so only an image past the
        # captioners' gate is one: 2,552 of 3,002 were suspects' `reject` tier
        # (owner, 2026-10-07). bg and fg grade a detector, not the image.
        return [r[0] for r in q(
            "SELECT p.image_id FROM image_facts p JOIN images i ON i.id = p.image_id"
            " WHERE p.attr = ? AND i.state = 'live'"
            + (f" AND {pg.gate_sql()}" if mode in OBJ else "") +
            " AND NOT EXISTS (SELECT 1 FROM answers a WHERE a.image_id = p.image_id"
            "   AND ((a.task = ? AND a.at >= p.at) OR (a.task = ? AND a.value = 'true')))"
            " ORDER BY p.conf LIMIT ?", (mode + ":card", "f:" + mode, "v:" + mode, QUEUE_N))]
    if mode == "holdout":
        # the model search's test deck: fresh images, so live ones only
        return [r[0] for r in q(
            "SELECT p.image_id FROM image_facts p JOIN images i ON i.id = p.image_id"
            " WHERE p.attr = 'reject_suspect:holdout' AND i.state = 'live' AND NOT EXISTS (SELECT 1 FROM verdicts v"
            "   WHERE v.image_id = p.image_id AND v.model = 'reject_suspect:holdout')"
            " ORDER BY p.conf LIMIT ?", (QUEUE_N,))]
    if mode == "pref":
        # Uniform over live images, by rejection sampling on the id space: 4,000
        # random ids joined on the primary key is 7ms, where `ORDER BY random()`
        # over 4.75M rows is 6.5s - and every id being equally likely makes the
        # draw uniform over the live set, which is the whole point of a taste
        # sample. A fresh 400 every time the cached deck runs out, so the queue
        # refills itself without a reload.
        #
        # `member` rather than `not_inherited`: a recolour inherits its
        # representative's facets, but half the corpus is unsigned and
        # `not_inherited` excludes those too - which would have made the sample
        # a sample of the signed half.
        return [r[0] for r in q(
            "WITH p AS (SELECT DISTINCT (random() * (SELECT max(id) FROM images))"
            "                  ::bigint id FROM generate_series(1, 4000))"
            " SELECT i.id FROM p JOIN images i ON i.id = p.id"
            " WHERE i.state = 'live' AND i.clean_path IS NOT NULL"
            f"  AND NOT {variants.member('i')}"
            "   AND NOT EXISTS (SELECT 1 FROM image_facts a WHERE a.image_id = i.id"
            "                    AND a.attr = 'pref') LIMIT ?", (QUEUE_N,))]
    if mode == "prefhi":
        # `pad pref-deck`'s cards, highest predicted score first: the sample
        # above answers "what does the deck look like", this answers "where
        # are the 4s and 5s" - docs/measured/bookkeeping.md § 14el, weighted
        # ridge is the pick when the job is not missing them.
        return [r[0] for r in q(
            "SELECT p.image_id FROM image_facts p JOIN images i ON i.id = p.image_id"
            " WHERE p.attr = 'pref_pred' AND i.state = 'live'"
            "   AND NOT EXISTS (SELECT 1 FROM image_facts a WHERE a.image_id = p.image_id"
            "                    AND a.attr = 'pref')"
            " ORDER BY p.conf DESC LIMIT ?", (QUEUE_N,))]
    if mode == "random":
        # The fallback under DECK, so the deck never ends. The same uniform
        # rejection-sampling draw as `pref` above and for the same reason -
        # `ORDER BY random()` over 4.75M rows is 6.5s - asked the medium
        # question, which is the one thing every live image can answer and the
        # one the gate is built out of.
        return [r[0] for r in q(
            "WITH p AS (SELECT DISTINCT (random() * (SELECT max(id) FROM images))"
            "                  ::bigint id FROM generate_series(1, 4000))"
            " SELECT i.id FROM p JOIN images i ON i.id = p.id"
            " WHERE i.state = 'live' AND i.clean_path IS NOT NULL"
            "   AND i.human_medium IS NULL LIMIT ?", (QUEUE_N,))]
    if mode == "notpix":
        return [r[0] for r in q(
            "SELECT s.image_id FROM image_stats s JOIN images i ON i.id = s.image_id"
            " WHERE s.notpix >= ? AND i.state = 'live' AND i.clean_path IS NOT NULL"
            "   AND NOT EXISTS"
            "   (SELECT 1 FROM verdicts v WHERE v.image_id = s.image_id"
            "     AND v.model = 'is_pixel_art')"
            " ORDER BY s.notpix DESC LIMIT ?", (NOTPIX_QUEUE, QUEUE_N))]
    return [r[0] for r in q(
        "WITH multi AS (SELECT image_id, count(*) n FROM captions"
        "                WHERE model NOT LIKE 'gt-%'"
        "                GROUP BY image_id HAVING count(*) >= 3),"
        "     ans AS (SELECT image_id, count(*) n,"
        "                     count(*) FILTER (WHERE ok) ok FROM verdicts"
        "              WHERE model NOT LIKE 'tag:%' AND model <> 'is_pixel_art'"
        "                AND model NOT LIKE '%:notpix'"
        "              GROUP BY image_id),"
        # every verdict, tags included: a card answered is a card answered, and
        # the point of `warm` is not to show the image again today
        "     seen AS (SELECT image_id, max(at) at FROM verdicts GROUP BY image_id),"
        "     cand AS (SELECT i.id, coalesce(s.at, 'epoch') > ? warm,"
        "                     ROW_NUMBER() OVER (PARTITION BY i.source"
        "                       ORDER BY (i.id * 2654435761) % 1000003) rn"
        "                FROM images i JOIN multi m ON m.image_id = i.id"
        "                LEFT JOIN ans a ON a.image_id = i.id"
        "                LEFT JOIN seen s ON s.image_id = i.id"
        "               WHERE i.state = 'live' AND i.clean_path IS NOT NULL"
        + ("" if mode != "members" else f" AND {variants.member('i')}") +
        "                 AND (coalesce(a.n, 0) < m.n OR i.human_medium IS NULL"
        # every proposal called wrong and no typed subject is an image with no
        # label at all - the one thing this queue must not leave behind. The
        # correlated EXISTS is reached only for that handful (a.ok = 0 is false
        # the moment any caption was accepted), so it costs nothing per row.
        "                      OR (a.ok = 0 AND NOT EXISTS"
        "                          (SELECT 1 FROM captions c WHERE c.image_id = i.id"
        "                            AND c.model = 'gt-human')))"
        "                 AND NOT EXISTS"
        "                     (SELECT 1 FROM verdicts v WHERE v.image_id = i.id"
        "                       AND v.model = 'is_pixel_art' AND NOT v.ok))"
        # answered-today last. An image needs several visits to be done, but
        # the draw order is stable, so the ones just answered sat at the head of
        # the next queue too: a reload replayed the deck that was just judged,
        # only asking the other half of it. A day is long enough that a repeat
        # is a fresh look rather than the same card again.
        " SELECT id FROM cand ORDER BY warm, rn, id LIMIT ?",
        (utcnow() - datetime.timedelta(days=1), QUEUE_N))]


def mode_of(q):
    """A `?q=` value as a deck name, defaulting to the subject queue. Unknown
    names are not 404s and not their own deck: `?q=dither` outlived its sub-deck
    and went on serving a differently-drawn queue under a name nothing here
    recognised. Takes the string rather than `args` so it stays out of the
    reachability walk, which reads every function taking `args` as a view."""
    return q if q in MODES else "deck"


def focus_of(name):
    """`?focus=` as an attribute name, or None for the joint draw.

    Checked against `facets.ASKED` rather than trusted: it is interpolated into
    the deck's SQL (an `attr LIKE` and two `IN` lists), which a bound parameter
    cannot do inside a CTE built by name.
    """
    return name if name in facets.ASKED else None


def focus_need(focus, until):
    """What the override is waiting for: {attr, value, target, have, met}.

    A *per-value* target, because the shortage is a class and not a total:
    `edges` holds 67 `hard pixels` against 6 `anti-aliased`, so "300 more edges
    answers" would spend most of them re-confirming the majority class
    (docs/measured/attributes.md § 14al). `until=anti-aliased:100` says what the deck is
    actually for, and the moment it is met the focus lapses and the joint draw
    comes back on its own - an override nobody remembers to switch off is the
    stratification quietly disabled.

    No `until`, or one naming a value this attribute does not have, is a focus
    with no end but the control that set it. Not an error: `?focus=edges` alone
    is the single-attribute deck, which is the other half of what this is for.
    """
    if not focus:
        return None
    value, _, n = (until or "").rpartition(":")
    out = {"attr": focus, "value": None, "target": 0, "have": 0, "met": False}
    if value not in facets.values(focus) or not n.isdigit():
        return out
    have = q("SELECT count(*) FROM image_facts WHERE attr = ? AND value = ?"
             " AND source = 'human'", (focus, value))[0][0]
    return {**out, "value": value, "target": int(n), "have": have,
            "met": have >= int(n)}


def label_focus(focus, until):
    """(effective focus, what it is waiting for) for one request.

    Takes the two strings rather than `args` for `mode_of`'s reason: a function
    taking `args` is a view to the reachability walk, and this one renders
    nothing. `label_view` is what puts both controls in the filter bar.
    """
    need = focus_need(focus_of(focus), until)
    return (None if not need or need["met"] else need["attr"]), need


def queue_need():
    """[(priority, deck, task, have, target, why)], QUEUE with each task's
    count: the dashboard's line per sub-deck."""
    if time.time() - _have["at"] > HAVE_TTL:
        _have.update(at=time.time(), n=have_counts())
    return [(p, d, t, t and _have["n"].get(t, 0), n, why) for p, d, t, n, why in QUEUE]


def deck_items(n, skip):
    """DECK's sub-decks in priority order, each card tagged with the one it
    came from: the highest with cards fills the fetch and the next tops it up.
    Nothing else is consulted (see QUEUE)."""
    out, seen = [], set(skip)
    for name in DECK:
        if len(out) >= n:
            break
        mode, _, focus = name.partition(":")
        for it in label_items(n - len(out), seen, mode, focus or None):
            # the card asks the one attribute its sub-deck is for (`it.task`
            # in label.js), not every one the image lacks. A dealt re-ask
            # already names its own deck, which is the question it asks.
            it.setdefault("deck", mode)
            if focus and "reask" not in it:
                it["task"] = [focus]
            seen.add(it.get("key", it["id"]))
            out.append(it)
    return out


# A spent list is re-queried per queue and at most every REFRESH seconds, by
# bumping its epoch - `cache_clear()` here was global and unthrottled, so the
# default deck re-ran the SQL of all five dealt-out sub-decks ahead of
# `content` (and threw content's own list away) on every fetch: 8s a call,
# "queue empty" on the phone every few cards (2026-10-01). A deck dealt
# mid-session is now seen within REFRESH instead of at once. The re-query runs
# on a thread and the new list replaces the old only once it is built: each one
# is ~1s, and five in the request that noticed them is the same stall again.
REFRESH = 30
_epoch = {}


def queue_ids(mode, focus=None, fresh=False):
    k, stamp = (mode, focus), worklist_stamp()
    e, at = _epoch.get(k, (0, 0.0))
    if fresh and time.time() - at > REFRESH:
        _epoch[k] = (e, time.time())
        def build():
            label_queue(mode, focus, stamp, e + 1)
            _epoch[k] = (e + 1, time.time())
        threading.Thread(target=build, daemon=True).start()
    return label_queue(mode, focus, stamp, e)


def label_items(n=10, skip=(), mode="subject", focus=None):
    """The next `n` images to judge, with every proposal about each."""
    if mode == "deck":
        return deck_items(n, skip)
    if mode in ("hand", "style", "pair", "ab"):
        return multi_items(mode, n, skip, focus)
    if mode == "worklist":
        # the list alone, so the cohort ends when it is answered; the attrs
        # queue would carry on into its quota draw
        items = label_details([i for i in worklist_head(focus) if i not in skip][:n])
        for it in items:
            it["deck"] = "attrs"
        return items
    said = {}
    def take(fresh=False):
        ids = queue_ids(mode, focus, fresh)
        if mode in KEYED:
            # The pair is chosen before the cut to n, and past the cards in
            # hand. Chosen after it, the first n images of the cached list
            # were all the deck could see: answer them out and it read as
            # dealt out with 600 pairs open, and a pair in hand hid its
            # image's next one (2026-10-08). It also reads past JUDGED, which
            # holds images: the pairs dealt on cards just answered in `obj`
            # were all hidden by that answer.
            said.update((i, json.loads(v)) for i, v in q(
                "SELECT DISTINCT ON (p.image_id) p.image_id, p.value FROM image_facts p"
                f" WHERE p.attr = '{mode}:card' AND p.image_id = ANY(?) AND {key_open(mode)}"
                f" AND NOT ('{mode}:' || p.image_id || ':' || p.source = ANY(?))"
                " ORDER BY p.image_id, p.conf", (ids, [str(k) for k in skip])))
            return [i for i in ids if i in said and i not in HIDDEN][:n]
        return [i for i in ids if i not in JUDGED and i not in HIDDEN and i not in skip][:n]
    ids = take()
    if len(ids) < n:                      # the cached list is spent
        ids = take(fresh=True)
    if not ids and (fresh := queue_ids(mode, focus)):
        # Every queue's SQL already excludes what has been answered, and joins
        # against `images` - a row `retire` actually moved is gone from there,
        # so an id still offered here cannot legitimately be in JUDGED or
        # HIDDEN either: both are this process's memory, and a reject-then-undo
        # (JUDGED) or a `retire_family` match that missed the byte-for-byte set
        # (HIDDEN) leaves an entry behind. The deck then reads "queue empty"
        # over a card it simply cannot see, and the suspects round refuses to
        # deal because `pending()` disagrees - wedged until someone restarts
        # the server, with nothing saying why (one card of v23's did, 2026-09-12).
        JUDGED.difference_update(fresh)
        HIDDEN.difference_update(fresh)
        ids = take()
    items = label_details(ids)
    if mode == "random":
        # a random card asks the medium question and nothing else: it carries
        # no proposals worth judging and is not the subject ruler's draw
        for it in items:
            it["props"], it["tags"] = [], []
    if mode in CHIPS and ids:
        # the sampled chips replace the caption's: the question is the tagger
        # at a probability (or a noun), and the other proposals are not on this card
        ph = ",".join("?" * len(ids))
        cards = {i: json.loads(v) for i, v in q(
            "SELECT image_id, value FROM image_facts WHERE attr = ?"
            f" AND image_id IN ({ph})", [CHIPS[mode][0], *ids])}
        for it in items:
            c = cards.get(it["id"], {})
            it["tags"], it["props"] = list(c.get("tags", {})), []
            # a typed-noun card, for the images whose witnesses agree on no
            # noun at all (58 of the 300 cards): a "+ noun" button on a one-chip
            # card was never pressed, because nobody knows which nouns are
            # still to come. `merged` is the others' merge, not a witness.
            if mode == "content":
                n = Counter(w for m, s in c.get("cap", {}).items() if m != "merged" for w in s)
                n.update(w for w, p in c.get("wd", {}).items() if p >= 0.35)
                it["name"] = not any(k >= 2 for k in n.values())
    if mode == "suspects" and ids:
        # A re-ask rides in this deck and saves as any card does - it acts on
        # the resolved label (entry 100). Flagged for the log and nowhere
        # visible: the card renders as any fresh one, or it is not blind.
        again = {r[0] for r in q(
            "SELECT image_id FROM image_facts WHERE attr = 'reject_suspect:again'"
            " AND image_id = ANY(?)", (ids,))}
        for it in items:
            if it["id"] in again:
                it["reask"] = "again"
    if mode == "again" and ids:
        # the open re-ask only, by the queue's own test: an image dealt a
        # medium re-ask and later eight noun ones stayed queued on the nouns
        # but asked the answered medium question, forever (5 cards, 2026-10-04)
        task = dict(q("SELECT DISTINCT ON (image_id) image_id, substr(attr, 7)"
                      " FROM image_facts p WHERE attr LIKE 'reask:%%' AND image_id = ANY(?)"
                      " AND NOT EXISTS (SELECT 1 FROM answers a WHERE a.image_id = p.image_id"
                      "   AND a.task = substr(p.attr, 7) AND a.at >= p.at)"
                      " ORDER BY image_id, conf", (ids,)))
        items = [_strip(it, task[it["id"]], "again") for it in items if it["id"] in task]
        # entry 115's whole-card re-deal (probes/content_chips.py --reask): one
        # row per chip, and the card asks every one still owed at once - eight
        # one-chip visits to the same image would be answered from the first
        whole = {}
        for i, w in q("SELECT p.image_id, substr(p.attr, 14) FROM image_facts p"
                      " WHERE p.attr LIKE 'reask:v:noun:%%' AND p.image_id = ANY(?)"
                      "   AND NOT EXISTS (SELECT 1 FROM answers a WHERE a.image_id = p.image_id"
                      "   AND a.task = substr(p.attr, 7) AND a.at >= p.at) ORDER BY p.attr",
                      (ids,)):
            whole.setdefault(i, []).append(w)
        for it in items:
            if len(whole.get(it["id"], ())) > 1:
                it["tags"] = whole[it["id"]]
                for w in whole[it["id"]]:
                    it["answered"].pop("noun:" + w, None)
    if mode == "readgate":
        for it in items:
            it["deck"] = "readgate"
    if mode == "objj" and items:
        # SAM's decoder, loaded while the first card is looked at: the first tap otherwise waits 16 s for it
        from . import objects
        threading.Thread(target=objects._sam, args=("cpu",), daemon=True).start()
    if mode in KEYED:
        for it in items:
            it["bg"], it["props"], it["tags"] = said[it["id"]], [], []
            # keyed by pair, not image: label.js drops a card whose key it has
            # already answered, so on an image id the second pair of an image
            # never arrived - 29 of 371 pairs on 13 images sat open behind
            # "queue empty" (2026-10-07)
            it["key"] = f"{mode}:{it['id']}:{it['bg']['key']}"
    if mode in ("bg", "fg", *OBJ) and mode not in KEYED and ids:
        # what the deal said, for the card's caption; a bg overlay is recomputed
        # by /bg/<id>.png, so a changed detector is judged as it is now
        said = {i: json.loads(v) for i, v in q(
            "SELECT image_id, value FROM image_facts WHERE attr = ?"
            " AND image_id = ANY(?)", (mode + ":card", ids))}
        for it in items:
            it["bg"], it["props"], it["tags"] = said.get(it["id"]), [], []
        if mode in OBJ:
            # a sheet's card is up to 2.5 MB of PNG rendered on request - several
            # seconds a big card with the page waiting on it - so the next few
            # render now, while the owner grades the ones before them
            from . import objects
            head = q("SELECT id, clean_path FROM images WHERE id = ANY(?)", ([it["id"] for it in items[:8]],))
            threading.Thread(target=objects.warm, args=([tuple(r) for r in head], OBJ[mode]),
                             daemon=True).start()
    if mode in MIX or mode in ("attrs", "subject", "members"):
        items = _mix(items, mode, focus, skip)
    return items


# The task each deck's blind re-asks are drawn from (entry 100): the question
# its own cards ask, so a re-ask renders as a fresh card of the same deck.
# `attrs`, `subject` and `members` are in `_mix`, as their task depends on the
# focus and on PROPOSERS. Not `again` and `readgate`: they are re-asks already.
MIX = {"medium": ["medium"], "gate": ["medium"], "random": ["medium"],
       "notpix": ["medium"], "suspects": ["v:reject_suspect"],
       "rejectlike": ["v:reject_like"], "holdout": ["v:reject_suspect:holdout"],
       "pref": ["f:pref"], "prefhi": ["f:pref"], "tags": ["v:tag:%"],
       "tagconf": ["v:tagc:%"], "content": ["v:noun:%"]}
# which deck a dealt re-ask of a task is answered in
TASK_DECK = {"medium": "medium", "v:reject_suspect": "suspects",
             "v:reject_like": "rejectlike", "v:reject_suspect:holdout": "holdout",
             "f:pref": "pref"}


def _strip(it, task, why):
    """Card `it` asking only `task`, as a fresh card of its deck would. Every
    other answer the image holds stays marked answered, so the card has one
    question - the re-ask - and nothing else."""
    it = dict(it, reask=why, answered=dict(it["answered"]), attrs=dict(it["attrs"]))
    if task in TASK_DECK:
        it["deck"] = TASK_DECK[task]
        if task == "medium":
            it["medium"] = None
        if task.startswith("v:reject"):
            it["answered"] = {}
    elif task.startswith("f:"):
        it["deck"] = "attrs"
        it["attrs"].pop(task[2:], None)
        it["task"] = [task[2:]]
    elif task.startswith(("v:tag:", "v:tagc:", "v:noun:")):
        it["deck"] = {"tagc": "tagconf", "noun": "content"}.get(task.split(":")[1], "tags")
        it["answered"].pop(task[2:], None)
        it["tags"], it["props"] = [task.partition(":")[2].partition(":")[2]], []
    else:                               # a caption verdict
        m = task[2:]
        it["deck"] = "subject"
        it["props"] = [p for p in it["props"] if m in p["models"]]
        for p in it["props"]:
            for x in p["models"]:
                it["answered"].pop(x, None)
        it["tags"], it["gt"] = [], True
        it["medium"] = it["medium"] or "-"      # asked elsewhere, not on this card
    return it


def _mix(items, mode, focus, skip):
    """`items` with blind re-asks of the deck's own task added at random
    positions, Binomial(len(items), SHARE) of them (entry 100): the flip rate is
    then measured on the deck's own question, as it is being asked today."""
    import random
    k = sum(random.random() < answers.SHARE for _ in items)
    if not k:
        return items
    if mode == "attrs":
        tasks = [f"f:{focus}"] if focus else [f"f:{a}" for a in facets.ASKED]
    elif mode in ("subject", "members"):
        tasks = [f"v:{m}" for m in PROPOSERS]
    else:
        tasks = MIX[mode]
    keys = answers.draw(dbmod.connect(), tasks, k,
                        skip=[it["id"] for it in items] + [i for i in skip if isinstance(i, int)])
    by = {it["id"]: it for it in label_details([i for _, i in keys])}
    out = list(items)
    for task, i in keys:
        if i in by:
            it = _strip(by[i], task, "mix")
            if mode in ("random", "gate", "notpix", "prefhi"):
                it["deck"] = mode       # the same question, in this deck's words
            out.insert(random.randrange(len(out) + 1), it)
    return out


def multi_items(mode, n, skip, focus=None):
    """The cards of several images and one question: `hand` (two images),
    `style` (A, then B and C) and `pair` (a suspected duplicate and the image
    it is suspected of). One image is on many of them, so a card is known by
    `key`, and `imgs` is what it shows, in order."""
    from .browse_review import AB_DECKS, ab_rows, group_items, hand_items, style_items
    keys = {k for k in skip if isinstance(k, str)}
    if mode == "ab":
        # `?q=ab` alone is every deck, the caption one first
        out = [c for d in ([focus] if focus in AB_DECKS else sorted(AB_DECKS)) for c in ab_rows(n, keys, d)]
    elif mode == "hand":
        out = [{"id": c["a"], "key": "hand:" + c["key"], "a": c["a"], "b": c["b"],
                "imgs": [{"id": c[s], "src": f"/f/{c[s]}?clean=1", "more": c["more_" + s]}
                         for s in "ab"]}
               for c in hand_items(n, {k[5:] for k in keys if k.startswith("hand:")})]
    elif mode == "style":
        # A's id only: B and C's arms are what the deck scores, so no hint
        out = [{"id": c["id"], "key": f"style:{c['id']}",
                "imgs": [{"src": c[s], "tag": s.upper()} for s in "abc"]}
               for c in style_items(n, [int(k[6:]) for k in keys if k.startswith("style:")])]
    else:
        # a star split into pairs: one image against one, which a person reads
        # at a glance, where the 24-member grid had to be searched. A proved
        # copy or recolour is asked too, without its proof on the card: the
        # verdict is what `dupes.agreement` scores the proof against, so
        # writing the proof as the answer unseen would score it against itself.
        # Every star gives a card, so n + len(skip) stars always deal n.
        out = []
        for st in group_items(n + len(keys)):
            for m in st["members"]:
                k = f"pair:{st['seed']}|{m['id']}"
                if k not in keys:
                    out.append({"id": st["seed"], "key": k, "seed": st["seed"], "m": m["id"],
                                "auto": m["auto"],
                                "imgs": [{"id": st["seed"], "src": st["src"]},
                                         {"id": m["id"], "src": m["src"]}]})
    for it in out:
        it["deck"] = mode
    return out[:n]


def dealt(deck):
    """{have, target} for a dealt cohort whose size is known, so its row reads
    "120 / 500" and not "until dealt out"; {} for the rest."""
    from .browse_review import ab_left, hand_stats, style_stats
    if deck.startswith("ab:"):
        return ab_left(deck[3:])
    if deck == "hand":
        s = hand_stats()
        return {"have": s["n"], "target": s["total"]}
    if deck == "style":
        s = style_stats()
        return {"have": s["judged"], "target": s["total"]}
    if deck == "pair":
        # entry 39's yardstick: 150 frame/different pairs. Not the unjudged
        # edges - 653k of them, 5.7s to count, and no one deals those out
        return {"have": q("SELECT count(*) FROM pair_verdicts"
                          " WHERE kind IN ('frame', 'different')")[0][0], "target": 150}
    return {}


def multi_save(d):
    """One answer to a `multi_items` card, written where its old page wrote it."""
    from .browse_review import style_save, group_save
    mode, now = d["mode"], utcnow()
    if mode == "ab":
        from .browse_review import ab_pick
        return ab_pick(d["key"], d["value"])
    if mode == "style":
        style_save({"id": d["id"], "pick": d["value"]})
    elif mode == "hand":
        if d["value"] not in ("same", "different", "unsure"):
            raise ValueError(d["value"])
        with writer() as db:
            answers.record(db, "hand", int(d["a"]), d["value"], now, deck="hand",
                           other=int(d["b"]))
            db.commit()
    else:
        if d["value"] not in ("same", "different"):
            raise ValueError(d["value"])
        group_save({"seed": d["seed"], "members": [
            {"id": d["m"], "odd": d["value"] == "different", "auto": d.get("auto")}]})
    return True


def multi_undo(d):
    """Take back a `multi_items` answer: the newest one, as `_undo` does."""
    from .browse_review import STYLE_ANSWER, ab_pick
    if d["mode"] == "ab":
        ab_pick(d["key"])
        return d["id"]
    with writer() as db:
        if d["mode"] == "style":
            db.execute("DELETE FROM image_facts WHERE image_id = ? AND attr = ?"
                       " AND source = 'human'", (int(d["id"]), STYLE_ANSWER))
        elif d["mode"] == "hand":
            answers.undo(db, "hand", int(d["a"]), other=int(d["b"]))
        else:
            seed, m = int(d["seed"]), int(d["m"])
            _, after = answers.undo(db, "pair", min(seed, m), other=max(seed, m))
            if after != "frame":
                # group_save put a frame in the seed's `frames` group; it stays
                # if another frame verdict ties it to a member there
                db.execute("DELETE FROM membership x WHERE x.image_id = ? AND x.group_id IN"
                           " (SELECT g.id FROM groups g JOIN membership s ON s.group_id = g.id"
                           "  WHERE g.kind = 'frames' AND s.image_id = ?)"
                           " AND NOT EXISTS (SELECT 1 FROM pair_verdicts v JOIN membership o"
                           "  ON o.group_id = x.group_id AND o.image_id <> ?"
                           "  AND o.image_id IN (v.a_id, v.b_id)"
                           "  WHERE v.kind = 'frame' AND ? IN (v.a_id, v.b_id))",
                           (m, seed, m, m))
                # and a group that was only this pair is the seed alone now
                lone = [r[0] for r in db.execute(
                    "SELECT g.id FROM groups g JOIN membership s ON s.group_id = g.id"
                    " WHERE g.kind = 'frames' AND s.image_id = ? AND (SELECT count(*)"
                    "  FROM membership x WHERE x.group_id = g.id) = 1", (seed,)).fetchall()]
                if lone:
                    db.execute("DELETE FROM membership WHERE group_id = ANY(?)", (lone,))
                    db.execute("DELETE FROM groups WHERE id = ANY(?)", (lone,))
        db.commit()
    return d["id"]


def pair_png(id_, key):
    """/objp/<id>/<key>.png: one pair card (`objects.pair_png`)."""
    from . import objects
    row = q("SELECT clean_path FROM images WHERE id=?", (id_,))
    try:
        return row and row[0][0] and objects.pair_png(id_, row[0][0], key)
    except Exception:
        return None


def obj_join(body):
    """/obj/join: the pieces under the tapped points become one object in the
    card's fixed label (`objects.join`); no points drops the fix."""
    from . import objects
    if body.get("op"):      # a join card's gesture (`objects.edit`), on its own state
        row = q("SELECT clean_path FROM images WHERE id=?", (int(body["id"]),))
        return body["op"] in objects.OPS and objects.edit(int(body["id"]), body["op"], body.get("pts") or [], int(body["key"]),
                                                          row and row[0][0], int(body.get("alt") or 0))
    row = q("SELECT clean_path FROM images WHERE id=?", (int(body["id"]),))
    return bool(row) and objects.join(int(body["id"]), row[0][0], body.get("pts") or [])


def bg_png(id_, deck="bg", key=None):
    """/bg/<id>.png: the cleaned image and the same with what `bg.detect` calls
    background struck through, side by side - the whole of a bg card. /fg/
    strikes the model's backdrop (ToonOut, or the student since the second
    deal), stored when the card was dealt."""
    import io
    from . import bg
    row = q("SELECT clean_path, was_lossy, path FROM images WHERE id=?", (id_,))
    if not row or not row[0][0]:
        return None
    if deck in OBJ:
        from . import objects
        try:
            return objects.card_png(id_, row[0][0], OBJ[deck], key)
        except Exception:
            return None
    try:
        a = bg.open_rgba(row[0][0])
    except Exception:
        return None
    buf = io.BytesIO()
    mask = bg.fg_mask(id_) if deck == "fg" else bg.detect(a, bool(row[0][1]))[2]
    if mask is None:
        return None
    # The fg mask is the shape `clean_path` had when the card was dealt, and a
    # re-clean since can have moved it to the native grid: 3 of 150 cards
    # 404'd and showed a bare checker (8380507, 747x405 mask on a 126x69 file).
    # The original is usually the file it was made on; failing that, NEAREST.
    if mask.shape != a.shape[:2]:
        try:
            o = bg.open_rgba(row[0][2])
        except Exception:
            o = None
        if o is not None and o.shape[:2] == mask.shape:
            a = o
        else:
            from PIL import Image
            mask = bg.np.asarray(Image.fromarray(mask).resize(a.shape[1::-1], Image.NEAREST))
    bg.overlay(a, mask).save(buf, "PNG")
    return buf.getvalue()


def part_png(id_):
    """/part/<id>.png: the image and, beside it, the part entry 119's card asks
    about - `variants.crop` of the colours the card stored, so the owner sees
    exactly what the namers were shown (probes/parts_named.py)."""
    import io
    from PIL import Image
    from . import variants
    row = q("SELECT i.clean_path, f.value FROM images i JOIN image_facts f"
            " ON f.image_id = i.id AND f.attr = 'parts:card' WHERE i.id = ?", (id_,))
    try:
        whole = Image.open(row[0][0]).convert("RGBA")
        part = variants.crop(row[0][0], json.loads(row[0][1])["colours"])[0]
    except Exception:
        return None
    # an integer NEAREST factor, the largest that keeps the part inside the
    # image's own height and width: a 12px hand beside a 256px sheet is a dot
    k = max(1, min(whole.height // part.height, whole.width // part.width))
    part = part.resize((part.width * k, part.height * k), Image.NEAREST)
    gap = max(2, whole.width // 16)
    out = Image.new("RGBA", (whole.width + gap + part.width, max(whole.height, part.height)))
    out.paste(whole, (0, 0))
    out.paste(part, (whole.width + gap, 0))
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return buf.getvalue()


def label_details(ids):
    """Everything the /label view shows about `ids`, in that order."""
    if not ids:
        return []
    ids = list(ids)
    caps = {}
    for c in q("SELECT image_id, model, text FROM captions"
               " WHERE image_id = ANY(?) AND model NOT LIKE 'gt-%'", (ids,)):
        caps.setdefault(c[0], []).append((c[1], c[2]))
    # what the browser must not ask again. The queue hands back part-judged
    # images now, so this is what keeps a repeat on a *different* question.
    ans = {}
    for v in q("SELECT image_id, model, ok FROM verdicts WHERE image_id = ANY(?)",
               (ids,)):
        ans.setdefault(v[0], {})[v[1]] = v[2]
    # the fourth question is only asked where every proposal was called wrong,
    # so the browser needs the verdicts themselves, not just which models have
    # one - and it must not ask twice for a subject already typed.
    gt = {r[0] for r in q("SELECT image_id FROM captions WHERE model = 'gt-human'"
                          " AND image_id = ANY(?)", (ids,))}
    wl = worklist()
    attrs_held = {}
    for a in q("SELECT image_id, attr, value FROM image_facts"
               " WHERE source = 'human' AND image_id = ANY(?)", (ids,)):
        attrs_held.setdefault(a[0], {})[a[1]] = a[2]
    # the reject each candidate sits closest to, served by /r, which only
    # hands out paths a retired row names - so a fact row cannot choose a file
    like = {r[0]: {"src": "/r?size=512&path=" + urllib.parse.quote(r[1], safe=""),
                   "cos": r[2]}
            for r in q("SELECT image_id, value, conf FROM image_facts"
                       " WHERE attr = 'reject_like' AND image_id = ANY(?)", (ids,))}
    items = []
    for r in q("SELECT i.id, i.path, i.source, i.width, i.height, i.native_w,"
               " i.native_h, s.meta, s.artist_text, i.human_medium FROM images i"
               " LEFT JOIN image_side s ON s.image_id = i.id"
               " WHERE i.id = ANY(?)", (ids,)):
        meta = r["meta"] or {}
        title = r["artist_text"] or meta.get("title") or ""
        props = caps.get(r["id"], []) + ([("title", title)] if title.strip() else [])
        props.sort(key=lambda p: (PROPOSERS.index(p[0]) if p[0] in PROPOSERS
                                  else len(PROPOSERS), p[0]))
        # two sources that wrote the same words are one thing to read and one
        # decision: most scrapers stamp `description` with the title verbatim
        # (§ 7), and `dataset` is often that same string again. The verdict
        # still lands on every model behind the line.
        seen = {}
        for m, t in props:
            seen.setdefault(" ".join(t.lower().split()), []).append((m, t))
        # wd-tagger's line is a comma list, and it stays in `props` as a line
        # as well as coming back split: the two are different questions. The
        # line asks "does this name the subject", which is what bench.verdicts
        # scores; the chips ask which individual tags are wrong, which is the
        # per-tag precision entry 12 wants and could otherwise only get by
        # re-running the tagger for confidences (~3h of card).
        tags = [t.strip() for t in
                dict(caps.get(r["id"], [])).get("wd-tagger", "").split(",")]
        items.append({
            "id": r["id"], "source": r["source"],
            "size": f'{r["native_w"] or r["width"]}x{r["native_h"] or r["height"]}',
            "props": [{"models": [m for m, _ in g], "text": g[0][1]}
                      for g in seen.values()],
            "tags": [t for t in tags if t],
            "medium": r["human_medium"],
            "attrs": attrs_held.get(r["id"], {}),
            # not merged into `attrs`: a settled answer is the group's, not this
            # image's, and an explicit worklist entry still gets asked.
            "settled": facets.settled(r["source"]),
            # what the override asked for about this image, if anything: the
            # card asks that and skips the shuffle over what is missing.
            "task": wl.get(r["id"], []),
            "answered": ans.get(r["id"], {}),
            "gt": r["id"] in gt,
            # a rejected card's undo re-adds this file, under a new id
            "path": r["path"],
            "like": like.get(r["id"]),
        })
    # the id order of the IN clause is not the queue order, and the queue order
    # is the sample
    items.sort(key=lambda it: ids.index(it["id"]))
    return items


# One card's answer or undo at a time, record through settle. The server is
# threaded and record commits before settle moves the image, so a quick
# 2 -> undo -> 1 let the 1's settle read the row still rejected and do nothing,
# and then the 2's restore landed: 7 readgate cards answered 1 went live
# (2026-09-28).
SETTLE = threading.Lock()


def _answer(id_, now, writes, deck=None, act=True):
    """Log one card's answers and act on the first: [(task, value)], all
    stamped `now`, which is what lets `_undo` take the card back whole.

    Only the card's own question acts. A kind chip pressed beside a keep on a
    reject deck is a label, not a medium card: acting on it would retire the
    image the person just kept."""
    with SETTLE, writer() as db:
        got = [(t, *answers.record(db, t, id_, v, now, deck)) for t, v in writes]
        db.commit()
        if not got:
            return True
        task, before, after = got[0]
        if act:
            answers.settle(db, id_, task, before, after)
    return True


def _undo(id_, tasks=None):
    """Take back the newest card about `id_` among `tasks` (any, for None):
    every answer it wrote goes from the log, the keys re-resolve, and the
    image moves back if its resolved label now says so. The log row is
    deleted, not flagged - the owner's choice (2026-09-27)."""
    with SETTLE, writer() as db:
        at = db.execute("SELECT max(at) FROM answers WHERE image_id = ?"
                        " AND other_id IS NULL AND (?::text[] IS NULL OR task = ANY(?))",
                        (id_, tasks, tasks)).fetchone()[0]
        if at is None:
            return None
        keys = [r[0] for r in db.execute(
            "SELECT DISTINCT task FROM answers WHERE image_id = ? AND at = ?"
            " AND other_id IS NULL", (id_, at))]
        moved = [(t, *answers.undo(db, t, id_)) for t in keys]
        db.commit()
        for t, before, after in moved:
            answers.settle(db, id_, t, before, after)
    JUDGED.discard(id_)
    return id_


def reject_like_save(id_, keep, now, model="reject_like", notpix=False, medium=None,
                     deck=None):
    """Entry 35's one answer: keep, or reject into `rejects`.

    Both directions are an answer, because precision needs its denominator;
    and a reject is the real `retire_family`, not a flag - the deck is the
    grid's reject button with a keep beside it. The verdict stays under the id
    the image had, which `retire` deliberately leaves alone, so the rank and
    the answer outlive the retirement they caused (`notpix.reject_precision`).
    """
    # Not `is_pixel_art`: that verdict is a "stop asking" flag - the subject
    # and tags queues both exclude an image that holds it with ok = 0 - and
    # these are kept precisely because they are worth labelling. Its own
    # name records the category and changes nothing that already reads. The
    # kind chip, when the `p` press carried one, is what `medium.labels` reads.
    _answer(id_, now, [(f"v:{model}", str(bool(keep)).lower())]
            + ([(f"v:{model}:notpix", "false")] if notpix else [])
            + ([("medium", medium)] if notpix and medium else []), deck)
    JUDGED.add(id_)
    return True


def pref_save(id_, value, now, medium=None, deck="pref", reask=None):
    """One preference score, 1-5, or `notpix` for "not on this scale".

    The score is the row: a fact survives a retire (an id is forever, see
    ingest.retire), so a 1 keeps its label under the id it had while the image
    itself moves to `rejects` - which is what makes the trash tier readable
    later without re-asking. A 1 retires the family, the same action the
    suspects deck's `n` takes, and a 2-5 on a retired image restores it.
    """
    if value not in PREF and value != "notpix":
        return False
    if not reask:
        # which deck dealt the card: `pref` is uniform, `prefhi` the head's own
        # top picks, so a mix read off both is the head's taste, not the
        # corpus's (§ 14em). Its own attr and source rather than a new `source`
        # on the score, because a dozen readers key human answers on 'human'.
        # A re-ask keeps the deck that first dealt the image.
        with writer() as db:
            db.execute(pg.FACT, (id_, "pref_deck", "deck", deck, None, now))
            db.commit()
    # `notpix` writes the pair the suspects deck writes: the category, and the
    # kind chip if one was pressed. Not `is_pixel_art = 0`, which other queues
    # read as "stop asking about this image".
    _answer(id_, now, [("f:pref", value)]
            + ([("v:pref:notpix", "false")] if value == "notpix" else [])
            + ([("medium", medium)] if value == "notpix" and medium else []),
            reask or deck)
    JUDGED.add(id_)
    return True


def label_save(d):
    """Write one card's answers through the log (and the typed subject, when
    there is one)."""
    id_, now = int(d["id"]), utcnow()
    kind = d.get("medium")
    # a re-ask saves as a fresh card of its deck does, flagged for the log
    reask = d.get("reask") if d.get("reask") in ("again", "mix") else None
    # a random card is a medium card drawn differently; nothing below this line
    # needs to know where it came from
    if d.get("mode") in ("random", "gate"):
        d = dict(d, mode="medium")
    deck = d.get("mode")
    if deck in ("hand", "style", "pair", "ab"):
        return multi_save(d)
    if deck in ("prefhi", "readgate"):
        d = dict(d, mode="pref")
    if d.get("mode") == "medium" and kind:
        # The medium card acts as it labels (owner, 2026-09-21): "not pixel
        # art" is a person's answer, not a rule's, so it retires on the spot
        # instead of waiting for `retire_gate` to certify a bound over it - the
        # bound exists to license retiring the *unanswered* rest. The boundary
        # band and pixel art keep, and since entry 100 restore an image the
        # medium rule retired; bad pixel art goes out through the existing
        # `retire` action, which claims no medium about it.
        from .medium import PIXEL, fold     # module-level would cost every view numpy
        _answer(id_, now, [("medium", kind),
                           ("v:is_pixel_art", str(fold(kind) == PIXEL).lower())],
                reask or deck)
        JUDGED.add(id_)
        return True
    for mode, model in (("rejectlike", "reject_like"), ("suspects", "reject_suspect"),
                        ("holdout", "reject_suspect:holdout")):
        if d.get("mode") == mode:
            return reject_like_save(id_, bool(d.get("keep")), now, model,
                                    bool(d.get("notpix")), kind, reask or deck)
    if deck in KEYED:
        from . import objects
        # a pair is its own key, so two pairs of one image are two answers and
        # not a re-ask of each other
        if d.get("value") not in (objects.RELS if deck == "objp" else ("right", "merged", "missed", "mask")) or not q(
                "SELECT 1 FROM image_facts WHERE image_id = ? AND attr = ? AND source = ?", (id_, deck + ":card", d.get("pair"))):
            return False
        _answer(id_, now, [(f"f:{deck}:{d['pair']}", d["value"])], reask or deck, act=False)
        # not JUDGED: that hides the image, and its other pairs with it
        return True
    if deck in ("bg", "fg", *OBJ):
        # three answers, so a fact and not a verdict: right, wrong, and the
        # one that is neither - `scene` (the fill is a painted sky) on bg,
        # `nosubject` on fg, where there is no main subject to be behind;
        # obj's wrongs say which way, merged or split, or that the mask was
        _answer(id_, now, [(f"f:{deck}", d.get("value"))], reask or deck, act=False)
        JUDGED.add(id_)
        return True
    if d.get("mode") == "pref":
        return pref_save(id_, d.get("value"), now, medium=kind, deck=deck, reask=reask)
    with writer() as db:
        wrong = set(d.get("wrong") or [])
        # one value per image, not a verdict per class: "what is this" has one
        # answer. It also settles is_pixel_art below, so the two cannot disagree.
        klass = d.get("medium")
        if d.get("attr"):
            # one key per (image, attribute); a second answer is a re-ask,
            # and the store row is what the log resolves to
            _answer(id_, now, [(f"f:{d['attr']}", d["value"])]
                    + ([("medium", klass)] if klass else []), reask, act=False)
            # An early return here would skip the JUDGED bookkeeping at the
            # bottom, which is what keeps the 400-id cached queue honest. Without
            # it `label_items` never sees the list run short, never clears the
            # cache, and hands back the same twelve answered images forever: the
            # deck reads "queue empty" after about one image's worth of cards,
            # with 400k left to ask about.
            # the facet deck asks every question the image lacks, so its card
            # is done only when all of them are answered. When a deck asked one
            # attribute this had to be special-cased or the 400-id cached queue
            # handed the same twelve images back forever - the bug the comment
            # above is about, arriving by another door.
            # ...and under a focus the card *is* the image: the deck only
            # serves rows lacking that one attribute, so an image still missing
            # the other three has nothing left to ask here. Judged by the
            # all-four rule it would stay out of JUDGED, the cached 400 would
            # never run short, and the same twelve images would come back -
            # the bug above, arriving by a third door.
            held = {r[0] for r in db.execute(
                "SELECT attr FROM image_facts WHERE image_id=?"
                " AND source='human'", (id_,))}
            task = worklist().get(id_)
            # a settled attribute is never asked, so it can never be held:
            # counting it as outstanding leaves the row out of JUDGED forever
            # and the cached 400 hands back the same twelve images - the bug the
            # comments above are about, arriving by a fourth door.
            src = db.execute("SELECT source FROM images WHERE id=?",
                             (id_,)).fetchone()
            need = len(facets.ASKED) - len(facets.settled(src[0] if src else ""))
            done = (all(a in held for a in task) if task
                    else bool(d.get("focus"))
                    or len(held & set(facets.ASKED)) >= need)
            JUDGED.add(id_) if done else JUDGED.discard(id_)
            return True
        if d.get("mode") in ("notpix", "medium"):
            # one verdict and only one - the medium deck included, which is
            # drawn where a model is unsure and is no ruler sample either. `enter` here means "yes, this is pixel art"
            # rather than "those captions are right": the review band is drawn
            # worst-score-first and a caption verdict from it would go straight
            # into the ruler entry 14 is building out of a sample chosen to be
            # unrepresentative. Both directions are written because precision needs
            # a denominator, not just the negatives.
            rows = [(id_, "is_pixel_art",
                     not (d.get("notpix") or (klass and klass != "pixel art")),
                     now)]
        else:
            rows = [(id_, m, m not in wrong, now) for m in (d.get("shown") or [])]
            # untouched is right, which is the whole reason the chips are cheap to
            # work: a tag row costs a tap only when the tagger is wrong. Written
            # only from the subject queue - the notpix band is drawn worst-score
            # first, so asserting a photograph's twelve tags correct because nobody
            # tapped them would be inventing a precision number, not measuring one.
            badtags = set(d.get("badtags") or [])
            # `tagc:` for entry 12's deck: its chips reach below the stage's cut,
            # and as `tag:` a 0.08 tag judged wrong would read in
            # bench.tag_precision as a shipped tag's precision falling
            # `noun:` for entry 101's: a noun, not a wd tag at all
            prefix = CHIPS.get(d.get("mode"), (None, "tag:"))[1]
            rows += [(id_, prefix + t, t not in badtags, now)
                     for t in (d.get("tags") or [])]
            if d.get("notpix") or (klass and klass != "pixel art"):
                rows.append((id_, "is_pixel_art", False, now))
            elif klass:
                rows.append((id_, "is_pixel_art", True, now))
        # Not acted on: the subject and notpix cards never retired on the
        # medium they carry, and the medium deck is what does (above).
        _answer(id_, now, ([("medium", klass)] if klass else [])
                + [(f"v:{m}", str(bool(ok)).lower()) for _, m, ok, _ in rows],
                reask, act=False)
        text = (d.get("text") or "").strip()
        if text:
            db.execute(pg.CAPTION, (id_, "gt-human", text, now))
        db.commit()
        # the same predicate label_queue() selects on, asked of one row
        done = db.execute(
            "SELECT (SELECT count(*) FROM verdicts WHERE image_id=?"
            "         AND model NOT LIKE 'tag:%' AND model <> 'is_pixel_art'"
            # `<model>:notpix` rides along with a keep and is not a caption
            # answered: counting it would halve the captions these images owe
            # the ruler, and they are kept precisely to go on labelling them.
            "         AND model NOT LIKE '%:notpix')"
            "       >= (SELECT count(*) FROM captions WHERE image_id=?"
            "            AND model NOT LIKE 'gt-%')"
            "   AND (SELECT human_medium FROM images WHERE id=?) IS NOT NULL"
            "   AND (coalesce((SELECT count(*) FILTER (WHERE ok) FROM verdicts"
            "                   WHERE image_id=?"
            "                   AND model NOT LIKE 'tag:%'"
            "                   AND model NOT LIKE '%:notpix'"
            "                   AND model <> 'is_pixel_art'), 1) > 0"
            "     OR EXISTS (SELECT 1 FROM captions WHERE image_id=?"
            "                 AND model = 'gt-human'))",
            (id_,) * 5).fetchone()[0]
        # the tags deck writes no caption verdict, so `done` above is false for
        # every one of its cards. Its own predicate is the one label_queue()
        # selects on - no tag left unjudged - and without it the 400-id cache
        # never sees the list run short. See the attribute branch above for the
        # shape of that bug.
        if d.get("mode") == "tags":
            done = (db.execute(
                "SELECT (SELECT length(btrim(text, ' ,'))"
                "         - length(replace(btrim(text, ' ,'), ',', '')) + 1"
                "         FROM captions WHERE image_id=? AND model='wd-tagger')"
                "       - (SELECT count(*) FROM verdicts WHERE image_id=?"
                "           AND model LIKE 'tag:%')",
                (id_, id_)).fetchone()[0] or 0) <= 0
        if d.get("mode") in CHIPS:
            attr, prefix = CHIPS[d["mode"]]
            done = not db.execute(
                "SELECT EXISTS (SELECT 1 FROM jsonb_object_keys(pad_json("
                "     (SELECT value FROM image_facts WHERE image_id = ? AND attr = ?))->'tags') k"
                "   WHERE NOT EXISTS (SELECT 1 FROM verdicts WHERE image_id = ?"
                "                      AND model = ? || k))",
                (id_, attr, id_, prefix)).fetchone()[0]
        JUDGED.add(id_) if (done or d.get("mode") in ("notpix", "medium")) else JUDGED.discard(id_)
        return True


def label_undo(id_, models=None, path=None):
    """Take back one card - the newest answer among the ones `models` names
    (`written()` in label.js), with everything that card wrote beside it: a
    kind chip, a `:notpix` flag. No models is everything about the image.

    One card writes one question's answers, so undo has to be that narrow:
    undoing an image wholesale would silently discard the four answers given
    before it. `path` is no longer needed - the image moves back because its
    resolved label says so (`answers.settle`), not because the client asked.
    """
    id_ = int(id_)
    models = list(models or [])
    tasks = [f"f:{m[5:]}" if m.startswith("attr:") else f"v:{m}"
             for m in models if m != "gt-human"]
    if not models or "gt-human" in models:  # the typed subject is a caption row
        with writer() as db:
            db.execute("DELETE FROM captions WHERE image_id=? AND model='gt-human'", (id_,))
            db.commit()
    if tasks:
        _undo(id_, tasks)
    elif not models:
        while _undo(id_) is not None:
            pass
    if "attr:pref" in models:
        with writer() as db:
            # the deck that dealt a score goes with the last score
            db.execute("DELETE FROM image_facts WHERE image_id = ? AND attr = 'pref_deck'"
                       " AND NOT EXISTS (SELECT 1 FROM answers WHERE image_id = ?"
                       "   AND task = 'f:pref')", (id_, id_))
            db.commit()
    JUDGED.discard(id_)
    return id_


# Entry 14's bar: the ruler is the limiting instrument at +/-0.035, which is the
# size of every difference this backlog argues about, and +/-0.022 is what
# roughly 2,000 verdicts buys. Read here rather than left to arithmetic on the
# page, because "how many more" is the only question a labelling session asks.
CI_TARGET = 0.022


def label_stats(focus=None, until="", mode="subject"):
    """The live tally: per-model human accuracy, and how much ruler exists.

    `focus`/`until` ride along so the override's progress updates on the same
    five-answer beat as everything else: "am I done yet" is the one question a
    session under a target asks, and it is a count, not a bench pass.
    """
    from . import bench
    db = dbmod.connect()
    n = db.execute("SELECT count(DISTINCT image_id) FROM verdicts").fetchone()[0]
    gt = db.execute("SELECT count(*) FROM captions WHERE model IN"
                    " ('gt-opus','gt-human')").fetchone()[0]
    from . import medium, notpix, suspects
    return {"images": n, "gt": gt, "focus": focus_need(focus_of(focus), until),
            "worklist": len(worklist_head(label_focus(focus, until)[0])),
            # entry 99: where each sub-deck of the one deck stands against its target
            "queue": ([{"pri": p, "deck": d, "have": h, "target": t, "why": w} | dealt(d)
                       for p, d, _, h, t, w in queue_need()] if mode == "deck" else []),
            "attrs": [{"attr": a, "value": v, "n": k} for a, v, k in db.execute(
                # the length bound is idx_facts_human's predicate: without it
                # this is a scan of 71M rows (0.97s against 19ms)
                "SELECT attr, value, count(*) FROM image_facts"
                " WHERE source = 'human' AND length(value) <= 200"
                " GROUP BY 1, 2 ORDER BY 1, 3 DESC")],
            # `left` is entry 14's "am I done yet", the same question /pairs
            # answers for its proved relations: at a fixed accuracy a Wald half-
            # width falls as 1/sqrt(n), so reaching CI_TARGET costs
            # n*(ci/target)^2 verdicts *of this model*. An estimate, and the
            # only kind available - the accuracy it is computed at is itself
            # what is being measured.
            "target": CI_TARGET,
            "models": [{"model": m, "acc": a, "ci": c, "n": k,
                        "left": max(0, math.ceil(k * (c / CI_TARGET) ** 2) - k)}
                       for m, a, c, k in bench.verdicts(db)],
            # entry 13's whole point: the precision of the notpix ranking at
            # each candidate cutoff, updating as the queue is worked.
            "notpix": [{"at": c, "n": k, "neg": g, "prec": pr}
                       for c, k, g, pr in notpix.precision(db)],
            # entry 35's: of the top k of the reject-like ranking, how many a
            # person rejected, with the exact interval. Only for that deck:
            # every deck polls this on its five-answer beat, and the query
            # scans `image_facts`, whose key leads with the image and not the
            # attribute, so the subject ruler would pay it thirty times a minute
            # for a table it never shows.
            "rejectlike": ([{"k": f"top {k}", "n": n, "neg": g, "lo": lo, "hi": hi}
                            for k, n, g, lo, hi in notpix.reject_precision(db)]
                           if mode == "rejectlike" else
                           # a pilot read per axis:side, not a certification
                           [{"k": s, "n": n, "neg": g, "lo": lo, "hi": hi}
                            for s, n, g, lo, hi in suspects.tally(db)]
                           if mode in ("suspects", "deck") else []),
            # What a round counts, which is not what the deck can show:
            # `medium.next_round` will not deal while this is above zero, so
            # an empty deck with a pending card is a stall and must say so.
            "pending": (suspects.pending(db) if mode == "suspects" else
                        medium.pending(db) if mode == "medium" else 0),
            "medium": ([{"k": s, "n": n, "other": o, "right": r}
                        for s, n, o, r in medium.tally(db)]
                       if mode in ("medium", "deck") else []),
            # entry 100's number: newest answer against the one before it
            "flips": ([{"task": t, "n": n, "flip": k, "lo": lo, "hi": hi, "dirs": d}
                       for t, n, k, lo, hi, d in answers.flips(db)]
                      if mode in ("again", "deck") else []),
            # entry 96's read so far, per `gate:v4:<source>:<band>`
            "readgate": ([{"k": k, "n": n, "good": g, "one": o} for k, n, g, o in db.execute(
                "SELECT pad_json(p.value)->>'stratum', count(*),"
                " count(*) FILTER (WHERE f.value IN ('4', '5')),"
                " count(*) FILTER (WHERE f.value = '1')"
                " FROM image_facts p JOIN image_facts f ON f.image_id = p.image_id"
                "  AND f.attr = 'pref' AND f.source = 'human' AND f.value <> 'notpix'"
                " WHERE p.attr = 'readgate:card' GROUP BY 1 ORDER BY 1")]
                         if mode == "readgate" else []),
            # a count and never a rate: the rate is the test, read once at the end
            "holdout": (list(db.execute(
                "SELECT count(v.ok), count(*) FROM image_facts p LEFT JOIN verdicts v"
                " ON v.image_id = p.image_id AND v.model = p.attr"
                " WHERE p.attr = 'reject_suspect:holdout'").fetchone())
                        if mode == "holdout" else None),
            "tags": bench.tag_precision(db),
            "media": [{"medium": m, "n": k} for m, k in db.execute(
                "SELECT human_medium, count(*) FROM images WHERE human_medium"
                " IS NOT NULL GROUP BY 1 ORDER BY 2 DESC")]}




# Every keystroke the deck takes. The buttons are drawn per card by label.js
# `layout()` and each prints its key, so every action here also has a button -
# skip, undo, reject and focus in the strip above the image, the rest among the
# answers of the one card kind they apply to. Nothing is keys-only, and no card
# shows a button it cannot take.
KEYS = {"s": "skip", "X": "retire", "u": "undo", "p": "notpix",
        "n": "no", "y": "yes", "Enter": "yes", "f": "full"}


def label_view(mode="subject", focus="", until=""):
    # One dimension, three values (medium.VALUES): the gate is a P(pixel art)
    # threshold, so this is the question it is actually built out of, and the
    # boundary band gets a name instead of being split across two classes as
    # noise. `attrs.MEDIA`'s nine are still what the kind head trains on - the
    # answers already given keep their value, `medium.fold` reads them.
    from .medium import VALUES, TRUE, PIXEL, NOTPIX, BORDER
    media = json.dumps(VALUES)
    means = json.dumps({
        TRUE: "clearly pixel art, no doubt about it - the pixel art the gate "
              "must not lose",
        PIXEL: "a visible grid of hand-placed pixels, including the hard calls "
               "at its edge - pixelated digital drawings. Kept, but the gate "
               "may lose these",
        NOTPIX: "anything else - painting, 3d, photo, UI, lineart, vector",
        BORDER: "between the two: pixel-ish digital art, an anime piece close "
                "to a grid, a clean upscale. This band is the answer, not a "
                "failure to decide."})
    glossary = (
        "<p>One question, one dimension. <b>not pixel art</b> and "
        "<b>borderline</b> also reject the image - it is a person's answer, so "
        "it acts. <b>true pixel art</b> and <b>pixel art</b> keep it. The small <b>reject</b> throws out bad "
        "pixel art without claiming it is not pixel art.</p><dl>"
        + "".join(f"<dt><b>{e(k)}</b></dt><dd>{e(v)}</dd>"
                  for k, v in json.loads(means).items()) + "</dl>")
    asked = json.dumps(facets.ASKED)
    live, need = label_focus(focus, until)
    here = "/label" if mode == "deck" else f"/label?q={mode}"
    keys = json.dumps(KEYS)
    # the queue switch lives here rather than in the top bar: it is a property
    # of this view's work, and `?q=notpix` was previously a url you had to know
    queues = "".join(
        f'<a href="{u}" class="{"on" if u == here else ""}">{n}</a>'
        for u, n in (("/label", "everything, in priority order"),
                     ("/label?q=subject", "subject ruler"),
                     ("/label?q=attrs", "attributes"),
                     ("/label?q=members", "recolour members"),
                     ("/label?q=tags", "tags"),
                     ("/label?q=notpix", "is it pixel art?"),
                     ("/label?q=medium", "which medium?"),
                     ("/label?q=gate", "the gate's cards"),
                     ("/label?q=rejectlike", "like a reject?"),
                     ("/label?q=suspects", "reject suspects"),
                     ("/label?q=readgate", "what the v4 gate retired"),
                     ("/label?q=again", "re-asks"),
                     ("/label?q=holdout", "suspects test deck"),
                     ("/label?q=bg", "background detector"),
                     ("/label?q=fg", "subject vs backdrop"),
                     ("/label?q=obj", "objects"),
                     ("/label?q=objb", "objects, second cut"),
                     ("/label?q=objj", "objects, tap the parts"),
                     ("/label?q=objp", "objects, pairs"),
                     ("/label?q=tagconf", "tag confidence"),
                     ("/label?q=content", "is this noun in it?"),
                     ("/label?q=parts", "name the cut-out part"),
                     ("/label?q=hand", "same artist?"),
                     ("/label?q=style", "closer in style?"),
                     ("/label?q=pair", "same drawing?"),
                     ("/label?q=pref", "my score 1-5"),
                     ("/label?q=prefhi", "my score, ranked")))
    # One deck is the page now; these stay as links inside a closed <details>
    # so a single sub-deck can still be pulled up to inspect or finish, and so
    # every `?q=` this view branches on keeps the control
    # tests/test_browse_reachable.py walks the source for.
    queues = (f'<details class="advanced"><summary>one deck at a time</summary>'
              f'<span class="seg scroll">{queues}</span></details>')
    # The override, as controls rather than as a url you have to know: `focus`
    # narrows the deck to one attribute and `until` says when that stops. Both
    # are one <form>, so the bar is the only way to set them and the walk in
    # tests/test_browse_reachable.py sees the names it needs.
    #
    # The value list belongs to the attribute (`edges` has four, `dither`
    # three), so it is rebuilt in the browser from ASKED, which this page
    # already holds; the two halves are combined into the single `until`
    # parameter on submit rather than being two parameters that only mean
    # anything together.
    vals = "".join(f'<option value="{e(v)}"{" selected" if need and v == need["value"] else ""}>'
                   f"{e(v)}</option>"
                   for v in facets.values(live or "edges"))
    attrs_opts = "".join(
        f'<option value="{e(a)}"{" selected" if a == live else ""}>{e(a)}</option>'
        for a in facets.ASKED)
    focus_bar = f"""<form class="f wide" id="focusform">
    <input type="hidden" name="q" value="attrs">
    <span>focus</span>
    <span class="segbits">
      <select name="focus"><option value="">all four</option>{attrs_opts}</select>
      <span class="sub">until</span>
      <select id="uv"><option value="">no target</option>{vals}</select>
      <input id="un" type="number" min="1" step="10"
             value="{(need and need['target']) or 100}">
      <!-- what `apply` writes; also what names `until` to the reachability
           walk in tests/test_browse_reachable.py -->
      <input type="hidden" name="until" value="{e(until)}">
      <button type="button" class="btn" data-act="focus">apply</button>
    </span></form>""" if mode == "attrs" else ""
    body = f"""<div class="filters lbar">
  <span class="f wide">{queues}</span>
  <span class="seg" id="which">
    <button data-src="clean" class="on">cleaned</button>
    <button data-src="orig">original</button></span>
  {focus_bar}
  {'<span id="focusbar" class="sub"></span>' if mode == "attrs" else ""}
</div>
<div class="announce" id="announce" hidden><div class="card">
  <div class="chiplab">new question</div><h2 id="annq"></h2>
  <p class="sub" id="annh"></p><p class="sub">any key, or tap, to start</p></div></div>
<!-- One card: the strip, the question, the image, the answers. A column on a
     phone; on a wide screen the image takes the left and the rest stacks
     beside it. `body.focus` lifts it over the page, a screen tall. -->
<div class="deck" id="deck">
  <div class="dtop">
    <button class="bb mini" data-act="undo">&#8630; undo<small>u</small></button>
    <span id="bar" class="sub">loading&hellip;</span>
    <button class="bb mini" data-act="skip">skip<small>s</small></button>
    <button class="bb mini danger" data-act="retire" id="retire">reject<small>X</small></button>
    <button class="bb mini fs" data-act="full" title="focus mode"><small>f</small></button>
  </div>
  <div id="ask"></div>
  <div class="pane" id="pane"><div id="shot"></div><div id="loupe"></div><div id="ghost"></div></div>
  <div id="answers"></div>
</div>
<div class="sub" id="meta"></div>
<details class="more"><summary>stats &amp; help</summary>
    <div class="sub" id="judged"></div>
    <details{' open' if mode == "medium" else ''}>
      <summary>what each medium means</summary>
      <div class="hint">The first rule that fits decides.{glossary}</div>
    </details>
    <details{' open' if mode in ("rejectlike", "suspects", "again", "holdout") else ''}>
      {'''<p class="hint"><b>Suspects test deck.</b> Random images nobody
      has answered, set aside before the model search started: no candidate
      trains on them, and only the frozen winner is scored on them, once.
      Answer exactly as in the suspects deck - <kbd>n</kbd> rejects for real,
      <kbd>u</kbd> undoes. The tally shows a count and not a rate on
      purpose.</p>''' if mode == "holdout" else ''}
      {'''<p class="hint"><b>Suspects again.</b> Cards you already answered
      in the suspects deck, dealt a second time without your first answer:
      half drawn at random, half where the model is least sure. Answer as if
      new. <kbd>n</kbd> records a reject and moves nothing - this deck
      measures how often a person agrees with themselves, which is the
      ceiling every suspects model is chasing.</p>''' if mode == "again" else ''}
      <summary>how this queue is scored</summary>
      {'''<p class="hint"><b>Like a reject?</b> Every card is an image
      <code>pad reject-like</code> ranked close to one a person already threw
      away, closest first, with that reject shown beside it. <kbd>y</kbd>,
      <kbd>enter</kbd> or a swipe right keeps it; <kbd>n</kbd> or a swipe left
      moves it to <code>rejects</code>, and <kbd>u</kbd> puts the last one
      back. Both answers are kept, so the table reads what fraction of the top
      25, 50 and 100 were junk - the precision of the ranking, which is the
      whole question.</p>''' if mode == "rejectlike" else ''}
      {'''<p class="hint"><b>Reject suspects.</b> Each round fitted a model on
      every answer so far and dealt bands where it thought the reject and train
      tiers end, a sample of each tier and a few random images - shuffled, and
      not told which. Would you reject it?
      <kbd>y</kbd> keeps, <kbd>n</kbd> rejects for real, <kbd>u</kbd> undoes.
      The rounds are retired: these are the cards already dealt, and no more
      follow. A
      <code>v&lt;N&gt;:top</code> row is that round's rule's precision; it
      retires nothing by itself until it has cleared 0.95 twice.</p>''' if mode == "suspects" else ''}
      {'''<p class="hint"><b>My score.</b> A uniform random live image,
      scored <kbd>1</kbd>&hellip;<kbd>5</kbd> on how much you want the
      generator to make things like it - style, subject, colour, all of it in
      one number. <b>1 rejects the image for real</b>, taking its byte copies
      and recolours with it; <kbd>u</kbd> puts it back. <kbd>p</kbd> is the
      escape hatch for something that is not pixel art at all: it leaves the
      deck with no score rather than being squeezed onto the scale. The deck
      draws a fresh 400 whenever it runs out, so it never ends.</p>'''
       if mode == "pref" else ''}
      {'''<p class="hint"><b>My score, ranked.</b> The same question as
      <code>pref</code>, but ordered by <code>pad pref-deck</code>'s predicted
      score, highest first - so this deck buys more 4s and 5s per card shown
      instead of a uniform sample of them.</p>''' if mode == "prefhi" else ''}
      <p class="hint">One image, one question, one answer &mdash;
      <kbd>y</kbd>/<kbd>n</kbd>, the buttons, or swipe the image right for yes
      and left for no. The class question is answered by its button
      (<kbd>1</kbd>&hellip;<kbd>9</kbd>). Images come back later carrying a
      different question, so every field fills in without any card asking for
      more than one decision. An image whose every caption you rejected comes
      back once more asking you to type what it is &mdash; nothing else on it
      says, and that typed line is what a future captioner is scored
      against.</p>
      <p class="hint">{('The deck asks <b>' + e(live) + '</b> and nothing else.'
                        if live else 'The deck asks whichever of the four this'
                        ' image is missing, one question a card.')}
      Ahead of it comes the worklist at <code>{e(WORKLIST)}</code> if that file
      exists &mdash; one <code>&lt;image id&gt;&#9;&lt;attribute&gt;</code> per
      line, asked in that order, before anything is drawn. An entry disappears
      once it has an answer, so a finished list is an empty override and
      nothing has to tidy it up.</p>
      <p class="hint">The class is a label, never a filter: a photograph here
      becomes a labelled photograph, not a deleted one, and <code>attrs</code>
      is handed the answer instead of guessing it. A tag question is per-tag
      precision, which nothing else measures.</p>
      <p class="hint">Verdicts are per caption, so a captioner's accuracy here
      is measured directly instead of through <code>subject_hit</code>'s word
      match, and caption length cannot buy it a point.</p>
      <p class="hint">In the table, the bold figure after &plusmn; is the 95%
      interval's half-width and <code>+n</code> is roughly how many more
      verdicts <em>of that model</em> it takes to pull that interval in to
      &plusmn;<b>{CI_TARGET}</b> &mdash; the width at which two captioners can
      be told apart at all, since every difference this backlog argues about is
      about the size of the interval today. An estimate: the width falls as
      1/&radic;n at a fixed accuracy, and the accuracy is the thing being
      measured. The interval is the exact binomial one rather than Wald, which
      reports &plusmn;0.000 for a model that went 0 for 3 and made it the
      best-measured row on the page.</p>
    </details>
    <table id="tally" class="tbl"></table>
    <p class="sub">decks with nothing owed, kept for their tables:
      <a href="/pairs">duplicate pairs</a> &middot; <a href="/cuts">sheet cuts</a>
      &middot; <a href="/label?q=ab">a/b texts</a>
      &middot; <a href="/ab">sheet a/b</a>
      &middot; <a href="/ab?deck=caption">caption a/b</a>, with the made-up counts</p>
</details>
<script>const MEDIA = {media};
const MEDV = {json.dumps({"true": TRUE, "pixel": PIXEL, "notpix": NOTPIX, "border": BORDER})};
const DECKS = {json.dumps(list(DECK))};
const MEANS = {means};
const ASKED = {asked};
const PREF = {json.dumps(list(PREF))};
const PREFM = {json.dumps(PREF_MEANS)};
const KEYS = {keys};
// the *effective* override, not what the url asked for: `label_focus` has
// already dropped it if its target is met, so the page never decides that twice
let FOCUS = {json.dumps(live)};
const UNTIL = {json.dumps(until)};
</script><script src="/static/label.js"></script>"""
    args = {"q": [mode]} | ({"focus": [live], "until": [until]} if live else {})
    return shell("pad label", here, body, args, cls="deckpage")
