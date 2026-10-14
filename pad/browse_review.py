"""The two review queues that are not `/label`: `/pairs` and `/cuts`.

Both ask a person one question per card and write a verdict - a pair's relation
(`pair_verdicts`), a sheet's cut (`attributes`) - and neither moves an image.
`browse.py` is the server and the module docstring.
"""
from functools import lru_cache
import collections
import io
import itertools
import json
import os
import urllib.parse

from PIL import Image
import numpy as np

from . import db as dbmod
from . import answers, pg, util, variants
from .groups import MIN_STRONG_CELLS as CUT_WEAK
from .db import utcnow

from .browse_util import e, q, reject_image, shell, writer

from .browse_views import dupe_calibration


# --------------------------------------------------------- pair review
#
# The queue is drawn from *both* sides of the retirement boundary: the
# strongest pairs the cut-off spared, and a deterministic sample of the ones it
# took. Only one side is visible in `dupes` - retiring a pair deletes its rows -
# so the retired half is reconstructed from `rejects`, whose reason names the
# keeper and whose file is still on disk.
PAIR_N = 300


@lru_cache(maxsize=2)
def pair_queue(draw="boundary"):
    """[{side, a, b, apath, bpath, cos}] near the boundary, both sides of it.

    `draw="uniform"` is entry 16's audit and a different population: every
    retirement, sampled evenly, rather than the strongest surviving pairs
    interleaved with one retirement per keeper. The 12% of retirements that
    were not duplicates at all (docs/measured/duplicates.md § 14bk) was measured on the
    boundary draw, where the threshold is weakest by construction - so it says
    nothing yet about the pass as a whole, and only this draw can.
    """
    if draw == "uniform":
        return uniform_retirements()
    kept = [{"side": "kept", "a": r[0], "b": r[1], "apath": r[2], "bpath": r[3],
             "cos": r[4]}
            for r in q("SELECT d.a_id, d.b_id, coalesce(ia.clean_path, ia.path),"
                       " coalesce(ib.clean_path, ib.path), d.cos FROM dupe_edges d"
                       " JOIN images ia ON ia.id=d.a_id"
                       " JOIN images ib ON ib.id=d.b_id"
                       " WHERE d.origin='dhash' AND d.cos > 0.98"
                       " ORDER BY d.cos DESC LIMIT ?", (PAIR_N,))]
    # the same deterministic hash order the label queue uses, so this is a
    # sample of the retired set rather than whatever comes back first.
    #
    # The keeper's *original* file, not its cleaned one: a retired image never
    # reached the clean stage, and comparing a repaired native-grid PNG against
    # a raw upload reports "different canvas" for every pair. Like for like, or
    # the exact test answers a question nobody asked.
    gone = [{"side": "retired", "a": r[1], "b": None, "rid": r[3], "apath": r[2],
             "bpath": r[0], "cos": None, "raw": True}
            # round-robin over the keeper, not straight down the hash order:
            # one keeper can have 34 duplicates, and they came out consecutive,
            # so the page showed the same left-hand image for a page and a half
            # and read as a queue that had stopped moving.
            # the edge, not the reason string: `dupe_edges` is keyed by id on
            # both sides now, so the keeper is a join rather than a substr
            for r in q("WITH p AS (SELECT a.path, k.id, k.path ipath,"
                       "   ROW_NUMBER() OVER (PARTITION BY k.id"
                       "     ORDER BY a.path) rn,"
                       "   (k.id * 2654435761) % 1000003 h"
                       "   , a.id rid"
                       "  FROM dupe_edges e JOIN images a ON a.id = e.a_id"
                       "  JOIN images k ON k.id = e.b_id"
                       "  WHERE e.origin IN ('dedupe', 'apply')"
                       "    AND a.state <> 'live')"
                       " SELECT path, id, ipath, rid FROM p ORDER BY rn, h LIMIT ?",
                       (PAIR_N,))]
    # interleaved, not concatenated: a session that only ever reaches the top of
    # one list measures one side of the boundary and calls it the boundary.
    out = []
    for k, g in itertools.zip_longest(kept, gone):
        out += [x for x in (k, g) if x]
    return out


def uniform_retirements():
    """Every retirement, in a fixed permutation. One row per *retired image*,
    not one per keeper.

    The permutation rather than `ORDER BY random()`: an audit accumulates over
    days and restarts, and a fresh random draw each time makes the sample the
    process's, not the corpus's. Multiplying the id by a large odd constant is
    the same trick `/label` and `/cuts` already draw with.
    """
    return [{"side": "retired", "a": r[1], "b": None, "rid": r[3], "apath": r[2],
             "bpath": r[0], "cos": None, "raw": True}
            for r in q("SELECT a.path, k.id, k.path, a.id FROM dupe_edges e"
                       " JOIN images a ON a.id = e.a_id"
                       " JOIN images k ON k.id = e.b_id"
                       " WHERE e.origin IN ('dedupe', 'apply')"
                       "   AND a.state <> 'live'"
                       " ORDER BY (e.a_id * 2654435761) % 1000003 LIMIT ?",
                       (PAIR_N,))]


def pair_audit(draw="uniform"):
    """Entry 16's yardstick over whatever this deck is drawing: how often the
    retired image was not a copy, and how often it was not a duplicate at all.

    Both with exact intervals, because the number that matters is the *upper*
    end - 9 different sprites in 83 is a rate whose top end decides whether
    `pad restore --relation` is a fix or an over-reaction.
    """
    from . import dupes as dupmod

    keys = {pair_key(it) for it in pair_queue(draw) if it["side"] == "retired"}
    got = collections.Counter(
        k for key, k in dupmod.judged(dbmod.connect()).items() if key in keys)
    n = sum(got[k] for k in dupmod.KINDS)
    if not n:
        return {"n": 0, "draw": draw}
    def ci(k):
        lo, hi = util.ci(k, n)
        return {"k": k, "rate": k / n, "lo": lo, "hi": hi}
    return {"n": n, "draw": draw, "notcopy": ci(n - got["copy"]),
            "notdupe": ci(got["frame"] + got["different"]),
            "counts": {k: got[k] for k in dupmod.KINDS}}


def pair_items(n=8, skip=(), draw="boundary"):
    """The next `n` pairs to judge, each with what the exact test already says."""
    from . import dupes as dupmod

    db = dbmod.connect()
    done = dupmod.judged(db)
    queue = pair_queue(draw)
    # `reject both` records no verdict, so `done` cannot hide what it retired -
    # and the queue itself is cached for the life of the process. What it does
    # do is retire the images row, so liveness of the ids is the check: it
    # covers a pair retired from any other view too, and it is one query.
    # Not by path: `apath` is the *cleaned* file, and a repaired image would
    # never match itself.
    ids = sorted({i for it in queue for i in (it["a"], it["b"]) if i})
    live = {r[0] for r in db.execute(
        "SELECT id FROM images WHERE state = 'live' AND id = ANY(?)",
        (ids,))} if ids else set()
    out = []
    for it in queue:
        key = pair_key(it)
        if key in done or "|".join(map(str, key)) in skip or len(out) >= n:
            continue
        if any(i not in live for i in (it["a"], it["b"]) if i):
            continue
        kind, dpix, dalpha = variants.relation(it["apath"], it["bpath"])
        out.append({**it, "auto": kind, "dpix": dpix, "dalpha": dalpha,
                    "key": "|".join(map(str, key))})
    return _mix_pairs(db, out, skip)


def _mix_pairs(db, items, skip):
    """Blind re-asks of judged pairs at SHARE of the page (entry 100), as
    `browse_label._mix` does per deck. Not a pair the exact test proved a copy
    or recolour: that answer is settled by the pixels, not by a person."""
    import random

    from . import answers
    k = sum(random.random() < answers.SHARE for _ in items)
    if not k:
        return items
    have = {it["key"] for it in items} | set(skip)
    rows = db.execute(
        "SELECT a.image_id, a.other_id, ia.state = 'live', ib.state = 'live',"
        "  coalesce(ia.clean_path, ia.path), ia.path, coalesce(ib.clean_path, ib.path),"
        "  ib.path, max(e.cos) FROM answers a"
        " JOIN images ia ON ia.id = a.image_id JOIN images ib ON ib.id = a.other_id"
        " LEFT JOIN pair_verdicts v ON v.a_id = a.image_id AND v.b_id = a.other_id"
        " LEFT JOIN dupe_edges e ON (e.a_id, e.b_id) IN ((a.image_id, a.other_id),"
        "                                                (a.other_id, a.image_id))"
        " WHERE a.task = 'pair' AND v.auto IS DISTINCT FROM 'copy'"
        "   AND v.auto IS DISTINCT FROM 'recolour'"
        " GROUP BY 1, 2, 3, 4, 5, 6, 7, 8 HAVING max(a.at) < ?"
        " ORDER BY random() LIMIT ?",
        (utcnow() - answers.AGE, 8 * k)).fetchall()
    out = list(items)
    for a, b, alive, blive, ca, pa, cb, pb, cos in rows:
        if f"{a}|{b}" in have:
            continue
        # dressed as the card it would be today: both sides' cleaned files, or
        # for a retired side both originals, as `pair_queue` compares them
        it = {"side": "kept", "a": a, "b": b, "apath": ca, "bpath": cb, "cos": cos}
        if not (alive and blive):
            (k, kp), (g, gp) = ((a, pa), (b, pb)) if alive else ((b, pb), (a, pa))
            it = {"side": "retired", "a": k, "b": None, "rid": g,
                  "apath": kp, "bpath": gp, "cos": None, "raw": True}
        if not (os.path.exists(it["apath"]) and os.path.exists(it["bpath"])):
            continue
        kind, dpix, dalpha = variants.relation(it["apath"], it["bpath"])
        out.insert(random.randrange(len(out) + 1),
                   {**it, "auto": kind, "dpix": dpix, "dalpha": dalpha, "key": f"{a}|{b}"})
        if len(out) - len(items) == k:
            break
    return out


# Entry 16 part 2: one suspect *group* a card instead of one pair. A star -
# an image and every live suspect still held against it - and not the
# connected component, because the largest component is
# 77,637 images chained one near-copy at a time, and no screen shows that.
# No star reaches 100 (§ 14gy: 13 of 502,291 hold 25-99, 399,233 hold one);
# GROUP_N of it shows, and the rest comes
# back as the next card once these have answers.
GROUP_N = 24


@lru_cache(maxsize=1)
def group_seeds():
    """Every image something is still suspected of copying, in a fixed
    permutation (the `/label` trick), so a session's sample is the corpus's."""
    from . import dupes as dupmod
    return [r[0] for r in q(
        "SELECT DISTINCT e.b_id, (e.b_id * 2654435761) % 1000003 FROM dupe_edges e"
        " JOIN images a ON a.id = e.a_id JOIN images b ON b.id = e.b_id"
        " WHERE a.state = 'live' AND b.state = 'live'"
        f"   AND (e.cos IS NULL OR e.cos >= {dupmod.CUT}) ORDER BY 2 LIMIT ?", (PAIR_N,))]


def group_items(n=2, skip=()):
    """The next `n` stars: a seed and its live, unjudged suspects, each member
    with what the exact test proves about it against the seed."""
    from . import dupes as dupmod

    db = dbmod.connect()
    out = []
    for seed in group_seeds():
        if str(seed) in skip or len(out) >= n:
            continue
        rows = db.execute(
            "SELECT e.a_id, coalesce(a.clean_path, a.path), coalesce(b.clean_path, b.path),"
            "  max(e.cos) FROM dupe_edges e JOIN images a ON a.id = e.a_id"
            " JOIN images b ON b.id = e.b_id"
            " WHERE e.b_id = ? AND a.state = 'live' AND b.state = 'live'"
            f"  AND (e.cos IS NULL OR e.cos >= {dupmod.CUT})"
            "  AND NOT EXISTS (SELECT 1 FROM pair_verdicts v"
            "    WHERE v.a_id = least(e.a_id, e.b_id) AND v.b_id = greatest(e.a_id, e.b_id))"
            " GROUP BY 1, 2, 3 ORDER BY max(e.cos) DESC NULLS LAST, 1 LIMIT ?",
            (seed, GROUP_N)).fetchall()
        if not rows:
            continue
        members = [{"id": m, "src": f"/f/{m}?clean=1", "cos": c,
                    "auto": variants.relation(sp, mp)[0]} for m, mp, sp, c in rows]
        out.append({"key": str(seed), "seed": seed, "src": f"/f/{seed}?clean=1",
                    "members": members})
    return out


def group_save(d):
    """A person's answer to one star: the members they tapped are a different
    image, the rest are the seed's drawing.

    Untapped is a `frame` unless the exact test proved more: a proved copy or
    recolour keeps its proof as the verdict (it stays held, and entry 17 or
    `--apply` deals with it), and anything else the person called the same
    drawing is a frame or pose - released from the gate to get its own
    caption, the owner's call (2026-10-04). A copy the test cannot prove (a
    rescale, a JPEG) lands as `frame` too; ponytail: one extra caption for it,
    ~2.6% of suspect edges at most (entry 117), where a third tap state and a
    tolerant test would go. The frames join one `frames`
    group with the seed as rep, so a sequence is a membership, not N pairs.
    """
    from . import dupes as dupmod

    seed = int(d["seed"])
    same = []
    with writer() as db:
        for m in d["members"]:
            kind = ("different" if m["odd"] else
                    dupmod.CLAIM.get(m.get("auto")) or "frame")
            dupmod.judge(db, seed, int(m["id"]), kind, m.get("auto"))
            if kind == "frame":
                same.append(int(m["id"]))
        if same:
            ids = [seed] + same
            g = db.execute("SELECT g.id FROM groups g JOIN membership m ON m.group_id = g.id"
                           " WHERE g.kind = 'frames' AND m.image_id = ANY(?) ORDER BY g.id"
                           " LIMIT 1", (ids,)).fetchone()
            gid = g[0] if g else db.execute(
                "INSERT INTO groups (kind, rep) VALUES ('frames', ?) RETURNING id",
                (seed,)).fetchone()[0]
            # a star that bridges two sequences makes them one: fold every
            # other `frames` group these are in into the first
            other = [r[0] for r in db.execute(
                "SELECT DISTINCT g.id FROM groups g JOIN membership m ON m.group_id = g.id"
                " WHERE g.kind = 'frames' AND m.image_id = ANY(?) AND g.id <> ?",
                (ids, gid)).fetchall()]
            if other:
                db.execute("INSERT INTO membership (image_id, group_id) SELECT image_id, ?"
                           " FROM membership WHERE group_id = ANY(?) ON CONFLICT DO NOTHING",
                           (gid, other))
                db.execute("DELETE FROM membership WHERE group_id = ANY(?)", (other,))
                db.execute("DELETE FROM groups WHERE id = ANY(?)", (other,))
            db.executemany("INSERT INTO membership (image_id, group_id) VALUES (?, ?)"
                           " ON CONFLICT DO NOTHING", [(i, gid) for i in ids])
            db.commit()
    return True


def group_stats():
    """The cut ladder as a person picks from it: per cut, how many edges it
    holds and, of the judged pairs it holds, how many a person called the same
    image (copy or recolour) - the rest it holds back from the captioners for
    nothing. With the exact lower bound, as everywhere on this page."""
    from . import dupes as dupmod

    db = dbmod.connect()
    rows = db.execute(
        "SELECT max(e.cos), v.kind FROM pair_verdicts v JOIN dupe_edges e"
        "  ON (e.a_id, e.b_id) IN ((v.a_id, v.b_id), (v.b_id, v.a_id))"
        " WHERE e.cos IS NOT NULL GROUP BY v.a_id, v.b_id, v.kind").fetchall()
    held = dict(db.execute(
        "SELECT c, (SELECT count(*) FROM dupe_edges WHERE cos >= c)"
        " FROM unnest(?::float8[]) c", (list(dupmod.CUTS),)).fetchall())
    ladder = []
    for c in dupmod.CUTS:
        at = [k for cos, k in rows if cos >= c]
        k = sum(x in ("copy", "recolour") for x in at)
        lo, hi = util.ci(k, len(at)) if at else (None, None)
        ladder.append({"cut": c, "edges": held[c], "n": len(at), "same": k,
                       "lo": lo, "hi": hi})
    return {"cut": dupmod.cut(db), "ladder": ladder,
            "groups": db.execute("SELECT count(*) FROM groups WHERE kind = 'frames'"
                                 ).fetchone()[0]}


def pair_key(it):
    """(a_id, b_id) sorted, as `dupes.judged` keys a verdict. It was the two
    paths, which `judge`'s int() refused, so no pair was saved after
    2026-09-17; a retired side shows by path but keys by its kept id."""
    return tuple(sorted((it["a"], it["b"] if it["b"] is not None else it["rid"])))


def pair_src(it, side):
    """The url that shows one side of a pair. A retired image has no id.

    Shows whichever file the comparison used, so what the reviewer sees is what
    the exact test read.
    """
    id_ = it["a"] if side == "a" else it["b"]
    if id_ is not None:
        return f"/f/{id_}" + ("" if it.get("raw") else "?clean=1")
    path = it["apath"] if side == "a" else it["bpath"]
    return "/r?size=900&path=" + urllib.parse.quote(path, safe="")


def pair_save(d):
    from . import dupes as dupmod

    if d.get("draw") == "groups":
        if d.get("kind") == "cut":
            with writer() as db:
                dupmod.set_cut(db, float(d["cut"]))
            group_seeds.cache_clear()
            return True
        return group_save(d)
    a, b = d["key"].split("|")
    if d["kind"] == "reject":
        # deliberately writes no pair_verdicts row: that matrix scores what
        # `variants.relation()` said about a pair, and "neither of these is
        # worth keeping" is not an answer to the question it asks. A retired
        # image drops out of the queue on its own - `retire` deletes the dupes
        # rows, and the retired half of the queue joins through `images`.
        for id_ in d.get("ids") or ():
            reject_image(int(id_))
        return True
    with writer() as db:
        dupmod.judge(db, a, b, d["kind"], d.get("auto"))
    return True


def pair_stats():
    """The confusion matrix, and the cosine table it also feeds."""
    from . import dupes as dupmod

    db = dbmod.connect()
    cells, prec = dupmod.agreement(db)
    # `low` and `left` are the entry-16 yardstick, not decoration: a class is
    # measured when its *lower bound* clears BAR, and 32 of 32 reads 1.000 at a
    # bound of 0.891. `left` is what that costs in cards, so the queue can say
    # how far it has to go instead of leaving it to be worked out from n.
    return {"audit": pair_audit(),
            "cells": [{"auto": a, "said": k, "n": v} for (a, k), v in cells.items()],
            "prec": [{"auto": a, "n": n, "prec": pr, "low": lo, "left": left}
                     for a, (n, pr, lo, left) in prec.items()],
            "kinds": list(dupmod.KINDS),
            "bar": dupmod.BAR,
            "n": sum(v for v in cells.values()),
            "cal": dupe_calibration()}



# "Did one artist draw both?" (entry 109), a /label deck (`multi_items`). The
# deck is a file a probe dealt, and it carries ids only: whether a pair is one
# author, two, or a proposed merge is looked up when the answers are scored,
# so the card cannot leak it.
HAND_FILE = "author_hand/deck.json"     # written by probes/author_hand.py deck


def pair_draw(args):
    d = (args.get("draw") or [""])[0]
    # `hand` is not a draw here any more; browse.py redirects it to /label
    return d if d in ("uniform", "hand", "groups") else "boundary"


def hand_deck():
    path = dbmod.STORE / HAND_FILE
    return json.loads(path.read_text()) if path.exists() else []


def hand_items(n=8, skip=()):
    done = {(r[0], r[1]) for r in q("SELECT image_id, other_id FROM answers WHERE task = 'hand'")}
    out = []
    for c in hand_deck():
        key = f"{c['a']}|{c['b']}"
        if (c["a"], c["b"]) in done or key in skip:
            continue
        out.append({"a": c["a"], "b": c["b"], "key": key, "note": "did one artist draw both?",
                    "more_a": [f"/f/{i}?clean=1" for i in c.get("more_a", ())],
                    "more_b": [f"/f/{i}?clean=1" for i in c.get("more_b", ())]})
        if len(out) >= n:
            break
    return out


def hand_stats():
    got = dict(q("SELECT value, count(*) FROM answers WHERE task = 'hand' AND NOT reask"
                 " GROUP BY 1"))
    return {"hand": got, "n": sum(got.values()), "total": len(hand_deck())}


# One row, four relations, and the key that fires each. The order is the order
# they cost the corpus: a copy is the only one that is surplus, and `different`
# is a pair the detector should not have proposed at all.
PAIR_ACTIONS = [
    ("copy", "c", "the same image", "yes"),
    ("recolour", "r", "same drawing, different colours", ""),
    ("frame", "f", "same subject, another frame or pose", ""),
    ("different", "d", "two different images", "no"),
]


def pairs_view(args):

    btns = "".join(
        f'<button data-kind="{k}" data-k="{key}" class="big"><b>{k}</b>'
        f"<small>{e(face)} &middot; {key}</small></button>"
        for k, key, face, _ in PAIR_ACTIONS)
    draw = pair_draw(args)
    # the switch, not a url to know about: `?draw=` fails
    # tests/test_browse_reachable.py without it, which is the rule
    queues = "".join(
        f'<a href="{u}" class="{"on" if k == draw else ""}">{n}</a>'
        for k, u, n in (("boundary", "/pairs", "at the boundary"),
                        ("uniform", "/pairs?draw=uniform", "audit: any retirement"),
                        ("groups", "/pairs?draw=groups", "groups: odd ones out")))
    ask = (f"the {PAIR_N} strongest pairs still standing, interleaved with a "
           "sample of the ones already retired" if draw == "boundary" else
           "an image and every suspect still held against it: tap the ones that "
           "are a different image, keep the rest - entry 16"
           if draw == "groups" else
           "retirements drawn evenly from the whole pass, not from the "
           "boundary - entry 16's audit")
    if draw == "groups":
        return shell("pad pairs", "/pairs", group_body(queues, ask), args, cls="label")
    body = f"""<div class="filters">
  <span class="f wide"><span>queue</span><span class="seg">{queues}</span></span>
  <span class="f"><span class="sub">{ask}</span></span>
  <span class="sp"></span><span id="bar" class="sub">loading&hellip;</span>
</div>
<div class="goal"><span id="audit" class="sub"></span></div>
<div class="goal"><span id="goal" class="sub">loading&hellip;</span></div>
<div id="pairwrap">
  <div class="pairdeck">
    <figure><img id="ia"><figcaption class="sub">left</figcaption>
      <div id="ma" class="more"></div></figure>
    <figure><img id="ib"><figcaption class="sub">right</figcaption>
      <div id="mb" class="more"></div></figure>
  </div>
  <div class="sub" id="meta"></div>
  <div id="auto" class="autoline"></div>
  <div class="actbar"><div class="row">{btns}</div>
    <div class="row"><button data-act="skip">skip &middot; s</button>
      <button data-act="reject" class="danger">reject both &middot; shift+X
        <small>neither is worth keeping</small></button></div></div>
</div>
<details open>
  <summary>does the exact test agree with you?</summary>
  <p class="hint">Rows are what <code>variants.relation()</code> proved,
  columns what you said. <b>copy</b> and <b>recolour</b> are proofs, so
  anything off the diagonal there is a bug rather than a difference of
  opinion. <code>undecided</code> is the half no test can reach &mdash; that
  row is the measurement, and it is the only one labels can supply.</p>
  <p class="hint"><b>at worst</b> is the 95% lower bound on that precision and
  it is the column the bar is read off: a class is measured when it clears
  <b>0.98</b>, and 32 of 32 is a point estimate of 1.000 with a bound of 0.891.
  <b>cards left</b> is what closing that gap costs in cards if none of them
  disagrees &mdash; 183 from nothing, because the bound on a clean run is
  0.025<sup>1/n</sup> and nothing else. A class that has already missed shows a
  larger number, and there the misses are the thing to read rather than a count
  to label past. <code>recolour-merged</code> is a recolour whose colour map
  merged two shades, so answering <b>recolour</b> agrees with it.</p>
  <div class="scroll"><table class="tbl" id="matrix"></table></div>
  <p class="note" id="calnote"></p>
  <p class="hint">Only <b>copy</b> counts as a duplicate for the cosine
  cut-off. A recolour is a second drawing of the same thing in different
  colours &mdash; the best positive pair the embedder fine-tune will ever get,
  and a different answer to the colour half of what <code>attrs</code>
  conditions on. Retiring one is one stage deleting another stage's training
  data. The relation buttons move nothing; they measure. <b>reject both</b> is
  the exception, and it is a judgement about the art rather than the pair -
  both images go to <code>rejects</code> under <code>manual_review</code>,
  which <code>pad restore</code> reverses.</p>
</details>
<script>const DRAW = {json.dumps(draw)};</script><script src="/static/pair.js"></script>"""
    return shell("pad pairs", "/pairs", body, args, cls="label")


def group_body(queues, ask):
    return f"""<div class="filters">
  <span class="f wide"><span>queue</span><span class="seg">{queues}</span></span>
  <span class="f"><span class="sub">{ask}</span></span>
  <span class="sp"></span><span id="bar" class="sub">loading&hellip;</span>
</div>
<div id="pairwrap">
  <div class="sub" id="meta"></div>
  <div class="groupdeck" id="grid"></div>
  <div class="actbar"><div class="row">
    <button data-act="save" class="big"><b>save</b>
      <small>untapped are this drawing &middot; enter</small></button>
    <button data-act="skip">skip &middot; s</button></div></div>
</div>
<details open>
  <summary>the cut: which suspects are held back</summary>
  <p class="hint">A suspect is an edge at or above the cut that nobody has
  called a frame or a different image; it is worked last everywhere and
  skips the captioners. <b>same</b> is how many of the judged pairs a cut
  holds a person called a copy or recolour - the rest it holds for nothing.
  Raising it releases suspects by SQL alone and lowering it holds them again;
  nothing is retired either way.</p>
  <div class="scroll"><table class="tbl" id="ladder"></table></div>
</details>
<script>const DRAW = "groups";</script><script src="/static/pair.js"></script>"""


# --------------------------------------------------------------------- /cuts
#
# Entry 38. The re-clean changed `images.sheet` in all three directions, and
# the flips *to* sheet are the half that cuts artworks into cells. The flip
# rate is measured to a tenth of a point (docs/measured/pixels-and-sheets.md § 14bp) and says
# nothing at all about whether a flip is *right*: 36% of the new sheets in the
# negatives group are `_weak` lattices passed on a 0.02 sheetness margin, which
# is banner, comic strip and poster-collage shape. This asks a person, one
# image at a time, with the cut drawn where the detector found it.
#
# No pass is booked off this page. It writes an answer key and reports the
# precision with its exact lower bound; the bound times the group size is the
# number the decision is actually made on - how many artworks a booked pass
# would cut up.

CUT_ATTR = "sheet_cut"      # in `attributes`: the human answer key, no new DDL
# id, then what the detector proposed. Written by probes/sheet_dry.py, which
# defaults it into the store for exactly this reason.
CUT_FLIPS = "sheet_flips.csv"
# `grid` is not a shade of the other two. A sheet cut on the wrong lattice
# costs junk cells - two sprites in one, or one sprite in four - and a drawing
# cut at all costs the drawing; the pass is booked on the second number, so
# folding them together would hide the one that decides it. #2122786 is the
# case: really a sheet, proposed 6x13, cells holding more than one element.
CUT_ACTIONS = [
    ("sheet", "y", "a sheet, and this is the cut", "yes"),
    ("grid", "b", "a sheet, but not this grid", ""),
    ("art", "n", "one artwork: do not cut", "no"),
    ("unclear", "u", "cannot tell from this", ""),
]


# Entry 38's remainder, asked on the same page because it is the same eye and
# the same key: 388 of the 1,245 surviving sheets propose a *different* grid
# than the one on disk, and ~163 of those are `dims()`' floor rather than a
# real disagreement (docs/measured/pixels-and-sheets.md § 14br). A re-cut retires its cells'
# captions, vectors and attrs and remakes them, so a re-cut onto the grid that
# is already there is pure waste - which is why this question is two grids side
# by side and not one, and why it is a separate attr and a separate queue.
REGRID_ATTR = "sheet_regrid"
REGRID_FILE = "sheet_regrid.csv"     # written by probes/sheet_regrid.py
REGRID_ACTIONS = [
    ("recut", "r", "the proposed cut is better", "yes"),
    ("keep", "k", "the cut on disk is as good or better", "no"),
    ("unclear", "u", "cannot tell from this", ""),
]
@lru_cache(maxsize=1)
def regrid_queue():
    """The surviving sheets whose repaired pixels propose a different grid.

    Same shape as `cut_queue`, and `disk` instead of `was`: the question is not
    "is this a sheet" (it is, and it is already cut) but "is the proposed cut
    better than the one that exists".
    """
    path = dbmod.STORE / REGRID_FILE
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines()[1:]:
        id_, disk, new = line.strip().split(",")
        r, c = (int(x) for x in new.split("x"))
        out.append({"id": int(id_), "disk": disk, "grid": new, "cells": r * c,
                    "weak": min(r, c) == 1 or r * c < CUT_WEAK})
    out.sort(key=lambda it: (it["id"] * 2654435761) % 1000003)
    return out


@lru_cache(maxsize=1)
def cut_queue():
    """The proposed cuts, hash-ordered: [{id, was, grid, cells}].

    Only the flips *to* a grid. A flip the other way creates nothing and is
    already applied (§ 14bp), so asking about it would spend the reviewer's
    hour on the half of the entry that was never in doubt.
    """
    path = dbmod.STORE / CUT_FLIPS
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines()[1:]:
        id_, was, new = line.strip().split(",")
        if "x" not in new:
            continue
        r, c = (int(x) for x in new.split("x"))
        out.append({"id": int(id_), "was": was, "grid": new, "cells": r * c,
                    # the shape the detector is known to still get wrong, and
                    # the reason this page exists rather than a booked pass
                    "weak": min(r, c) == 1 or r * c < CUT_WEAK})
    # the same deterministic hash order /label draws in: straight down the csv
    # is id order, which is upload order, which is one scrape at a time.
    out.sort(key=lambda it: (it["id"] * 2654435761) % 1000003)
    return out


def cut_items(n=6, skip=(), mode="new"):
    """The next `n` proposals with no answer yet, and what to show for each."""
    from . import groups

    db = dbmod.connect()
    attr = CUT_ATTR if mode == "new" else REGRID_ATTR
    done = {r[0] for r in db.execute(
        "SELECT image_id FROM image_facts WHERE attr=?", (attr,))}
    out = []
    for it in (cut_queue() if mode == "new" else regrid_queue()):
        if it["id"] in done or it["id"] in skip:
            continue
        row = db.execute("SELECT id, source, native_w, native_h, clean_path"
                         " FROM images WHERE id=? AND state = 'live'",
                         (it["id"],)).fetchone()
        # a retired row stays in `images` now, file purged: a missing row no
        # longer means retired, and without the state test it drew as a 404
        if not row or not row["clean_path"]:
            continue                  # retired or unrecleaned since the census
        # the vector lookup, not the pixels: this endpoint must not decode six
        # images to draw a list, and /cut/<id>.png is about to decode this one.
        score = groups.sheetness(db, it["id"])
        out.append({**it, "src": f"/cut/{it['id']}.png",
                    "plain": f"/f/{it['id']}?clean=1", "source": row["source"],
                    "disk_src": f"/cutdisk/{it['id']}.png",
                    "w": row["native_w"], "h": row["native_h"], "score": score})
        if len(out) >= n:
            break
    return out


@lru_cache(maxsize=64)
def cut_png(id_):
    """The image with its proposed cut drawn on it, or None if it is not one.

    Recomputes the verdict rather than trusting the csv: the csv is a census
    taken at a moment, and a row re-cleaned since then must not be judged
    against a cut nothing would make any more.
    """
    from . import groups

    db = dbmod.connect()
    row = db.execute("SELECT id, source, clean_path FROM images WHERE id=?",
                     (id_,)).fetchone()
    if not row or not row["clean_path"]:
        return None
    try:
        a = np.asarray(Image.open(row["clean_path"]).convert("RGBA"))
    except Exception:
        return None
    grid = groups.verdict(db, row, a)
    if not isinstance(grid, tuple):
        return None
    buf = io.BytesIO()
    groups.overlay(a, grid).save(buf, "PNG")
    return buf.getvalue()


@lru_cache(maxsize=64)
def cutdisk_png(id_, size=900):
    """The cut that is *on disk*: this sheet's cells, laid back out at their own
    (row, col) with a gutter between them.

    Not `groups.overlay` of the old grid, because the old grid is stored
    nowhere - `split` keeps `meta.cell`, not the boxes it cut on, and the pixels
    that grid was computed from were overwritten by the re-clean. The cells are
    the honest half of the comparison anyway: they are exactly what a re-cut
    would retire. A gap is a cell `split()` dropped as blank or repeated, which
    is also the floor `dims()` reads too small (docs/measured/pixels-and-sheets.md § 14br).
    """
    db = dbmod.connect()
    cells = []
    for r in db.execute(
            "SELECT coalesce(i.clean_path, i.path) p, s.meta->'cell' c"
            " FROM images i JOIN image_side s ON s.image_id = i.id"
            " WHERE s.meta->>'sheet_of' = ?", (str(id_),)):
        try:
            cells.append((r["c"], Image.open(r["p"]).convert("RGBA")))
        except Exception:
            continue                        # a retired or unreadable cell
    cells = [(c, im) for c, im in cells if c]
    if not cells:
        return None
    rows = max(c[0] for c, _ in cells) + 1
    cols = max(c[1] for c, _ in cells) + 1
    w = max(im.width for _, im in cells)
    h = max(im.height for _, im in cells)
    f = max(1, size // max(w * cols, h * rows))     # integer, like the gallery
    g = max(2, f)                                   # the gutter, and the grid
    sheet = Image.new("RGBA", (cols * (w * f + g) + g, rows * (h * f + g) + g),
                      (255, 45, 149, 255))          # the same pink as overlay()
    for (r_, c_), im in cells:
        im = im.resize((im.width * f, im.height * f), Image.NEAREST)
        # onto an opaque tile first: a sprite is mostly transparent, and pasted
        # straight onto the pink the grid lines would run through the art
        tile = Image.new("RGBA", (w * f, h * f), (26, 26, 30, 255))
        tile.paste(im, (0, 0), im)
        sheet.paste(tile, (g + c_ * (w * f + g), g + r_ * (h * f + g)))
    buf = io.BytesIO()
    sheet.save(buf, "PNG")
    return buf.getvalue()


def cut_save(d):
    """One human answer per image, in the table that already holds them."""
    attr = CUT_ATTR if d.get("mode", "new") == "new" else REGRID_ATTR
    with writer() as db:
        db.execute(pg.FACT, (int(d["id"]), attr, "human", d["kind"], None,
                             utcnow()))
        # `writer()` is closing(), not a transaction: without this the save
        # answers 200 and writes nothing.
        db.commit()
    return True


def cut_stats():
    """Precision per group, its exact lower bound, and what that costs.

    `unclear` is not a trial: it is the reviewer saying the question was not
    answerable from the image, and counting it either way would be answering
    for them. It is reported separately because a lot of it means the queue is
    asking the wrong thing.
    """
    queue = cut_queue()
    was = {it["id"]: it["was"] for it in queue}
    rows = collections.Counter(it["was"] for it in queue)
    cells = collections.Counter()
    weak = collections.Counter()
    for it in queue:
        cells[it["was"]] += it["cells"]
        weak[it["was"]] += it["weak"]
    got = collections.defaultdict(collections.Counter)
    for r in q("SELECT image_id, value FROM image_facts WHERE attr=?"
               " AND source='human'", (CUT_ATTR,)):
        if r[0] in was:
            got[was[r[0]]][r[1]] += 1
    out = []
    for g in ("suspected", "not"):
        c = got[g]
        k, n = c["sheet"], c["sheet"] + c["grid"] + c["art"]
        lo = util.ci(k, n)[0]
        # two failure modes, two bounds. `worst` is every row a booked pass
        # gets wrong; `worst_art` only the drawings it cuts up, which is the
        # unrecoverable half and the one entry 38 is booked on.
        art = util.ci(k + c["grid"], n)[0]
        out.append({"was": g, "rows": rows[g], "cells": cells[g],
                    "weak": weak[g], "n": n, "k": k, "unclear": c["unclear"],
                    "bad": c["grid"], "prec": k / n if n else None, "low": lo,
                    "worst": None if lo is None else int(round((1 - lo) * rows[g])),
                    "worst_art": None if art is None else int(round((1 - art) * rows[g]))})
    return {"groups": out, "judged": sum(sum(c.values()) for c in got.values()),
            "total": len(queue)}


def regrid_stats():
    """How many of the 388 proposed re-cuts are worth their cells.

    `keep` is not a failure of the detector - a re-cut that lands on the grid
    already on disk is *correct* and still pure waste, because it retires the
    cells' captions, vectors and attrs to remake the same pixels. So the number
    the entry is read off is the share worth doing and its exact lower bound
    against the whole queue: `worth` re-cuts to book, `waste` cells' worth of
    caption and vector to spend for nothing if all 388 are booked blind.
    """
    queue = regrid_queue()
    ids = {it["id"] for it in queue}
    cells = {it["id"]: it["cells"] for it in queue}
    got = collections.Counter()
    for r in q("SELECT image_id, value FROM image_facts WHERE attr=?"
               " AND source='human'", (REGRID_ATTR,)):
        if r[0] in ids:
            got[r[1]] += 1
    k, n = got["recut"], got["recut"] + got["keep"]
    lo = util.ci(k, n)[0]
    return {"total": len(queue), "cells": sum(cells.values()),
            "judged": n + got["unclear"], "n": n, "recut": k,
            "keep": got["keep"], "unclear": got["unclear"],
            "share": k / n if n else None, "low": lo,
            "worth": None if lo is None else int(round(lo * len(queue))),
            "waste": None if not n else int(round((1 - k / n) * len(queue)))}




def cuts_view(args):
    mode = "regrid" if (args.get("q") or [""])[0] == "regrid" else "new"
    btns = "".join(
        f'<button data-kind="{k}" class="big {cls}"><b>{k}</b>'
        f"<small>{e(face)} &middot; {key}</small></button>"
        for k, key, face, cls in (CUT_ACTIONS if mode == "new" else REGRID_ACTIONS))
    src, probe = ((CUT_FLIPS, "sheet_dry") if mode == "new"
                  else (REGRID_FILE, "sheet_regrid"))
    warn = "" if (dbmod.STORE / src).exists() else (
        f'<p class="hint">No <code>{src}</code> in the store yet &mdash;'
        f' run <code>.venv/bin/python -m probes.{probe}</code> (minutes of'
        ' one core, read-only) to build the list.</p>')
    ask = ("every image the re-clean turned into a sheet, with the cut drawn"
           " where the detector found it" if mode == "new" else
           "the cut on disk, left, against the cut the repaired pixels propose")
    deck = ('<figure><img id="disk"><figcaption class="sub">the cells on disk'
            " &mdash; gaps are cells <code>split()</code> dropped"
            "</figcaption></figure>" if mode == "regrid" else "")
    # the same segmented switch /label carries, and for the same reason: `?q=`
    # is a property of this view's work, not a url to know about
    queues = "".join(
        f'<a href="{u}" class="{"on" if k == mode else ""}">{n}</a>'
        for k, u, n in (("new", "/cuts", "is it a sheet?"),
                        ("regrid", "/cuts?q=regrid", "is it the right cut?")))
    body = f"""<div class="filters">
  <span class="f wide"><span>queue</span><span class="seg">{queues}</span></span>
  <span class="f"><span class="sub">{ask}</span></span>
  <span class="sp"></span><span id="bar" class="sub">loading&hellip;</span>
</div>
<div class="goal"><span id="goal" class="sub">loading&hellip;</span></div>
{warn}
<div id="cutwrap">
  <div class="cutdeck">{deck}<figure><img id="img">
    <figcaption class="sub">press <b>g</b> to see it without the grid</figcaption>
  </figure></div>
  <div class="sub" id="meta"></div>
  <div id="auto" class="autoline"></div>
  <div class="actbar"><div class="row">{btns}</div>
    <div class="row"><button data-act="skip">skip &middot; s</button>
      <button data-act="grid">grid on / off &middot; g</button></div></div>
</div>
<details open>
  <summary>what these answers decide</summary>
  {REGRID_HELP if mode == "regrid" else CUT_HELP}
  <div class="scroll"><table class="tbl" id="matrix"></table></div>
</details>
<script>const MODE = {json.dumps(mode)};</script><script src="/static/cut.js"></script>"""
    return shell("pad cuts", "/cuts", body, args, cls="label")


CUT_HELP = """<p class="hint">Nothing on this page moves an image. It writes one row per
  answer into <code>attributes</code> under <code>{CUT_ATTR}</code>, and the
  table below is the yardstick entry 38 is gated on: <b>precision</b> is how
  often a proposed cut is the right cut, <b>at worst</b> its
  exact 95% lower bound, <b>rows wrong</b> that bound against the whole group,
  and <b>artworks cut</b> the same for the drawings alone &mdash; how many
  drawings a booked pass would cut into cells if the true rate is as bad as
  the answers still allow. A sheet on the wrong lattice (<b>b</b>) counts
  against the cut but not against that last number: it makes junk cells, which
  a re-cut fixes, not a drawing in 30 pieces. That is the number the
  pass is booked or refused on, because the trade this detector already made
  once is that a missed sheet is recoverable and an artwork cut into 30 pieces
  is garbage in the corpus forever.</p>
  <p class="hint"><b>weak</b> is the share of the group decided by the
  embedding rather than by geometry &mdash; a 1xN strip or a 2x2, passed on a
  0.02 sheetness margin. If the two groups' precisions differ, that column is
  the reason, and the cheap pass is the one with less of it.</p>"""

# The re-grid queue is a different trade and the page has to say so: the cut is
# not in doubt here, the *cost of redoing it* is.
REGRID_HELP = """<p class="hint">Nothing on this page moves an image either. It
  writes one row per answer under <code>sheet_regrid</code>, and the question is
  not whether this is a sheet &mdash; it is one, and it is already cut. It is
  whether the cut the repaired pixels propose is <i>better than the one on
  disk</i>. <code>pad split --redo</code> retires every cell it replaces, taking
  its captions, vectors and <code>attrs</code> with it, so a re-cut that lands
  on the grid already there is correct and still pure waste: <b>wasted
  re-cuts</b> is that share over the whole queue, <b>worth cutting</b> its exact
  95% lower bound. About two in five are expected to be waste before a single
  answer is given &mdash; <code>dims()</code> reads the cut from the cells that
  survived and <code>split()</code> drops the blank and repeated ones, so a
  sheet with one empty frame reads as a smaller grid than it was cut on
  (docs/measured/README.md &sect; 14br).</p>"""


# TODO entry 95: is a sheet or a GIF montage described better whole or from its
# cells? One card per item, one A/B row per model, the side dealt by the probe
# so neither the page nor its json knows which arm is which - the key stays in
# the deck file and `ab_save` translates. One `image_facts` row per card, its
# value the whole card as json: the answers are read together or not at all.
# A second deck rides the same page (todo/139): the same image under two
# captions, where the subject judge cannot tell the prose apart (§ 14hs). A
# deck is its `image_facts` attr, its file in the store and the page's one-line
# question; a card's row names both arms (`a_is`, `b_is`), and the sheet deck's
# rows, written before there was a second one, name only `a_is`.
AB_DECKS = {
    "sheet": ("sheet_ab", "sheet_ab/deck.json",       # probes/sheet_cells.py deck
              "A and B are the whole image and its cells"),
    "caption": ("caption_ab", "caption_ab/deck.json",  # probes/merge_ablate.py deck
                "A and B are two ways of writing the caption"),
    # todo/139 step 7: the prefix student's paragraph against its teacher's
    "student": ("student_ab", "student_ab/deck.json",  # probes/prefix_caption.py deck
                "A and B are two ways of writing the caption"),
    # todo/139: Qwen3-VL-4B, 1.49x the 8B with the subject level (probes/cheap_teacher.py)
    "teacher4b": ("teacher4b_ab", "teacher4b_ab/deck.json",  # probes/cheap_teacher.py deck
                  "A and B are two ways of writing the caption"),
}


def ab_name(args):
    d = args.get("deck") if args else None
    d = d[0] if isinstance(d, list) else d
    return d if d in AB_DECKS else "sheet"


@lru_cache(maxsize=None)
def ab_deck(deck="sheet"):
    path = dbmod.STORE / AB_DECKS[deck][1]
    return json.loads(path.read_text()) if path.exists() else []


def ab_items(n=4, skip=(), deck="sheet"):
    done = {r[0] for r in q("SELECT image_id FROM image_facts WHERE attr=?", (AB_DECKS[deck][0],))}
    out = []
    for c in ab_deck(deck):
        if c["id"] in done or c["id"] in skip:
            continue
        out.append({"id": c["id"], "src": f"/f/{c['id']}?clean=1",
                    "note": c.get("note") or f"{c['cells']} cells",
                    "rows": [{"model": r["model"], "a": r["a"], "b": r["b"]}
                             for r in c["rows"]]})
        if len(out) >= n:
            break
    return out


def ab_save(d):
    deck = d.get("deck") if d.get("deck") in AB_DECKS else "sheet"
    card = next(c for c in ab_deck(deck) if c["id"] == int(d["id"]))
    val = {}
    for r in card["rows"]:
        got = d["rows"][r["model"]]
        side = {"a": r["a_is"], "b": r.get("b_is") or ("cells" if r["a_is"] == "whole" else "whole")}
        val[r["model"]] = {"pick": side.get(got["pick"], got["pick"]),
                           f"bad_{side['a']}": int(got["bad_a"]),
                           f"bad_{side['b']}": int(got["bad_b"])}
    with writer() as db:
        db.execute(pg.FACT, (card["id"], AB_DECKS[deck][0], "human", json.dumps(val), None, utcnow()))
        db.commit()
    return True


def ab_rows(n, skip=(), deck="caption"):
    """The same decks as /label's cards (owner, 2026-10-10: one place to
    label): one card per row of a deck card, because /label takes one answer a
    card, known by `ab:<deck>:<id>:<row>`. The made-up-subjects counts stay on
    /ab - two number boxes are not a swipe. The gate is re-read here, not only
    at the deal: a row retired since must not come up."""
    attr = AB_DECKS[deck][0]
    said = {i: json.loads(v) for i, v in q(
        "SELECT image_id, value FROM image_facts WHERE attr = ? AND source = 'human'", (attr,))}
    cards = ab_deck(deck)
    ok = {r[0] for r in q(f"SELECT id FROM images WHERE id = ANY(?) AND {pg.LIVE} AND {pg.gate_sql()}",
                          ([c["id"] for c in cards],))}
    out = []
    for c in cards:
        for r in c["rows"] if c["id"] in ok else ():
            k = f"ab:{deck}:{c['id']}:{r['model']}"
            if r["model"] in said.get(c["id"], {}) or k in skip:
                continue
            out.append({"id": c["id"], "key": k, "ta": r["a"], "tb": r["b"],
                        "imgs": [{"id": c["id"], "src": f"/f/{c['id']}?clean=1"}]})
            if len(out) >= n:
                return out
    return out


def ab_pick(key, pick=None):
    """One /label answer (or its undo, pick=None) merged into the card's one
    fact, in the arms' names as `ab_save` writes them."""
    _, deck, id_, model = key.split(":", 3)
    if pick not in ("a", "b", "tie", None):
        raise ValueError(pick)
    attr = AB_DECKS[deck][0]
    r = next(r for c in ab_deck(deck) if c["id"] == int(id_) for r in c["rows"] if r["model"] == model)
    side = {"a": r["a_is"], "b": r.get("b_is") or ("cells" if r["a_is"] == "whole" else "whole")}
    with writer() as db:
        old = db.execute("SELECT value FROM image_facts WHERE image_id = ? AND attr = ?"
                         " AND source = 'human'", (int(id_), attr)).fetchone()
        val = json.loads(old[0]) if old else {}
        val.pop(model, None)
        if pick:
            val[model] = {"pick": side.get(pick, pick)}
        if val:
            db.execute(pg.FACT, (int(id_), attr, "human", json.dumps(val), None, utcnow()))
        else:
            db.execute("DELETE FROM image_facts WHERE image_id = ? AND attr = ? AND source = 'human'",
                       (int(id_), attr))
        db.commit()
    return True


def ab_left(deck):
    """{have, target} in rows, /label's unit."""
    said = [json.loads(v) for (v,) in q(
        "SELECT value FROM image_facts WHERE attr = ? AND source = 'human'", (AB_DECKS[deck][0],))]
    return {"have": sum(len(v) for v in said), "target": sum(len(c["rows"]) for c in ab_deck(deck))}


def ab_stats(deck="sheet"):
    return {"judged": q("SELECT count(*) FROM image_facts WHERE attr=?", (AB_DECKS[deck][0],))[0][0],
            "total": len(ab_deck(deck))}


def ab_view(args):
    deck = ab_name(args)
    cards = ab_deck(deck)
    warn = "" if cards else (
        f'<p class="hint">No <code>{AB_DECKS[deck][1]}</code> in the store yet.</p>')
    rows = "".join(
        f'<div class="abrow" data-model="{m}"><h4>{m}</h4><div class="abpair">'
        + "".join(f'<div class="abtxt"><b>{s.upper()}</b><p data-side="{s}"></p>'
                  f'<label>made-up subjects <input type="number" min="0" value="0"'
                  f' data-bad="{s}"></label></div>' for s in ("a", "b"))
        + '</div><div class="row">'
        + "".join(f'<button data-pick="{p}">{t}</button>'
                  for p, t in (("a", "A is better"), ("tie", "tie"), ("b", "B is better")))
        + "</div></div>" for m in ([r["model"] for r in cards[0]["rows"]] if cards else ()))
    body = f"""<div class="filters">
  <span class="f"><a href="/ab?deck=sheet">sheets</a> &middot; <a href="/ab?deck=caption">captions</a></span>
  <span class="f"><span class="sub">which text describes what is drawn better?
    Blind: {AB_DECKS[deck][2]}, dealt at random per row.</span></span>
  <span class="sp"></span><span id="bar" class="sub">loading&hellip;</span>
</div>
{warn}
<div id="abwrap" data-deck="{deck}">
  <div class="cutdeck"><figure><img id="img"><figcaption class="sub" id="meta">
  </figcaption></figure></div>
  {rows}
  <div class="actbar"><div class="row"><button id="save" class="big yes">save &middot; enter</button>
    <button data-act="skip">skip</button></div></div>
</div>
<script src="/static/ab.js"></script>"""
    return shell("pad a/b", "/ab", body, args, cls="label")


# TODO entry 103: which of B and C is closer in style to A? Dealt by
# probes/style_triplets.py as `style:card` rows on A, which name the arm behind
# each side. The page gets image urls only: an arm on the card would be a
# hint, and the deck is how the arms are scored.
STYLE_CARD, STYLE_ANSWER = "style:card", "style:triplet"


def style_items(n=6, skip=()):
    r = q("SELECT d.image_id, d.value FROM image_facts d JOIN images i ON i.id = d.image_id"
          " WHERE d.attr = ? AND d.source = 'deal' AND i.state = 'live'"
          "   AND NOT (d.image_id = ANY(?::bigint[])) AND NOT EXISTS (SELECT 1 FROM image_facts h"
          "   WHERE h.image_id = d.image_id AND h.attr = ? AND h.source = 'human')"
          " ORDER BY d.at, d.image_id LIMIT ?", (STYLE_CARD, list(skip), STYLE_ANSWER, n))
    return [{"id": i, **{k: f"/f/{c[k] if k != 'a' else i}?clean=1" for k in "abc"}}
            for i, c in ((i, json.loads(v)) for i, v in r)]


def style_save(d):
    if d["pick"] not in ("b", "c", "none"):
        raise ValueError(d["pick"])
    with writer() as db:
        db.execute(pg.FACT, (int(d["id"]), STYLE_ANSWER, "human",
                             json.dumps({"pick": d["pick"]}), None, utcnow()))
        db.commit()


def style_stats():
    r = q("SELECT count(*) FILTER (WHERE attr = ?), count(*) FILTER (WHERE attr = ?)"
          " FROM image_facts WHERE attr IN (?, ?)",
          (STYLE_ANSWER, STYLE_CARD, STYLE_ANSWER, STYLE_CARD))[0]
    return {"judged": r[0], "total": r[1]}


# Ordering is always "most similar first" now. It used to flip with the method
# and with whether a cosine floor was set, which made sense while the table
# still held pairs above the veto - the borderline was somewhere in the middle
# of it. `pad dupes --apply` deletes the rows of every pair it retires, so
