"""Deterministic duplicate detection: exact bytes, then perceptual-hash distance."""

import numpy as np

from . import util
from .db import utcnow

# The SigLIP2 cosine a pair has to clear to count as a duplicate. Calibrated
# against sha256, which is a duplicate by definition: 99.4% of those pairs sit
# at 0.995 and above, while pairs 7-8 bits apart in phash average the cosine of
# two images drawn at random. Reviewed by eye at 0.9/0.99/0.995/0.999 - 0.99 is
# where the weakest surviving pairs are recolours of one drawing, which is a
# duplicate for our purposes. Both the review tab and `dupes.dedupe` read it here.
VETO = 0.99


# The cut-offs the review tab reports precision at. A ladder rather than the
# judged values themselves: the point is to read one row and see where the
# number stops holding, and 0.001 either side of 0.99 is where every argument
# about this threshold has been.
CUTS = (0.95, 0.97, 0.98, 0.985, 0.99, 0.995, 0.999)

# The cut `last()` holds a suspect at, as SQL: a person's from /pairs when one
# is set, else VETO. A subquery and not a value spliced in, because
# `pipeline.GATE` is built once at import and a cut moved in the app has to
# reach the running lanes without a restart. Uncorrelated, so Postgres runs it
# once per statement as an InitPlan, not once per edge.
CUT = f"coalesce((SELECT value FROM settings WHERE key = 'dupe_cut'), {VETO})"


def cut(db):
    """The cut in force."""
    return db.execute(f"SELECT {CUT}").fetchone()[0]


def set_cut(db, value):
    """A person's cut from /pairs. Moves no row: an edge under it stops being
    a suspect by SQL alone, and setting it back makes it one again."""
    assert value in CUTS, value
    db.execute("INSERT INTO settings (key, value, at) VALUES ('dupe_cut', ?, ?)"
               " ON CONFLICT (key) DO UPDATE SET value = excluded.value, at = excluded.at",
               (float(value), utcnow()))
    db.commit()


KINDS = ("copy", "recolour", "frame", "different")

# What each answer of `variants.relation()` is *claiming to a reviewer*, which
# is not always its own name. `recolour-merged` is a recolour whose colour map
# merged two shades: the claim it makes is "recolour", so a person answering
# `recolour` has agreed with it. Scoring it against its own name instead threw
# away every correct answer it ever got - 3 of 3 on the corpus - and reported
# the class as unscored (TODO entry 16). `different canvas` claims nothing at
# all (`relation` says so in as many words: it may still be a rescaled copy),
# so it is counted and never scored, the same as no answer.
CLAIM = {"copy": "copy", "recolour": "recolour", "recolour-merged": "recolour"}

# Entry 16's bar. Both relations are proved exactly rather than scored, so a
# precision under this is a bug in `relation()` and not a threshold to tune -
# and it is a bar on the *lower bound*, because 32 of 32 is a point estimate of
# 1.000 and a lower bound of 0.891, which is the difference between "measured"
# and "not yet a denominator".
BAR = 0.98


def judge(db, a, b, kind, auto=None):
    """Record what a person says these two images are to each other.

    Keyed by id. It was keyed by *path* because half the pairs worth judging
    had one side in `rejects`, where there was no id left to key by - a
    retired image keeps its id now, so the workaround goes with the table.
    `auto` is what `variants.relation()` said at the time, stored beside the
    answer so the classifier can be scored against it later without having to
    re-run it on a corpus that has moved.
    """
    from . import answers
    assert kind in KINDS, kind
    a, b = sorted((int(a), int(b)))
    # through the answer log (entry 100): `kind` is what the pair's answers
    # resolve to, and a second look is a re-ask rather than an overwrite
    answers.record(db, "pair", a, kind, utcnow(), other=b)
    db.execute("UPDATE pair_verdicts SET auto = ? WHERE a_id = ? AND b_id = ?", (auto, a, b))
    db.commit()
    return a, b




def judged(db, pairs=None):
    """{(a_id, b_id): kind} for every judged pair or just these."""
    sql = "SELECT a_id, b_id, kind FROM pair_verdicts"
    args = []
    if pairs is not None:
        pairs = [tuple(sorted((int(x), int(y)))) for x, y in pairs]
        if not pairs:
            return {}
        sql += " WHERE (a_id, b_id) IN (SELECT * FROM unnest(?::bigint[], ?::bigint[]))"
        args = [[a for a, _ in pairs], [b for _, b in pairs]]
    return {(r[0], r[1]): r[2] for r in db.execute(sql, args)}


def low(k, n, conf=0.95):
    """The lower end of the exact binomial interval on k/n, or None for n=0.

    This file's own `copy` row has read 1.000 since the
    thirty-second judgement and its bound has not cleared BAR yet.
    """
    return util.ci(k, n, conf)[0]


def high(k, n, conf=0.95):
    """The upper end of the same interval, or None for n=0. A recall budget is
    spent against the worst case, so `medium.gate_loss` needs this end."""
    return util.ci(k, n, conf)[1]


def need(k, n, bar=BAR, cap=500):
    """How many further *agreements* it takes for `low(k, n)` to clear `bar`.

    The one question a reviewer working this queue asks - "am I done yet" - as
    a count of cards rather than a bench pass, which is the same thing
    `label_stats` answers for the attribute decks. Clean, this is 183 cards
    from nothing and 151 from where the corpus stands; None means further than
    `cap`, which on a proved relation means the misses are the thing to read
    rather than a number to label past.
    """
    if n and low(k, n) >= bar:
        return 0
    for more in range(1, cap + 1):
        if low(k + more, n + more) >= bar:
            return more
    return None


def agreement(db):
    """How often the exact classifier and a person say the same thing.

    The instrument this whole exercise is for. `copy` and `recolour` are
    provable, so a row off the diagonal there is a bug in `variants.relation`
    and not a matter of opinion; `frame` and `different` have no test, so the
    classifier never claims either and those columns are what the labels
    supply. Returns (counts, {auto: (n, precision, lower bound, cards left)}).

    A class the classifier does not claim - `undecided`, `different canvas` -
    is counted and carries no precision: there is nothing there to be right
    about, and a 1.000 printed against it would be a number about the reviewer.
    """
    rows = db.execute("SELECT coalesce(auto, 'undecided') a, kind, count(*)"
                      " FROM pair_verdicts GROUP BY 1, 2").fetchall()
    cells = {(r[0], r[1]): r[2] for r in rows}
    seen = sorted({r[0] for r in rows})
    prec = {}
    for a in seen:
        n = sum(v for (x, _), v in cells.items() if x == a)
        if a not in CLAIM:
            prec[a] = (n, None, None, None)
            continue
        hit = cells.get((a, CLAIM[a]), 0)
        prec[a] = (n, hit / n, low(hit, n), need(hit, n))
    return cells, prec


def calibration(db, cuts=CUTS):
    """What the judged pairs say the cosine cut-off should be.

    Yields (cut, n, true, precision, missed) per candidate: how many judged
    pairs sit at or above it, how many are duplicates a person would retire
    (`copy` only - see variants.py for why a recolour is not one), and how many
    such pairs a cut this high would throw away.

    Only pairs that still have an edge can appear: the cosine is derived and
    gets recomputed, the judgement does not, and a pair whose edge has gone has
    no score left to calibrate against.
    """
    rows = db.execute(
        "SELECT max(e.cos) cos, v.kind FROM pair_verdicts v"
        " JOIN dupe_edges e ON (e.a_id = v.a_id AND e.b_id = v.b_id)"
        "                   OR (e.a_id = v.b_id AND e.b_id = v.a_id)"
        " WHERE e.cos IS NOT NULL AND e.cos > -2"
        " GROUP BY v.a_id, v.b_id").fetchall()
    true = sum(r[1] == "copy" for r in rows)
    for c in cuts:
        seen = [r for r in rows if r[0] >= c]
        k = sum(r[1] == "copy" for r in seen)
        yield c, len(seen), k, (k / len(seen) if seen else None), true - k


def suggest(cal, target=0.95, min_n=20):
    """The lowest cut-off whose precision clears `target` on enough pairs.

    Lowest, not highest: see `calibration`. `min_n` is there because one judged
    pair at 0.999 is a precision of 1.000 and means nothing - this returns None
    until the sample can carry the claim, and the view says so rather than
    printing a number that looks decided.
    """
    for cut, n, _, prec, _ in cal:
        if n >= min_n and prec is not None and prec >= target:
            return cut
    return None


def exact(db):
    """Byte-identical files. Yields (keeper_id, dup_id)."""
    rows = db.execute(
        "SELECT array_agg(id ORDER BY id) FROM images WHERE state = 'live'"
        " GROUP BY sha256 HAVING count(*) > 1").fetchall()
    for (ids,) in rows:
        keep, *rest = ids
        for d in rest:
            yield keep, d, 0.0


def near(db, column="phash", threshold=8, k=32, block=20000):
    """Near-identical images by Hamming distance on a 64-bit perceptual hash.

    faiss does the search. The banded blocking this replaces was both slower
    and unbounded: 20k rows took 29.7s and built 24.9M candidate pairs as
    python tuples before scoring any of them, because on a corpus this
    repetitive a 7-bit band is not selective. faiss answers the same query -
    a bit-identical pair set - in 0.06s out of SIMD popcounts.

    k-nearest, not a radius: on 1.2M rows a phash radius of 8 is 2.6e9 pairs
    (dhash 2.1e10, and even radius 4 is 8.3e8), which is not the search cost -
    faiss answers in a second - but a billion python yields downstream. That
    is why this table only ever held sha256. Capping at k bounds the stream to
    n*k, and costs nothing that matters: a group larger than k stays whole
    because `components` still reaches its far side through the chain of
    mutual neighbours.
    """
    import faiss

    rows = db.execute(f"SELECT id, {column} FROM images WHERE state = 'live'").fetchall()
    if len(rows) < 2:
        return
    ids = np.array([r[0] for r in rows])
    # reinterpret, not convert: XOR-distance is unaffected by the sign-bit
    # offset the hashes were stored with, and faiss wants the raw bytes
    codes = np.ascontiguousarray(
        np.array([r[1] for r in rows], np.int64).view(np.uint8).reshape(-1, 8))

    index = faiss.IndexBinaryFlat(64)
    index.add(codes)
    # Four threads, not faiss's default of every core: the search is 4,096
    # queries against 9M codes, it took all 20 cores for 9.9s of a 40.9s call
    # (6.2 cores averaged over a backlog), and `clean`'s pool was what gave way
    # to it (§ 14hp). Upstream feeds this stage ~50 rows/s; four threads are
    # still above that.
    faiss.omp_set_num_threads(4)
    for i in range(0, len(codes), block):
        dist, nbr = index.search(codes[i:i + block], k + 1)   # +1: it finds itself
        r, j = np.nonzero(dist <= threshold)
        a, b = r + i, nbr[r, j]
        # ordered, not filtered to the upper triangle: kNN is asymmetric, so
        # `a < b` would drop the edge whenever the near one is the lower id and
        # is itself crowded - which stranded rows that had a duplicate. A pair
        # seen twice is free; `components` and `record` are both idempotent.
        keep = a != b
        for x, y, s in zip(ids[a[keep]], ids[b[keep]], dist[r, j][keep]):
            yield (int(x), int(y), float(s)) if x < y else (int(y), int(x), float(s))


def components(pairs):
    """{keeper: [ids]} for every connected group of more than one id, the keeper
    being the lowest id in the group.

    Union-find as the pairs stream past: one label per image, never an edge.
    scipy's connected_components is the usual answer and was used here, but it
    wants the whole edge list up front - which is precisely the thing that does
    not fit. At threshold 8 this corpus yields 40.7M phash pairs at 200k rows
    and about 1.6B at 1.25M; the search has been cheap since faiss, the pair
    list is what runs the machine out of memory.
    """
    parent = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]        # path halving
            x = parent[x]
        return x

    for a, b, *_ in pairs:
        parent.setdefault(a, a)
        parent.setdefault(b, b)
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)    # the lowest id keeps the group
    out = {}
    for x in parent:
        out.setdefault(find(x), []).append(x)
    return {k: sorted(v) for k, v in out.items() if len(v) > 1}


def record(db, pairs, method):
    """Store duplicates as one row per duplicate image, not one per pair.

    A set of n identical images has n(n-1)/2 pairs of which n-1 carry the
    answer, and every consumer of this table only ever asks "which images are
    the same thing" - so the transitive group is the answer and the pairs are
    scaffolding. Storing the pairs put both the list and the table beyond what
    fits; see `components`. Returns rows written.
    """
    score = {}

    def tap(ps):
        # the score kept for an image is that of the first edge that joined it
        # to its group: a representative distance, not a per-pair record
        for a, b, s in ps:
            score.setdefault(a, s)
            score.setdefault(b, s)
            yield a, b

    now = utcnow()
    rows = [(keep, m, method, score[m], now)
            for keep, members in components(tap(pairs)).items()
            for m in members if m != keep]
    db.executemany(EDGE, rows)
    db.commit()
    return len(rows)


# One statement for every proposing pass. `score` is the proposer's own number
# and `cos` is the embedder's, which `veto` fills: writing a score into `cos`
# is what emptied veto's pending set once already (revision 0002).
EDGE = ("INSERT INTO dupe_edges (a_id, b_id, origin, score, at)"
        " VALUES (?,?,?,?,?) ON CONFLICT (a_id, b_id, origin)"
        " DO UPDATE SET score = EXCLUDED.score, at = EXCLUDED.at")


def record_pairs(db, pairs, method, batch=50_000):
    """Store every pair as its own row, without the transitive collapse.

    `record` groups because the pair list was what did not fit; the k cap in
    `near` bounds it to n*k, so it now does. Closure has to come off for the
    hash methods because it is the wrong answer for them, not merely a costly
    one: at phash radius 8 a path of near-identical 24px sprites runs the
    length of the corpus, and 736,580 images - 61% of it - collapsed into one
    group of #160, a 4-colour tile. A pair is the reviewable unit; a keeper
    and a member forty hops away are not the same image and reviewing them as
    one tells you nothing about the threshold.

    Committed per batch, not once at the end: four writers share this file.
    Returns rows now stored for the method.
    """
    # the method is recomputed whole, so its old rows are stale, not history -
    # leaving them would mix the groups of an earlier run in with the pairs
    db.execute("DELETE FROM dupe_edges WHERE origin=?", (method,))
    db.commit()
    now, buf = utcnow(), []
    for a, b, sc in pairs:
        buf.append((a, b, method, sc, now))
        if len(buf) >= batch:
            db.executemany(EDGE, buf)
            db.commit()
            buf = []
    db.executemany(EDGE, buf)
    db.commit()
    # counted, not accumulated: `near` emits each pair from both endpoints and
    # the primary key folds them together, so the insert count is roughly twice
    return db.execute(
        "SELECT count(*) FROM dupe_edges WHERE origin=?", (method,)).fetchone()[0]


def veto(db, table="emb_image", batch=200_000, progress=None):
    """Fill `dupes.cos`: the embedding's opinion of a pair the hash proposed.

    On this corpus a hash distance is a candidate generator, not an answer.
    1.2M images carry only 542k distinct phashes, so phash distance 0 is
    already 12.9M pairs, and by the 7-8 bit band the median cosine is 0.725
    against 0.666 for two images drawn at random - the band is noise, which is
    what the review tab showed. The embedding separates them: sha256 pairs,
    duplicates by definition, sit at 0.999 and above.

    Resumable, and it has to be: the pending set is `cos IS NULL`, walked in
    key order so a kill costs one batch. No index for it - one ordered pass
    over the table beats maintaining a partial index over 42M rows that is
    read exactly once.
    """
    ids, v = vectors(db, table)
    if v is None:
        return 0
    done, after = 0, (-1, -1, "")
    while True:
        rows = db.execute(
            "SELECT a_id, b_id, origin FROM dupe_edges"
            " WHERE (a_id, b_id, origin) > (?, ?, ?) AND cos IS NULL"
            " ORDER BY a_id, b_id, origin LIMIT ?", (*after, batch)).fetchall()
        if not rows:
            return done
        ia, ib, ok = _index(ids, [(r[0], r[1]) for r in rows])
        # -2 for "no embedding to compare", which is outside the range of a
        # cosine, so every `cos >= cut` filter excludes it. Not NULL: the pending
        # set is `cos IS NULL`, and a row that can never be scored has to leave
        # it or it is re-read on every pass forever. `pad dupes` rebuilds the
        # table from scratch, so these are rescored when the embedding lands.
        cos = np.full(len(rows), -2.0, np.float32)
        if ok.any():
            cos[ok], v = _cos(v, ia[ok], ib[ok])
        db.executemany("UPDATE dupe_edges SET cos=? WHERE a_id=? AND b_id=?"
                       " AND origin=?",
                       [(float(c), *r) for c, r in zip(cos, rows)])
        db.commit()
        done, after = done + len(rows), tuple(rows[-1])
        if progress:
            progress(done)


def _index(ids, pairs):
    """(ia, ib, ok): positions of each pair's two ids in `ids`, and which pairs
    have both. searchsorted, not a dict: 84M python-level lookups per pass
    otherwise. `vectors` returns ids sorted, which is what makes this legal."""
    ab = np.array(pairs, np.int64).reshape(-1, 2)
    ia, ib = (np.searchsorted(ids, ab[:, c]) for c in (0, 1))
    ok = (ia < len(ids)) & (ib < len(ids))
    ok &= ids[np.minimum(ia, len(ids) - 1)] == ab[:, 0]
    ok &= ids[np.minimum(ib, len(ids) - 1)] == ab[:, 1]
    return ia, ib, ok


def _cos(v, ia, ib):
    """(cosines of the index pairs, v) - `v` back because the fallback moves it.

    The third place this file runs out of card, after vectors() and
    topk_sim(), and it is the same fallback for the same reason: the offline
    suite died here with `CUDA error: out of memory` whenever a caption job
    held the 12GB, which is the one time the dev loop has to work.
    """
    import torch

    while True:
        try:
            a = torch.as_tensor(ia, device=v.device)
            b = torch.as_tensor(ib, device=v.device)
            # .float() before the product, not after: the vectors are fp16 and a
            # 1152-term fp16 accumulation is worth ~1e-3, which is the whole
            # distance between the 0.98 and 0.99 cut-offs
            return (v[a].float() * v[b].float()).sum(1).cpu().numpy(), v
        except (torch.AcceleratorError, RuntimeError) as e:
            if v.device.type != "cuda":
                raise
            print(f"  dupes: {e.__class__.__name__} on cuda, falling back to cpu")
            v = v.cpu()


def last(id_="i.id"):
    """SQL that is true for a suspected duplicate and false otherwise: the
    first ORDER BY key of every stage runner (TODO entry 16).

    An ORDER BY and never a WHERE. A duplicate is a relation, not a surplus
    image (CLAUDE.md), so nothing here decides it away: it is worked after the
    originals and a stage reaches zero pending only once it has done both. As a
    WHERE the same clause would leave those rows pending forever, which is the
    starvation rule.

    Suspected is an edge that today's cosine has not cleared (`CUT`, which a
    person sets in /pairs) and that no person
    has since called a frame or a different drawing. The cosine defers to
    itself only once it exists: an edge from the 2026-08-31 pass was decided on
    pixels the old cleaner had blanked (§ 14bz), so `rescore` is what lets one
    lapse, and until then it holds.

    Three clauses shorter than it was. It had to check that the keeper is
    *still named* - an edge stored a keeper path, and a retired keeper had no
    row - which an id that survives retirement answers by existing. `snapshot`
    and `from_rejects`, which mined a rejects reason for the id it had
    destroyed, are gone with it.
    """
    # `a_id` is the suspect and `b_id` the image it is suspected of copying -
    # `arrive` writes (new, older) and `dedupe` writes (retired, keeper), and
    # the old edge keyed the suspect's path. Ordering on `b_id` would work the
    # *keepers* last, which is entry 16 backwards.
    return (f"EXISTS (SELECT 1 FROM dupe_edges e WHERE e.a_id = {id_}"
            f" AND (e.cos IS NULL OR e.cos >= {CUT})"
            " AND NOT EXISTS (SELECT 1 FROM pair_verdicts v"
            "      WHERE v.a_id = least(e.a_id, e.b_id)"
            "        AND v.b_id = greatest(e.a_id, e.b_id)"
            "        AND v.kind IN ('frame', 'different')))")


def first(select, where, limit=None, order="i.id", group="", id_="i.id"):
    """`{select} WHERE {where}{group} ORDER BY last(), {order} LIMIT n`, as a
    statement that does not read every pending row to answer it.

    The plain form made Postgres hash all ~2M suspect edges and sort the whole
    pending set to return 2048 rows: 1.2-3.1s a select on an idle store and
    8.5s under the pipeline, once per chunk per stage (2026-09-23). As two
    LIMITed halves - originals, then suspects - `UNION ALL` runs the second
    only when the first comes up short, and `(SELECT ...)` around `last()` is
    what keeps the planner from hoisting it back into that hash: a scalar
    subquery is a per-row index probe. sign 2,855ms -> 92, clean 1,978 -> 34,
    split 3,122 -> 97, arrival 1,172 -> 11, suspects 1,182 -> 6.

    `group` is a GROUP BY/HAVING tail, placed after the WHERE the probe joins.
    """
    tail = f", {order}" if order else ""
    if not limit:
        return f"{select} WHERE ({where}){group} ORDER BY {last(id_)}{tail}"
    o = f" ORDER BY {order}" if order else ""

    def half(neg):
        return (f"({select} WHERE ({where}) AND {'NOT ' if neg else ''}"
                f"(SELECT {last(id_)}){group}{o} LIMIT {int(limit)})")
    return (f"SELECT * FROM ({half(True)} UNION ALL {half(False)}) _first"
            f" LIMIT {int(limit)}")


def rescore(db, table="emb_image", batch=200_000, progress=None):
    """Today's cosine on every edge whose two sides are in the corpus and
    embedded. Returns how many were scored.

    A side with no vector yet keeps NULL rather than the -2 `veto` writes:
    here -2 would read as "scored, and below the cut", clearing a suspicion
    nobody has looked at. Restored rows get their vectors from `embed-image`,
    which works them last like every other stage - so this is run after that
    stage drains, and before the captioners reach them.
    """
    ids, v = vectors(db, table)
    if v is None:
        return 0
    rows = db.execute("SELECT a_id, b_id, origin FROM dupe_edges").fetchall()
    done = 0
    for s in range(0, len(rows), batch):
        chunk = rows[s:s + batch]
        ia, ib, ok = _index(ids, [(r[0], r[1]) for r in chunk])
        if not ok.any():
            continue
        cos, v = _cos(v, ia[ok], ib[ok])
        db.executemany("UPDATE dupe_edges SET cos=? WHERE a_id=? AND b_id=?"
                       " AND origin=?",
                       [(float(c), *r) for c, r in
                        zip(cos, (r for r, k in zip(chunk, ok) if k))])
        db.commit()
        done += int(ok.sum())
        if progress:
            progress(done)
    return done


def propose(db, cos=VETO):
    """Every live pair the cosine calls a duplicate, as an edge. Returns the count.

    Replaces the previous proposal wholesale, because `veto` re-scores on
    today's vectors and an older proposal may no longer hold. Retirement edges
    (`dedupe`, `apply`) are a record rather than a proposal, and stay.

    It used to copy the proposals out of a 42M-row `dupes` table into this one
    so that `last()` had something small to order on - 12.0s against 1.18s.
    One table now, so this is a self-insert over the hash origins.
    """
    db.execute("DELETE FROM dupe_edges WHERE origin = 'veto'")
    db.execute(
        "INSERT INTO dupe_edges (a_id, b_id, origin, relation, cos, at)"
        " SELECT d.a_id, d.b_id, 'veto',"
        "  CASE WHEN ia.pix_sha = ib.pix_sha AND ia.pix_sha <> '' THEN 'copy'"
        "       WHEN ia.shape_sha = ib.shape_sha AND ia.shape_sha <> '' THEN 'recolour'"
        "  END, max(d.cos), ?"
        " FROM dupe_edges d JOIN images ia ON ia.id = d.a_id"
        " JOIN images ib ON ib.id = d.b_id"
        " WHERE d.origin <> 'veto' AND d.cos >= ? AND ia.state = 'live'"
        " AND ib.state = 'live' GROUP BY d.a_id, d.b_id, ia.pix_sha, ib.pix_sha,"
        " ia.shape_sha, ib.shape_sha"
        " ON CONFLICT (a_id, b_id, origin) DO NOTHING", (utcnow(), cos))
    db.commit()
    return db.execute("SELECT count(*) FROM dupe_edges WHERE origin = 'veto'"
                      ).fetchone()[0]


def same_pixels(a, b):
    """True when two files decode to the same RGBA array, dimensions included."""
    from PIL import Image

    try:
        with Image.open(a) as x, Image.open(b) as y:
            p, q = np.asarray(x.convert("RGBA")), np.asarray(y.convert("RGBA"))
    except Exception:
        return False        # a file that will not open proves nothing
    return p.shape == q.shape and np.array_equal(p, q)


def dedupe(db, apply=False, where="true", progress=None):
    """Retire every image whose bytes, or whose source file's pixels, equal a
    lower id's. Returns how many are (or, without `apply`, would be) retired.

    Only a proved copy, and no cosine anywhere. A cut-off retired 417,268
    images on 2026-08-31 and a third were not copies (docs/measured/duplicates.md
    § 14by) - drawings the old cleaner had rendered to the same blank sat at
    cosine 1.0000 (§ 14bz). Equal `sha256` proves a copy by itself. Equal
    `pix_sha` only proposes one, because it hashes what `clean` wrote rather
    than what was scraped: of 2,176 images it alone called copies, 161 have
    original files that differ (§ 14cj), so the originals are decoded and
    compared before anything goes. This reads `images` and not the pairs a hash
    radius proposed. Everything short of that is an edge the stages work last.

    It was pairs at `cos >= VETO` with equal `pix_sha` until § 14ce's restore
    brought back 87,691 `sprites-5class` files: byte-identical to rows still in
    the corpus, never audited (their keeper had been retired), and - restored
    rows having no vector and no pair - invisible to a pass that needed both.

    The keeper is the lowest id in the family, i.e. the one ingested first, and
    a keeper that is itself a copy hands its own keeper down, so an edge never
    names a retired image. `where` narrows which images may be retired, never
    which may keep. The edge carries `relation = 'copy'`, which is what a later
    `--relation-not copy` restore reads - it used to be a column on the rejects
    row, written in a third statement after the retirement.
    """
    from . import ingest

    # two MIN subqueries, not one OR: each takes its own index (idx_sha,
    # idx_pix_sha) where the OR scans.
    rows = db.execute(
        "SELECT id, path, bs, bp, (SELECT path FROM images WHERE id = bp) FROM ("
        " SELECT i.id, i.path,"
        "  (SELECT min(k.id) FROM images k WHERE k.sha256 = i.sha256"
        "    AND k.state = 'live' AND k.id < i.id) bs,"
        "  (SELECT min(k.id) FROM images k WHERE i.pix_sha <> ''"
        "    AND k.pix_sha = i.pix_sha AND k.state = 'live' AND k.id < i.id) bp"
        f" FROM images i WHERE i.state = 'live' AND ({where})) _c"
        " WHERE bs IS NOT NULL OR bp IS NOT NULL ORDER BY id").fetchall()
    final = {}
    for n, (id_, path, bs, bp, bp_path) in enumerate(rows, 1):
        if progress and n % 1000 == 0:
            progress(n)
        # the keeper is the one the proof is about: a lower id with equal
        # cleaned pixels and different bytes is not proved to be this file
        if bs is None and not same_pixels(path, bp_path):
            continue
        # only a retired id hands its keeper down, so an unproved one keeps its own
        final[id_] = keeper = final.get(bs or bp, bs or bp)
        if apply:
            row = db.execute("SELECT * FROM images WHERE id=? AND state='live'",
                             (id_,)).fetchone()
            if row:                                  # already retired by hand
                db.execute(
                    "INSERT INTO dupe_edges (a_id, b_id, origin, relation, at)"
                    " VALUES (?, ?, 'apply', 'copy', ?)"
                    " ON CONFLICT (a_id, b_id, origin) DO UPDATE"
                    " SET relation = 'copy'", (id_, keeper, utcnow()))
                ingest.retire(db, row, f"duplicate of {keeper}")
    return len(final)


# a server-side cursor's name is unique per session, and two loads in one
# process is normal (dupes then outliers).


# Binary COPY rather than a cursor over `halfvec` values: psycopg decodes each
# one on its own, 3,003 rows/s, and `suspects._iso` loads the whole corpus on
# every pipeline start - 24-30 minutes a restart with the vec lane, and so the
# captioners' gate, waiting on it. A binary row here is fixed-width, so a
# buffer of them is one `np.frombuffer`: 131,618 rows/s on the same 150k-row
# sample, identical ids and values (2026-09-23). The layout is COPY's own
# (per row: an int16 field count, then int32 length + value per field) and
# pgvector's halfvec_send (int16 dim, int16 unused, dim big-endian halves).
_ID = np.dtype([("nf", ">i2"), ("l1", ">i4"), ("id", ">i8")])


def _row(dim):
    return np.dtype([("nf", ">i2"), ("l1", ">i4"), ("id", ">i8"), ("l2", ">i4"),
                     ("dim", ">i2"), ("un", ">i2"), ("v", ">f2", (dim,))])


def _copy(db, sql, dtype):
    """Yield the rows of `sql` as structured arrays of `dtype`, a buffer at a time."""
    buf, head = bytearray(), 19     # the COPY BINARY signature, flags, extension
    with db.pg.cursor().copy(f"COPY ({sql}) TO STDOUT (FORMAT BINARY)") as cp:
        for data in cp:
            buf += data
            if head:
                if len(buf) < head:
                    continue
                del buf[:head]
                head = 0
            k = len(buf) // dtype.itemsize * dtype.itemsize
            if k:
                yield np.frombuffer(bytes(buf[:k]), dtype)
                del buf[:k]
    assert bytes(buf) == b"\xff\xff", "COPY BINARY: rows were not fixed-width"


def vectors(db, table="emb_image", device=None, where=None, live=True):
    """(ids, L2-normalised vectors on the best device) from a halfvec table.

    `where` is a SQL predicate over image_id, for a caller that wants a sample
    rather than the corpus: decoding 5.6M blobs to keep 200k of them is 40
    minutes of CPU for a probe that needs one (probes/pca_gate.py). It is
    interpolated, so it is for our own code, never for anything user-supplied.

    One loader: dupes and outliers.isolation both want the whole matrix
    resident, and they had two copies of this that could drift on dtype.
    """
    import torch

    # filled row by row into one preallocated fp16 array, not fetchall + join +
    # copy: that held the vectors, their concatenation and a float32 copy alive
    # at once, which is 3x the matrix - 41 GB at 3.15M x 1152 - and is the
    # larger half of why the pipeline was oom-killed inside `suspects._iso` at
    # MemoryMax=64G (docs/measured/bookkeeping.md § 14du).
    #
    # A server-side cursor, so the rows arrive in batches rather than as one
    # 15 GB result set in the client. The two-pass id-then-blob dance this
    # replaces was working around SQLite's sorter materialising every blob in
    # our own `temp_store=MEMORY` - 14.5 GB on top of the matrix - and an
    # ORDER BY here is the server's problem and is not paid at all: the slot
    # comes from the id map built in the first pass, as before.
    # `state = 'live'` is this loader's job now. Under the old schema a retired
    # image's vector was moved to `emb_retired`, so this table held only live
    # rows by construction; ids are immutable now and the vector stays put, so
    # a retired row left in the matrix would be its own nearest neighbour
    # forever. A semi-join against a 6.6M-row table, not an EXISTS per row.
    # `live=False` is for a probe that reads what was retired (TODO entry 48);
    # it then says which states it means in `where`.
    filt = " WHERE " + " AND ".join(
        (["image_id IN (SELECT id FROM images WHERE state = 'live')"] if live else [])
        + ([where] if where else []) or ["TRUE"])
    ids = np.concatenate([np.empty(0, np.int64)] + [
        a["id"].astype(np.int64) for a in _copy(
            db, f"SELECT image_id FROM {table}{filt} ORDER BY image_id", _ID)])
    n = len(ids)
    if not n:
        return ids, None
    dim = db.execute(f"SELECT vector_dims(v) FROM {table} LIMIT 1").fetchone()[0]
    # zeros, not empty: a row retired between the two scans leaves its slot
    # unwritten, and a zero vector is cosine 0 to everything - a non-neighbour -
    # where uninitialised memory is a wrong emb_iso for whoever it lands beside.
    v = np.zeros((n, dim), np.float16)
    for a in _copy(db, f"SELECT image_id, v FROM {table}{filt}", _row(dim)):
        got = a["id"].astype(np.int64)
        j = np.minimum(np.searchsorted(ids, got), n - 1)
        hit = ids[j] == got        # arrived after the id scan; this is a snapshot
        v[j[hit]] = a["v"][hit]
    v = torch.from_numpy(v)
    # this runs while the pipeline holds the card, and a full 12GB is not a
    # reason to abort a pass that CPU can finish: util.device() falls back when
    # there is no context to be had, and this when there is one but no room.
    want = device or util.device()
    try:
        return ids, v.to(want, torch.float16)
    except (torch.AcceleratorError, RuntimeError) as e:
        if want != "cuda":
            raise
        print(f"  vectors: {e.__class__.__name__} on cuda, falling back to cpu")
        return ids, v.to("cpu", torch.float16)


def topk_sim(v, rows, k, budget=1 << 30, q=None):
    """(values, columns): each of `v[rows]`'s k highest cosines against all of
    `v`, itself excluded (self is scored -2), as numpy. `q` instead of `rows`
    is query vectors that are not rows of `v` - an arrival newer than a cached
    corpus - so nothing is excluded.

    The corpus is streamed through the card in column blocks and a running
    top-k is merged per block, so the card holds the queries, one block and
    one `len(rows) x block` matrix sized from `budget` - never the corpus. The
    `chunk_sim` this replaces needed all of `v` resident: at 6.1M x 1152 that is
    14 GB of fp16 on a 12 GB card, so it fell back to a CPU fp16 matmul and
    `suspects._iso` held the vec lane for 40+ minutes on one 4,096-row arrival
    batch with nothing written (2026-09-23), starving `reject` behind it.
    Exact, not a sample: a sampled corpus shifts every isolation score the
    frozen suspects model was fit on.

    `v` may live on either device; a CPU `v` costs one host-to-card copy of
    the corpus per call, so callers pass thousands of rows at once. On a full
    card the budget shrinks before the CPU is tried, and the CPU path is fp32
    because torch's fp16 CPU matmul is the slow path that caused the stall.
    """
    import torch

    dev = util.device()
    # a row id no query can match, so `own` below is all False
    rows = torch.as_tensor(np.asarray(rows if q is None else np.full(len(q), -1)),
                           dtype=torch.long)
    n, k = v.shape[0], min(k, v.shape[0])
    while True:
        dt = torch.float16 if dev == "cuda" else torch.float32
        try:
            qq = (v[rows.to(v.device)] if q is None else q).to(dev, dt)
            rr = rows.to(dev)
            at = torch.arange(len(rows), device=dev)
            cols = max(k, budget // (qq.element_size() * max(len(rows), 1)))
            top = torch.full((len(rows), k), -2.0, device=dev, dtype=dt)
            col = torch.full((len(rows), k), -1, device=dev, dtype=torch.long)
            for c in range(0, n, cols):
                sim = qq @ v[c:c + cols].to(dev, dt, non_blocking=True).T
                own = (rr >= c) & (rr < c + sim.shape[1])
                sim[at[own], rr[own] - c] = -2
                bv, bc = sim.topk(min(k, sim.shape[1]), dim=1)
                del sim
                top, j = torch.cat([top, bv], 1).topk(k, dim=1)
                col = torch.cat([col, bc + c], 1).gather(1, j)
            return top.float().cpu().numpy(), col.cpu().numpy()
        except torch.OutOfMemoryError:
            if dev != "cuda":
                raise
            torch.cuda.empty_cache()
            if budget > 64 << 20:
                budget //= 4
                continue
            print("  topk_sim: card full at a 64 MB block, falling back to cpu", flush=True)
            dev = "cpu"


def semantic(db, table="emb_image", threshold=0.95, k=32, chunk=2048):
    """Cosine-similarity pairs from stored embeddings.

    An all-pairs matmul on the GPU beats 100k per-row KNN queries by orders of
    magnitude, and the vectors are already L2-normalised, so a dot product is
    the cosine. The HNSW index stays for interactive single-image lookups.

    Capped at k neighbours per row for the reason `near` is: a blank-ish tile
    has 35k images inside cosine 0.995 of it, so the mean row has 859
    neighbours where the median has 1, and thresholding alone yields 5e8 pairs
    of which the degenerate cluster is nearly all.
    """
    ids, v = vectors(db, table)
    if len(ids) < 2:
        return
    for i in range(0, len(ids), chunk):
        top, col = topk_sim(v, np.arange(i, min(i + chunk, len(ids))), min(k, len(ids) - 1))
        # ordered, not filtered to the upper triangle - see `near`: with a k cap
        # the upper-triangle filter loses asymmetric edges and strands rows.
        # Self is already scored -2, below any threshold.
        r, j = np.nonzero(top >= threshold)
        for a, b, s in zip(ids[r + i], ids[col[r, j]], top[r, j]):
            yield (int(a), int(b), float(s)) if a < b else (int(b), int(a), float(s))


# --- arrivals: the scraper keeps adding, and nobody runs `pad dupes` for it ---
# The owner's rule (2026-09-15): a proved copy is retired as `dedupe` always
# did, and a near-duplicate suspect gets its `dupe_edges` row and skips the
# captioners (pipeline.GATE), which is `last()` as a WHERE for new rows only -
# a person's `different`/`frame` in /pairs releases it the way it releases a
# suspect from the ordering. Backfilled rows say 'baseline': the corpus before
# this existed had its own passes (TODO entry 16), which this does not redo.
ARRIVAL = "dupes:arrival"


def arrive(db, limit=None, threshold=8, k=32):
    """Check each pending arrival against everything older. Returns rows done.

    `near`'s candidates and the veto's cosine, the same two instruments the
    corpus pass uses, restricted to edges whose keeper is the *older* image: a
    later arrival finds this one when its own turn comes.
    """
    import faiss

    from . import suspects

    from . import pg

    ids = [r[0] for r in db.execute(first(
        "SELECT id FROM images i", pg.pending("arrival"), limit))]
    if not ids:
        return 0
    # interpolated, not a parameter: `where` is a SQL fragment `dedupe` splices
    # into a subquery, and these are ints straight out of the store
    dedupe(db, apply=True, where=f"i.id IN ({','.join(map(str, ids))})")
    live = dict(db.execute("SELECT id, path FROM images WHERE id = ANY(?)", (ids,)))
    # One binary COPY read as a numpy record, and a binary search where the
    # dict was: as `fetchall`, two list comprehensions and a 9M-entry dict this
    # was 17.3s a call against 5.8s (2026-10-09, 8.97M live rows), all of it
    # Python holding the GIL the other lanes' threads wait on - the stage ran
    # 9-16 rows/s in the pipeline (§ 14hp). psycopg's own row
    # parser is that same per-row Python. 19 bytes of header, 2 of trailer,
    # and each row is a field count and two length-prefixed int8s.
    with db.pg.cursor() as cur, cur.copy(
            "COPY (SELECT id, phash FROM images WHERE state = 'live' AND phash IS NOT NULL)"
            " TO STDOUT (FORMAT BINARY)") as cp:
        buf = b"".join(map(bytes, cp))
    got = np.frombuffer(buf[19:-2], [("n", ">i2"), ("l1", ">i4"), ("id", ">i8"),
                                     ("l2", ">i4"), ("ph", ">i8")])
    order = np.argsort(got["id"])
    all_ids = got["id"][order].astype(np.int64)
    codes = np.ascontiguousarray(
        got["ph"][order].astype(np.int64).view(np.uint8).reshape(-1, 8))
    index = faiss.IndexBinaryFlat(64)
    index.add(codes)
    # Four threads, not faiss's default of every core: the search is 4,096
    # queries against 9M codes, it took all 20 cores for 9.9s of a 40.9s call
    # (6.2 cores averaged over a backlog), and `clean`'s pool was what gave way
    # to it (§ 14hp). Upstream feeds this stage ~50 rows/s; four threads are
    # still above that.
    faiss.omp_set_num_threads(4)
    want = np.array(sorted(live), np.int64)
    pos = np.searchsorted(all_ids, want).clip(max=len(all_ids) - 1)
    here = all_ids[pos] == want
    cand = {}
    if here.any():
        dist, nbr = index.search(codes[pos[here]], k + 1)
        for r, i in enumerate(want[here].tolist()):
            cand[i] = [int(all_ids[n]) for d, n in zip(dist[r], nbr[r])
                       if d <= threshold and n >= 0 and int(all_ids[n]) < i]
    vec = suspects.vectors(db, set(cand) | {c for cs in cand.values() for c in cs})
    now, edges, facts, stamp = utcnow(), [], [], []
    for i in live:
        best = max(((float(vec[i] @ vec[c]), c)
                    for c in cand.get(i, ()) if i in vec and c in vec),
                   default=(0.0, None))
        if best[0] >= VETO:
            edges.append((i, best[1], best[0], now))
        facts.append((i, ARRIVAL, "probe:siglip2",
                      "suspect" if best[0] >= VETO else "clear", best[0], now))
        # the stamp is what makes the row stop pending, and it is written in
        # the same transaction as the fact it stamps (pg.py, redesign § 5)
        stamp.append((now, i))
    db.executemany("INSERT INTO dupe_edges (a_id, b_id, origin, cos, at)"
                   " VALUES (?, ?, 'arrival', ?, ?)"
                   " ON CONFLICT (a_id, b_id, origin) DO NOTHING", edges)
    db.executemany(
        "INSERT INTO image_facts (image_id, attr, source, value, conf, at)"
        " VALUES (?,?,?,?,?,?) ON CONFLICT (image_id, attr, source) DO UPDATE"
        " SET value = EXCLUDED.value, conf = EXCLUDED.conf, at = EXCLUDED.at",
        facts)
    db.executemany("UPDATE images SET arrival_at = ? WHERE id = ?", stamp)
    db.commit()
    return len(ids)
