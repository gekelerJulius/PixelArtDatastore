"""Deterministic duplicate detection: exact bytes, then perceptual-hash distance."""
import os
import time

import numpy as np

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


def judge(db, pa, pb, kind, auto=None):
    """Record what a person says these two images are to each other.

    Keyed by path rather than by id, because half the pairs worth judging have
    one side in `rejects`, where there is no id left. See `pair_verdicts` in
    db.py. `auto` is what `variants.relation()` said at the time, stored beside
    the answer so the classifier can be scored against it later without having
    to re-run it on a corpus that has moved.
    """
    assert kind in KINDS, kind
    a, b = sorted((str(pa), str(pb)))
    db.execute("INSERT OR REPLACE INTO pair_verdicts (a, b, kind, auto, at)"
               " VALUES (?,?,?,?,?)", (a, b, kind, auto, time.time()))
    db.commit()
    return a, b


def judged(db, pairs=None):
    """{(a, b): kind} by path, for every judged pair or just these."""
    sql = "SELECT a, b, kind FROM pair_verdicts"
    args = []
    if pairs is not None:
        pairs = [tuple(sorted((str(x), str(y)))) for x, y in pairs]
        if not pairs:
            return {}
        sql += " WHERE " + " OR ".join(["(a=? AND b=?)"] * len(pairs))
        args = [x for pair in pairs for x in pair]
    return {(r[0], r[1]): r[2] for r in db.execute(sql, args)}


def low(k, n, conf=0.95):
    """The lower end of the exact binomial interval on k/n, or None for n=0.

    The house instrument for a proportion (`facets.py`, `probes/`), here
    because a precision quoted without one is the same non-result CLAUDE.md
    bans elsewhere: this file's own `copy` row has read 1.000 since the
    thirty-second judgement and its bound has not cleared BAR yet.
    """
    from scipy.stats import binomtest
    return binomtest(k, n).proportion_ci(confidence_level=conf).low if n else None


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
    rows = db.execute("SELECT ifnull(auto, 'undecided') a, kind, count(*)"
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

    Only pairs that still have a `dupes` row can appear: the cosine is derived
    and gets recomputed, the judgement does not, and a pair whose row has gone
    has no score left to calibrate against. That is most of the retired side,
    which is why the confusion matrix in `agreement` rather than this is what
    the retired queue is for.
    """
    rows = db.execute(
        "SELECT max(d.cos) cos, v.kind FROM pair_verdicts v"
        "  JOIN images ia ON ia.path = v.a JOIN images ib ON ib.path = v.b"
        "  JOIN dupes d ON (d.a = ia.id AND d.b = ib.id)"
        "                OR (d.a = ib.id AND d.b = ia.id)"
        " WHERE d.cos IS NOT NULL AND d.cos > -2"
        " GROUP BY v.a, v.b").fetchall()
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
        "SELECT sha256, group_concat(id) FROM images GROUP BY sha256 HAVING count(*) > 1"
    ).fetchall()
    for _, ids in rows:
        keep, *rest = [int(i) for i in ids.split(",")]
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

    rows = db.execute(f"SELECT id, {column} FROM images").fetchall()
    if len(rows) < 2:
        return
    ids = np.array([r[0] for r in rows])
    # reinterpret, not convert: XOR-distance is unaffected by the sign-bit
    # offset used to fit sqlite's INTEGER, and faiss wants the raw bytes
    codes = np.ascontiguousarray(
        np.array([r[1] for r in rows], np.int64).view(np.uint8).reshape(-1, 8))

    index = faiss.IndexBinaryFlat(64)
    index.add(codes)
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

    rows = [(keep, m, method, score[m])
            for keep, members in components(tap(pairs)).items()
            for m in members if m != keep]
    db.executemany(
        "INSERT OR REPLACE INTO dupes (a, b, method, score) VALUES (?,?,?,?)", rows)
    db.commit()
    return len(rows)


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
    db.execute("DELETE FROM dupes WHERE method=?", (method,))
    db.commit()
    sql = "INSERT OR REPLACE INTO dupes (a, b, method, score) VALUES (?,?,?,?)"
    buf = []
    for a, b, s in pairs:
        buf.append((a, b, method, s))
        if len(buf) >= batch:
            db.executemany(sql, buf)
            db.commit()
            buf = []
    db.executemany(sql, buf)
    db.commit()
    # counted, not accumulated: `near` emits each pair from both endpoints and
    # the primary key folds them together, so the insert count is roughly twice
    return db.execute(
        "SELECT count(*) FROM dupes WHERE method=?", (method,)).fetchone()[0]


def veto(db, table="emb_image", batch=200_000, progress=None):
    """Fill `dupes.cos`: the embedding's opinion of a pair the hash proposed.

    On this corpus a hash distance is a candidate generator, not an answer.
    1.2M images carry only 542k distinct phashes, so phash distance 0 is
    already 12.9M pairs, and by the 7-8 bit band the median cosine is 0.725
    against 0.666 for two images drawn at random - the band is noise, which is
    what the review tab showed. The embedding separates them: sha256 pairs,
    duplicates by definition, sit at 0.999 and above.

    Resumable, and it has to be: the pending set is `cos IS NULL`, walked in
    rowid order so a kill costs one batch. No index for it - one ordered pass
    over the table beats maintaining a partial index over 42M rows that is
    read exactly once.
    """
    ids, v = vectors(db, table)
    if v is None:
        return 0
    done, after = 0, -1
    while True:
        rows = db.execute("SELECT rowid, a, b FROM dupes WHERE rowid > ? AND cos IS NULL"
                          " ORDER BY rowid LIMIT ?", (after, batch)).fetchall()
        if not rows:
            return done
        ia, ib, ok = _index(ids, [(r[1], r[2]) for r in rows])
        # -2 for "no embedding to compare", which is outside the range of a
        # cosine, so every `cos >= cut` filter excludes it. Not NULL: the pending
        # set is `cos IS NULL`, and a row that can never be scored has to leave
        # it or it is re-read on every pass forever. `pad dupes` rebuilds the
        # table from scratch, so these are rescored when the embedding lands.
        cos = np.full(len(rows), -2.0, np.float32)
        if ok.any():
            cos[ok], v = _cos(v, ia[ok], ib[ok])
        db.executemany("UPDATE dupes SET cos=? WHERE rowid=?",
                       [(float(c), r[0]) for c, r in zip(cos, rows)])
        db.commit()
        done, after = done + len(rows), rows[-1][0]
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
    chunk_sim(), and it is the same fallback for the same reason: the offline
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


def last(path="i.path"):
    """SQL that is 1 for a suspected duplicate and 0 otherwise: the first
    ORDER BY key of every stage runner (TODO entry 16).

    An ORDER BY and never a WHERE. A duplicate is a relation, not a surplus
    image (CLAUDE.md), so nothing here decides it away: it is worked after the
    originals and a stage reaches zero pending only once it has done both. As a
    WHERE the same clause would leave those rows pending forever, which is the
    starvation rule.

    Suspected is an edge whose keeper is still in the corpus - or can no longer
    be named, which is not evidence that it is gone - that today's cosine has
    not cleared, and that no person has since called a frame or a different
    drawing. The cosine defers to itself only once it exists: an edge from the
    2026-08-31 pass was decided on pixels the old cleaner had blanked (§ 14bz),
    so `rescore` is what lets one lapse, and until then it holds.

    One primary-key seek per row on the path, the rest only for rows that have
    an edge: 1.18s over all 1.2M rows with a quarter of them suspect, measured
    on a temp table before this one existed. Ordering on the live `dupes` table
    instead was 12.0s, which is why the proposals are copied in here (`propose`).
    """
    return (f"EXISTS (SELECT 1 FROM dupe_edges e WHERE e.path = {path}"
            f" AND (e.cos IS NULL OR e.cos >= {VETO})"
            " AND (e.keeper IS NULL"
            "      OR EXISTS (SELECT 1 FROM images k WHERE k.path = e.keeper))"
            " AND NOT EXISTS (SELECT 1 FROM pair_verdicts v"
            "      WHERE v.a = min(e.path, e.keeper) AND v.b = max(e.path, e.keeper)"
            "        AND v.kind IN ('frame', 'different')))")


def from_rejects(src="rejects"):
    """The edges of every `duplicate of <id>` retirement in `src`, as one
    INSERT. The statement both `snapshot` and `ingest.restore` run, so a restore
    cannot delete the rejects row that names a keeper before the edge exists."""
    return ("INSERT OR IGNORE INTO dupe_edges"
            " (path, keeper_id, keeper, relation, origin, at)"
            " SELECT r.path, CAST(substr(r.reason, 14) AS INTEGER),"
            "  (SELECT i.path FROM main.images i"
            "    WHERE i.id = CAST(substr(r.reason, 14) AS INTEGER)),"
            f"  r.relation, 'dedupe', r.at FROM {src} r"
            " WHERE r.reason LIKE 'duplicate of %'")


def snapshot(db, backup=None):
    """Every duplicate retirement into `dupe_edges`. Idempotent; returns the
    number of edges held.

    `backup` is an older copy of the store (`backup-db.sh`, decompressed), and
    recovers what the live file has already lost: the edges of retirements a
    restore has since reversed, whose rejects rows are gone, and the keeper
    path of an id no live row carries any more. The id in a reason is only the
    id *as it was* - which is the reason the edge is stored by path at all.
    """
    db.execute(from_rejects())
    db.commit()
    if backup:
        db.execute("ATTACH DATABASE ? AS bk", (str(backup),))
        try:
            db.execute(from_rejects("bk.rejects"))
            db.execute("UPDATE dupe_edges SET keeper = (SELECT b.path FROM bk.images b"
                       " WHERE b.id = keeper_id) WHERE keeper IS NULL")
            db.commit()
        finally:
            db.execute("DETACH DATABASE bk")
    return db.execute("SELECT count(*) FROM dupe_edges").fetchone()[0]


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
    rows = db.execute("SELECT e.rowid, a.id, k.id FROM dupe_edges e"
                      " JOIN images a ON a.path = e.path"
                      " JOIN images k ON k.path = e.keeper").fetchall()
    done = 0
    for s in range(0, len(rows), batch):
        chunk = rows[s:s + batch]
        ia, ib, ok = _index(ids, [(r[1], r[2]) for r in chunk])
        if not ok.any():
            continue
        cos, v = _cos(v, ia[ok], ib[ok])
        db.executemany("UPDATE dupe_edges SET cos=? WHERE rowid=?",
                       [(float(c), r[0]) for c, r in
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
    """
    db.execute("DELETE FROM dupe_edges WHERE origin = 'veto'")
    db.execute(
        "INSERT OR IGNORE INTO dupe_edges"
        " (path, keeper_id, keeper, relation, cos, origin, at)"
        " SELECT ib.path, d.a, ia.path,"
        "  CASE WHEN ia.pix_sha = ib.pix_sha AND ia.pix_sha <> '' THEN 'copy'"
        "       WHEN ia.shape_sha = ib.shape_sha AND ia.shape_sha <> '' THEN 'recolour'"
        "  END, max(d.cos), 'veto', ?"
        " FROM dupes d JOIN images ia ON ia.id = d.a JOIN images ib ON ib.id = d.b"
        " WHERE d.cos >= ? GROUP BY d.b, d.a", (time.time(), cos))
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


def dedupe(db, apply=False, where="1", progress=None):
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
    which may keep. The edge is written before the retirement and the rejects
    row says `copy`, so the relation outlives a restore and a later
    `--relation-not copy` leaves it alone.
    """
    from . import ingest

    # two MIN subqueries, not one OR: each takes its own index (idx_sha,
    # idx_pix_sha) where the OR scans. min(a, NULL) is NULL in sqlite, hence
    # the coalesce on both sides.
    rows = db.execute(
        "SELECT id, path, bs, bp, (SELECT path FROM images WHERE id = bp) FROM ("
        " SELECT i.id, i.path,"
        "  (SELECT min(k.id) FROM images k WHERE k.sha256 = i.sha256 AND k.id < i.id) bs,"
        "  (SELECT min(k.id) FROM images k WHERE i.pix_sha <> ''"
        "    AND k.pix_sha = i.pix_sha AND k.id < i.id) bp"
        f" FROM images i WHERE ({where})) WHERE bs IS NOT NULL OR bp IS NOT NULL"
        " ORDER BY id").fetchall()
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
            row = db.execute("SELECT * FROM images WHERE id=?", (id_,)).fetchone()
            if row:                                  # already retired by hand
                db.execute("INSERT OR IGNORE INTO dupe_edges (path, keeper_id, keeper,"
                           " relation, origin, at) VALUES (?, ?, (SELECT path FROM"
                           " images WHERE id = ?), 'copy', 'apply', ?)",
                           (row["path"], keeper, keeper, time.time()))
                ingest.retire(db, row, f"duplicate of {keeper}")
                db.execute("UPDATE rejects SET relation = 'copy' WHERE path = ?",
                           (row["path"],))
                db.commit()
    return len(final)


def vectors(db, table="emb_image", device=None, where=None):
    """(ids, L2-normalised vectors on the best device) from a vec0 table.

    `where` is a SQL predicate over image_id, for a caller that wants a sample
    rather than the corpus: decoding 5.6M blobs to keep 200k of them is 40
    minutes of CPU for a probe that needs one (probes/pca_gate.py). It is
    interpolated, so it is for our own code, never for anything user-supplied.

    One loader: dupes and outliers.isolation both want the whole matrix
    resident, and they had two copies of this that could drift on dtype.
    """
    import torch

    # filled row by row into one preallocated fp16 array, not fetchall + join +
    # copy: that held the blobs, their concatenation and a float32 copy alive at
    # once, which is 3x the matrix - 41 GB at 3.15M x 1152 - and is the larger
    # half of why the pipeline was oom-killed inside `suspects._iso` at
    # MemoryMax=64G (docs/measured/bookkeeping.md § 14du). The return dtype was
    # always fp16, so casting on assignment loses nothing and halves what is
    # resident.
    # ids first, blobs second, and the blobs unordered: `ORDER BY image_id` over
    # the embedding column makes SQLite's sorter materialise every blob, and
    # `temp_store=MEMORY` means it does so in ours - 14.5 GB of sorter on top of
    # the matrix, which is most of the 21.1 GB this measured before. Ordering
    # 8-byte ids costs nothing and the row's slot is then known before it is read.
    filt = f" WHERE {where}" if where else ""
    order = {i: j for j, i in enumerate(
        i for i, in db.execute(
            f"SELECT image_id FROM {table}{filt} ORDER BY image_id"))}
    n = len(order)
    if not n:
        return np.empty(0, np.int64), None
    dim = len(db.execute(f"SELECT embedding FROM {table} LIMIT 1").fetchone()[0]) // 4
    ids = np.fromiter(order, np.int64, n)
    # zeros, not empty: a row retired between the two scans leaves its slot
    # unwritten, and a zero vector is cosine 0 to everything - a non-neighbour -
    # where uninitialised memory is a wrong emb_iso for whoever it lands beside.
    v = np.zeros((n, dim), np.float16)
    for i, e in db.execute(f"SELECT image_id, embedding FROM {table}{filt}"):
        j = order.get(i)
        if j is not None:          # arrived after the id scan; this is a snapshot
            v[j] = np.frombuffer(e, np.float32)
    v = torch.from_numpy(v)
    # PAD_DEVICE, and a fallback, for the same reason embed.DEVICE exists: this
    # runs while the pipeline holds the card, and a full 12GB is not a reason to
    # abort a pass that CPU can finish. It was one - two tests in the offline
    # suite died of `CUDA error: out of memory` whenever a caption job was up.
    want = device or os.environ.get("PAD_DEVICE") or (
        "cuda" if torch.cuda.is_available() else "cpu")
    try:
        return ids, v.to(want, torch.float16)
    except (torch.AcceleratorError, RuntimeError) as e:
        if want != "cuda":
            raise
        print(f"  vectors: {e.__class__.__name__} on cuda, falling back to cpu")
        return ids, v.to("cpu", torch.float16)


def sim_rows(n, budget=2 << 30):
    """Query rows per chunk that keep one `rows x n` fp16 matrix inside `budget`.

    A constant chunk makes the matrix scale with the corpus: 1024 was 1.4 GB at
    the 690k rows it was written for and 6.1 GB at 2.99M, and `chunk_sim`'s
    fallback then buys nothing because the CPU has no more room for it either.
    """
    return max(1, budget // (2 * max(n, 1)))


def chunk_sim(v, i, chunk, then=None):
    """(v[i:i+chunk] @ v.T, v), on the CPU instead if the card is full.

    `vectors()` guards the *copy* and this guards the *work*, which is where
    the card actually runs out: 845k x 768 fp16 is 1.2GB and fits in what a
    caption job leaves free, while one chunk x N similarity matrix is 3.4GB and
    does not. Without this the offline suite died of `CUDA error: out of
    memory` whenever a caption job was up - the same failure vectors() was
    written for, one line further down - and a real `pad dupes` pass aborted
    mid-corpus rather than finishing slower.

    `then` is what to do with the matrix, run *inside* the guard and returned in
    its place. Not a convenience: guarding the matmul alone left both callers
    doing a `topk` over a 3.4GB fp16 matrix one line outside the try, which
    allocates again and is where `test_ingest_and_dupes` died whenever the
    pipeline held the card. Every use of `sim` on the card belongs in here.

    `v` comes back because the fallback replaces it: moving it once is the
    point, retrying every chunk against a full card is not.
    """
    import torch

    while True:
        try:
            # `i` may be an index array instead of a start offset: `suspects._iso`
            # scores a scattered subset of the same corpus, and the guard below is
            # the whole reason to come through here for it. numpy, not a tensor, so
            # it still indexes `v` after the fallback moves it off the card.
            sim = (v[i] if hasattr(i, "__len__") else v[i:i + chunk]) @ v.T
            return (then(sim) if then else sim), v
        except (torch.OutOfMemoryError, RuntimeError) as e:
            if v.device.type != "cuda":
                raise
            print(f"  chunk_sim: {e.__class__.__name__} on cuda, falling back to cpu")
            v = v.cpu()


def semantic(db, table="emb_image", threshold=0.95, k=32, chunk=2048):
    """Cosine-similarity pairs from stored embeddings.

    An all-pairs matmul on the GPU beats 100k per-row KNN queries by orders of
    magnitude, and the vectors are already L2-normalised, so a dot product is
    the cosine. sqlite-vec stays for interactive single-image lookups.

    Capped at k neighbours per row for the reason `near` is: a blank-ish tile
    has 35k images inside cosine 0.995 of it, so the mean row has 859
    neighbours where the median has 1, and thresholding alone yields 5e8 pairs
    of which the degenerate cluster is nearly all.
    """
    import torch

    ids, v = vectors(db, table)
    if len(ids) < 2:
        return
    for i in range(0, len(ids), chunk):
        # +1: every row is its own nearest neighbour
        (top, col), v = chunk_sim(v, i, chunk,
                                  lambda s: s.topk(min(k + 1, len(ids)), dim=1))
        r, j = torch.nonzero(top >= threshold, as_tuple=True)
        c = col[r, j]
        # ordered, not filtered to the upper triangle - see `near`: with a k cap
        # the upper-triangle filter loses asymmetric edges and strands rows
        keep = (r + i) != c
        # .numpy() matters: a 1-element torch tensor used as a numpy index is
        # coerced through __index__ to a scalar, silently un-vectorising this
        for a, b, s in zip(ids[(r[keep] + i).cpu().numpy()], ids[c[keep].cpu().numpy()],
                           top[r[keep], j[keep]].float().cpu().numpy()):
            yield (int(a), int(b), float(s)) if a < b else (int(b), int(a), float(s))


# --- arrivals: the scraper keeps adding, and nobody runs `pad dupes` for it ---
# The owner's rule (2026-09-15): a proved copy is retired as `dedupe` always
# did, and a near-duplicate suspect gets its `dupe_edges` row and skips the
# captioners (pipeline.GATE), which is `last()` as a WHERE for new rows only -
# a person's `different`/`frame` in /pairs releases it the way it releases a
# suspect from the ordering. Backfilled rows say 'baseline': the corpus before
# this existed had its own passes (TODO entry 16), which this does not redo.
ARRIVAL = "dupes:arrival"
ARRIVAL_PENDING = ("SELECT id FROM images i WHERE shape_sha IS NOT NULL"
                   " AND id IN (SELECT image_id FROM emb_image)"
                   " AND NOT EXISTS (SELECT 1 FROM image_probes p WHERE p.image_id = i.id"
                   f" AND p.attr = '{ARRIVAL}')")


def arrive(db, limit=None, threshold=8, k=32):
    """Check each pending arrival against everything older. Returns rows done.

    `near`'s candidates and the veto's cosine, the same two instruments the
    corpus pass uses, restricted to edges whose keeper is the *older* image: a
    later arrival finds this one when its own turn comes.
    """
    import faiss

    from . import suspects

    ids = [r[0] for r in db.execute(ARRIVAL_PENDING + f" ORDER BY {last()}"
                                    + (f" LIMIT {int(limit)}" if limit else ""))]
    if not ids:
        return 0
    inn = ",".join(map(str, ids))
    dedupe(db, apply=True, where=f"i.id IN ({inn})")
    live = dict(db.execute(f"SELECT id, path FROM images WHERE id IN ({inn})"))
    rows = db.execute("SELECT id, phash FROM images WHERE phash IS NOT NULL").fetchall()
    all_ids = np.array([r[0] for r in rows])
    codes = np.ascontiguousarray(np.array([r[1] for r in rows], np.int64).view(np.uint8).reshape(-1, 8))
    index = faiss.IndexBinaryFlat(64)
    index.add(codes)
    row_of = {int(i): j for j, i in enumerate(all_ids)}
    mine = [i for i in live if i in row_of]
    cand = {}
    if mine:
        dist, nbr = index.search(codes[[row_of[i] for i in mine]], k + 1)
        for r, i in enumerate(mine):
            cand[i] = [int(all_ids[n]) for d, n in zip(dist[r], nbr[r])
                       if d <= threshold and n >= 0 and int(all_ids[n]) < i]
    vec = suspects.vectors(db, set(cand) | {c for cs in cand.values() for c in cs})
    now, edges, probes = time.time(), [], []
    for i, path in live.items():
        best = max(((float(vec[i] @ vec[c]), c) for c in cand.get(i, ()) if i in vec and c in vec),
                   default=(0.0, None))
        if best[0] >= VETO:
            edges.append((path, best[1], best[1], best[0], now))
        probes.append((i, ARRIVAL, "suspect" if best[0] >= VETO else "clear", best[0], "siglip2", now))
    db.executemany("INSERT OR IGNORE INTO dupe_edges (path, keeper_id, keeper, relation, cos, origin, at)"
                   " VALUES (?, ?, (SELECT path FROM images WHERE id = ?), NULL, ?, 'arrival', ?)", edges)
    db.executemany("INSERT OR REPLACE INTO image_probes VALUES (?,?,?,?,?,?)", probes)
    db.commit()
    return len(ids)
