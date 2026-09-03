"""Deterministic duplicate detection: exact bytes, then perceptual-hash distance."""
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


def judge(db, a, b, ok):
    """Record that a person looked at this pair and called it a duplicate, or not.

    Written to `verdicts`, not to `dupes`, and that is the whole point. A
    `dupes` row is derived: `record_pairs` deletes the method and rebuilds it,
    and `ingest.retire` deletes every row naming either side. This is
    hand-typed judgement that has to outlive both, which is why `verdicts` is
    the one table `retire` never clears - the same reason `is_pixel_art` and
    the `tag:` rows live there.

    The lower id owns the row and the model column carries the other, so the
    pair is the key. Same ordering `near` stores, so the two cannot disagree
    about which way round a pair is.
    """
    a, b = sorted((int(a), int(b)))
    db.execute("INSERT OR REPLACE INTO verdicts(image_id, model, ok, at)"
               " VALUES (?,?,?,?)", (a, f"dupe:{b}", int(bool(ok)), time.time()))
    db.commit()
    return a, b


def judged(db, pairs=None):
    """{(a, b): ok} for pairs a person has ruled on - all of them, or just these."""
    sql = ("SELECT image_id, CAST(substr(model, 6) AS INTEGER), ok FROM verdicts"
           " WHERE model LIKE 'dupe:%'")
    if pairs is not None:
        pairs = list(pairs)
        if not pairs:
            return {}
        sql += " AND (" + " OR ".join(["(image_id=? AND model=?)"] * len(pairs)) + ")"
    args = [x for a, b in (pairs or []) for x in (a, f"dupe:{b}")]
    return {(r[0], r[1]): r[2] for r in db.execute(sql, args)}


def calibration(db, cuts=CUTS):
    """What the judged pairs say the cosine cut-off should be.

    Yields (cut, n, true, precision, missed) per candidate: how many judged
    pairs sit at or above it, how many of those are really duplicates, and -
    the half a precision number on its own always hides - how many pairs a
    human called duplicates that a cut this high would throw away.

    Precision alone always improves by raising the cut, so reading it alone
    argues for 1.0 and a table that finds nothing. `missed` is what makes the
    trade visible: the cut worth having is the *lowest* one whose precision
    still holds, because every step up costs real duplicates.

    Joined back to `dupes` for the cosine rather than storing it beside the
    verdict: the score is derived and gets recomputed, the judgement does not.
    A pair whose row has since gone drops out of the count, which is honest -
    there is no score left to calibrate against.
    """
    rows = db.execute(
        "SELECT max(d.cos) cos, v.ok FROM verdicts v JOIN dupes d"
        "  ON d.a = v.image_id AND d.b = CAST(substr(v.model, 6) AS INTEGER)"
        " WHERE v.model LIKE 'dupe:%' AND d.cos IS NOT NULL AND d.cos > -2"
        " GROUP BY v.image_id, v.model").fetchall()
    true = sum(r[1] for r in rows)
    for c in cuts:
        seen = [r for r in rows if r[0] >= c]
        k = sum(r[1] for r in seen)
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
    import torch

    ids, v = vectors(db, table)
    if v is None:
        return 0
    done, last = 0, -1
    while True:
        rows = db.execute("SELECT rowid, a, b FROM dupes WHERE rowid > ? AND cos IS NULL"
                          " ORDER BY rowid LIMIT ?", (last, batch)).fetchall()
        if not rows:
            return done
        ab = np.array([(r[1], r[2]) for r in rows], np.int64)
        # searchsorted, not a dict: 84M python-level lookups per pass otherwise.
        # `vectors` returns ids sorted, which is what makes this legal
        ia, ib = (np.searchsorted(ids, ab[:, c]) for c in (0, 1))
        ok = ((ia < len(ids)) & (ib < len(ids)))
        ok &= (ids[np.minimum(ia, len(ids) - 1)] == ab[:, 0])
        ok &= (ids[np.minimum(ib, len(ids) - 1)] == ab[:, 1])
        # -2 for "no embedding to compare", which is outside the range of a
        # cosine, so every `cos >= cut` filter excludes it. Not NULL: the pending
        # set is `cos IS NULL`, and a row that can never be scored has to leave
        # it or it is re-read on every pass forever. `pad dupes` rebuilds the
        # table from scratch, so these are rescored when the embedding lands.
        cos = np.full(len(rows), -2.0, np.float32)
        if ok.any():
            a = torch.as_tensor(ia[ok], device=v.device)
            b = torch.as_tensor(ib[ok], device=v.device)
            # .float() before the product, not after: the vectors are fp16 and a
            # 1152-term fp16 accumulation is worth ~1e-3, which is the whole
            # distance between the 0.98 and 0.99 cut-offs
            cos[ok] = (v[a].float() * v[b].float()).sum(1).cpu().numpy()
        db.executemany("UPDATE dupes SET cos=? WHERE rowid=?",
                       [(float(c), r[0]) for c, r in zip(cos, rows)])
        db.commit()
        done, last = done + len(rows), rows[-1][0]
        if progress:
            progress(done)


def dedupe(db, cos=VETO, apply=False, progress=None):
    """Retire the higher id of every pair the embedding still calls a duplicate.

    Greedy over pairs, not over `components`: closure ran 61% of the corpus into
    one group, and the cosine does not stop that drift, because "a duplicates b"
    and "b duplicates c" does not make a a duplicate of c. Skipping a pair whose
    partner has already gone leaves exactly one survivor per pair without ever
    emptying a chain.

    The keeper is the lower id, i.e. the one ingested first - same rule as
    `record`, and the reason lands in `rejects` as "duplicate of <id>", so
    `pad restore --like 'duplicate%'` reverses the whole pass.
    """
    from . import ingest

    cur = db.execute("SELECT DISTINCT a, b FROM dupes WHERE cos >= ? ORDER BY a, b",
                     (cos,))
    # numpy, not a list of tuples: 7M pairs is 112MB this way and 800MB as
    # python objects, and the cursor cannot stay open while retire deletes rows.
    ab = np.fromiter((x for r in cur for x in r), np.int64).reshape(-1, 2)
    gone = set()
    for a, b in ab.tolist():
        if a in gone or b in gone:
            continue
        gone.add(b)
        if apply:
            row = db.execute("SELECT * FROM images WHERE id=?", (b,)).fetchone()
            if row:                                  # already retired by hand
                ingest.retire(db, row, f"duplicate of {a}")
        if progress and len(gone) % 1000 == 0:
            progress(len(gone))
    return len(gone)


def vectors(db, table="emb_image"):
    """(ids, L2-normalised vectors on the best device) from a vec0 table.

    One loader: dupes and outliers.isolation both want the whole matrix
    resident, and they had two copies of this that could drift on dtype.
    """
    import torch

    rows = db.execute(f"SELECT image_id, embedding FROM {table} ORDER BY image_id").fetchall()
    if not rows:
        return np.empty(0, np.int64), None
    ids = np.array([r[0] for r in rows])
    v = torch.from_numpy(np.frombuffer(b"".join(r[1] for r in rows), np.float32)
                         .reshape(len(rows), -1).copy())
    return ids, v.to("cuda" if torch.cuda.is_available() else "cpu", torch.float16)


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
        sim = v[i:i + chunk] @ v.T
        # +1: every row is its own nearest neighbour
        top, col = sim.topk(min(k + 1, len(ids)), dim=1)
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
