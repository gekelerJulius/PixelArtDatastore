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
        while ok.any():
            # the third place this file runs out of card, after vectors() and
            # chunk_sim(), and it is the same fallback for the same reason: the
            # offline suite died here with `CUDA error: out of memory` whenever
            # a caption job held the 12GB, which is the one time the dev loop
            # has to work.
            try:
                a = torch.as_tensor(ia[ok], device=v.device)
                b = torch.as_tensor(ib[ok], device=v.device)
                # .float() before the product, not after: the vectors are fp16 and a
                # 1152-term fp16 accumulation is worth ~1e-3, which is the whole
                # distance between the 0.98 and 0.99 cut-offs
                cos[ok] = (v[a].float() * v[b].float()).sum(1).cpu().numpy()
                break
            except (torch.AcceleratorError, RuntimeError) as e:
                if v.device.type != "cuda":
                    raise
                print(f"  veto: {e.__class__.__name__} on cuda, falling back to cpu")
                v = v.cpu()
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


def vectors(db, table="emb_image", device=None):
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
            sim = v[i:i + chunk] @ v.T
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
