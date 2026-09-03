"""near() must find exactly the pairs within the Hamming threshold.

The brute-force comparison here is the specification: faiss replaced a
hand-rolled banded blocking scheme, and "same pairs as scoring every pair"
is the only property that mattered about either implementation.
"""
import numpy as np

from pad import dupes
from pad.db import connect


def _store(n=400, seed=0):
    """An in-memory images table of random phashes, with near-duplicates."""
    rng = np.random.default_rng(seed)
    db = connect(":memory:")
    h = rng.integers(-(2 ** 63), 2 ** 63 - 1, n, dtype=np.int64)
    # plant deliberate near-duplicates: flip a few bits of some existing rows
    for i in range(0, n, 40):
        flip = np.int64(sum(1 << b for b in rng.choice(64, 3, replace=False)))
        h = np.append(h, h[i] ^ flip)
    for i, v in enumerate(h, 1):
        db.execute(
            "INSERT INTO images (id, path, sha256, added_at, width, height,"
            " pixel_scale, n_colors, palette, has_alpha, alpha_ratio, format,"
            " bytes, phash, dhash) VALUES (?,?,'x',0,8,8,1,4,'[]',0,0.0,'PNG',1,?,0)",
            (i, f"/tmp/{i}.png", int(v)))
    return db, h


def _brute(h, threshold):
    u = h.view(np.uint64)
    return {(i + 1, j + 1)
            for i in range(len(u)) for j in range(i + 1, len(u))
            if int(np.bitwise_count(u[i] ^ u[j])) <= threshold}


def test_near_matches_brute_force():
    db, h = _store()
    for threshold in (0, 4, 8, 12):
        got = {(a, b) for a, b, _ in dupes.near(db, threshold=threshold)}
        assert got == _brute(h, threshold), f"threshold {threshold}"


def test_near_reports_the_real_distance():
    db, h = _store()
    u = h.view(np.uint64)
    for a, b, d in dupes.near(db, threshold=8):
        assert d == float(np.bitwise_count(u[a - 1] ^ u[b - 1]))


def test_near_blocks_do_not_change_the_answer():
    """The block size is a memory bound, not a parameter of the result."""
    db, _ = _store()
    whole = sorted(dupes.near(db, threshold=8, block=10_000))
    assert sorted(dupes.near(db, threshold=8, block=7)) == whole


def test_near_needs_two_rows():
    db, _ = _store(n=0)
    db.execute("DELETE FROM images")
    assert list(dupes.near(db)) == []


def test_record_stores_groups_not_pairs(tmp):
    """n mutual duplicates must cost n-1 rows, not n(n-1)/2."""
    from pad.db import connect

    db = connect(tmp / "g.db")
    # 1-2-3 is one chain, 4-5 a separate pair; transitivity must merge the chain
    pairs = [(1, 2, 1.0), (2, 3, 2.0), (1, 3, 3.0), (4, 5, 4.0)]
    assert dupes.record(db, iter(pairs), "phash") == 3

    rows = db.execute("SELECT a, b, score FROM dupes ORDER BY b").fetchall()
    assert [(r[0], r[1]) for r in rows] == [(1, 2), (1, 3), (4, 5)], rows
    assert rows[0][2] == 1.0, "score of the edge that joined the image"
    print("  record: transitive groups, one row per duplicate, lowest id keeps")


def test_near_caps_neighbours_without_splitting_the_group():
    """k bounds the stream, not the answer: a clique larger than k still comes
    back as one component, because the union-find walks the chain of mutual
    neighbours. This is what makes the method runnable on the real corpus, so
    it is the property to keep."""
    db, _ = _store(n=0)
    db.execute("DELETE FROM images")
    for i in range(1, 41):                  # 40 rows, all within 2 bits of 0
        h = 0 if i == 1 else (1 << (i % 62)) | (1 << ((i * 7) % 62))
        db.execute(
            "INSERT INTO images (id, path, sha256, added_at, width, height,"
            " pixel_scale, n_colors, palette, has_alpha, alpha_ratio, format,"
            " bytes, phash, dhash) VALUES (?,?,'x',0,8,8,1,4,'[]',0,0.0,'PNG',1,?,0)",
            (i, f"/tmp/{i}.png", h))
    pairs = list(dupes.near(db, threshold=4, k=5))
    assert len(pairs) <= 40 * 5, "the point of k is that the stream is bounded"
    groups = dupes.components((a, b) for a, b, _ in pairs)
    assert sorted(groups[1]) == list(range(1, 41)), groups


def test_record_pairs_keeps_pairs_apart(tmp):
    """The chain 1-2-3 is three images and two pairs, not one group of three.
    `record` collapses it; on a hash radius that collapse is what swallowed
    61% of the real corpus, so the pair methods must not do it."""
    from pad.db import connect

    db = connect(tmp / "p.db")
    pairs = [(1, 2, 1.0), (2, 3, 2.0), (4, 5, 4.0)]
    assert dupes.record_pairs(db, iter(pairs), "phash", batch=2) == 3
    rows = db.execute("SELECT a, b, score FROM dupes ORDER BY a").fetchall()
    assert [tuple(r) for r in rows] == [(1, 2, 1.0), (2, 3, 2.0), (4, 5, 4.0)]

    # both directions of one pair are one row, and a rerun replaces, not appends
    assert dupes.record_pairs(db, iter([(1, 2, 1.0), (1, 2, 1.0)]), "phash") == 1


def test_veto_scores_pairs_and_resumes(tmp):
    """The veto is what makes the hash methods usable, so the properties that
    matter are: the cosine it writes is the real one, a pair whose image has no
    embedding stays NULL rather than becoming a 0 that reads as "rejected", and
    a second pass has nothing left to do."""
    from pad.db import connect, vec_table

    db = connect(tmp / "v.db")
    vec_table(db, "emb_image", 4)
    v = {1: [1.0, 0.0, 0.0, 0.0], 2: [1.0, 0.0, 0.0, 0.0], 3: [0.0, 1.0, 0.0, 0.0]}
    for i, e in v.items():
        db.execute("INSERT INTO emb_image (image_id, embedding) VALUES (?, ?)",
                   (i, np.array(e, np.float32).tobytes()))
    dupes.record_pairs(db, iter([(1, 2, 0.0), (1, 3, 4.0), (1, 9, 8.0)]), "phash")

    assert dupes.veto(db) == 3
    got = dict(db.execute("SELECT b, cos FROM dupes").fetchall())
    assert got[2] == 1.0 and abs(got[3]) < 1e-3, got
    # -2, not NULL and not 0.0: it must fail every `cos >= cut` filter and it
    # must leave the pending set, or the pass re-reads it forever
    assert got[9] == -2.0, got
    assert dupes.veto(db) == 0, "the pending set is `cos IS NULL`"


def test_dedupe_keeps_one_of_every_pair(tmp):
    """The property that matters is that no pair loses both sides. A chain
    1-2-3 is two pairs, and retiring the higher id of each would take 2 and 3
    and leave 3 with nothing it duplicates; the greedy skip has to stop that.
    Pairs below the cut-off, and pairs the veto never scored, stay put."""
    from pad.db import connect

    db = connect(tmp / "d.db")
    for i in range(1, 6):
        db.execute("INSERT INTO images (id, path, sha256, added_at, width, height,"
                   " pixel_scale, n_colors, palette, has_alpha, alpha_ratio, format,"
                   " bytes, phash, dhash) VALUES (?,?,'x',0,8,8,1,4,'[]',0,0.0,'PNG',1,0,0)",
                   (i, f"/tmp/{i}.png"))
    dupes.record_pairs(db, iter([(1, 2, 0.0), (2, 3, 0.0), (4, 5, 0.0)]), "phash")
    db.execute("UPDATE dupes SET cos = CASE WHEN a=4 THEN 0.5 ELSE 0.999 END")

    assert dupes.dedupe(db, 0.99) == 1, "counts without touching anything"
    assert db.execute("SELECT count(*) FROM images").fetchone()[0] == 5

    assert dupes.dedupe(db, 0.99, apply=True) == 1
    left = [r[0] for r in db.execute("SELECT id FROM images ORDER BY id")]
    assert left == [1, 3, 4, 5], left        # 2 goes; 3 survives, its only pair did
    assert db.execute("SELECT reason FROM rejects").fetchone()[0] == "duplicate of 1"
    # retire clears both sides of the retired image's pairs; 4-5 is under the cut
    assert dupes.dedupe(db, 0.99, apply=True) == 0


def _pairs(db, rows):
    """(a, b, cos) tuples into `dupes`, as `veto` would have left them."""
    db.executemany("INSERT OR REPLACE INTO dupes (a, b, method, score, cos)"
                   " VALUES (?,?,'dhash',0,?)", rows)
    db.commit()


def test_a_pair_verdict_outlives_the_table_it_is_about():
    """The judgement is hand-typed and the score is derived, so they cannot
    live together: `record_pairs` deletes a method whole and `ingest.retire`
    deletes every row naming either side."""
    db, _ = _store(n=8)
    _pairs(db, [(1, 2, 0.995), (3, 4, 0.98)])
    dupes.judge(db, 2, 1, True)             # either order, one row
    dupes.judge(db, 3, 4, False)
    assert dupes.judged(db) == {(1, 2): 1, (3, 4): 0}

    dupes.record_pairs(db, [(1, 2, 0.0)], "dhash")   # rebuilt from scratch
    assert dupes.judged(db) == {(1, 2): 1, (3, 4): 0}
    assert dupes.judged(db, [(1, 2)]) == {(1, 2): 1}
    assert dupes.judged(db, []) == {}


def test_calibration_reports_precision_and_what_a_higher_cut_would_cost():
    db, _ = _store(n=12)
    #                       cos     verdict
    _pairs(db, [(1, 2, 0.9995), (3, 4, 0.9992), (5, 6, 0.986), (7, 8, 0.9955)])
    for (a, b), ok in (((1, 2), 1), ((3, 4), 1), ((5, 6), 0), ((7, 8), 1)):
        dupes.judge(db, a, b, ok)
    cal = {c: (n, k, prec, missed)
           for c, n, k, prec, missed in dupes.calibration(db)}
    assert cal[0.985] == (4, 3, 0.75, 0)       # everything judged, one is not a dupe
    assert cal[0.99] == (3, 3, 1.0, 0)         # the false one drops out
    assert cal[0.999] == (2, 2, 1.0, 1)        # ...and so does a real duplicate
    # precision alone argues for the highest cut, which is why `missed` is
    # reported beside it and `suggest` takes the lowest that clears the bar.
    cal = list(dupes.calibration(db))
    assert dupes.suggest(cal, min_n=3) == 0.99          # 0.75 does not clear 0.95
    assert dupes.suggest(cal, target=0.7, min_n=3) == 0.95   # ...but it clears 0.7
    # and nothing at all until the sample can carry the claim
    assert dupes.suggest(list(dupes.calibration(db))) is None


def test_a_pair_with_no_embedding_is_not_calibrated_against():
    """-2 is 'one side had no embedding'. Ranked as a similarity it is the most
    different pair there is; averaged into a precision it is a lie."""
    db, _ = _store(n=6)
    _pairs(db, [(1, 2, -2.0), (3, 4, 0.99)])
    dupes.judge(db, 1, 2, True)
    dupes.judge(db, 3, 4, True)
    assert [(c, n) for c, n, *_ in dupes.calibration(db)][0] == (0.95, 1)
