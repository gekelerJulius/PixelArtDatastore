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


def _path(db, id_):
    return db.execute("SELECT path FROM images WHERE id=?", (id_,)).fetchone()[0]


def test_a_pair_verdict_is_keyed_by_path_so_it_survives_a_retirement():
    """Half the pairs worth judging have one side in `rejects`, where there is
    no id left - and `record_pairs` rebuilds a method whole, so the `dupes` row
    is gone too. The judgement has to outlive both."""
    db, _ = _store(n=8)
    p1, p2, p3, p4 = (_path(db, i) for i in (1, 2, 3, 4))
    _pairs(db, [(1, 2, 0.995), (3, 4, 0.98)])
    dupes.judge(db, p2, p1, "copy", auto="copy")        # either order, one row
    dupes.judge(db, p3, p4, "frame", auto=None)
    assert dupes.judged(db) == {(p1, p2): "copy", (p3, p4): "frame"}

    dupes.record_pairs(db, [(1, 2, 0.0)], "dhash")      # rebuilt from scratch
    db.execute("DELETE FROM images WHERE id=4")         # ...and one side retired
    db.commit()
    assert dupes.judged(db) == {(p1, p2): "copy", (p3, p4): "frame"}
    assert dupes.judged(db, [(p2, p1)]) == {(p1, p2): "copy"}
    assert dupes.judged(db, []) == {}


def test_agreement_scores_the_classifier_not_the_threshold():
    """`copy` and `recolour` are provable, so a disagreement there is a bug in
    variants.relation(); `frame` and `different` have no test, which is what
    the labels are for."""
    db, _ = _store(n=12)
    ps = [_path(db, i) for i in range(1, 9)]
    for a, b, auto, said in ((0, 1, "recolour", "recolour"),
                             (2, 3, "recolour", "recolour"),
                             (4, 5, "recolour", "frame"),      # a miss
                             (6, 7, None, "different")):
        dupes.judge(db, ps[a], ps[b], said, auto=auto)
    cells, prec = dupes.agreement(db)
    assert cells[("recolour", "recolour")] == 2
    assert cells[("recolour", "frame")] == 1
    n, pr, lo, more = prec["recolour"]
    assert (n, pr) == (3, 2 / 3)
    # the bound, not the point estimate, is what entry 16's bar is read off
    assert lo < pr and more > 0
    # nothing to be right about when the classifier declined to answer
    assert prec["undecided"] == (1, None, None, None)


def test_recolour_merged_is_scored_as_the_recolour_it_claims():
    """`relation()` answers 'recolour-merged' when the colour map merged two
    shades. What it is telling a reviewer is "recolour", so a reviewer who says
    `recolour` agreed with it - scoring it against its own name reported three
    correct answers as an unscored class."""
    db, _ = _store(n=8)
    ps = [_path(db, i) for i in range(1, 5)]
    dupes.judge(db, ps[0], ps[1], "recolour", auto="recolour-merged")
    dupes.judge(db, ps[2], ps[3], "frame", auto="recolour-merged")
    _, prec = dupes.agreement(db)
    n, pr, lo, more = prec["recolour-merged"]
    assert (n, pr) == (2, 0.5)
    assert 0 < lo < 0.5 and more > 0


def test_need_counts_the_cards_left_to_clear_the_bar():
    """Clean, the bar is a property of n alone: the exact lower bound on n of n
    is 0.025 ** (1 / n), which clears 0.98 at 183 and not at 182."""
    assert dupes.low(182, 182) < dupes.BAR <= dupes.low(183, 183)
    assert dupes.need(0, 0) == 183
    assert dupes.need(32, 32) == 151          # where the corpus stood
    assert dupes.need(183, 183) == 0


def test_calibration_counts_only_copies_as_retirable():
    """A recolour is not a duplicate (see variants.py), so a cut-off that
    retires one is wrong however similar the pair is."""
    db, _ = _store(n=12)
    ps = {i: _path(db, i) for i in range(1, 9)}
    _pairs(db, [(1, 2, 0.9995), (3, 4, 0.9992), (5, 6, 0.986), (7, 8, 0.9955)])
    for (a, b), kind in (((1, 2), "copy"), ((3, 4), "copy"),
                         ((5, 6), "recolour"), ((7, 8), "copy")):
        dupes.judge(db, ps[a], ps[b], kind)
    cal = {c: (n, k, prec, missed)
           for c, n, k, prec, missed in dupes.calibration(db)}
    assert cal[0.985] == (4, 3, 0.75, 0)       # the recolour drags precision down
    assert cal[0.99] == (3, 3, 1.0, 0)         # ...and drops out above it
    assert cal[0.999] == (2, 2, 1.0, 1)        # ...but so does a real copy
    cal = list(dupes.calibration(db))
    assert dupes.suggest(cal, min_n=3) == 0.99          # 0.75 does not clear 0.95
    assert dupes.suggest(cal, target=0.7, min_n=3) == 0.95   # ...but it clears 0.7
    assert dupes.suggest(cal) is None          # not until the sample can carry it
