"""near() must find exactly the pairs within the Hamming threshold.

The brute-force comparison here is the specification: faiss replaced a
hand-rolled banded blocking scheme, and "same pairs as scoring every pair"
is the only property that mattered about either implementation.
"""
from _store import scratch, vec_table
from pgvector import HalfVector
import numpy as np
from PIL import Image

from pad import dupes, ingest
from pad.db import connect


def _store(n=400, seed=0):
    """An in-memory images table of random phashes, with near-duplicates."""
    rng = np.random.default_rng(seed)
    db = scratch()
    h = rng.integers(-(2 ** 63), 2 ** 63 - 1, n, dtype=np.int64)
    # plant deliberate near-duplicates: flip a few bits of some existing rows
    for i in range(0, n, 40):
        flip = np.int64(sum(1 << b for b in rng.choice(64, 3, replace=False)))
        h = np.append(h, h[i] ^ flip)
    for i, v in enumerate(h, 1):
        db.execute(
            "INSERT INTO images (id, path, sha256, added_at, width, height, pixel_scale, n_colors, has_alpha, alpha_ratio, format, bytes, phash, dhash) VALUES (?, ?, 'x', now(), 8, 8, 1, 4, false, 0.0, 'PNG', 1, ?, 0)",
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

    db = scratch()
    _images(db, 5)                     # an edge is a foreign key now
    # 1-2-3 is one chain, 4-5 a separate pair; transitivity must merge the chain
    pairs = [(1, 2, 1.0), (2, 3, 2.0), (1, 3, 3.0), (4, 5, 4.0)]
    assert dupes.record(db, iter(pairs), "phash") == 3

    rows = db.execute("SELECT a_id, b_id, score FROM dupe_edges"
                      " ORDER BY b_id").fetchall()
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
            "INSERT INTO images (id, path, sha256, added_at, width, height, pixel_scale, n_colors, has_alpha, alpha_ratio, format, bytes, phash, dhash) VALUES (?, ?, 'x', now(), 8, 8, 1, 4, false, 0.0, 'PNG', 1, ?, 0)",
            (i, f"/tmp/{i}.png", h))
    pairs = list(dupes.near(db, threshold=4, k=5))
    assert len(pairs) <= 40 * 5, "the point of k is that the stream is bounded"
    groups = dupes.components((a, b) for a, b, _ in pairs)
    assert sorted(groups[1]) == list(range(1, 41)), groups


def test_record_pairs_keeps_pairs_apart(tmp):
    """The chain 1-2-3 is three images and two pairs, not one group of three.
    `record` collapses it; on a hash radius that collapse is what swallowed
    61% of the real corpus, so the pair methods must not do it."""

    db = scratch()
    _images(db, 5)                     # an edge is a foreign key now
    pairs = [(1, 2, 1.0), (2, 3, 2.0), (4, 5, 4.0)]
    assert dupes.record_pairs(db, iter(pairs), "phash", batch=2) == 3
    rows = db.execute("SELECT a_id, b_id, score FROM dupe_edges"
                      " ORDER BY a_id").fetchall()
    assert [tuple(r) for r in rows] == [(1, 2, 1.0), (2, 3, 2.0), (4, 5, 4.0)]

    # both directions of one pair are one row, and a rerun replaces, not appends
    assert dupes.record_pairs(db, iter([(1, 2, 1.0), (1, 2, 1.0)]), "phash") == 1


def test_veto_scores_pairs_and_resumes(tmp):
    """The veto is what makes the hash methods usable, so the properties that
    matter are: the cosine it writes is the real one, a pair whose image has no
    embedding stays NULL rather than becoming a 0 that reads as "rejected", and
    a second pass has nothing left to do."""

    db = scratch()
    _images(db, 9)
    vec_table(db, "emb_image", 4)
    v = {1: [1.0, 0.0, 0.0, 0.0], 2: [1.0, 0.0, 0.0, 0.0], 3: [0.0, 1.0, 0.0, 0.0]}
    for i, e in v.items():
        db.execute("INSERT INTO emb_image (image_id, v) VALUES (?, ?)",
                   (i, HalfVector(e)))
    dupes.record_pairs(db, iter([(1, 2, 0.0), (1, 3, 4.0), (1, 9, 8.0)]), "phash")

    assert dupes.veto(db) == 3
    got = dict(db.execute("SELECT b_id, cos FROM dupe_edges").fetchall())
    assert got[2] == 1.0 and abs(got[3]) < 1e-3, got
    # -2, not NULL and not 0.0: it must fail every `cos >= cut` filter and it
    # must leave the pending set, or the pass re-reads it forever
    assert got[9] == -2.0, got
    assert dupes.veto(db) == 0, "the pending set is `cos IS NULL`"


def _images(db, n, pix=None, sha=None):
    for i in range(1, n + 1):
        db.execute("INSERT INTO images (id, path, sha256, added_at, width, height, pixel_scale, n_colors, has_alpha, alpha_ratio, format, bytes, phash, dhash, pix_sha) VALUES (?, ?, ?, now(), 8, 8, 1, 4, false, 0.0, 'PNG', 1, 0, 0, ?)",
                   (i, f"/tmp/{i}.png", (sha or {}).get(i, f"s{i}"), (pix or {}).get(i)))
    db.commit()


def test_dedupe_retires_proved_copies_and_nothing_a_cosine_says(tmp):
    """Equal bytes, or equal signed pixels whose original files decode equal,
    and nothing else - 4 and 5 sit at cosine 0.999 with different pixels, which
    is § 14bz's blanked pair exactly, and stay; 8 signs equal to 2 but its
    original differs, which is what `clean` did to 161 files (§ 14cj), and
    stays. 3 copies 2's pixels and 2 copies 1's bytes, so 3's edge names 1,
    never the retired 2. `where` limits who goes, not who keeps, and the
    rejects row says `copy` so a `--relation-not copy` restore skips it."""

    db = scratch()
    _images(db, 8, sha={2: "s1"}, pix={1: "p", 2: None, 3: "q", 4: "r", 5: "t", 6: "",
                                       7: "u", 8: "q"})
    db.execute("UPDATE images SET pix_sha = 'q' WHERE id = 2")   # signed after all
    db.execute("UPDATE images SET pix_sha = '' WHERE id = 7")    # flat: no shape
    a = np.zeros((4, 4, 4), np.uint8)
    for i, im in ((2, a), (3, a), (8, a + 1)):
        Image.fromarray(im).save(f"/tmp/{i}.png")
    _pairs(db, [(4, 5, 0.999)])

    assert dupes.dedupe(db) == 2, "counts without touching anything"
    assert db.execute("SELECT count(*) FROM images").fetchone()[0] == 8
    assert dupes.dedupe(db, where="id = 3") == 1

    assert dupes.dedupe(db, apply=True) == 2
    left = [r[0] for r in db.execute(
        "SELECT id FROM images WHERE state = 'live' ORDER BY id")]
    assert left == [1, 4, 5, 6, 7, 8], left
    got = {r[0]: r[1] for r in db.execute(
        "SELECT id, reason FROM images WHERE state <> 'live'")}
    assert got == {2: "duplicate of 1", 3: "duplicate of 1"}, got
    # the relation lives on the edge now, not on a rejects column, and the edge
    # names the keeper by id - which is how it survives the keeper's own retirement
    edge = {(r[0], r[1]): r[2] for r in db.execute(
        "SELECT a_id, b_id, relation FROM dupe_edges WHERE origin = 'apply'")}
    assert edge == {(2, 1): "copy", (3, 1): "copy"}, edge
    assert dupes.dedupe(db, apply=True) == 0


def test_a_suspected_duplicate_is_worked_last_until_something_clears_it(tmp):
    """`last` is an ORDER BY key, so every row still comes out - the property
    is only where. Suspected: a keeper in the corpus, or one nobody can name.
    Not: a keeper that is gone, a pair today's cosine puts under the cut, or a
    pair a person called a different drawing."""

    db = scratch()
    _images(db, 6)
    # 4's keeper is retired rather than gone: an id is forever, so "the keeper
    # has no row" is not a state any more and the clause that checked for it
    # went with it. The remaining three cases are the ones `last` still has to
    # tell apart.
    db.execute("UPDATE images SET state = 'rejected' WHERE id = 3")
    db.executemany("INSERT INTO dupe_edges (a_id, b_id, cos, origin, at)"
                   " VALUES (?,?,?,'dedupe',now())",
                   [(2, 1, None),        # suspect
                    (4, 3, None),        # suspect: a keeper that is itself retired
                    (5, 1, 0.50),        # cleared by the cosine
                    (6, 1, None)])       # cleared by a person
    dupes.judge(db, 1, 6, "different")
    order = [r[0] for r in db.execute(
        f"SELECT id FROM images ORDER BY {dupes.last('images.id')}, id")]
    assert order == [1, 3, 5, 6, 2, 4], order


def test_rescore_puts_todays_cosine_on_edges_and_propose_replaces_itself(tmp):
    """An edge from 2026-08-31 was decided on blanked pixels; the cosine on the
    vectors in the store is what lets it lapse. A side with no vector keeps
    NULL - a -2 here would clear a pair nobody has scored."""

    db = scratch()
    _images(db, 4, pix={1: "p", 2: "p", 3: "q", 4: "r"})
    vec_table(db, "emb_image", 4)
    for i, e in {1: [1, 0, 0, 0], 2: [1, 0, 0, 0], 3: [0, 1, 0, 0]}.items():
        db.execute("INSERT INTO emb_image (image_id, v) VALUES (?, ?)",
                   (i, HalfVector(e)))
    # an edge is keyed by id now, so a retired keeper is still joinable
    db.executemany("INSERT INTO dupe_edges (a_id, b_id, origin, at)"
                   " VALUES (?, 1, 'dedupe', now())", [(3,), (4,)])
    db.commit()
    assert dupes.rescore(db) == 1
    cos = dict(db.execute("SELECT a_id, cos FROM dupe_edges").fetchall())
    assert abs(cos[3]) < 1e-6 and cos[4] is None, cos

    _pairs(db, [(1, 2, 0.999), (3, 4, 0.2)])
    assert dupes.propose(db) == 1 == dupes.propose(db)
    assert db.execute("SELECT relation FROM dupe_edges WHERE origin='veto'"
                      ).fetchone()[0] == "copy"


def test_a_manual_reject_takes_its_byte_copies_and_undo_brings_them_back(tmp):
    """§ 14cf: 40 of the reject-like top 100 were byte copies of a file a
    person had rejected. A reject retires every live row with its bytes, and
    nothing that only looks like it; undoing it restores that set, not one row."""

    db = scratch()
    rng = np.random.default_rng(5)
    a, b = (rng.integers(0, 255, (16, 16, 4), dtype=np.uint8) for _ in range(2))
    a[..., 3] = b[..., 3] = 255
    for name, im in (("one", a), ("two", a), ("other", b)):
        Image.fromarray(im).save(tmp / f"{name}.png")
    one, two, other = (ingest.add(db, tmp / f"{n}.png") for n in ("one", "two", "other"))
    db.commit()

    row = db.execute("SELECT * FROM images WHERE id=?", (one,)).fetchone()
    assert sorted(ingest.retire_family(db, row, "manual_review")) == [one, two]
    assert [r[0] for r in db.execute(
        "SELECT id FROM images WHERE state = 'live'")] == [other]

    got = dict(ingest.restore(db, "manual_review", path=str(tmp / "one.png"), copies=True))
    assert set(got) == {str(tmp / "one.png"), str(tmp / "two.png")} and all(got.values())
    assert db.execute("SELECT count(*) FROM images WHERE state <> 'live'"
                      ).fetchone()[0] == 0


def test_a_reject_takes_its_recolours_but_not_one_a_person_kept(tmp):
    """2026-09-13: a colour never decides a keep, so a reject takes the drawing
    in every palette - the bijective kind by `shape_sha`, the shade-merging kind
    by `variants.relation` against a `dupes` candidate - except a file a person
    answered keep. Undo brings the family back, not the one file."""
    from pad import variants

    db = scratch()
    rng = np.random.default_rng(6)
    idx = rng.integers(0, 4, (16, 16))
    base = np.array([[200, 30, 30, 255], [30, 200, 30, 255], [30, 30, 200, 255],
                     [9, 9, 9, 255]], np.uint8)
    noise = rng.integers(0, 255, (16, 16, 4), dtype=np.uint8)
    noise[..., 3] = 255
    files = {"one": base[idx], "swap": base[[1, 2, 3, 0]][idx], "kept": base[::-1][idx],
             "merged": base[[0, 0, 2, 3]][idx], "other": noise}
    ids = {}
    for name, im in files.items():
        Image.fromarray(im).save(tmp / f"{name}.png")
        ids[name] = ingest.add(db, tmp / f"{name}.png")
        db.execute("UPDATE images SET shape_sha = ? WHERE id = ?",
                   (variants.signature(tmp / f"{name}.png")[1], ids[name]))
    db.execute("INSERT INTO dupe_edges (a_id, b_id, origin, score, cos, at)"
               " VALUES (?, ?, 'dhash', 0, 0.99, now())",
               (ids["merged"], ids["one"]))
    db.execute("INSERT INTO verdicts VALUES (?, 'reject_suspect', true, now())",
               (ids["kept"],))
    db.commit()

    row = db.execute("SELECT * FROM images WHERE id=?", (ids["one"],)).fetchone()
    assert sorted(ingest.retire_family(db, row, "manual_review")) == sorted(
        ids[n] for n in ("one", "swap", "merged"))
    assert {r[0] for r in db.execute("SELECT id FROM images WHERE state = 'live'")
            } == {ids["kept"], ids["other"]}
    reasons = dict(db.execute("SELECT path, reason FROM images"
                              " WHERE state <> 'live'").fetchall())
    assert reasons[str(tmp / "swap.png")] == f"manual_review: recolour of {row['path']}"

    got = dict(ingest.restore(db, "manual_review", path=row["path"], copies=True))
    assert len(got) == 3 and all(got.values())
    assert db.execute("SELECT count(*) FROM images WHERE state <> 'live'"
                      ).fetchone()[0] == 0


def _pairs(db, rows):
    """(a, b, cos) tuples as `veto` would have left them: one table now."""
    db.executemany("INSERT INTO dupe_edges (a_id, b_id, origin, score, cos, at)"
                   " VALUES (?,?,'dhash',0,?,now())", rows)
    db.commit()


# `ps` was a list of paths; a pair verdict is keyed by id now (`pair_verdicts`),
# which is what makes it survive a retirement.
def _ids(db, n):
    return list(range(1, n + 1))


def test_agreement_scores_the_classifier_not_the_threshold():
    """`copy` and `recolour` are provable, so a disagreement there is a bug in
    variants.relation(); `frame` and `different` have no test, which is what
    the labels are for."""
    db, _ = _store(n=12)
    ps = _ids(db, 8)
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
    ps = _ids(db, 4)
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
    ps = {i: i for i in range(1, 9)}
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


# Two tests were here, both about keying by path.
#
# `pair_verdicts` was keyed by path because half the pairs worth judging had a
# side in `rejects`, where there was no id left to key by; and `ingest.restore`
# had to write the duplicate edge *before* dropping the rejects row, because
# the reason string was the only place the keeper was named (§ 14ca lost 12,930
# edges to getting that order wrong). A retired image keeps its id, its row and
# every edge that names it, so neither is something code can get wrong now.


def test_the_restore_button_undoes_the_reject_button(tmp, monkeypatch):
    """/rejects' restore is /images' reject backwards: the copies come back too."""
    from _store import URL
    from pad import browse_util

    db = scratch()
    a = np.full((16, 16, 4), 255, dtype=np.uint8)
    a[3:9, 2:7, :3] = 40
    for name in ("one", "two"):
        Image.fromarray(a).save(tmp / f"{name}.png")
    one, two = (ingest.add(db, tmp / f"{n}.png") for n in ("one", "two"))
    db.commit()
    monkeypatch.setattr(browse_util.dbmod, "connect", lambda: connect(URL))

    assert browse_util.reject_image(one) == 2
    assert browse_util.restore_image(one) == 2 and not browse_util.HIDDEN & {one, two}
    assert browse_util.restore_image(one) == 0
    assert {r[0] for r in connect(URL).execute(
        "SELECT state FROM images WHERE id IN (%s, %s)" % (one, two))} == {"live"}


def test_topk_sim_query_outside_the_matrix(monkeypatch):
    """A query that is not a row of `v` (an arrival newer than a cached
    corpus) gets the same top-k as when it is a row, minus itself. `_iso` used
    to drop these, which left 3.78M arrivals `unscored` (todo/done/120)."""
    import torch
    monkeypatch.setenv("PAD_DEVICE", "cpu")
    rng = np.random.default_rng(0)
    v = torch.nn.functional.normalize(torch.from_numpy(rng.normal(size=(300, 16))).float(), dim=1)
    as_row, _ = dupes.topk_sim(v, [299], 5)
    as_query, _ = dupes.topk_sim(v[:299], None, 5, q=v[299:])
    np.testing.assert_allclose(as_row, as_query, atol=1e-6)
