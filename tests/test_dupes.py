"""near() must find exactly the pairs within the Hamming threshold.

The brute-force comparison here is the specification: faiss replaced a
hand-rolled banded blocking scheme, and "same pairs as scoring every pair"
is the only property that mattered about either implementation.
"""
import numpy as np
from PIL import Image

from pad import dupes, ingest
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


def _images(db, n, pix=None, sha=None):
    for i in range(1, n + 1):
        db.execute("INSERT INTO images (id, path, sha256, added_at, width, height,"
                   " pixel_scale, n_colors, palette, has_alpha, alpha_ratio, format,"
                   " bytes, phash, dhash, pix_sha) VALUES"
                   " (?,?,?,0,8,8,1,4,'[]',0,0.0,'PNG',1,0,0,?)",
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
    from pad.db import connect

    db = connect(tmp / "d.db")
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
    left = [r[0] for r in db.execute("SELECT id FROM images ORDER BY id")]
    assert left == [1, 4, 5, 6, 7, 8], left
    got = {r[0]: (r[1], r[2]) for r in db.execute("SELECT path, reason, relation FROM rejects")}
    assert got == {"/tmp/2.png": ("duplicate of 1", "copy"),
                   "/tmp/3.png": ("duplicate of 1", "copy")}, got
    edge = {r[0]: r[1] for r in db.execute("SELECT path, keeper FROM dupe_edges")}
    assert edge == {"/tmp/2.png": "/tmp/1.png", "/tmp/3.png": "/tmp/1.png"}, edge
    assert dupes.dedupe(db, apply=True) == 0


def test_a_suspected_duplicate_is_worked_last_until_something_clears_it(tmp):
    """`last` is an ORDER BY key, so every row still comes out - the property
    is only where. Suspected: a keeper in the corpus, or one nobody can name.
    Not: a keeper that is gone, a pair today's cosine puts under the cut, or a
    pair a person called a different drawing."""
    from pad.db import connect

    db = connect(tmp / "o.db")
    _images(db, 6)
    db.executemany("INSERT INTO dupe_edges (path, keeper_id, keeper, cos, origin, at)"
                   " VALUES (?,?,?,?,'dedupe',0)",
                   [("/tmp/2.png", 1, "/tmp/1.png", None),     # suspect
                    ("/tmp/3.png", 91, None, None),            # suspect: keeper unnamed
                    ("/tmp/4.png", 92, "/gone.png", None),     # keeper retired
                    ("/tmp/5.png", 1, "/tmp/1.png", 0.50),     # cleared by the cosine
                    ("/tmp/6.png", 1, "/tmp/1.png", None)])    # cleared by a person
    dupes.judge(db, "/tmp/6.png", "/tmp/1.png", "different")
    order = [r[0] for r in db.execute(
        f"SELECT id FROM images ORDER BY {dupes.last('images.path')}, id")]
    assert order == [1, 4, 5, 6, 2, 3], order


def test_restore_writes_the_edge_before_it_drops_the_reason(tmp):
    """§ 14ca restored 12,930 images and lost which keeper each one duplicated,
    because the rejects row was the only place that said. `--relation-not copy`
    brings back every duplicate but the proved copies, NULLs included, and each
    comes back with its edge - under a new id, which is why the edge is a path."""
    from pad.db import connect

    db = connect(tmp / "r.db")
    rng = np.random.default_rng(3)
    paths = []
    for name in ("keep", "moved", "unaudited", "copy"):
        a = rng.integers(0, 255, (16, 16, 4), dtype=np.uint8)
        a[..., 3] = 255
        Image.fromarray(a).save(tmp / f"{name}.png")
        paths.append(str(tmp / f"{name}.png"))
    keeper = ingest.add(db, paths[0])
    db.executemany("INSERT INTO rejects (path, sha256, source, reason, meta, at, relation)"
                   " VALUES (?, 'x', 'local', ?, NULL, 1.0, ?)",
                   [(paths[1], f"duplicate of {keeper}", "moved 0.004"),
                    (paths[2], f"duplicate of {keeper}", None),
                    (paths[3], f"duplicate of {keeper}", "copy")])
    db.commit()

    got = dict(ingest.restore(db, "duplicate of %", relation_not="copy"))
    assert set(got) == {paths[1], paths[2]} and all(got.values()), got
    assert db.execute("SELECT path FROM rejects").fetchall()[0][0] == paths[3]
    edges = {r[0]: (r[1], r[2]) for r in db.execute(
        "SELECT path, keeper, relation FROM dupe_edges")}
    assert edges == {paths[1]: (paths[0], "moved 0.004"), paths[2]: (paths[0], None)}
    # both restored rows are suspects of a live keeper, so they sort last
    order = [r[0] for r in db.execute(
        f"SELECT path FROM images ORDER BY {dupes.last('images.path')}, id")]
    assert order[0] == paths[0], order

    # and the copy's edge is still recoverable by a snapshot, idempotently
    assert dupes.snapshot(db) == 3 == dupes.snapshot(db)


def test_rescore_puts_todays_cosine_on_edges_and_propose_replaces_itself(tmp):
    """An edge from 2026-08-31 was decided on blanked pixels; the cosine on the
    vectors in the store is what lets it lapse. A side with no vector keeps
    NULL - a -2 here would clear a pair nobody has scored."""
    from pad.db import connect, vec_table

    db = connect(tmp / "s.db")
    _images(db, 4, pix={1: "p", 2: "p", 3: "q", 4: "r"})
    vec_table(db, "emb_image", 4)
    for i, e in {1: [1, 0, 0, 0], 2: [1, 0, 0, 0], 3: [0, 1, 0, 0]}.items():
        db.execute("INSERT INTO emb_image (image_id, embedding) VALUES (?, ?)",
                   (i, np.array(e, np.float32).tobytes()))
    db.executemany("INSERT INTO dupe_edges (path, keeper_id, keeper, origin, at)"
                   " VALUES (?, 1, '/tmp/1.png', 'dedupe', 0)",
                   [("/tmp/3.png",), ("/tmp/4.png",)])
    db.commit()
    assert dupes.rescore(db) == 1
    cos = dict(db.execute("SELECT path, cos FROM dupe_edges").fetchall())
    assert abs(cos["/tmp/3.png"]) < 1e-6 and cos["/tmp/4.png"] is None, cos

    _pairs(db, [(1, 2, 0.999), (3, 4, 0.2)])
    assert dupes.propose(db) == 1 == dupes.propose(db)
    assert db.execute("SELECT relation FROM dupe_edges WHERE origin='veto'"
                      ).fetchone()[0] == "copy"


def test_a_manual_reject_takes_its_byte_copies_and_undo_brings_them_back(tmp):
    """§ 14cf: 40 of the reject-like top 100 were byte copies of a file a
    person had rejected. A reject retires every live row with its bytes, and
    nothing that only looks like it; undoing it restores that set, not one row."""
    from pad.db import connect

    db = connect(tmp / "m.db")
    rng = np.random.default_rng(5)
    a, b = (rng.integers(0, 255, (16, 16, 4), dtype=np.uint8) for _ in range(2))
    a[..., 3] = b[..., 3] = 255
    for name, im in (("one", a), ("two", a), ("other", b)):
        Image.fromarray(im).save(tmp / f"{name}.png")
    one, two, other = (ingest.add(db, tmp / f"{n}.png") for n in ("one", "two", "other"))
    db.commit()

    row = db.execute("SELECT * FROM images WHERE id=?", (one,)).fetchone()
    assert sorted(ingest.retire_family(db, row, "manual_review")) == [one, two]
    assert [r[0] for r in db.execute("SELECT id FROM images")] == [other]

    got = dict(ingest.restore(db, "manual_review", path=str(tmp / "one.png"), copies=True))
    assert set(got) == {str(tmp / "one.png"), str(tmp / "two.png")} and all(got.values())
    assert db.execute("SELECT count(*) FROM rejects").fetchone()[0] == 0


def test_a_reject_takes_its_recolours_but_not_one_a_person_kept(tmp):
    """2026-09-13: a colour never decides a keep, so a reject takes the drawing
    in every palette - the bijective kind by `shape_sha`, the shade-merging kind
    by `variants.relation` against a `dupes` candidate - except a file a person
    answered keep. Undo brings the family back, not the one file."""
    from pad import variants
    from pad.db import connect

    db = connect(tmp / "r.db")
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
    db.execute("INSERT INTO dupes (a, b, method, score, cos) VALUES (?, ?, 'dhash', 0, 0.99)",
               (ids["merged"], ids["one"]))
    db.execute("INSERT INTO verdicts VALUES (?, 'reject_suspect', 1, 0)", (ids["kept"],))
    db.commit()

    row = db.execute("SELECT * FROM images WHERE id=?", (ids["one"],)).fetchone()
    assert sorted(ingest.retire_family(db, row, "manual_review")) == sorted(
        ids[n] for n in ("one", "swap", "merged"))
    assert {r[0] for r in db.execute("SELECT id FROM images")} == {ids["kept"], ids["other"]}
    reasons = dict(db.execute("SELECT path, reason FROM rejects").fetchall())
    assert reasons[str(tmp / "swap.png")] == f"manual_review: recolour of {row['path']}"

    got = dict(ingest.restore(db, "manual_review", path=row["path"], copies=True))
    assert len(got) == 3 and all(got.values())
    assert db.execute("SELECT count(*) FROM rejects").fetchone()[0] == 0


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
