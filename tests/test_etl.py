"""The ETL's mapping logic, offline: no Postgres, no live store.

What is worth a test here is not the COPY - psycopg's - but the two things the
ETL invents: the ids a `rejects` row never had, and the stage stamps derived
from side tables that are about to stop existing. Both are one-shot and
unrepeatable after the cutover.
"""
import time

import pytest

from pad import db as padsql, etl, pg


def _store(tmp_path):
    d = padsql.connect(tmp_path / "t.db")
    padsql.vec_table(d, "emb_image", pg.DIM)
    padsql.vec_table(d, "emb_text", 1024)
    return d


def _image(d, id_, path, **kw):
    cols = dict(id=id_, path=path, sha256=f"sha{id_}", source="local",
                added_at=1.0, width=8, height=8, pixel_scale=1, n_colors=4,
                palette="[]", has_alpha=0, alpha_ratio=0.0, format="PNG",
                bytes=10, phash=1, dhash=2, **kw)
    d.execute(f"INSERT INTO images ({','.join(cols)}) VALUES"
              f" ({','.join('?' * len(cols))})", list(cols.values()))


def test_reject_keeps_the_id_its_vector_is_filed_under(tmp_path):
    d = _store(tmp_path)
    _image(d, 5, "/live.png")
    at = 1_700_000_000.0
    d.execute("INSERT INTO rejects (path, sha256, reason, at) VALUES (?,?,?,?)",
              ("/gone.png", "shax", "unreadable", at))
    d.execute("INSERT INTO emb_retired VALUES (?,?,?)", (3, b"\0" * 4, at - 0.01))
    d.commit()
    ids = etl.id_map(d)
    assert ids["/live.png"] == 5
    assert ids["/gone.png"] == 3, "the retired id is free and the vector is under it"


def test_a_bulk_retire_is_paired_in_order(tmp_path):
    """Retires happen milliseconds apart in a pass, and the pairing is the
    order the two tables were written in - not the gap, which is noise."""
    d = _store(tmp_path)
    _image(d, 5, "/live.png")
    at = 1_700_000_000.0
    for i, p in enumerate(("/a.png", "/b.png", "/c.png")):
        d.execute("INSERT INTO emb_retired VALUES (?,?,?)", (100 + i, b"\0", at + i * 0.01))
        d.execute("INSERT INTO rejects (path, reason, at) VALUES (?,?,?)",
                  (p, "dup", at + i * 0.01 + 0.0003))
    d.commit()
    ids = etl.id_map(d)
    assert [ids[p] for p in ("/a.png", "/b.png", "/c.png")] == [100, 101, 102]


def test_a_reject_with_no_vector_takes_a_minted_id(tmp_path):
    """Retirements from before `emb_retired` existed, and images retired before
    they were ever embedded. They must not consume the next vector in line."""
    d = _store(tmp_path)
    _image(d, 5, "/live.png")
    at = 1_700_000_000.0
    d.execute("INSERT INTO rejects (path, reason, at) VALUES ('/old.png', 'x', ?)",
              (at - 3600,))
    d.execute("INSERT INTO emb_retired VALUES (7, ?, ?)", (b"\0", at))
    d.execute("INSERT INTO rejects (path, reason, at) VALUES ('/new.png', 'x', ?)",
              (at + 0.0002,))
    d.commit()
    ids = etl.id_map(d)
    assert ids["/new.png"] == 7
    assert ids["/old.png"] > 5, "minted above max(images.id)"


def test_core_stamps_only_a_row_with_both_halves(tmp_path):
    """The merged `measure` stage: stats alone is not measured, both is."""
    d = _store(tmp_path)
    _image(d, 1, "/half.png", clean_path="/half.png")
    _image(d, 2, "/whole.png", clean_path="/whole.png")
    d.execute("INSERT INTO stats (image_id, brightness) VALUES (1, 0.5)")
    d.execute("INSERT INTO stats (image_id, brightness, dither, aa)"
              " VALUES (2, 0.5, 0.1, 0.2)")
    d.commit()
    at = {r[0]: r[CORE_AT] for r in etl._core_rows(d, etl.id_map(d), lambda *_: None)}
    assert at[1] is None and at[2] is not None


CORE_AT = etl.CORE.index("measured_at")


def test_n_frames_is_not_null_after_the_stage_is_deleted(tmp_path):
    d = _store(tmp_path)
    _image(d, 1, "/never-counted.png")
    d.commit()
    n = etl.CORE.index("n_frames")
    assert next(etl._core_rows(d, etl.id_map(d), lambda *_: None))[n] == 1


def test_tagger_captions_become_tag_rows(tmp_path):
    d = _store(tmp_path)
    _image(d, 1, "/a.png")
    d.execute("INSERT INTO captions VALUES (1, 'wd-tagger', '1girl, sword, 1girl', ?)",
              (time.time(),))
    d.commit()
    rows = list(etl._tag_rows(d))
    assert [r[1] for r in rows] == ["1girl", "sword"], "deduplicated, order kept"
    assert {r[2] for r in rows} == {"wd-tagger"}
    # and they are out of image_facts entirely: they collided on its key
    assert not [r for r in etl._facts_rows(d) if r[1] == "tag"]


def test_edges_drop_a_self_pair_and_keep_the_rest(tmp_path):
    d = _store(tmp_path)
    _image(d, 1, "/a.png")
    _image(d, 2, "/b.png")
    d.execute("INSERT INTO dupe_edges VALUES ('/a.png', 2, '/b.png', 'copy', 0.99,"
              " 'apply', 1.0)")
    d.execute("INSERT INTO dupe_edges VALUES ('/a.png', 1, NULL, NULL, NULL, 'veto', 1.0)")
    d.commit()
    rows = list(etl._edges_rows(d, etl.id_map(d)))
    assert [(r[0], r[1], r[2]) for r in rows] == [(1, 2, "apply")]


@pytest.mark.parametrize("stage", list(pg.PENDING))
def test_every_pending_set_is_a_predicate_over_the_core_alone(stage):
    """The point of § 5: no SELECT in a pending set means a partial index can
    answer it. A stage that reintroduces one gets the 3.2-8.3s scan back."""
    assert "SELECT" not in pg.PENDING[stage].upper()
    cols = {c.name for c in pg.images.columns}
    for word in pg.PENDING[stage].replace("(", " ").replace(")", " ").split():
        if word.isidentifier() and word.islower() and word not in ("and", "or",
                                                                   "is", "not",
                                                                   "null", "state"):
            assert word in cols, f"{stage} names {word}, which is not a core column"


def test_tables_dispatch_arity():
    """Every TABLES row-builder takes (src, ids, log).

    `_side_rows` took two and the offline suite passed anyway: the builders are
    generators, so a wrong signature is a TypeError at first `next()`, which is
    inside `copy()` and 24 minutes into a real run. Check the signature instead.
    """
    import inspect
    from pad import etl
    for name, _cols, rows in etl.TABLES:
        inspect.signature(rows).bind(None, None, None)   # raises if it doesn't fit


def test_unknown_group_rep_is_blanked_not_dropped():
    """A stale rep costs the election, not the group.

    `groups.rep` is nullable and re-elected by `pad variants`; the membership
    rows are the irreplaceable half. Found by the ETL's first full run, where
    rep 2,195,701 named an image that exists nowhere.
    """
    from pad import etl
    rows = [(1, "variant", 999), (2, "variant", 7)]
    out = list(etl._resolvable(rows, ("id", "kind", "rep"), {7}, "groups",
                               lambda *a: None))
    assert out == [[1, "variant", None], (2, "variant", 7)]
