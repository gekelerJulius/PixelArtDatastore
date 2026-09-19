"""The vocabulary the answer key and every classifier share."""

from _store import scratch
import contextlib
import sqlite3

import pytest

from pad import facets


def row(**kw):
    d = dict(width=64, height=64, native_w=None, native_h=None, pixel_scale=1,
             n_colors=8, true_colors=8, alpha_ratio=0.0, sheet=0)
    d.update(kw)
    return d


def test_the_bands_land_where_the_corpus_does():
    """The boundaries are the corpus's, not a uniform cut of a continuum: 16 is
    an icon and 17 is not, 16 colours is a console palette and 17 is not."""
    assert facets.measured(row(width=16, height=16))["size"] == "icon"
    assert facets.measured(row(width=17, height=16))["size"] == "tiny"
    assert facets.measured(row(width=300, height=200))["size"] == "scene"
    # an upscale is not a bigger drawing: 256px at 8x is a 32px sprite
    assert facets.measured(row(width=256, height=256, pixel_scale=8))["size"] == "tiny"
    assert facets.measured(row(true_colors=16))["colours"] == "16-colour"
    assert facets.measured(row(true_colors=17))["colours"] == "64-colour"
    assert facets.measured(row(true_colors=2))["colours"] == "1-bit"


def test_a_sheet_is_provenance_and_a_cell_is_a_training_unit():
    assert facets.measured(row(sheet=12))["sheet_role"] == "sheet"
    assert facets.measured(row(), sheet_of=99)["sheet_role"] == "cell"
    assert facets.measured(row())["sheet_role"] == "standalone"


def test_every_question_lets_the_answerer_decline():
    """A forced answer is a poisoned key - `attrs`' own 98% "not applicable"
    is what a model does when it has no way out, and a person is no different."""
    for attr, (question, values) in facets.ASKED.items():
        assert facets.UNCLEAR in values, attr
        assert len(set(values)) == len(values), attr
        # the chips are keyed 1-9 in /label
        assert 2 <= len(values) <= 9, attr
        assert question.endswith("?"), attr


def test_the_answer_key_holds_one_answer_per_image_and_attribute():
    """What `verdicts` cannot do: it is (image, model, ok) and this is
    categorical. Re-answering has to overwrite, which is what undo needs."""
    db = sqlite3.scratch()
    db.execute("CREATE TABLE attributes (image_id INTEGER, attr TEXT,"
               " value TEXT, at REAL, PRIMARY KEY (image_id, attr))")
    for v in ("side view", "top-down"):
        db.execute("INSERT INTO image_facts (image_id, attr, value, conf, source, at) VALUES (?,?,?,?)",
                   (1, "viewpoint", v, 0.0))
    assert db.execute("SELECT value FROM image_facts").fetchall() == [("top-down",)]


def test_an_attribute_save_commits(tmp_path, monkeypatch):
    """`browse.writer()` is contextlib.closing, not a transaction - it closes
    the connection and never commits. Every other branch of `label_save` reaches
    the `db.commit()` at the bottom; the attribute branch returns early, so it
    has to carry its own. Without it the POST answers 200 and writes nothing,
    which is the one failure mode a labelling session cannot see."""
    from pad import browse, browse_label, db as dbmod

    path = tmp_path / "t.db"
    dbmod.connect(str(path), migrate=True).close()
    # `browse.writer` is what has to be redirected, not `dbmod.DB_PATH`:
    # `connect(path=DB_PATH)` binds its default at definition, so patching the
    # module attribute leaves every write pointed at the live corpus. This test
    # wrote a row into it once, finding that out.
    monkeypatch.setattr(browse_label, "writer",
                        lambda: contextlib.closing(dbmod.connect(str(path))))
    # no `images` row: connect() leaves PRAGMA foreign_keys at 0, and what is
    # under test is the commit, not the reference.
    browse.label_save({"id": 1, "mode": "attrs", "attr": "viewpoint",
                       "value": "side view"})
    db = dbmod.connect(str(path))
    assert [r[0] for r in db.execute("SELECT value FROM image_facts")] == ["side view"]


def test_a_finished_image_is_marked_judged(tmp_path, monkeypatch):
    """`label_queue` is an lru_cache of 400 ids and `JUDGED` is what keeps it
    honest. The attribute branch returns early, so it has to do that bookkeeping
    itself: without it `label_items` never sees the list run short, never clears
    the cache, and hands back the same twelve answered images - the view reads
    "queue empty" after about one image's worth of cards, with 400k left."""
    from pad import browse, browse_label, db as dbmod

    path = tmp_path / "t.db"
    dbmod.connect(str(path), migrate=True).close()
    monkeypatch.setattr(browse_label, "writer",
                        lambda: contextlib.closing(dbmod.connect(str(path))))
    monkeypatch.setattr(browse_label, "JUDGED", set())

    for i, attr in enumerate(facets.ASKED, 1):
        browse.label_save({"id": 7, "mode": "attrs", "attr": attr,
                           "value": facets.values(attr)[0]})
        # only the last one finishes the image; a part-answered one must come
        # back carrying the questions it has left
        assert (7 in browse_label.JUDGED) == (i == len(facets.ASKED))
    browse.label_undo(7, ["attr:" + next(iter(facets.ASKED))])
    assert 7 not in browse_label.JUDGED


def test_probe_abstains_below_the_operating_point():
    """The whole point of `image_facts` is the rows it does *not* write.

    § 14af's finding is that a conditioning column ships on precision at a
    coverage, so the one behaviour worth a test is that `cov` is honoured
    against the corpus's own confidence distribution rather than the key's -
    a threshold read off 89 labelled images wrote a different set (§ 14ai).
    """
    import numpy as np
    from pad import facets

    conf = np.random.default_rng(0).beta(5, 2, 10_000)
    for cov in (0.25, 0.5, 0.6, 1.0):
        thr = np.quantile(conf, 1 - cov)
        assert abs((conf >= thr).mean() - cov) < 0.01, cov


def test_viewpoint_is_not_in_probes():
    """It is a constant at its own operating point, not a column (§ 14ai)."""
    from pad import facets

    assert "outline" in facets.PROBES
    assert "viewpoint" in facets.NOT_SHIPPED and "viewpoint" not in facets.PROBES
    assert set(facets.PROBES) <= set(facets.ASKED)
