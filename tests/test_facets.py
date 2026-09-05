"""The vocabulary the answer key and every classifier share."""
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
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE attributes (image_id INTEGER, attr TEXT,"
               " value TEXT, at REAL, PRIMARY KEY (image_id, attr))")
    for v in ("side view", "top-down"):
        db.execute("INSERT OR REPLACE INTO attributes VALUES (?,?,?,?)",
                   (1, "viewpoint", v, 0.0))
    assert db.execute("SELECT value FROM attributes").fetchall() == [("top-down",)]
