"""The focus pass: what it sends to the LLM, and what it does with the answer.

No live model — `ask` is the seam. What is worth pinning here is the three
things that are not the happy path: a short title must not cost a call, NONE
must become "" rather than the word NONE, and "" must not read as "not done".
"""
import json

import pytest

from pad import attrs
from pad.db import connect

LONG = ("Been grinding on my roguelike for eight months, solo dev, and the combat"
        " finally feels right. Wishlist it on Steam! Also here is a goblin.")


def store(meta):
    db = connect(":memory:")
    db.execute(
        "INSERT INTO images (id, path, sha256, added_at, width, height, pixel_scale,"
        " n_colors, palette, has_alpha, alpha_ratio, format, bytes, phash, dhash,"
        " shape_sha, meta)"
        # signed, because `attrs` will not spend 8.4s on a row nobody has
        # checked for a family yet (variants.not_inherited)
        " VALUES (1,'/a.png','x',0,16,16,1,4,'[]',0,0,'PNG',10,0,0,'sig',?)",
        (json.dumps(meta),))
    return db


@pytest.fixture(autouse=True)
def _no_memo():
    """focus() memoises per process, so one test's answer would otherwise be
    handed to the next test that reuses LONG."""
    attrs._focus_memo.clear()


def run(db, monkeypatch, answer="A goblin."):
    seen = []
    monkeypatch.setattr(attrs, "ask", lambda p, *a, **k: seen.append(p) or answer)
    out = [text for _, text, err in attrs.focus(db) if err is None]
    return seen, out


def test_short_title_is_kept_verbatim_and_costs_no_call(monkeypatch):
    db = store({"title": "Goblin warrior sprite"})
    seen, out = run(db, monkeypatch)
    assert seen == []
    # verbatim means the artist's words, not raw_text()'s field label: this
    # used to assert "title: Goblin warrior sprite", which was the bug.
    assert out == ["Goblin warrior sprite"]


def test_long_text_is_distilled(monkeypatch):
    db = store({"title": LONG})
    seen, out = run(db, monkeypatch)
    assert LONG in seen[0]
    assert out == ["A goblin."]


def test_none_becomes_empty_and_the_row_still_leaves_the_pending_set(monkeypatch):
    db = store({"title": LONG})
    _, out = run(db, monkeypatch, answer="NONE")
    assert out == [""]
    # "" is an answer, NULL is "not looked at yet" - the stage's pending query
    # is artist_text IS NULL, so confusing the two would loop this row forever.
    row = db.execute("SELECT artist_text FROM images WHERE id=1").fetchone()
    assert row["artist_text"] == ""
    assert list(attrs.focus(db)) == []


def test_source_text_prefers_the_focused_words(monkeypatch):
    db = store({"title": LONG})
    run(db, monkeypatch)
    row = db.execute("SELECT meta, artist_text FROM images WHERE id=1").fetchone()
    assert attrs.source_text(row) == "A goblin."
    # and an empty one reads as "the artist said nothing", not as the raw text
    db.execute("UPDATE images SET artist_text=''")
    row = db.execute("SELECT meta, artist_text FROM images WHERE id=1").fetchone()
    assert attrs.source_text(row) == attrs.NOTHING
    assert attrs.source_text(None) == attrs.NOTHING


def test_run_writes_every_facet_it_declares(monkeypatch):
    """The JSON schema and the UPDATE must not drift apart.

    They are edited in different places for the same reason (a new conditioning
    field), and a mismatch is a KeyError that only shows up once a live model
    has answered - hours into a pass, on a stage that costs 4.6s an image.
    """
    db = store({"title": "A goblin"})
    db.execute("INSERT INTO captions VALUES (1,'florence2','A green goblin.',0)")
    db.commit()
    answer = {k: ([] if v.get("type") == "array" else
                  (v["enum"][-1] if "enum" in v else "x"))
              for k, v in attrs.SCHEMA["properties"].items()}
    monkeypatch.setattr(attrs, "ask", lambda *a, **k: answer)
    monkeypatch.setattr(attrs, "unload", lambda *a, **k: None)
    # facets=True is the path this guards; the pipeline runs facets=False now
    # (attrs.FIELDS_CAPTION), but --facets still has to write every column it
    # declares or the drift is a KeyError hours into a pass.
    out = [f for _, f, err in attrs.run(db, facets=True) if err is None]
    assert len(out) == 1
    row = db.execute("SELECT style, medium, perspective, time_of_day, setting,"
                     " mood, objects, characters, items, scenery FROM images"
                     " WHERE id=1").fetchone()
    assert all(v is not None for v in row)
    assert db.execute("SELECT text FROM captions WHERE model='merged'"
                      ).fetchone()[0] == "x"


def test_the_caption_run_writes_a_caption_and_leaves_the_facet_columns_alone(
        monkeypatch):
    """The default since 2026-09-06. The ten fields are paused, not deleted:
    the columns and the 3,440 rows already written stay exactly as they are,
    and a row this run touches must not acquire a `style` - the pending set is
    keyed on the merged caption precisely so it does not have to."""
    db = store({"title": "A goblin"})
    db.execute("INSERT INTO captions VALUES (1,'florence2','A green goblin.',0)")
    db.commit()
    monkeypatch.setattr(attrs, "ask", lambda *a, **k: {"caption": "a goblin"})
    monkeypatch.setattr(attrs, "unload", lambda *a, **k: None)
    assert len([f for _, f, err in attrs.run(db) if err is None]) == 1
    assert db.execute("SELECT text FROM captions WHERE model='merged'"
                      ).fetchone()[0] == "a goblin"
    assert db.execute("SELECT style FROM images WHERE id=1").fetchone()[0] is None
    # ...and the row is no longer pending, which is the half that starves the
    # pipeline when it is wrong
    assert not [f for _, f, err in attrs.run(db) if err is None]


def test_every_enum_can_say_nothing():
    """Constrained decoding forces a value, so each list needs an escape hatch.

    Without one a sword sprite on a black background acquires a time of day.
    """
    for field in ("medium", "perspective", "time_of_day", "setting"):
        vals = attrs.SCHEMA["properties"][field]["enum"]
        assert any(v in ("unclear", "not applicable",
                         "no setting - isolated subject", "flat/no perspective")
                   for v in vals), field


def test_focus_asks_once_per_distinct_text(monkeypatch, tmp_path):
    """The pack post that names 58k assets must cost one call, not 58k."""
    import sqlite3
    from pad import attrs

    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("CREATE TABLE images (id INTEGER PRIMARY KEY, path TEXT, meta TEXT,"
               " artist_text TEXT)")
    # what dupes.last() orders on; every runner reads it now (TODO entry 16)
    db.execute("CREATE TABLE dupe_edges (path TEXT, keeper TEXT, cos REAL)")
    db.execute("CREATE TABLE pair_verdicts (a TEXT, b TEXT, kind TEXT)")
    long = "A pack of goblin sprites for my roguelike. " * 4
    db.executemany("INSERT INTO images (id, meta) VALUES (?,?)",
                   [(i, json.dumps({"title": long})) for i in range(5)])

    calls = []
    monkeypatch.setattr(attrs, "ask",
                        lambda p, *a, **k: calls.append(p) or "Goblin sprites.")
    out = [t for _, t, _ in attrs.focus(db)]

    assert out == ["Goblin sprites."] * 5
    assert len(calls) == 1


def test_raw_text_labels_a_field_with_a_word_not_a_schema_key():
    from pad import attrs
    meta = '{"caption_normalized": "seed pod line up", "title": "Seeds"}'
    out = attrs.raw_text(meta)
    assert "caption: seed pod line up" in out
    # the key itself never reaches the prompt, and never reached artist_text
    assert "caption_normalized" not in out


def test_a_low_align_artist_is_demoted_below_the_models(monkeypatch):
    """Trusting the artist unconditionally is measurably wrong.

    The artist's own words name the subject 0.233 of the time overall, against
    qwen3-vl's 0.368 - but 0.379 where align scores them at or above
    ARTIST_GATE. So the rule the prompt states has to follow that score.
    """
    seen = []
    monkeypatch.setattr(attrs, "unload", lambda *a, **k: None)
    answer = {k: ([] if v.get("type") == "array" else
                  (v["enum"][-1] if "enum" in v else "x"))
              for k, v in attrs.SCHEMA["properties"].items()}
    monkeypatch.setattr(attrs, "ask", lambda p, *a, **k: (seen.append(p), answer)[1])
    for cos, wanted in ((0.30, attrs.ARTIST_FIRST), (0.01, attrs.ARTIST_LAST)):
        db = store({"title": "Candle in the clouds"})
        db.execute("INSERT INTO captions VALUES (1,'florence2','A white hand.',0)")
        db.execute("INSERT INTO align VALUES (1,'artist',?)", (cos,))
        db.commit()
        seen.clear()
        list(attrs.run(db))
        assert wanted.splitlines()[0] in seen[0]


def test_focus_does_not_store_the_field_label():
    from pad import attrs
    assert attrs.unlabel("title: Pixel Art - Sky TV") == "Pixel Art - Sky TV"
    assert attrs.unlabel("title: Miaku\ndescription: Made in Gimp") == "Miaku\nMade in Gimp"
    # a colon that is not a label is left alone
    assert attrs.unlabel("Devlog: week four") == "Devlog: week four"


def test_the_subject_rule_does_not_contradict_the_demotion():
    """Both halves of the prompt have to agree about who outranks whom.

    "Take the subject named by the artist" survived the demotion for one
    commit, so a low-align artist was demoted in the ranking and reinstated
    two paragraphs later.
    """
    from pad import attrs
    body = attrs.PROMPT.format(artist_rule=attrs.ARTIST_LAST, sources="", facts="",
                               source="", captions="", fields=attrs.FIELDS_CAPTION)
    assert "subject named by the artist" not in body
    assert "highest-ranked\nsource above that names one" in body


def test_raw_text_keeps_each_value_once():
    """A repeated field is dropped, and it has to be: two near-identical long
    lines in one prompt abort llama.cpp with an illegal memory access, and 68%
    of the focus queue had `description` stamped with `title` verbatim."""
    from pad import attrs
    meta = json.dumps({"title": "Nature deer stag antlered animal",
                       "description": "nature deer stag antlered ANIMAL"})
    out = attrs.raw_text(meta)
    assert out.count("deer") == 1, out
    # a genuinely different description still survives
    meta2 = json.dumps({"title": "Nature deer", "description": "A stag in a forest"})
    assert attrs.raw_text(meta2).count("\n") == 1
