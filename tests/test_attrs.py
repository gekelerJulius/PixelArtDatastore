"""The focus pass: what it sends to the LLM, and what it does with the answer.

No live model — `ask` is the seam. What is worth pinning here is the three
things that are not the happy path: a short title must not cost a call, NONE
must become "" rather than the word NONE, and "" must not read as "not done".
"""

from _store import NOW, add, scratch
import json

import pytest

from pad import attrs

LONG = ("Been grinding on my roguelike for eight months, solo dev, and the combat"
        " finally feels right. Wishlist it on Steam! Also here is a goblin.")


def store(meta):
    db = scratch()
    # signed, because `attrs` will not spend 8.4s on a row nobody has
    # checked for a family yet (variants.not_inherited)
    # has_meta is what `artist-focus` pends on (pg.PENDING); cap_wd_at was, until todo/143
    add(db, "/a.png", id=1, width=16, height=16, n_colors=4, bytes=10,
        shape_sha="sig", palette="[]", meta=json.dumps(meta),
        has_meta=True, cap_wd_at=NOW)
    db.commit()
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
    row = db.execute("SELECT artist_text FROM image_side WHERE image_id=1").fetchone()
    assert row["artist_text"] == ""
    assert list(attrs.focus(db)) == []


def test_source_text_prefers_the_focused_words(monkeypatch):
    db = store({"title": LONG})
    run(db, monkeypatch)
    row = db.execute("SELECT meta, artist_text FROM image_side WHERE image_id=1").fetchone()
    assert attrs.source_text(row) == "A goblin."
    # and an empty one reads as "the artist said nothing", not as the raw text
    db.execute("UPDATE image_side SET artist_text=''")
    row = db.execute("SELECT meta, artist_text FROM image_side WHERE image_id=1").fetchone()
    assert attrs.source_text(row) == attrs.NOTHING
    assert attrs.source_text(None) == attrs.NOTHING


def test_the_caption_run_writes_a_caption_and_leaves_the_facet_columns_alone(
        monkeypatch):
    """The default since 2026-09-06. The ten fields are paused, not deleted:
    the columns and the 3,440 rows already written stay exactly as they are,
    and a row this run touches must not acquire a `style` - the pending set is
    keyed on the merged caption precisely so it does not have to."""
    db = store({"title": "A goblin"})
    db.execute("INSERT INTO captions VALUES (1,'florence2','A green goblin.',now())")
    db.commit()
    monkeypatch.setattr(attrs, "ask", lambda *a, **k: {"caption": "a goblin"})
    monkeypatch.setattr(attrs, "unload", lambda *a, **k: None)
    assert len([f for _, f, err in attrs.run(db) if err is None]) == 1
    assert db.execute("SELECT text FROM captions WHERE model='merged'"
                      ).fetchone()[0] == "a goblin"
    assert not db.execute("SELECT 1 FROM image_facts WHERE image_id=1"
                          " AND attr='style'").fetchone()
    # ...and the row is no longer pending, which is the half that starves the
    # pipeline when it is wrong
    assert not [f for _, f, err in attrs.run(db) if err is None]


def test_focus_asks_once_per_distinct_text(monkeypatch, tmp_path):
    """The pack post that names 58k assets must cost one call, not 58k."""
    from pad import attrs

    db = scratch()
    long = "A pack of goblin sprites for my roguelike. " * 4
    for i in range(5):
        add(db, f"/p{i}.png", id=i + 1, meta=json.dumps({"title": long}),
            has_meta=True, cap_wd_at=NOW)
    db.commit()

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
              for k, v in attrs.CAPTION_SCHEMA["properties"].items()}
    monkeypatch.setattr(attrs, "ask", lambda p, *a, **k: (seen.append(p), answer)[1])
    for cos, wanted in ((0.30, attrs.ARTIST_FIRST), (0.01, attrs.ARTIST_LAST)):
        db = store({"title": "Candle in the clouds"})
        db.execute("INSERT INTO captions VALUES (1,'florence2','A white hand.',now())")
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
    assert "highest-ranked\nsource that names one" in body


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


# Two tests of the facet half were here: that `run` writes every facet it
# declares, and that every enum can answer "not applicable". That half is
# deleted (redesign § 8) - it had answered 1,991 rows of 6,716,808, and
# `time_of_day` was "not applicable" on 98% of them. The prompt is in git.


def test_the_merge_is_never_shown_a_hand_written_label():
    """A label is stored as a caption row, and the merge read every caption
    row: 957 of the 1,000 corpus-set `merged` captions had been handed their
    own answer (§ 14hu)."""
    db = store({"title": "x"})
    db.execute("INSERT INTO captions VALUES (1,'florence2','A white hand.',now())")
    db.execute("INSERT INTO captions VALUES (1,'gt-corpus','candle; flame',now())")
    db.commit()
    row = db.execute("SELECT i.*, s.palette, s.meta, s.artist_text FROM images i"
                     " LEFT JOIN image_side s ON s.image_id = i.id").fetchone()
    prompt = attrs.build_prompt(db, row)
    assert "A white hand." in prompt and "candle; flame" not in prompt
