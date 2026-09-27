"""The /label focus override: one attribute, until a class is filled.

Two things can go wrong here and neither shows up as an error. `focus` is
interpolated into the deck's SQL by name, so an unvalidated one is an injection
and a silently different deck; and a focused draw that still counted every
attribute's answers as spend would read a starved cell as fed - which is the
bug the override exists to fix, wearing the face of a working feature.
"""
import pytest

from pad import browse, browse_label, facets


def test_focus_is_validated_by_name():
    assert browse.focus_of("edges") == "edges"
    assert browse.focus_of("") is None
    assert browse.focus_of("edges' OR 1=1 --") is None


def test_until_needs_a_value_this_attribute_has():
    # no store read at all on these: a target that cannot be parsed is a focus
    # with no end, not an error, so nothing counts rows to find that out.
    for until in ("", "100", "nonsense:100", "anti-aliased", "anti-aliased:many"):
        assert browse.focus_need("edges", until) == {
            "attr": "edges", "value": None, "target": 0, "have": 0, "met": False}
    assert browse.focus_need(None, "anti-aliased:100") is None
    # every value the card can answer with is a target that parses
    assert set(facets.values("edges")) >= {"anti-aliased", "hard pixels"}


def test_focus_lapses_when_its_target_is_met(monkeypatch):
    monkeypatch.setattr(browse_label, "q", lambda *a, **k: [(7,)])
    assert browse.label_focus("edges", "anti-aliased:7")[0] is None
    assert browse.label_focus("edges", "anti-aliased:8")[0] == "edges"
    assert browse.label_focus("edges", "")[0] == "edges"


def test_worklist_is_parsed_and_bad_lines_are_skipped(tmp, monkeypatch):
    f = tmp / "worklist.tsv"
    f.write_text("# a comment\n\n7\tedges\n7\tviewpoint\n"
                 "8 dither\n9\tnot_an_attribute\nnope\tedges\n")
    monkeypatch.setattr(browse_label, "WORKLIST", f)
    browse_label._worklist.cache_clear()
    assert browse.worklist() == {7: ["edges", "viewpoint"], 8: ["dither"]}
    # an edit is picked up mid-session: the file is written by whatever built
    # the list, and a deck open for hours must not serve yesterday's
    f.write_text("11\tedges\n")
    assert browse.worklist() == {11: ["edges"]}
    monkeypatch.setattr(browse_label, "WORKLIST", tmp / "gone.tsv")
    assert browse.worklist() == {}


def test_worklist_drops_ids_that_are_not_live(db, tmp, monkeypatch):
    # a retired row is gone from `images` but stays in whatever file named it,
    # and a head that keeps it hands back one card fewer on every fetch with
    # nothing to say why. 6 of the first list were rejects.
    f = tmp / "worklist.tsv"
    f.write_text("999999999\tedges\n")
    monkeypatch.setattr(browse_label, "WORKLIST", f)
    browse_label._worklist.cache_clear()
    assert browse.worklist_head() == []


def test_focused_deck_asks_only_what_is_missing(db):
    ids = browse.label_queue("attrs", "edges")
    if not ids:
        pytest.skip("no candidates for the edges deck")
    held = ",".join(str(int(i)) for i in ids)
    assert db.execute("SELECT count(*) FROM image_facts WHERE attr='edges'"
                      f" AND image_id IN ({held})").fetchone()[0] == 0


def test_worklist_leads_the_deck_and_names_the_question(db, tmp, monkeypatch):
    row = db.execute(
        "SELECT i.id FROM images i WHERE i.state = 'live'"
        " AND i.clean_path IS NOT NULL AND NOT EXISTS"
        " (SELECT 1 FROM image_facts a WHERE a.image_id = i.id AND a.attr='dither')"
        " LIMIT 1").fetchone()
    if not row:
        pytest.skip("every image has a dither answer")
    f = tmp / "worklist.tsv"
    f.write_text(f"{row[0]}\tdither\n")
    monkeypatch.setattr(browse_label, "WORKLIST", f)
    browse_label._worklist.cache_clear()
    browse.label_queue.cache_clear()
    ids = browse.label_queue("attrs")
    assert ids[0] == row[0]
    assert browse.label_details(ids[:1])[0]["task"] == ["dither"]
    # and it is gone from the head once answered - nothing prunes the file
    assert browse.worklist_head("edges") == []
    # an edit re-draws: the deck memoises per (mode, focus) and computes the
    # head inside, so without the stamp in the key a rewritten file is
    # invisible until the cached 400 run short. No cache_clear() here on
    # purpose - that is the thing being tested.
    f.write_text("# nothing left\n")
    assert browse.label_queue("attrs", None, browse.worklist_stamp())[0] != row[0]
