"""The a/b page's second deck (todo/139): a card names both arms, and the sheet
deck's older rows name only the first."""
import json
from contextlib import contextmanager

from pad import browse_review as br


def test_a_saved_pick_is_translated_to_the_arm_it_was_dealt_as(monkeypatch):
    decks = {"caption": [{"id": 7, "note": "", "rows": [
                {"model": "prose", "a": "x", "b": "y", "a_is": "qwen3-vl", "b_is": "merged"}]}],
             "sheet": [{"id": 7, "cells": 4, "rows": [
                 {"model": "wd", "a": "x", "b": "y", "a_is": "cells"}]}]}
    wrote = []

    class Db:
        def execute(self, sql, row):
            wrote.append((row[1], json.loads(row[3])))

        def commit(self):
            pass

    @contextmanager
    def writer():
        yield Db()
    monkeypatch.setattr(br, "ab_deck", lambda deck="sheet": decks[deck])
    monkeypatch.setattr(br, "writer", writer)
    br.ab_save({"deck": "caption", "id": 7, "rows": {"prose": {"pick": "b", "bad_a": 2, "bad_b": 0}}})
    br.ab_save({"id": 7, "rows": {"wd": {"pick": "tie", "bad_a": 0, "bad_b": 1}}})
    assert wrote == [("caption_ab", {"prose": {"pick": "merged", "bad_qwen3-vl": 2, "bad_merged": 0}}),
                     ("sheet_ab", {"wd": {"pick": "tie", "bad_cells": 0, "bad_whole": 1}})]
    assert br.ab_name({"deck": ["caption"]}) == "caption" and br.ab_name({"deck": ["x"]}) == "sheet"


def test_label_deck_serves_ab_rows_and_merges_picks(monkeypatch):
    """/label's card is one row of a deck card; its answer merges into the
    card's one fact in the arms' names, and undo takes only its own row."""
    from pad import browse_label, browse_review as br
    cards = [{"id": 7, "rows": [{"model": "first pair", "a": "x", "b": "y", "a_is": "merged", "b_is": "qwen3-vl"},
                                {"model": "second pair", "a": "p", "b": "q", "a_is": "qwen3-vl", "b_is": "merged"}]}]
    store = {}

    class DB:
        def execute(self, sql, args=()):
            if sql.startswith("SELECT"):
                v = store.get(args[1])
                return type("R", (), {"fetchone": lambda s: (v,) if v else None})()
            if sql.startswith("DELETE"):
                store.pop(args[1], None)
            else:
                store[args[1]] = args[3]
        def commit(self): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass

    monkeypatch.setattr(br, "ab_deck", lambda deck="sheet": cards if deck == "caption" else [])
    monkeypatch.setattr(br, "writer", DB)
    monkeypatch.setattr(br, "q", lambda sql, args=(): [(7,)] if "FROM images" in sql
                        else [(7, store["caption_ab"])] if "caption_ab" in store and args == ("caption_ab",) else [])
    got = browse_label.multi_items("ab", 5, (), "caption")
    assert [c["key"] for c in got] == ["ab:caption:7:first pair", "ab:caption:7:second pair"]
    assert got[0]["deck"] == "ab" and "a_is" not in json.dumps(got)
    browse_label.multi_save({"mode": "ab", "key": got[0]["key"], "value": "b"})
    assert json.loads(store["caption_ab"]) == {"first pair": {"pick": "qwen3-vl"}}
    assert [c["key"] for c in browse_label.multi_items("ab", 5, (), "caption")] == ["ab:caption:7:second pair"]
    browse_label.multi_undo({"mode": "ab", "key": got[0]["key"], "id": 7})
    assert "caption_ab" not in store
    assert "ab:caption" in browse_label.DECK
