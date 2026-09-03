"""The /label view's write path, on a store built here.

The queue query and the verdict round trip are the only parts with logic in
them: everything else is a keystroke in a browser. What this guards is that a
verdict is written for every model behind a line (proposals are merged when two
sources wrote the same words) and that undo leaves nothing behind — an
irreversible label is worse than a missing one, since the whole point of the
tool is a ruler nobody has to re-litigate.
"""
import pytest

from pad import bench, browse
from pad import db as dbmod


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = str(tmp_path / "t.db")
    monkeypatch.setattr(dbmod, "connect", lambda p=path: _connect(p))
    browse.label_queue.cache_clear()
    browse.JUDGED.clear()
    d = _connect(path)
    for i in (1, 2, 3):
        d.execute(
            "INSERT INTO images(id, path, sha256, source, added_at, width, height,"
            " pixel_scale, n_colors, palette, has_alpha, alpha_ratio, format, bytes,"
            " phash, dhash, clean_path, meta) VALUES"
            f" ({i}, '/x/{i}.png', 'h', 'src{i % 2}', 0, 32, 32, 1, 8, '[]', 0, 0,"
            f" 'PNG', 1, 0, 0, '/x/{i}.png', '{{\"title\": \"a knight\"}}')")
        for m, t in (("florence2", "a green frog"), ("wd-tagger", "frog, solo"),
                     ("qwen3-vl", "A knight."), ("dataset", "a knight")):
            d.execute("INSERT INTO captions VALUES (?,?,?,0)", (i, m, t))
    d.commit()
    return d


def _connect(path):
    import sqlite3
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript(dbmod.SCHEMA)
    return db


def test_queue_and_merge(store):
    items = browse.label_items(9)
    # the hash draw, not id order: the sample is the § 2c one, reproducibly
    assert [i["id"] for i in items] == [2, 3, 1] == [
        i["id"] for i in browse.label_items(9)]
    # 'dataset' and the post title wrote the same words: one line, two models
    lines = {tuple(p["models"]): p["text"] for p in items[0]["props"]}
    assert ("title", "dataset") in lines or ("dataset", "title") in lines
    assert len(items[0]["props"]) == 4


def test_verdict_round_trip(store):
    it = browse.label_items(1)[0]
    shown = [m for p in it["props"] for m in p["models"]]
    wrong = [p for p in it["props"] if p["text"] == "a green frog"][0]["models"]
    browse.label_save({"id": it["id"], "shown": shown, "wrong": wrong, "text": ""})

    got = dict(store.execute("SELECT model, ok FROM verdicts").fetchall())
    assert got["florence2"] == 0 and got["qwen3-vl"] == 1
    assert set(got) == set(shown)          # every model behind a line is judged
    assert it["id"] not in [i["id"] for i in browse.label_items(9)]
    assert {m: a for m, a, _, _ in bench.verdicts(store)}["qwen3-vl"] == 1.0

    browse.label_undo(it["id"])
    assert not store.execute("SELECT 1 FROM verdicts").fetchall()
    assert it["id"] in [i["id"] for i in browse.label_items(9)]


def test_typed_subject_is_ground_truth(store):
    """All wrong plus a typed phrase is the only thing that grows the eval set."""
    browse.label_save({"id": 2, "shown": ["florence2"], "wrong": ["florence2"],
                       "text": "  a knight  "})
    assert store.execute("SELECT text FROM captions WHERE model='gt-human'"
                         ).fetchone()[0] == "a knight"
    ids, _, caps, _, _ = bench.evalset(store, source="opus")
    assert ids == [2] and caps == ["a knight"]     # bench pools it with gt-opus


def test_not_pixel_art_keeps_the_row(store):
    """Entry 13 needs the id and the embedding, so this is a verdict, not a
    retirement."""
    browse.label_save({"id": 3, "shown": [], "notpix": True})
    assert store.execute("SELECT ok FROM verdicts WHERE model='is_pixel_art'"
                         ).fetchone()[0] == 0
    assert store.execute("SELECT count(*) FROM images WHERE id=3").fetchone()[0] == 1
    assert not [m for m, *_ in bench.verdicts(store)]   # not scored as a captioner


def test_the_notpix_queue_writes_one_verdict_and_only_one(store):
    """Entry 13's review queue must not feed entry 14's ruler.

    The band is drawn worst-notpix-first, so it is deliberately unrepresentative;
    a caption verdict from it would go straight into the subject accuracies
    `bench.verdicts` reports. `enter` here means "yes, this is pixel art".
    """
    from pad import notpix
    store.execute("INSERT INTO stats(image_id, notpix) VALUES (1, 0.31), (2, -0.20)")
    store.commit()
    browse.label_queue.cache_clear()

    assert [i["id"] for i in browse.label_items(9, mode="notpix")] == [1]
    # 2 scores below the band; 3 has no score at all
    assert 2 in browse.label_queue("subject") and 3 in browse.label_queue("subject")

    browse.label_save({"id": 1, "mode": "notpix", "shown": ["florence2", "qwen3-vl"],
                       "wrong": ["florence2"], "notpix": True})
    got = store.execute("SELECT model, ok FROM verdicts").fetchall()
    assert [tuple(r) for r in got] == [("is_pixel_art", 0)]
    assert bench.verdicts(store) == []          # nothing reached the ruler

    # and `enter` on a row that is pixel art is the other half of the fraction
    browse.label_save({"id": 2, "mode": "notpix", "shown": ["florence2"], "wrong": []})
    assert store.execute("SELECT ok FROM verdicts WHERE image_id=2").fetchone()[0] == 1
    at0 = next(p for p in notpix.precision(store) if p[0] == 0.0)
    assert at0 == (0.0, 1, 1, 1.0)              # only #1 is above the band


def test_class_chips_write_one_value_and_settle_is_pixel_art(store):
    """The class is a label, not a filter, and it is the only place the answer
    lives - so `is_pixel_art` is derived from it rather than asked twice."""
    from pad import attrs
    browse.label_save({"id": 1, "shown": ["florence2"], "wrong": [],
                       "medium": "photograph", "tags": []})
    assert store.execute("SELECT human_medium FROM images WHERE id=1").fetchone()[0] \
        == "photograph"
    assert store.execute("SELECT ok FROM verdicts WHERE image_id=1"
                         " AND model='is_pixel_art'").fetchone()[0] == 0
    # every value the chips offer has to be one attrs is allowed to emit, since
    # attrs is handed this back as a fact it must not contradict
    assert "photograph" in attrs.MEDIA and "screenshot" in attrs.MEDIA
    # and undo takes the class back with everything else
    browse.label_undo(1)
    assert store.execute("SELECT human_medium FROM images WHERE id=1").fetchone()[0] is None


def test_tag_chips_are_untouched_is_right_and_stay_out_of_the_ruler(store):
    """Per-tag precision is a different measurement from a captioner's subject
    accuracy, and pooling them would report one under the other's name."""
    browse.label_save({"id": 2, "shown": ["wd-tagger"], "wrong": [],
                       "tags": ["frog", "solo", "sword"], "badtags": ["sword"]})
    got = dict(store.execute("SELECT model, ok FROM verdicts WHERE image_id=2"
                             " AND model LIKE 'tag:%'").fetchall())
    assert got == {"tag:frog": 1, "tag:solo": 1, "tag:sword": 0}
    assert [m for m, *_ in bench.verdicts(store)] == ["wd-tagger"]
    assert bench.tag_precision(store)[0] == {"tag": "(all tags)", "n": 3,
                                             "prec": 2 / 3}
    # the notpix queue must not assert a photograph's tags correct
    browse.label_save({"id": 3, "mode": "notpix", "tags": ["frog"], "notpix": True})
    assert store.execute("SELECT count(*) FROM verdicts WHERE image_id=3"
                         " AND model LIKE 'tag:%'").fetchone()[0] == 0
