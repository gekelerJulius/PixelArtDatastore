"""The /label view's write path, on a store built here.

The queue query and the verdict round trip are the only parts with logic in
them: everything else is a keystroke in a browser. What this guards is that a
verdict is written for every model behind a line (proposals are merged when two
sources wrote the same words) and that undo leaves nothing behind — an
irreversible label is worse than a missing one, since the whole point of the
tool is a ruler nobody has to re-litigate.
"""
from _store import URL, add, scratch
from pad.db import connect
import inspect
import pytest

from pad import bench, browse, browse_label
from pad import db as dbmod


@pytest.fixture
def store(monkeypatch):
    db = scratch()
    # `writer()` closes what `connect()` hands it, so this cannot return the
    # fixture's own connection - it would be closed after the first save.
    monkeypatch.setattr(dbmod, "connect", lambda *a, **k: connect(URL))
    browse.label_queue.cache_clear()
    browse_label.JUDGED.clear()
    browse.HIDDEN.clear()
    for i in (1, 2, 3):
        add(db, f"/x/{i}.png", id=i, sha256=f"s{i}", source=f"src{i % 2}", width=32, height=32,
            n_colors=8, clean_path=f"/x/{i}.png", meta='{"title": "a knight"}')
        for m, t in (("florence2", "a green frog"), ("wd-tagger", "frog, solo"),
                     ("qwen3-vl", "A knight."), ("dataset", "a knight")):
            db.execute("INSERT INTO captions VALUES (?,?,?,now())", (i, m, t))
    db.commit()
    return db


def test_a_reask_rides_in_the_suspects_deck_and_acts_when_it_flips(store):
    """`suspects.draw_reask` deals an old keep again. The suspects deck serves
    it among fresh cards, flagged as a re-ask; a reject there is a second
    answer in the log, and since the newest answer weighs double it flips the
    resolved label and retires the image (TODO entry 100)."""
    store.execute("INSERT INTO image_facts (image_id, attr, value, conf, source, at) VALUES (1, 'reject_suspect', '{}', 1, 'probe:siglip2', to_timestamp(0))")
    store.execute("INSERT INTO image_facts (image_id, attr, value, conf, source, at) VALUES (2, 'reject_suspect', '{}', 0, 'probe:siglip2', to_timestamp(0))")
    store.execute("INSERT INTO verdicts VALUES (2, 'reject_suspect', true, to_timestamp(0))")
    store.execute("INSERT INTO answers (image_id, task, value, at) VALUES (2, 'v:reject_suspect', 'true', to_timestamp(0))")
    store.execute("INSERT INTO image_facts (image_id, attr, value, conf, source, at) VALUES"
                  " (2, 'reject_suspect:again', '{\"stratum\": \"again:keep\"}', 0.5, 'probe:siglip2', to_timestamp(1))")
    store.commit()
    items = {it["id"]: it for it in browse.label_items(9, mode="suspects")}
    assert set(items) == {1, 2} and items[2].get("reask") == "again" and not items[1].get("reask")

    browse.label_save({"id": 2, "mode": "suspects", "keep": False, "reask": "again"})
    assert [r[0] for r in store.execute("SELECT value FROM answers WHERE image_id = 2"
                                        " ORDER BY at")] == ["true", "false"]
    assert store.execute("SELECT ok FROM verdicts WHERE image_id = 2"
                         " AND model = 'reject_suspect'").fetchone()[0] == 0
    assert store.execute("SELECT state FROM images WHERE id = 2").fetchone()[0] != "live"
    browse.label_queue.cache_clear()
    assert [it["id"] for it in browse.label_items(9, mode="suspects")] == [1]


def test_a_reject_bands_keeps_are_asked_again_first(store):
    import numpy as np
    from pad import suspects
    for i, s, at in ((1, "v1:train", 0), (2, "v1:rband:400", 5), (3, "v1:random", 1)):
        store.execute("INSERT INTO image_facts (image_id, attr, value, conf, source, at) VALUES (?, 'reject_suspect', ?, 0, 'probe:siglip2', to_timestamp(0))",
                      (i, f'{{"stratum": "{s}"}}'))
        store.execute("INSERT INTO verdicts VALUES (?, 'reject_suspect', true, to_timestamp(?))", (i, at))
    store.commit()
    assert suspects.draw_reask(store, 2, 10, np.random.default_rng(0)) == 2
    got = dict(store.execute("SELECT image_id, pad_json(value)->>'stratum' FROM image_facts"
                             " WHERE attr = 'reject_suspect:again'").fetchall())
    assert got == {2: "again:rband", 1: "again:keep"}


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
    # every caption answered is not every question answered: the class is still
    # unasked, so the card comes back carrying that instead
    assert it["id"] in [i["id"] for i in browse.label_items(9)]
    browse.label_save({"id": it["id"], "shown": [], "medium": "pixel art"})
    assert it["id"] not in [i["id"] for i in browse.label_items(9)]
    assert {m: a for m, a, _, _ in bench.verdicts(store)}["qwen3-vl"] == 1.0

    browse.label_undo(it["id"])
    assert not store.execute("SELECT 1 FROM verdicts").fetchall()
    assert it["id"] in [i["id"] for i in browse.label_items(9)]


def test_one_question_per_card(store):
    """The view asks one thing at a time, so the queue has to hand an image
    back until every question about it has an answer, and `answered` is what
    stops the browser asking the same one twice."""
    it = browse.label_items(1)[0]
    one = it["props"][0]
    browse.label_save({"id": it["id"], "shown": one["models"], "wrong": [],
                       "tags": [], "text": ""})

    again = [i for i in browse.label_items(9) if i["id"] == it["id"]][0]
    assert set(again["answered"]) == set(one["models"])
    assert again["medium"] is None            # still to be asked

    # and undo takes back that one answer, not the whole image
    browse.label_save({"id": it["id"], "shown": [], "medium": "pixel art"})
    browse.label_undo(it["id"], ["is_pixel_art"])
    assert store.execute("SELECT human_medium FROM images WHERE id=?",
                         (it["id"],)).fetchone()[0] is None
    assert set(dict(store.execute("SELECT model, ok FROM verdicts").fetchall())) \
        == set(one["models"])


def test_typed_subject_is_ground_truth(store):
    """All wrong plus a typed phrase is the only thing that grows the eval set."""
    browse.label_save({"id": 2, "shown": ["florence2"], "wrong": ["florence2"],
                       "text": "  a knight  "})
    assert store.execute("SELECT text FROM captions WHERE model='gt-human'"
                         ).fetchone()[0] == "a knight"
    ids, _, caps, _, _ = bench.evalset(store, source="opus")
    assert ids == [2] and caps == ["a knight"]     # bench pools it with gt-opus


def test_all_wrong_holds_the_image_for_the_subject_card(store):
    """The fourth question. Every proposal rejected and nothing typed is an
    image with no label at all, so the queue must not let it go - and it must
    let it go the moment a subject exists."""
    it = browse.label_items(1)[0]
    id_ = it["id"]
    shown = [m for p in it["props"] for m in p["models"]]
    browse.label_save({"id": id_, "shown": shown, "wrong": shown,
                       "medium": "pixel art", "tags": [], "text": ""})
    # every caption judged and the class answered, and it is still not done
    again = [i for i in browse.label_items(9) if i["id"] == id_][0]
    assert set(again["answered"]) >= set(shown) and not again["gt"]
    assert all(again["answered"][m] == 0 for m in shown)   # what the card asks on

    browse.label_save({"id": id_, "shown": [], "tags": [], "text": "a knight"})
    assert [i["id"] for i in browse.label_items(9) if i["id"] == id_] == []
    # and undo of that one card takes back the caption, not the verdicts
    browse.label_undo(id_, ["gt-human"])
    assert not store.execute("SELECT 1 FROM captions WHERE model='gt-human'").fetchall()
    assert id_ in [i["id"] for i in browse.label_items(9)]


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
    store.execute("INSERT INTO image_stats(image_id, notpix) VALUES (1, 0.31), (2, -0.20)")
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


def test_an_answered_image_waits_a_day_before_it_comes_back(store):
    """The reload bug: the draw order is stable, so an image answered a minute
    ago used to sit at the head of the next queue too and the deck replayed
    itself. It still has to come back - just not today."""
    it = browse.label_items(1)[0]
    browse.label_save({"id": it["id"], "shown": it["props"][0]["models"], "text": ""})
    browse.label_queue.cache_clear()
    # last, not gone: over the corpus the 400-row limit cuts it out entirely
    assert browse.label_queue("subject")[-1] == it["id"]

    store.execute("UPDATE verdicts SET at = at - interval '90000 seconds'")
    store.commit()
    browse.label_queue.cache_clear()
    assert browse.label_queue("subject")[0] == it["id"]   # back in the draw


def test_a_retired_deck_name_serves_the_subject_queue_not_a_silent_one():
    """`?q=dither` outlived its sub-deck. An unrecognised name must land on a
    named deck, never on a differently-drawn queue under the old label. That
    deck is the unified one now: `/label` is one deck in priority order, and
    the sub-decks keep their `?q=` names."""
    assert browse.mode_of("attrs") == "attrs"
    assert browse.mode_of("dither") == "deck"
    assert browse.mode_of("") == "deck"


def test_every_deck_has_a_link_and_every_link_is_a_deck():
    """The nav bar and MODES are one list written twice; the four per-facet
    links outlived their branches once already."""
    import re
    src = inspect.getsource(browse.label_view)
    linked = {m or "deck" for m in re.findall(r'"/label(?:\?q=(\w+))?"', src)}
    assert linked == set(browse.MODES), linked ^ set(browse.MODES)


def test_the_facet_deck_spreads_over_its_axes(store):
    """The deficit draw must not collapse onto one cell. A tiny store has one
    source and one palette bucket, so this asserts the shape of the query - that
    it runs, returns rows and orders them - rather than the balance itself,
    which docs/measured/attributes.md § 14av measures on the corpus."""
    # ids chosen to fall inside the draw's hash prefilter (browse.SLICE), which
    # a three-row store otherwise misses entirely
    for i in (5, 12, 19):
        add(store, f"/y/{i}.png", id=i, source=f"src{i % 2}", width=32, height=32,
            n_colors=8, clean_path=f"/y/{i}.png", shape_sha=f"s{i}", palette="[]")
    store.executemany("INSERT INTO image_stats(image_id, notpix, dither, aa)"
                      " VALUES (?, -0.1, ?, ?)",
                      [(i, 0.01 * i, 0.02 * i) for i, in
                       store.execute("SELECT id FROM images")])
    store.commit()
    browse.label_queue.cache_clear()
    ids = browse.label_queue("attrs")
    assert ids and len(set(ids)) == len(ids)


def test_the_rejectlike_deck_keeps_both_answers_and_undo_brings_a_reject_back(
        store, monkeypatch):
    """Entry 35. The deck serves the ranking in rank order; keep and reject are
    both verdicts, because precision needs its denominator; a reject really
    retires; and undoing one restores the file under a new id with its rank."""
    from pad import ingest, notpix

    store.executemany("INSERT INTO image_facts (image_id, attr, value, conf, source, at) VALUES (?, 'reject_like', ?, ?, 'probe:siglip2', to_timestamp(0))",
                      [(1, "/rej/a.png", 0.91), (2, "/rej/b.png", 0.97), (3, "/rej/a.png", 0.80)])
    store.commit()
    browse.label_queue.cache_clear()
    items = browse.label_items(9, mode="rejectlike")
    assert [i["id"] for i in items] == [2, 1, 3]
    assert items[0]["like"]["cos"] == 0.97 and "%2Frej%2Fb.png" in items[0]["like"]["src"]

    browse.label_save({"id": 2, "mode": "rejectlike", "keep": False})
    browse.label_save({"id": 1, "mode": "rejectlike", "keep": True})
    assert [r[0] for r in store.execute("SELECT id FROM images WHERE state <> 'live'")] == [2]
    assert dict(store.execute("SELECT image_id, ok FROM verdicts")) == {2: False,
                                                                        1: True}
    top = list(notpix.reject_precision(store, ks=(1, 3)))
    assert top[0][:3] == (1, 1, 1) and top[1][:3] == (3, 2, 1), top

    # the id does not change any more - restore is the retirement backwards
    def restore(db, like, path=None, copies=False):
        assert path == "/x/2.png" and copies, "undo brings the byte copies back too"
        db.execute("UPDATE images SET state='live', reason=NULL WHERE path=?", (path,))
        db.commit()
        yield path, 2
    monkeypatch.setattr(ingest, "restore", restore)
    assert browse.label_undo(2, ["reject_like"], "/x/2.png") == 2
    assert store.execute("SELECT image_id FROM image_facts WHERE value='/rej/b.png'"
                         ).fetchone()[0] == 2
    assert store.execute("SELECT count(*) FROM verdicts WHERE image_id=2").fetchone()[0] == 0
    browse.label_queue.cache_clear()
    assert [i["id"] for i in browse.label_items(9, mode="rejectlike")] == [2, 3]


def test_the_suspects_deck_writes_its_own_verdicts_and_leaves_entry_35_alone(
        store, monkeypatch):
    """A suspects answer is a `reject_suspect` verdict, a reject really retires,
    the tally reads per axis:side, and entry 35's rows are untouched."""
    import json

    from pad import suspects

    card = lambda s: json.dumps({"stratum": s})
    store.executemany("INSERT INTO image_facts (image_id, attr, value, conf, source, at) VALUES (?, ?, ?, ?, 'probe:siglip2', to_timestamp(0))",
                      [(1, "reject_suspect", card("dom_share:high:0"), 2),
                       (2, "reject_suspect", card("dom_share:high:1"), 1),
                       (3, "reject_suspect", card("random"), 3),
                       (3, "reject_like", "/rej/a.png", 0.9)])
    store.commit()
    browse.label_queue.cache_clear()
    assert [i["id"] for i in browse.label_items(9, mode="suspects")] == [2, 1, 3]

    browse.label_save({"id": 2, "mode": "suspects", "keep": False})
    browse.label_save({"id": 1, "mode": "suspects", "keep": True})
    assert [r[0] for r in store.execute("SELECT id FROM images WHERE state <> 'live'")] == [2]
    assert set(map(tuple, store.execute("SELECT image_id, model, ok FROM verdicts"))) == {
        (2, "reject_suspect", 0), (1, "reject_suspect", 1)}
    assert [r[:3] for r in suspects.tally(store)] == [("dom_share:high", 2, 1)]
    assert browse.label_undo(1, ["reject_suspect"], None) == 1
    assert store.execute("SELECT count(*) FROM verdicts").fetchone()[0] == 1
    assert store.execute("SELECT count(*) FROM image_facts WHERE attr='reject_like'"
                         ).fetchone()[0] == 1


def test_not_pixel_art_is_a_keep_that_records_why(store, monkeypatch):
    """`p` on a suspects card: nothing retires, the bin counts it as a keep, and
    the marker is its own model name.

    Not `is_pixel_art = 0` - the subject and tags queues both exclude an image
    holding that, and these are kept *because* they are worth labelling: a
    photograph or a UI screenshot the generator and the notpix detector can
    learn from. Counting it as a keep is what makes a bin that would retire it
    fail its own bound instead of silently taking it.
    """
    import json

    from pad import suspects

    store.execute("INSERT INTO image_facts (image_id, attr, value, conf, source, at) VALUES (1, 'reject_suspect', ?, 1, 'probe:siglip2', to_timestamp(0))",
                  (json.dumps({"stratum": "v9:rank:1000"}),))
    store.commit()
    browse.label_save({"id": 1, "mode": "suspects", "keep": True, "notpix": True})
    assert store.execute("SELECT state FROM images WHERE id = 1").fetchone()[0] == "live", \
        "a not-pixel-art answer never retires"
    assert set(map(tuple, store.execute("SELECT model, ok FROM verdicts"))) == {
        ("reject_suspect", 1), ("reject_suspect:notpix", 0)}
    # the bin sees one answered and none rejected: `tally` joins on the bare
    # model name, so the marker row cannot leak into a precision denominator
    assert [r[:3] for r in suspects.tally(store)] == [("rank:1000", 1, 0)]
    browse.label_undo(1, ["reject_suspect", "reject_suspect:notpix"], None)
    assert store.execute("SELECT count(*) FROM verdicts").fetchone()[0] == 0


def test_a_stale_judged_entry_cannot_wedge_the_deck(store):
    """A card the queue still offers is never legitimately in JUDGED.

    JUDGED is this process's memory and a reject-then-undo leaves an entry
    behind. Every queue's SQL already excludes what has been answered, so an id
    it still returns is stale by construction - and without this the deck reads
    "queue empty" over a card it cannot see while `suspects.pending` disagrees,
    so the round refuses to deal and nothing says why. It wedged on a live
    store (#3106391, 2026-09-12) until the server was restarted.
    """
    import json

    from pad import suspects

    store.execute("INSERT INTO image_facts (image_id, attr, value, conf, source, at) VALUES (1, 'reject_suspect', ?, 1, 'probe:siglip2', to_timestamp(0))",
                  (json.dumps({"stratum": "v9:rank:30000"}),))
    store.commit()
    browse.label_queue.cache_clear()
    browse_label.JUDGED.add(1)                       # what the undo left behind
    assert suspects.pending(store) == 1, "the round counts it..."
    assert [i["id"] for i in browse.label_items(9, mode="suspects")] == [1], \
        "...so the deck must be able to show it"
    assert 1 not in browse_label.JUDGED, "and the stale entry is gone, not worked around"


def test_the_suspects_draw_takes_both_tails_skips_byte_copies_and_only_adds(
        store, monkeypatch):
    import json

    import numpy as np

    from pad import outliers, suspects

    store.execute("UPDATE images SET sha256 = 'rejected' WHERE id = 3")
    store.commit()
    monkeypatch.setattr(suspects, "WEIGHT", {"dom_share": 1})
    monkeypatch.setattr(suspects, "COS_CARDS", 1)
    monkeypatch.setattr(suspects, "RANDOM_CARDS", 1)
    monkeypatch.setattr(suspects, "freeze", lambda db: (["/rej/r.png"], {"rejected"}, None))
    monkeypatch.setattr(suspects, "nearest", lambda db, refs, ids: {
        1: (0.9, "/rej/r.png"), 2: (0.5, "/rej/r.png"), 3: (0.99, "/rej/r.png")})
    # 1 is far above the median, 2 far below, 3 furthest of all but a byte copy
    z = np.array([[5.0], [-3.0], [6.0]])
    monkeypatch.setattr(outliers, "scores", lambda db: (
        np.array([1, 2, 3]), None, z, ["dom_share"], z / 10))

    assert suspects.draw(store) == 2
    cards = {r[0]: json.loads(r[1]) for r in store.execute(
        "SELECT image_id, value FROM image_facts WHERE attr = 'reject_suspect'")}
    assert {i: c["stratum"] for i, c in cards.items()} == {
        1: "dom_share:high:0", 2: "dom_share:low:0"}
    assert cards[1]["z"] == {"dom_share": 5.0} and cards[1]["cos"] == 0.9
    assert suspects.draw(store) == 0, "a second draw re-asks nothing"


def test_certify_of_a_vector_round_skips_a_retired_card_with_no_vector(
        store, monkeypatch, tmp_path):
    """v26's second look died on the first retired card `emb_retired` had lost."""
    import json

    import numpy as np

    from pad import suspects

    add(store, "/rej/99.png", id=99, state="rejected", reason="manual")
    store.execute("INSERT INTO image_facts (image_id, attr, value, conf, source, at) VALUES (99, 'reject_suspect', ?, 0, 'probe:siglip2', to_timestamp(0))",
                  (json.dumps({"cos": 0.8, "z": {}, "raw": {}}),))
    store.commit()
    (tmp_path / "v9.json").write_text(json.dumps({"vdim": 2, "t": 0.5}))
    monkeypatch.setattr(suspects, "MODELS", tmp_path)
    monkeypatch.setattr(suspects, "freeze", lambda db: None)
    monkeypatch.setattr(suspects, "_features", lambda db, refs: (
        np.array([1]), np.zeros((1, 0)), [], np.zeros((1, 0)), {}, np.array([False])))
    monkeypatch.setattr(suspects, "fire_mask", lambda *a: np.array([False]))
    monkeypatch.setattr(suspects, "vectors", lambda db, ids: {})

    def rule(z, raw, cos, vec=None):
        if vec is None:
            raise ValueError("needs a vector")
        return True
    monkeypatch.setattr(suspects, "rule", lambda name: rule)
    assert suspects.certify(store, "v9", n=5) == (0, 0)


def test_certify_samples_its_rules_fire_set_and_keeps_a_retired_pilot_reject(
        store, monkeypatch):
    """A cohort is its own attr, so a live pilot card joins it instead of being
    dropped by the key; a pilot card the deck retired fires on its snapshot."""
    import json

    import numpy as np

    from pad import outliers, suspects

    store.execute("UPDATE images SET sha256 = 'rejected' WHERE id = 3")
    snap = lambda zv: json.dumps({"stratum": "dom_share:high:0", "cos": 0.8,
                                  "z": {"dom_share": zv}, "raw": {"dom_share": None}})
    # 1 holds a pilot card and is live; 99 was a pilot card rejected and retired
    add(store, "/rej/99.png", id=99, state="rejected", reason="manual")
    store.executemany("INSERT INTO image_facts (image_id, attr, value, conf, source, at) VALUES (?, 'reject_suspect', ?, 0,"
                      " 'probe:siglip2', to_timestamp(0))", [(1, snap(5.0)), (99, snap(7.0))])
    store.execute("INSERT INTO verdicts VALUES (99, 'reject_suspect', false, to_timestamp(0))")
    store.commit()
    monkeypatch.setattr(suspects, "WEIGHT", {"dom_share": 1})
    monkeypatch.setattr(suspects, "RULES", {"dom": lambda z, raw, cos: z["dom_share"] >= 4})
    monkeypatch.setattr(suspects, "freeze", lambda db: (["/rej/r.png"], {"rejected"}, None))
    monkeypatch.setattr(suspects, "nearest", lambda db, refs, ids: {
        1: (0.9, "/rej/r.png"), 2: (0.5, "/rej/r.png"), 3: (0.99, "/rej/r.png")})
    z = np.array([[5.0], [-3.0], [6.0]])
    monkeypatch.setattr(outliers, "scores", lambda db: (
        np.array([1, 2, 3]), None, z, ["dom_share"], z / 10))

    # 1 fires live, 99 on its snapshot, 3 would but is a byte copy, 2 does not
    assert suspects.certify(store, "dom", n=5) == (2, 2)
    assert suspects.certify(store, "dom", n=5) == (2, 0), "a top-up re-asks nothing"
    assert ("certify:dom", 1, 1) in [r[:3] for r in suspects.tally(store)]
    # a certify card with no pilot card beside it still reaches the queue...
    store.execute("DELETE FROM image_facts WHERE image_id = 1 AND attr = 'reject_suspect'")
    store.commit()
    browse.label_queue.cache_clear()
    assert [i["id"] for i in browse.label_items(9, mode="suspects")] == [1]
    # ...and is the only kind the fresh row counts: 99's pilot answer is not
    store.execute("INSERT INTO verdicts VALUES (1, 'reject_suspect', true, to_timestamp(0))")
    rows = [r[:3] for r in suspects.tally(store)]
    assert ("certify:dom", 2, 1) in rows and ("certify:dom fresh", 1, 0) in rows


def test_a_round_cohorts_fresh_row_leaves_out_answers_given_before_it_froze(
        store, monkeypatch, tmp_path):
    """`_training` reads every cohort answer, so one given before v9 froze
    trained v9 even with no deck card beside it."""
    import json

    from pad import suspects

    monkeypatch.setattr(suspects, "MODELS", tmp_path)
    (tmp_path / "v9.json").write_text(json.dumps({"at": 100.0}))
    card = json.dumps({"stratum": "certify"})
    store.executemany("INSERT INTO image_facts (image_id, attr, value, conf, source, at) VALUES (?, 'certify:v9', ?, 0, 'probe:siglip2', to_timestamp(0))",
                      [(1, card), (2, card)])
    store.executemany("INSERT INTO verdicts VALUES (?, 'reject_suspect', false, to_timestamp(?))",
                      [(1, 50.0), (2, 200.0)])
    store.commit()
    rows = [r[:3] for r in suspects.tally(store)]
    assert ("certify:v9", 2, 2) in rows and ("certify:v9 fresh", 1, 1) in rows


def test_a_group_certifies_like_a_rule_including_the_cards_it_retired(store, monkeypatch):
    """`--certify group:<url>` has no predicate over (z, raw, cos): the fire set
    is a column - live images by their submission, and the snapshot's own
    `group` for a card the deck has since retired. The retired half had no test
    and was broken on its first real use."""
    import json

    import numpy as np

    from pad import outliers, suspects

    url = "https://opengameart.org/content/pack"
    store.execute("UPDATE image_side SET meta = ?", (json.dumps({"url": url}),))
    store.execute("UPDATE images SET sha256 = 'rejected' WHERE id = 3")   # a byte copy
    add(store, "/rej/99.png", id=99, state="rejected", reason="manual")
    store.execute("INSERT INTO image_facts (image_id, attr, value, conf, source, at) VALUES (99, 'reject_suspect', ?, 0, 'probe:siglip2', to_timestamp(0))",
                  (json.dumps({"group": url, "cos": 0.8, "stratum": "v1:top",
                               "z": {"dom_share": 7.0}, "raw": {"dom_share": None}}),))
    store.execute("INSERT INTO verdicts VALUES (99, 'reject_suspect', false, to_timestamp(0))")
    store.commit()
    monkeypatch.setattr(suspects, "WEIGHT", {"dom_share": 1})
    monkeypatch.setattr(suspects, "freeze", lambda db: (["/rej/r.png"], {"rejected"}, None))
    monkeypatch.setattr(suspects, "nearest", lambda db, refs, ids: {
        1: (0.9, "/rej/r.png"), 2: (0.5, "/rej/r.png"), 3: (0.99, "/rej/r.png")})
    z = np.array([[5.0], [-3.0], [6.0]])
    monkeypatch.setattr(outliers, "scores", lambda db: (
        np.array([1, 2, 3]), None, z, ["dom_share"], z / 10))

    # 1 and 2 are live in the group, 99 is retired from it, 3 is a byte copy
    assert suspects.certify(store, f"group:{url}", n=5) == (3, 3)
    assert suspects.certify(store, f"group:{url}", n=5) == (3, 0), "a top-up re-asks nothing"
    # the tally trims the submission prefix: the label is read in a table cell
    assert ("certify:group:oga/pack", 1, 1) in [r[:3] for r in suspects.tally(store)]


def test_every_medium_has_a_definition_on_the_page():
    from pad.attrs import MEDIA, MEDIA_MEANS
    assert list(MEDIA_MEANS) == MEDIA
    assert "what each medium means" in browse.label_view("medium")


def test_the_medium_deck_writes_the_kind_and_a_p_press_can_carry_one(store, monkeypatch):
    """`medium.next_round`'s cards are answered into `human_medium`, the column
    its fit reads; and a `p` in the suspects deck with a chip writes the same
    column, which undo takes back with the keep."""
    monkeypatch.setattr(browse_label, "deal_round", lambda cmd: None)
    store.execute("INSERT INTO image_facts (image_id, attr, value, conf, source, at) VALUES (1, 'medium:card', '{}', 0, 'probe:siglip2', to_timestamp(0))")
    store.execute("INSERT INTO image_facts (image_id, attr, value, conf, source, at) VALUES (2, 'reject_suspect', '{}', 0, 'probe:siglip2', to_timestamp(0))")
    store.commit()
    assert [i["id"] for i in browse.label_items(9, mode="medium")] == [1]
    browse.label_save({"id": 1, "mode": "medium", "medium": "photograph"})
    assert store.execute("SELECT human_medium FROM images WHERE id = 1").fetchone()[0] == "photograph"
    assert store.execute("SELECT ok FROM verdicts WHERE image_id = 1"
                         " AND model = 'is_pixel_art'").fetchone()[0] == 0
    browse.label_queue.cache_clear()
    assert browse.label_items(9, mode="medium") == []

    browse.label_save({"id": 2, "mode": "suspects", "keep": True, "notpix": True,
                       "medium": "3d render"})
    assert store.execute("SELECT human_medium FROM images WHERE id = 2").fetchone()[0] == "3d render"
    browse.label_undo(2, ["reject_suspect", "reject_suspect:notpix"], None)
    assert store.execute("SELECT human_medium FROM images WHERE id = 2").fetchone()[0] is None


def test_the_tag_confidence_deck_asks_its_sampled_chips_under_its_own_prefix(store):
    """Entry 12's chips reach below the stage's 0.35 cut. Answered as `tag:`
    they would read as the shipped tags' precision; as `tagc:` they are only
    this deck's, and the card leaves the queue once every sampled chip has one."""
    import json
    store.execute("INSERT INTO image_facts (image_id, attr, value, conf, source, at) VALUES (1, 'tagconf:card', ?, 0.1, 'probe:wd-tagger', to_timestamp(0))",
                  (json.dumps({"tags": {"frog": 0.9, "hat": 0.1}}),))
    store.execute("INSERT INTO image_facts (image_id, attr, value, conf, source, at) VALUES (2, 'outline', 'outlined', 0.8, 'probe:siglip2', to_timestamp(0))")
    store.commit()
    assert browse.label_queue("tagconf") == [1]
    (it,) = browse.label_items(5, mode="tagconf")
    assert it["tags"] == ["frog", "hat"] and it["props"] == []
    browse.label_save({"id": 1, "mode": "tagconf", "tags": ["hat"], "badtags": ["hat"]})
    browse.label_queue.cache_clear()
    assert browse.label_queue("tagconf") == [1]                  # one chip still unjudged
    browse.label_save({"id": 1, "mode": "tagconf", "tags": ["frog"], "badtags": []})
    browse.label_queue.cache_clear()
    assert browse.label_queue("tagconf") == []
    got = dict(store.execute("SELECT model, ok FROM verdicts WHERE image_id = 1").fetchall())
    assert got == {"tagc:hat": 0, "tagc:frog": 1}
    assert bench.tag_precision(store)[0]["n"] == 0


def test_the_parts_deck_answers_under_its_own_prefix(store):
    """Entry 119: a `noun:` verdict says the noun is in the image; "is the
    cut-out part a head" is a different claim about the same image and noun."""
    import json
    store.execute("INSERT INTO image_facts (image_id, attr, value, conf, source, at) VALUES (1, 'parts:card', ?, 0, 'probe:parts', to_timestamp(0))",
                  (json.dumps({"tags": {"head": ["neighbours"], "knight": ["prior"]}}),))
    store.commit()
    (it,) = browse.label_items(5, mode="parts")
    assert it["tags"] == ["head", "knight"] and "name" not in it
    browse.label_save({"id": 1, "mode": "parts", "tags": ["head"], "badtags": []})
    browse.label_save({"id": 1, "mode": "parts", "tags": ["knight"], "badtags": ["knight"]})
    browse.label_queue.cache_clear()
    assert browse.label_queue("parts") == []
    got = dict(store.execute("SELECT model, ok FROM verdicts WHERE image_id = 1").fetchall())
    assert got == {"part:head": 1, "part:knight": 0}


def test_the_content_deck_is_pending_per_chip_not_per_verdict_count(store):
    """Entry 101: a noun typed in is a verdict no chip asked for, so a count of
    verdicts against a count of chips would retire the card with a chip still
    unjudged."""
    import json
    store.execute("INSERT INTO image_facts (image_id, attr, value, conf, source, at) VALUES (1, 'content:card', ?, 0, 'probe:content', to_timestamp(0))",
                  (json.dumps({"tags": {"cat": ["merged"], "moon": ["decoy"]}}),))
    store.commit()
    (it,) = browse.label_items(5, mode="content")
    assert it["tags"] == ["cat", "moon"]
    browse.label_save({"id": 1, "mode": "content", "tags": ["hat"], "badtags": []})   # typed in
    browse.label_save({"id": 1, "mode": "content", "tags": ["cat"], "badtags": []})
    browse.label_queue.cache_clear()
    assert browse.label_queue("content") == [1]                  # moon still unjudged
    browse.label_save({"id": 1, "mode": "content", "tags": ["moon"], "badtags": ["moon"]})
    browse.label_queue.cache_clear()
    assert browse.label_queue("content") == []
    got = dict(store.execute("SELECT model, ok FROM verdicts WHERE image_id = 1").fetchall())
    assert got == {"noun:hat": 1, "noun:cat": 1, "noun:moon": 0}


def test_the_medium_card_acts_as_it_labels(store):
    """"not pixel art" is a person's answer, so it retires on the spot - the
    gate's certified bound is what licenses retiring the *unanswered* rest, not
    an answered card. Borderline retires too (owner, 2026-09-29); pixel art keeps."""
    from pad import medium
    # distinct shapes: `reject_image` takes an image's recolours with it
    # (ingest.retire_family, equal shape_sha), and the fixture's three rows
    # share one - which would retire all three off the first answer
    store.executemany("UPDATE images SET shape_sha = ?, sha256 = ? WHERE id = ?",
                      [(f"s{i}", f"h{i}", i) for i in (1, 2, 3)])
    store.commit()
    browse.label_save({"id": 1, "mode": "medium", "medium": medium.NOTPIX})
    browse.label_save({"id": 2, "mode": "random", "medium": medium.BORDER})
    browse.label_save({"id": 3, "mode": "medium", "medium": medium.PIXEL})
    db = connect(URL)
    state = dict(db.execute("SELECT id, state FROM images WHERE id IN (1,2,3)"))
    assert state.get(1, "gone") != "live" and state.get(2, "gone") != "live"
    assert state[3] == "live"
    assert dict(db.execute("SELECT id, human_medium FROM images"
                           " WHERE id = 3")) == {3: medium.PIXEL}
    # ...and the retired one keeps its answer under the id it had
    assert db.execute("SELECT ok FROM verdicts WHERE image_id = 1"
                      " AND model = 'is_pixel_art'").fetchone()[0] is False


def test_the_default_deck_is_served_by_priority_and_nothing_else(monkeypatch):
    """Entry 99: the highest-priority sub-deck with cards, then the next; a
    dealt-out deck is passed over, and every card is tagged with where it came
    from - the tag is what lets one page ask a different question per card."""
    left = {"empty": 0, "a": 14, "b": 100, "off": 100}
    def fake(n, skip=(), mode="subject", focus=None):
        k = min(n, left[mode])
        left[mode] -= k
        return [{"id": f"{mode}{left[mode] + i}"} for i in range(k)]
    monkeypatch.setattr(browse_label, "label_items", fake)
    monkeypatch.setattr(browse_label, "DECK", ("empty", "a", "b"))

    def deal(n):
        return [it["deck"] for it in browse_label.deck_items(n, ())]
    assert deal(12) == ["a"] * 12
    assert deal(4) == ["a", "a", "b", "b"]
    left["a"] = 1                      # a higher deck that gets cards leads at once
    assert deal(2) == ["a", "b"]
    assert left["off"] == 100


def test_priority_is_a_unique_number_and_zero_is_off():
    pri = {d: p for p, d, *_ in browse_label.QUEUE}
    assert list(browse_label.DECK) == sorted((d for d in pri if pri[d]), key=lambda d: -pri[d])
    assert browse_label.DECK[-1] == "random" and pri["medium"] == 0 and "medium" not in browse_label.DECK


def test_a_one_attribute_sub_deck_asks_only_that_attribute(monkeypatch):
    """`attrs:<a>` is the attrs deck focused on one attribute, and each card
    names it as its task, so the page asks that and nothing else."""
    asked = []
    def fake(n, skip=(), mode="subject", focus=None):
        asked.append((mode, focus))
        return [{"id": 1}]
    monkeypatch.setattr(browse_label, "label_items", fake)
    monkeypatch.setattr(browse_label, "DECK", ("attrs:outline",))
    (it,) = browse_label.deck_items(1, ())
    assert asked == [("attrs", "outline")]
    assert it["deck"] == "attrs" and it["task"] == ["outline"]


def test_a_card_answered_twice_overwrites_instead_of_500ing(store):
    """The client puts a card back in the deck when a save fails, so a save
    that cannot repeat is a card that can never leave it (owner, 2026-09-21)."""
    browse.label_save({"id": 1, "mode": "suspects", "keep": True})
    browse.label_save({"id": 1, "mode": "suspects", "keep": False})
    assert store.execute("SELECT ok FROM verdicts WHERE image_id=1"
                         " AND model='reject_suspect'").fetchone()[0] is False


def test_a_retired_image_is_not_dealt_as_a_suspect_or_a_rejectlike(store):
    """99 suspects cards and 3,228 reject_like ones were images another path
    had already retired: they render "0x0" and no answer removes them."""
    store.execute("UPDATE images SET state='rejected' WHERE id=2")
    store.executemany("INSERT INTO image_facts (image_id, attr, value, conf,"
                      " source, at) VALUES (?, ?, '', ?, 'p', to_timestamp(0))",
                      [(1, "reject_suspect", 0.1), (2, "reject_suspect", 0.2),
                       (1, "reject_like", 0.9), (2, "reject_like", 0.8)])
    store.commit()
    browse.label_queue.cache_clear()
    assert 2 not in browse.label_queue("suspects")
    assert 2 not in browse.label_queue("rejectlike")
    assert 1 in browse.label_queue("suspects")


def test_a_bulk_score_acts_but_does_not_train(store):
    """A `bulk:` deck is one verdict over a set by name: it lands in the store
    like any pref, but a trainer reading through `answers.NOT_BULK` sees only
    the cards a person answered - including one answered before the bulk."""
    from pad import answers
    browse_label._answer(1, dbmod.utcnow(), [("f:pref", "3")], "bulk:x")
    browse_label._answer(2, dbmod.utcnow(), [("f:pref", "notpix")], None)
    browse_label._answer(2, dbmod.utcnow(), [("f:pref", "3")], "bulk:x")
    browse_label._answer(3, dbmod.utcnow(), [("f:pref", "4")], "readgate")
    facts = dict(store.execute("SELECT image_id, value FROM image_facts WHERE attr = 'pref'"))
    assert facts == {1: "3", 2: "3", 3: "4"}
    train = {i for i, in store.execute(
        "SELECT image_id FROM image_facts WHERE attr = 'pref' AND " + answers.NOT_BULK)}
    assert train == {2, 3}
