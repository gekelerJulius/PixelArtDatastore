"""Every dealt deck in `browse_label.DEALT`, on a store built here: it serves
the dealer's order, drops a card once answered, drops a retired image only
where it is live-only, and counts an answer only if it postdates the deal.
One parametrised pass over the table, so a deck added there without a way to
answer it fails `test_every_deck_can_be_answered`."""
import datetime

import pytest
from _store import URL, add, scratch

from pad import browse, browse_label
from pad import db as dbmod
from pad.db import connect
from pad.browse_label import DEALT

# Written out rather than read off DEALT, so a change to the table is a change
# these tests see: the best-first decks, the ones an answer must postdate, and
# the training decks behind the gate.
DESC = {"rejectlike", "prefhi"}
SINCE = ("again", "readgate", "objp", "objj", "bg", "fg", "obj", "objb")
GATED = ("objp", "objj", "obj", "objb")
LIVE = set(DEALT) - {"again", "readgate"}

DEALT_AT = datetime.datetime(2026, 1, 2, tzinfo=datetime.timezone.utc)
BEFORE = DEALT_AT - datetime.timedelta(days=1)


def card(mode):
    return {"rejectlike": "reject_like", "medium": "medium:card", "gate": "medium:card",
            "again": "reask:f:pref", "readgate": "readgate:card",
            "holdout": "reject_suspect:holdout", "prefhi": "pref_pred"}.get(mode, f"{mode}:card")


def answer(db, mode, i, at):
    """What a person's answer writes for `mode`'s card on image i."""
    task = {"again": "f:pref", "readgate": "f:pref", "objp": "f:objp:dealer",
            "objj": "f:objj:dealer"}.get(mode, f"f:{mode}")
    if mode in ("rejectlike", "holdout"):
        db.execute("INSERT INTO verdicts VALUES (?, ?, true, ?)", (i, card(mode), at))
    elif mode in ("medium", "gate"):
        db.execute("UPDATE images SET human_medium = 'pixel art' WHERE id = ?", (i,))
    elif mode == "prefhi":
        db.execute("INSERT INTO image_facts (image_id, attr, value, conf, source, at)"
                   " VALUES (?, 'pref', '4', 1, 'human', ?)", (i, at))
    else:
        db.execute("INSERT INTO answers (image_id, task, value, at) VALUES (?, ?, 'x', ?)",
                   (i, task, at))


@pytest.fixture
def store(monkeypatch):
    db = scratch()
    monkeypatch.setattr(dbmod, "connect", lambda *a, **k: connect(URL))
    monkeypatch.setattr(browse_label, "deal_round", lambda *a: None)
    browse.label_queue.cache_clear()
    # past both gates without a human_medium, so the medium decks still ask
    for i in (1, 2, 3):
        add(db, f"/x/{i}.png", id=i, sha256=f"s{i}", clean_path=f"/x/{i}.png",
            pix_conf=0.9, arrival_at=DEALT_AT)
    db.commit()
    return db


def deal(db, mode, confs):
    for i, c in confs.items():
        db.execute("INSERT INTO image_facts (image_id, attr, value, conf, source, at)"
                   " VALUES (?, ?, '{\"stratum\": \"v4:gate\"}', ?, 'dealer', ?)",
                   (i, card(mode), c, DEALT_AT))
    db.commit()


def queue(mode):
    browse.label_queue.cache_clear()
    return browse.label_queue(mode)


@pytest.mark.parametrize("mode", list(DEALT))
def test_a_deck_serves_its_order_and_drops_what_is_answered(store, mode):
    deal(store, mode, {1: 0.3, 2: 0.1, 3: 0.2})
    want = [1, 3, 2] if mode in DESC else [2, 3, 1]
    assert queue(mode) == want

    answer(store, mode, want[0], datetime.datetime.now(datetime.timezone.utc))
    store.commit()
    assert queue(mode) == want[1:]

    store.execute("UPDATE images SET state = 'rejected' WHERE id = ?", (want[1],))
    store.commit()
    assert queue(mode) == (want[2:] if mode in LIVE else want[1:])


@pytest.mark.parametrize("mode", SINCE)
def test_an_answer_from_before_the_deal_asks_again(store, mode):
    deal(store, mode, {1: 0.1})
    answer(store, mode, 1, BEFORE)
    store.commit()
    assert queue(mode) == [1]


@pytest.mark.parametrize("mode", GATED)
def test_a_training_deck_holds_back_what_fails_the_gate(store, mode):
    deal(store, mode, {1: 0.1, 2: 0.2})
    store.execute("UPDATE images SET pix_conf = 0 WHERE id = 1")
    store.commit()
    assert queue(mode) == [2]


def test_ties_in_conf_are_served_in_one_order():
    """prefhi's first 400 cards shared one conf and reshuffled per refresh."""
    for sql in map(browse_label.dealt_sql, DEALT):
        assert sql.rstrip().endswith(f"{browse_label.pg.draw('p.image_id')} LIMIT ?")


def test_every_deck_can_be_answered(store):
    for mode in DEALT:
        answer(store, mode, 1, DEALT_AT)
    store.rollback()
