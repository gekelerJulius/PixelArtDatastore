"""The gate retires only the population its cards were drawn from.

Images ingested or re-scored after the deal were never eligible for a card, so
the bound says nothing about them.
"""

import datetime

from _store import add, scratch


def _at(t):
    """Epoch seconds as the timestamptz the columns hold now."""
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc)
from pad import medium
from pad.db import connect


def test_gated_before_excludes_later_arrivals_and_rescores(tmp_path):
    db = scratch()
    for i, added, scored in ((1, 10, 10), (2, 30, 30), (3, 10, 30), (4, 10, 10)):
        add(db, f"{i}.png", id=i, width=1, height=1, n_colors=1,
            added_at=_at(added))
        db.execute("INSERT INTO image_facts (image_id, attr, value, conf, source, at) VALUES (?, ?, '', ?, 'probe:siglip2', to_timestamp(?))",
                   (i, medium.PIX, 0.9 if i == 4 else 0.01, scored))
    assert sorted(medium._gated(db)) == [1, 2, 3]
    assert medium._gated(db, before=_at(20)) == [1]
