"""Captions written from pixels that no longer exist move out, reversibly."""
from _store import add, scratch

from pad import ingest


def _db():
    d = scratch()
    for i in (1, 2, 3):
        add(d, f"/{i}.png", id=i)
        for m in ("florence2", "dataset", "gt-opus", "merged"):
            d.execute("INSERT INTO captions VALUES (?,?,?,now())",
                      (i, m, f"{m} on {i}"))
    d.commit()
    return d


def test_only_the_recomputable_ones_move():
    # no backup file any more: `captions_retired` is a table in the same
    # database, so the move is one transaction rather than a copy into a second
    # sqlite file that a crash between the two halves could lose (redesign § 3).
    d = _db()
    moved = list(ingest.retire_captions(d, [1, 2], chunk=1))[-1][1]
    left = dict(d.execute("SELECT model, count(*) FROM captions GROUP BY 1"))
    assert moved == 4, moved                    # florence2 + merged, for 2 images
    assert left == {"dataset": 3, "gt-opus": 3, "florence2": 1, "merged": 1}, left

    # ...and the documented one-liner puts them back
    d.execute("INSERT INTO captions SELECT * FROM captions_retired")
    d.commit()
    assert d.execute("SELECT count(*) FROM captions").fetchone()[0] == 12
