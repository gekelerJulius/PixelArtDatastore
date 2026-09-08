"""Captions written from pixels that no longer exist move out, reversibly."""
import os
import sqlite3

from pad import ingest


def _db(tmp):
    d = sqlite3.connect(os.path.join(tmp, "t.db"))
    d.execute("CREATE TABLE captions (image_id INTEGER NOT NULL, model TEXT NOT NULL,"
              " text TEXT NOT NULL, created_at REAL NOT NULL,"
              " PRIMARY KEY (image_id, model))")
    rows = [(i, m, f"{m} on {i}", 1.0)
            for i in (1, 2, 3) for m in ("florence2", "dataset", "gt-opus", "merged")]
    d.executemany("INSERT INTO captions VALUES (?,?,?,?)", rows)
    d.commit()
    return d


def test_only_the_recomputable_ones_move(tmp):
    d, out = _db(tmp), os.path.join(tmp, "bak.db")
    moved = list(ingest.retire_captions(d, [1, 2], out, chunk=1))[-1][1]
    left = dict(d.execute("SELECT model, count(*) FROM captions GROUP BY 1").fetchall())
    assert moved == 4, moved                    # florence2 + merged, for 2 images
    assert left == {"dataset": 3, "gt-opus": 3, "florence2": 1, "merged": 1}, left

    # ...and the documented one-liner puts them back
    d.execute("ATTACH DATABASE ? AS bak", (out,))
    d.execute("INSERT OR IGNORE INTO captions SELECT * FROM bak.captions")
    d.commit()
    assert d.execute("SELECT count(*) FROM captions").fetchone()[0] == 12
    print("  4 of 12 captions retired and restored; gt-* and dataset never moved")
