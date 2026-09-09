"""What does entry 41's `image_facts` cost, before the window is booked?

The entry proposes one tall fact table for the four shapes "what is true about
this image" lives in today. Two of its inputs are corpus-wide - `stats.dither`,
`aa` and `notpix` are ~1.03M rows apiece, and wd-tagger's tags are a comma list
on 1.03M `captions` rows - so "the tag table falls out for free as attr='tag'"
is a claim about tens of millions of rows and it has never been priced. This is
the kill-gate CLAUDE.md asks for: a few thousand images through the real DDL,
timed and weighed, extrapolated to 1,180,230, plus the query plans of the reads
that change shape. It writes to a scratch file and never touches the store.

    .venv/bin/python -m probes.facts_sizing [n]

The number it exists to produce is bytes and minutes per corpus, and whether a
tall read still takes an index. A migration is DDL and an exclusive lock over
1.18M rows; § 13c is what skipping the plan check costs.
"""
import json
import os
import sqlite3
import sys
import tempfile
import time

from pad import db as dbmod

CORPUS = 1_180_230

# Verbatim from TODO entry 41, plus the two indexes any read of it needs: the
# primary key answers "facts of this image", and a fact table whose whole point
# is `GROUP BY tag` cannot scan for it.
DDL = """
CREATE TABLE image_facts (
    image_id INTEGER NOT NULL,
    attr TEXT NOT NULL, value TEXT NOT NULL,
    conf REAL,
    source TEXT NOT NULL,
    at REAL NOT NULL, PRIMARY KEY (image_id, attr, source)) WITHOUT ROWID;
CREATE INDEX idx_facts_attr ON image_facts(attr, value, image_id);
"""

FACET_COLS = ("style", "medium", "perspective", "time_of_day", "setting",
              "mood", "objects", "characters", "items", "scenery")
AXES = ("dither", "aa", "notpix")


def rows_for(d, ids):
    """Every fact the four current shapes hold about these images."""
    ins = ",".join(str(i) for i in ids)
    now = time.time()
    out = []
    for r in d.execute(f"SELECT * FROM stats WHERE image_id IN ({ins})"):
        for a in AXES:
            if r[a] is not None:
                out.append((r["image_id"], a, str(r[a]), None, f"stats.{a}", now))
    for r in d.execute(f"SELECT * FROM images WHERE id IN ({ins})"):
        for c in FACET_COLS:
            if r[c] is not None:
                out.append((r["id"], c, str(r[c]), None, "attrs", now))
    for r in d.execute(f"SELECT image_id, attr, value FROM attributes"
                       f" WHERE image_id IN ({ins})"):
        out.append((r[0], r[1], r[2], None, "human", now))
    for r in d.execute(f"SELECT image_id, attr, value, conf, model FROM image_probes"
                       f" WHERE image_id IN ({ins})"):
        out.append((r[0], r[1], r[2], r[3], r[4], now))
    # the axis the entry says falls out for free: one row per tag, and the
    # comma list is what `image_tags` cannot GROUP BY today
    for r in d.execute("SELECT image_id, text FROM captions"
                       f" WHERE model='wd-tagger' AND image_id IN ({ins})"):
        for t in {t.strip() for t in (r[1] or "").split(",") if t.strip()}:
            out.append((r[0], "tag", t, None, "wd-tagger", now))
    return out


def main(n=20_000):
    d = dbmod.connect()
    # A fixed permutation, not the first n ids: ids are upload order, and the
    # oldest images are the ones every stage has finished. A *different*
    # constant from the 2654435761 the decks draw with, because the labelled
    # images are exactly the small-hash head of that one: with it, a 1.7%
    # sample carried 1,667 of the corpus's 2,564 human answers and priced the
    # `human` source 40x too high.
    ids = [r[0] for r in d.execute(
        "SELECT id FROM images ORDER BY (id * 2246822519) % 1000003 LIMIT ?", (n,))]
    print(f"{len(ids)} images sampled", flush=True)

    t = time.time()
    rows = rows_for(d, ids)
    read = time.time() - t
    per_src = {}
    for r in rows:
        per_src[r[4]] = per_src.get(r[4], 0) + 1

    path = os.path.join(tempfile.mkdtemp(), "facts.db")
    w = sqlite3.connect(path)
    w.executescript(DDL)
    t = time.time()
    w.executemany("INSERT OR REPLACE INTO image_facts VALUES (?,?,?,?,?,?)", rows)
    w.commit()
    write = time.time() - t
    size = os.path.getsize(path)

    scale = CORPUS / len(ids)
    print(f"\n{len(rows):,} facts from {len(ids):,} images"
          f" = {len(rows) / len(ids):.1f} per image")
    for s, c in sorted(per_src.items(), key=lambda kv: -kv[1]):
        print(f"  {s:<16}{c:>10,}{c * scale / 1e6:>8.1f}M corpus-wide")
    print(f"\nread {read:.1f}s, insert {write:.1f}s, {size / 1e6:.1f} MB on disk")
    print(f"corpus-wide: {int(len(rows) * scale):,} rows,"
          f" {size * scale / 1e9:.1f} GB, insert alone"
          f" {write * scale / 60:.0f} min (the read is the store's, and slower)")

    print("\nquery plans on the tall shape (sample db, real indexes):")
    for label, sql in (
            ("one image's facts",
             "SELECT * FROM image_facts WHERE image_id = 1"),
            ("pending: no dither yet",
             "SELECT image_id FROM image_facts WHERE attr='dither'"),
            ("the tag histogram /label cannot ask today",
             "SELECT value, count(*) FROM image_facts WHERE attr='tag'"
             " GROUP BY value ORDER BY 2 DESC LIMIT 50"),
            ("one tag's images",
             "SELECT image_id FROM image_facts WHERE attr='tag' AND value='robot'")):
        plan = " | ".join(r[3] for r in w.execute("EXPLAIN QUERY PLAN " + sql))
        flag = "  <- SCAN" if "SCAN" in plan and "USING" not in plan else ""
        print(f"  {label:<42}{plan}{flag}")
    t = time.perf_counter()
    w.execute("SELECT value, count(*) FROM image_facts WHERE attr='tag'"
              " GROUP BY value ORDER BY 2 DESC LIMIT 50").fetchall()
    # sample-only: a covering-index group-by is linear in the rows it covers,
    # so read it as "milliseconds here" and not as a corpus figure
    print(f"\ntag histogram over the sample's {per_src.get('wd-tagger', 0):,}"
          f" tag rows: {1000 * (time.perf_counter() - t):.0f} ms - and it is the"
          " query `image_tags` cannot express at all today")
    print(f"\nscratch db left at {path}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20_000)
