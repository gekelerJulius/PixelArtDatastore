"""Can a retired image be given back the id its vector is filed under?

`rejects` has no id column, so the ETL has to invent one per rejected path -
except that `ingest.retire` writes the `emb_retired` row and the `rejects` row
inside one call, which makes the two tables the same sequence of retirements.
This measures whether merging them on `at` recovers the pairing, and it is the
gate for `etl.retired_ids`: below ~90% the vectors are not worth the risk and
every reject takes a minted id.

The number that decides it is not the match rate but the **collisions**: a
merge off by one row would pair paths with ids that belong to live images, and
constantly. Zero collisions over a million matches is the check.

    PYTHONPATH=. .venv/bin/python -m probes.retired_ids

`pad/etl.py` was deleted after the load, so this runs against the tree it was
measured in: `git worktree add /tmp/etl daefd0c`.
"""
from pad import etl

src = etl._src()
emb = src.execute("SELECT count(*) FROM emb_retired").fetchone()[0]
ids = etl.retired_ids(src)
live = {i for i, in src.execute("SELECT id FROM images")}
print(f"{emb:,} retired vectors, {len(ids):,} matched ({len(ids) / emb:.1%})")
print(f"distinct ids: {len(set(ids.values())):,}")
print(f"colliding with a live images.id: "
      f"{sum(1 for i in ids.values() if i in live):,}   <- must be 0")
