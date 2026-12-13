"""`snow.of` over the three sets § 14et was read on; prints `id share`.

  rejects  - the owner's 160 latest `manual_review` retirements
  random   - 20,000 live rows, TABLESAMPLE SYSTEM (0.5)
  hot      - every live row with edge_density > 0.75 and noise > 20

    .venv/bin/python probes/snow.py hot > hot.txt
    awk '$2 >= 0.6' hot.txt | wc -l

The figures in § 14et were taken with an unsampled per-tile version of the same
rule (every opaque tile, not MAX_TILES of them); the shipped function agrees
with it on 19,346 of 19,349 images, and the three it does not are within 0.006
of the cut.
"""
import sys
from multiprocessing import Pool

from pad import db, snow

SETS = {
    "rejects": "SELECT id, COALESCE(clean_path, path) FROM images"
               " WHERE reason = 'manual_review' ORDER BY retired_at DESC LIMIT 160",
    "random": "SELECT id, COALESCE(clean_path, path) FROM images TABLESAMPLE SYSTEM (0.5)"
              " WHERE state = 'live' LIMIT 20000",
    "hot": "SELECT i.id, COALESCE(clean_path, path) FROM images i"
           " JOIN image_stats s ON s.image_id = i.id WHERE state = 'live'"
           " AND s.edge_density > 0.75 AND s.noise > 20",
}

if __name__ == "__main__":
    rows = [tuple(r) for r in db.connect().execute(SETS[sys.argv[1]]).fetchall()]
    with Pool(12) as p:
        for id_, s in p.imap(snow._job, rows, chunksize=16):
            print(id_, "NA" if s is None else f"{s:.3f}")
