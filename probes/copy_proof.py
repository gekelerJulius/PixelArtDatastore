"""What proves a copy, asked of the live store (§ 14cj).

`dupes.dedupe` used to take equal `pix_sha` as proof. That hash is over the
file `clean` wrote, so it proves the cleaned pixels equal, not the scraped
files. For every image equal `pix_sha` alone calls a copy (no lower id with
its sha256), this decodes both original files and compares RGBA arrays.
Also counts the live byte copies of `manual_review` rejects, which a person's
reject now takes with it (`ingest.retire_copies`).

    env PYTHONPATH=. .venv/bin/python -u probes/copy_proof.py
"""
from collections import Counter

import numpy as np
from PIL import Image

from pad import db
from pad.util import tmap

d = db.connect()
n, sha = d.execute(
    "SELECT count(*), sum(bs IS NOT NULL) FROM (SELECT"
    " (SELECT min(k.id) FROM images k WHERE k.sha256 = i.sha256 AND k.id < i.id) bs,"
    " (SELECT min(k.id) FROM images k WHERE i.pix_sha <> '' AND k.pix_sha = i.pix_sha"
    "   AND k.id < i.id) bp FROM images i) WHERE bs IS NOT NULL OR bp IS NOT NULL").fetchone()
print(f"copies by the old rule {n:,}: equal sha256 {sha:,}, equal pix_sha only {n - sha:,}",
      flush=True)

rows = d.execute(
    "SELECT i.path, k.path FROM images i JOIN images k ON k.id ="
    " (SELECT min(k2.id) FROM images k2 WHERE i.pix_sha <> '' AND k2.pix_sha = i.pix_sha"
    "  AND k2.id < i.id)"
    " WHERE NOT EXISTS (SELECT 1 FROM images s WHERE s.sha256 = i.sha256 AND s.id < i.id)"
).fetchall()


def px(p):
    try:
        with Image.open(p) as im:
            return np.asarray(im.convert("RGBA"))
    except Exception:
        return None


def one(r):
    a, b = px(r[0]), px(r[1])
    if a is None or b is None:
        return "unreadable"
    if a.shape != b.shape:
        return "originals differ in size"
    return "originals equal" if np.array_equal(a, b) else "originals differ in pixels"


print(dict(Counter(tmap(one, rows, workers=8))), flush=True)
print("manual_review rejects {:,}, live byte copies of them {:,}".format(*d.execute(
    "SELECT (SELECT count(*) FROM rejects WHERE reason = 'manual_review'),"
    " (SELECT count(*) FROM images WHERE sha256 IN"
    "   (SELECT sha256 FROM rejects WHERE reason = 'manual_review'))").fetchone()))
# a candidate retired without an answer can never be answered, so the top-k
# precision of `notpix.reject_precision` has that many fewer cards to reach k
print("reject-like top 100: retired unanswered {}, answered {}".format(*d.execute(
    "SELECT sum(i.id IS NULL AND v.ok IS NULL), sum(v.ok IS NOT NULL) FROM"
    " (SELECT image_id FROM image_probes WHERE attr = 'reject_like'"
    "  ORDER BY conf DESC LIMIT 100) p"
    " LEFT JOIN images i ON i.id = p.image_id"
    " LEFT JOIN verdicts v ON v.image_id = p.image_id AND v.model = 'reject_like'").fetchone()))
