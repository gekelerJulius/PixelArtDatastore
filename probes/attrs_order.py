"""Is `reject_p` worth a third sort key behind `-scene_p` (TODO entry 132)?

Three counts over the gated pending sets, no card:

1. ties: a key after `-scene_p` only orders rows whose `scene_p` is equal.
2. the bucketed variant that would mean something - scene rows (>= 0.5)
   first, then `reject_p` ascending: how far into each order the pending
   train-tier rows (`reject_p <= CUT`) are 90% covered.
3. the entry's own yardstick: the share of train-tier rows that already
   carry a caption, by model.

Run: env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/attrs_order.py
"""
import time

from pad import db, pg, pipeline

# entry 50's candidate, not a certified cut
CUT = 0.05

TIES = """
SELECT count(*) AS n, count(scene_p) AS scored, count(DISTINCT scene_p) AS vals,
       count(*) FILTER (WHERE scene_p >= 0.5) AS scene,
       count(*) FILTER (WHERE reject_p <= {cut}) AS train
FROM images i WHERE {pend}"""

# rank in today's order and in the bucketed one, read at the train-tier rows
COVER = """
WITH p AS (
  SELECT reject_p, scene_p,
         row_number() OVER (ORDER BY -scene_p, id) AS by_scene,
         row_number() OVER (ORDER BY reject_p NULLS LAST, id) AS by_reject
  FROM images i WHERE {pend} AND scene_p >= 0.5)
SELECT count(*) AS n, count(*) FILTER (WHERE reject_p <= {cut}) AS train,
       percentile_disc(0.9) WITHIN GROUP (ORDER BY by_scene)
         FILTER (WHERE reject_p <= {cut}) AS scene90,
       percentile_disc(0.9) WITHIN GROUP (ORDER BY by_reject)
         FILTER (WHERE reject_p <= {cut}) AS reject90,
       corr(scene_p, reject_p) AS r
FROM p"""

HAS = "EXISTS (SELECT 1 FROM captions c WHERE c.image_id = i.id AND c.model = '{}')"
TIER = f"""
SELECT count(*) AS n,
       count(*) FILTER (WHERE scene_p >= 0.5) AS scene,
       count(*) FILTER (WHERE {HAS.format('merged')}) AS merged,
       count(*) FILTER (WHERE {HAS.format('qwen3-vl')}) AS qwen,
       count(*) FILTER (WHERE scene_p >= 0.5 AND {HAS.format('merged')}) AS scene_merged,
       count(*) FILTER (WHERE scene_p >= 0.5 AND {HAS.format('qwen3-vl')}) AS scene_qwen
FROM images i WHERE {pg.LIVE} AND {pipeline.GATE} AND i.reject_p <= {CUT}"""


def main():
    conn = db.connect()
    for stage in ("attrs", "caption-qwen3-vl"):
        pend = pg.pending(stage) + " AND " + pipeline.GATE
        for name, sql in (("ties", TIES), ("cover", COVER)):
            t = time.time()
            r = conn.execute(sql.format(pend=pend, cut=CUT)).fetchone()
            print(stage, name, dict(r), f"{time.time() - t:.1f}s", flush=True)
    t = time.time()
    print("train tier", dict(conn.execute(TIER).fetchone()), f"{time.time() - t:.1f}s")


if __name__ == "__main__":
    main()
