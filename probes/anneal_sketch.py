"""Runs the loader sketch in docs/generation/data-selection.md as written
(TODO entry 133): the rows of a `sprite-anneal` candidate set, read in id
windows, then their facets in one statement.

The window is the point. As one statement with `ORDER BY i.id LIMIT n` the
planner estimates 5 matching rows, so it scans all of `images` in parallel and
top-N sorts: 5.4s and 3.6M buffers for the first 2,048 rows. Bounded on both
sides it is a range walk of `images_pkey`. And the facets are one call for the
whole set because `image_facets` pivots every `attrs` fact whatever the id
list is: ~2.7s a call, 193s when it was asked per window.

Run: env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/anneal_sketch.py
"""
import time

from pad import db, dupes, pg

STEP = 250_000
# entry 50's candidate, not a certified cut
CUT = 0.05

ROWS = f"""
SELECT i.id, i.clean_path AS file, c.text AS caption,
       i.native_w, i.native_h, i.pixel_scale, i.n_colors,
       a.author, a.kind AS author_kind,
       ARRAY(SELECT m.group_id FROM membership m WHERE m.image_id = i.id) AS groups
FROM images i
LEFT JOIN captions c ON c.image_id = i.id AND c.model = 'merged'
LEFT JOIN image_author a ON a.image_id = i.id
WHERE i.id > ? AND i.id <= ? AND {pg.LIVE} AND {pg.gate_sql()}
  AND i.clean_path IS NOT NULL AND i.sheet = 0
  AND i.native_w <= 128 AND i.native_h <= 128
  AND i.reject_p <= ?
  AND NOT {dupes.last()}
ORDER BY i.id"""

FACETS = ("SELECT image_id, family, family_kind, style, perspective"
          " FROM image_facets WHERE image_id = ANY(?)")


def main():
    con = db.connect()
    top = con.execute("SELECT max(id) FROM images").fetchone()[0]
    rows, worst, seq, t = [], 0.0, 0, time.time()
    for k, lo in enumerate(range(0, top, STEP)):
        p = (lo, lo + STEP, CUT)
        if k % 10 == 0:
            plan = "\n".join(r[0] for r in con.execute("EXPLAIN " + ROWS, p))
            seq += "Seq Scan on images" in plan
            print(f"  id {lo:>10,}  {len(rows):>8,} rows  {time.time() - t:5.1f}s", flush=True)
        t0 = time.time()
        rows += con.execute(ROWS, p).fetchall()
        worst = max(worst, time.time() - t0)
    rows_s = time.time() - t
    t = time.time()
    facets = con.execute(FACETS, ([r["id"] for r in rows],)).fetchall()
    assert len(facets) == len(rows)
    n = len(rows)
    print(f"rows {n:,} in {rows_s:.1f}s over {k + 1} windows, worst {worst:.2f}s;"
          f" plans with a seq scan of images: {seq} of {k // 10 + 1} read")
    print(f"facets one call {time.time() - t:.1f}s")
    for name, m in (("merged caption", sum(r["caption"] is not None for r in rows)),
                    ("author", sum(r["author"] is not None for r in rows)),
                    ("style", sum(r["style"] is not None for r in facets)),
                    ("perspective", sum(r["perspective"] is not None for r in facets)),
                    ("variant/copy family", sum(r["family"] is not None for r in facets))):
        print(f"  {name:<20} {m:>8,}  {m / n:.3f}")


if __name__ == "__main__":
    main()
