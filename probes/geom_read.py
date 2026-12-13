#!/usr/bin/env python
"""What the geometry columns and the `edge` fact say once every live row has
them (entry 57, docs/measured/bookkeeping.md § 14is).

Counts, not a sample: `pad geom` and `pad geom --edges` have run, so every
figure is over the live gated rows. `scene_p` and `bg:subject` are the two
stored answers the columns can be read against without a person.

    env PYTHONPATH=. .venv/bin/python probes/geom_read.py
"""
from pad import geom, pg
from pad.db import connect
from pad.util import ci

FROM = (" FROM image_stats s JOIN images ON images.id = s.image_id"
        f" LEFT JOIN image_facts e ON e.image_id = images.id AND e.attr || '' = '{geom.EDGE}'"
        f" AND e.source = '{geom.SRC}'"
        f" WHERE images.state = 'live' AND {pg.gate_sql()}")


def share(label, k, n):
    lo, hi = ci(k, n)
    print(f"  {label:<34} {k:>9,} / {n:>9,} = {k / n:.4f} [{lo:.4f}, {hi:.4f}]")


def main():
    db = connect()
    n, null, s0, opaque, unit, flat, wraps, asked = db.execute(
        "SELECT count(*), count(*) FILTER (WHERE s.seam IS NULL),"
        " count(*) FILTER (WHERE s.seam = 0), count(*) FILTER (WHERE s.fill >= 1),"
        " count(*) FILTER (WHERE s.tile_unit IS NOT NULL),"
        " count(*) FILTER (WHERE e.value = 'flat'), count(*) FILTER (WHERE e.value = 'wraps'),"
        " count(*) FILTER (WHERE s.seam = 0 AND s.fill >= 1)" + FROM).fetchone()
    print(f"gated live rows {n:,}; seam NULL {null:,}")
    share("seam = 0", s0, n)
    share("opaque (fill = 1)", opaque, n)
    share("tile_unit not NULL", unit, n)
    share("opaque seam = 0, of opaque", asked, opaque)
    share("edge flat, of asked", flat, asked)
    share("edge wraps, of asked", wraps, asked)
    share("edge flat, of all", flat, n)

    print("mean scene_p of opaque rows, by border:")
    for r in db.execute(
            "SELECT CASE WHEN e.value IS NOT NULL THEN e.value WHEN s.seam < 0.05 THEN 'seam (0, 0.05)'"
            " ELSE 'seam >= 0.05' END k, count(*), avg(scene_p),"
            " count(*) FILTER (WHERE scene_p >= 0.5)" + FROM +
            " AND s.fill >= 1 AND scene_p IS NOT NULL GROUP BY 1 ORDER BY 3").fetchall():
        lo, hi = ci(r[3], r[1])
        print(f"  {r[0]:<16} n {r[1]:>9,}  mean {r[2]:.3f}  scene_p >= 0.5: {r[3] / r[1]:.3f} [{lo:.3f}, {hi:.3f}]")

    r = db.execute(
        "SELECT count(*), corr(s.fill, (f.value::jsonb->>'frac')::float),"
        " avg(abs(s.fill - (f.value::jsonb->>'frac')::float))"
        " FROM image_stats s JOIN images ON images.id = s.image_id"
        " JOIN image_facts f ON f.image_id = images.id AND f.attr = 'bg:subject' AND f.source = 'alpha'"
        f" WHERE images.state = 'live' AND {pg.gate_sql()} AND s.fill IS NOT NULL").fetchone()
    print(f"fill against bg:subject (alpha) frac: n {r[0]:,}  r {r[1]:.4f}  mean |diff| {r[2]:.4f}")

    print("edge by source (asked rows):")
    for r in db.execute("SELECT images.source, count(*), count(*) FILTER (WHERE e.value = 'wraps')" + FROM +
                        " AND e.value IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 8").fetchall():
        print(f"  {r[0]:<22} {r[1]:>9,}  wraps {r[2] / r[1]:.3f}")


if __name__ == "__main__":
    main()
