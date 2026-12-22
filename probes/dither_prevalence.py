"""How much more often do the images the owner rates highly dither?

Shares of gated live rows over two `dither` cuts from § 14at (0.0178:
precision 0.654, 0.0562: 0.761) and over `aa` >= 0.05, by human `pref` score
(NOT_BULK) and by `pref_pred` band on a 2% table sample.
docs/generation/dithering.md quotes both tables.

    .venv/bin/python probes/dither_prevalence.py
"""
import sys

sys.path.insert(0, ".")
from pad import answers, db, pg, util


def ci(k, n):
    lo, hi = util.ci(k, n)
    return f"{k / n:.3f} [{lo:.3f}, {hi:.3f}]"


def main():
    c = db.connect()
    print("human pref: dither>=0.0178, dither>=0.0562, aa>=0.05")
    for s, n, a, b, aa in c.execute(f"""
        SELECT f.value, count(*), sum((st.dither >= 0.0178)::int),
               sum((st.dither >= 0.0562)::int), sum((st.aa >= 0.05)::int)
        FROM image_facts f JOIN images i ON i.id = f.image_id
        JOIN image_stats st ON st.image_id = i.id
        WHERE f.attr = 'pref' AND f.source = 'human' AND f.value IN ('2','3','4','5')
          AND f.{answers.NOT_BULK} AND i.state = 'live' AND {pg.gate_sql()}
          AND st.dither >= 0
        GROUP BY f.value ORDER BY f.value""").fetchall():
        print(f"  {s}: n={n}  {ci(a, n)}  {ci(b, n)}"
              f"  aa {ci(aa, n)}")
    print("pref_pred band (<2.5, 2.5-3, 3-3.5, 3.5-4, 4-4.5, >=4.5), 2% sample")
    for b, n, a, d in c.execute(f"""
        SELECT width_bucket(f.conf, array[2.5, 3.0, 3.5, 4.0, 4.5]), count(*),
               sum((st.dither >= 0.0178)::int), sum((st.dither >= 0.0562)::int)
        FROM (SELECT * FROM images TABLESAMPLE SYSTEM (2)) i
        JOIN image_facts f ON f.image_id = i.id AND f.attr = 'pref_pred'
        JOIN image_stats st ON st.image_id = i.id
        WHERE i.state = 'live' AND {pg.gate_sql()} AND st.dither >= 0
        GROUP BY 1 ORDER BY 1""").fetchall():
        print(f"  band {b}: n={n}  {ci(a, n)}  {ci(d, n)}")


if __name__ == "__main__":
    main()
