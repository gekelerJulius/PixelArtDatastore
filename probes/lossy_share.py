"""Entry 117: how much of the live, unjudged suspect set could be a copy that
`variants.relation` cannot prove - a JPEG on either side, or a different
canvas (same aspect: a resample; other aspect: a crop or a pad, not a copy).
A 2% block sample of `dupe_edges`, so the interval is narrower than the truth.
Read-only, ~1 min.

    .venv/bin/python probes/lossy_share.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pad import db as padb, util


def main():
    d = padb.connect()
    n, jpg, canvas, aspect = d.execute(r"""
        SELECT count(*),
          count(*) FILTER (WHERE a.path ~* '\.jpe?g$' OR b.path ~* '\.jpe?g$'),
          count(*) FILTER (WHERE a.width <> b.width OR a.height <> b.height),
          count(*) FILTER (WHERE (a.width <> b.width OR a.height <> b.height)
                             AND a.width * b.height = b.width * a.height)
        FROM (SELECT * FROM dupe_edges TABLESAMPLE SYSTEM (2) REPEATABLE (1)) e
        JOIN images a ON a.id = e.a_id JOIN images b ON b.id = e.b_id
        WHERE a.state = 'live' AND b.state = 'live' AND (e.cos IS NULL OR e.cos >= 0.99)
          AND NOT EXISTS (SELECT 1 FROM pair_verdicts v
            WHERE v.a_id = least(e.a_id, e.b_id) AND v.b_id = greatest(e.a_id, e.b_id))
        """).fetchone()
    print(f"{n:,} sampled edges")
    for name, k in (("a JPEG side", jpg), ("different canvas", canvas),
                    ("  of which same aspect", aspect)):
        lo, hi = util.ci(k, n)
        print(f"  {name:24s} {k:6,}  {k / n:.4f} [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
