"""Entry 16 part 2 (§ 14gy): the live suspects, by origin, by the star a
/pairs group card shows, and what each rung of `dupes.CUTS` would hold.
Read-only; ~30s with the pipeline up.

    .venv/bin/python probes/suspect_cut.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pad import db as padb, dupes


def held(cut):
    return (" FROM dupe_edges e JOIN images a ON a.id = e.a_id JOIN images b ON b.id = e.b_id"
            " WHERE a.state = 'live' AND b.state = 'live'"
            f" AND (e.cos IS NULL OR e.cos >= {cut})"
            " AND NOT EXISTS (SELECT 1 FROM pair_verdicts v"
            "   WHERE v.a_id = least(e.a_id, e.b_id) AND v.b_id = greatest(e.a_id, e.b_id)"
            "     AND v.kind IN ('frame', 'different'))")


def main():
    d = padb.connect()
    S = held(dupes.VETO)
    e, sus, null, seeds = d.execute(
        f"SELECT count(*), count(DISTINCT e.a_id), count(*) FILTER (WHERE e.cos IS NULL),"
        f" count(DISTINCT e.b_id) {S}").fetchone()
    print(f"at {dupes.VETO}: {e:,} edges, {sus:,} suspects, {null:,} edges with no cos,"
          f" {seeds:,} seeds")
    for o, n in d.execute(f"SELECT e.origin, count(*) {S} GROUP BY 1 ORDER BY 2 DESC"):
        print(f"  {o:10s} {n:,}")
    print("star size (suspects per seed): seeds, suspects")
    edges = (1, 2, 3, 5, 10, 25, 100, 1000)
    for b, n, s in d.execute(
            f"SELECT width_bucket(n, ARRAY{list(edges[1:])}), count(*), sum(n)"
            f" FROM (SELECT e.b_id, count(DISTINCT e.a_id) n {S} GROUP BY 1) s"
            " GROUP BY 1 ORDER BY 1"):
        print(f"  {edges[b]:>4}+  {n:,}  {int(s):,}")
    print("suspects a cut would hold")
    for c in dupes.CUTS:
        print(f"  {c}  {d.execute(f'SELECT count(DISTINCT e.a_id) {held(c)}').fetchone()[0]:,}")


if __name__ == "__main__":
    main()
