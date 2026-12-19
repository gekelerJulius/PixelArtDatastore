"""Distribution of palette size across the corpus.

Two colours-per-image axes exist, measured at two stages (read-only; this
script never writes a row):

- `n_colors`    : distinct RGBA colours at *ingest* (pre-clean), i.e. what a
  naive `len(np.unique)` gives on the file as decoded (`features.extract`).
- `true_colors` : distinct colours after `pad clean` rebuilt the native grid and,
  for lossy files, merged the colour cloud back to the original palette
  (`recover_palette` + `refine` + `quantize`). This is the size the pipeline
  treats as the image's *true* palette.

What this reports, so the two are comparable side by side:

1. Coverage - total live rows, how many have been through clean (true_colors
   set), and the was_lossy breakdown (TRUE = lossy, FALSE = known lossless,
   NULL = unknown).
2. Head statistics for both axes: mean, min, max, median, percentiles
   p1/p5/p10/p25/p50/p75/p90/p95/p99/p99.9.
3. Band distribution using the `facets.COLOURS` cuts (1-bit / 4-colour /
   16-colour / 64-colour / 256-colour / unrestricted) for both axes.
4. Fine buckets (exact 1..16, then binned) because the corpus is modal at small
   palettes and percentiles flatten that mode.
5. The *effect* of clean: for lossy files, raw count vs recovered count (the
   point of the stage) and the compression ratio. For lossless files, the
   invariant that clean (downscale only, no palette rebuild) must keep the
   colour count unchanged.
6. Length of the stored `palette` / `true_palette` JSON arrays - capped at
   `features.PALETTE_SAMPLE`=16 - separating "distinct colours" from "how many
   are stored for display".

Usage:
    python -m probes.palette_dist                    # live images
    python -m probes.palette_dist --state rejected   # other state
    PAD_PG=... python -m probes.palette_dist         # override the store
"""
from __future__ import annotations

import argparse

from pad import facets, pg
from pad.db import connect

# Same cuts as the facet pipeline, in ascending order. Each is (lower, label);
# the band is [prev_lower, lower) and the last (lower, inf).
BAND_CUTS = facets.COLOURS  # (3,"1-bit") ... (10**9,"unrestricted")
BAND_LABEL_ORDER = [lbl for _, lbl in facets.COLOURS]

# (percentile, display label). Column name is the label with "." -> "p" so it
# is a valid identifier.
PERCS = (
    (0.01, "p1"), (0.05, "p5"), (0.10, "p10"), (0.25, "p25"), (0.50, "p50"),
    (0.75, "p75"), (0.90, "p90"), (0.95, "p95"), (0.99, "p99"), (0.999, "p99.9"),
)


def _pcol(label: str) -> str:
    return label.replace(".", "p")


def band_sql(col: str) -> str:
    """One CASE expression giving the facet band label for `col`."""
    out = "CASE "
    for i, (_, lbl) in enumerate(BAND_CUTS):
        low = BAND_CUTS[i][0]
        if i < len(BAND_CUTS) - 1:
            out += f"WHEN {col} >= {low} AND {col} < {BAND_CUTS[i + 1][0]} THEN '{lbl}' "
        else:
            out += f"ELSE '{lbl}'"
    return out + " END"


def head_sql(col: str, where: str) -> str:
    pct = ", ".join(
        f"percentile_cont({p:.4f}) within group (order by {col}) AS {_pcol(name)}"
        for p, name in PERCS
    )
    return (
        f"SELECT '{col}' a, count(*) n, "
        f"avg({col})::float8 mean, min({col}) mn, max({col}) mx, {pct} "
        f"FROM images WHERE {where}"
    )


def bucket_sql(col: str, where: str) -> str:
    exact = ", ".join(
        f"count(*) FILTER (WHERE {col} = {v}) AS c{v}" for v in range(1, 17)
    )
    binned = ", ".join(
        f"count(*) FILTER (WHERE {col} >= {lo} AND {col} < {hi}) AS b{lo}"
        for lo, hi in ((17, 32), (32, 64), (64, 128), (128, 256),
                       (256, 512), (512, 1024), (1024, 4096), (4096, 10**9))
    )
    return f"SELECT {exact}, {binned} FROM images WHERE {where}"


def _print_percentiles(row) -> None:
    print("  " + "  ".join(
        f"{name:6s}={row[_pcol(name)]:.0f}" for _, name in PERCS))


def run(db, where: str = pg.LIVE) -> None:
    print(f"== corpus (WHERE {where}) ==")

    # coverage (respect the requested state for every count)
    rows = db.execute(
        f"SELECT 'total', count(*) FROM images WHERE {where} UNION ALL "
        f"SELECT 'with_true_colors', count(*) FROM images WHERE {where} "
        f"AND true_colors IS NOT NULL UNION ALL "
        f"SELECT 'was_lossy=TRUE', count(*) FROM images WHERE {where} AND was_lossy = TRUE UNION ALL "
        f"SELECT 'was_lossy=FALSE', count(*) FROM images WHERE {where} AND was_lossy = FALSE UNION ALL "
        f"SELECT 'was_lossy=NULL', count(*) FROM images WHERE {where} AND was_lossy IS NULL"
    ).fetchall()
    print("  " + "\n  ".join(f"{r[0]:28s} {r[1]:,}" for r in rows))

    print("\n== n_colors (raw / pre-clean) ==")
    r = db.execute(head_sql("n_colors", where)).fetchone()
    print(f"  n={r['n']:,}  mean={r['mean']:.2f}  median={r['p50']:.0f} "
          f"min={r['mn']}  max={r['mx']}")
    _print_percentiles(r)

    print("\n== true_colors (after clean) ==")
    wh_true = where + ("" if "true_colors IS NOT NULL" in where
                       else " AND true_colors IS NOT NULL")
    r = db.execute(head_sql("true_colors", wh_true)).fetchone()
    if r and r["n"]:
        print(f"  n={r['n']:,}  mean={r['mean']:.2f}  median={r['p50']:.0f} "
              f"min={r['mn']}  max={r['mx']}")
        _print_percentiles(r)
    else:
        print("  no rows through clean")

    # band distributions
    for col, wh in (("n_colors", where),
                    ("true_colors", where + " AND true_colors IS NOT NULL")):
        total = db.execute(f"SELECT count(*) FROM images WHERE {wh}").fetchone()[0]
        if not total:
            print(f"\n== {col} by facet band == no rows")
            continue
        print(f"\n== {col} by facet band (n={total:,}) ==")
        q = f"SELECT {band_sql(col)} band, count(*) n FROM images WHERE {wh} GROUP BY 1"
        rows = db.execute(q).fetchall()
        for band, n in sorted(rows, key=lambda t: BAND_LABEL_ORDER.index(t[0])):
            print(f"  {band:14s} {n:>12,}   ({n / total:5.2%})")

    # fine buckets
    for col, wh in (("n_colors", where),
                    ("true_colors", where + " AND true_colors IS NOT NULL")):
        print(f"\n== {col} fine buckets ==")
        row = db.execute(bucket_sql(col, wh)).fetchone()
        if row is None:
            print("  no rows")
            continue
        exact = [f"{v}:{row[f'c{v}']:>9,}" for v in range(1, 17)]
        binned = [f"{k[1:]}:{row[k]:>10,}"
                  for k in sorted((k for k in row.keys() if k.startswith("b")))]
        print("  exact:   " + "  ".join(exact))
        print("  binned:  " + "  ".join(binned))

    # effect of clean on lossy files
    print("\n== clean effect on LOSSY files (was_lossy = TRUE) ==")
    q = ("SELECT count(*) n, "
         "avg(n_colors) rn, avg(true_colors) rt, "
         "percentile_cont(0.50) within group (order by n_colors) med_n, "
         "percentile_cont(0.50) within group (order by true_colors) med_t, "
         "avg(true_colors / NULLIF(n_colors, 0.0)) ratio, "
         "percentile_cont(0.50) within group (order by "
         "true_colors::float8 / n_colors) r50, "
         "count(*) FILTER (WHERE true_colors < n_colors) fewer, "
         "count(*) FILTER (WHERE true_colors = n_colors) same, "
         "count(*) FILTER (WHERE true_colors > n_colors) more "
         "FROM images WHERE state='live' AND was_lossy = TRUE "
         "AND n_colors > 0 AND true_colors IS NOT NULL")
    r = db.execute(q).fetchone()
    if r and r["n"]:
        print(f"  rows                    {r['n']:,}")
        print(f"  raw   p50={r['med_n']:>9.0f}  mean={r['rn']:>9.1f}")
        print(f"  true  p50={r['med_t']:>9.0f}  mean={r['rt']:>9.1f}")
        print(f"  recovered/raw           p50={r['r50']:.3f}  mean={r['ratio']:.3f}")
        print(f"  fewer/same/more         {r['fewer']:,} / {r['same']:,} / {r['more']:,}")

    # lossless invariant: clean on a lossless file is a downscale only (no
    # palette rebuild), so the distinct colour count must be unchanged.
    print("\n== lossless files (downscale only; count must be unchanged) ==")
    r = db.execute(
        "SELECT count(*) n, "
        "percentile_cont(0.50) within group (order by n_colors) med_n, "
        "avg(n_colors) rn, "
        "count(*) FILTER (WHERE true_colors IS NULL) never, "
        "count(*) FILTER (WHERE true_colors IS NOT NULL AND true_colors = n_colors) same, "
        "count(*) FILTER (WHERE true_colors IS NOT NULL AND true_colors < n_colors) less, "
        "count(*) FILTER (WHERE true_colors IS NOT NULL AND true_colors > n_colors) more "
        "FROM images WHERE state='live' AND was_lossy = FALSE"
    ).fetchone()
    if r and r["n"]:
        print(f"  rows                              {r['n']:,}")
        print(f"  p50 n_colors={r['med_n']:.0f}  mean={r['rn']:.1f}")
        print(f"  after clean: same/less/more      "
              f"{(r['same'] or 0):,} / {(r['less'] or 0):,} / {(r['more'] or 0):,}")
        print(f"  never through clean               {r['never'] or 0:,}")

    # stored JSON palette array lengths (capped at 16)
    print("\n== stored palette JSON array length (capped at 16) ==")
    r = db.execute(
        "SELECT jsonb_array_length(s.palette) l, count(*) n "
        "FROM images i JOIN image_side s ON s.image_id = i.id "
        "WHERE i.state='live' AND s.palette IS NOT NULL GROUP BY 1 ORDER BY 1"
    ).fetchall()
    print("  raw palette:")
    for l, n in r:
        print(f"    len={l:2d}  {n:>12,}")
    r = db.execute(
        "SELECT jsonb_array_length(s.true_palette) l, count(*) n "
        "FROM images i JOIN image_side s ON s.image_id = i.id "
        "WHERE i.state='live' AND s.true_palette IS NOT NULL GROUP BY 1 ORDER BY 1"
    ).fetchall()
    print("  true_palette:")
    for l, n in r:
        print(f"    len={l:2d}  {n:>12,}")

    print("\n=== done (read-only; no writes) ===")


def main() -> None:
    ap = argparse.ArgumentParser(prog="palette_dist")
    ap.add_argument("--state", default="live",
                    choices=["live", "rejected", "unusable"],
                    help="which images' state to count (default: live)")
    args = ap.parse_args()
    db = connect()
    where = f"state = '{args.state}'" if args.state != "live" else "state='live'"
    run(db, where=where)


if __name__ == "__main__":
    main()
