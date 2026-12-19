"""Entry 58's kill-gate: is any published palette a real population here?

Read-only. Nothing here writes a row, a schema, or a file.

The question is the owner's prior: palettes in this corpus are individual, so
the published lists (PICO-8, DB16/32, Endesga, AAP-64, ...) account for almost
nothing. The entry closes under ~2%.

**The colour set.** `true_palette` when it is complete - `true_colors <= 32`,
so the stored array is the whole cleaned palette - and `palette` otherwise.
`true_palette` is `np.unique`'s sorted output truncated at 32, so on a
4,852-colour row its 32 entries are the 32 *darkest* colours in the file, not
the colours the artwork is made of; `palette` is the top 16 by pixel count,
which is what a palette-restricted image is built from.

**The metric** is `pad/palette.py`'s: the same `pack` / `colours` / `counts` the
wired pass uses, so the probe measures the shipped code, not a copy of it.
Euclidean distance over the three 0-255 RGB channels, the same metric
`clean.recover_palette` merges a JPEG colour cloud in. That matters because
the tolerance then has a fitted scale already in this repo:
`clean.merge_distance` reads the JPEG quantization table and lands at ~10 for
quality 95 and ~30 for quality 50, clipped to [6, 48]. The headline is T = 12
(a quality-95 JPEG, the common case for scraped pixel art); 6, 24 and 48 are
printed beside it so the number's sensitivity to the tolerance is visible
rather than asserted. Lab is not used: the fitted scale is in RGB, the palette
entries are tens of units apart, and a conversion per colour buys nothing.

**Alpha.** A colour with alpha 0 is not a palette colour and is dropped. A
colour with 0 < alpha < 255 is an anti-aliased edge, not a palette entry: it
goes in the denominator and never matches. `clean` quantizes alpha to binary
on the lossy path, so a partial alpha is exactly the damage the tolerance
exists for.

**The match.** A row matches a palette when >= 90% of its colours are inside
it: `matched >= ceil(0.9 * n)`. Every quoted share carries `util.ci`.

Usage:
    python -m probes.palette_match                 # 5,000 uniform gated rows
    python -m probes.palette_match --rows 20000    # a bigger sample
    PAD_PG=... python -m probes.palette_match      # override the store
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np

from pad import palette, pg
from pad.db import connect
from pad.util import ci

# Headline tolerance — the shipped `palette.TOL` — and the sweep printed beside
# it. 6 is clean's MIN_MERGE (a quality-95+ JPEG), 48 its MAX_MERGE (a heavily
# compressed one); the sweep is what shows the headline is not a free choice.
TOLS = (6.0, palette.TOL, 24.0, 48.0)
HEAD = palette.TOL
THRESH = palette.THRESH

# 8.5M gated live rows / 5,000 = 1,703. A prime modulus, so the sample is one
# residue class of `id` and not a run of consecutive ids: the store is loaded
# in source order, so a contiguous block is one artist's upload.
MOD = 1703
RESIDUE = 7

# The corpus the extrapolation is quoted against (entry 58).
CORPUS = 7_900_000

# Colour-count bands, so a 2-colour image that trivially fits any palette
# containing black is visible as its own band, not folded into the headline.
BANDS = ((1, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 10**9))


def sample(db, rows: int, mod: int) -> list:
    """`rows` uniform gated rows, as one residue class of `id` mod `mod`.

    A modulo predicate cannot use an index, so this is a parallel scan of the
    core - 1.8s measured over 8.5M rows, against `ORDER BY random()`'s full
    sort of the same rows.
    """
    return db.execute(
        "SELECT i.id, i.true_colors, i.n_colors, i.was_lossy, "
        "       s.true_palette, s.palette "
        "FROM images i JOIN image_side s ON s.image_id = i.id "
        f"WHERE i.state = 'live' AND {pg.gate_sql()} "
        f"AND i.id % {mod} = {RESIDUE}"
        # A sample is a sample: --rows cuts it without moving the modulus.
        " LIMIT ?", (rows,),
    ).fetchall()


def coverage(pal: np.ndarray, lab: np.ndarray, npal: int) -> np.ndarray:
    """Share of the colour cube each palette covers at each tolerance.

    A 64-colour palette is a coarse grid over RGB, so past some tolerance it
    contains every colour and a high match rate is the grid, not a population.
    This is the number that says which tolerances can carry a claim. Seeded,
    so every run measures against the same 20,000 colours.
    """
    rng = np.random.default_rng(7)
    pts = rng.integers(0, 256, (20_000, 3)).astype(np.float32)
    out = np.zeros((len(TOLS), npal))
    for k, tol in enumerate(TOLS):
        inside = ((pts[:, None, :] - pal[None, :, :]) ** 2).sum(-1) <= tol * tol
        for p in range(npal):
            out[k, p] = (inside & (lab == p)).any(1).mean()
    return out

def run(db, rows: int, mod: int) -> None:
    t = time.time()
    rs = sample(db, rows, mod)
    t_fetch = time.time() - t
    n = len(rs)
    print(f"== {n} uniform gated rows (state = 'live' AND {pg.gate_sql()}, "
          f"id % {mod} = {RESIDUE}), fetched in {t_fetch:.1f}s ==")

    pal, lab, names = palette.pack()
    print(f"{len(names)} published palettes, {len(pal)} colours in total")
    cov = coverage(pal, lab, len(names))

    # One pass: per row the colour set, then per-palette counts at every
    # tolerance. Kept as (tols, rows, palettes) so the bands and the headline
    # read off the same array.
    ncol = np.zeros(n, np.int32)
    hits = np.zeros((len(TOLS), n, len(names)), np.int32)
    t = time.time()
    for i, row in enumerate(rs):
        cols, soft = palette.colours(
            palette.pick(row["true_colors"], row["true_palette"], row["palette"]))
        m = len(cols) + soft
        ncol[i] = m
        if len(cols) == 0:
            continue
        need = math.ceil(THRESH * m)
        for k, tol in enumerate(TOLS):
            c = palette.counts(cols, pal, lab, tol * tol)
            hits[k, i] = np.where(c >= need, 1, 0)
        if (i + 1) % 2000 == 0:
            print(f"  ... {i + 1} rows")
    t_pass = time.time() - t
    rate = n / t_pass

    any_hit = hits.sum(2) >= 1                      # (tols, rows): inside >=1 palette
    usable = ncol > 0                               # rows with colours to match

    print(f"numpy pass: {n} rows in {t_pass:.2f}s = {rate:,.0f} rows/s "
          f"({CORPUS / rate / 3600:.1f} h over {CORPUS:,} live images)")

    for k, tol in enumerate(TOLS):
        print(f"\n== tolerance {tol:g} (RGB Euclidean, 0-255) =="
              + ("  <- headline" if tol == HEAD else ""))
        u = usable & any_hit[k]
        k_u, nu = int(u.sum()), int(usable.sum())
        lo, hi = ci(k_u, nu)
        print(f"  overall: {k_u:,} of {nu:,} rows ({k_u / nu:.2%}) have >= 90% "
              f"of their colours inside one published palette, 95% CI "
              f"[{lo:.4f}, {hi:.4f}]")
        # Rows with no usable colours are reported, not absorbed by the share.
        print(f"  ({n - nu:,} rows had no usable colours)")
        print("  per palette: rows matched, and the share of the colour cube "
              "that palette covers at this tolerance (the ceiling a match rate "
              "means nothing above)")
        for j, name in enumerate(names):
            kj = int((hits[k, :, j] == 1).sum())
            lo, hi = ci(kj, nu)
            print(f"    {name:14s} {kj:>6,}  {kj / nu:.3%}  CI [{lo:.4f}, {hi:.4f}]"
                  f"  covers {cov[k, j]:.1%}")
        if tol != HEAD:
            continue
        # Colour-count bands: a 2-colour image needs 2 of 2, so it matches any
        # palette containing its colours; the band keeps that visible.
        print("  by colour count:")
        for lo_n, hi_n in BANDS:
            band = usable & (ncol >= lo_n) & (ncol <= hi_n)
            nb = int(band.sum())
            if nb == 0:
                continue
            kb = int((band & any_hit[k]).sum())
            lo, hi = ci(kb, nb)
            print(f"    {lo_n}-{hi_n if hi_n < 10**9 else 'more'} colours: "
                  f"{kb:,} of {nb:,} ({kb / nb:.2%}) CI [{lo:.4f}, {hi:.4f}]")

    k_u, nu = int((usable & any_hit[TOLS.index(HEAD)]).sum()), int(usable.sum())
    lo, hi = ci(k_u, nu)
    print(f"\n== gate: {k_u / nu:.2%} [{lo:.4f}, {hi:.4f}] vs the entry's ~2% cut ==")
    print("=== done (read-only; no writes) ===")


def main() -> None:
    ap = argparse.ArgumentParser(prog="palette_match")
    ap.add_argument("--rows", type=int, default=5000, help="sample size")
    ap.add_argument("--mod", type=int, default=MOD,
                    help="sample modulus; 8.5M gated rows / 5,000 = 1,703")
    args = ap.parse_args()
    run(connect(), args.rows, args.mod)


if __name__ == "__main__":
    main()
