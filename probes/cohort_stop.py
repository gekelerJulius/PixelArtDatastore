"""Replay every finished cohort in `answers` under the stop TODO entry 124 proposes.

The rule: a cohort that carries a bar is served until its Clopper-Pearson
bound, read at a Pocock alpha-spending level over a fixed look schedule (one
look every 25 cards), lands on one side of the bar. Stopping on the first
crossing of the 95% interval is the peeking the entry names: a deck read at
four looks at the nominal level has a ~17% chance of a false stop, not 5%, so
each look reads the interval at Pocock's constant level for its number of
looks (0.0182 for four, 0.0158 for five), not 0.05.

The replay costs no cards: every cohort here is already answered. Per cohort
it reports the full-deck verdict, the stopped verdict, whether they agree, and
the cards the stop saves. The entry's yardstick is the saved share over the
finished cohorts' cards: >= 25% wires the stop, under 10% drops the entry.

The replay: the stop reaches the full deck's verdict on 4 of 4 cohorts and
saves 141 of 2236 cards, 6.31% [5.33%, 7.39%] — under the 10% that drops the
entry, so nothing is wired. Only two cohorts have a bar the bound settles:
entry 59's gate cohort clears at the 100th card (4 cards left, 3.8%) and
entry 100's uniform band fails at the 25th (137 left, 84.6%). Entry 76's
band-weighted loss and entry 96's 2% rule straddle their bars at every look,
at the spending level and at the nominal one, so the stop saves nothing on
the two cohorts that hold the most cards.

Four cohorts in `answers` are finished AND exist to put a proportion on one
side of a bar; the rest (obj, objb, objp, objj, pref, prefhi, fg, bg, hand,
medium, mix, the two sdgundam bulk decks, content, pair, style) settle an
AUC, a score distribution, a label tree, or a share with no number attached,
so no bound decides them and the stop has nothing to read. They are listed
with their card counts so the saved share is quoted over both denominators.

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/cohort_stop.py
"""
import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from pad import answers as A, db as dbmod, medium as M, util
LOOK = 25
ALPHA = 0.05
# The two gate deals the entry names, as the store stamps them: entry 59's
# cohort is the 110 `v2:gate` cards dealt 2026-09-15 03:02, entry 76's second
# cohort the 360 `v4:gate` cards dealt 2026-09-25 (40 per EDGES band, `floor`
# set in the card value, which is what tells it from the 11,740 dealt on 09-21).
# The deal is stamped to the microsecond, so the date is the handle.
DEAL59 = "2026-09-15"
DEAL76 = "2026-09-25"
# Entry 100's uniform band: 162 `reask:medium` cards dealt 2026-09-27, the
# flip-rate sample. Its bar is the entry's own "at 3% the heads cannot hear
# it", so the stop settles `flip <= 0.03`.
BAND100 = "uniform"
# Entry 96's rule: a stratum over 2% at 4-5 fails. The deck is the 990
# `readgate` cards; the bar is applied to the deck as QUEUE would carry it.
BAR96 = 0.02


def pocock(K, ngrid=1200):
    """Pocock's constant per-look level for K equally spaced looks at ALPHA.

    P(max_k |B(t_k)| / sqrt(t_k) < c) = 1 - ALPHA, t_k = k/K, solved by the
    Armitage-McPherson-Rowe recursion over the Brownian density: the density
    of B(t_k) restricted to no crossing, convolved with the next increment.
    The nominal two-sided level is 2(1 - Phi(c)). Checked against
    `multivariate_normal.cdf` over the sqrt(t_i/t_j) correlation to 1e-4.
    """
    t = np.arange(1, K + 1) / K

    def nocross(c):
        grid = np.linspace(-c * math.sqrt(t[0]), c * math.sqrt(t[0]), ngrid)
        g = norm.pdf(grid / math.sqrt(t[0])) / math.sqrt(t[0])
        for k in range(1, K):
            d = math.sqrt(t[k] - t[k - 1])
            new = np.linspace(-c * math.sqrt(t[k]), c * math.sqrt(t[k]), ngrid)
            g = (norm.pdf((new[:, None] - grid[None, :]) / d) / d) @ g * (grid[1] - grid[0])
            grid = new
        return g.sum() * (grid[1] - grid[0])

    c = brentq(lambda c: nocross(c) - (1 - ALPHA), 1.5, 6.0, xtol=1e-5)
    return 2 * (1 - norm.cdf(c))


def verdict(lo, hi, op, bar):
    """The bound's verdict on `op bar`, or None while it straddles the bar."""
    if lo is None:
        return None
    if op == "<=":
        return "clears" if hi <= bar else ("fails" if lo > bar else None)
    if op == ">=":
        return "clears" if lo >= bar else ("fails" if hi < bar else None)
    raise ValueError(op)


def share(rows, level, pools=None, pixpop=None):
    """(lo, hi) on the flagged share of `rows`, at the look's level. The pool
    arguments are there so every metric has one signature for `replay`."""
    return util.ci(sum(r[-1] for r in rows), len(rows), conf=1 - level)


def loss(rows, level, pools, pixpop):
    """(lo, hi) on the gate's loss share: each band's bound scaled by that
    band's live population, as `medium.gate_loss` sums it. `pools` are the
    fractions of the pixel-art population, so the sum is the loss share.

    A band the deck has not touched is not known to be clean, so its rate's
    upper bound is 1 and it stays in the sum. `gate_loss` skips the empty
    bands (`if n:`), which is right for a finished cohort and wrong for a
    stop: entry 76's cohort dealt 40 cards per band over nine bands, so the
    bands below 0.05 are never sampled, and dropping them from the bound
    understates the loss by their whole population (0.33% of the pixel-art
    pool here, which is small — the bands are thin).
    """
    bands = {}
    for band, flag in rows:
        b = bands.setdefault(band, [0, 0])
        b[0] += flag
        b[1] += 1
    lo = hi = 0.0
    for band, pool in pools.items():
        k, n = bands.get(band, (0, 0))
        l, h = util.ci(k, n, conf=1 - level) if n else (0.0, 1.0)
        lo += l * pool
        hi += h * pool
    return lo, hi


METRIC = {"share": share, "flip": share, "loss": loss}


def replay(rows, bar, dealt, pools=None, pixpop=None):
    """(full-deck verdict, stopped verdict, cards saved, the look it fired at)
    over `rows` in dealt order. K, the number of looks, is the deck's planned
    size, not the answers so far: the schedule is fixed before the deck starts,
    which is what makes the spending level honest."""
    metric = METRIC[bar[0]]
    K = math.ceil(dealt / LOOK)
    level = pocock(K)
    full = verdict(*metric(rows, ALPHA, pools, pixpop), bar[1], bar[2])
    for i in range(LOOK, len(rows) + 1, LOOK):
        got = metric(rows[:i], level, pools, pixpop)
        if (v := verdict(*got, bar[1], bar[2])):
            return full, v, len(rows) - i, i
    return full, full, 0, None


def band_pools(db):
    """{band: live population / pixpop}, the denominators `gate_loss` scales
    each band's rate by."""
    pixpop = M._pixpop(db)
    return ({lo: db.execute(
        "SELECT count(*) FROM image_facts p JOIN images i ON i.id = p.image_id"
        " WHERE p.attr = ? AND p.conf >= ? AND p.conf < ? AND i.state = 'live'",
        (M.PIX, lo, hi)).fetchone()[0] / pixpop for lo, hi in zip(M.EDGES, M.EDGES[1:])},
        pixpop)


def gate_rows(db, stratum, deal, cohort2, flag):
    """A gate cohort's cards in dealt order: (band, `flag(value, at)`). The
    card fact's `at` is the deal. `cohort2` is entry 76's second cohort,
    marked by `floor` in the card value — the 11,740 `v4:gate` cards dealt on
    09-21 have none. One row per card: the card's first answer, since a later
    re-ask of the same image belongs to that re-ask's cohort, not this deal.
    `unclear` is not a decisive answer, so it is out of the denominator, as
    104/104 is quoted in 14dp."""
    rows = []
    for value, band, at in db.execute(
            "SELECT value, band, at FROM ("
            "  SELECT DISTINCT ON (a.image_id) a.value, p.value::jsonb->>'pix' AS band,"
            "    a.at, a.id AS aid"
            "  FROM answers a JOIN image_facts p ON p.image_id = a.image_id"
            "  WHERE p.attr = ? AND a.task = 'medium'"
            "    AND p.value::jsonb->>'stratum' = ?"
            + ("    AND p.value::jsonb->>'floor' IS NOT NULL" if cohort2 else "")
            + "    AND p.value::jsonb->>'pix' IS NOT NULL AND p.at::date = ?"
            "    AND a.value <> 'unclear'"
            "  ORDER BY a.image_id, a.at, a.id) t ORDER BY at, aid",
            (M.CARD, stratum, deal)):
        rows.append((M._band(float(band)), flag(value, at)))
    return rows


def flip_rows(db, band):
    """[(flip,)] over `band`'s re-asked cards in dealt order: the newest answer
    against the one before it, folded the way `answers.flips` compares them."""
    f = A._fold("medium")
    rows = []
    for at, vals in db.execute(
            "SELECT max(a.at), array_agg(a.value ORDER BY a.at, a.id) FROM answers a"
            " JOIN image_facts p ON p.image_id = a.image_id"
            " WHERE p.attr = 'reask:medium' AND p.value = ? AND a.task = 'medium'"
            " GROUP BY a.image_id HAVING count(*) > 1 AND max(a.at) >= min(p.at)"
            " ORDER BY 1", (band,)):
        rows.append((f(vals[-1]) != f(vals[-2]),))
    return rows


def cohorts(db):
    """[(name, rows, bar, dealt)] for every finished cohort with a bar, rows in
    dealt order (`at, id`, the order `answers` is a log of)."""
    pools, pixpop = band_pools(db)
    return [
        # entry 59: the not-pixel-art share against `suspects.BAR` 0.95.
        # `lost_art` returns the folded head, not a bool: before TRUE_SINCE a
        # plain "pixel art" counts as pixel art, which is what the bar is on.
        ("gate59", gate_rows(db, "v2:gate", DEAL59, False,
                             lambda v, at: M.lost_art(v, at) != M.PIXEL),
         ("share", ">=", 0.95), 110),
        # entry 76's second cohort: the band-weighted loss against 5%, the
        # same `lost_art == PIXEL` the budget sums in `gate_loss`.
        ("gate76", gate_rows(db, "v4:gate", DEAL76, True,
                             lambda v, at: M.lost_art(v, at) == M.PIXEL),
         ("loss", "<=", M.LOSS), 360),
        # entry 100's uniform band: the flip rate against 3%.
        ("flip100", flip_rows(db, BAND100), ("flip", "<=", 0.03), 162),
        # entry 96's readgate deck: the 4-5 share against the 2% rule. One row
        # per dealt card, its first answer: the deck's 1,999 answers are 990
        # cards, most asked twice, and the second look is a different cohort.
        ("readgate", [(v in ("4", "5"),) for v in [r[0] for r in db.execute(
            "SELECT value FROM (SELECT DISTINCT ON (image_id) value, at, id AS aid"
            " FROM answers WHERE deck = 'readgate' AND task = 'f:pref'"
            " ORDER BY image_id, at, id) t ORDER BY at, aid")]],
         ("share", "<=", BAR96), 990),
    ], pools, pixpop


def main():
    db = dbmod.connect()
    cs, pools, pixpop = cohorts(db)
    saved = total = agree = 0
    for name, rows, bar, dealt in cs:
        full, stop, save, look = replay(rows, bar, dealt, pools, pixpop)
        saved += save
        total += len(rows)
        agree += full == stop
        K = math.ceil(dealt / LOOK)
        print(f"{name:8} {len(rows):5} cards, {dealt:5} dealt, {K:2} looks at "
              f"{pocock(K):.4f}   bar {bar[0]} {bar[1]} {bar[2]}")
        print(f"    full deck {full}, stopped {stop} at look {look}, saved {save}"
              f" ({save / len(rows):.3f} of the cohort)")
    print(f"\nagreement {agree}/{len(cs)}  bound {util.ci(agree, len(cs))}")
    print(f"saved {saved}/{total} over the bar-bearing cohorts")
    lo, hi = util.ci(saved, total)
    print(f"  share {saved / total:.4f} bound [{lo:.4f}, {hi:.4f}]")
    print(f"  gate: >= 0.25 wires, upper bound < 0.10 drops -> "
          f"{'WIRE' if saved / total >= 0.25 else 'DROP' if hi < 0.10 else 'NEITHER'}")
    # ...and over every finished cohort in `answers`, the ones the stop has no
    # bar to read included: their cards cannot be saved by a bound.
    decks = db.execute("SELECT coalesce(deck, 'NULL'), count(*) FROM answers"
                       " GROUP BY 1 ORDER BY 2 DESC").fetchall()
    n = sum(r[1] for r in decks)
    print(f"saved {saved}/{n} over all answers ({n} rows in {len(decks)} decks)")
    print(f"  share {saved / n:.4f} bound {util.ci(saved, n)}")
    print("no bar to read:", ", ".join(f"{d} {c}" for d, c in decks))


if __name__ == "__main__":
    main()
