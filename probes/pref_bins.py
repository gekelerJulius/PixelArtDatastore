"""Entry 68 part (1): how many uniform `pref` cards bound each bin's share to +-2%.

Only the uniform deck is a corpus sample. `answers.deck` exists since
2026-09-27; before it the one thing that separates the uniform draw from
`prefhi` is the clock: it was committed 2026-09-22 12:34 +02, and that day's
answers are 112 of 916 4-or-5 before noon and 645 of 660 from noon on. The
cut is noon, so the 39 cards of the 12:00 hour stay out.

    .venv/bin/python -m probes.pref_bins
"""
from scipy.optimize import brentq
from scipy.stats import norm

from pad import db as dbmod
from pad.util import ci

PREFHI = "2026-09-22 12:00+02"
HALF = 0.02


def need(p, half=HALF):
    """Smallest n whose exact interval on a share p is within +-half."""
    def f(n):
        lo, hi = ci(round(p * n), round(n))
        return (hi - lo) / 2 - half
    return int(brentq(f, 50, 50_000)) + 1


def main():
    db = dbmod.connect()
    rows = db.execute(
        "SELECT value, count(*) FROM answers WHERE task = 'f:pref' AND NOT reask"
        " AND (deck = 'pref' OR (deck IS NULL AND at < ?)) GROUP BY 1 ORDER BY 1",
        (PREFHI,)).fetchall()
    n = sum(c for _, c in rows)
    print(f"{n} uniform pref cards")
    print(f"{'bin':>8} {'k':>5} {'share':>6}  95% exact       half   n for +-{HALF}")
    worst = 0
    for v, k in rows:
        lo, hi = ci(k, n)
        m = need(k / n)
        worst = max(worst, m)
        print(f"{v:>8} {k:5d} {k / n:6.3f}  [{lo:.3f}, {hi:.3f}]  {(hi - lo) / 2:.3f}  {m}")
    print(f"every bin within +-{HALF} at n = {worst}; a bin at 0.5 (the ceiling) needs"
          f" {need(0.5)}; normal approximation at 0.5: {int(norm.ppf(0.975) ** 2 * 0.25 / HALF ** 2) + 1}")
    print(f"cards still to score: {max(0, worst - n)}")


if __name__ == "__main__":
    main()
