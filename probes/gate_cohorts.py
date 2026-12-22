"""The medium gate's two `:gate` cohorts read apart (TODO entry 76, § 14fo).

Cohort one is every `:gate` card dealt before 2026-09-25 - the 2,982 answered
cards the 0.5 fire stood on (§ 14ej). Cohort two is the 360 dealt that day, 40
per EDGES band over 0.05-0.5. Each is scored as `medium.gate_loss` scores the
pool: a band's Clopper-Pearson upper bound on pixel art, times the band's live
population, over `_pixpop`. A cohort with no card in a band borrows cohort
one's rate there (only the bands under 0.05, which cohort two never dealt).

    .venv/bin/python probes/gate_cohorts.py
"""
import datetime
import json
import sys
from collections import Counter

sys.path.insert(0, ".")
from pad import db as dbmod, dupes, medium as M, util  # noqa: E402

TWO = datetime.date(2026, 9, 25)


def main():
    db = dbmod.connect()
    pixpop = M._pixpop(db)
    rate, src = {}, Counter()
    for v, hm, at, s in db.execute(
            "SELECT p.value, i.human_medium, p.at, i.source FROM image_facts p"
            " JOIN images i ON i.id = p.image_id WHERE p.attr = ?", (M.CARD,)):
        c = json.loads(v)
        if not (c["stratum"].endswith(":gate") and hm is not None and c.get("pix") is not None):
            continue
        coh = 2 if at.date() == TWO else 1
        pix = M.fold(hm) == M.PIXEL
        rate.setdefault((coh, M._band(c["pix"])), []).append(pix)
        if 0.05 <= c["pix"] < M.RETIRE:
            s = s if s in ("pixilart", "spriters") else "other"
            src[coh, s, "n"] += 1
            src[coh, s, "pix"] += pix
    pool = {lo: db.execute(
        "SELECT count(*) FROM image_facts p JOIN images i ON i.id = p.image_id"
        " WHERE p.attr = ? AND p.conf >= ? AND p.conf < ? AND i.state = 'live'",
        (M.PIX, lo, hi)).fetchone()[0] for lo, hi in zip(M.EDGES, M.EDGES[1:])}
    print(f"pixpop {pixpop:,.0f}")
    for coh in (1, 2):
        got = [x for (c, lo), v in rate.items() if c == coh and lo >= 0.05 for x in v]
        lo_, hi_ = util.ci(sum(got), len(got))
        print(f"cohort {coh}: pixel art over 0.05-{M.RETIRE} {sum(got)}/{len(got)}"
              f" [{lo_:.3f}, {hi_:.3f}]")
        for (c, s, k) in sorted(src):
            if c == coh and k == "n":
                n, p = src[c, s, "n"], src[c, s, "pix"]
                print(f"    {s:9} {p}/{n} [{util.ci(p, n)[0]:.3f}, {util.ci(p, n)[1]:.3f}]")
        ub = 0.0
        for lo, hi in zip(M.EDGES, M.EDGES[1:]):
            if hi > M.RETIRE:
                break
            v = rate.get((coh, lo)) or rate.get((1, lo), [])
            ub += dupes.high(sum(v), len(v)) * pool[lo] if v else pool[lo]
            print(f"    cut {hi:.2f}: {len(v):4} cards, {sum(v):3} pixel art,"
                  f" live pool {pool[lo]:6,}, loss share ub {ub / pixpop:.4f}"
                  + ("  <- clears" if ub / pixpop <= M.LOSS else ""))


if __name__ == "__main__":
    main()
