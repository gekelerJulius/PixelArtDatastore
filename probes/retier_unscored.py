"""(`suspects.tiers` was deleted with the stage, todo/done/136: this runs at
fb8e395 or earlier, and is kept as the evidence for § 14hf.)

TODO entry 120: re-pend the live rows stamped `unscored` and let
`suspects.tiers` re-tier them (docs/measured/bookkeeping.md § 14hf).

    probes/retier_unscored.py trial [N]   # N random rows (20,000), timed, mix printed
    probes/retier_unscored.py all         # the rest, 50k per batch

Re-pend and tier go batch by batch, so an interrupted run leaves at most one
batch with `tier_at` NULL, which the pipeline's `suspects` stage then finishes.
Only rows the stage can pend (measured, embedded, signed) are re-pended; the
rest would sit with `tier_at` NULL and the same `unscored` tier.
"""
import sys
import time
from collections import Counter

sys.path.insert(0, ".")
from pad import db as dbm, suspects
from pad.util import ci

ELIGIBLE = ("state = 'live' AND tier = 'unscored' AND tier_at IS NOT NULL"
            " AND shape_sha IS NOT NULL AND embedded_at IS NOT NULL AND measured_at IS NOT NULL")


def mix(db, ids):
    c = Counter()
    for i in range(0, len(ids), 50_000):
        part = ",".join(map(str, ids[i:i + 50_000]))
        c.update({(s, t): n for s, t, n in db.execute(
            f"SELECT source, tier, count(*) FROM images WHERE id IN ({part}) GROUP BY 1, 2")})
    for src in sorted({s for s, _ in c}):
        n = sum(v for (s, _), v in c.items() if s == src)
        row = "  ".join(f"{t} {v:,} ({v / n:.1%})" for (s, t), v in sorted(c.items()) if s == src)
        k = c[(src, "reject")]
        lo, hi = ci(k, n)
        print(f"  {src}: n={n:,}  {row}  reject [{lo:.3f}, {hi:.3f}]", flush=True)
    return c


def batch(db, ids):
    t = time.time()
    # one statement: a per-row executemany was 62s per 20k
    db.execute(f"UPDATE images SET tier_at = NULL WHERE id IN ({','.join(map(str, ids))})")
    db.commit()
    t_pend = time.time() - t
    done = 0
    while True:
        n = suspects.tiers(db, limit=len(ids))
        done += n
        if not n:
            break
    left = db.execute(f"SELECT count(*) FROM images WHERE id IN ({','.join(map(str, ids))})"
                      " AND tier_at IS NULL").fetchone()[0]
    dt = time.time() - t
    print(f"  {len(ids):,} re-pended in {t_pend:.0f}s, {done:,} tiered in {dt:.0f}s"
          f" ({done / dt:.0f} rows/s), {left} still pending", flush=True)
    return dt


def main():
    db = dbm.connect()
    mode = sys.argv[1]
    if mode == "trial":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 20_000
        ids = [r[0] for r in db.execute(
            f"SELECT id FROM images WHERE {ELIGIBLE} ORDER BY random() LIMIT {n}")]
        print(f"trial: {len(ids):,} rows", flush=True)
        batch(db, ids)
        mix(db, ids)
        return
    ids = [r[0] for r in db.execute(f"SELECT id FROM images WHERE {ELIGIBLE} ORDER BY id")]
    print(f"all: {len(ids):,} rows", flush=True)
    t0, every = time.time(), Counter()
    for a in range(0, len(ids), 50_000):
        part = ids[a:a + 50_000]
        batch(db, part)
        every.update(dict(mix(db, part)))
        el = time.time() - t0
        print(f"[{a + len(part):,}/{len(ids):,}] {el / 60:.0f} min,"
              f" eta {el / (a + len(part)) * (len(ids) - a - len(part)) / 60:.0f} min", flush=True)
    print("total:", {f"{s}/{t}": v for (s, t), v in sorted(every.items())}, flush=True)


if __name__ == "__main__":
    main()
