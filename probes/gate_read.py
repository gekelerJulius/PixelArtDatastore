"""The read of what v4 retired (TODO entry 96), off `/label?q=readgate`'s 1-5s.

The owner's rule (2026-09-27): a stratum (`gate:v4:<src>:near|high`) with more
than 2% of its cards at 4-5 fails, and that source's cut goes up - as far as
the band it restores stays at <= 10% 1s (2s and 3s are what a restore is
allowed to bring back), with the 4-5 rule then holding above the new cut.
Cards read individually were already restored by their own answer (2-5
restore, a 1 stays retired: `answers.RETIRE['f:pref']`).

A card is uniform within its band, not across the source: `gate_deck.older`
dealt OLDER per band, and the near band (cut to 0.9) holds far fewer rows than
the high one. So a share across bands weights each card by band population /
cards read, or a cut would be chosen on the near band's density.

    .venv/bin/python probes/gate_read.py            # the table and each cut
    .venv/bin/python probes/gate_read.py --apply    # restore below it, rewrite CUT

--apply restores every row the gate retired from that source under the new
cut (and the recolours it took with them), then rewrites `CUT` in
pad/reject.py. Restart the pipeline after it: a running lane holds the old
cut and would retire them again.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, ".")
from pad import db as dbmod, reject  # noqa: E402

FAIL = 0.02     # of a stratum's cards at 4-5
ONES = 0.10     # of the band a raised cut restores, at 1
SPLIT = 0.9     # gate_deck.older's near / high edge


def cards(db):
    """[(source, band, p, score)] for every answered readgate card: the
    newest pref given at or after the card was dealt."""
    out = []
    for v, s in db.execute("""
            SELECT p.value, (SELECT a.value FROM answers a WHERE a.image_id = p.image_id
                               AND a.task = 'f:pref' AND a.at >= p.at
                             ORDER BY a.at DESC, a.id DESC LIMIT 1)
              FROM image_facts p WHERE p.attr = 'readgate:card'"""):
        if s is None:
            continue
        d = json.loads(v)
        if not d["stratum"].startswith("gate:v4:"):
            continue   # v5low's cards are picked by v5, not uniform in v4's bands
        _, _, src, band = d["stratum"].split(":")
        # notpix is a 1 on the five-score yardstick (owner, 2026-09-23), and
        # answers.RETIRE keeps it retired like a 1
        out.append((src, band, d["p"], 1 if s == "notpix" else int(s)))
    return out


def population(db, src):
    cut = reject.CUT.get(src, reject.DEFAULT)
    near, high = db.execute(
        "SELECT count(*) FILTER (WHERE reject_p < ?), count(*) FILTER (WHERE reject_p >= ?)"
        " FROM images WHERE state <> 'live' AND reason = ? AND split_part(source, ':', 1) = ?",
        (SPLIT, SPLIT, reject.V4_REASON, src)).fetchone()
    return cut, {"near": near, "high": high}


def new_cut(rows, w):
    """The highest cut whose restored band (p below it) is <= ONES 1s, and
    the weighted 4-5 share left above it. rows: [(p, score, band)]."""
    best = None
    for c in sorted({p for p, _, _ in rows} | {1.0001}):
        below = [(s, w[b]) for p, s, b in rows if p < c]
        tot = sum(x for _, x in below)
        if tot and sum(x for s, x in below if s == 1) / tot <= ONES:
            best = c
    if best is None:
        return None, None
    above = [(s, w[b]) for p, s, b in rows if p >= best]
    tot = sum(x for _, x in above)
    return best, (sum(x for s, x in above if s >= 4) / tot if tot else 0.0)


def restore_below(db, src, cut):
    """Every row v4 retired from `src` with p under `cut`, and the recolours
    `retire_family` retired as theirs."""
    paths = [r[0] for r in db.execute(
        "SELECT path FROM images WHERE state <> 'live' AND reason = ?"
        " AND split_part(source, ':', 1) = ? AND reject_p < ?", (reject.V4_REASON, src, cut))]
    n = 0
    for k in range(0, len(paths), 2000):
        part = paths[k:k + 2000]
        n += db.execute(
            "UPDATE images SET state = 'live', reason = NULL, retired_at = NULL"
            " WHERE state <> 'live' AND (path = ANY(?) OR reason = ANY(?))",
            (part, [f"{reject.V4_REASON}: recolour of {p}" for p in part])).rowcount
        db.commit()
        print(f"  {src}: {n:,} restored ({min(k + 2000, len(paths)):,}/{len(paths):,} paths)",
              flush=True)
    return n


def main(apply=False):
    db = dbmod.connect()
    got = cards(db)
    by = defaultdict(list)
    for src, band, p, s in got:
        by[src].append((p, s, band))
    print(f"{len(got)} cards answered\n")
    print(f"{'stratum':<26} {'n':>4}   1   2   3   4   5   4-5    fail")
    cuts = {}
    for src in sorted(by):
        cut, pop = population(db, src)
        n = Counter(b for _, _, b in by[src])
        failed = False
        for band in ("near", "high"):
            sc = Counter(s for _, s, b in by[src] if b == band)
            k = sum(sc.values())
            if not k:
                continue
            good = (sc[4] + sc[5]) / k
            failed |= good > FAIL
            print(f"{src + ':' + band:<26} {k:>4} " + " ".join(f"{sc[i]:>3}" for i in range(1, 6))
                  + f"  {good:5.1%}  {'FAIL' if good > FAIL else ''}")
        if not failed:
            continue
        w = {b: pop[b] / n[b] for b in n}
        c, left = new_cut(by[src], w)
        if c is None:
            print(f"  {src}: no cut keeps the restored band at <= {ONES:.0%} 1s - the owner's call")
            continue
        restored = sum(pop[b] * sum(p < c for p, _, bb in by[src] if bb == b) / n[b] for b in n)
        print(f"  {src}: cut {cut} -> {c:.4f}, restores ~{restored:,.0f} of {sum(pop.values()):,};"
              f" 4-5 above it {left:.1%}" + ("  (still over 2%: the owner's call)" if left > FAIL else ""))
        if left <= FAIL:
            cuts[src] = c
    if not apply or not cuts:
        return
    for src, c in cuts.items():
        restore_below(db, src, c)
    path = Path(reject.__file__)
    text = path.read_text()
    new = dict(reject.CUT) | {s: round(c, 4) for s, c in cuts.items()}
    text = re.sub(r"^CUT = \{.*\}$", "CUT = " + repr(new), text, count=1, flags=re.M)
    path.write_text(text)
    print(f"CUT = {new} written; restart the pipeline (./run-all.sh)")


if __name__ == "__main__":
    main("--apply" in sys.argv)
