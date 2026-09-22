"""Retire the top 20% of § 14en's head over v36's live reject tier.

Not `suspects.retire_fires`: that gate wants `BAR = 0.95` on two looks and
this cut has neither (cumulative precision 0.928, lb 0.903, and deck one
stops at 5% so the 5-20% bands have one look). It is the owner's call on
2026-09-22, taken because the band the cut *adds* over 10% is still 89.2%
bad and those rows cost compute every pass, while `ingest.retire_family`
keeps the row, the url and the vector - `pad restore --reason` is the undo.

Two invocations for `retire_fires`' reason: the dry run writes the ids and
`--apply` retires exactly those, so answers taken in between cannot grow the
set. Anyone who answered a reject deck is excluded either way.
"""
import sys

import numpy as np

sys.path.insert(0, ".")
from pad import db as dbmod, ingest, suspects  # noqa: E402

HEAD = ".head77.npz"
SHARE = 0.20
REASON = f"{suspects.ATTR}:head77:top20"
LIST = dbmod.STORE / "head77.top20.txt"


def pick(db):
    from pad import dupes
    m = np.load(HEAD)
    w, b = m["coef"][0].astype(np.float32), float(m["b"][0])
    live = {i for i, in db.execute(
        "SELECT i.id FROM images i WHERE i.state = 'live' AND i.tier = 'reject'"
        " AND NOT EXISTS (SELECT 1 FROM verdicts v WHERE v.image_id = i.id"
        "   AND v.model LIKE 'reject%')")}
    print(f"pool {len(live):,}", flush=True)
    ids, V = dupes.vectors(db, device="cpu",
                           where="image_id IN (SELECT id FROM images WHERE tier = 'reject')")
    s = np.empty(len(ids), np.float32)
    for k in range(0, len(ids), 100_000):
        s[k:k + 100_000] = V[k:k + 100_000].numpy().astype(np.float32) @ w + b
    del V
    keep = np.array([int(i) in live for i in ids])
    ids, s = ids[keep], s[keep]
    cut = int(len(ids) * SHARE)
    return [int(i) for i in ids[np.argsort(-s)[:cut]]], len(ids)


def main(apply=False):
    db = dbmod.connect()
    if not apply:
        ids, n = pick(db)
        LIST.write_text("\n".join(map(str, ids)) + "\n")
        print(f"top {SHARE:.0%} of {n:,} = {len(ids):,} ids -> {LIST}\n"
              f"re-run with --apply to retire exactly these as '{REASON}'")
        return
    ids = [int(x) for x in LIST.read_text().split()]
    n = skipped = 0
    for k, i in enumerate(ids):
        if k % 200 == 0:
            print(f"\r  retired {n:,} from {k + 1:,}/{len(ids):,}", end="", flush=True)
        row = db.execute("SELECT * FROM images WHERE id = ? AND state = 'live'",
                         (i,)).fetchone()
        if row is None or db.execute(
                "SELECT 1 FROM verdicts WHERE image_id = ? AND model LIKE 'reject%'",
                (i,)).fetchone():
            skipped += 1
            continue
        n += len(ingest.retire_family(db, row, REASON))
    print(f"\r{n:,} images retired as '{REASON}' or its recolours"
          f"{f', {skipped:,} skipped' if skipped else ''}\n"
          f"undo: pad restore --reason '{REASON}', then --reason '{REASON}: recolour of %'")


if __name__ == "__main__":
    main("--apply" in sys.argv)
