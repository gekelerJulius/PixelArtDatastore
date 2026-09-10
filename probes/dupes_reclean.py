"""Would the veto still retire what it retired, now that the cleaner is fixed?

`pad dupes --apply` ran once, on 2026-08-31, and every one of its 417,268
retirements was decided by a cosine over `derived/` PNGs the old
`detect_scale` had written - the rule that turned a fifth of the corpus into
blanks and mush (§ 14bd, fixed in 3872431, corpus re-cleaned by c65b9ae). A
pair of unrelated drawings whose cleaned files were both wiped down to a few
flat blocks is a pair of nearly identical vectors, so the damage and the false retirement are the same event.

`variants.audit` says 12,930 of the retirements are `different canvas` - the
class `relation()` explicitly refuses to score - and their originals sit a
median 26 phash bits apart, which is two unrelated pictures. This asks whether
the *fixed* cleaner still calls them duplicates: clean both originals with
today's `clean.restore`, embed on the CPU, and read the cosine against VETO.

Three readings, and § 14bz is the three of them side by side: `--phash` (no
model, seconds) says how far apart the two originals are, the default says what
today's cleaner makes of the pair, and `--old` re-runs the cleaner as it stood
on 2026-08-31 - loaded out of git rather than reimplemented, because the claim
is about the code that wrote those PNGs. Keep `--rel copy` as the control: it
reads 1.0000 under both cleaners, which is what says the probe is not simply
disagreeing with everything it is shown.

Run (no card needed, ~3 min for the default n):
    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 \
        .venv/bin/python -m probes.dupes_reclean [--n 60] [--rel 'moved%'] \
                                                 [--old] [--phash]
"""
import argparse
import contextlib
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pad import clean, db as dbmod, dupes  # noqa: E402


def pairs(db, rel, n):
    return db.execute(
        "SELECT r.path, i.path FROM rejects r JOIN images i"
        "   ON i.id = CAST(substr(r.reason, 14) AS INTEGER)"
        " WHERE r.reason LIKE 'duplicate of %' AND r.relation LIKE ?"
        # the same fixed permutation /pairs?draw=uniform walks, so this sample
        # and the hand-judged one are drawn from one order
        " ORDER BY (r.rowid * 2654435761) % 1000003 LIMIT ?", (rel, n)).fetchall()


# The cleaner as it stood when `pad dupes --apply` ran. Loaded from git rather
# than reimplemented: the point of the comparison is that it is the same code
# that wrote the derived PNGs the veto read, and a paraphrase of it is not.
OLD_CLEAN = "3872431^:pad/clean.py"


@contextlib.contextmanager
def old_clean():
    """The pre-fix `clean` module, as a temporary member of the package.

    It has to live in `pad/` for the duration: the file is `from .util import`
    all the way down, so importing it from anywhere else is an ImportError
    before it cleans anything.
    """
    import importlib
    import subprocess
    dst = os.path.join(os.path.dirname(clean.__file__), "_clean_old.py")
    src = subprocess.check_output(["git", "show", OLD_CLEAN],
                                  cwd=os.path.dirname(os.path.dirname(dst)))
    with open(dst, "wb") as f:
        f.write(src)
    try:
        yield importlib.import_module("pad._clean_old")
    finally:
        os.remove(dst)


def recleaned(paths, out, mod=None):
    """path -> its cleaned PNG under `mod` (default: today's cleaner),
    skipping whatever will not open."""
    got = {}
    for i, p in enumerate(paths):
        try:
            img, _ = (mod or clean).restore(p)
        except Exception:
            continue
        dst = os.path.join(out, f"{i}.png")
        img.save(dst, "PNG")
        got[p] = dst
    return got


def phash_only(rel, n):
    """How far apart the two originals are, before any cleaner is involved.

    The sanity check the cosines are read against: `copy` is 0 bits by
    definition, and a class whose median is 26 is not near-misses.
    """
    import imagehash
    from PIL import Image

    def ph(p):
        with Image.open(p) as im:
            return imagehash.phash(im.convert("RGB"))

    d = []
    for a, b in pairs(dbmod.connect(), rel, n):
        try:
            d.append(ph(a) - ph(b))
        except Exception:
            continue
    d = np.array(d)
    print(f"{rel}: n={len(d)}  phash distance between the originals:"
          f" median {np.median(d):.0f}  mean {d.mean():.1f}"
          f"  >= 12 bits: {(d >= 12).mean():.1%}")


def main(rel, n, old=False):
    from pad import embed

    db = dbmod.connect()
    rows = pairs(db, rel, n)
    with tempfile.TemporaryDirectory() as tmp, (
            old_clean() if old else contextlib.nullcontext()) as mod:
        files = recleaned([p for r in rows for p in r], tmp, mod)
        keys = list(files)
        v = embed.images([files[k] for k in keys])
        at = {k: i for i, k in enumerate(keys)}
        cos = np.array([float(v[at[a]] @ v[at[b]])
                        for a, b in rows if a in at and b in at])
    still = (cos >= dupes.VETO).mean()
    lo = dupes.low(int((cos >= dupes.VETO).sum()), len(cos))
    print(f"{rel}: n={len(cos)} of {len(rows)} pairs readable")
    when = "the 2026-08-31" if old else "today's"
    print(f"  cosine on {when} clean: median {np.median(cos):.4f}"
          f"  p10 {np.quantile(cos, .1):.4f}  p90 {np.quantile(cos, .9):.4f}")
    print(f"  still >= VETO ({dupes.VETO}): {still:.1%}  lower bound {lo:.3f}")
    print(f"  below 0.98: {(cos < 0.98).mean():.1%}   below 0.95: {(cos < 0.95).mean():.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--rel", default="different canvas")
    ap.add_argument("--phash", action="store_true",
                    help="just the phash distance between the originals, no model")
    ap.add_argument("--old", action="store_true",
                    help="clean with the cleaner as it stood on 2026-08-31")
    a = ap.parse_args()
    phash_only(a.rel, a.n) if a.phash else main(a.rel, a.n, a.old)
