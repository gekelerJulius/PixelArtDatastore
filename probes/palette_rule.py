"""Would a hard rule on the palette or the size be a pixel-art gate? (owner,
2026-10-11: "real pixel art ... palette below 32".) Each rule is read against
the owner's own answers before any model: the medium label (`true pixel art`
is the clear case since 2026-09-29, `pixel art` includes the edge of the
medium) and the taste score, whose 4-5 the reject gate must keep.

Rows of every state, on purpose: the labels grade a gate, so both of its sides
are the question. The decks they came from were dealt to grade the medium and
reject models, not drawn uniformly, so a share here is of labelled rows and the
corpus lines below it are the uniform read (TABLESAMPLE of `images`).

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/palette_rule.py
"""
import numpy as np

from pad import db as dbmod
from pad import pg, util

# the colours a person drew with where `clean` recovered them, as `facets`
COL = "coalesce(i.true_colors, i.n_colors)"
SIDE = "greatest(coalesce(i.native_w, i.width), coalesce(i.native_h, i.height))"
RULES = [(f"colours <= {k}", f"{COL} <= {k}") for k in (8, 16, 32, 64, 128, 256)] + \
        [(f"longest side <= {s}px", f"{SIDE} <= {s}") for s in (32, 64, 128, 256)] + \
        [("colours <= 32 and side <= 256px", f"{COL} <= 32 AND {SIDE} <= 256")]


def main():
    db = dbmod.connect()
    sel = ", ".join(f"({sql})::int" for _, sql in RULES)
    groups = {}
    for r in db.execute(f"SELECT i.human_medium, {sel} FROM images i WHERE i.human_medium IS NOT NULL"):
        k = r[0] if r[0] in ("true pixel art", "pixel art", "borderline", "unclear") else "any other kind"
        groups.setdefault(f"medium: {k}", []).append(r[1:])
    for r in db.execute(f"SELECT f.value, {sel} FROM image_facts f JOIN images i ON i.id = f.image_id"
                        " WHERE f.attr = 'pref' AND f.source = 'human'"):
        groups.setdefault(f"taste: {r[0]}", []).append(r[1:])
    # uniform over the corpus: what the models already say about the same rows
    for r in db.execute(
            f"SELECT i.state, ({pg.gate_sql()}) gated, i.reason, {sel} FROM images i TABLESAMPLE SYSTEM (1)"
            " WHERE i.state IN ('live', 'rejected')"):
        k = ("corpus: live, passes the gate" if r[1] else "corpus: live, fails the medium gate") if r[0] == "live" \
            else "corpus: retired by the reject gate" if (r[2] or "").startswith("reject_gate") \
            else "corpus: retired, other reason"
        groups.setdefault(k, []).append(r[3:])
    db.rollback()
    names = [n for n, _ in RULES]
    print(f"{'share that passes the rule':38s} {'n':>7s}  " + "  ".join(f"{n.split(' and')[0][:22]:>22s}" for n in names))
    for g in sorted(groups):
        A = np.array(groups[g])
        cells = []
        for j in range(len(names)):
            lo, hi = util.ci(int(A[:, j].sum()), len(A))
            cells.append(f"{A[:, j].mean():.3f} [{lo:.3f}, {hi:.3f}]")
        print(f"{g:38s} {len(A):7d}  " + "  ".join(f"{c:>22s}" for c in cells))


if __name__ == "__main__":
    main()
