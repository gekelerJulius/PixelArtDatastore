"""Entry 91: how much of a group-keyed eval split has a relative in train.

Draws the split docs/generation/data-selection.md describes - keyed on the
sheet group, per image where there is none - over the single-subject
predicate (live, cleaned, `sheet = 0`, native <= 128), and counts eval rows
with a variant-family, copy-family or suspected-duplicate neighbour in train.
Then the same count under a split keyed on connected components of all three
relations, which is 0 by construction and is printed as the check that it is.

The spread over 20 split seeds is the bound: the count is a census of one
split, so the only thing that varies is which keys land in eval.

    .venv/bin/python -m probes.split_leak
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from pad import db as dbmod, dupes

SET = ("state = 'live' AND clean_path IS NOT NULL AND sheet = 0"
       " AND native_w <= 128 AND native_h <= 128")
EVAL = 0.05
SEEDS = 20


def pairs(db, sql):
    return np.array(db.execute(sql).fetchall(), dtype=np.int64).reshape(-1, 2)


def leak(ev, a, b):
    """Mask of rows that are in eval and joined by an (a, b) edge to a train row."""
    out = np.zeros(len(ev), bool)
    out[a[ev[a] & ~ev[b]]] = True
    out[b[ev[b] & ~ev[a]]] = True
    return out


def main():
    db = dbmod.connect()
    ids = np.array([r[0] for r in db.execute(f"SELECT id FROM images WHERE {SET} ORDER BY id")],
                   dtype=np.int64)
    n = len(ids)
    print(f"{n:,} rows in the set", flush=True)

    def idx(x):
        """Position in `ids`, or -1."""
        p = np.searchsorted(ids, x)
        p[p == n] = 0
        return np.where(ids[p] == x, p, -1)

    mem = {}
    for kind in ("sheet", "variant", "copy"):
        m = pairs(db, "SELECT m.image_id, m.group_id FROM membership m JOIN groups g"
                      f" ON g.id = m.group_id WHERE g.kind = '{kind}'")
        m[:, 0] = idx(m[:, 0])
        mem[kind] = m[m[:, 0] >= 0]
        print(f"  {kind}: {len(mem[kind]):,} memberships in the set", flush=True)
    # the same edge `dupes.last` calls suspected: not cleared by today's cosine,
    # not called a frame or a different drawing by a person
    e = pairs(db, "SELECT e.a_id, e.b_id FROM dupe_edges e WHERE (e.cos IS NULL OR"
                  f" e.cos >= {dupes.VETO}) AND NOT EXISTS (SELECT 1 FROM pair_verdicts v"
                  " WHERE v.a_id = least(e.a_id, e.b_id) AND v.b_id = greatest(e.a_id, e.b_id)"
                  " AND v.kind IN ('frame', 'different'))")
    e = np.stack([idx(e[:, 0]), idx(e[:, 1])], 1)
    e = e[(e >= 0).all(1)]
    print(f"  dupe_edges: {len(e):,} suspected with both ends in the set", flush=True)

    # an edge list per relation: a family is a star from its first member
    edges = {"dupe": (e[:, 0], e[:, 1])}
    for kind, m in mem.items():
        m = m[np.argsort(m[:, 1], kind="stable")]
        first = np.r_[True, m[1:, 1] != m[:-1, 1]]
        head = m[:, 0][np.maximum.accumulate(np.where(first, np.arange(len(m)), 0))]
        edges[kind] = (head[~first], m[~first, 0])

    def comp(kinds):
        a = np.concatenate([edges[k][0] for k in kinds])
        b = np.concatenate([edges[k][1] for k in kinds])
        return connected_components(coo_matrix((np.ones(len(a), bool), (a, b)), shape=(n, n)),
                                    directed=False)[1]

    keys = {"doc (sheet group)": comp(["sheet"]),
            "components (sheet+variant+copy+dupe)": comp(list(edges))}
    for name, key in keys.items():
        size = np.bincount(key)
        print(f"\n{name}: {len(size):,} keys, largest {size.max():,} rows"
              f" ({size.max() / n:.2%} of the set)")
        tot = {k: [] for k in ("variant", "copy", "dupe", "any", "variant only")}
        for seed in range(SEEDS):
            ev = (np.random.default_rng(seed).random(key.max() + 1) < EVAL)[key]
            hit = {k: leak(ev, *edges[k]) for k in ("variant", "copy", "dupe")}
            hit["any"] = hit["variant"] | hit["copy"] | hit["dupe"]
            # what is left if the doc's dedupe rule (one per copy family, no
            # suspected duplicate) had been applied before the split
            hit["variant only"] = hit["variant"] & ~hit["copy"] & ~hit["dupe"]
            for k in tot:
                tot[k].append(hit[k].sum() / ev.sum())
        print(f"  eval is {ev.sum():,} rows on the last seed; share of eval with a relative"
              f" in train, median [min, max] over {SEEDS} seeds:")
        for k, v in tot.items():
            print(f"    {k:>12}: {np.median(v):.2%} [{min(v):.2%}, {max(v):.2%}]")


if __name__ == "__main__":
    main()
