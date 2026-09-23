"""The image tower's pair sampler and the metric that selects its checkpoint.

Both are places where a silent mistake reads as a result: a sampler that keeps
near-empty tiles trains on backgrounds, and a margin with `min`/`max` crossed
reports a fixed model.
"""

from _store import add, scratch
import numpy as np
import torch

from pad import db as dbmod
from pad.finetune import FAM_CAP, MARGIN_MOD, families, violating


def store(d, rows):
    """rows: (id, family, alpha_ratio). `variant_id` was a column; a family is
    a `groups` row with `membership` rows now (redesign § 4)."""
    fams = {v for _, v, _ in rows}
    for v in sorted(fams):
        d.execute("INSERT INTO groups (id, kind) VALUES (?, 'variant')"
                  " ON CONFLICT (id) DO NOTHING", (v,))
    for i, v, alpha in rows:
        add(d, f"/{i}", id=i, clean_path=f"/c{i}", width=32, height=32,
            n_colors=8, has_alpha=True, alpha_ratio=alpha, bytes=9)
        d.execute("INSERT INTO membership (image_id, group_id) VALUES (?,?)",
                  (i, v))
    d.commit()


def test_families_drops_near_empty_and_caps_big_ones():
    d = scratch()
    # variant 1: inked, two members -> one pair. variant 2: 99% transparent,
    # which is 45% of the real family population and pure background gradient.
    # variant 3: inked and large, so the cap has to bite.
    rows = [(1, 1, 0.10), (2, 1, 0.10), (3, 2, 0.99), (4, 2, 0.99)]
    rows += [(10 + k, 3, 0.20) for k in range(9)]
    store(d, rows)
    out = families(d, held=False)

    fams = {p[0] // 10 for p in out}       # 0 for ids 1-4, 1 for ids 10+
    assert {i for p in out for i in (p[0], p[2])}.isdisjoint({3, 4}), out
    assert sum(1 for p in out if p[0] < 10) == 1, out
    assert sum(1 for p in out if p[0] >= 10) == FAM_CAP, out
    assert fams == {0, 1}


def test_families_reserves_the_margin_slice():
    """Whatever the sampler trains on, the metric's families are not in it."""
    d = scratch()
    store(d, [(1, MARGIN_MOD, 0.5), (2, MARGIN_MOD, 0.5),
              (3, MARGIN_MOD + 1, 0.5), (4, MARGIN_MOD + 1, 0.5)])
    out = families(d, held=False)
    # order inside a pair is whatever the ink sort left; the point is which
    # family survived.
    assert [{p[0], p[2]} for p in out] == [{3, 4}], out


def test_violating_counts_the_family_that_loses_to_the_background():
    """Two families, one tight and one split, and one background vector placed
    between the split family's members."""
    def unit(*v):
        x = torch.tensor([v], dtype=torch.float32)
        return x / x.norm()

    V = torch.cat([
        unit(1, 0, 0), unit(0.999, 0.045, 0),      # family A: cos ~0.999
        unit(0, 1, 0), unit(0, 0.7, 0.714),        # family B: cos ~0.70
        unit(0, 0.95, 0.312),                      # background, ~0.95 to B[0]
    ])
    ms = {"fams": [[0, 1], [2, 3]], "bg": slice(4, 5)}
    assert violating(V, ms) == 0.5, V @ V.T

    # ...and it is the *weakest* link that counts, not the mean: a third member
    # far from the rest makes a family violate however tight the other two are.
    V2 = torch.cat([V[:2], unit(0.2, 0.97, 0.14)])
    ms2 = {"fams": [[0, 1, 2]], "bg": slice(3, 4)}
    assert violating(torch.cat([V2, unit(0.3, 0.94, 0.16)]), ms2) == 1.0
