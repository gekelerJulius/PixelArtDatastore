"""The gate literals frozen into the partial indexes still match the pipeline's.

`pg.GATE_CONF` and `pg.GATE_TIERS` are a copy of `medium.GATE` and
`suspects.PASS`, because an index predicate is DDL and cannot import them. A
copy that drifts is silent - the four gated stages keep returning the right
rows, off an index the planner no longer matches - so the copy is checked here
rather than noticed as a slow stage. Moving either literal means a new Alembic
revision that rebuilds the four indexes (0003).
"""
from pad import medium, pg, suspects


def test_gate_literals_match():
    assert pg.GATE_CONF == medium.GATE
    assert tuple(pg.GATE_TIERS) == tuple(suspects.PASS)


def test_gated_index_predicate_is_the_pending_predicate():
    """Exactly, character for character: an index matches on the text it was
    built with, and `pix_conf >= 0.05` against `>= 0.050` is two predicates."""
    for stage in pg.GATED:
        sql = pg._pend_index(stage, pg.PENDING[stage])
        assert sql.endswith(pg.pending(stage, gate=(medium.GATE, suspects.PASS)))
