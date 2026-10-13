"""The gate literals frozen into the partial indexes still match the pipeline's.

`pg.GATE_CONF` is a copy of `medium.GATE`, because an index predicate is DDL
and cannot import it. A
copy that drifts is silent - the four gated stages keep returning the right
rows, off an index the planner no longer matches - so the copy is checked here
rather than noticed as a slow stage. Moving either literal means a new Alembic
revision that rebuilds the four indexes (0003, and 0013 when the suspects
tier left the predicate).
"""
from pad import medium, pg


def test_gate_literals_match():
    assert pg.GATE_CONF == medium.GATE
    assert "tier" not in pg.gate_sql()


def test_gated_index_predicate_is_the_pending_predicate():
    """Exactly, character for character: an index matches on the text it was
    built with, and `pix_conf >= 0.05` against `>= 0.050` is two predicates."""
    for stage in pg.GATED:
        sql = pg._pend_index(stage, pg.PENDING[stage])
        assert sql.endswith(pg.pending(stage, gate=medium.GATE))


def test_pixel_first_indexes_are_keyed_in_the_runners_order():
    """An index on (id) under `ORDER BY -pix_conf, id LIMIT n` read and sorted
    the whole pending set per chunk, 13.1s a select (§ 14hq)."""
    from pad import pipeline
    assert pipeline.BY_PIXEL == "-i.pix_conf"
    for stage in pg.PIXEL_FIRST:
        assert "ON images ((-pix_conf), id) WHERE" in pg._pend_index(stage, pg.PENDING[stage])
    assert pipeline.BY_SCENE == "-i.scene_p, i.id"
    for stage in pg.SCENE_FIRST:
        assert "ON images ((-scene_p), id) WHERE" in pg._pend_index(stage, pg.PENDING[stage])
