"""the four gated pending indexes lose the suspects tier

`pg.GATE` read `tier IN ('train', 'kept', 'unscored')` until 2026-10-07. v38
called 79% of live rows "not certified" and 4.1M of them sat uncaptioned beside
an idle card, although the `reject` stage had already left every one live.
The predicate changed, so the planner stops matching the `_gated` indexes.

Same shape as 0003, for the reasons written there: CONCURRENTLY throughout,
the new name (`_gate2`) built before the old one is dropped.

Revision ID: 0013
Revises: 0012
"""
from pad import pg

revision = "0013"
down_revision = "0012"
branch_labels = depends_on = None

OLD = [f"idx_pend_{s.replace('-', '_')}_gated" for s in pg.GATED]


def upgrade():
    from alembic import op
    with op.get_context().autocommit_block():
        for s in pg.GATED:
            op.execute(pg._pend_index(s, pg.PENDING[s]).replace(
                "CREATE INDEX", "CREATE INDEX CONCURRENTLY", 1))
        for name in OLD:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name}")


def downgrade():
    from alembic import op
    with op.get_context().autocommit_block():
        for s, name in zip(pg.GATED, OLD):
            op.execute(f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {name} ON images (id)"
                       f" WHERE {pg.LIVE} AND {pg.PENDING[s]} AND {pg.gate_sql()}"
                       " AND tier IN ('train', 'kept', 'unscored')")
        for s in pg.GATED:
            op.execute("DROP INDEX CONCURRENTLY IF EXISTS idx_pend_"
                       f"{s.replace('-', '_')}_gate2")
