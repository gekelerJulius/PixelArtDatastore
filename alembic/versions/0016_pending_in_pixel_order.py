"""the two captioners' pending indexes are keyed in the order they are read

Both runners ask for `ORDER BY -pix_conf, id LIMIT n` and their partial index
was on (id), so every chunk read the whole pending set and sorted it: 13.1s to
return 2,048 of 4.59M rows for `caption-wd-tagger`
(docs/measured/throughput.md § 14hq).

Same shape as 0003 and 0013: CONCURRENTLY throughout, the new name (`_px`)
built before the old one is dropped.

Revision ID: 0016
Revises: 0015
"""
from pad import pg

revision = "0016"
down_revision = "0015"
branch_labels = depends_on = None

OLD = [f"idx_pend_{s.replace('-', '_')}_gate2" for s in pg.PIXEL_FIRST]


def upgrade():
    from alembic import op
    with op.get_context().autocommit_block():
        for s in pg.PIXEL_FIRST:
            op.execute(pg._pend_index(s, pg.PENDING[s]).replace(
                "CREATE INDEX", "CREATE INDEX CONCURRENTLY", 1))
        for name in OLD:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name}")


def downgrade():
    from alembic import op
    with op.get_context().autocommit_block():
        for s, name in zip(pg.PIXEL_FIRST, OLD):
            op.execute(f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {name} ON images (id)"
                       f" WHERE {pg.LIVE} AND {pg.PENDING[s]} AND {pg.gate_sql()}")
        for name in OLD:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name}_px")
