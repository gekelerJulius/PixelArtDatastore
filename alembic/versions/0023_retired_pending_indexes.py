"""the five retired stages' pending indexes go

`caption-florence2`, `caption-wd-tagger`, `embed-text`, `neighbours` and
`attrs` left `pipeline.STAGES` (todo/done/121, 141, 142, 143) and nothing
stamps their columns, so each partial index held every arrival since and could
only grow - 1.39 GB together on 2026-10-17, `idx_pend_embed_text` 284 MB with
0 scans. 0020's reason, five times. The predicates stay in `pg.PENDING` for a
manual `--limit n` sample (`pg.RETIRED`).

Revision ID: 0023
Revises: 0022
"""
from pad import pg

revision = "0023"
down_revision = "0022"
branch_labels = depends_on = None


def _name(stmt):
    return stmt.split(" ON ", 1)[0].rsplit(" ", 1)[1]


def upgrade():
    from alembic import op
    with op.get_context().autocommit_block():
        for s in pg.RETIRED:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {_name(pg._pend_index(s, pg.PENDING[s]))}")


def downgrade():
    from alembic import op
    with op.get_context().autocommit_block():
        for s in pg.RETIRED:
            op.execute(pg._pend_index(s, pg.PENDING[s]).replace(
                "CREATE INDEX", "CREATE INDEX CONCURRENTLY", 1))
