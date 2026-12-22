"""`idx_path_trgm` covers live rows only

It indexed every state - 7.5 GB on 2026-10-17, 4 scans since it was built -
and the one query it serves, browse's `?q=` path branch, is live-only (the
outer search seeds `state = 'live'`). 17.9M of the 24.2M rows are rejected, so
the partial index is about a quarter of the size and of the write cost. The
new one is built before the old goes, so search never runs unindexed.
CONCURRENTLY waits on every open transaction: with the pipeline up, expect it
to sit behind the longest one.

Revision ID: 0024
Revises: 0023
"""

revision = "0024"
down_revision = "0023"
branch_labels = depends_on = None


def upgrade():
    from alembic import op
    with op.get_context().autocommit_block():
        op.execute("CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_path_trgm_live ON images"
                   " USING gin (path gin_trgm_ops) WHERE state = 'live'")
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS idx_path_trgm")


def downgrade():
    from alembic import op
    with op.get_context().autocommit_block():
        op.execute("CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_path_trgm ON images"
                   " USING gin (path gin_trgm_ops)")
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS idx_path_trgm_live")
