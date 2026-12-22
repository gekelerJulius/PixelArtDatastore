"""images.reject_p / reject_at: the arrival reject gate's stage (TODO entry 96)

Two nullable columns, so ADD COLUMN is a catalogue change and no rewrite - but
it still takes ACCESS EXCLUSIVE on `images` for that instant, and queues behind
any open transaction while every reader queues behind it (0003's lesson). Stop
the pipeline and restart browse first, and expect a scraper to be holding
`images` anyway: they sit idle in transaction for a minute at a time, so the
lock_timeout is short and the upgrade is retried until it lands in a gap (it
took three tries, 2026-09-23). The pending index is CONCURRENTLY, and
starts out covering every live embedded row, since none has been scored.

Revision ID: 0004
Revises: 0003
"""
import sqlalchemy as sa

from pad import pg

revision = "0004"
down_revision = "0003"
branch_labels = depends_on = None


def upgrade():
    from alembic import op
    op.execute("SET lock_timeout = '3s'")
    op.add_column("images", sa.Column("reject_p", sa.Float))
    op.add_column("images", sa.Column("reject_at", sa.DateTime(timezone=True)))
    with op.get_context().autocommit_block():
        op.execute(pg._pend_index("reject", pg.PENDING["reject"]).replace(
            "CREATE INDEX", "CREATE INDEX CONCURRENTLY", 1))


def downgrade():
    from alembic import op
    with op.get_context().autocommit_block():
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS idx_pend_reject")
    op.drop_column("images", "reject_at")
    op.drop_column("images", "reject_p")
