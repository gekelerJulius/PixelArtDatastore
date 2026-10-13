"""the `suspects` stage's pending index goes

The stage left `pipeline.STAGES` on 2026-10-09 (docs/measured/throughput.md
§ 14hp) and nothing stamps `tier_at` any more, so its partial index held every
arrival since and could only grow: 184 MB over 860,457 live rows on 2026-10-13.
The `tier` and `tier_at` columns stay as what v38 last wrote (todo/done/136).

Revision ID: 0020
Revises: 0019
"""

revision = "0020"
down_revision = "0019"
branch_labels = depends_on = None

NAME = "idx_pend_suspects"


def upgrade():
    from alembic import op
    with op.get_context().autocommit_block():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {NAME}")


def downgrade():
    # the predicate is spelled out: `pg.PENDING` no longer has it
    from alembic import op
    with op.get_context().autocommit_block():
        op.execute(
            f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {NAME} ON images (id)"
            " WHERE state = 'live' AND shape_sha IS NOT NULL AND embedded_at IS NOT NULL"
            " AND measured_at IS NOT NULL AND tier_at IS NULL")
