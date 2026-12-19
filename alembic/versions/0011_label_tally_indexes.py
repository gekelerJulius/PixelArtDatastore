"""three indexes for /label: its tally and its card decks (entry 85's follow-up, § 14gs)

CONCURRENTLY in an autocommit block, as 0003: `images` and `image_facts` are
written by every lane. The first two are small (5.5k and 124k rows); the third
covers all 71M facts but by attr alone, which btree deduplicates.

Revision ID: 0011
Revises: 0010
"""
revision = "0011"
down_revision = "0010"
branch_labels = depends_on = None

NAMES = ("idx_human_medium", "idx_facts_human", "idx_facts_attr_only")


def upgrade():
    from alembic import op
    from pad import pg
    with op.get_context().autocommit_block():
        for stmt in pg.INDEXES:
            if any(f" {n} " in stmt for n in NAMES):
                op.execute(stmt.replace("CREATE INDEX", "CREATE INDEX CONCURRENTLY", 1))


def downgrade():
    from alembic import op
    with op.get_context().autocommit_block():
        for n in NAMES:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {n}")
