"""dash_meta counts resolved authors, not uploader strings (TODO entry 109)

`pg.create` only rebuilds a matview whose columns changed, and this one's
did not - the body did - so it is dropped and rebuilt here. It holds nothing
that is not re-derivable.

Revision ID: 0009
Revises: 0008
"""
revision = "0009"
down_revision = "0008"
branch_labels = depends_on = None


def upgrade():
    from alembic import op
    from pad import pg
    op.execute("DROP MATERIALIZED VIEW IF EXISTS dash_meta")
    op.execute(f"CREATE MATERIALIZED VIEW dash_meta AS {pg.MATVIEWS['dash_meta']}")
    op.execute(f"CREATE UNIQUE INDEX idx_dash_meta ON dash_meta {pg.MATVIEW_KEYS['dash_meta']}")


def downgrade():
    pass
