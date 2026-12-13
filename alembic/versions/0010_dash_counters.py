"""dash_sources carries the stage counters; dash_captions and dash_shape are new (TODO entry 85)

`pg.create` only rebuilds a matview whose key columns changed, and
dash_sources' key did not, so all three are dropped and rebuilt here. They hold
nothing that is not re-derivable.

Revision ID: 0010
Revises: 0009
"""
revision = "0010"
down_revision = "0009"
branch_labels = depends_on = None


def upgrade():
    from alembic import op
    from pad import pg
    for name in ("dash_sources", "dash_captions", "dash_shape"):
        op.execute(f"DROP MATERIALIZED VIEW IF EXISTS {name}")
        op.execute(f"CREATE MATERIALIZED VIEW {name} AS {pg.MATVIEWS[name]}")
        op.execute(f"CREATE UNIQUE INDEX idx_{name} ON {name} {pg.MATVIEW_KEYS[name]}")


def downgrade():
    pass
