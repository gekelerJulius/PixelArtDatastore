"""the `scene` stage's pending index

P(scene) was a manual pass (`pad bg --scene`) and is a `vec` stage on a frozen
head now, pending on `embedded_at IS NOT NULL AND scene_p IS NULL`
(docs/measured/captioners.md § 14hw). No column: the score is its own stamp.

Revision ID: 0019
Revises: 0018
"""
from pad import pg

revision = "0019"
down_revision = "0018"
branch_labels = depends_on = None

NAME = "idx_pend_scene"


def upgrade():
    from alembic import op
    with op.get_context().autocommit_block():
        # a cancelled concurrent build leaves an invalid index under the name
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {NAME}")
        op.execute(pg._pend_index("scene", pg.PENDING["scene"]).replace(
            "CREATE INDEX", "CREATE INDEX CONCURRENTLY", 1))


def downgrade():
    from alembic import op
    with op.get_context().autocommit_block():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {NAME}")
