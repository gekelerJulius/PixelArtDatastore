"""image_stats.snow: the share of opaque tiles that are random noise (pad/snow.py)

A nullable column on `image_stats`, not `images`: a catalogue change with no
rewrite, and nothing but the `measure` stage and browse read the table. The
short lock_timeout is 0004's lesson; retry it until it lands in a gap.

Revision ID: 0005
Revises: 0004
"""
import sqlalchemy as sa

revision = "0005"
down_revision = "0004"
branch_labels = depends_on = None


def upgrade():
    from alembic import op
    op.execute("SET lock_timeout = '3s'")
    op.add_column("image_stats", sa.Column("snow", sa.Float))


def downgrade():
    from alembic import op
    op.drop_column("image_stats", "snow")
