"""image_stats.seam / tile_unit / bbox / fill: the four geometry columns (TODO entry 57)

Four nullable columns with no default, so ADD COLUMN is a catalogue change and
no rewrite - but it still takes ACCESS EXCLUSIVE on `image_stats` for that
instant, and queues behind any transaction open on the table with every reader
behind it: 0003's lesson, and 0004's answer. `image_stats` is written by the
`measure` stage in batches of 64 and read by browse, so the lock_timeout is
short and the upgrade is retried until it lands in a gap.

Nothing is re-pended here, and no index is built. The predicate that says a row
needs measuring is `measured_at IS NULL`; widening it to cover the four columns
re-decodes every live row, which is the pass probes/pixels_geometry.py prices,
and its partial index is the same attended step. This revision only makes the
columns exist, so the stage can write them.

Revision ID: 0014
Revises: 0013
"""
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from pad import geom

revision = "0014"
down_revision = "0013"
branch_labels = depends_on = None

TYPES = {"seam": sa.Float, "tile_unit": sa.Integer, "bbox": JSONB, "fill": sa.Float}


def upgrade():
    from alembic import op
    op.execute("SET lock_timeout = '5s'")
    for c in geom.COLS:
        op.add_column("image_stats", sa.Column(c, TYPES[c]))


def downgrade():
    from alembic import op
    op.execute("SET lock_timeout = '5s'")
    for c in geom.COLS:
        op.drop_column("image_stats", c)
