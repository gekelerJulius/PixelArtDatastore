"""images.palette_at: the stamp `pad palette` writes (TODO entry 58)

One nullable timestamp, so ADD COLUMN is a catalogue change and no rewrite -
but it takes ACCESS EXCLUSIVE on `images` for that instant and queues behind
any open transaction, which is 0003's lesson and 0004's answer: short
lock_timeout, retry until it lands in a gap. `images` is written by the
scrapers and four pipeline lanes, so the gap is what is being waited for.

The stamp is the pending set, not an anti-join on `image_facts`: 3.05%
[0.0259, 0.0356] of the gated corpus clears the 90% bar at tolerance 12
(probes/palette_match.py), so three quarters of the rows a pass scans can
never be tagged, and a `NOT EXISTS` over the facts would re-scan them on every
run. No index: the pass is a keyset walk by id, and `EXPLAIN` is the check
before any index is built.

Revision ID: 0015
Revises: 0014
"""
import sqlalchemy as sa

revision = "0015"
down_revision = "0014"
branch_labels = depends_on = None


def upgrade():
    from alembic import op
    op.execute("SET lock_timeout = '5s'")
    op.add_column("images", sa.Column("palette_at", sa.DateTime(timezone=True)))


def downgrade():
    from alembic import op
    op.execute("SET lock_timeout = '5s'")
    op.drop_column("images", "palette_at")
