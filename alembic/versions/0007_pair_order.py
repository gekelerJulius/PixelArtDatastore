"""pair keys smaller id first, in `pair_verdicts` and the answer log

`dupes.judge` sorts a pair before it writes it, and `dupes.judged` sorts
before it looks one up, but 69 of 309 verdicts (2026-09-03 to 09-17, from
the path-keyed table's conversion) were stored larger id first and 0006 copied
them into `answers` as they were. The queue never found them judged, and a
second look at one would have started a new key instead of re-asking the old
one. No pair is stored both ways round (checked 2026-09-27), so the swap
cannot collide.

Revision ID: 0007
Revises: 0006
"""
revision = "0007"
down_revision = "0006"
branch_labels = depends_on = None


def upgrade():
    from alembic import op
    op.execute("SET lock_timeout = '3s'")
    op.execute("UPDATE pair_verdicts SET a_id = b_id, b_id = a_id WHERE a_id > b_id")
    op.execute("UPDATE answers SET image_id = other_id, other_id = image_id"
               " WHERE task = 'pair' AND image_id > other_id")


def downgrade():
    pass    # which rows were reversed is not recorded, and sorted is not wrong
