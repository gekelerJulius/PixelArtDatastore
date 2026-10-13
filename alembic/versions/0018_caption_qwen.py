"""images.cap_qwen_at and the `caption-qwen3-vl` stage's pending index

One qwen3-vl call on a scene row, ahead of florence2 and the tagger
(docs/measured/captioners.md § 14hu, § 14hv). The stamp is copied from the
captions `pad caption qwen3-vl` already wrote, so no row is asked twice.

`scene_p` goes onto the rows revision 0017 left out: it copied only where
`attrs` had not answered, because nothing else ordered by it, and this stage
pends on it whatever `attrs` has done. Batched by id with a commit each, as
0017, and the index is built after both copies.

Revision ID: 0018
Revises: 0017
"""
import sqlalchemy as sa

from pad import pg

revision = "0018"
down_revision = "0017"
branch_labels = depends_on = None

STAGE = "caption-qwen3-vl"
NAME = "idx_pend_caption_qwen3_vl_gate2_sc"
STEP = 100_000


def upgrade():
    from alembic import op
    op.execute("SET lock_timeout = '5s'")
    op.execute("ALTER TABLE images ADD COLUMN IF NOT EXISTS cap_qwen_at timestamptz")
    with op.get_context().autocommit_block():
        bind = op.get_bind()
        top = bind.execute(sa.text("SELECT max(id) FROM images")).scalar() or 0
        for lo in range(0, top + 1, STEP):
            span = {"lo": lo, "hi": lo + STEP}
            a = bind.execute(sa.text(
                "UPDATE images i SET cap_qwen_at = c.created_at FROM captions c"
                " WHERE c.image_id = i.id AND c.model = 'qwen3-vl' AND i.cap_qwen_at IS NULL"
                " AND i.id >= :lo AND i.id < :hi"), span).rowcount
            b = bind.execute(sa.text(
                "UPDATE images i SET scene_p = f.conf FROM image_facts f"
                " WHERE f.image_id = i.id AND f.attr = 'bg:scene' AND f.source = 'head'"
                " AND i.id >= :lo AND i.id < :hi AND i.state = 'live' AND i.scene_p IS NULL"),
                span).rowcount
            if lo % (STEP * 10) == 0:
                print(f"  ids to {lo + STEP:,} of {top:,} ({a:,} stamps, {b:,} scene_p in this step)",
                      flush=True)
        op.execute("SET lock_timeout = 0")
        # a cancelled concurrent build leaves an invalid index under the name
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {NAME}")
        op.execute(pg._pend_index(STAGE, pg.PENDING[STAGE]).replace(
            "CREATE INDEX", "CREATE INDEX CONCURRENTLY", 1))


def downgrade():
    from alembic import op
    with op.get_context().autocommit_block():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {NAME}")
    op.execute("ALTER TABLE images DROP COLUMN IF EXISTS cap_qwen_at")
