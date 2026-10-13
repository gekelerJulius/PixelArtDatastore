"""images.scene_p, and the LLM stages' pending indexes keyed on it

Only the scene model reads a paragraph, so `artist-focus` and `attrs` work
likeliest scene first (docs/measured/captioners.md § 14hu). P(scene) is a
`bg:scene` fact and an index key cannot reach into `image_facts`, so it is
copied onto the row; `bg.scene_score` writes both from here on.

The copy is batched by id with a commit each, and only onto rows `attrs` has
not answered: the order of a row that is done is nobody's question, and every
update of `images` writes ~20 index entries. The indexes are built after it
for the same reason. CONCURRENTLY, new name before the old one is dropped, as
0016.

Revision ID: 0017
Revises: 0016
"""
import sqlalchemy as sa

from pad import pg

revision = "0017"
down_revision = "0016"
branch_labels = depends_on = None

OLD = [f"idx_pend_{s.replace('-', '_')}_gate2" for s in pg.SCENE_FIRST]
STEP = 100_000


def upgrade():
    from alembic import op
    op.execute("SET lock_timeout = '5s'")
    op.execute("ALTER TABLE images ADD COLUMN IF NOT EXISTS scene_p double precision")
    with op.get_context().autocommit_block():
        top = op.get_bind().execute(sa.text("SELECT max(id) FROM images")).scalar() or 0
        for lo in range(0, top + 1, STEP):
            n = op.get_bind().execute(sa.text(
                "UPDATE images i SET scene_p = f.conf FROM image_facts f"
                " WHERE f.image_id = i.id AND f.attr = 'bg:scene' AND f.source = 'head'"
                " AND i.id >= :lo AND i.id < :hi AND i.attrs_at IS NULL AND i.state = 'live'"
                " AND i.scene_p IS DISTINCT FROM f.conf"), {"lo": lo, "hi": lo + STEP}).rowcount
            if lo % (STEP * 10) == 0:
                print(f"  scene_p: ids to {lo + STEP:,} of {top:,} ({n:,} in this step)", flush=True)
        # the 5s is for the ALTER; a concurrent build waits out every open
        # transaction by design, and under it one idle probe cancelled the build
        op.execute("SET lock_timeout = 0")
        for s, old in zip(pg.SCENE_FIRST, OLD):
            # a cancelled concurrent build leaves an invalid index under the
            # name, and IF NOT EXISTS then skips it for good: it happened here
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {old}_sc")
            op.execute(pg._pend_index(s, pg.PENDING[s]).replace(
                "CREATE INDEX", "CREATE INDEX CONCURRENTLY", 1))
        for name in OLD:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name}")


def downgrade():
    from alembic import op
    with op.get_context().autocommit_block():
        for s, name in zip(pg.SCENE_FIRST, OLD):
            op.execute(f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {name} ON images (id)"
                       f" WHERE {pg.LIVE} AND {pg.PENDING[s]} AND {pg.gate_sql()}")
        for name in OLD:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name}_sc")
    op.execute("SET lock_timeout = '5s'")
    op.drop_column("images", "scene_p")
