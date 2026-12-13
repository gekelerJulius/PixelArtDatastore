"""`noun-tags` replaces `caption-wd-tagger`, and `artist-focus` stops waiting on it

`content_tags`' tag arm comes from the noun head off the stored vector now
(`nouns.tag_run`, stamped `nountag_at`), and the tagger left `pipeline.STAGES`
(todo/done/143, docs/measured/captioners.md § 14jd). `artist-focus` pended on
`cap_wd_at IS NOT NULL`, an ordering left from `attrs`; nothing stamps that
column any more, so the clause goes from its partial index.

The new `artist-focus` index is built under a temporary name, the old one
dropped and the new one renamed, so the stage is never without one (0016's
reason).

Revision ID: 0021
Revises: 0020
"""
from pad import pg

revision = "0021"
down_revision = "0020"
branch_labels = depends_on = None

FOCUS = "idx_pend_artist_focus_gate2_sc"
TMP = FOCUS + "_new"
TAGS = "idx_pend_noun_tags"
OLD_FOCUS = ("has_meta AND focus_at IS NULL AND cap_wd_at IS NOT NULL")


def _concurrent(stmt, name=None, new=None):
    stmt = stmt.replace("CREATE INDEX", "CREATE INDEX CONCURRENTLY", 1)
    return stmt.replace(f" {name} ON", f" {new} ON", 1) if name else stmt


def upgrade():
    from alembic import op
    op.execute("ALTER TABLE images ADD COLUMN IF NOT EXISTS nountag_at timestamptz")
    with op.get_context().autocommit_block():
        # a cancelled concurrent build leaves an invalid index under the name
        for n in (TAGS, TMP):
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {n}")
        op.execute(_concurrent(pg._pend_index("noun-tags", pg.PENDING["noun-tags"])))
        op.execute(_concurrent(pg._pend_index("artist-focus", pg.PENDING["artist-focus"]),
                               FOCUS, TMP))
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {FOCUS}")
        op.execute(f"ALTER INDEX {TMP} RENAME TO {FOCUS}")


def downgrade():
    from alembic import op
    with op.get_context().autocommit_block():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {TAGS}")
        op.execute(_concurrent(pg._pend_index("artist-focus", OLD_FOCUS), FOCUS, TMP))
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {FOCUS}")
        op.execute(f"ALTER INDEX {TMP} RENAME TO {FOCUS}")
    op.execute("ALTER TABLE images DROP COLUMN IF EXISTS nountag_at")
