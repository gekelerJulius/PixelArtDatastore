"""dupe_edges: the hash's score and the embedder's cosine are two columns

The ETL merged `dupes.score` and `dupes.cos` into one column with
`coalesce(cos, score)`. Both are similarities in [0, 1] so nothing looked
wrong, and it emptied `dupes.veto`'s pending set - which is `cos IS NULL` -
so no hash-proposed pair would ever have been shown to the embedder again.

`score` comes back, and for the two hash origins the loaded value moves into
it: for those rows it *is* the hash's number wherever veto had not run, and
where veto had run the cosine is one matmul to recompute. `arrival`, `dedupe`
and `veto` rows were written by the embedder in the first place and keep
theirs in `cos`.

Revision ID: 0002
Revises: 0001
"""
import sqlalchemy as sa

revision = "0002"
down_revision = "0001"
branch_labels = depends_on = None


def upgrade():
    from alembic import op
    op.add_column("dupe_edges", sa.Column("score", sa.Float))
    op.execute("UPDATE dupe_edges SET score = cos, cos = NULL"
               " WHERE origin IN ('dhash', 'phash')")


def downgrade():
    from alembic import op
    op.execute("UPDATE dupe_edges SET cos = coalesce(cos, score)")
    op.drop_column("dupe_edges", "score")
