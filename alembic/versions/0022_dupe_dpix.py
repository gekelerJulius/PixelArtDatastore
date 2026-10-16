"""`dupe_edges.relation` loses its float: `moved 0.017` -> 'moved' + `dpix`

`variants.audit` wrote the undecided pairs' pixel-change share into the
relation string, so the column held 940 distinct values on 132,873 edges and
"moved by less than x" was a string parse (todo/done/135). The number moves to
its own column. The upgrade checks that the per-thousandth counts are the
same before and after, and refuses to commit if they are not.

Revision ID: 0022
Revises: 0021
"""
revision = "0022"
down_revision = "0021"
branch_labels = depends_on = None

BEFORE = ("SELECT substr(relation, 7), count(*) FROM dupe_edges"
          " WHERE relation LIKE 'moved %' GROUP BY 1")
AFTER = ("SELECT to_char(dpix, 'FM0.000'), count(*) FROM dupe_edges"
         " WHERE relation = 'moved' GROUP BY 1")


def upgrade():
    import sqlalchemy as sa
    from alembic import op
    conn = op.get_bind()
    op.execute("ALTER TABLE dupe_edges ADD COLUMN IF NOT EXISTS dpix double precision")
    before = dict(conn.execute(sa.text(BEFORE)).fetchall())
    op.execute("UPDATE dupe_edges SET dpix = substr(relation, 7)::float, relation = 'moved'"
               " WHERE relation LIKE 'moved %'")
    after = dict(conn.execute(sa.text(AFTER)).fetchall())
    if before != after:
        raise RuntimeError(f"per-distance counts moved: {len(before)} values before,"
                           f" {len(after)} after")
    print(f"dupe_edges: {sum(after.values()):,} moved edges over {len(after)} distances")


def downgrade():
    from alembic import op
    op.execute("UPDATE dupe_edges SET relation = 'moved ' || to_char(dpix, 'FM0.000')"
               " WHERE relation = 'moved'")
    op.execute("ALTER TABLE dupe_edges DROP COLUMN IF EXISTS dpix")
