"""image_author and author_alias: one resolved author per image (TODO entry 109)

Two new tables, so no lock on anything that exists. They start empty;
`pad authors` fills `image_author` and is the only writer.

Revision ID: 0008
Revises: 0007
"""
revision = "0008"
down_revision = "0007"
branch_labels = depends_on = None


def upgrade():
    from alembic import op
    from pad import pg
    pg.image_author.create(op.get_bind())
    pg.author_alias.create(op.get_bind())


def downgrade():
    from alembic import op
    op.drop_table("author_alias")
    op.drop_table("image_author")
