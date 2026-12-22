"""settings: the duplicate cut a person sets in /pairs (TODO entry 16 part 2)

Revision ID: 0012
Revises: 0011
"""
revision = "0012"
down_revision = "0011"
branch_labels = depends_on = None


def upgrade():
    from alembic import op
    from pad import pg
    pg.settings.create(op.get_bind(), checkfirst=True)


def downgrade():
    from alembic import op
    op.execute("DROP TABLE IF EXISTS settings")
