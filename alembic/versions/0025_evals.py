"""evals: the standing eval of every stored head (todo/done/151)

Revision ID: 0025
Revises: 0024
"""
revision = "0025"
down_revision = "0024"
branch_labels = depends_on = None


def upgrade():
    from alembic import op
    from pad import pg
    pg.evals.create(op.get_bind(), checkfirst=True)


def downgrade():
    from alembic import op
    op.execute("DROP TABLE IF EXISTS evals")
