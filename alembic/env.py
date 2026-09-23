"""Alembic, replacing `pad migrate`, db.StaleSchema and the ADDED_COLUMNS list.

The target metadata is pad/pg.py's, so `alembic revision --autogenerate` sees a
column the moment it is added there - which is the whole reason that list and
its schema hash existed.
"""
from alembic import context

from pad import pg

target_metadata = pg.meta


def run_migrations_online():
    with pg.engine(pg.URL).connect() as conn:
        context.configure(connection=conn, target_metadata=target_metadata,
                          compare_type=True)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    context.configure(url=pg.URL, target_metadata=target_metadata,
                      literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    run_migrations_online()
