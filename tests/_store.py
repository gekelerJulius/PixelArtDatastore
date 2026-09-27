"""A throwaway store for a test that builds its own rows.

`scratch()` was what every one of these used, and Postgres has no
equivalent: there is one server and one database per session. `scratch()` hands
back a connection to it with every table empty, which is the same guarantee for
less time than the DDL took - truncating empty tables is microseconds.

It is a module and not a fixture because half the callers are plain helper
functions (`_db(...)`, `store(...)`) that tests call directly, and threading a
fixture through them would be a bigger diff than the thing it tests.
"""
import os

import pytest

from pad import pg
from pad.db import connect

# conftest points PAD_PG here before `pad` is imported, so a module that
# connects on its own reaches this database and never the live one.
URL = os.environ.get("PAD_PG_TEST") or "postgresql://juli@/pad_test"
_built = []
_open = []


def drop_caches():
    """Every process-lifetime cache in the viewer that reads the store.

    They are `lru_cache`d for the life of the process and they read `PAD_PG`,
    which under pytest is this scratch database - so a cache filled by one test
    answers for the next one's freshly truncated store.
    `test_outlier_views_render` was scoring whichever rows the previously
    collected file had left behind, and passed, skipped or failed by collection
    order; it took the `db` fixture, so it read as a test of the live corpus
    and never was one.
    """
    from pad import browse_dash, browse_label, browse_review, browse_util

    for m in (browse_util, browse_review, browse_dash, browse_label):
        for f in vars(m).values():
            if hasattr(f, "cache_clear"):
                f.cache_clear()


def scratch():
    """An empty store, or skip the test if there is no server to build it in."""
    import psycopg

    if not _built:
        try:
            admin = psycopg.connect("postgresql://juli@/postgres", autocommit=True)
        except psycopg.OperationalError as e:
            pytest.skip(f"no postgres to test against: {e}")
        with admin:
            if not admin.execute("SELECT 1 FROM pg_database"
                                 " WHERE datname='pad_test'").fetchone():
                admin.execute("CREATE DATABASE pad_test")
        eng = pg.engine(url=URL.replace("postgresql://", "postgresql+psycopg://"))
        with eng.begin() as c:
            # vectors=False: an HNSW index over an empty table is build cost
            # per session and no test measures a plan.
            pg.create_all(c, vectors=False)
        eng.dispose()
        _built.append(True)
    while _open:
        try:
            _open.pop().close()
        except Exception:
            pass
    db = connect(URL)
    _open.append(db)
    # ...and anything else still attached. A test that failed part-way through
    # a write leaves a connection idle in an aborted transaction holding row
    # locks, and TRUNCATE wants ACCESS EXCLUSIVE, so it waits - forever, on a
    # holder inside this same process. Under SQLite an abandoned `:memory:`
    # connection simply vanished with its database. This is a test database
    # and nothing else may ever be connected to it.
    db.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity"
               " WHERE datname = current_database() AND pid <> pg_backend_pid()")
    names = [r[0] for r in db.execute(
        "SELECT tablename FROM pg_tables WHERE schemaname='public'"
        " AND tablename <> 'alembic_version'")]
    db.execute(f"TRUNCATE {', '.join(names)} RESTART IDENTITY CASCADE")
    # ...and the vector tables back to their declared width: a test that wants
    # 4-d vectors rebuilds them narrow (`vec_table` below) and the next test
    # must not inherit that.
    for name, dim in (("emb_image", pg.DIM), ("emb_text", 1024)):
        vec_table(db, name, dim)
    db.commit()
    drop_caches()
    return db


def vec_table(db, name, dim):
    """The vector table at `dim`. Tests use 4-d vectors; the store uses 1152.

    Under sqlite-vec this was `db.vec_table`, which every caller needed because
    a vec0 table could not be declared up front - the dimension came from the
    model. pgvector's is a column type, so the store's tables are in the schema
    and only a test ever changes their width.
    """
    db.execute(f"DROP TABLE IF EXISTS {name} CASCADE")
    db.execute(f"CREATE TABLE {name} (image_id bigint PRIMARY KEY"
               f" REFERENCES images(id) ON DELETE CASCADE,"
               f" v halfvec({dim}) NOT NULL,"
               f" at timestamptz NOT NULL DEFAULT now())")
    db.commit()


# A timestamp for a test that wants a stage's stamp column set. Passed as a
# parameter, so it cannot be the SQL `now()`.
NOW = __import__("datetime").datetime.now(__import__("datetime").timezone.utc)

# The NOT NULL columns of a row nothing has measured, so a test that cares
# about three columns can write three.
BLANK = dict(sha256="", source="test", added_at="now()", width=8, height=8,
             pixel_scale=1, n_colors=2, has_alpha=False, alpha_ratio=0.0,
             format="PNG", bytes=1, phash=0, dhash=0, n_frames=1)


def add(db, path, **cols):
    """One image row, with whatever columns the test cares about. Returns its id."""
    side = {k: cols.pop(k) for k in ("palette", "true_palette", "meta", "artist_text")
            if k in cols}
    row = BLANK | {"path": str(path)} | cols
    # `added_at` defaults to the server's clock, but a caller that passes one
    # means it - the gate tests turn on which rows predate a deal.
    if row.get("added_at") == "now()":
        row.pop("added_at")
    keys = [k for k in row if k != "added_at"]
    at = "?" if "added_at" in row else "now()"
    sql = (f"INSERT INTO images ({','.join(keys)}, added_at)"
           f" VALUES ({','.join('?' * len(keys))}, {at}) RETURNING id")
    args = [row[k] for k in keys] + ([row["added_at"]] if at == "?" else [])
    id_ = db.execute(sql, args).fetchone()[0]
    if side:
        names = list(side)
        db.execute(f"INSERT INTO image_side (image_id, {','.join(names)})"
                   f" VALUES (?{',?' * len(names)})", [id_, *side.values()])
    return id_


def fact(db, id_, attr, value, source="attrs"):
    """One `image_facts` row. The facets left `images` in the redesign, so a
    test that used to set a column now writes one of these."""
    db.execute("INSERT INTO image_facts (image_id, attr, source, value, at)"
               " VALUES (?, ?, ?, ?, now())"
               " ON CONFLICT (image_id, attr, source) DO UPDATE"
               " SET value = EXCLUDED.value", (id_, attr, source, value))


def probe(db, *rows):
    """`image_probes`-shaped rows, written where that table went.

    The redesign folded `image_probes` and `attributes` into `image_facts`,
    which keeps the model as `source` ('probe:<model>') rather than as a column
    of its own. `suspects._fact` is the one translation and this is it applied
    to a test's literal - (image_id, attr, value, conf, model, at), with `at`
    as the epoch seconds these tests were written against.
    """
    import datetime

    from pad import pg
    from pad.suspects import _fact

    def at(t):
        return (datetime.datetime.fromtimestamp(t, datetime.timezone.utc)
                if isinstance(t, (int, float)) else t)

    db.executemany(pg.FACT, [_fact(*r[:5], at(r[5])) for r in rows])
