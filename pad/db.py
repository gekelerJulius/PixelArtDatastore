"""The connection to the store. Postgres since the redesign; see pad/pg.py.

`pg.py` owns the schema and Alembic owns migrations, so nothing here builds
DDL any more - `SCHEMA`, `ADDED_COLUMNS`, `StaleSchema` and `pad migrate` all
went with the SQLite file (docs/redesign.md § 9).

What stays is the seam every module already calls: `connect()` hands back an
object with sqlite3's `execute`/`executemany`/`commit` surface and rows that
answer to both `r["path"]` and `r[0]`. That is deliberate and it is not a
pretence that Postgres is SQLite - the query *shapes* changed in this pass and
had to be read one at a time. It is the mechanical half (placeholder style,
row access) held still so the diff is only the half that carries meaning.
"""
import datetime
import functools
import os
import time
from pathlib import Path

import psycopg
import psycopg.rows

# The image files themselves are still a directory tree outside the project:
# 570k files inside a PyCharm project root make the IDE index them and fall
# over. Override with PAD_STORE.
STORE = Path(os.environ.get("PAD_STORE") or "~/Datasets/PixelArtDatastore").expanduser()


def utcnow():
    """The one clock every `*_at` column is stamped with: timestamptz wants an
    aware datetime, and a naive one is read as the server's local time."""
    return datetime.datetime.now(datetime.UTC)


class Row(tuple):
    """A result row by position *and* by name, as `sqlite3.Row` was.

    psycopg offers one or the other. Every caller here does both, often in the
    same function (`for i, in db.execute(...)` beside `r["path"]`), so this is
    cheaper than editing several hundred call sites to pick a side.
    """

    def __new__(cls, values, index):
        r = super().__new__(cls, values)
        r._i = index
        return r

    def __getitem__(self, k):
        return tuple.__getitem__(self, self._i[k] if isinstance(k, str) else k)

    def keys(self):
        return list(self._i)

    def get(self, k, default=None):
        return self[k] if k in self._i else default

    def __contains__(self, k):
        return k in self._i if isinstance(k, str) else tuple.__contains__(self, k)


def _row_factory(cursor):
    index = {d.name: n for n, d in enumerate(cursor.description or ())}
    return lambda values: Row(values, index)


@functools.lru_cache(maxsize=4096)
def _sql(query, has_params):
    """sqlite's `?` to psycopg's `%s`, and `%` doubled when it would be read.

    psycopg only interpolates when parameters are passed, so a bare `LIKE
    '%x'` is safe and one carrying a parameter beside it is not - which is a
    real query here (`variants.recoloured_rejects`).

    A `?` inside a string literal is left alone. There *are* two - the label a
    row with no source carries in `browse_label.AXES` and in `bench.py` - and
    rewriting them produced a query with five placeholders and one parameter,
    which is a failure a long way from its cause. The `%` doubling above is
    deliberately not scoped this way: psycopg reads a `%` inside a literal too.
    """
    if has_params:
        query = query.replace("%", "%%")
    out, lit = [], False
    for ch in query:
        if ch == "'":
            lit = not lit
        out.append("%s" if ch == "?" and not lit else ch)
    return "".join(out)


class Conn:
    """sqlite3.Connection's surface over a psycopg connection."""

    def __init__(self, pg):
        self.pg = pg

    def execute(self, query, params=()):
        return self.pg.execute(_sql(query, bool(params)), params or None)

    def executemany(self, query, seq):
        seq = list(seq)
        cur = self.pg.cursor()
        if seq:
            cur.executemany(_sql(query, True), seq)
        return cur

    def cursor(self, name=None):
        # A name makes it a server-side cursor, which is the only way to read a
        # table larger than memory: psycopg buffers the whole result set
        # otherwise, and `dupes.vectors` reads 15 GB of halfvec.
        return self.pg.cursor(name) if name else self.pg.cursor()

    def commit(self):
        self.pg.commit()

    def rollback(self):
        self.pg.rollback()

    def close(self):
        self.pg.close()

    def __enter__(self):
        return self

    def __exit__(self, *e):
        self.close()

    # A list parameter (`= ANY(?)`) leaves the psycopg connection in a
    # reference cycle, so a dropped one lived until the cyclic GC ran - idle in
    # transaction all the while. One `/label` poll held a snapshot for 10+
    # minutes and revision 0011's CREATE INDEX CONCURRENTLY waited on it. This
    # wrapper is outside the cycle, so it dies on the refcount; a client-side
    # cursor keeps its rows after the close.
    def __del__(self):
        self.pg.close()


def connect(url=None, **_):
    """One connection to the store. `url` overrides PAD_PG, as `path` did."""
    from pgvector.psycopg import register_vector

    from . import pg
    conn = psycopg.connect(url or _dsn(pg.URL), row_factory=_row_factory,
                           autocommit=False)
    # so a `halfvec` comes back as a numpy array and a numpy array can be
    # passed as one. Per connection, because the adapters are per connection.
    register_vector(conn)
    # pgvector's default ef_search of 40 does not answer the question /similar
    # asks. On 6.6M rows it is recall@16 **0.9513** against exact, and a query
    # built from an image's own stored vector does not return that image -
    # the exact nearest neighbour, at distance 0. 400 is **0.9912**, which
    # clears docs/redesign.md's 0.98 gate, at 16.7ms p50 and 55.6ms p95
    # against its 100ms; 800 buys no recall at all and doubles the latency
    # (probes/hnsw_recall.py, 50 queries, 2026-09-19).
    conn.execute("SET hnsw.ef_search = 400")
    # psycopg prepares a statement on its 5th run, and Postgres then swaps in
    # a generic plan that cannot see the parameters. On skewed columns that is
    # ruinous: `retire_family`'s candidate query went 0.7ms -> 1,383ms for a
    # 1200x1200 image, because the generic plan scans every image of that size
    # instead of the id's two edges - a 344k-row retire at ~100/min. Planning
    # each run costs well under a millisecond.
    conn.execute("SET plan_cache_mode = force_custom_plan")
    # ...and commit it, or the connection is `idle in transaction` from the
    # moment it opens. A session-level SET survives the commit, and nothing
    # here wants a transaction yet - but `pad browse` holds one connection for
    # the life of the process, so it held an open snapshot for five hours,
    # which pins autovacuum and makes every CREATE INDEX CONCURRENTLY wait
    # forever (revision 0003 hit exactly that).
    conn.commit()
    return Conn(conn)


def _dsn(url):
    """SQLAlchemy's `postgresql+psycopg://...` is not libpq's. Strip the driver."""
    return url.replace("postgresql+psycopg://", "postgresql://")


def commit_retry(db, write, tries=12):
    """Run one write and commit it, retried on a serialisation failure.

    Under SQLite this absorbed the whole-file lock a migration took, and a
    12h caption pass died twice in one day without it. Postgres has neither
    that lock nor that migration, but it has deadlocks between concurrent
    lanes updating the same rows, which abort one side with the same shape of
    error and the same right answer: sleep and redo the batch. Every stage is
    resumable, so this is not correctness - it is not losing hours of work.
    """
    for attempt in range(tries):
        try:
            out = write()
            db.commit()
            return out
        except (psycopg.errors.DeadlockDetected,
                psycopg.errors.SerializationFailure,
                psycopg.OperationalError):
            if attempt == tries - 1:
                raise
            db.rollback()
            time.sleep(min(2 ** attempt, 60))
