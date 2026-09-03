import io
import sqlite3
import urllib.error

import pytest

from pad import util


def _502():
    return urllib.error.HTTPError("http://x", 502, "Bad Gateway", {}, None)


def test_urlopen_retry_survives_a_502(monkeypatch):
    """One 502 is llama-swap loading or restarting a model, not an outage."""
    calls = []
    monkeypatch.setattr(util.time, "sleep", lambda s: calls.append(s))
    answers = [_502(), io.BytesIO(b"ok")]

    def fake(req, timeout=None):
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    monkeypatch.setattr(util.urllib.request, "urlopen", fake)
    assert util.urlopen_retry("req") == b"ok"
    assert calls == [120]


def test_urlopen_retry_gives_up(monkeypatch):
    """A real outage still raises, so the row stays pending."""
    monkeypatch.setattr(util.time, "sleep", lambda s: None)
    monkeypatch.setattr(util.urllib.request, "urlopen",
                        lambda req, timeout=None: (_ for _ in ()).throw(_502()))
    with pytest.raises(urllib.error.HTTPError):
        util.urlopen_retry("req")


def test_urlopen_retry_does_not_retry_other_errors(monkeypatch):
    """A 400 is an answer; retrying it wastes two minutes to be told again."""
    err = urllib.error.HTTPError("http://x", 400, "Bad Request", {}, None)
    monkeypatch.setattr(util.time, "sleep", lambda s: pytest.fail("slept on a 400"))
    monkeypatch.setattr(util.urllib.request, "urlopen",
                        lambda req, timeout=None: (_ for _ in ()).throw(err))
    with pytest.raises(urllib.error.HTTPError):
        util.urlopen_retry("req")


def test_commit_retry_survives_a_locked_db(monkeypatch):
    """A concurrent migration holds the exclusive lock past busy_timeout; the
    write is retried rather than killing hours of a resumable pass."""
    import sqlite3

    from pad import db as dbmod

    monkeypatch.setattr(dbmod.time, "sleep", lambda s: None)
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE t (x)")
    tries = []

    def write():
        tries.append(1)
        if len(tries) < 3:
            raise sqlite3.OperationalError("database is locked")
        conn.execute("INSERT INTO t VALUES (1)")

    dbmod.commit_retry(conn, write)
    assert len(tries) == 3
    assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 1


def test_commit_retry_gives_up(monkeypatch):
    import sqlite3

    from pad import db as dbmod

    monkeypatch.setattr(dbmod.time, "sleep", lambda s: None)
    conn = sqlite3.connect(":memory:")

    def write():
        raise sqlite3.OperationalError("database is locked")

    with pytest.raises(sqlite3.OperationalError):
        dbmod.commit_retry(conn, write)


def test_a_stale_store_is_refused_not_migrated(tmp_path):
    """connect() builds a new file but never rebuilds an old one behind your back.

    The regression this guards is the one that killed two caption passes: the
    DDL is a write, so migrating inside connect() meant any process starting
    after an edit to db.py took the lock away from whatever was running.
    """
    from pad import db as dbmod

    path = tmp_path / "s.db"
    dbmod.connect(path).close()                     # fresh: built, no complaint
    dbmod._schema_done.discard(path)                # a *different* process now
    with sqlite3.connect(path) as raw:
        raw.execute("PRAGMA user_version=1")        # ...and db.py has moved on
    with pytest.raises(dbmod.StaleSchema):
        dbmod.connect(path)
    dbmod.connect(path, migrate=True).close()       # `pad migrate` is the way up
    dbmod._schema_done.discard(path)
    dbmod.connect(path).close()


def test_captions_spool_survives_a_locked_store(tmp_path):
    """The captioner keeps working while another stage holds the write lock.

    An image is ~1.2s of card and `pad variants` holds the lock for minutes, so
    the pass must not sleep through that. Spooled rows also count as done, or a
    restart would caption them a second time.
    """
    from pad import caption, db as dbmod

    path = tmp_path / "c.db"
    store = dbmod.connect(path)
    store.execute("INSERT INTO images (id, path, sha256, added_at, width, height,"
                  " pixel_scale, n_colors, palette, has_alpha, alpha_ratio, format,"
                  " bytes, phash, dhash) VALUES"
                  " (1,'a.png','x',0,8,8,1,2,'[]',0,0,'png',1,0,0)")
    store.commit()
    drain = caption.spool(store)

    other = sqlite3.connect(path)          # somebody else is mid-transaction
    other.execute("BEGIN IMMEDIATE")

    store.execute("INSERT INTO spool.captions VALUES (1, 'm', 'hello', 0.0)")
    store.commit()
    drain()                                 # best-effort: gives up, keeps them
    assert store.execute("SELECT count(*) FROM captions").fetchone()[0] == 0
    assert store.execute("SELECT count(*) FROM spool.captions").fetchone()[0] == 1
    assert not list(caption.run(store, "m", where="1"))   # already captioned

    other.rollback()
    drain()
    assert store.execute("SELECT text FROM captions").fetchone()[0] == "hello"
    assert store.execute("SELECT count(*) FROM spool.captions").fetchone()[0] == 0
