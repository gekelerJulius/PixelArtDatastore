"""Shared fixtures.

Three kinds of test live here.

Most build their own images and their own throwaway store, and take `store`:
a scratch Postgres database built once per session from `pg.create_all` and
truncated between tests. It replaces `connect(":memory:")`, which Postgres has
no equivalent of - truncating empty tables is cheaper than the DDL anyway, so
this is faster than the thing it replaces. "Offline" still means what CLAUDE.md
says it means: no GPU and no corpus. It does now mean a local Postgres, and
these skip without one rather than failing.

A few need the real corpus - the palette recovery tests are only meaningful
against sprites whose true palette is known, and no synthetic fixture
substitutes for 40 real ones. Those take `db` or `rows`, which marks them
`store` and skips them when there is nothing to read.
"""
import os

# **Before pad is imported.** `pg.URL` is read from the environment once, at
# import, and a module that calls `db.connect()` with no url gets it - so
# without this an offline test reaches the *live* store. Two ways that bites:
# a `variants.group` or an `outliers.scores` in a test runs over 6.6M rows and
# looks like a hang (it did), and a test that writes would write there. It
# could not happen under SQLite, where the default was a file path that no
# test's `:memory:` connection shared.
SCRATCH = os.environ.get("PAD_PG_TEST") or "postgresql://juli@/pad_test"
LIVE = os.environ.get("PAD_PG") or "postgresql+psycopg://juli@/pad"
os.environ["PAD_PG"] = SCRATCH.replace("postgresql://", "postgresql+psycopg://")
# ...and no GPU, the other half of "offline", made true rather than asked of
# each test: with a caption job holding the card, torch cannot even create a
# context, and AdamW.step() asks the CUDA stream about graph capture even when
# every parameter is on the CPU - so `util.device()` answering "cpu" did not
# save test_probe_multitask. A hidden card is one torch never initialises.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
# ...and one thread per pool. The offline suite was 535s, of which 228s was one
# medium round and 98s five LightGBM fits on 300 rows: with the pipeline up
# (load 20 on 20 cores) every OpenMP barrier spins waiting on a descheduled
# sibling, 68 min of CPU for 9 of wall. Capped, the same nine files are 14s.
# LOKY is LightGBM's half: `n_jobs=None` asks loky for the physical core count
# and passes it explicitly, so OMP_NUM_THREADS alone left it at 118s.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import pytest

import _store
from pad import pg
from pad.db import connect


@pytest.fixture
def tmp(tmp_path):
    """pytest's per-test scratch directory, under the name these tests use."""
    return tmp_path


@pytest.fixture(scope="session")
def _scratch():
    """The scratch database, built once. Skips if there is no server."""
    import psycopg
    try:
        admin = psycopg.connect("postgresql://juli@/postgres", autocommit=True)
    except psycopg.OperationalError as e:
        pytest.skip(f"no postgres to test against: {e}")
    with admin:
        if not admin.execute("SELECT 1 FROM pg_database WHERE datname='pad_test'").fetchone():
            admin.execute("CREATE DATABASE pad_test")
    eng = pg.engine(url=SCRATCH.replace("postgresql://", "postgresql+psycopg://"))
    with eng.begin() as c:
        # vectors=False: an HNSW index over an empty table is pure build cost
        # per session and no test measures a plan.
        pg.create_all(c, vectors=False)
    eng.dispose()
    return SCRATCH


@pytest.fixture
def store(_scratch):
    """An empty store. Every table truncated, ids restarted."""
    # through `scratch()`, which first terminates every other backend on the
    # test database: a `scratch()` test leaves its connection idle in a
    # transaction, and a bare TRUNCATE here waited on it forever - the whole
    # suite hung 50 min at test_palette, the first `store` test after
    # test_outliers.
    yield _store.scratch()


@pytest.fixture
def db(monkeypatch):
    """A connection to the live store, or skip.

    And `pg.URL` pointed back at it for the test, because the views open their
    own connections: without this `browse.*` read the scratch database - rows
    the last offline test left behind - and the live tests passed, skipped or
    failed by collection order."""
    import psycopg
    monkeypatch.setattr(pg, "URL", LIVE)
    _store.drop_caches()
    try:
        conn = connect()
    except psycopg.OperationalError as e:
        pytest.skip(f"no live store (set PAD_PG): {e}")
    yield conn
    conn.close()
    _store.drop_caches()     # or the next offline test reads live answers


@pytest.fixture
def rows(db):
    """40 pixelgpt sprites, whose metadata records the palette they were drawn
    with. Ground truth for the clean stage, and used as nothing else."""
    # pixelgpt was retired (2026-09-20) and `pad purge` took a third of its
    # files; the row and its meta stay, so the ground truth is whichever
    # files are still on disk.
    got = [r for r in db.execute(
        "SELECT i.path, s.meta, i.pixel_scale FROM images i"
        " JOIN image_side s ON s.image_id = i.id WHERE i.source='pixelgpt'"
        " AND s.meta IS NOT NULL ORDER BY i.id LIMIT 400")
        if os.path.exists(r["path"])][:40]
    if not got:
        pytest.skip("no pixelgpt rows in the store")
    return got


def pytest_collection_modifyitems(items):
    """Anything asking for the live corpus is marked `store` automatically, so
    a bare `pytest` (pyproject's addopts) is the offline suite and no test file has to
    remember to say so. `store` the *fixture* is a scratch database and is
    deliberately not in this set - it needs no corpus."""
    for item in items:
        if {"db", "rows"} & set(getattr(item, "fixturenames", ())):
            item.add_marker("store")
