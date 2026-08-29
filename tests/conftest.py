"""Shared fixtures.

Two kinds of test live here. Most build their own images and their own
in-memory db, so they run anywhere. A few need the real corpus — the palette
recovery tests are only meaningful against sprites whose true palette is known,
and no synthetic fixture substitutes for 40 real ones. Those take the `db` or
`rows` fixture, which marks them `store` and skips them when there is no store
to read, so `pytest` still passes on a fresh checkout.
"""
import pytest

from pad.db import DB_PATH, connect


@pytest.fixture
def tmp(tmp_path):
    """pytest's per-test scratch directory, under the name these tests use."""
    return tmp_path


@pytest.fixture
def db():
    """A connection to the live image store, or skip."""
    if not DB_PATH.exists():
        pytest.skip(f"no image store at {DB_PATH} (set PAD_STORE)")
    return connect()


@pytest.fixture
def rows(db):
    """40 pixelgpt sprites, whose metadata records the palette they were drawn
    with. Ground truth for the clean stage, and used as nothing else."""
    got = db.execute(
        "SELECT path, meta, pixel_scale FROM images WHERE source='pixelgpt'"
        " AND meta IS NOT NULL ORDER BY id LIMIT 40").fetchall()
    if not got:
        pytest.skip("no pixelgpt rows in the store")
    return got


def pytest_collection_modifyitems(items):
    """Anything asking for the live store is marked `store` automatically, so
    `pytest -m 'not store'` is the offline suite and no test file has to
    remember to say so."""
    for item in items:
        if {"db", "rows"} & set(getattr(item, "fixturenames", ())):
            item.add_marker("store")
