"""SQLite store. One file, sqlite-vec for embeddings."""
import contextlib
import os
import sqlite3
from pathlib import Path

import sqlite_vec

# The store lives outside the project: 570k image files inside a PyCharm project
# root make the IDE index them and fall over. Override with PAD_STORE.
STORE = Path(os.environ.get("PAD_STORE") or "~/Datasets/PixelArtDatastore").expanduser()
DB_PATH = STORE / "library.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id          INTEGER PRIMARY KEY,
    path        TEXT UNIQUE NOT NULL,
    sha256      TEXT NOT NULL,
    source      TEXT,              -- 'local', 'pixilart', 'hf:<name>', ...
    license     TEXT,
    added_at    REAL NOT NULL,

    -- deterministic features, extracted at ingest
    width       INTEGER NOT NULL,
    height      INTEGER NOT NULL,
    pixel_scale INTEGER NOT NULL,  -- 1 = native, 8 = 8x-upscaled sprite
    n_colors    INTEGER NOT NULL,
    palette     TEXT NOT NULL,     -- json: top colours as hex
    has_alpha   INTEGER NOT NULL,
    alpha_ratio REAL NOT NULL,
    format      TEXT NOT NULL,
    bytes       INTEGER NOT NULL,

    phash       INTEGER NOT NULL,  -- 64-bit, signed
    dhash       INTEGER NOT NULL,

    -- model-extracted, filled in later passes
    style       TEXT,
    perspective TEXT,
    objects     TEXT,              -- json list
    meta        TEXT,              -- json: whatever the source dataset supplied
    group_id    INTEGER REFERENCES groups(id),

    -- filled by the clean stage: the artwork as opposed to the file
    sheet       INTEGER,           -- NULL unexamined, 0 not a sheet, -1 suspected
                                  -- (a grid, but not trusted), n cells cut
    clean_path  TEXT,
    native_w    INTEGER,
    native_h    INTEGER,
    true_colors INTEGER,
    true_palette TEXT,
    was_lossy   INTEGER
);
CREATE INDEX IF NOT EXISTS idx_sha ON images(sha256);
CREATE INDEX IF NOT EXISTS idx_dims ON images(width, height);
-- a sheet's cells, found by the parentage in their meta: `pad split --redo`
-- looks this up once per image it decides not to split
CREATE INDEX IF NOT EXISTS idx_sheet_of ON images(json_extract(meta,'$.sheet_of'));
-- partial indexes over exactly the pipeline's pending sets. They cost nothing
-- to maintain (a row leaves the index when the stage fills its column in) and
-- they shrink towards empty as the backlog clears, so "is there work left"
-- stops being a 400k-row scan and becomes a lookup on a near-empty index.
CREATE INDEX IF NOT EXISTS idx_unclean ON images(id) WHERE clean_path IS NULL;
CREATE INDEX IF NOT EXISTS idx_unfaceted ON images(id) WHERE style IS NULL;

-- one row per (image, captioner): the ensemble keeps every opinion
CREATE TABLE IF NOT EXISTS captions (
    image_id  INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    model     TEXT NOT NULL,
    text      TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (image_id, model)
);
-- the primary key is (image_id, model), so "which images has model X seen"
-- had no index to use and scanned every caption in the table
CREATE INDEX IF NOT EXISTS idx_cap_model ON captions(model, image_id);

CREATE TABLE IF NOT EXISTS groups (
    id   INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,        -- 'animation' | 'sheet' | 'variant'
    size INTEGER NOT NULL
);

-- images that were filtered out before any processing. Not a tombstone: the
-- file is still on disk and the row holds everything needed to put it back, so
-- a rule that turns out to be too aggressive is reversible.
CREATE TABLE IF NOT EXISTS rejects (
    path    TEXT PRIMARY KEY,
    sha256  TEXT,
    source  TEXT,
    reason  TEXT NOT NULL,
    meta    TEXT,
    at      REAL NOT NULL
);

-- per-image colour/structure statistics, for outlier review. One nullable row
-- per image: a row with NULLs means "measured and failed", so it is not retried.
CREATE TABLE IF NOT EXISTS stats (
    image_id     INTEGER PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
    brightness   REAL, contrast REAL, luma_range REAL,
    sat_mean     REAL, sat_std REAL,
    cast_rg      REAL, cast_yb REAL, colorfulness REAL, hue_conc REAL,
    edge_density REAL, entropy REAL, dom_share REAL,
    emb_iso      REAL,   -- filled by `pad outliers --iso`, corpus-wide
    cap_iso      REAL,
    notpix       REAL    -- filled by `pad notpix`: >0 looks unlike pixel art
);

CREATE TABLE IF NOT EXISTS dupes (
    a INTEGER NOT NULL, b INTEGER NOT NULL,
    method TEXT NOT NULL,   -- 'sha256' | 'phash' | 'clip' | 'text'
    score REAL NOT NULL,
    PRIMARY KEY (a, b, method)
);
"""


_schema_done = set()


def connect(path=DB_PATH):
    db = sqlite3.connect(path)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    db.row_factory = sqlite3.Row
    # the pipeline runs in the background while other commands read and write:
    # WAL lets a writer and readers coexist, and the timeout makes a competing
    # writer wait its turn instead of failing outright
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA busy_timeout=60000")
    # NORMAL, not FULL: in WAL that drops the fsync from every commit to the
    # checkpoints only. Every stage here commits per row or per chunk on purpose
    # (short transactions, so the scraper is never locked out), which made the
    # fsync the single largest cost in the cheap stages. The failure it admits
    # is losing the last few commits on a power cut, and every stage is already
    # resumable by construction — it recomputes them.
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("PRAGMA cache_size=-131072")   # 128 MB page cache, not 2 MB
    db.execute("PRAGMA temp_store=MEMORY")    # the NOT IN sets are built here
    # 20 CREATE-IF-NOT-EXISTS statements per connection is real cost when the
    # viewer opens one per query. The schema cannot change under a live process.
    # ...but every ":memory:" connection is its own empty database, so caching
    # on that name hands the second one a db with no tables in it.
    if path == ":memory:" or path not in _schema_done:
        db.executescript(SCHEMA)
        # CREATE IF NOT EXISTS never adds a column to a table that already
        # exists, so columns added after a store was built need this. One line
        # per column, forever; it is cheaper than a migration framework.
        for table, col in (("stats", "notpix REAL"), ("images", "sheet INTEGER")):
            with contextlib.suppress(sqlite3.OperationalError):
                db.execute(f"ALTER TABLE {table} ADD COLUMN {col}")
        # after the ALTERs: an index over a column the store may not have had
        db.execute("CREATE INDEX IF NOT EXISTS idx_unsplit ON images(id)"
                   " WHERE sheet IS NULL")
        _schema_done.add(path)
    return db


def vec_table(db, name, dim):
    """Embedding tables are created on demand — dim depends on the model."""
    db.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS {name} USING vec0("
        f"image_id INTEGER PRIMARY KEY, embedding FLOAT[{dim}])"
    )
