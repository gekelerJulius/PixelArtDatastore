"""SQLite store. One file, sqlite-vec for embeddings."""
import contextlib
import os
import sqlite3
import time
import zlib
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
    -- facets, written by attrs.run. Every one of them is nullable and every
    -- enum carries an explicit escape hatch ('unclear', 'not applicable'):
    -- a sprite of a sword has no time of day and no terrain, and a model made
    -- to pick one anyway invents it. See docs/generation.md - these are the
    -- conditioning prefix a generator trains on, so a confident wrong value
    -- is worse here than a missing one.
    style       TEXT,              -- free text, e.g. '8-bit RPG sprite'
    medium      TEXT,              -- coarse class: is this even pixel art?
    perspective TEXT,
    time_of_day TEXT,
    setting     TEXT,              -- terrain / environment
    mood        TEXT,              -- short free-text vibe
    objects     TEXT,              -- json list: everything depicted
    -- the same things split by visual role. Deliberately NOT hero/enemy:
    -- nothing in an image says whether a goblin is an ally, so that stays a
    -- prompt-time slot the game state fills, mapped onto `characters`.
    characters  TEXT,              -- json list: living beings
    items       TEXT,              -- json list: portable objects, equipment
    scenery     TEXT,              -- json list: terrain, architecture, props
    meta        TEXT,              -- json: whatever the source dataset supplied
    artist_text TEXT,              -- meta's text with everything that is not about
                                  -- the artwork removed (attrs.focus). "" = asked,
                                  -- the post said nothing about the image.
    group_id    INTEGER REFERENCES groups(id),

    -- filled by the clean stage: the artwork as opposed to the file
    sheet       INTEGER,           -- NULL unexamined, 0 not a sheet, -1 suspected
                                  -- (a grid, but not trusted), n cells cut
    -- frames in the original container: 1 still, n animated, NULL not looked at
    -- yet. From `path`, never `clean_path`: `clean` writes one frame and the
    -- count is a fact about the file that arrived. Nothing else knew which rows
    -- are animations - `cmd_group`'s `animation` group had written 0 rows ever -
    -- and 48% of our bytes are GIF (docs/measured/bookkeeping.md § 14dv).
    n_frames    INTEGER,
    clean_path  TEXT,
    native_w    INTEGER,
    native_h    INTEGER,
    true_colors INTEGER,
    true_palette TEXT,
    was_lossy   INTEGER,
    -- what a human said this image *is*, from /label's class chips. Beside
    -- `medium` and not replacing it: the pair is the only way to measure how
    -- often attrs' guess is right, and attrs is handed this one as a fact when
    -- it exists. Nothing is retired for the value it holds - a photograph in a
    -- pixel art corpus is a labelled photograph, not a mistake to delete.
    human_medium TEXT,
    -- `variants.signature`: the pixels, and the pixels canonicalised to a
    -- colour-index image. Equal pix_sha is a copy, equal shape_sha is a copy
    -- or a recolour - an equivalence relation, so the families come out of a
    -- GROUP BY instead of a walk over `dupes`. "" means the file would not
    -- decode, which has to be distinguishable from "not looked at yet" or the
    -- row never leaves the pending set.
    pix_sha     TEXT,
    shape_sha   TEXT,
    -- a second group membership, beside `group_id`. A cell cut from a sheet
    -- already belongs to that sheet and can be a recolour of another sheet's
    -- cell at the same time; one column for both relations loses one of them.
    variant_id  INTEGER REFERENCES groups(id)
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
-- `idx_unfaceted` was here, on `style IS NULL`. It is in DROPPED below: the
-- facet half of `attrs` has been paused since § 12d, so that predicate is true
-- of all but 3,209 rows and the "partial" index was the whole table.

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

-- One human verdict per (image, proposal): did this captioner name the
-- subject of this image? The direct form of what `bench.subject_hit` estimates
-- through a word-match against a written label - one keystroke per *wrong*
-- caption instead of a phrase per image, and immune to the length effect that
-- forced BUDGET. `model` is a captioner, 'title' for the author's own words,
-- or 'is_pixel_art' (ok=0: a human says this is not pixel art - entry 13 wants
-- a few hundred of those, and retiring them instead would cost the id and the
-- embedding that a precision measurement needs).
CREATE TABLE IF NOT EXISTS verdicts (
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    model    TEXT NOT NULL,
    ok       INTEGER NOT NULL,
    at       REAL NOT NULL,
    PRIMARY KEY (image_id, model)
);

-- One human answer per (image, attribute): the answer key the SEEN attributes
-- in `facets.ASKED` are scored against. `verdicts` cannot hold this - it is
-- (image, model, ok), a binary judgement about a proposal, and "which of five
-- viewpoints" is neither binary nor about a proposal. Every instrument that
-- claims an attribute (a probe on the stored embedding, one on wd-tagger's
-- tags, the VLM) is scored against these rows and against each other; nothing
-- in this corpus had an answer key for an attribute before, which is why
-- `attrs` ran for months emitting fields nobody could check.
CREATE TABLE IF NOT EXISTS attributes (
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    attr     TEXT NOT NULL,
    value    TEXT NOT NULL,
    at       REAL NOT NULL,
    PRIMARY KEY (image_id, attr)
);

-- What an *instrument* claims about a SEEN attribute, one row per (image,
-- attr). Deliberately not `attributes`: that table is the human answer key a
-- probe is scored against, and writing a prediction into it would make the
-- next fit train on its own output. `probe.key()` reads `attributes` whole.
--
-- A declined answer is an absent row, not a NULL value. `facets.probe` writes
-- only above its operating point (docs/measured/attributes.md § 14af: the alternative to
-- a wrong conditioning token is no token), so "no row" and "abstained" are the
-- same statement and neither needs storing.
CREATE TABLE IF NOT EXISTS image_probes (
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    attr     TEXT NOT NULL,
    value    TEXT NOT NULL,
    conf     REAL NOT NULL,   -- the fitted probability, for a later re-cut
    model    TEXT NOT NULL,   -- which vectors answered: 'siglip2', 'naflex'
    at       REAL NOT NULL,
    PRIMARY KEY (image_id, attr)
);

-- One human verdict per *pair*: what relation are these two images in?
-- Keyed by path and not by id, which is the whole point: half the pairs worth
-- judging have one side in `rejects`, where there is no id any more, and a
-- verdict has to survive both a retirement and a `pad restore`. `images.path`
-- is UNIQUE and `rejects.path` is the primary key, so a path names one image
-- either way. Lower path first, so a pair is one row however it is asked for.
--
-- `kind` is one of 'copy' | 'recolour' | 'frame' | 'different'. Its job is to
-- score the exact classifier in variants.py rather than to set a threshold:
-- 'copy' and 'recolour' are provable, so a disagreement there is a bug, and
-- 'frame' vs 'different' has no test at all, so those two are what the labels
-- are actually for.
CREATE TABLE IF NOT EXISTS pair_verdicts (
    a    TEXT NOT NULL,
    b    TEXT NOT NULL,
    kind TEXT NOT NULL,
    auto TEXT,                 -- what variants.relation() said at the time
    at   REAL NOT NULL,
    PRIMARY KEY (a, b)
);

-- "This image is (suspected to be) a duplicate of that one", by path, for
-- pair_verdicts' reason and a harder one: `ingest.restore` re-adds a file under
-- a *new* id, and the `rejects` row it deletes is the only place the keeper was
-- named - § 14ca's restore lost 12,930 edges that way. Nothing is retired on
-- these (TODO entry 16): every stage runner orders on them (`dupes.last`), so a
-- duplicate is worked after the originals instead of being decided away on a
-- cosine that retired a third of its 417,268 wrongly (docs/measured/duplicates.md § 14by).
CREATE TABLE IF NOT EXISTS dupe_edges (
    path      TEXT NOT NULL,     -- the duplicate: retired, or worked last
    keeper_id INTEGER NOT NULL,  -- the id that kept its place, as it was then
    keeper    TEXT,              -- that image's path; NULL once no store names the id
    relation  TEXT,              -- 'copy' | 'recolour' | variants.audit's 'moved ...'
    -- today's cosine, once both sides have a vector (`dupes.rescore`). NULL
    -- means the pair has never been scored on the pixels on disk, which is not
    -- the same as scoring below the cut - see `dupes.last`.
    cos       REAL,
    origin    TEXT NOT NULL,     -- 'dedupe' (the 2026-08-31 pass) | 'apply' | 'veto'
    at        REAL NOT NULL,
    PRIMARY KEY (path, keeper_id)
);

CREATE TABLE IF NOT EXISTS groups (
    id   INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,        -- 'animation' | 'sheet' | 'variant' | 'copy'
    size INTEGER NOT NULL,
    -- the member expensive stages actually run on. The others inherit what is
    -- provably independent of colour through the `image_facets` view; see
    -- variants.SHARED for which columns those are and why the rest are not.
    rep  INTEGER REFERENCES images(id)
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
    at      REAL NOT NULL,
    -- `variants.audit`: for a 'duplicate of <id>' row, what this file actually
    -- is to the image that displaced it. The retirement was decided by a
    -- cosine that cannot tell a copy from a recolour, so this is the only way
    -- to know what the rule took. NULL = not audited, '' = the file or its
    -- keeper is gone, so the question cannot be answered and the row must
    -- still leave the pending set.
    relation TEXT
);

-- The image vector of a row that has been retired. `ingest.retire` writes it
-- here immediately before `embed.forget` drops every live vector it owns,
-- because a reject is the only place a reject classifier's positive class can
-- come from and `forget` had already destroyed 4,592 of 5,110 labelled cards'
-- (docs/measured/pixels-and-sheets.md § 14co). The 22 outlier scalars survive in the
-- suspects snapshot, which is why `suspects.fit` still works; the 1152-d
-- vector did not, so the loop could refit its own instrument forever and never
-- upgrade to a richer representation on anything it had already rejected.
--
-- Deliberately NOT `emb_image`, and deliberately not a vec0 table.
-- `dupes.vectors()` loads emb_image with no join to `images`, so
-- `outliers.isolation` (which writes the `emb_iso` this rule itself reads),
-- `dupes.veto`/`rescore`/`semantic`, `finetune` and browse's `/similar` and
-- KPI would all silently begin scoring retired images - a retired image would
-- become its own nearest neighbour forever, which is the failure
-- `notpix.like_rejects` already documents. A plain table is outside
-- `embed.forget`'s IMAGE_MODELS set, so nothing that exists changes behaviour
-- by its arrival.
CREATE TABLE IF NOT EXISTS emb_retired (
    -- no REFERENCES: the images row is gone by construction, which is the
    -- whole point of the table
    image_id  INTEGER PRIMARY KEY,
    embedding BLOB NOT NULL,   -- float32, byte-for-byte as emb_image stored it
    at        REAL NOT NULL
);

-- every url the scraper has already considered, so a re-run resumes instead of
-- re-downloading. Here rather than in scrape.py, where it was created on the
-- first harvest() call: `pad status` counts it on a store that has never
-- scraped, and a dashboard must not fall over on an empty corpus.
-- err is a failed download's kind (a status code, or the exception's class),
-- item the walk's own record of it and tries how often it was asked, so
-- `pad scrape retry` can re-ask a timeout with its title a day later.
CREATE TABLE IF NOT EXISTS seen (
    url TEXT PRIMARY KEY, source TEXT, image_id INTEGER, at REAL,
    err TEXT, item TEXT, tries INTEGER);

-- per-image colour/structure statistics, for outlier review. One nullable row
-- per image: a row with NULLs means "measured and failed", so it is not retried.
CREATE TABLE IF NOT EXISTS stats (
    image_id     INTEGER PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
    brightness   REAL, contrast REAL, luma_range REAL,
    sat_mean     REAL, sat_std REAL,
    cast_rg      REAL, cast_yb REAL, colorfulness REAL, hue_conc REAL,
    edge_density REAL, entropy REAL, dom_share REAL,
    noise        REAL,   -- median |pixel - its own 3x3 median|; a grain overlay
    emb_iso      REAL,   -- filled by `pad outliers --iso`, corpus-wide
    cap_iso      REAL,
    notpix       REAL,   -- filled by `pad notpix`: >0 looks unlike pixel art
    dither       REAL,   -- filled by the `dither` stage; -1 = could not decode
    aa           REAL    -- filled by the `aa` stage; low = hard pixels. -1 = no decode
);

CREATE TABLE IF NOT EXISTS dupes (
    a INTEGER NOT NULL, b INTEGER NOT NULL,
    method TEXT NOT NULL,   -- 'sha256' | 'phash' | 'clip' | 'text'
    score REAL NOT NULL,
    -- SigLIP2 cosine for the same pair, filled by `pad dupes --veto`. A hash
    -- distance alone does not survive this corpus: 1.2M images share 542k
    -- distinct phashes, so even distance 0 is 12.9M pairs and the 7-8 bit band
    -- has the cosine of two images picked at random. NULL = not scored yet, -2 = one
    -- side had no embedding.
    cos REAL,
    PRIMARY KEY (a, b, method)
);
-- the browser pages one method ordered by score, which the (a, b, method) key
-- cannot serve: it sorted every row of the method to show twenty of them, and
-- the hash methods store one row per pair now rather than one per group.
CREATE INDEX IF NOT EXISTS idx_dupes_rank ON dupes(method, score, a);
-- the review page filters on the veto and orders by it, so the borderline of
-- the cosine cut-off is the first page. Without this it sorted 20M rows.
CREATE INDEX IF NOT EXISTS idx_dupes_cos ON dupes(method, cos);
-- `ingest.retire` clears both sides of every pair the image owns. `a` rides the
-- primary key, `b` had nothing: one scan of 42M rows per retired image, which is
-- days for a `pad dupes --apply` pass over half a million of them.
CREATE INDEX IF NOT EXISTS idx_dupes_b ON dupes(b);
"""


# Not in SCHEMA: it selects facet columns that the ALTER list below may be
# about to add, and a view is rebuilt rather than kept because CREATE IF NOT
# EXISTS never updates one - image_tags silently kept its original columns on
# every store built before a facet existed.
VIEWS = """
-- What each image's facets are, including the ones it inherits.
--
-- `attrs` costs 0.96s a call and most of what it returns does not depend on
-- colour, so it runs once per family (on `groups.rep`) and the other members
-- read the answer through here. One copy, never a second write: an inherited
-- value stays distinguishable from a computed one, which is what makes a
-- re-run targetable and a family split a no-op rather than a silent wrong
-- answer. `images.style` keeps its old meaning - what attrs computed *for
-- this image* - and anything wanting "the facets of this image" reads here.
--
-- A recolour inherits only what a palette cannot change. `time_of_day` and
-- `mood` are exactly what a palette *does* change (a blue recolour reads as
-- night, a desaturated one as sombre), and `setting` follows it closely
-- enough that a recoloured forest can be a snowfield - so those three stay
-- NULL on a member rather than being guessed. Every facet is nullable for
-- this reason: a confident wrong one is worse than a missing one.
--
-- A `copy` family has no such limit: the pixels are identical, so all of them
-- transfer.
CREATE VIEW image_facets AS
SELECT i.id AS image_id,
       g.id AS family, g.kind AS family_kind,
       coalesce(i.style, r.style)             AS style,
       coalesce(i.medium, r.medium)           AS medium,
       coalesce(i.perspective, r.perspective) AS perspective,
       coalesce(i.objects, r.objects)         AS objects,
       coalesce(i.characters, r.characters)   AS characters,
       coalesce(i.items, r.items)             AS items,
       coalesce(i.scenery, r.scenery)         AS scenery,
       coalesce(i.time_of_day, CASE WHEN g.kind = 'copy' THEN r.time_of_day END)
                                              AS time_of_day,
       coalesce(i.mood, CASE WHEN g.kind = 'copy' THEN r.mood END)       AS mood,
       coalesce(i.setting, CASE WHEN g.kind = 'copy' THEN r.setting END) AS setting,
       (i.style IS NULL AND r.style IS NOT NULL)                     AS inherited
  FROM images i
  LEFT JOIN groups g ON g.id = i.variant_id
  LEFT JOIN images r ON r.id = g.rep AND r.id <> i.id;

-- The content axes as one (image_id, kind, tag) surface, so "give me every
-- robot" is one query that cannot accidentally match provenance. `author`,
-- `title` and `url` are deliberately absent: a LIKE over the meta blob returns
-- the work of an artist called pixelrobot for the query "robot", which is how
-- this started. Ask for those by name (json_extract(meta,'$.author')) when you
-- actually want provenance.
CREATE VIEW image_tags AS
    SELECT f.image_id AS image_id, 'object' AS kind, j.value AS tag
      FROM image_facets f, json_each(f.objects) j WHERE f.objects IS NOT NULL
    UNION ALL
    SELECT i.id, 'source', j.value FROM images i, json_each(i.meta,'$.tags') j
    UNION ALL
    SELECT image_id, 'style', style FROM image_facets WHERE style IS NOT NULL
    UNION ALL
    SELECT image_id, 'perspective', perspective FROM image_facets
      WHERE perspective IS NOT NULL
    UNION ALL
    SELECT image_id, 'medium', medium FROM image_facets WHERE medium IS NOT NULL
    UNION ALL
    SELECT image_id, 'setting', setting FROM image_facets WHERE setting IS NOT NULL
    UNION ALL
    SELECT image_id, 'time_of_day', time_of_day FROM image_facets
      WHERE time_of_day IS NOT NULL
    UNION ALL
    SELECT f.image_id, 'character', j.value FROM image_facets f,
      json_each(f.characters) j WHERE f.characters IS NOT NULL
    UNION ALL
    SELECT f.image_id, 'item', j.value FROM image_facets f, json_each(f.items) j
      WHERE f.items IS NOT NULL
    UNION ALL
    SELECT f.image_id, 'scenery', j.value FROM image_facets f, json_each(f.scenery) j
      WHERE f.scenery IS NOT NULL;

-- How well each source's subject phrase matches the image itself, as a
-- SigLIP2 cosine (pad/align.py). A table rather than columns on `stats` so a
-- new captioner needs no migration, exactly like `captions`: the sources are
-- data. cos IS NULL with source 'none' means "scored, and this image had no
-- phrase to score" - the row exists so the image leaves the pending set.
CREATE TABLE IF NOT EXISTS align (
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    source   TEXT NOT NULL,      -- 'artist' | a captioner name | 'none'
    cos      REAL,
    PRIMARY KEY (image_id, source)
);
-- "which images are badly grounded" orders by cos across every image, which
-- the (image_id, source) key cannot serve at all.
CREATE INDEX IF NOT EXISTS idx_align_cos ON align(source, cos);
"""


# Columns added after the first store was built. See the ALTER loop below.
ADDED_COLUMNS = (("stats", "noise REAL"),
                 ("stats", "notpix REAL"), ("stats", "dither REAL"),
                 ("stats", "aa REAL"), ("images", "sheet INTEGER"),
                 ("rejects", "relation TEXT"), ("groups", "rep INTEGER"),
                 ("images", "human_medium TEXT"), ("images", "pix_sha TEXT"),
                 ("images", "shape_sha TEXT"), ("images", "variant_id INTEGER"),
                 ("dupes", "cos REAL"), ("images", "artist_text TEXT"),
                 ("images", "medium TEXT"), ("images", "time_of_day TEXT"),
                 ("images", "setting TEXT"), ("images", "mood TEXT"),
                 ("images", "characters TEXT"), ("images", "items TEXT"),
                 ("images", "scenery TEXT"), ("seen", "err TEXT"),
                 ("seen", "item TEXT"), ("seen", "tries INTEGER"),
                 ("images", "n_frames INTEGER"))

# DDL to remove from a store that already has it. `CREATE ... IF NOT EXISTS` has
# no inverse, so deleting a statement from SCHEMA above leaves it in place on
# every existing file forever; naming it here is what makes a removal reach one.
# Each runs inside `pad migrate` and must be idempotent (`IF EXISTS`).
DROPPED = (
    # true of all but 3,209 rows once the facet half of `attrs` was paused, so
    # it indexed the whole of `images` under the name of a pending set nothing
    # reads any more (TODO entry 41, 2026-09-14)
    "DROP INDEX IF EXISTS idx_unfaceted",
)

# Whatever the DDL in this file currently says, as one number. Editing SCHEMA,
# VIEWS or ADDED_COLUMNS changes it, which is what makes the migration run
# again; nothing has to be bumped by hand. Masked to fit sqlite's signed 32-bit
# user_version.
SCHEMA_VERSION = zlib.crc32(
    (SCHEMA + VIEWS + repr(ADDED_COLUMNS) + repr(DROPPED)).encode()) & 0x7FFFFFFF

_schema_done = set()


class StaleSchema(RuntimeError):
    """The file's DDL is older than this module's, and nobody has migrated it."""


def connect(path=DB_PATH, migrate=False):
    db = sqlite3.connect(path)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    db.row_factory = sqlite3.Row
    # the pipeline runs in the background while other commands read and write:
    # WAL lets a writer and readers coexist, and the timeout makes a competing
    # writer wait its turn instead of failing outright. Five minutes, not one:
    # the longest legitimate hold on this file is a batched write behind
    # another stage's, and 60s was sized for a collision rather than for a
    # corpus this size. sqlite's own busy handler is the mechanism here;
    # `commit_retry` below is the fallback for what it cannot cover.
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA busy_timeout=300000")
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
    # viewer opens one per query, so `_schema_done` remembers what this process
    # has already built. `fresh` covers ":memory:" without a special case: every
    # such connection is its own empty database, which is exactly the test.
    # SCHEMA_VERSION is a fingerprint of the DDL below, so a store falls behind
    # exactly when this file changes and never on the strength of someone
    # remembering to bump a number.
    # A new file is built here; an existing one that has fallen behind is NOT.
    # The DDL below is a write, and the five CREATE INDEXes are minutes of it
    # over 694k rows - so with this inside connect(), *editing this file* was
    # enough to kill whatever long pass happened to be running when the next
    # process started. That is what took the caption pass down at 125,913
    # images and again at 136,693 on 2026-09-03: `pad variants` connected,
    # migrated, and everything else waited past its timeout. Migration is now a
    # step you run (`pad migrate`) with the pipeline stopped, and connecting to
    # a stale store fails loudly instead of quietly rebuilding it under four
    # other processes. `fresh` is "this file has nothing in it at all", which is
    # what every test and every new store is, and no live store ever is.
    fresh = not db.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]
    version = db.execute("PRAGMA user_version").fetchone()[0]
    stale = version != SCHEMA_VERSION and path not in _schema_done
    if stale and not (fresh or migrate):
        raise StaleSchema(
            f"{path} is at schema {version}, this code wants {SCHEMA_VERSION}."
            f" Stop the pipeline and run `pad --db {path} migrate`.")
    # `migrate` grants permission; it does not force a rebuild. Re-running this
    # DDL against the live store takes minutes even when every statement is a
    # no-op, which is the same cost that made it wrong to do from connect().
    if fresh or stale:
        db.executescript(SCHEMA)
        # CREATE IF NOT EXISTS never adds a column to a table that already
        # exists, so columns added after a store was built need this. One line
        # per column, forever; it is cheaper than a migration framework.
        for table, col in ADDED_COLUMNS:
            with contextlib.suppress(sqlite3.OperationalError):
                db.execute(f"ALTER TABLE {table} ADD COLUMN {col}")
        for v in ("image_tags", "image_facets"):
            db.execute(f"DROP VIEW IF EXISTS {v}")
        db.executescript(VIEWS)
        # after the ALTERs: an index over a column the store may not have had
        db.execute("CREATE INDEX IF NOT EXISTS idx_unsplit ON images(id)"
                   " WHERE sheet IS NULL")
        # variants.group() is two GROUP BYs over 694k rows and variants.fill()
        # is a partial scan for the ones with no signature yet
        db.execute("CREATE INDEX IF NOT EXISTS idx_shape_sha ON images(shape_sha)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_pix_sha ON images(pix_sha)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_unsigned ON images(id)"
                   " WHERE shape_sha IS NULL")
        db.execute("CREATE INDEX IF NOT EXISTS idx_unfocused ON images(id)"
                   " WHERE artist_text IS NULL")
        db.execute("CREATE INDEX IF NOT EXISTS idx_uncounted ON images(id)"
                   " WHERE n_frames IS NULL")
        for stmt in DROPPED:        # last: a drop must not race a create above
            db.execute(stmt)
        db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        db.commit()
    _schema_done.add(path)
    return db

def commit_retry(db, write, tries=12):
    """Run one write and commit it, retried on a busy file. Returns what it returned.

    `busy_timeout` covers a writer waiting on a writer, but not one waiting on
    a schema change: a migration takes the exclusive lock and `CREATE INDEX`
    over 694k rows holds it well past the timeout. That killed a 12h caption
    pass at 125,913 images on 2026-09-03, when `pad variants` connected and
    migrated - `caption.run` was writing with a bare `db.execute`, and a stage
    that dies on another stage connecting is not resumable in the way this
    codebase claims. Every pass here is resumable, so the retry is not
    correctness - it is not having to restart hours of work.

    Twelve tries with the backoff capped at a minute - five minutes of waiting
    in total, not fifteen seconds. The first version of this had tries=5 and
    `2 ** attempt`, and the same pass died again 35 minutes after the restart,
    at 136,693 images: the retry ran and exhausted while a concurrent `pad
    variants` still held the lock. A migration over 694k rows is minutes of
    exclusive lock, so the retry has to be measured against that, not against
    a brief writer collision.

    """
    for attempt in range(tries):
        try:
            out = write()
            db.commit()
            return out
        except sqlite3.OperationalError:
            if attempt == tries - 1:
                raise
            db.rollback()
            time.sleep(min(2 ** attempt, 60))


def vec_table(db, name, dim):
    """Embedding tables are created on demand — dim depends on the model."""
    db.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS {name} USING vec0("
        f"image_id INTEGER PRIMARY KEY, embedding FLOAT[{dim}])"
    )
