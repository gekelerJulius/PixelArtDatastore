"""One-shot SQLite -> Postgres load (docs/redesign.md, days 1-2). Resumable.

Run with everything stopped. Each table is one `COPY`; a table already at the
right row count is skipped, so an interrupted run resumes at the table it died
in rather than from the top.

    pad etl --stage core      # images, side, stats, facts, captions, relations
    pad etl --stage vectors   # emb_image, emb_text, then the HNSW build
    pad etl --stage verify    # counts per table, 10,000 sampled ids per column

**The one place ids are invented.** A live image keeps its id forever. A
`rejects` row never had one - that is the defect this redesign removes - so the
ETL mints one per rejected path above `max(images.id)`, and everything keyed by
path (`dupe_edges`, `pair_verdicts`) is resolved through the same map in the
same run. `emb_retired` is the hard case and `_retired_ids` documents it.
"""
import datetime as _dt
import sqlite3
import time

import sqlalchemy as sa

from . import db as sqlitedb, pg

CHUNK = 50_000


def _src(path=None):
    d = sqlite3.connect(f"file:{path or sqlitedb.DB_PATH}?mode=ro", uri=True)
    import sqlite_vec
    d.enable_load_extension(True)
    sqlite_vec.load(d)
    d.enable_load_extension(False)
    d.row_factory = sqlite3.Row
    d.execute("PRAGMA temp_store=MEMORY")
    d.execute("PRAGMA cache_size=-1048576")   # 1 GB: the ETL owns the machine
    return d


def copy(conn, table, cols, rows, log=print):
    """Stream `rows` into `table` with COPY. Returns how many landed."""
    n, t0 = 0, time.time()
    raw = conn.connection.dbapi_connection
    with raw.cursor().copy(
            f"COPY {table} ({', '.join(cols)}) FROM STDIN") as cp:
        for r in rows:
            cp.write_row(r)
            n += 1
            if n % 250_000 == 0:                  # § "a phase that prints nothing"
                log(f"  {table}: {n:,} ({n / (time.time() - t0):,.0f}/s)")
    log(f"  {table}: {n:,} in {time.time() - t0:.0f}s")
    return n


def _chunks(src, sql, args=()):
    cur = src.execute(sql, args)
    while batch := cur.fetchmany(CHUNK):
        yield from batch


def _ts(v):
    """A sqlite REAL epoch as a timestamptz, NULL-safe."""
    return None if v is None else _dt.datetime.fromtimestamp(v, _dt.UTC)


# --- ids --------------------------------------------------------------------

def reject_ids(src):
    """{rejects.path: new id}. Minted above max(images.id), in `at` order.

    `at` order and not path order: it makes the mapping stable across a re-run
    and puts the ids in the sequence the retirements actually happened, which
    is the only ordering information a rejects row carries.
    """
    top = src.execute("SELECT max(id) FROM images").fetchone()[0] or 0
    return {p: top + i for i, (p,) in enumerate(
        src.execute("SELECT path FROM rejects ORDER BY at, path"), 1)}


def retired_ids(src, tol=0.5):
    """{rejects.path: its pre-retirement id}, by merging the two retire clocks.

    `rejects` has no id column at all - that is the defect this redesign
    removes - so the only surviving link between a retired path and the id its
    vector is stored under is that `ingest.retire` writes the `emb_retired` row
    and then the `rejects` row inside one call. Both tables are therefore the
    same sequence of retirements in the same order, and a monotone merge over
    `at` recovers the pairing.

    Measured on the live store 2026-09-18: **979,479 of 984,922 vectors matched
    (99.4%), gap p50 0.3ms / p99 87ms, every matched id distinct, and not one
    of them colliding with a live `images.id`** - which is the check that makes
    this more than a plausible story, because a merge off by one row would
    collide immediately and constantly. The 0.6% unmatched are retirements from
    before `emb_retired` existed and keep a minted id, as does every reject
    that was never embedded.

    An earlier version refused any match with another retirement within
    tolerance. Retires happen in bulk passes milliseconds apart, so that
    recovered 494 vectors - 0.1% - and the ambiguity it was guarding against is
    exactly what the ordering resolves.
    """
    rej = src.execute("SELECT path, at FROM rejects ORDER BY at").fetchall()
    emb = src.execute("SELECT image_id, at FROM emb_retired ORDER BY at").fetchall()
    out, j, n = {}, 0, len(emb)
    for path, at in rej:
        while j < n and emb[j][1] < at - tol:   # a vector whose reject row is gone
            j += 1
        # emb first, rejects second, never the other way round: the small
        # negative admits a clock that ticked backwards inside one call
        if j < n and -0.001 <= at - emb[j][1] <= tol:
            out[path] = emb[j][0]
            j += 1
    return out


def id_map(src, log=print):
    """path -> id for every image in the store, live or not.

    This is 8.7M paths and several minutes of it, so it says where it is: the
    first run of the ETL was ten silent minutes here, which is exactly the
    shape CLAUDE.md's "a phase that prints nothing" rule is about.
    """
    ids = {p: i for i, p in src.execute("SELECT id, path FROM images")}
    log(f"  id_map: {len(ids):,} live paths; minting for rejects")
    minted = reject_ids(src)
    log(f"  id_map: {len(minted):,} rejects; pairing retired vectors")
    old = retired_ids(src)
    log(f"  id_map: {len(old):,} retired ids recovered")
    live = set(ids.values())
    for path, new in minted.items():
        # prefer the id the row actually had: it is free (the images row is
        # gone) and it is what emb_retired's vector is filed under
        was = old.get(path)
        ids[path] = was if was is not None and was not in live else new
    return ids


# --- the tables -------------------------------------------------------------

CORE = [c.name for c in pg.images.columns]
SIDE = ("image_id", "palette", "true_palette", "meta", "artist_text")
STATS = [c.name for c in pg.image_stats.columns]

def _core_rows(src, ids, log):
    """Live images, then rejected ones, as core tuples.

    The seven stage stamps come from side tables, and as correlated subqueries
    they are seven index lookups per row over 6.7M rows - the same shape as the
    scans this redesign exists to delete, and hours of the three-day window.
    Each is one ordered pass into a dict instead: ~10M small entries, a few GB
    on a 93 GB box for a one-shot load, and the whole of `images` streams once.
    """
    def scalar(sql, args=()):
        m = {}
        for r in _chunks(src, sql, args):
            m[r[0]] = r[1]
        return m

    log("  core: prefetching the stage stamps")
    pix = scalar("SELECT image_id, max(conf) FROM image_probes"
                 " WHERE attr = 'medium:pixel' GROUP BY image_id")
    tier = scalar("SELECT image_id, value FROM image_probes"
                  " WHERE attr = 'suspects:tier'")
    arrival = scalar("SELECT image_id, max(at) FROM image_probes"
                     " WHERE attr = 'dupes:arrival' GROUP BY image_id")
    cap = {}
    for r in _chunks(src, "SELECT image_id, model, max(created_at) FROM captions"
                          " GROUP BY image_id, model"):
        cap.setdefault(r[0], {})[r[1]] = r[2]
    stats = scalar("SELECT image_id, (brightness IS NOT NULL OR noise IS NOT NULL)"
                   " AND dither IS NOT NULL AND aa IS NOT NULL FROM stats")
    aligned = {i for i, in _chunks(src, "SELECT DISTINCT image_id FROM align")}
    embedded = {i for i, in _chunks(src, "SELECT image_id FROM emb_image")}
    texted = {i for i, in _chunks(src, "SELECT image_id FROM emb_text")}
    log(f"  core: {len(embedded):,} embedded, {len(cap):,} captioned")

    now = _dt.datetime.now(_dt.UTC)
    for r in _chunks(src, "SELECT * FROM images"):
        i = r["id"]
        c = cap.get(i, {})
        yield (
            i, r["path"], r["sha256"], r["source"], r["license"],
            _ts(r["added_at"]), "live", None, None,
            r["width"], r["height"], r["pixel_scale"], r["n_colors"],
            bool(r["has_alpha"]), r["alpha_ratio"], r["format"], r["bytes"],
            r["phash"], r["dhash"],
            # `frames` stops being a stage, so the column stops being nullable.
            # A row the stage never reached is a still until ingest says else.
            r["n_frames"] if r["n_frames"] is not None else 1,
            r["clean_path"], r["native_w"], r["native_h"], r["true_colors"],
            None if r["was_lossy"] is None else bool(r["was_lossy"]),
            r["sheet"], r["pix_sha"], r["shape_sha"],
            r["human_medium"], pix.get(i), tier.get(i), bool(r["meta"]),
            # the merged stage: only a row with *both* halves is measured
            now if stats.get(i) else None,
            now if i in embedded else None,
            _ts(arrival.get(i)),
            now if i in tier else None,
            now if i in pix else None,
            _ts(c.get("florence2")), _ts(c.get("wd-tagger")),
            now if i in aligned else None,
            now if i in texted else None,
            # focus writes artist_text; the merged caption is attrs' output
            now if r["artist_text"] is not None else None,
            _ts(c.get("neighbours")), _ts(c.get("merged")),
        )
    log("  core: live done, rejects next")
    for r in _chunks(src, "SELECT * FROM rejects ORDER BY at, path"):
        # A rejects row kept six columns of the forty-two. Everything else is
        # genuinely gone - this is the loss the redesign stops, not one it can
        # undo - so the NOT NULL columns take the zero that says "unmeasured".
        yield (ids[r["path"]], r["path"], r["sha256"] or "", r["source"], None,
               _ts(r["at"]), "rejected", r["reason"], _ts(r["at"]),
               0, 0, 0, 0, False, 0.0, "", 0, 0, 0, 1,
               None, None, None, None, None, None, None, None,
               None, None, None, bool(r["meta"]),
               *[None] * 12)


def _side_rows(src, ids, log=print):
    for r in _chunks(src, "SELECT id, palette, true_palette, meta, artist_text FROM images"):
        yield (r["id"], r["palette"], r["true_palette"], r["meta"], r["artist_text"])
    for r in _chunks(src, "SELECT path, meta FROM rejects"):
        yield (ids[r["path"]], None, None, r["meta"], None)


def _facts_rows(src):
    """attributes + image_probes + the ten paused facet columns -> one table.

    The facet half of `attrs` is deleted (§ 8) and its 1,991 answered rows land
    here as `source='attrs'`, so reviving that half later is a write to an
    existing table rather than a migration.
    """
    for r in _chunks(src, "SELECT image_id, attr, value, at FROM attributes"):
        yield (r["image_id"], r["attr"], "human", r["value"], None, _ts(r["at"]))
    for r in _chunks(src, "SELECT image_id, attr, value, conf, model, at FROM image_probes"):
        yield (r["image_id"], r["attr"], f"probe:{r['model']}", r["value"],
               r["conf"], _ts(r["at"]))
    facets = ("style", "medium", "perspective", "time_of_day", "setting", "mood",
              "objects", "characters", "items", "scenery")
    sql = (f"SELECT id, added_at, {', '.join(facets)} FROM images"
           " WHERE style IS NOT NULL OR medium IS NOT NULL")
    for r in _chunks(src, sql):
        for f in facets:
            if r[f] is not None:
                yield (r["id"], f, "attrs", r[f], None, _ts(r["added_at"]))


def _tag_rows(src):
    """wd-tagger's comma list stops being a caption row and becomes tags.

    That is what lets /label's draw GROUP BY them at all. One row per tag, and
    `dict.fromkeys` because the tagger repeats itself within a single list.
    """
    for r in _chunks(src, "SELECT image_id, text, created_at FROM captions"
                          " WHERE model = 'wd-tagger'"):
        at = _ts(r["created_at"])
        for tag in dict.fromkeys(t.strip() for t in (r["text"] or "").split(",")):
            if tag:
                yield (r["image_id"], tag, "wd-tagger", at)


def _edges_rows(src, ids):
    """`dupe_edges` (by path) and `dupes` (42M candidate pairs) into one table.

    Skips a pair whose side the store no longer names at all: that is the
    dangling reference this table was keyed by path to avoid, and after the ETL
    it cannot happen again because the id survives retirement.
    """
    for r in _chunks(src, "SELECT * FROM dupe_edges"):
        a = ids.get(r["path"])
        if a is not None and a != r["keeper_id"]:
            yield (a, r["keeper_id"], r["origin"], r["relation"], r["cos"], _ts(r["at"]))
    for r in _chunks(src, "SELECT a, b, method, score, cos FROM dupes"):
        if r["a"] != r["b"]:
            yield (r["a"], r["b"], r["method"], None,
                   r["cos"] if r["cos"] is not None else r["score"], _ts(0))


def _groups_rows(src):
    for r in _chunks(src, "SELECT id, kind, rep FROM groups"):
        yield (r["id"], r["kind"], r["rep"])


def _member_rows(src):
    for col in ("group_id", "variant_id"):
        for r in _chunks(src, f"SELECT id, {col} g FROM images WHERE {col} IS NOT NULL"):
            yield (r["id"], r["g"])


TABLES = [
    ("images", CORE, _core_rows),
    ("image_side", SIDE, _side_rows),
    ("image_stats", STATS, lambda src, ids, log: (
        tuple(r) for r in _chunks(src, f"SELECT {', '.join(STATS)} FROM stats"))),
    ("image_facts", ("image_id", "attr", "source", "value", "conf", "at"),
     lambda src, ids, log: _facts_rows(src)),
    ("image_tags", ("image_id", "tag", "source", "at"),
     lambda src, ids, log: _tag_rows(src)),
    ("captions", ("image_id", "model", "text", "created_at"), lambda src, ids, log: (
        (r["image_id"], r["model"], r["text"], _ts(r["created_at"]))
        for r in _chunks(src, "SELECT * FROM captions"))),
    ("verdicts", ("image_id", "model", "ok", "at"), lambda src, ids, log: (
        (r["image_id"], r["model"], bool(r["ok"]), _ts(r["at"]))
        for r in _chunks(src, "SELECT * FROM verdicts"))),
    ("align", ("image_id", "source", "cos"), lambda src, ids, log: (
        (r["image_id"], r["source"], r["cos"])
        for r in _chunks(src, "SELECT * FROM align"))),
    ("groups", ("id", "kind", "rep"), lambda src, ids, log: _groups_rows(src)),
    ("membership", ("image_id", "group_id"), lambda src, ids, log: _member_rows(src)),
    ("dupe_edges", ("a_id", "b_id", "origin", "relation", "cos", "at"),
     lambda src, ids, log: _edges_rows(src, ids)),
    ("pair_verdicts", ("a_id", "b_id", "kind", "auto", "at"), lambda src, ids, log: (
        (ids[r["a"]], ids[r["b"]], r["kind"], r["auto"], _ts(r["at"]))
        for r in _chunks(src, "SELECT * FROM pair_verdicts")
        if r["a"] in ids and r["b"] in ids)),
    ("seen", ("url", "source", "image_id", "at", "err", "item", "tries"),
     lambda src, ids, log: (
        (r["url"], r["source"], r["image_id"], _ts(r["at"]), r["err"], r["item"],
         r["tries"]) for r in _chunks(src, "SELECT * FROM seen"))),
]


def _resolvable(rows, cols, known, name, log, skips=None):
    """Drop rows whose image id names an image that exists nowhere, and say how many.

    Measured 2026-09-18 on the real store: `verdicts` 5,245 of 24,066 (21.8%),
    `image_probes` 59,071, `seen` 44,698, `stats` 1. These are dangling ids -
    neither a live image nor a rejected path - left by hard deletes from before
    § 1 made ids immutable, and the foreign keys here are the first thing that
    has ever asked about them.

    Not a deletion: the SQLite store keeps every one, and it is what the nightly
    backup holds. There is simply no row for the reference to point at, and
    dropping the constraint to admit them would discard the guarantee this
    migration is for.
    """
    at = [i for i, c in enumerate(cols) if c in ("image_id", "a_id", "b_id")]
    # `groups.rep` is nullable and re-elected by `pad variants`, so a group
    # whose representative is one of the vanished ids keeps its row and its
    # members and loses only the stale election. Dropping it would discard real
    # membership over a derived column.
    blank = [i for i, c in enumerate(cols) if c == "rep"]
    n = b = 0
    for r in rows:
        if any(r[i] is not None and r[i] not in known for i in at):
            n += 1
            continue
        if any(r[i] is not None and r[i] not in known for i in blank):
            r = list(r)
            for i in blank:
                if r[i] not in known:
                    r[i] = None
            b += 1
        yield r
    if n:
        log(f"  {name}: {n:,} rows skipped, image id not in the store")
        if skips is not None:
            skips[name] = n
    if b:
        log(f"  {name}: {b:,} reps blanked, image id not in the store")


def core(conn, src, log=print):
    """Everything but the vectors. Skips a table that already has rows."""
    ids = id_map(src, log)
    known = set(ids.values())
    log(f"ids: {len(ids):,} paths")
    for name, cols, rows in TABLES:
        have = conn.execute(sa.text(f"SELECT count(*) FROM {name}")).scalar()
        if have:
            log(f"  {name}: {have:,} already, skipped")
            continue
        skips = {}
        copy(conn, name, cols,
             _resolvable(rows(src, ids, log), cols, known, name, log, skips), log)
        for t, n in skips.items():
            conn.execute(sa.text(
                "INSERT INTO etl_skips (table_name, n, at) VALUES (:t, :n, now())"
                " ON CONFLICT (table_name) DO UPDATE SET n = :n, at = now()"),
                {"t": t, "n": n})
        conn.commit()
    return ids


def vectors(conn, src, ids=None, log=print, index=True):
    """The fp32 blobs out of vec0, in as halfvec. The longest step of the two.

    Order the *ids* in one statement and read the blobs unordered: this is
    db.py's rule about `ORDER BY` on a blob column, and a 31 GB table is where
    it bites hardest. COPY does not care what order the rows arrive in.
    """
    import numpy as np

    # Every id the store now names, live or rejected. `emb_image` holds rows
    # for images that are gone - 251 of them stalled `notpix` for five hours on
    # 2026-09-12 - and those are a foreign key violation here rather than a
    # silent pending set, which is the improvement.
    known = set((ids or id_map(src)).values())

    for name, dim in (("emb_image", pg.DIM), ("emb_text", 1024)):
        if conn.execute(sa.text(f"SELECT count(*) FROM {name}")).scalar():
            log(f"  {name}: already loaded, skipped")
            continue
        now = _dt.datetime.now(_dt.UTC)

        def rows():
            # `emb_retired` merges into `emb_image` here and stops being a
            # table: its rows are the vectors of images that now keep their id
            # and their row, so the 4.6 GB of structural duplication was one
            # missing column all along (§ 1).
            src_tables = [name] + (["emb_retired"] if name == "emb_image" else [])
            seen = set()
            for t in src_tables:
                for r in _chunks(src, f"SELECT image_id, embedding FROM {t}"):
                    i = r["image_id"]
                    if i not in known or i in seen:
                        continue
                    seen.add(i)
                    v = np.frombuffer(r["embedding"], dtype=np.float32)
                    yield (i, "[" + ",".join(f"{x:.5g}" for x in v) + "]", now)

        copy(conn, name, ("image_id", "v", "at"), rows(), log)
        conn.commit()
    if index:
        log("hnsw: building (hours)")
        conn.execute(sa.text("SET maintenance_work_mem = '8GB'"))
        conn.execute(sa.text("SET max_parallel_maintenance_workers = 8"))
        for stmt in pg.VECTOR_INDEXES:
            t0 = time.time()
            conn.execute(sa.text(stmt))
            conn.commit()
            log(f"  {stmt.split()[5]} in {(time.time() - t0) / 60:.0f} min")


# --- verification -----------------------------------------------------------

COUNTS = {
    # `images` is the sum of two source tables, and dupe_edges/image_facts are
    # unions, so those three are checked by the expression that built them.
    "images": "SELECT (SELECT count(*) FROM images) + (SELECT count(*) FROM rejects)",
    "image_stats": "SELECT count(*) FROM stats",
    "captions": "SELECT count(*) FROM captions",
    "verdicts": "SELECT count(*) FROM verdicts",
    "align": "SELECT count(*) FROM align",
    "groups": "SELECT count(*) FROM groups",
    "seen": "SELECT count(*) FROM seen",
}

SAMPLED = ("path", "sha256", "source", "width", "height", "pixel_scale", "n_colors",
           "has_alpha", "alpha_ratio", "format", "bytes", "phash", "dhash",
           "clean_path", "native_w", "native_h", "true_colors", "sheet",
           "pix_sha", "shape_sha", "human_medium")


def verify(conn, src, n=10_000, log=print):
    """Row counts per table and sampled-value equality per column. Returns bad."""
    bad = []
    # A deficit the ETL *chose* is not a mismatch. `core` writes what
    # `_resolvable` dropped - rows naming an image that exists nowhere - and the
    # first real migration's four "MISMATCH" lines were exactly those four
    # numbers, so verify subtracts them and only complains about the remainder.
    skipped = dict(conn.execute(sa.text("SELECT table_name, n FROM etl_skips")).all())
    for table, sql in COUNTS.items():
        want = src.execute(sql).fetchone()[0]
        got = conn.execute(sa.text(f"SELECT count(*) FROM {table}")).scalar()
        drop = skipped.get(table, 0)
        note = f" ({drop:,} orphans skipped)" if drop else ""
        ok = got + drop == want
        log(f"  {table}: {got:,} vs {want:,}{note} {'ok' if ok else 'MISMATCH'}")
        if not ok:
            bad.append((table, got + drop, want))
    ids = [i for i, in src.execute(
        "SELECT id FROM images ORDER BY random() LIMIT ?", (n,))]
    cols = ", ".join(SAMPLED)
    want = {r[0]: tuple(r[1:]) for r in src.execute(
        f"SELECT id, {cols} FROM images WHERE id IN ({','.join('?' * len(ids))})", ids)}
    got = {r[0]: tuple(r[1:]) for r in conn.execute(
        sa.text(f"SELECT id, {cols} FROM images WHERE id = ANY(:ids)"), {"ids": ids})}
    n_counts = len(bad)
    for i, w in want.items():
        g = got.get(i)
        if g is None:
            bad.append(("images", i, "missing"))
            continue
        for col, a, b in zip(SAMPLED, w, g):
            # sqlite stores the booleans as 0/1 and has no timestamptz
            if col in ("has_alpha",):
                a = bool(a)
            if (a != b) and not (a is None and b is None):
                bad.append((f"images.{col}", i, f"{a!r} != {b!r}"))
    log(f"  sampled {len(want):,} ids x {len(SAMPLED)} columns:"
        f" {len(bad) - n_counts} difference(s)")
    return bad


def run(stage="core", url=pg.URL, sqlite_path=None, log=print):
    src = _src(sqlite_path)
    eng = pg.engine(url)
    with eng.connect() as conn:
        if stage in ("schema", "all"):
            pg.create_all(conn, vectors=False)
            conn.commit()
        ids = None
        if stage in ("core", "all"):
            ids = core(conn, src, log)
        if stage in ("vectors", "all"):
            vectors(conn, src, ids, log)
        if stage in ("core", "vectors", "all"):
            # after the COPY, never before it: the ids it carries are what the
            # sequences have to clear.
            pg.sync_sequences(conn)
            conn.commit()
        if stage in ("verify", "all"):
            return verify(conn, src, log=log)
    return []
