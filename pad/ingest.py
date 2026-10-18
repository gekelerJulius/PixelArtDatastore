"""Walk directories, extract features, insert. Idempotent on path."""
import contextlib
import json
import os
import re
from pathlib import Path

from . import features, pg
from .db import commit_retry, utcnow

# One list, used by the directory walker, the zip walker and the url matcher in
# scrape.py - they had drifted apart, so avif files were downloaded by one path
# and ignored by another. Anything Pillow can open is fair game; the extension
# is only a cheap prefilter, features.extract is what actually decides.
EXTS = {".png", ".gif", ".bmp", ".jpg", ".jpeg", ".jfif", ".webp", ".avif",
        ".tif", ".tiff"}
EXT_RE = re.compile(r"\.(" + "|".join(e[1:] for e in sorted(EXTS)) + r")\b", re.I)
# The core columns `add` writes. `palette`, `meta` and the rest of the wide
# half go to `image_side`; see pg.py for why the core is narrow.
COLS = ("path sha256 source license added_at width height pixel_scale n_colors "
        "has_alpha alpha_ratio format bytes phash dhash n_frames").split()
# NOT NULL columns of a row that was never measured. `rejects` used to be a
# six-column table beside `images`, so a filtered path simply had no width;
# now it has a row like any other and the zero is what says "unmeasured".
UNMEASURED = dict(width=0, height=0, pixel_scale=0, n_colors=0, has_alpha=False,
                  alpha_ratio=0.0, format="", bytes=0, phash=0, dhash=0)


def _reject(db, path, reason, source, meta, sha=None, state="rejected"):
    """A path that could not become an image is still a row.

    `rejects` is gone: an id is forever, so "this path was rejected" is a state
    on the row rather than a second table that had to invent its own key. The
    row a filtered path gets has never been measured, so its NOT NULL columns
    take UNMEASURED - `pad restore` re-extracts them if the rule turns out to
    have been wrong, which is exactly what it could not do before.
    """
    cols = ["path", "sha256", "source", "added_at", "state", "reason",
            "retired_at", "has_meta", *UNMEASURED]
    vals = [path, sha or "", source, utcnow(), state, reason, utcnow(), bool(meta),
            *UNMEASURED.values()]
    # A re-reject of the same path keeps the id it already has: re-running a
    # rule must not mint a second row for one file.
    cur = db.execute(
        f"INSERT INTO images ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})"
        " ON CONFLICT (path) DO UPDATE SET state=EXCLUDED.state,"
        " reason=EXCLUDED.reason, retired_at=EXCLUDED.retired_at RETURNING id",
        vals)
    _side(db, cur.fetchone()[0], meta=meta)
    return None




def _side(db, id_, **cols):
    """Upsert one image_side row. Absent keys are left alone, not nulled."""
    cols = {k: v for k, v in cols.items() if v is not None}
    if not cols:
        return
    names = list(cols)
    db.execute(
        f"INSERT INTO image_side (image_id, {','.join(names)})"
        f" VALUES (?{',?' * len(names)}) ON CONFLICT (image_id) DO UPDATE SET "
        + ", ".join(f"{n}=EXCLUDED.{n}" for n in names),
        [id_, *cols.values()])


def retire(db, row, reason, state="rejected", commit=True):
    """Mark an images row rejected. One statement, and `restore` is its inverse.

    The one place a kept image becomes a rejected one: `pad filter` and the
    viewer's reject button both go through here, so they cannot drift.

    This used to be forty lines. It moved the row to `rejects`, **destroying
    the id**, and then hand-deleted from seven tables because nothing could
    reference an id that no longer existed - copying the image vector into
    `emb_retired` first, because `embed.forget` would otherwise destroy the
    only copy of a reject classifier's positive class (4,592 of 5,110 labelled
    suspect cards lost theirs before that copy existed, § 14co). All of it was
    a workaround for one missing column.

    Now nothing moves and nothing is deleted. The stats, the captions, the
    align rows and the vector all stay under the same id; `WHERE state='live'`
    is what keeps them out of every pending set and out of /similar. Restore
    is this statement backwards rather than a re-derivation that lost 12,930
    edges last time it ran (§ 14ca).

    `commit=False` is for a bulk pass that commits its own batches - the
    per-row commit is an fsync, and a 367k-row retire spends hours in them.
    Anything sharing the store with a running pipeline leaves it True.
    """
    db.execute("UPDATE images SET state=?, reason=?, retired_at=? WHERE id=?",
               (state, reason, utcnow(), row["id"]))
    if commit:
        db.commit()


def unusable(db, id_, why):
    """A stage could not read this image. Heal it or retire it - but never
    leave it pending.

    The pipeline runs the cheapest stage that has work, so a row that fails
    forever does not just fail: it starves every stage below it. One truncated
    derived PNG stalled the whole pipeline for nine hours this way.

    A broken derived file is repairable (drop it and the clean stage rebuilds
    it from the original); a broken original is not, so the row goes to
    state `unusable`, which `pad restore` can bring back. Clean points a row at
    its own original when it fails, so the two rounds terminate.
    """
    row = db.execute("SELECT * FROM images WHERE id=?", (id_,)).fetchone()
    if row is None:
        return None
    if row["clean_path"] and row["clean_path"] != row["path"]:
        with contextlib.suppress(OSError):
            os.unlink(row["clean_path"])
        db.execute("UPDATE images SET clean_path=NULL WHERE id=?", (id_,))
        db.commit()
        return "recleaning"
    # `unusable`, not `rejected`: the two are different judgements and the
    # third state exists to keep them apart - nobody looked at this image and
    # decided anything, a decoder failed on it.
    retire(db, row, f"unreadable: {why}", state="unusable")
    return "retired"


# the merged-recolour candidates `retire_family` decodes: an image's `dupes`
# rows average 44 and reach 3,678, and a person's reject runs inside a click
MERGED_CANDIDATES = 50
RELATED = {"copy", "recolour", "recolour-merged"}


def retire_family(db, row, reason, commit=True):
    """`retire` for a reject that judges the drawing: this image, every live
    file with its bytes, and every recolour of it. Returns the ids retired.

    Bytes: a byte-identical file under another path is the same image - § 14cf
    found 40 of the reject-like ranking's top 100 were exactly that, left behind
    by a button that retired one row. Recolours, from 2026-09-13: a person said
    a colour never changes whether they keep an image, and `variants` proves
    the relation instead of guessing it - equal `shape_sha` is the drawing up to
    a palette bijection, and `variants.relation` proves the kind that merges two
    shades, pairwise, against this image's same-size `dupes` rows nearest first.

    A member a person answered keep on any reject deck stays: their answer about
    that file outranks the family's. The byte copies keep `reason`, so
    `restore(copies=True)` finds them by sha256 as before; a recolour's reason
    is `<reason>: recolour of <path>`, which is what `restore(copies=True)`
    looks for: nothing else records which image a recolour was merged into.
    """
    from . import variants

    fam = ("SELECT * FROM images WHERE state = 'live' AND (sha256 = ?"
           " OR (shape_sha = ? AND shape_sha <> ''"
           " AND coalesce(true_colors, n_colors) > 1))")
    rows = {r["id"]: r for r in db.execute(fam, (row["sha256"], row["shape_sha"] or ""))}
    mine = row["clean_path"] or row["path"]
    for c in db.execute(
            "SELECT i.*, max(coalesce(d.cos, 0)) near FROM"
            " (SELECT b_id o, cos FROM dupe_edges WHERE a_id = ?"
            "  UNION ALL SELECT a_id, cos FROM dupe_edges WHERE b_id = ?) d"
            " JOIN images i ON i.id = d.o"
            " WHERE i.width = ? AND i.height = ? AND i.state = 'live'"
            " GROUP BY i.id ORDER BY near DESC LIMIT ?",
            (row["id"], row["id"], row["width"], row["height"],
             MERGED_CANDIDATES)).fetchall():
        theirs = c["clean_path"] or c["path"]
        if c["id"] not in rows and (variants.relation(mine, theirs)[0]
                                    or variants.relation(theirs, mine)[0]) in RELATED:
            rows |= {r["id"]: r for r in db.execute(fam, (c["sha256"], c["shape_sha"] or ""))}
            rows.setdefault(c["id"], c)
    kept = {i for i, in db.execute(
        "SELECT image_id FROM verdicts WHERE ok AND model LIKE 'reject%'"
        f" AND image_id IN ({','.join('?' * len(rows))})", list(rows))} if rows else set()
    retire(db, row, reason, commit=commit)
    out = [row["id"]]
    for i, r in rows.items():
        if i != row["id"] and i not in kept:
            retire(db, r, reason if r["sha256"] == row["sha256"]
                   else f"{reason}: recolour of {row['path']}", commit=commit)
            out.append(i)
    return out


def restore(db, like="unreadable:%", relation=None, relation_not=None, path=None,
            copies=False, workers=8):
    """Bring rejected rows back to `live`. Yields (path, id_or_None).

    The inverse of `retire`, for when a rule was wrong, and now literally so:
    one UPDATE back. Nothing is re-added and no id changes, so the stats, the
    captions, the vector and every edge that named this image are simply live
    again - § 14ca's restore lost 12,930 edges because it could only put the
    image back under a *new* id, and that whole failure mode is gone.

    The one thing that can still need redoing is measurement: a path filtered
    at ingest never had a width, so its row carries UNMEASURED. Those are
    re-extracted here, on worker threads, and a file that still will not decode
    stays rejected with the reason it earns today.

    `relation` filters on what `variants.audit` decided the file actually was,
    as a SQL LIKE over the retirement edge - `'copy'` for the ones the
    duplicate rule was right about, and anything else for the ones it was not.
    Without it a `--reason 'duplicate%'` run brings back the true copies too. A
    positive LIKE also drops the NULLs, so `relation_not` is the complement
    that keeps them: `--relation-not copy` is TODO entry 16's restore, every
    duplicate retirement except the proved copies, including the 87,714 whose
    keeper was itself retired and so could never be audited.

    `copies` widens `path` to every row of that reason with the same bytes, and
    to the recolours retired as `<reason>: recolour of <path>` - what
    `retire_family` took, and so what undoing it brings back.
    """
    from .util import tmap

    w = ["i.state <> 'live'", "i.reason LIKE ?"]
    args = [like]
    if relation:
        w.append("e.relation LIKE ?")
        args.append(relation)
    if relation_not:
        w.append("(e.relation IS NULL OR e.relation NOT LIKE ?)")
        args.append(relation_not)
    if path and copies:
        # the recolour arm sits *outside* the reason filter, not beside the
        # other two: a recolour's reason is `<reason>: recolour of <path>`, so
        # it does not match the `reason LIKE <reason>` every other row does.
        w = [f"(({' AND '.join(w)}) AND (i.path = ? OR i.sha256 ="
             "   (SELECT sha256 FROM images WHERE path = ?))"
             " OR (i.state <> 'live' AND i.reason = ?))"]
        args += [str(path), str(path), f"{like}: recolour of {path}"]
    elif path:
        w.append("i.path = ?")
        args.append(str(path))

    def one(r, feats):
        if r["width"]:            # measured before it was rejected: state alone
            db.execute("UPDATE images SET state='live', reason=NULL,"
                       " retired_at=NULL WHERE id=?", (r["id"],))
            return r["id"]
        try:
            feats = feats or features.extract(r["path"])
        except Exception as e:
            _reject(db, r["path"], f"unreadable: {e.__class__.__name__}: {e}"[:200],
                    r["source"], None)
            return None
        if why := features.reject(feats):
            _reject(db, r["path"], why, r["source"], None, feats["sha256"])
            return None
        db.execute(
            "UPDATE images SET state='live', reason=NULL, retired_at=NULL, "
            + ", ".join(f"{c}=?" for c in feats) + " WHERE id=?",
            [*feats.values(), r["id"]])
        return r["id"]

    def extract(r):
        # on a worker: ~108ms of decode and hashing a file, which on this
        # thread held § 14ca's restore to 26 rows/s. None hands the file back
        # to one(), which re-extracts and records the error.
        try:
            return features.extract(r["path"])
        except Exception:
            return None

    # through the retry, not a bare commit: bringing 88k recolours back is
    # hours of writing beside a captioner and a scraper, and the whole point of
    # the restore is that it can be interrupted and continued.
    rows = db.execute(
        "SELECT i.* FROM images i LEFT JOIN dupe_edges e ON e.a_id = i.id"
        f" AND e.origin = 'apply' WHERE {' AND '.join(w)}", args).fetchall()
    unmeasured = [r for r in rows if not r["width"]]
    feats = dict(zip((r["id"] for r in unmeasured),
                     tmap(extract, unmeasured, workers=workers)))
    for r in rows:
        yield r["path"], commit_retry(db, lambda r=r: one(r, feats.get(r["id"])))


def add(db, path, source="local", license=None, meta=None, feats=None) -> int | None:
    """Returns the new image id, or None if the path is known or was filtered out.

    Filtering happens here rather than in a later stage because here is where
    every ingest path meets: a broken file that never becomes an images row
    costs no clean, no embed and no VLM time, and every stage downstream
    inherits the guarantee for free.
    """
    path = str(Path(path).resolve())
    # A live row means "known". A rejected one means this path was filtered
    # before and the row is still there to be re-judged, which is what the
    # `state` below does - so it is not a second row and not an early return.
    known = db.execute("SELECT id, state FROM images WHERE path=?", (path,)).fetchone()
    if known and known["state"] == "live":
        return None
    try:
        # `feats` is for callers that already extracted on a worker thread, where
        # this belongs: it is ~108ms of decode, phash and colour counting, and on
        # the scraper's one ingest thread it capped the whole crawl at 9 images/s.
        # A caller whose extract failed passes None and it is retried here, which
        # is cheap - a file that cannot be decoded fails on the first few bytes.
        feats = feats or features.extract(path)
    except Exception as e:
        # corrupt, truncated, oversize, or not an image at all (scrapers get
        # served html often enough). Recorded, not raised: the run continues and
        # the file is still there to look at.
        return _reject(db, path, f"unreadable: {e.__class__.__name__}: {e}"[:200],
                       source, meta)
    why = features.reject(feats)
    if why:
        return _reject(db, path, why, source, meta, feats["sha256"])
    row = feats | {
        "path": path, "source": source, "license": license, "meta": meta,
        "added_at": utcnow(),
    }
    # ON CONFLICT, not an INSERT plus a DELETE from `rejects`: a path that was
    # filtered before and passes now is the *same* row going live, which is
    # what "an id is forever" buys. It happens when a sheet is unsplit and then
    # split again by a later detector - the cells come back on the same paths.
    cur = db.execute(
        f"INSERT INTO images ({','.join(COLS)}, state, has_meta)"
        f" VALUES ({','.join('?' * len(COLS))}, 'live', ?)"
        " ON CONFLICT (path) DO UPDATE SET state='live', reason=NULL,"
        " retired_at=NULL, has_meta=EXCLUDED.has_meta, "
        + ", ".join(f"{c}=EXCLUDED.{c}" for c in COLS if c != "path")
        + " RETURNING id",
        [row[c] for c in COLS] + [bool(meta)])
    id_ = cur.fetchone()[0]
    _side(db, id_, palette=feats["palette"], meta=meta)
    return id_


def images_under(root):
    """Every image file below `root`, in a stable order."""
    return (p for p in sorted(Path(root).rglob("*"))
            if p.suffix.lower() in EXTS and p.is_file())


def add_dir(db, root, source="local", license=None):
    """Yields (path, id_or_None, error_or_None) as it goes."""
    for p in images_under(root):
        # per file, not per 500: a failed statement aborts the transaction, so
        # the batch's commit was a rollback of every row it had already
        # reported added. ~1ms of commit against ~100ms of extract.
        try:
            id_ = add(db, p, source, license)
            db.commit()
            yield str(p), id_, None
        except Exception as e:  # a corrupt download must not kill the run
            db.rollback()
            yield str(p), None, e


# A tree whose directory names *are* the label: face/face_03.png is class
# "face", subject "face"; unit/goblin_archer.png is "unit", "goblin archer".
# The trailing _b / _03 marks a variant of one subject, not a different one -
# the same rule bench.evalset applies to this set as a directory.
GT_VARIANT = re.compile(r"_(\d+|[a-z])$")


def path_label(path, root):
    """(class, subject) for one file of such a tree."""
    rel = Path(path).relative_to(root)
    subject = GT_VARIANT.sub("", rel.stem).replace("-", " ").replace("_", " ")
    return " ".join(rel.parts[:-1]), subject


def add_gt(db, root, source="local", license=None):
    """Ingest a labelled tree. Yields (path, id_or_None, error_or_None).

    The subject goes in as a `dataset` caption, which is the slot the pixelgpt
    sprites already use: bench scores against it, align grounds it against the
    image, and attrs' blind mode knows to hide it. So one query -
    `captions WHERE model='dataset'` - is the ground-truth set, and it grows
    when a new labelled source is added rather than needing a column.

    An image whose bytes are already in the corpus keeps its existing row and
    only gains the caption. These sets overlap the scraped sources (the same
    OpenGameArt sprite arrives twice), and a second row would be a duplicate
    that the dupes stage has to find again - with the better label on the copy.
    """
    root = Path(root).resolve()
    for p in images_under(root):
        cls, subject = path_label(p, root)
        try:
            feats = features.extract(p)
            row = db.execute("SELECT id FROM images WHERE sha256=?"
                             " AND state='live' ORDER BY id",
                             (feats["sha256"],)).fetchone()
            id_ = row[0] if row else add(db, p, source, license, feats=feats)
            if id_ is not None:
                db.execute(pg.CAPTION, (id_, "dataset", subject, utcnow()))
                # A merge into the existing meta, not a meta= on add(): the
                # row may be an existing one with a reddit title in it that
                # must survive. gt_class is deliberately not `tags`, which
                # attrs.raw_text feeds to the merge model as the artist's own
                # words - the label must not leak into the captions it is
                # there to score. `||` is jsonb's json_patch, one operator.
                db.execute(
                    "INSERT INTO image_side (image_id, meta) VALUES (?, ?)"
                    " ON CONFLICT (image_id) DO UPDATE"
                    " SET meta = coalesce(image_side.meta, '{}'::jsonb)"
                    "     || EXCLUDED.meta",
                    (id_, json.dumps({"gt_class": cls, "gt": subject})))
                db.execute("UPDATE images SET has_meta=true WHERE id=?", (id_,))
            db.commit()       # per file, for add_dir's reason
            yield str(p), id_, None
        except Exception as e:
            db.rollback()
            yield str(p), None, e


def sync_tags(db, ids):
    """Make `image_tags` say what `captions`' wd-tagger lists say, for `ids`.

    The table is `content_tags`' tag arm and nothing wrote it for three weeks:
    it stopped at 746,146 images while `captions` reached 3.93M, so the
    documented tag query missed four tagged images in five (entry 131). The
    view cannot unnest the comma list instead - `WHERE tag = ?` does not push
    through an unnest, and that plan is a parallel seq scan of `captions`
    (§ 14ih). So the list stays the source and this is the one statement pair
    every writer of it calls: the tagger's write, a retirement (the list is
    gone, so the rows go), a restore and the backfill. Replace, not upsert: a
    re-tag drops tags too. The caller's transaction.
    """
    ids = list(ids)
    db.execute("DELETE FROM image_tags WHERE image_id = ANY(?)"
               " AND source = 'wd-tagger'", (ids,))
    return db.execute(
        "INSERT INTO image_tags (image_id, tag, source, at)"
        " SELECT c.image_id, t, c.model, c.created_at FROM captions c,"
        " LATERAL unnest(string_to_array(c.text, ', ')) t"
        " WHERE c.image_id = ANY(?) AND c.model = 'wd-tagger' AND t <> ''"
        " ON CONFLICT DO NOTHING", (ids,)).rowcount


def retire_captions(db, ids, chunk=5000, keep=("gt-%", "dataset")):
    """Move the model-written captions of `ids` into `captions_retired`.

    The same rule as `retire`: nothing is deleted, it is moved somewhere one
    statement brings it back from -

        INSERT INTO captions SELECT * FROM captions_retired
            ON CONFLICT DO NOTHING;

    A table and not a second file. This used to ATTACH a sqlite database,
    which Postgres has no equivalent of and which was never what the rule
    wanted anyway - what it wanted was that the rows still exist somewhere,
    and a table in the same database is that, plus it is inside the backup.

    `keep` is what a re-caption cannot reproduce and what no stage will ever
    write again: `gt-%` is hand-typed in /label (the same exemption `retire`
    makes, and for the same reason), and `dataset` is the text the source
    shipped with the image - it describes the artwork, not our derived PNG, so
    the cleaner's damage never touched it.

    Chunked and committed per chunk: a 400k-row delete in one transaction is
    one long-lived snapshot that holds autovacuum off `captions` while every
    lane writes to it.

    Yields (done, moved) per chunk.
    """
    ids = list(ids)
    cond = " AND ".join(["model NOT LIKE ?"] * len(keep)) if keep else "true"
    args = list(keep)
    moved = 0
    for i in range(0, len(ids), chunk):
        part = ids[i:i + chunk]
        sel = f"image_id = ANY(?) AND {cond}"

        def move(part=part, sel=sel):
            # copy first, delete second, one transaction: a crash between them
            # must not be able to lose a caption
            db.execute(f"INSERT INTO captions_retired"
                       f" SELECT * FROM captions WHERE {sel}"
                       f" ON CONFLICT (image_id, model) DO UPDATE"
                       f" SET text=EXCLUDED.text, created_at=EXCLUDED.created_at",
                       [part] + args)
            n = db.execute(f"DELETE FROM captions WHERE {sel}",
                           [part] + args).rowcount
            sync_tags(db, part)
            return n

        # commit_retry, not a bare execute: this runs beside whatever else is
        # writing, and a repair that dies halfway is the one thing it must not do
        moved += commit_retry(db, move) or 0
        yield min(i + chunk, len(ids)), moved
