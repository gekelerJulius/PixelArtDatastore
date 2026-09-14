"""Walk directories, extract features, insert. Idempotent on path."""
import contextlib
import json
import os
import re
import time
from pathlib import Path

from . import features
from .db import commit_retry

# One list, used by the directory walker, the zip walker and the url matcher in
# scrape.py - they had drifted apart, so avif files were downloaded by one path
# and ignored by another. Anything Pillow can open is fair game; the extension
# is only a cheap prefilter, features.extract is what actually decides.
EXTS = {".png", ".gif", ".bmp", ".jpg", ".jpeg", ".jfif", ".webp", ".avif",
        ".tif", ".tiff"}
EXT_RE = re.compile(r"\.(" + "|".join(e[1:] for e in sorted(EXTS)) + r")\b", re.I)
COLS = ("path sha256 source license added_at width height pixel_scale n_colors "
        "palette has_alpha alpha_ratio format bytes phash dhash meta").split()


def _reject(db, path, reason, source, meta, sha=None):
    # named, not positional: `rejects` has gained a column twice, and a bare
    # VALUES list turns that into "7 columns but 6 values were supplied" on
    # every rejection the store makes - which is the scraper's hot path.
    db.execute("INSERT OR REPLACE INTO rejects (path, sha256, source, reason,"
               " meta, at) VALUES (?,?,?,?,?,?)",
               (path, sha, source, reason, meta, time.time()))
    return None


def retire(db, row, reason):
    """Move an images row into `rejects`, with every reference it owns.

    The one place a kept image becomes a rejected one: `pad filter` and the
    viewer's reject button both go through here, so they cannot drift. Nothing
    is destroyed - the file stays on disk and the rejects row holds the source
    and meta needed to put it back.
    """
    from . import embed
    from .db import vec_table

    vec_table(db, "emb_text", 1024)    # may not exist yet; the deletes need it
    # Keep the image vector before `forget` drops it. A retired image is the
    # only place a reject classifier's positive class can come from, and this
    # ran for months without it: 4,592 of 5,110 labelled suspect cards lost
    # theirs, leaving 4 positives against 484 keeps (§ 14co). Here and not
    # inside `forget`, whose other caller is `clean.py` dropping a *live*
    # image's vector so a re-cleaned file re-embeds - that one must not
    # preserve anything. See db.py for why this is not `emb_image`.
    #
    # INSERT OR REPLACE over a SELECT that is allowed to match nothing: an
    # image retired before it was ever embedded has no row, and re-retiring a
    # restored one must not fail on the id it already wrote.
    vec_table(db, embed.table_of("siglip2"), embed.IMAGE_MODELS["siglip2"][1])
    db.execute("INSERT OR REPLACE INTO emb_retired (image_id, embedding, at)"
               " SELECT image_id, embedding, ? FROM emb_image WHERE image_id = ?",
               (time.time(), row["id"]))
    embed.forget(db, row["id"])        # every image-vector table there is
    _reject(db, row["path"], reason, row["source"], row["meta"], row["sha256"])
    # no FK cascade is enabled and vec0 tables have none anyway, so every
    # reference goes explicitly.
    # `align` was missing from this list, and its row is not merely litter:
    # neighbors.PENDING is a query over `align`, so an orphaned row is an image
    # that stage can never write a caption for and never stops asking about - a
    # permanently non-empty pending set on a GPU stage, which is the one thing
    # every stage here is built not to have. It is also pure derived data: one
    # dot product rebuilds it.
    #
    # `verdicts` is deliberately NOT cleared, and that is not an oversight of
    # the same kind. It is hand-typed human judgement - 119 rows over 19 images
    # against a corpus of 1.2M - and the /label view's own flow writes one and
    # then retires the image ("a human says this is not pixel art"), so deleting
    # it here would delete the ruler as it is being written. An orphan verdict
    # costs nothing: nothing pends on this table, and `pad restore` can bring
    # the image back to meet its verdict again.
    # `gt-%` captions are exempt for that same reason - they are the subjects
    # typed by hand in /label, and that view's flow is type-then-reject, so
    # using the tool as designed was the cheapest way to lose one. The rule is
    # clear what is derived, keep what a human typed. It costs an `emb_text`
    # row under an id with no image: litter, not a stall, since that row leaves
    # the pending set the moment it is written.
    for sql in ("DELETE FROM captions WHERE image_id=? AND model NOT LIKE 'gt-%'",
                "DELETE FROM stats WHERE image_id=?",
                "DELETE FROM align WHERE image_id=?",
                "DELETE FROM emb_text WHERE image_id=?",
                "DELETE FROM dupes WHERE a=? OR b=?",
                "DELETE FROM images WHERE id=?"):
        db.execute(sql, (row["id"],) * sql.count("?"))
    db.commit()


def unusable(db, id_, why):
    """A stage could not read this image. Heal it or retire it - but never
    leave it pending.

    The pipeline runs the cheapest stage that has work, so a row that fails
    forever does not just fail: it starves every stage below it. One truncated
    derived PNG stalled the whole pipeline for nine hours this way.

    A broken derived file is repairable (drop it and the clean stage rebuilds
    it from the original); a broken original is not, so the row goes to
    `rejects`, where `pad restore` can bring it back. Clean points a row at its
    own original when it fails, so the two rounds terminate.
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
    retire(db, row, f"unreadable: {why}")
    return "retired"


# the merged-recolour candidates `retire_family` decodes: an image's `dupes`
# rows average 44 and reach 3,678, and a person's reject runs inside a click
MERGED_CANDIDATES = 50
RELATED = {"copy", "recolour", "recolour-merged"}


def retire_family(db, row, reason):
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
    is `<reason>: recolour of <path>`, because `rejects` keeps nothing about
    the pixels to find it by.
    """
    from . import variants

    fam = ("SELECT * FROM images WHERE sha256 = ? OR (shape_sha = ? AND shape_sha <> ''"
           " AND coalesce(true_colors, n_colors) > 1)")
    rows = {r["id"]: r for r in db.execute(fam, (row["sha256"], row["shape_sha"] or ""))}
    mine = row["clean_path"] or row["path"]
    for c in db.execute(
            "SELECT i.*, max(coalesce(d.cos, 0)) near FROM (SELECT b o, cos FROM dupes WHERE a = ?1"
            "   UNION ALL SELECT a, cos FROM dupes WHERE b = ?1) d JOIN images i ON i.id = d.o"
            # `+`: on the bare columns sqlite drives the join from idx_dims,
            # every image of that size in the corpus per click
            " WHERE +i.width = ?2 AND +i.height = ?3 GROUP BY i.id ORDER BY near DESC LIMIT ?4",
            (row["id"], row["width"], row["height"], MERGED_CANDIDATES)).fetchall():
        theirs = c["clean_path"] or c["path"]
        if c["id"] not in rows and (variants.relation(mine, theirs)[0]
                                    or variants.relation(theirs, mine)[0]) in RELATED:
            rows |= {r["id"]: r for r in db.execute(fam, (c["sha256"], c["shape_sha"] or ""))}
            rows.setdefault(c["id"], c)
    kept = {i for i, in db.execute(
        "SELECT image_id FROM verdicts WHERE ok = 1 AND model LIKE 'reject%'"
        f" AND image_id IN ({','.join('?' * len(rows))})", list(rows))} if rows else set()
    retire(db, row, reason)
    out = [row["id"]]
    for i, r in rows.items():
        if i != row["id"] and i not in kept:
            retire(db, r, reason if r["sha256"] == row["sha256"]
                   else f"{reason}: recolour of {row['path']}")
            out.append(i)
    return out


def restore(db, like="unreadable:%", relation=None, relation_not=None, path=None,
            copies=False, workers=8):
    """Put rejected paths back through `add`. Yields (path, id_or_None).

    The inverse of `retire`, for when a rule was wrong: the rejects row is
    dropped first, so an image the current rules still dislike simply lands
    back in `rejects` with the reason it earns today.

    `relation` filters on what `variants.audit` decided this file actually was,
    as a SQL LIKE - `'copy'` for the ones the duplicate rule was right about,
    and anything else for the ones it was not. Without it a
    `--reason 'duplicate%'` run brings back the true copies too. A positive
    LIKE also drops the NULLs, so `relation_not` is the complement that keeps
    them: `--relation-not copy` is TODO entry 16's restore, every duplicate
    retirement except the proved copies, including the 87,714 whose keeper was
    itself retired and so could never be audited.

    `copies` widens `path` to every row of that reason with the same bytes,
    and to the recolours retired as `<like>: recolour of <path>` - what
    `retire_family` took, and so what undoing it brings back. `like` has to be
    the literal reason there, which is how both of its callers pass it.

    A duplicate's edge goes into `dupe_edges` in the same transaction that
    deletes its rejects row: the reason is the only place the keeper is named,
    and § 14ca's restore lost it for 12,930 images by deleting it first.
    """
    from . import dupes
    from .util import tmap

    w, args = "reason LIKE ?", [like]
    if relation:
        w += " AND relation LIKE ?"
        args.append(relation)
    if relation_not:
        w += " AND (relation IS NULL OR relation NOT LIKE ?)"
        args.append(relation_not)
    if path and copies:
        # ponytail: the `reason = ?` arm scans `rejects` (0.54s over 659,268
        # rows) because nothing indexes reason; an undo click can afford it,
        # and an index there is DDL plus a migration
        w = (f"({w} AND (path = ? OR sha256 = (SELECT sha256 FROM rejects WHERE path = ?)))"
             " OR reason = ?")
        args += [str(path), str(path), f"{like}: recolour of {path}"]
    elif path:
        w += " AND path = ?"
        args.append(str(path))

    def one(r, feats):
        db.execute(dupes.from_rejects() + " AND r.path = ?", (r["path"],))
        db.execute("DELETE FROM rejects WHERE path=?", (r["path"],))
        return add(db, r["path"], r["source"] or "local", meta=r["meta"], feats=feats)

    def extract(r):
        # on a worker, for `add`'s own reason: ~108ms of decode and hashing a
        # file, which on this thread held § 14ca's restore to 26 rows/s. None
        # hands the file back to add(), which re-extracts and records the error.
        try:
            return features.extract(r["path"])
        except Exception:
            return None

    # through the retry, not a bare commit: bringing 88k recolours back is
    # hours of writing beside a captioner and a scraper, and the whole point of
    # the restore is that it can be interrupted and continued - the rejects row
    # is still there for anything this pass has not reached.
    rows = db.execute(f"SELECT * FROM rejects WHERE {w}", args).fetchall()
    for r, f in zip(rows, tmap(extract, rows, workers=workers)):
        yield r["path"], commit_retry(db, lambda r=r, f=f: one(r, f))


def add(db, path, source="local", license=None, meta=None, feats=None) -> int | None:
    """Returns the new image id, or None if the path is known or was filtered out.

    Filtering happens here rather than in a later stage because here is where
    every ingest path meets: a broken file that never becomes an images row
    costs no clean, no embed and no VLM time, and every stage downstream
    inherits the guarantee for free.
    """
    path = str(Path(path).resolve())
    if db.execute("SELECT 1 FROM images WHERE path=?", (path,)).fetchone():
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
        "added_at": time.time(),
    }
    cur = db.execute(
        f"INSERT INTO images ({','.join(COLS)}) VALUES ({','.join('?' * len(COLS))})",
        [row[c] for c in COLS],
    )
    # a path cannot be both an image and a reject. It happens when a sheet is
    # unsplit and then split again by a later detector: the cells come back on
    # the same paths, and the rejects rows they left behind would make `pad
    # restore` walk over live images.
    db.execute("DELETE FROM rejects WHERE path=?", (path,))
    return cur.lastrowid


def add_dir(db, root, source="local", license=None):
    """Yields (path, id_or_None, error_or_None) as it goes."""
    for n, p in enumerate(sorted(Path(root).rglob("*"))):
        if p.suffix.lower() not in EXTS or not p.is_file():
            continue
        try:
            yield str(p), add(db, p, source, license), None
        except Exception as e:  # a corrupt download must not kill the run
            yield str(p), None, e
        if n % 500 == 0:  # don't hold 100k rows in one transaction
            db.commit()
    db.commit()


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
    n = 0
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in EXTS or not p.is_file():
            continue
        cls, subject = path_label(p, root)
        try:
            feats = features.extract(p)
            row = db.execute("SELECT id FROM images WHERE sha256=? ORDER BY id",
                             (feats["sha256"],)).fetchone()
            id_ = row[0] if row else add(db, p, source, license, feats=feats)
            if id_ is not None:
                db.execute(
                    "INSERT OR REPLACE INTO captions VALUES (?,'dataset',?,?)",
                    (id_, subject, time.time()))
                # json_patch, not a meta= on add(): the row may be an existing
                # one with a reddit title in it that must survive. gt_class is
                # deliberately not `tags`, which attrs.raw_text feeds to the
                # merge model as the artist's own words - the label must not
                # leak into the captions it is there to score.
                db.execute("UPDATE images SET meta=json_patch(COALESCE(meta,'{}'),?)"
                           " WHERE id=?",
                           (json.dumps({"gt_class": cls, "gt": subject}), id_))
            yield str(p), id_, None
        except Exception as e:
            yield str(p), None, e
        if (n := n + 1) % 200 == 0:
            db.commit()
    db.commit()


def retire_captions(db, ids, out, chunk=5000, keep=("gt-%", "dataset")):
    """Move the model-written captions of `ids` into a separate sqlite file.

    The same rule as `retire`: nothing is deleted, it is moved somewhere a
    single INSERT ... SELECT brings it back from -

        ATTACH '<out>' AS bak;
        INSERT OR IGNORE INTO captions SELECT * FROM bak.captions;

    `keep` is what a re-caption cannot reproduce and what no stage will ever
    write again: `gt-%` is hand-typed in /label (the same exemption `retire`
    makes, and for the same reason), and `dataset` is the text the source
    shipped with the image - it describes the artwork, not our derived PNG, so
    the cleaner's damage never touched it.

    Chunked and committed per chunk because a 400k-row delete in one
    transaction holds the write lock for minutes, which is exactly what the
    other lanes' busy_timeout is not for.

    Yields (done, moved) per chunk.
    """
    import sqlite3

    ids = list(ids)
    db.execute("ATTACH DATABASE ? AS bak", (str(out),))
    try:
        db.execute("CREATE TABLE IF NOT EXISTS bak.captions"
                   " (image_id INTEGER NOT NULL, model TEXT NOT NULL,"
                   "  text TEXT NOT NULL, created_at REAL NOT NULL,"
                   "  PRIMARY KEY (image_id, model))")
        db.commit()
        cond = " AND ".join(["model NOT LIKE ?"] * len(keep)) if keep else "1"
        args = list(keep)
        moved = 0
        for i in range(0, len(ids), chunk):
            part = ids[i:i + chunk]
            q = ",".join("?" * len(part))
            sel = f"image_id IN ({q}) AND {cond}"

            def move(part=part, sel=sel):
                # copy first, delete second, one transaction: a crash between
                # them must not be able to lose a caption
                db.execute(f"INSERT OR REPLACE INTO bak.captions"
                           f" SELECT * FROM main.captions WHERE {sel}", part + args)
                return db.execute(f"DELETE FROM main.captions WHERE {sel}",
                                  part + args).rowcount

            # commit_retry, not a bare execute: this runs beside whatever else
            # is writing (the re-clean pass commits per row), and a repair that
            # dies of `database is locked` halfway is the one thing it must not do
            moved += commit_retry(db, move) or 0
            yield min(i + chunk, len(ids)), moved
    finally:
        with contextlib.suppress(sqlite3.OperationalError):
            db.execute("DETACH DATABASE bak")
