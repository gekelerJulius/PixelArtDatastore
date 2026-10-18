"""Delete what a rejection no longer needs on disk. The rows always stay.

The corpus grew past the disk: 1.47M `rejects` rows still held 128 GB of
image files and `derived/` still held 42 GB of cleaned PNGs for images that
are not in `images` any more. Nothing here touches a row - "never delete an
image, a row, or a file" is about the *judgement* being reversible, and what
makes it reversible is the row - which is never deleted now, only marked
`state <> 'live'` - the url inside its `meta`, and its SigLIP2 vector, which
stays in `emb_image` under the id the image keeps.
The bytes on disk are the one part of that which is re-fetchable.

A purged path restores safely without a special case: `ingest.restore` hands
the missing file to `features.extract`, which fails, and `add` writes it back
to `rejects` as `unreadable:` - it never becomes an images row pointing at
nothing. Re-downloading from `meta.url` first is the missing half, and is not
written until someone actually needs to restore one.
"""
import contextlib
import json
import os

from .db import STORE, _sql, commit_retry

# Two tiers, because they differ in what is worth keeping, not in how they are
# deleted. DETERMINISTIC rejections are a rule about the file itself (it is
# blank, it is 6x6, it is a byte-identical copy of a file we kept) - re-deriving
# the answer costs nothing and nothing downstream wants the pixels. REVIEW
# rejections are a model's or a person's judgement, so they keep their vector
# in `emb_image` as a training negative and their url in `meta`.
# `manual_review` is not in the purgable half: measured 2026-10-09 on 200 rows
# of the tier, only 13.5% [0.091, 0.190] of its urls serve the row's own bytes,
# and 80% of the tier is a sheet cell cut by the cutter deleted in b36f521,
# which no page leads back to (0/157 [0.000, 0.023]) - its file is the only
# copy, so a purge there is not reversible (§ 14hk).
DETERMINISTIC = ("blank%", "too small%", "placeholder%", "unreadable:%",
                 "duplicate%", "unsplit%", "source:%", "snow:%",
                 "%re-ingested from sprites.npy", "vendor contact sheet%")
REVIEW = ("reject_suspect%", "medium:%")
# The reject stage's retirements were in no tier and held ~880 GB when the disk
# reached 57 MB free (2026-10-11). Their urls still serve the row's own bytes:
# pixilart 144/150 = 0.960 [0.915, 0.985], reddit-authors 150/150 [0.976, 1],
# spriters archives 59/60 = 0.983 [0.911, 1.000] - those three are 98% of the
# tier's bytes. The file is what a re-scored gate or a new representation would
# read, so the tier went to a budget (`gb`) at first; the disk reached 0 bytes
# free again the next day (2026-10-12) and the owner asked for all of it but a
# sample, which is SAMPLE below.
GATE = ("reject_gate%",)
TIERS = {"deterministic": DETERMINISTIC, "review": REVIEW, "gate": GATE}
# a retirement younger than this keeps its file, so a fresh rule's output can
# still be looked at (/rejects, a `gate_deck.py --retired` deck) before it goes
GRACE = "1 day"
# One unlabelled retired row in this many keeps its file, in every tier: a few
# thousand bad images to compare against or to learn on (owner, 2026-10-12).
# Membership is the id, so a second pass keeps the same files and the sample
# does not shrink by 1/SAMPLE each time the purge runs.
SAMPLE = 500

# Every image a person has answered a question about. Its file is kept by
# default: a label outlives the model it was collected for, and a new
# representation of the same image needs the pixels. By 2026-09-26 the purge had
# taken the file behind 7,285 of the 7,306 reject positives, so no new vector
# could be scored against the reject head at all (entry 98).
LABELLED = ("SELECT image_id FROM verdicts"
            " UNION SELECT image_id FROM image_facts WHERE source = 'human'"
            " UNION SELECT id FROM images WHERE human_medium IS NOT NULL"
            " UNION SELECT a_id FROM pair_verdicts UNION SELECT b_id FROM pair_verdicts"
            # the /label deck's answers: 280 retired rows had one and nothing above (2026-10-12).
            # other_id is NULL on a one-image card, and one NULL makes NOT IN keep every row
            " UNION SELECT image_id FROM answers"
            " UNION SELECT other_id FROM answers WHERE other_id IS NOT NULL")

# What survives a --meta trim on the deterministic tier. Everything dropped is
# prose about the *post* (description, tags, collections), which is 4.7 KB per
# row on the opengameart rows and repeated once per zip member; what is kept is
# how you find the file again and who made it.
KEEP = {"url", "page", "post_id", "sub", "id", "title", "author", "author_id", "license",
        "created", "score", "sheet_of", "cell"}


def files(db, tier, apply=False, report=20_000, labelled=False, gb=None, grace=GRACE):
    """Unlink the image file behind every reject in `tier`, and the `derived/`
    file `clean` wrote for it. Returns (n, bytes).

    The derived half was missing until 2026-10-12: `derived()` keeps any file a
    row names, retired or not, so ~390 GB of derived/ belonged to rows whose
    original was already purged (1-in-200 id sample). It is named by the row's
    id, so no live row shares it, and `clean_path` goes back to NULL with it -
    a restored row is then `clean`-pending rather than a GPU stage's dangling
    path.

    A LABELLED image keeps its file unless `labelled` says otherwise, and so
    does one row in SAMPLE. With `gb`
    the rows come in random order and the pass stops once that much is freed.

    Only a path under STORE is ever unlinked. 232 thousand rows name a file
    somewhere else on this machine (the seed datasets, the owner's own
    project), and without this the deterministic tier had removed 11 of
    /home/juli/Projects/TheKnownWorld/assets' files - "blank", "too small" -
    of which this store was never the owner (found 2026-10-11).

    An archive member (`<sha1>!member.png`) is a real file the scraper wrote,
    and goes like any other; a path already gone is skipped. The
    NOT EXISTS guard is belt and braces - `add` drops a rejects row the moment
    that path becomes an image again - but a file deleted out from under a live
    row is the one mistake here that is not reversible.
    """
    n = tot = 0
    der, gone = str(STORE / "derived") + os.sep, []
    # a named cursor, WITH HOLD so `_unclean`'s commits do not close it: the
    # fetchall this was held every retired row under STORE at once and was
    # oom-killed at the scope's 8G every minute for a day (1,362 kills to
    # 2026-10-18), so the purge freed nothing while the disk filled
    cur = db.pg.cursor("purge", withhold=True)
    cur.execute(_sql(
            "SELECT id, path, clean_path FROM images WHERE state <> 'live' AND starts_with(path, ?)"
            f" AND coalesce(retired_at, '-infinity') < now() - interval '{grace}'"
            f" AND id % {SAMPLE} <> 0"
            # a dealt card nobody has answered yet: 9,248 medium cards sat on
            # retired rows whose derived file is all the deck has left to show
            " AND id NOT IN (SELECT image_id FROM image_facts WHERE attr LIKE '%:card')" +
            ("" if labelled else f" AND id NOT IN ({LABELLED})") + " AND (" +
            " OR ".join("reason LIKE ?" for _ in TIERS[tier]) + ")" +
            (" ORDER BY random()" if gb else ""), True),
            (str(STORE) + os.sep, *TIERS[tier]))
    for id_, path, clean in cur:
        if gb and tot >= gb * 2**30:
            break
        mine = clean and clean != path and clean.startswith(der)
        sz = 0
        for p in (path, clean) if mine else (path,):
            try:
                sz += os.path.getsize(p)
            except OSError:
                continue
            if apply:
                os.remove(p)
        if mine and apply:
            gone.append((id_,))
            if len(gone) >= report:
                _unclean(db, gone)
                gone = []
        if not sz:
            continue
        n, tot = n + 1, tot + sz
        if n % report == 0:
            print(f"  {n:,} rows, {tot / 2**30:.1f} GB", flush=True)
    cur.close()
    _unclean(db, gone)
    return n, tot


def _unclean(db, ids):
    commit_retry(db, lambda: db.executemany(
        "UPDATE images SET clean_path = NULL WHERE id = ? AND state <> 'live'", ids))

def derived(db, apply=False, report=200_000):
    """Drop `derived/*.png` that no live `clean_path` names. Returns (n, bytes).

    Pure derived data: `clean` rebuilds one in ~0.1s, and the only reader is an
    images row that no longer exists. The set of live paths is held in memory
    (2.2M strings) because the alternative is 4.7M indexed lookups.
    """
    live = {p for (p,) in db.execute(
        "SELECT clean_path FROM images WHERE clean_path IS NOT NULL")}
    n = tot = 0
    for e in os.scandir(STORE / "derived"):
        if e.path in live:
            continue
        sz = e.stat().st_size
        if apply:
            os.remove(e.path)
        n, tot = n + 1, tot + sz
        if n % report == 0:
            print(f"  {n:,} files, {tot / 2**30:.1f} GB", flush=True)
    return n, tot


def meta(db, apply=False, chunk=20_000):
    """Strip the post's prose from deterministic rejects' meta. Returns (n, bytes).

    `rejects` is 6.9 GB of a 39 GB database and most of it is one
    opengameart description repeated once per file in the zip. Deterministic
    only: the review tier's meta is what a re-download and a second look need.
    Commits per chunk - one transaction over 700k rows is a write lock the
    scraper waits out.
    """
    rows = db.execute(
        "SELECT i.path, s.meta FROM images i JOIN image_side s"
        " ON s.image_id = i.id WHERE i.state <> 'live' AND s.meta IS NOT NULL"
        " AND (" + " OR ".join("i.reason LIKE ?" for _ in DETERMINISTIC) + ")",
        DETERMINISTIC).fetchall()
    n = saved = 0
    todo = []
    for path, d in rows:
        # jsonb, so it arrives as a dict rather than as text to parse
        if not isinstance(d, dict) or d.keys() <= KEEP:
            continue
        small = {k: v for k, v in d.items() if k in KEEP}
        n, saved = n + 1, saved + len(json.dumps(d)) - len(json.dumps(small))
        todo.append((json.dumps(small), path))
        if apply and len(todo) >= chunk:
            commit_retry(db, lambda t=todo: db.executemany(
                "UPDATE image_side SET meta=? WHERE image_id ="
                " (SELECT id FROM images WHERE path=?)", t))
            todo = []
            print(f"  {n:,} rows, {saved / 2**30:.1f} GB of json", flush=True)
    if apply and todo:
        commit_retry(db, lambda t=todo: db.executemany(
            "UPDATE image_side SET meta=? WHERE image_id ="
            " (SELECT id FROM images WHERE path=?)", t))
    return n, saved


def copies(db, apply=False, chunk=5_000, report=100_000):
    """Drop the `derived/*.png` that are a re-encode of an unchanged original.

    71% of derived/ - 2,661,644 files, 327 GB of a 1.34 TB store - belongs to a
    row `clean` decided nothing about: a lossless file, already at its native
    grid, under features.MAX_PIXELS. restore() hands those pixels straight back,
    so the derived PNG measured 1.01x the original it was copied from. Pointing
    `clean_path` at that original is the same pixels for every reader, and it is
    the state an unreadable file already lands in (clean.run's error path).

    `Image.open(path).size` is the one thing the row cannot answer: `width` is
    already post-fit, so a capped original looks equal to its own derived file.
    A header read, no decode. The two readers that skip fit() - variants.signature
    and groups.cells - are why it has to be asked at all.

    The row is written before the file is unlinked: an orphan PNG is one
    `pad purge --derived` away, a clean_path naming nothing starves every GPU
    stage below it.
    """
    from PIL import Image

    rows = db.execute(
        "SELECT id, path, clean_path, width, height FROM images"
        " WHERE clean_path IS NOT NULL AND clean_path <> path"
        "   AND was_lossy IS FALSE AND native_w = width"
        "   AND native_h = height").fetchall()
    n = tot = seen = 0
    todo = []
    for r in rows:
        seen += 1
        if seen % report == 0:
            print(f"  {seen:,} examined, {n:,} copies, {tot / 2**30:.1f} GB", flush=True)
        try:
            sz = os.path.getsize(r["clean_path"])
            with Image.open(r["path"]) as im:
                if im.size != (r["width"], r["height"]):
                    continue
        except (OSError, ValueError):
            continue          # unreadable original: keep the derived copy
        n, tot = n + 1, tot + sz
        todo.append((r["id"], r["clean_path"]))
        if apply and len(todo) >= chunk:
            _drop(db, todo)
            todo = []
    if apply and todo:
        _drop(db, todo)
    return n, tot


def _drop(db, todo):
    commit_retry(db, lambda: db.executemany(
        "UPDATE images SET clean_path = path WHERE id = ?", [(i,) for i, _ in todo]))
    for _, p in todo:
        try:
            os.remove(p)
        except OSError:
            pass


def _recompress_one(job):
    """Worker: rewrite one derived PNG as lossless WebP. Returns (id, new, saved)."""
    from PIL import Image

    from .clean import WEBP_MAX, _ext, _save

    id_, old = job
    try:
        was = os.path.getsize(old)
        with Image.open(old) as im:
            img = im.convert("RGBA")
        if max(img.size) > WEBP_MAX:
            return id_, None, 0
        new = os.path.splitext(old)[0] + "." + _ext(*img.size)
        _save(img, new)
        os.replace(new + ".tmp", new)
    except (Exception, MemoryError):
        return id_, None, 0
    return id_, new, was - os.path.getsize(new)


def recompress(db, apply=False, chunk=2_000, report=20_000):
    """Rewrite the derived files `clean` actually produced as lossless WebP.

    The other half of `copies`: 907,452 files, 133 GB, that are a real repair -
    a palette rebuilt or a grid collapsed - so the pixels have to be kept
    somewhere. WebP lossless measured 0.373x on 300 of them and 3.8ms against
    PNG's 4.3ms to read back, so this is smaller *and* faster for every stage
    below. See clean._save for why `exact` is not optional.

    The old file is unlinked only after its row names the new one, for
    `copies`' reason: an orphan is one `pad purge --derived` away, a clean_path
    naming nothing starves every GPU stage under it.
    """
    from .util import imap

    rows = db.execute(
        "SELECT id, clean_path FROM images"
        " WHERE clean_path IS NOT NULL AND clean_path <> path"
        "   AND clean_path LIKE '%.png'"
        "   AND NOT (was_lossy IS FALSE AND native_w = width"
        "            AND native_h = height)"
    ).fetchall()
    if not apply:
        n = tot = 0
        for r in rows:
            try:
                tot += os.path.getsize(r["clean_path"])
            except OSError:
                continue
            n += 1
        return n, int(tot * (1 - 0.373))   # the measured ratio, not a guess
    n = tot = 0
    todo = []
    for id_, new, saved in imap(_recompress_one, [(r["id"], r["clean_path"])
                                                  for r in rows]):
        if new is None:
            continue
        todo.append((id_, new))
        n, tot = n + 1, tot + saved
        if len(todo) >= chunk:
            _swap(db, todo)
            todo = []
            print(f"  {n:,} files, {tot / 2**30:.1f} GB", flush=True)
    if todo:
        _swap(db, todo)
    return n, tot


def _swap(db, todo):
    old = dict(db.execute(
        "SELECT id, clean_path FROM images WHERE id = ANY(?)",
        ([i for i, _ in todo],)).fetchall())
    commit_retry(db, lambda: db.executemany(
        "UPDATE images SET clean_path = ? WHERE id = ?", [(p, i) for i, p in todo]))
    for i, p in todo:
        if old.get(i) and old[i] != p:
            try:
                os.remove(old[i])
            except OSError:
                pass


def links(db, apply=False, report=20_000):
    """Point byte-identical originals at one inode. Returns (n, bytes).

    105,495 live files are a second copy of a file another live row already has -
    107.9 GB across 143,871 sha256 groups, every one of them on its own inode.
    (The query finds 301,755 surplus *rows*; two thirds of them are zip members,
    where there is no file to link - hence the NOT LIKE and the small gap in
    bytes.) This is
    not `pad dupes --apply`: no row moves, no judgement is made, and a duplicate
    stays the relation it is (`dupe_edges`). Two paths simply name one set of
    bytes, which is what they already were.

    Safe because nothing in this repo writes an original in place - `clean`
    writes to `derived/`, and the one `os.remove` on an image file is `files()`
    above, where a hardlink is exactly right: the bytes go when the last path
    lets go of them. The stored sha256 is *not* trusted to decide it -
    filecmp compares the files themselves, because a wrong hash here would
    overwrite one image with another and that is the one thing in this store
    with no way back. Backups need `rsync -H` to keep the sharing.
    """
    import filecmp

    rows = db.execute(
        "SELECT sha256, array_agg(path) ps FROM images"
        " WHERE path NOT LIKE '%!%' GROUP BY sha256 HAVING count(*) > 1").fetchall()
    n = tot = 0
    for _, paths in rows:
        try:
            keep, kst = paths[0], os.stat(paths[0])
        except OSError:
            continue
        for p in paths[1:]:
            try:
                st = os.stat(p)
                if st.st_ino == kst.st_ino or not filecmp.cmp(keep, p, shallow=False):
                    continue
            except OSError:
                continue
            if apply:
                # link beside it, then rename over: a crash must never leave a
                # live row naming nothing.
                tmp = p + ".link"
                try:
                    os.link(keep, tmp)
                    os.replace(tmp, p)
                except OSError:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp)
                    continue
            n, tot = n + 1, tot + st.st_size
            if n % report == 0:
                print(f"  {n:,} files, {tot / 2**30:.1f} GB", flush=True)
    return n, tot


def _write(path, blob):
    """Put bytes back at a path that is gone, never over one that exists."""
    if os.path.exists(path):
        return 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        f.write(blob)
    os.replace(path + ".tmp", path)
    return len(blob)


def _download(job):
    """Worker: {sha256: bytes} for one url, an archive's members included."""
    import hashlib
    import io
    import zipfile

    from . import scrape

    url, page = job
    try:
        blob = scrape.get(url, referer=page, accept=scrape.IMAGE_ACCEPT, timeout=30, retries=2)
    except Exception as e:
        return url, {}, e
    blobs = [blob]
    if zipfile.is_zipfile(io.BytesIO(blob)):
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            blobs = [b for _, b in scrape._zip_images(zf)]
    return url, {hashlib.sha256(b).hexdigest(): b for b in blobs}, None


def refetch(db, workers=8, report=500):
    """Download the purged file of every LABELLED image back to its own path.
    Returns (n, bytes).

    Only bytes whose sha256 equals the row's are written, so a url that now
    serves something else writes nothing; no row is touched. Two routes:

    * a harvested file is named `<sha1(url)>.<ext>` or `<sha1(url)>!<member>`
      (scrape.harvest), so the url is found by hashing `seen`'s landed urls;
      one archive is fetched once for all its members;
    * `hf:opengameart` came out of the HF dataset's zips, which huggingface_hub
      keeps in its cache, and is re-extracted from them.

    Sheet cells (`sheets/`) are not reachable: the cutter that wrote them was
    deleted with the concept (b36f521), and a re-cut is not byte-identical.
    """
    import hashlib
    import re
    import zipfile

    from . import scrape
    from .util import tmap

    rows = [r for r in db.execute(
        "SELECT i.path, i.sha256, i.source, s.meta->>'page' page FROM images i"
        " LEFT JOIN image_side s ON s.image_id = i.id"
        f" WHERE i.id IN ({LABELLED})").fetchall() if not os.path.exists(r["path"])]
    print(f"refetch: {len(rows):,} labelled images have no file", flush=True)
    n = tot = 0

    oga = {r["path"]: r["sha256"] for r in rows if r["source"] == "hf:opengameart"}
    if oga:
        from huggingface_hub import hf_hub_download, list_repo_files
        repo = "nyuuzyou/OpenGameArt-Mixed-Licenses"
        for f in sorted(f for f in list_repo_files(repo, repo_type="dataset")
                        if f.startswith("2D_Art") and f.endswith(".zip")):
            with zipfile.ZipFile(hf_hub_download(repo, f, repo_type="dataset")) as zf:
                for name, blob in scrape._zip_images(zf):
                    # scrape._ingest_bytes' naming, so the path is the row's
                    p = str(scrape.DATA / "oga" / re.sub(r"[^\w.!-]+", "_", name)[-120:])
                    if oga.get(p) == hashlib.sha256(blob).hexdigest():
                        b = _write(p, blob)
                        n, tot = n + bool(b), tot + b
            print(f"  {f}: {n:,} files, {tot / 2**20:.0f} MB", flush=True)

    stem = re.compile(r"^([0-9a-f]{40})[.!]")
    want = {}                                 # sha1(url) -> [row]
    for r in rows:
        m = stem.match(os.path.basename(r["path"]))
        if m and r["source"] != "hf:opengameart":
            want.setdefault(m.group(1), []).append(r)
    urls = {}
    for (u,) in db.execute("SELECT url FROM seen WHERE image_id IS NOT NULL AND source = ANY(?)",
                           (list({r["source"] for v in want.values() for r in v}),)):
        h = hashlib.sha1(u.encode()).hexdigest()
        if h in want:
            urls[u] = want[h]
    print(f"refetch: {len(urls):,} urls for {sum(map(len, urls.values())):,} of"
          f" {sum(map(len, want.values())):,} harvested files", flush=True)
    done = fail = 0
    for url, got, err in tmap(_download, [(u, v[0]["page"]) for u, v in urls.items()], workers):
        done += 1
        fail += err is not None
        for r in urls[url]:
            if r["sha256"] in got:
                b = _write(r["path"], got[r["sha256"]])
                n, tot = n + bool(b), tot + b
        if done % report == 0:
            print(f"  {done:,}/{len(urls):,} urls, {fail:,} failed, {n:,} files", flush=True)
    return n, tot
