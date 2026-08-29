"""`pad <command>` — the one entry point to everything in this package.

Structure, so a new command is obvious to add: every command is a
`cmd_<name>(db, args)` function paired with an `add_<name>(parser)` that
declares its flags. `COMMANDS` below maps the subcommand name to that pair, and
that mapping is the only place the two halves meet — there is no dispatch chain
to keep in sync.

Commands do presentation only. All the work lives in the module they import,
and every import is inside the function on purpose: `pad stats` must not pay for
loading torch, and torch is 4 seconds.
"""
import argparse
import time

from .db import DB_PATH, connect


# --- ingest and curation ----------------------------------------------------

def add_ingest(p):
    p.add_argument("path")
    p.add_argument("--source", default="local")
    p.add_argument("--license")


def cmd_ingest(db, args):
    """Add a directory of images."""
    from . import ingest

    added = skipped = failed = 0
    for path, id_, err in ingest.add_dir(db, args.path, args.source, args.license):
        if err:
            failed += 1
            print(f"  !! {path}: {err}")
        else:
            added += id_ is not None
            skipped += id_ is None
    print(f"added {added}, already known {skipped}, failed {failed}")


def add_filter(p):
    p.add_argument("--apply", action="store_true",
                   help="actually move them (default: report)")


def cmd_filter(db, args):
    """Re-apply the ingest filter to rows already in the db.

    The same rule as ingest, over the columns already stored: no file is
    reopened, so a 400k-row corpus is rechecked in seconds.
    """
    from collections import Counter

    from . import features, ingest

    hits = [(r, w) for r in db.execute("SELECT * FROM images").fetchall()
            if (w := features.reject(r))]
    print(Counter(w for _, w in hits) or "nothing to filter")
    if not args.apply:
        print(f"{len(hits)} rows; --apply to move them to `rejects`")
        return
    for r, why in hits:
        ingest.retire(db, r, why)
    print(f"moved {len(hits)} rows to `rejects` (files untouched)")


def add_reject(p):
    p.add_argument("where", help="SQL over the images table, e.g. \"source='reddit:godot'\"")
    p.add_argument("--reason", default="manual")
    p.add_argument("--apply", action="store_true", help="actually move them (default: count)")


def cmd_reject(db, args):
    """Retire images matching a SQL filter."""
    from . import ingest

    rows = db.execute(f"SELECT * FROM images WHERE ({args.where})").fetchall()
    if not args.apply:
        print(f"{len(rows)} rows match; --apply to move them to `rejects`")
        return
    for r in rows:
        ingest.retire(db, r, args.reason)
    print(f"moved {len(rows)} rows to `rejects` (files untouched)")


def add_restore(p):
    p.add_argument("--reason", default="unreadable:%", help="SQL LIKE over the reason")


def cmd_restore(db, args):
    """Re-ingest rejected paths (a rule was wrong)."""
    from . import ingest

    back = gone = 0
    for path, id_ in ingest.restore(db, args.reason):
        back += id_ is not None
        gone += id_ is None
        print(f"  {'ok ' if id_ else '!! '} {path}", flush=True)
    print(f"restored {back}, still rejected {gone}")


def add_dupes(p):
    p.add_argument("--threshold", type=int, default=8, help="max phash Hamming distance")
    p.add_argument("--similarity", type=float, default=0.95, help="min embedding cosine")


def cmd_dupes(db, args):
    """Find and record duplicates by bytes, perceptual hash and embedding."""
    from . import dupes

    methods = [("sha256", dupes.exact(db)),
               ("phash", dupes.near(db, "phash", args.threshold)),
               ("dhash", dupes.near(db, "dhash", args.threshold))]
    for table, name in [("emb_image", "clip"), ("emb_text", "text")]:
        if _has_table(db, table):
            methods.append((name, dupes.semantic(db, table, args.similarity)))
    for method, pairs in methods:
        pairs = list(pairs)
        dupes.record(db, pairs, method)
        print(f"{method}: {len(pairs)} pairs")


# --- the model stages -------------------------------------------------------

def add_clean(p):
    p.add_argument("--limit", type=int)
    p.add_argument("--where", default="1")


def cmd_clean(db, args):
    """Restore native resolution and palette."""
    from . import clean

    changed = failed = 0
    for _, info, err in clean.run(db, args.limit, args.where):
        failed += err is not None
        changed += err is None and (info["was_lossy"] or info["scale"] > 1)
    print(f"cleaned, {changed} images restored to native form, {failed} failed")


def add_split(p):
    p.add_argument("--limit", type=int)
    p.add_argument("--where", default="1")
    p.add_argument("--redo", action="store_true",
                   help="re-examine images already checked (after a detector change)")


def cmd_split(db, args):
    """Cut sprite sheets and tilesets into their cells."""
    from . import groups

    sheets = cells = seen = suspect = 0
    for _, n in groups.run(db, args.limit, args.where, redo=args.redo):
        seen += 1
        sheets += n > 0
        cells += max(n, 0)
        suspect += n == groups.SUSPECT
    print(f"{seen} examined, {sheets} sheets cut into {cells} sprites,"
          f" {suspect} suspected sheets left whole")


def add_embed(p):
    from .embed import IMAGE_MODELS
    p.add_argument("kind", default="both", nargs="?",
                   help="text, both, or an image model: " + ", ".join(IMAGE_MODELS))
    p.add_argument("--limit", type=int)


def cmd_embed(db, args):
    """Compute image and/or description vectors."""
    from . import embed

    kinds = ["siglip2", "naflex", "text"] if args.kind == "both" else [args.kind]
    for kind in kinds:
        run = (embed.run_texts if kind == "text"
               else lambda db, limit, k=kind: embed.run_images(db, limit=limit,
                                                               model_name=k))
        for done, total in run(db, limit=args.limit):
            if done % 512 < 32:
                print(f"{kind}: {done}/{total}", flush=True)
        print(f"{kind}: done")


def add_caption(p):
    p.add_argument("backend")
    p.add_argument("--limit", type=int)
    p.add_argument("--where", default="1", help="SQL filter over the images table")


def cmd_caption(db, args):
    """Run a captioner over images that lack one."""
    from . import caption

    for n, (path, text) in enumerate(
            caption.run(db, args.backend, args.limit, args.where), 1):
        if n % 25 == 0 or n == 1:
            print(f"[{n}] {path.split('/')[-1]}: {text[:90]}", flush=True)
    print("done")


def add_attrs(p):
    p.add_argument("--limit", type=int)
    p.add_argument("--model", default=None, help="LLM id on PAD_LLM")
    p.add_argument("--where", default="1")
    p.add_argument("--redo", action="store_true",
                   help="re-reconcile images that already have facets")


def cmd_attrs(db, args):
    """Reconcile captions + title into one caption and facets."""
    from . import attrs

    for id_, a, err in attrs.run(db, args.limit, args.model or attrs.MODEL,
                                 args.where, args.redo):
        print(f"{id_}: {err or a}", flush=True)


def add_group(p):
    p.add_argument("--lo", type=float, default=0.80)
    p.add_argument("--hi", type=float, default=0.97)


def cmd_group(db, args):
    """Find animations and variant clusters.

    Sheets are `pad split`'s job, and it groups what it cuts.
    """
    from . import groups

    anims = 0
    for row in db.execute("SELECT id, path FROM images WHERE group_id IS NULL"):
        frames = groups.frames(row["path"])
        if len(frames) > 1:
            cur = db.execute("INSERT INTO groups (kind, size) VALUES ('animation', ?)",
                             (len(frames),))
            db.execute("UPDATE images SET group_id=? WHERE id=?",
                       (cur.lastrowid, row["id"]))
            anims += 1
    db.commit()
    clusters = groups.cluster_variants(db, args.lo, args.hi)
    n = groups.record(db, clusters, "variant")
    print(f"{anims} animations, {n} variant groups "
          f"({sum(len(v) for v in clusters.values())} images)")


# --- review and quality -----------------------------------------------------

def add_notpix(p):
    p.add_argument("--limit", type=int)
    p.add_argument("--where", default="1")
    p.add_argument("--redo", action="store_true", help="rescore images already scored")
    p.add_argument("--top", type=int, default=0, help="print the N worst offenders")


def cmd_notpix(db, args):
    """Score how unlike pixel art each image looks."""
    from . import notpix

    for done, total in notpix.run(db, args.limit, args.where, redo=args.redo):
        print(f"  scored {done}/{total}", flush=True)
    for r in db.execute(
            "SELECT s.notpix, i.source, COALESCE(i.clean_path, i.path) p FROM stats s"
            " JOIN images i ON i.id = s.image_id WHERE s.notpix IS NOT NULL"
            " ORDER BY s.notpix DESC LIMIT ?", (args.top,)):
        print(f"  {r[0]:+.4f}  {r[1]:<24} {r[2]}")
    print("reject with: pad reject \"id IN (SELECT image_id FROM stats"
          " WHERE notpix > <cutoff>)\" --reason 'not pixel art' --apply")


def add_outliers(p):
    p.add_argument("--limit", type=int)
    p.add_argument("--where", default="1")
    p.add_argument("--iso", action="store_true",
                   help="also recompute embedding isolation over the whole corpus")
    p.add_argument("--top", type=int, default=0, help="print the N worst offenders")


def cmd_outliers(db, args):
    """Measure colour/structure stats for outlier review."""
    import numpy as np

    from . import outliers

    n = failed = 0
    for _, err in outliers.run(db, args.limit, args.where):
        n += 1
        failed += err is not None
        if n % 500 == 0:
            print(f"  measured {n}", flush=True)
    print(f"measured {n}, {failed} unreadable")
    if args.iso:
        for table, col in [("emb_image", "emb_iso"), ("emb_text", "cap_iso")]:
            if _has_table(db, table):
                print(f"{col}: {outliers.isolation(db, table, col)} images")
    if args.top:
        ids, score, z, names, _ = outliers.scores(db)
        for i in np.argsort(-score)[:args.top]:
            hot = [f"{names[j]} z={z[i][j]:+.1f}" for j in np.argsort(-abs(z[i]))[:3]
                   if abs(z[i][j]) >= outliers.MILD]
            print(f"{score[i]:6.1f}  id {ids[i]:<8} {', '.join(hot)}")


def add_bench(p):
    p.add_argument("kind", choices=["embed", "caption"])
    p.add_argument("models", help="comma-separated model names")
    p.add_argument("-n", type=int, default=500)
    p.add_argument("--set", dest="evalset", default="pixelgpt",
                   help="'pixelgpt', 'lpc', or a directory whose subdirs are classes")


def cmd_bench(db, args):
    """Score embedders/captioners on labelled sprites."""
    from . import bench

    fn = bench.embedders if args.kind == "embed" else bench.captioners
    header = ("cat@1  cat-mAP  fam@1  fam-mAP" if args.kind == "embed"
              else "R@1    fam    coverage")
    print(f"{'model':32} {header}")
    for name, sc in fn(db, args.models.split(","), args.n, source=args.evalset):
        print(f"{name:32} " + "  ".join(f"{x:.3f}" for x in sc), flush=True)


def add_search(p):
    p.add_argument("query")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--on", choices=["emb_image", "emb_naflex", "emb_text"],
                   default="emb_image",
                   help="match the phrase against pixels (SigLIP2) or descriptions")


def cmd_search(db, args):
    """Nearest images to a phrase."""
    from . import embed

    for image_id, dist in embed.search(db, args.query, args.k, args.on):
        row = db.execute("SELECT path, objects FROM images WHERE id=?",
                         (image_id,)).fetchone()
        # sqlite-vec returns L2 distance between unit vectors; cosine = 1 - d^2/2
        print(f"{1 - dist ** 2 / 2:.3f}  {row['path']}  {row['objects'] or ''}")


# --- scraping ---------------------------------------------------------------

def add_scrape(p):
    p.add_argument("source", choices=sorted(SCRAPERS) + ["all-easy"])
    p.add_argument("--query", default="pixel art", help="searx only")
    p.add_argument("--sub", default="PixelArt", help="reddit only; 'all' for every dump")
    p.add_argument("--proxy", help="http proxy, e.g. gluetun on http://127.0.0.1:8889")
    p.add_argument("--workers", type=int, default=1,
                   help="parallel downloads; only helps across many hosts")
    p.add_argument("--dump", help="path to <sub>_submissions.zst (reddit-dump)")
    p.add_argument("--headed", action="store_true", help="show the browser (reddit)")
    p.add_argument("--pages", type=int, default=10)
    p.add_argument("--limit", type=int, help="stop after this many new images")


# name -> (item generator, source label, licence). `db` and `args` are bound in
# cmd_scrape; a new source is one line here plus its generator in scrape.py.
# The two HF datasets arrive as zips on disk rather than a url at a time, so
# they bypass `harvest` and appear as a generator of (name, id, err) directly.
SCRAPERS = {
    "searx":        lambda s, a: (s.searx(a.query, a.pages), f"searx:{a.query}", None),
    "searx-things": lambda s, a: (s.searx_things(a.pages), "searx:things", None),
    "freepixel":    lambda s, a: (s.freepixel(), "freepixel", "CC0"),
    "pixilart":     lambda s, a: (s.pixilart(pages=a.pages), "pixilart", None),
    "itch":         lambda s, a: (s.itch(pages=a.pages), "itch", None),
    "reddit":       lambda s, a: (s.reddit(a.sub, proxy=a.proxy, headless=not a.headed),
                                  f"reddit:{a.sub}", None),
    "reddit-dump":  lambda s, a: (s.reddit_dump(a.dump, a.sub), f"reddit:{a.sub}", None),
    "oga":          None,   # hf_oga: its own path into ingest
    "lpc":          None,   # hf_lpc: likewise
}
EASY = ["lpc", "oga", "freepixel", "searx"]   # the sources with no anti-bot in the way


def _scrape_jobs(scrape, db, args):
    """(label, generator-of-(what, id, err)) for whatever `--source` asked for."""
    names = EASY if args.source == "all-easy" else [args.source]
    for name in names:
        if name in ("oga", "lpc"):
            fn = scrape.hf_oga if name == "oga" else scrape.hf_lpc
            yield name, lambda fn=fn: fn(db, limit=args.limit)
        elif name == "reddit-dump" and args.sub == "all":
            for sub in scrape.dump_subs():
                yield f"reddit-dump:{sub}", lambda sub=sub: scrape.harvest(
                    db, scrape.reddit_dump(args.dump, sub), f"reddit:{sub}",
                    limit=args.limit, workers=args.workers)
        else:
            items, source, license = SCRAPERS[name](scrape, args)
            yield name, lambda i=items, s=source, l=license: scrape.harvest(
                db, i, s, l, limit=args.limit, workers=args.workers)


def cmd_scrape(db, args):
    """Download images from a source."""
    from . import scrape

    for name, gen in _scrape_jobs(scrape, db, args):
        added = failed = 0
        for what, id_, err in gen():
            failed += err is not None
            added += id_ is not None
            if err:
                print(f"  !! {what}: {err}", flush=True)
            elif id_ and added % 100 == 0:
                print(f"  {name}: {added} added", flush=True)
        print(f"{name}: {added} new images, {failed} failed", flush=True)


# --- the pipeline and its dashboards ----------------------------------------

def add_run(p):
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--once", action="store_true", help="one chunk, then exit")
    p.add_argument("--ignore-busy", action="store_true",
                   help="use the GPU even while something else is on it")
    p.add_argument("--serial", action="store_true",
                   help="one stage at a time, instead of a CPU and a GPU lane concurrently")


def cmd_run(db, args):
    """Run the priority pipeline: cheap stages first. See docs/pipeline.md."""
    from . import pipeline

    for name, n in pipeline.pending(db):
        print(f"  pending {name:20} {n}")
    busy = not args.ignore_busy
    if args.once or args.serial:
        for name, n in pipeline.loop(db, args.chunk, once=args.once, skip_if_busy=busy):
            print(f"{time.strftime('%H:%M:%S')}  {name}: {n}", flush=True)
            if name == "idle":
                break
        return
    # the CPU stages and the GPU stages have no resource in common, so they run
    # in parallel; `db` here is only the one that printed the counts above —
    # each lane opens its own.
    for lane, name, n in pipeline.lanes(args.chunk, skip_if_busy=busy):
        print(f"{time.strftime('%H:%M:%S')}  [{lane}] {name}: {n}", flush=True)


def add_browse(p):
    p.add_argument("port", type=int, nargs="?", default=8800)


def cmd_browse(db, args):
    """Serve the review UI on localhost."""
    from . import browse

    browse.serve(args.port)


def cmd_status(db, args):
    """Are the background jobs alive, bounded and moving?"""
    from . import status

    status.report(db, args.window)


def add_status(p):
    p.add_argument("window", type=int, nargs="?", default=0,
                   help="sample rates over this many seconds")


def cmd_stats(db, args):
    """Corpus totals."""
    row = db.execute(
        "SELECT count(*) n, sum(bytes)/1e6 mb, avg(n_colors) c, "
        "sum(pixel_scale > 1) upscaled FROM images").fetchone()
    print(f"{row['n'] or 0} images, {row['mb'] or 0:.1f} MB, "
          f"avg {row['c'] or 0:.0f} colours, {row['upscaled'] or 0} upscaled")
    for m, c in db.execute("SELECT model, count(*) FROM captions GROUP BY model"):
        print(f"  captions[{m}]: {c}")
    for m, c in db.execute("SELECT method, count(*) FROM dupes GROUP BY method"):
        print(f"  dupes[{m}]: {c}")
    print("  facets:", db.execute(
        "SELECT count(*) FROM images WHERE style IS NOT NULL").fetchone()[0])


# --- wiring -----------------------------------------------------------------

def _has_table(db, name):
    return bool(db.execute("SELECT 1 FROM sqlite_master WHERE name=?",
                           (name,)).fetchone())


# subcommand -> (runner, flag declarer or None). The help text is the runner's
# own first docstring line, so a command cannot describe itself twice.
COMMANDS = {
    "ingest":   (cmd_ingest, add_ingest),
    "filter":   (cmd_filter, add_filter),
    "reject":   (cmd_reject, add_reject),
    "restore":  (cmd_restore, add_restore),
    "dupes":    (cmd_dupes, add_dupes),
    "clean":    (cmd_clean, add_clean),
    "split":    (cmd_split, add_split),
    "embed":    (cmd_embed, add_embed),
    "caption":  (cmd_caption, add_caption),
    "attrs":    (cmd_attrs, add_attrs),
    "group":    (cmd_group, add_group),
    "notpix":   (cmd_notpix, add_notpix),
    "outliers": (cmd_outliers, add_outliers),
    "bench":    (cmd_bench, add_bench),
    "search":   (cmd_search, add_search),
    "scrape":   (cmd_scrape, add_scrape),
    "run":      (cmd_run, add_run),
    "browse":   (cmd_browse, add_browse),
    "status":   (cmd_status, add_status),
    "stats":    (cmd_stats, None),
}


def parser():
    ap = argparse.ArgumentParser(prog="pad")
    ap.add_argument("--db", default=DB_PATH)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, (run, declare) in COMMANDS.items():
        p = sub.add_parser(name, help=(run.__doc__ or "").strip().split("\n")[0],
                           description=run.__doc__,
                           formatter_class=argparse.RawDescriptionHelpFormatter)
        if declare:
            declare(p)
        p.set_defaults(run=run)
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    args.run(connect(args.db), args)


if __name__ == "__main__":
    main()
