"""python -m pad <cmd>"""
import argparse
import time

from . import dupes, ingest
from .db import DB_PATH, connect


def _embed_models():
    from .embed import IMAGE_MODELS
    return list(IMAGE_MODELS)


def main():
    ap = argparse.ArgumentParser(prog="pad")
    ap.add_argument("--db", default=DB_PATH)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="add a directory of images")
    p.add_argument("path")
    p.add_argument("--source", default="local")
    p.add_argument("--license")

    p = sub.add_parser("filter", help="re-apply the ingest filter to rows already in the db")
    p.add_argument("--apply", action="store_true", help="actually move them (default: report)")

    p = sub.add_parser("reject", help="retire images matching a SQL filter")
    p.add_argument("where", help="SQL over the images table, e.g. \"source='reddit:godot'\"")
    p.add_argument("--reason", default="manual")
    p.add_argument("--apply", action="store_true", help="actually move them (default: count)")

    p = sub.add_parser("restore", help="re-ingest rejected paths (a rule was wrong)")
    p.add_argument("--reason", default="unreadable:%", help="SQL LIKE over the reason")

    p = sub.add_parser("dupes", help="find and record duplicates")
    p.add_argument("--threshold", type=int, default=8, help="max phash Hamming distance")
    p.add_argument("--similarity", type=float, default=0.95, help="min embedding cosine")

    p = sub.add_parser("caption", help="run a captioner over images that lack one")
    p.add_argument("backend")
    p.add_argument("--limit", type=int)
    p.add_argument("--where", default="1", help="SQL filter over the images table")

    p = sub.add_parser("bench", help="score embedders/captioners on labelled sprites")
    p.add_argument("kind", choices=["embed", "caption"])
    p.add_argument("models", help="comma-separated model names")
    p.add_argument("-n", type=int, default=500)
    p.add_argument("--set", dest="evalset", default="pixelgpt",
                   help="'pixelgpt', or a directory whose subdirs are classes")

    p = sub.add_parser("embed", help="compute image and/or description vectors")
    p.add_argument("kind", default="both", nargs="?",
                   help="text, both, or an image model: "
                        + ", ".join(_embed_models()))
    p.add_argument("--limit", type=int)

    p = sub.add_parser("attrs", help="reconcile captions + title into one caption and facets")
    p.add_argument("--limit", type=int)
    p.add_argument("--model", default=None, help="LLM id on PAD_LLM")
    p.add_argument("--where", default="1")
    p.add_argument("--redo", action="store_true",
                   help="re-reconcile images that already have facets")

    p = sub.add_parser("notpix", help="score how unlike pixel art each image looks")
    p.add_argument("--limit", type=int)
    p.add_argument("--where", default="1")
    p.add_argument("--redo", action="store_true", help="rescore images already scored")
    p.add_argument("--top", type=int, default=0, help="print the N worst offenders")

    p = sub.add_parser("outliers", help="measure colour/structure stats for outlier review")
    p.add_argument("--limit", type=int)
    p.add_argument("--where", default="1")
    p.add_argument("--iso", action="store_true",
                   help="also recompute embedding isolation over the whole corpus")
    p.add_argument("--top", type=int, default=0, help="print the N worst offenders")

    p = sub.add_parser("search")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--on", choices=["emb_image", "emb_naflex", "emb_text"],
                   default="emb_image",
                   help="match the phrase against pixels (SigLIP2) or descriptions")

    p = sub.add_parser("run", help="run the priority pipeline: cheap stages first")
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--once", action="store_true", help="one chunk, then exit")
    p.add_argument("--ignore-busy", action="store_true",
                   help="use the GPU even while something else is on it")
    p.add_argument("--serial", action="store_true",
                   help="one stage at a time, instead of a CPU and a GPU lane"
                        " concurrently")

    p = sub.add_parser("clean", help="restore native resolution and palette")
    p.add_argument("--limit", type=int)
    p.add_argument("--where", default="1")

    p = sub.add_parser("split", help="cut sprite sheets and tilesets into their cells")
    p.add_argument("--limit", type=int)
    p.add_argument("--where", default="1")
    p.add_argument("--redo", action="store_true",
                   help="re-examine images already checked (after a detector change)")

    p = sub.add_parser("group", help="find animations, sprite sheets and variants")
    p.add_argument("--lo", type=float, default=0.80)
    p.add_argument("--hi", type=float, default=0.97)

    p = sub.add_parser("scrape", help="download images from a source")
    p.add_argument("source", choices=["searx", "searx-things", "freepixel", "pixilart",
                                      "itch", "reddit", "reddit-dump", "oga", "lpc",
                                      "all-easy"])
    p.add_argument("--query", default="pixel art", help="searx only")
    p.add_argument("--sub", default="PixelArt", help="reddit only")
    p.add_argument("--proxy", help="http proxy, e.g. gluetun on http://127.0.0.1:8889")
    p.add_argument("--workers", type=int, default=1,
                   help="parallel downloads; only helps across many hosts")
    p.add_argument("--dump", help="path to <sub>_submissions.zst (reddit-dump)")
    p.add_argument("--headed", action="store_true", help="show the browser (reddit)")
    p.add_argument("--pages", type=int, default=10)
    p.add_argument("--limit", type=int, help="stop after this many new images")

    sub.add_parser("stats")
    args = ap.parse_args()
    db = connect(args.db)

    if args.cmd == "ingest":
        added = skipped = failed = 0
        for path, id_, err in ingest.add_dir(db, args.path, args.source, args.license):
            if err:
                failed += 1
                print(f"  !! {path}: {err}")
            elif id_ is None:
                skipped += 1
            else:
                added += 1
        print(f"added {added}, already known {skipped}, failed {failed}")

    elif args.cmd == "filter":
        # the same rule as ingest, over the columns already stored: no file is
        # reopened, so a 400k-row corpus is rechecked in seconds.
        from collections import Counter
        from . import features
        hits = [(r, features.reject(r)) for r in
                db.execute("SELECT * FROM images").fetchall()]
        hits = [(r, w) for r, w in hits if w]
        print(Counter(w for _, w in hits) or "nothing to filter")
        if not args.apply:
            print(f"{len(hits)} rows; --apply to move them to `rejects`")
        else:
            for r, why in hits:
                ingest.retire(db, r, why)
            print(f"moved {len(hits)} rows to `rejects` (files untouched)")

    elif args.cmd == "reject":
        rows = db.execute(f"SELECT * FROM images WHERE ({args.where})").fetchall()
        if not args.apply:
            print(f"{len(rows)} rows match; --apply to move them to `rejects`")
        else:
            for r in rows:
                ingest.retire(db, r, args.reason)
            print(f"moved {len(rows)} rows to `rejects` (files untouched)")

    elif args.cmd == "restore":
        back = gone = 0
        for path, id_ in ingest.restore(db, args.reason):
            back += id_ is not None
            gone += id_ is None
            print(f"  {'ok ' if id_ else '!! '} {path}", flush=True)
        print(f"restored {back}, still rejected {gone}")

    elif args.cmd == "dupes":
        methods = [("sha256", dupes.exact(db)),
                   ("phash", dupes.near(db, "phash", args.threshold)),
                   ("dhash", dupes.near(db, "dhash", args.threshold))]
        for table, name in [("emb_image", "clip"), ("emb_text", "text")]:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
                methods.append((name, dupes.semantic(db, table, args.similarity)))
        for method, pairs in methods:
            pairs = list(pairs)
            dupes.record(db, pairs, method)
            print(f"{method}: {len(pairs)} pairs")

    elif args.cmd == "caption":
        from . import caption
        for n, (path, text) in enumerate(
                caption.run(db, args.backend, args.limit, args.where), 1):
            if n % 25 == 0 or n == 1:
                print(f"[{n}] {path.split('/')[-1]}: {text[:90]}", flush=True)
        print("done")

    elif args.cmd == "bench":
        from . import bench
        names = args.models.split(",")
        fn = bench.embedders if args.kind == "embed" else bench.captioners
        print(f"{'model':32} " + ("cat@1  cat-mAP  fam@1  fam-mAP"
                                  if args.kind == "embed" else "R@1    fam    coverage"))
        for name, sc in fn(db, names, args.n, source=args.evalset):
            print(f"{name:32} " + "  ".join(f"{x:.3f}" for x in sc), flush=True)

    elif args.cmd == "embed":
        from . import embed
        for kind in (["siglip2", "naflex", "text"] if args.kind == "both"
                     else [args.kind]):
            fn = (embed.run_texts if kind == "text"
                  else lambda db, limit, k=kind: embed.run_images(
                      db, limit=limit, model_name=k))
            for done, total in fn(db, limit=args.limit):
                if done % 512 < 32:
                    print(f"{kind}: {done}/{total}", flush=True)
            print(f"{kind}: done")

    elif args.cmd == "attrs":
        from . import attrs
        for id_, a, err in attrs.run(db, args.limit, args.model or attrs.MODEL,
                                     args.where, args.redo):
            print(f"{id_}: {err or a}", flush=True)

    elif args.cmd == "outliers":
        from . import outliers
        n = failed = 0
        for id_, err in outliers.run(db, args.limit, args.where):
            n += 1
            failed += err is not None
            if n % 500 == 0:
                print(f"  measured {n}", flush=True)
        print(f"measured {n}, {failed} unreadable")
        if args.iso:
            for table, col in [("emb_image", "emb_iso"), ("emb_text", "cap_iso")]:
                if db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
                    print(f"{col}: {outliers.isolation(db, table, col)} images")
        if args.top:
            import numpy as np
            ids, score, z, names, _ = outliers.scores(db)
            for i in np.argsort(-score)[:args.top]:
                hot = [f"{names[j]} z={z[i][j]:+.1f}" for j in np.argsort(-abs(z[i]))[:3]
                       if abs(z[i][j]) >= outliers.MILD]
                print(f"{score[i]:6.1f}  id {ids[i]:<8} {', '.join(hot)}")

    elif args.cmd == "notpix":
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

    elif args.cmd == "search":
        from . import embed
        for image_id, dist in embed.search(db, args.query, args.k, args.on):
            row = db.execute("SELECT path, style, objects FROM images WHERE id=?",
                             (image_id,)).fetchone()
            print(f"{1 - dist ** 2 / 2:.3f}  {row['path']}  {row['objects'] or ''}")

    elif args.cmd == "run":
        from . import pipeline
        for name, n in pipeline.pending(db):
            print(f"  pending {name:20} {n}")
        busy = not args.ignore_busy
        if args.once or args.serial:
            for name, n in pipeline.loop(db, args.chunk, once=args.once,
                                         skip_if_busy=busy):
                print(f"{time.strftime('%H:%M:%S')}  {name}: {n}", flush=True)
                if name == "idle":
                    break
        else:
            # the CPU stages and the GPU stages have no resource in common, so
            # they run in parallel; `db` here is only the one that printed the
            # counts above - each lane opens its own.
            for lane, name, n in pipeline.lanes(args.chunk, skip_if_busy=busy):
                print(f"{time.strftime('%H:%M:%S')}  [{lane}] {name}: {n}",
                      flush=True)

    elif args.cmd == "clean":
        from . import clean
        changed = failed = 0
        for id_, info, err in clean.run(db, args.limit, args.where):
            failed += err is not None
            changed += err is None and (info["was_lossy"] or info["scale"] > 1)
        print(f"cleaned, {changed} images restored to native form, {failed} failed")

    elif args.cmd == "split":
        from . import groups
        sheets = cells = seen = suspect = 0
        for _, n in groups.run(db, args.limit, args.where, redo=args.redo):
            seen += 1
            sheets += n > 0
            cells += max(n, 0)
            suspect += n == groups.SUSPECT
        print(f"{seen} examined, {sheets} sheets cut into {cells} sprites,"
              f" {suspect} suspected sheets left whole")

    elif args.cmd == "group":
        from . import groups
        anims = 0   # sheets are `pad split`'s job, and it groups what it cuts
        for row in db.execute("SELECT id, path FROM images WHERE group_id IS NULL"):
            frames = groups.frames(row["path"])
            if len(frames) > 1:
                cur = db.execute("INSERT INTO groups (kind, size) VALUES ('animation', ?)",
                                 (len(frames),))
                db.execute("UPDATE images SET group_id=? WHERE id=?", (cur.lastrowid, row["id"]))
                anims += 1
        db.commit()
        clusters = groups.cluster_variants(db, args.lo, args.hi)
        n = groups.record(db, clusters, "variant")
        print(f"{anims} animations, {n} variant groups "
              f"({sum(len(v) for v in clusters.values())} images)")

    elif args.cmd == "scrape":
        from . import scrape
        gens = {
            "searx": lambda: scrape.harvest(db, scrape.searx(args.query, args.pages),
                                            f"searx:{args.query}", limit=args.limit),
            "searx-things": lambda: scrape.harvest(db, scrape.searx_things(args.pages),
                                                   "searx:things", limit=args.limit),
            "freepixel": lambda: scrape.harvest(db, scrape.freepixel(), "freepixel",
                                                "CC0", limit=args.limit),
            "pixilart": lambda: scrape.harvest(db, scrape.pixilart(pages=args.pages),
                                               "pixilart", limit=args.limit),
            "itch": lambda: scrape.harvest(db, scrape.itch(pages=args.pages), "itch",
                                           limit=args.limit),
            "reddit-dump": lambda: scrape.harvest(
                db, scrape.reddit_dump(args.dump, args.sub),
                f"reddit:{args.sub}", limit=args.limit, workers=args.workers),
            "reddit": lambda: scrape.harvest(
                db, scrape.reddit(args.sub, proxy=args.proxy,
                                  headless=not args.headed),
                f"reddit:{args.sub}", limit=args.limit),
            "oga": lambda: scrape.hf_oga(db, limit=args.limit),
            "lpc": lambda: scrape.hf_lpc(db, limit=args.limit),
        }
        jobs = [(n, gens[n]) for n in (["lpc", "oga", "freepixel", "searx"]
                                       if args.source == "all-easy" else [args.source])]
        if args.source == "reddit-dump" and args.sub == "all":
            jobs = [(f"reddit-dump:{s}", lambda s=s: scrape.harvest(
                        db, scrape.reddit_dump(args.dump, s), f"reddit:{s}",
                        limit=args.limit, workers=args.workers))
                    for s in scrape.dump_subs()]
        for name, gen in jobs:
            added = failed = 0
            for what, id_, err in gen():
                failed += err is not None
                added += id_ is not None
                if err:
                    print(f"  !! {what}: {err}", flush=True)
                elif added % 100 == 0 and id_:
                    print(f"  {name}: {added} added", flush=True)
            print(f"{name}: {added} new images, {failed} failed", flush=True)

    elif args.cmd == "stats":
        row = db.execute(
            "SELECT count(*) n, sum(bytes)/1e6 mb, avg(n_colors) c, "
            "sum(pixel_scale > 1) upscaled FROM images"
        ).fetchone()
        print(f"{row['n'] or 0} images, {row['mb'] or 0:.1f} MB, "
              f"avg {row['c'] or 0:.0f} colours, {row['upscaled'] or 0} upscaled")
        for m, c in db.execute("SELECT model, count(*) FROM captions GROUP BY model"):
            print(f"  captions[{m}]: {c}")
        for m, c in db.execute("SELECT method, count(*) FROM dupes GROUP BY method"):
            print(f"  dupes[{m}]: {c}")
        print("  facets:", db.execute(
            "SELECT count(*) FROM images WHERE style IS NOT NULL").fetchone()[0])


if __name__ == "__main__":
    main()
