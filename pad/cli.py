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
import collections
import time
from pathlib import Path

from .db import connect


# --- ingest and curation ----------------------------------------------------

def add_ingest(p):
    p.add_argument("path")
    p.add_argument("--source", default="local")
    p.add_argument("--license")
    p.add_argument("--gt", action="store_true",
                   help="the directory tree is the label: store it as a"
                        " ground-truth 'dataset' caption (see ingest.add_gt)")


def cmd_ingest(db, args):
    """Add a directory of images."""
    from . import ingest

    added = skipped = failed = 0
    walk = ingest.add_gt if args.gt else ingest.add_dir
    for path, id_, err in walk(db, args.path, args.source, args.license):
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
    reopened. Streamed through a named cursor, and only the columns the rule
    reads: `SELECT *` fetched whole was every live row in memory at once.
    """
    from . import features, ingest

    cur = db.cursor("filter")
    cur.execute("SELECT id, sha256, width, height, alpha_ratio, n_colors"
                " FROM images WHERE state='live'")
    hits = [(r, w) for r in cur if (w := features.reject(r))]
    cur.close()
    print(collections.Counter(w for _, w in hits) or "nothing to filter")
    if not args.apply:
        print(f"{len(hits)} rows; --apply to retire them")
        return
    for r, why in hits:
        ingest.retire(db, r, why)
    print(f"retired {len(hits)} rows (nothing deleted; `pad restore` reverses it)")


def add_reject(p):
    p.add_argument("where", help="SQL over the images table, e.g. \"source='reddit:godot'\"")
    p.add_argument("--reason", default="manual")
    p.add_argument("--apply", action="store_true", help="actually move them (default: count)")


def cmd_reject(db, args):
    """Retire images matching a SQL filter."""
    from . import ingest

    rows = db.execute(f"SELECT * FROM images WHERE state='live'"
                      f" AND ({args.where})").fetchall()
    if not args.apply:
        print(f"{len(rows)} rows match; --apply to retire them")
        return
    for r in rows:
        ingest.retire(db, r, args.reason)
    print(f"retired {len(rows)} rows (nothing deleted; `pad restore` reverses it)")


def add_purge(p):
    p.add_argument("--tier", choices=("deterministic", "review", "gate"), nargs="+",
                   help="unlink the image files behind rejects of this tier"
                        " retired over purge.GRACE (1 day) ago")
    p.add_argument("--labelled", action="store_true",
                   help="with --tier: also unlink the files of images a person"
                        " has labelled (purge.LABELLED), which are kept otherwise")
    p.add_argument("--grace", default=None,
                   help="with --tier: the age a retirement must have, as a"
                        " Postgres interval (default purge.GRACE)")
    p.add_argument("--gb", type=float,
                   help="with --tier: stop once this much is freed, taking the"
                        " rows in random order (the gate tier is ~880 GB)")
    p.add_argument("--derived", action="store_true",
                   help="also drop derived/*.png no live clean_path names")
    p.add_argument("--copies", action="store_true",
                   help="also drop the derived/*.png that are a re-encode of an"
                        " unchanged original, pointing clean_path at it instead")
    p.add_argument("--recompress", action="store_true",
                   help="also rewrite the derived files clean really produced"
                        " as lossless WebP (0.373x, and faster to read back)")
    p.add_argument("--link", action="store_true",
                   help="also point byte-identical originals at one inode"
                        " (no row moves; `rsync -H` to keep it in a backup)")
    p.add_argument("--meta", action="store_true",
                   help="also strip the post's prose from deterministic"
                        " rejects' meta (needs a VACUUM to return the space)")
    p.add_argument("--apply", action="store_true",
                   help="without this it only says what it would free")


def cmd_purge(db, args):
    """Free the disk a rejection no longer needs. No row is deleted; a purged
    derived file takes its `clean_path` to NULL."""
    from . import purge

    total = 0
    passes = [(tier, lambda db, apply, t=tier: purge.files(db, t, apply, labelled=args.labelled, gb=args.gb,
                                                              grace=args.grace or purge.GRACE))
              for tier in args.tier or ()]
    passes += [(flag, getattr(purge, fn)) for flag, fn in
               [("derived", "derived"), ("copies", "copies"),
                ("recompress", "recompress"), ("link", "links"), ("meta", "meta")]
               if getattr(args, flag)]
    for name, run in passes:
        n, b = run(db, args.apply)
        total += b
        unit, of = ("rows ", " of json") if name == "meta" else ("files", "")
        print(f"{name:14} {n:>9,} {unit}  {b / 2**30:>7.1f} GB{of}")
    print(f"{'freed' if args.apply else 'would free'} {total / 2**30:.1f} GB")


def add_refetch(p):
    p.add_argument("--workers", type=int, default=8, help="parallel downloads")


def cmd_refetch(db, args):
    """Download the purged files of labelled images back, verified by sha256."""
    from . import purge

    n, b = purge.refetch(db, args.workers)
    print(f"refetched {n:,} files, {b / 2**20:.0f} MB")


def _ticker(label):
    """A `progress=` callback that rewrites one line with the running count."""
    return lambda k: print(f"\r  {label} {k:,}   ", end="", flush=True)


def add_restore(p):
    p.add_argument("--reason", default="unreadable:%", help="SQL LIKE over the reason")
    p.add_argument("--relation", help="SQL LIKE over the retirement edge's relation,"
                                      " what `pad variants --audit` decided the"
                                      " file actually was (e.g. 'recolour%%')")
    p.add_argument("--relation-not", help="...or every relation but this LIKE,"
                                          " NULLs included: `--reason 'duplicate"
                                          " of %%' --relation-not copy`")


def cmd_restore(db, args):
    """Re-ingest rejected paths (a rule was wrong)."""
    from . import ingest

    back = gone = 0
    for path, id_ in ingest.restore(db, args.reason, args.relation, args.relation_not):
        back += id_ is not None
        gone += id_ is None
        print(f"  {'ok ' if id_ else '!! '} {path}", flush=True)
    print(f"restored {back}, still rejected {gone}")


def add_variants(p):
    p.add_argument("--limit", type=int, help="stop after this many images")
    p.add_argument("--group", action="store_true",
                   help="only rebuild the groups from signatures already stored")
    p.add_argument("--audit", action="store_true",
                   help="instead: say what each already-retired duplicate"
                        " actually was, against the row that kept it")
    p.add_argument("--rejected", metavar="REASON", nargs="+",
                   help="instead: list the live recolours of images rejected"
                        " under any of these SQL LIKEs (e.g. manual_review"
                        " 'reject_suspect:v%%') to <store>/recolours.tsv,"
                        " retiring nothing")
    p.add_argument("--apply", action="store_true",
                   help="with --rejected: retire exactly the ids that listing wrote")


def cmd_variants(db, args):
    """Group recolours and copies, decided exactly instead of by a threshold.

    Two passes: fill the per-image signatures (resumable, CPU only), then turn
    equal signatures into `groups` rows. Nothing is retired - see variants.py
    for why a recolour is data rather than surplus.
    """
    from . import variants

    if args.rejected:
        got = variants.rejected_families(db, args.rejected, args.apply)
        if args.apply:
            print(f"{got:,} recolours retired; undo: pad restore --reason '%: recolour of %'")
            return
        by = {}
        for _, reason, path in got:
            by.setdefault(reason, set()).add(path)
        print(f"{len(got):,} live recolours of {sum(map(len, by.values())):,} rejects,"
              " listed in <store>/recolours.tsv; --apply retires them")
        for reason, paths in sorted(by.items(), key=lambda kv: -len(kv[1])):
            print(f"  {sum(r == reason for _, r, _ in got):9,} of {len(paths):7,} rejects  {reason}")
        return
    if args.audit:
        n = variants.audit(db, args.limit, progress=_ticker("audited"))
        print(f"\r{n:,} retirements audited        ")
        total = sum(r[1] for r in variants.audit_summary(db))
        for kind, k in variants.audit_summary(db):
            print(f"   {k:7,} {k / max(total, 1):6.1%}  {kind}")
        return
    if not args.group:
        n = len(variants.fill(db, args.limit, progress=_ticker("signed")))
        print(f"\r{n:,} images signed        ")
    left = db.execute(f"SELECT count(*) FROM ({variants.PENDING}) _q").fetchone()[0]
    if left:
        # grouping on a partly-signed corpus splits families, so say so rather
        # than writing groups that a later pass silently changes
        print(f"{left:,} images still unsigned - run again before trusting the groups")
    # per batch, not just the total at the end: this pass once ran for 4h47m
    # printing nothing, which from outside is indistinguishable from the lock
    # wait it was mistaken for (docs/measured/duplicates.md § 13c).
    got = variants.group(db, progress=lambda kind, k, n: print(
        f"\r  {kind} {k:,}/{n:,} families   ", end="", flush=True))
    print("\r" + " " * 40 + "\r", end="")
    for kind, n in got.items():
        members = db.execute(
            "SELECT count(*) FROM membership m JOIN groups g ON g.id = m.group_id"
            " WHERE g.kind=?", (kind,)).fetchone()[0]
        print(f"{kind:8} {n:,} groups, {members:,} images")


def add_dupes(p):

    p.add_argument("--threshold", type=int, default=8, help="max phash Hamming distance")
    p.add_argument("--similarity", type=float, default=0.95, help="min embedding cosine")
    p.add_argument("--k", type=int, default=32, help="max neighbours kept per image")
    p.add_argument("--veto", action="store_true",
                   help="only score recorded pairs with the embedding cosine, then"
                        " re-score and re-propose the duplicate edges")
    p.add_argument("--snapshot", action="store_true",
                   help="only copy every duplicate retirement into dupe_edges")
    p.add_argument("--backup", help="with --snapshot: an older, decompressed store"
                                    " to recover edges and keeper paths from")
    p.add_argument("--dedupe", action="store_true",
                   help="only retire proved copies, without re-finding pairs")
    p.add_argument("--where", default="true",
                   help="with --dedupe: only these images may be retired")
    p.add_argument("--apply", action="store_true",
                   help="retire every image whose bytes, or whose original"
                        " file's pixels, equal a lower id's - a proved copy,"
                        " and nothing else ever (default: count them)")


def _edges(db, dupes):
    """The edge half of a veto: today's cosine on the recorded edges, then the
    live pairs as new ones, so `dupes.last` reads the pixels on disk."""
    n = dupes.rescore(db, progress=_ticker("edges re-scored"))
    print(f"\r{n:,} edges re-scored; {dupes.propose(db):,} live pairs proposed")


def cmd_dupes(db, args):
    """Find and record duplicates by bytes, perceptual hash and embedding."""
    from . import dupes

    if args.snapshot:
        return print(f"{dupes.snapshot(db, args.backup):,} edges in dupe_edges")
    if args.veto:
        n = dupes.veto(db, progress=_ticker("scored"))
        print(f"\r{n} pairs scored")
        return _edges(db, dupes)

    if args.dedupe:
        return _dedupe(db, dupes, args)

    # byte-identical is transitive, so a group is the honest answer and n-1
    # rows the cheap one. A hash or cosine radius is not: closure over it ran
    # 61% of the corpus into a single group. Those store pairs. See record_pairs
    methods = [("sha256", dupes.exact(db), dupes.record)]
    for col in ("phash", "dhash"):
        methods.append((col, dupes.near(db, col, args.threshold, args.k),
                        dupes.record_pairs))
    for table, name in [("emb_image", "clip"), ("emb_text", "text")]:
        methods.append((name, dupes.semantic(db, table, args.similarity, args.k),
                        dupes.record_pairs))
    for method, pairs, store in methods:
        # streamed, never listed: the pair count is the thing that does not fit
        print(f"{method}: {store(db, pairs, method)} duplicates")
    # a hash distance alone does not survive this corpus - see dupes.veto. The
    # browser will not show a pair until the embedding has agreed with it.
    print(f"veto: {dupes.veto(db)} pairs scored")
    _edges(db, dupes)
    _dedupe(db, dupes, args)


def _dedupe(db, dupes, args):
    """Report, or apply, the retirement of every proved copy."""
    n = dupes.dedupe(db, args.apply, args.where,
                     progress=_ticker(""))
    if args.apply:
        print(f"\r{n:,} copies moved to `rejects` (files untouched)")
    else:
        print(f"\r{n:,} images are byte- or source-pixel-identical copies of a lower id;"
              " --apply to retire them")


# --- the model stages -------------------------------------------------------

def add_clean(p):
    p.add_argument("--limit", type=int)
    p.add_argument("--where", default="true")
    p.add_argument("--redo", action="store_true",
                   help="re-clean rows already cleaned (after a detector change);"
                        " pair it with --where, e.g. 'native_w < width'")
    p.add_argument("--ids", metavar="FILE",
                   help="only the ids in the first column of FILE: a probe that"
                        " found which rows a detector change moves hands them over"
                        " here, where 60k of them in --where pass argv's 128 KB")


def cmd_clean(db, args):
    """Restore native resolution and palette."""
    from . import clean

    if args.redo and args.where.strip() == "true" and not args.limit and not args.ids:
        # --redo drops the stored vectors of every row it touches, so the
        # corpus-wide form of it is days of CPU and a re-embed of 1M images.
        raise SystemExit("--redo needs a --where, --ids or --limit to scope it")
    where = args.where
    if args.ids:
        ids = sorted({int(line.split()[0]) for line in open(args.ids) if line.strip()})
        where = f"({where}) AND id IN ({','.join(map(str, ids or [0]))})"
    changed = failed = seen = 0
    for _, info, err in clean.run(db, args.limit, where, redo=args.redo):
        failed += err is not None
        changed += err is None and info["rewrote"]
        seen += 1
        # a --redo pass is hours over hundreds of thousands of rows, and a
        # stage that prints nothing is a stage nobody can tell from a lock wait
        if seen % 2000 == 0:
            print(f"  {seen:,} cleaned, {changed:,} rewritten, {failed} failed",
                  flush=True)
    print(f"cleaned {seen:,}, {changed:,} images rewritten, {failed} failed")


def add_split(p):
    p.add_argument("--limit", type=int)
    p.add_argument("--where", default="true")
    p.add_argument("--redo", action="store_true",
                   help="re-examine images already checked (after a detector change)")
    p.add_argument("--uncut", action="store_true",
                   help="instead: retire every cell cut by the old splitting stage"
                        " (entry 75). Reversible with `pad restore --reason 'unsplit%%'`")


def cmd_split(db, args):
    """Detect the grid in sprite sheets and tilesets. Nothing is cut."""
    from . import groups

    if args.uncut:
        done = 0
        for done in groups.uncut(db):
            print(f"  {done:,} cells retired", flush=True)
        print(f"{done:,} cells retired; `pad variants --group` and"
              f" `pad purge --tier deterministic --apply` are the rest of the pass")
        return

    sheets = cells = seen = suspect = 0
    for _, n in groups.run(db, args.limit, args.where, redo=args.redo):
        seen += 1
        sheets += n > 0
        cells += max(n, 0)
        suspect += n == groups.SUSPECT
    print(f"{seen} examined, {sheets} sheets holding {cells} cells,"
          f" {suspect} suspected sheets")


def add_embed(p):
    from .embed import IMAGE_MODELS
    p.add_argument("kind", default="both", nargs="?",
                   help="text, both, or an image model: " + ", ".join(IMAGE_MODELS))
    p.add_argument("--limit", type=int)
    p.add_argument("--redo", type=int, nargs="?", const=0, metavar="AFTER_ID",
                   help="re-embed rows that already have a vector, above this id"
                        " (default 0 = the whole corpus). Nothing is deleted:"
                        " each vector is replaced in place. Resume an"
                        " interrupted pass by passing back the last id printed.")


def cmd_embed(db, args):
    """Compute image and/or description vectors."""
    from . import embed

    kinds = ["siglip2", "text"] if args.kind == "both" else [args.kind]
    for kind in kinds:
        if kind == "text":
            if args.redo is not None:
                print("--redo is for image vectors; emb_text is rebuilt by"
                      " dropping rows the caption changed under it")
                continue
            run = embed.run_texts
        else:
            # the same predicate the pipeline's stage uses. Without it a redo
            # embeds rows the clean stage has not reached yet, from the
            # JPEG-damaged original - which is the dependency CLAUDE.md says
            # every GPU stage carries, and it matters far more here than on the
            # default path, where such a row simply has no vector yet.
            from .pipeline import CLEANED
            run = (lambda db, limit, k=kind:
                   embed.run_images(db, limit=limit, model_name=k,
                                    where=CLEANED, redo=args.redo))
        last = None
        for done, total, *rest in run(db, limit=args.limit):
            last = rest[0] if rest else last
            if done % 512 < 32:
                # the id is the resume point, not decoration: a 3.8h pass over
                # 845,414 rows will be interrupted, and `--redo` cannot tell a
                # re-embedded row from an untouched one by looking.
                tail = f"  (resume: --redo {last})" if args.redo is not None else ""
                print(f"{kind}: {done}/{total}{tail}", flush=True)
        print(f"{kind}: done" + (f", last id {last}" if last is not None else ""))


def add_caption(p):
    p.add_argument("backend")
    p.add_argument("--limit", type=int)
    p.add_argument("--where", default="true", help="SQL filter over the images table")
    p.add_argument("--redo", nargs="?", type=float, const=-1.0,
                   help="re-caption images this backend has already seen."
                        " Takes the epoch cutoff it resumes on: rows captioned"
                        " after it are already done. Bare --redo prints the one"
                        " it chose - pass that back to resume the same pass.")
    # what the retired caption-joycaption stage ordered by, and the reason a
    # heavy captioner is worth running at all on a corpus it cannot finish: an
    # image whose source gave it a title already has the one description that
    # outranks every model (attrs.PROMPT). Spend the 5s calls on the rest.
    p.add_argument("--untitled-first", action="store_true",
                   help="images whose source gave no title or description"
                        " first - for a sampled pass with a captioner that"
                        " will not finish the corpus")


def cmd_caption(db, args):
    """Run a captioner over images that lack one."""
    from . import caption
    from .pipeline import UNTITLED_FIRST

    redo = args.redo
    if redo == -1.0:
        redo = time.time()
    if redo:
        print(f"redo cutoff {redo:.0f}; resume this pass with --redo {redo:.0f}",
              flush=True)
    for n, (path, text) in enumerate(
            caption.run(db, args.backend, args.limit, args.where,
                        redo=redo,
                        order=UNTITLED_FIRST if args.untitled_first else "i.id"), 1):
        if n % 25 == 0 or n == 1:
            print(f"[{n}] {path.split('/')[-1]}: {text[:90]}", flush=True)
    print("done")


def add_attrs(p):
    p.add_argument("--limit", type=int)
    p.add_argument("--model", default=None, help="LLM id on PAD_LLM")
    p.add_argument("--where", default="true")
    p.add_argument("--redo", action="store_true",
                   help="re-reconcile images that already have a merged caption")
    p.add_argument("--facets", action="store_true",
                   help="also write the ten legacy facet columns"
                        " (see attrs.FIELDS_FULL for why they are off)")


def cmd_attrs(db, args):
    """Reconcile every source for an image into one caption."""
    from . import attrs

    for id_, a, err in attrs.run(db, args.limit, args.model or attrs.MODEL,
                                 args.where, args.redo, facets=args.facets):
        print(f"{id_}: {err or a}", flush=True)


def add_focus(p):
    p.add_argument("--limit", type=int)
    p.add_argument("--model", default=None, help="LLM id on PAD_LLM")
    p.add_argument("--where", default="true")
    p.add_argument("--redo", action="store_true",
                   help="re-distil images that already have artist_text")


def cmd_focus(db, args):
    """Distil the artist's words down to the part about the artwork."""
    from . import attrs

    for id_, text, err in attrs.focus(db, args.limit, args.model or attrs.MODEL,
                                      args.where, args.redo):
        print(f"{id_}: {err or (text or '(nothing about the image)')}", flush=True)


# --- review and quality -----------------------------------------------------

def add_notpix(p):
    p.add_argument("--limit", type=int)
    p.add_argument("--where", default="true")
    p.add_argument("--redo", action="store_true", help="rescore images already scored")
    p.add_argument("--top", type=int, default=0, help="print the N worst offenders")


def cmd_notpix(db, args):
    """Score how unlike pixel art each image looks."""
    from . import notpix

    for done, total in notpix.run(db, args.limit, args.where, redo=args.redo):
        print(f"  scored {done}/{total}", flush=True)
    for r in db.execute(
            "SELECT s.notpix, i.source, COALESCE(i.clean_path, i.path) p"
            " FROM image_stats s"
            " JOIN images i ON i.id = s.image_id WHERE s.notpix IS NOT NULL"
            " ORDER BY s.notpix DESC LIMIT ?", (args.top,)):
        print(f"  {r[0]:+.4f}  {r[1]:<24} {r[2]}")
    print(f"reject with: pad reject \"id IN (SELECT image_id FROM image_stats"
          f" WHERE notpix > <cutoff>)\" --reason 'not pixel art' --apply\n"
          f"  keep the cutoff above notpix.FLOOR ({notpix.FLOOR:+.3f}); below it"
          " the rule retires images known to be pixel art")


def add_align(p):
    p.add_argument("--limit", type=int)
    # 2048 phrases x 64 tokens is a 2.6 GiB activation: fine when align has the
    # card to itself, OOM while a captioner holds a few GB of it.
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--where", default="true")
    p.add_argument("--redo", action="store_true", help="rescore images already scored")
    p.add_argument("--top", type=int, default=0,
                   help="print the N worst-grounded captions")


def cmd_align(db, args):
    """Score every caption source against the image it describes."""
    from . import align

    for done, total in align.run(db, args.limit, args.where, args.batch, redo=args.redo):
        print(f"  scored {done}/{total}", flush=True)
    for r in db.execute(
            "SELECT a.cos, a.source, i.id, COALESCE(i.clean_path, i.path) p"
            " FROM align a JOIN images i ON i.id = a.image_id"
            " WHERE a.cos IS NOT NULL ORDER BY a.cos LIMIT ?", (args.top,)):
        print(f"  {r[0]:+.4f}  {r[1]:<12} {r[2]:<8} {r[3]}")
    n, = db.execute("SELECT count(*) FROM (SELECT image_id FROM align"
                    " WHERE cos IS NOT NULL GROUP BY image_id"
                    " HAVING max(cos) < ?) _q", (align.GATE,)).fetchone()
    print(f"  {n} images below the gate (cos < {align.GATE}: no source describes"
          " them) - review at /?ungrounded=1")


def add_neighbours(p):
    p.add_argument("--limit", type=int)
    p.add_argument("--k", type=int, default=16, help="neighbours to look at")
    p.add_argument("--quorum", type=int, default=3,
                   help="how many must independently agree before a keyword is kept")


def cmd_neighbours(db, args):
    """Keywords a quorum of an image's nearest neighbours agree on."""
    from . import neighbors

    kept = n = 0
    for id_, kw, err in neighbors.run(db, args.limit, args.k, args.quorum):
        n += 1
        kept += bool(kw) and err is None
        print(f"  {id_:<9} {kw if err is None else f'ERR {err}'}", flush=True)
    print(f"  {kept}/{n} reached quorum; the rest had no agreement, which is an"
          " answer and is stored as \"\"")


def add_snow(p):
    p.add_argument("--apply", action="store_true",
                   help="retire the live rows over the cut (default: measure and count)")
    p.add_argument("--rescore", action="store_true",
                   help="re-measure every flagged row and restore the snow rejects now spared")


def cmd_snow(db, args):
    """Backfill image_stats.snow and retire canvases of random noise."""
    from . import snow
    if args.rescore:
        for done, total, back in snow.rescore(db):
            print(f"  {done:,}/{total:,}  restored {back:,}", flush=True)
    for done, total, hit in snow.backfill(db):
        print(f"  {done:,}/{total:,}  static {hit:,}", flush=True)
    if args.apply:
        print(f"retired {snow.retire_all(db):,} ({snow.REASON};"
              " nothing deleted, `pad restore` reverses it)")
    else:
        print(f"{len(snow.live(db)):,} live rows over {snow.CUT}; --apply to retire them")


def add_outliers(p):
    p.add_argument("--limit", type=int)
    p.add_argument("--where", default="true")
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
            print(f"{col}: {outliers.isolation(db, table, col)} images")
    if args.top:
        ids, score, z, names, _ = outliers.scores(db)
        for i in np.argsort(-score)[:args.top]:
            hot = [f"{names[j]} z={z[i][j]:+.1f}" for j in np.argsort(-abs(z[i]))[:3]
                   if abs(z[i][j]) >= outliers.MILD]
            print(f"{score[i]:6.1f}  id {ids[i]:<8} {', '.join(hot)}")


def add_finetune(p):
    p.add_argument("--build", action="store_true",
                   help="score the candidate pairs and cache them, then stop. Needed"
                        " before any text run: the cache goes stale as the corpus"
                        " moves, and ~80 min of card at 4.22M texts (TODO 152)")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--limit", type=int, default=0,
                   help="train on the first N pairs (a smoke test)")
    p.add_argument("--freeze-image", action="store_true",
                   help="adapt the text tower only, leaving emb_image valid")
    p.add_argument("--image", action="store_true",
                   help="the other half: adapt the *image* tower on variant"
                        " families instead of on (image, text) pairs. Writes"
                        " emb_pixel_img, never emb_pixel - this one moves the"
                        " tower every stored vector depends on")
    p.add_argument("--drift", type=float, default=None,
                   help="weight of the anchor to the frozen base embedding"
                        " (--image only); 0 disables it, which is the run that"
                        " cost fine grain 0.6247 -> 0.6110")
    p.add_argument("--no-val", action="store_true",
                   help="skip held-out validation (a CPU smoke: it is cuda-only);"
                        " last.pt is still written on the clock")
    p.add_argument("--eval-min", type=float, default=30,
                   help="minutes of train time between validations and checkpoints")
    p.add_argument("--resume", action="store_true",
                   help="continue from this run's last.pt under emb_pixel-ckpt/")
    p.add_argument("--content", metavar="NPZ", default=None,
                   help="adapt the image tower on captions + noun P(yes) from"
                        " this label file (probes/content_distill.py labels)."
                        " Writes emb_pixel_content")
    p.add_argument("--steps", type=int, default=2700,
                   help="--content only: ~4s each, so 2700 is the 3h gate")
    p.add_argument("--noun-text", metavar="VOCAB_JSON", default=None,
                   help="--content only: also train P(yes) through the frozen text"
                        " tower (probes/content_vocab.json). Writes emb_pixel_content2")


def cmd_finetune(db, args):
    """Adapt SigLIP2 to this corpus with a LoRA over both towers."""
    from . import finetune

    fit = {"val": not args.no_val, "eval_s": args.eval_min * 60, "resume": args.resume}
    if args.build:
        rows = finetune.candidates(db)
        print(f"  {len(rows)} candidate pairs")
        for done, total in finetune.score(db, rows):
            print(f"  scored {done}/{total}", flush=True)
        pairs = finetune.dataset(db)
        print(f"  {len(pairs)} pairs survive rank>={finetune.RANK_MIN}"
              f" and the cap of {finetune.TEXT_CAP}")
        return
    if args.content:
        run = finetune.train_content(
            db, args.content, args.steps, lr=args.lr if args.lr != 1e-4 else 2e-5,
            drift=4.0 if args.drift is None else args.drift,
            limit=args.limit or None, noun_text=args.noun_text, **fit)
        for done, total, loss, metrics in run:
            if metrics:
                print(f"  step {done}/{total}  capAUC {metrics[0]:.4f}  tagAUC {metrics[1]:.4f}"
                      f"  held noun BCE {metrics[2]:.5f}", flush=True)
            elif done % 20 == 0 or args.limit:
                print(f"  step {done}/{total}  caption {loss[0]:.3f}  noun {loss[1]:.3f}"
                      f"  drift {loss[2]:.5f}  noun-text {loss[3]:.3f}", flush=True)
        name = "pixel_content" + ("2" if args.noun_text else "")
        print(f"  merged model written to emb_{name}{'-smoke' if args.limit else ''}"
              f"\n  now: probes/content_distill.py tower {name} - the chip-deck gate")
        return
    if args.image:
        pairs = finetune.families(db)
        print(f"  {len(pairs)} pairs from variant families above"
              f" ink {finetune.INK_MIN}, capped at {finetune.FAM_CAP} per family")
        run = finetune.train_image(
            db, args.epochs, args.batch if args.batch != 48 else 24,
            args.lr if args.lr != 1e-4 else 2e-5, limit=args.limit or None,
            drift=finetune.DRIFT if args.drift is None else args.drift,
            **fit)
    else:
        run = finetune.train(
            db, args.epochs, args.batch, args.lr, limit=args.limit or None,
            freeze_image=args.freeze_image, **fit)
    out = None
    for done, total, loss, metrics in run:
        if metrics:
            where = "baseline    " if done == 0 else f"step {done}/{total}"
            loss = "" if done == 0 else f"  loss {loss:.4f}"
            # the third metric only exists for --image, and it is the one that
            # decides the run: 42% of families violate on the stored vectors.
            extra = f"  violating {metrics[2]:.1%}" if len(metrics) > 2 else ""
            print(f"  {where}{loss}"
                  f"  capAUC {metrics[0]:.4f}  tagAUC {metrics[1]:.4f}{extra}",
                  flush=True)
        elif done % 20 == 0 or done == total or args.limit:
            # every step under --limit: a smoke run is short enough that the
            # 20-step stride prints nothing at all, which reads as a hang.
            print(f"  step {done}/{total}  loss {loss:.4f}", flush=True)
    out = (finetune.IMG_ADAPTER if args.image else finetune.ADAPTER)
    if args.limit:
        out = out.with_name(out.name + "-smoke")
    print(f"  merged model written to {out}")
    if args.image:
        print("  now: probes/emb_margin.py against the new vectors, and"
              " `pad bench embed siglip2,pixel_img` - this run moves the image"
              " tower, so unlike --freeze-image the bench can actually see it."
              " A corpus-wide re-embed is ~4.7h and five thresholds"
              " (notpix, dupes, outliers, sheetness, align.GATE) are"
              " calibrated on the vectors it replaces.")
    else:
        print("  now: pad bench embed siglip2,pixel — the cheap verdict, which"
              " embeds its own 500 images. A corpus-wide `pad embed pixel` is"
              " ~5h and is only worth it once that verdict is good.")


def add_bench(p):
    p.add_argument("kind", choices=["embed", "caption"])
    p.add_argument("models", help="comma-separated model names")
    p.add_argument("-n", type=int, default=500)
    p.add_argument("--set", dest="evalset", default=None,
                   help="default: 'opus' for caption, 'variants' for embed."
                        " 'variants' (live human-art copy/recolour/animation"
                        " families, the group id as the class - no labelling,"
                        " and the only big human-art retrieval set),"
                        " 'gt' (every image with a ground-truth caption,"
                        " 'gt:<source>' for one of them),"
                        " 'opus' (the default: hand-labelled subjects, the"
                        " only set labelled in a captioner's own vocabulary,"
                        " and the only one that is human art - the generated"
                        " sources below are retired and score a benchmark,"
                        " not the corpus),"
                        " 'pixelgpt', 'lpc', or a directory whose subdirs are"
                        " classes")
    p.add_argument("--by-source", action="store_true",
                   help="subj@12 broken down by images.source - entry 0's"
                        " yardstick. Reads stored captions only, so check the"
                        " per-source coverage column before trusting a row")
    p.add_argument("--judge", action="store_true",
                   help="the comparison table: an LLM judge of 'names the"
                        " subject' with the lexical hit, a shuffled-pair floor"
                        " and a paired interval against the first model. Reads"
                        " stored captions only and needs the card for the judge"
                        " (--set corpus is the corpus-representative set)")
    p.add_argument("--cosine", action="store_true",
                   help="also report R@1/family judged by Qwen3-Embedding."
                        " Off by default: it costs ~1GB of VRAM, so it OOMs"
                        " against a running caption job, and docs/measured/README.md"
                        " § 2c is why it is no longer the ruler")


def cmd_bench(db, args):
    """Score embedders/captioners on labelled sprites."""
    from . import bench

    # the two kinds need different sets and there is one --set: a captioner is
    # judged on the hand-written subjects, an embedder on the proved variant
    # families. `pixelgpt`/`lpc` still work and now score retired rows.
    args.evalset = args.evalset or ("variants" if args.kind == "embed" else "opus")
    if args.by_source:
        cols = "".join(f"{m:>12}{'cov':>7}" for m in args.models.split(","))
        print(f"{'source':24}{'n':>5}{cols}")
        for src, n, sc in bench.by_source(db, args.models.split(","), args.n,
                                          source=args.evalset):
            print(f"{src:24}{n:>5}" + "".join(
                f"{x:>12.3f}" if i % 2 == 0 else f"{x:>7.2f}"
                for i, x in enumerate(sc)), flush=True)
        return

    if args.judge:
        models = args.models.split(",")
        print(bench.JUDGED_HEAD)
        with bench.card() as smi:
            for r in bench.compare(db, models, args.n, args.evalset, ref=models[0]):
                print(bench.judged_line(r), flush=True)
        print(bench.judge_rate(smi))
        return

    kw = {} if args.kind == "embed" else {"cosine": args.cosine}
    fn = bench.embedders if args.kind == "embed" else bench.captioners
    header = ("cat@1  cat-mAP  fam@1  fam-mAP" if args.kind == "embed"
              else ("R@1    fam    " if args.cosine else "") + "coverage  subj   subj@12")
    print(f"{'model':32} {header}")
    # A score with no rate beside it cannot be acted on: the question a
    # challenger is being asked is always "better, and at what per-image cost
    # over 1.2M rows". The clock runs between yields, so it is per model, and
    # bench.card samples nvidia-smi while it does - a stage that owns the GPU
    # and does not saturate it is doing its work somewhere else (§ 14f).
    n = len(bench.evalset(db, args.n, source=args.evalset)[1])
    corpus = db.execute("SELECT count(*) FROM images WHERE state='live'").fetchone()[0]
    rows = fn(db, args.models.split(","), args.n, source=args.evalset, **kw)
    while True:
        with bench.card() as smi:
            got = next(rows, None)
        if got is None:
            break
        name, sc = got
        print(f"{name:32} " + "  ".join(f"{x:.3f}" for x in sc), flush=True)
        # a cached model (nothing left to caption, or a combination of vectors
        # already computed) is not a rate, so say nothing rather than a number
        # that is only true of a re-run.
        if smi["seconds"] > 5:
            print(f"{'':32} {bench.rate(smi, n, corpus)}", flush=True)


def add_probe(p):
    p.add_argument("attrs", nargs="?",
                   help="comma-separated; default is every facets.PROBES key")
    p.add_argument("--cov", type=float,
                   help="override the coverage; default is facets.COVERAGE")
    p.add_argument("--dry", action="store_true",
                   help="fit and score, print the operating point, write nothing")


def cmd_probe(db, args):
    """Write the SEEN attributes a linear probe can answer off stored vectors."""
    from . import facets

    for attr in (args.attrs or ",".join(facets.PROBES)).split(","):
        for line in facets.probe(db, attr, cov=args.cov, dry=args.dry):
            print(line, flush=True)


def add_verify(p):
    p.add_argument("scorers", nargs="?", default="agree,cosine,sam3",
                   help="comma-separated, from verify.SCORERS")
    p.add_argument("-n", type=int, default=200)
    p.add_argument("--set", dest="evalset", default="opus",
                   choices=["opus", "tags"],
                   help="opus: hand-written subjects (comparable with § 14n). "
                        "tags: wd-tagger's own output, the real population")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ensemble", action="store_true",
                   help="fit entry 5's logistic regression over verify.FEATURES"
                        " and report its out-of-fold AUC and weights")


def cmd_verify(db, args):
    """Rank tag verifiers on a negative control, with no human labels."""
    from . import verify

    names = [n for n in args.scorers.split(",") if n]
    if args.ensemble:
        rows = verify.triples(db, args.n, args.evalset, args.seed)
        a, (lo, hi), w = verify.ensemble(db, rows)
        print(f"ensemble  AUC={a:.4f}  [{lo:.3f}, {hi:.3f}]  n={len(rows)} pairs,"
              " out-of-fold, grouped by image")
        for c, x in w:
            print(f"  {c:18}{x:+.3f}")
        return
    print(f"{'scorer':16}{'AUC':>8}{'95% CI':>18}{'pairs':>7}{'dec':>7}{'acc':>7}")
    for name, a, lo, hi, k, dec, acc in verify.rank(db, names, args.n,
                                                    args.evalset, args.seed):
        print(f"{name:16}{a:8.4f}   [{lo:.3f}, {hi:.3f}]{k:7d}{dec:7.3f}"
              f"{acc:7.3f}", flush=True)


def add_search(p):
    p.add_argument("query")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--on", choices=["emb_image", "emb_text"],
                   default="emb_image",
                   help="match the phrase against pixels (SigLIP2) or descriptions")


def cmd_search(db, args):
    """Nearest images to a phrase."""
    from . import embed

    for image_id, dist in embed.search(db, args.query, args.k, args.on):
        row = db.execute(
            "SELECT i.path, f.objects FROM images i"
            " LEFT JOIN image_facets f ON f.image_id = i.id WHERE i.id=?",
            (image_id,)).fetchone()
        # `<=>` is cosine *distance*, so the similarity is 1 - it
        print(f"{1 - dist:.3f}  {row['path']}  {row['objects'] or ''}")


def add_authors(p):
    p.add_argument("--titles", action="store_true",
                   help="first read the flagged reddit titles with the LLM (text only)")
    p.add_argument("--names", action="store_true",
                   help="write a title's credited name as the author, not only"
                        " that the uploader is not the artist")
    p.add_argument("--limit", type=int, help="with --titles: read this many")


def cmd_authors(db, args):
    """Rebuild `image_author`: one resolved author (or game) per image."""
    from . import author

    if args.titles:
        print(f"{author.titles(db, args.limit):,} titles read")
    author.resolve(db)
    print("{:,} copy families under two names, {:,} rows flagged, {:,} keys merged on one"
          " handle in one copy or recolour family".format(*author.reposts(db)))
    print("{:,} rows a title credits to someone else, {:,} with a name".format(
        *author.credits(db, args.names)))
    author.resolve(db)      # again: the claims above changed who is whose
    for fam, n, person, game, distinct in author.coverage(db):
        print(f"{fam:>16} {n:>9,} live  {person:>9,} person  {game:>9,} game"
              f"  {distinct:>8,} distinct")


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
    "searx":        lambda s, a, db: (s.searx(a.query, a.pages), f"searx:{a.query}", None),
    "searx-things": lambda s, a, db: (s.searx_things(a.pages), "searx:things", None),
    "freepixel":    lambda s, a, db: (s.freepixel(), "freepixel", "CC0"),
    "pixilart":     lambda s, a, db: (s.pixilart(db), "pixilart", None),
    "pixeljoint":   lambda s, a, db: (s.pixeljoint(db), "pixeljoint", None),
    "spriters":     lambda s, a, db: (s.spriters(db), "spriters", None),
    "pixeljoint-recheck": lambda s, a, db: (s.pixeljoint_recheck(db), "pixeljoint", None),
    "pixeljoint-authors": lambda s, a, db: (s.pixeljoint_authors(db), "pixeljoint", None),
    "spriters-recheck":   lambda s, a, db: (s.spriters_recheck(db), "spriters", None),
    "itch":         lambda s, a, db: (s.itch(pages=a.pages), "itch", None),
    "reddit":       lambda s, a, db: (s.reddit(a.sub, proxy=a.proxy, headless=not a.headed),
                                      f"reddit:{a.sub}", None),
    "reddit-dump":  lambda s, a, db: (s.reddit_dump(a.dump, a.sub), f"reddit:{a.sub}", None),
    # --sub all: scrape.ARCTIC_SUBS in order
    "arctic":       lambda s, a, db: (s.arctic(db, a.sub), f"reddit:{a.sub}", None),
    "reddit-authors": lambda s, a, db: (s.reddit_authors(db), "reddit-authors", None),
    "oga":          None,   # hf_oga: its own path into ingest
    "lpc":          None,   # hf_lpc: likewise
    "retry":        None,   # scrape.retry: one harvest per source it re-asks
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
        elif name == "arctic" and args.sub == "all":
            for sub in scrape.ARCTIC_SUBS:
                yield f"arctic:{sub}", lambda sub=sub: scrape.harvest(
                    db, scrape.arctic(db, sub), f"reddit:{sub}",
                    limit=args.limit, workers=args.workers)
        elif name == "retry":
            for source, items in scrape.retry(db):
                yield f"retry:{source}", lambda s=source, i=items: scrape.harvest(
                    db, i, s, limit=args.limit, workers=args.workers, again=True)
        else:
            items, source, license = SCRAPERS[name](scrape, args, db)
            yield name, lambda i=items, s=source, l=license: scrape.harvest(
                db, i, s, l, limit=args.limit, workers=args.workers)


def cmd_scrape(db, args):
    """Download images from a source."""
    from . import scrape

    for name, gen in _scrape_jobs(scrape, db, args):
        added, failed = 0, collections.Counter()
        for what, id_, err in gen():
            if err:
                # by kind, so `pad status` can read failures off the last line
                failed[getattr(getattr(err, "response", None), "status_code", None)
                       or type(err).__name__] += 1
                print(f"  !! {what}: {err}", flush=True)
            added += id_ is not None
            if id_ and added % 100 == 0:
                print(f"  {name}: {added} added, failed {dict(failed.most_common())}", flush=True)
        print(f"{name}: {added} new images, failed {dict(failed.most_common())}", flush=True)


# --- the pipeline and its dashboards ----------------------------------------

def add_run(p):
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--once", action="store_true", help="one chunk, then exit")
    p.add_argument("--ignore-busy", action="store_true",
                   help="use the GPU even while something else is on it")
    p.add_argument("--serial", action="store_true",
                   help="one stage at a time, instead of the lanes concurrently")
    # for the hours when an ad-hoc job holds the card: `pipeline.fits` holds a card
    # stage that has no room, but the LLM stages pass it whenever their model is
    # resident (they talk to llama-swap, which is what holds the card), so they would swap a 9GB
    # model in and out under a running caption pass. --lane cpu keeps the cheap
    # stages draining without that fight.
    # (pipeline.LANES, spelled out: importing pipeline here would load it for
    # every command's --help)
    p.add_argument("--lane", choices=["cpu", "measure", "vec", "gpu"], help="run only one lane")


def cmd_run(db, args):
    """Run the priority pipeline: cheap stages first. See docs/pipeline.md."""
    from . import pipeline

    # No startup census here. It is a banner nobody acts on, `./status.py` prints
    # the same counts on demand, and it is fifteen full scans standing between a
    # restart and the first chunk: 19.6s when the WAL is healthy and 986s when it
    # is not, which is how a restart came to look like a hang.
    busy = not args.ignore_busy
    if args.once or args.serial:
        for name, n in pipeline.loop(db, args.chunk, once=args.once,
                                     skip_if_busy=busy, lane=args.lane):
            print(f"{time.strftime('%H:%M:%S')}  {name}: {n}", flush=True)
            if name == "idle":
                break
        return
    # the lanes run in parallel (pipeline.STAGES says why there are four); `db`
    # here is unused by them - each lane opens its own.
    names = [args.lane] if args.lane else pipeline.LANES
    for lane, name, n in pipeline.lanes(args.chunk, skip_if_busy=busy, names=names):
        print(f"{time.strftime('%H:%M:%S')}  [{lane}] {name}: {n}", flush=True)


def add_browse(p):
    p.add_argument("port", type=int, nargs="?", default=8800)
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to expose on the LAN")


def cmd_browse(db, args):
    """Serve the review UI on localhost."""
    from . import browse

    browse.serve(args.port, args.host)


def cmd_status(db, args):
    """Are the background jobs alive, bounded and moving?"""
    from . import status

    status.report(db, args.window)


def add_status(p):
    p.add_argument("window", type=int, nargs="?", default=0,
                   help="sample rates over this many seconds")


def cmd_evals(db, args):
    """Every stored head against the owner's key; flags a move past the last run."""
    from . import evals

    rows = [(r, None, False) for r in evals.measure(db)] if args.dry else evals.run(db)
    for (head, metric, v, lo, hi, n), prev, flag in rows:
        was = f"  was {prev['value']:.4f} ({prev['at']:%Y-%m-%d})" if prev else ""
        print(f"{'DRIFT ' if flag else '      '}{head:7s} {metric:9s} {v:.4f}"
              f" [{lo:.4f}, {hi:.4f}]  n={n:,}{was}")


def add_evals(p):
    p.add_argument("--dry", action="store_true", help="measure and print, store nothing")


def cmd_stats(db, args):
    """Corpus totals."""
    row = db.execute(
        "SELECT count(*) n, sum(bytes)/1e6 mb, avg(n_colors)::float8 c,"
        " count(*) FILTER (WHERE pixel_scale > 1) upscaled"
        " FROM images WHERE state='live'").fetchone()
    print(f"{row['n'] or 0} images, {row['mb'] or 0:.1f} MB, "
          f"avg {row['c'] or 0:.0f} colours, {row['upscaled'] or 0} upscaled")
    for m, c in db.execute("SELECT model, count(*) FROM captions GROUP BY model"):
        print(f"  captions[{m}]: {c}")
    for m, c in db.execute("SELECT origin, count(*) FROM dupe_edges GROUP BY 1"):
        print(f"  dupes[{m}]: {c}")
    print("  facets:", db.execute(
        "SELECT count(*) FROM image_facets WHERE style IS NOT NULL").fetchone()[0])


def cmd_dashviews(db, args):
    """Refresh the dashboard's materialized views.

    Its own command and its own job in run-all.sh, not a pipeline stage: the
    stage list is driven by pending-set SQL over columns a stage writes, and
    "an hour has passed" is not that. It is also why these four views were
    *empty* from the day they were created - the refresh had no caller at
    all, so the dashboard read 0 sources, 0 rejects and an empty facet
    cloud, and every panel behind them was a blank chart nobody could tell
    from a quiet corpus (2026-09-19). Fifteen seconds an hour, CONCURRENTLY,
    so readers never block.
    """
    from . import pg
    for name in pg.MATVIEWS:
        t = time.time()
        db.execute(f"REFRESH MATERIALIZED VIEW CONCURRENTLY {name}")
        db.commit()
        print(f"{name}: {time.time() - t:.1f}s", flush=True)


# --- wiring -----------------------------------------------------------------

def cmd_migrate(db, args):
    """Show the schema revision. Alembic is what moves it.

    This used to be the only command that wrote DDL, because the DDL lived in
    `pad/db.py` and `connect()` would otherwise rebuild five indexes over 694k
    rows while three other writers waited on the file lock - which is how a
    12-hour caption pass died twice in one day. `alembic upgrade head` is the
    command now, and a revision is a file in `alembic/versions/`.
    """
    v = db.execute("SELECT version_num FROM alembic_version").fetchone()
    print(f"schema {v[0] if v else 'unstamped'}; `alembic upgrade head` to move it")


def add_rejectlike(p):
    p.add_argument("--reason", default="manual_review",
                   help="which rejects to search from, as a SQL LIKE")
    p.add_argument("--keep", type=int, default=5000,
                   help="how many of the ranking to write as candidates")
    p.add_argument("--top", type=int, default=0, help="print the N closest")


def cmd_rejectlike(db, args):
    """Rank kept images by how close they sit to something already rejected."""
    from . import notpix

    for done, total in notpix.like_rejects(db, args.reason, args.keep):
        print(f"  scored {done}/{total}", flush=True)
    n = db.execute("SELECT count(*) FROM image_facts WHERE attr = ?",
                   (notpix.REJECT_ATTR,)).fetchone()[0]
    for r in db.execute(
            "SELECT p.conf, i.source, COALESCE(i.clean_path, i.path) FROM image_facts p"
            " JOIN images i ON i.id = p.image_id WHERE p.attr = ?"
            " ORDER BY p.conf DESC LIMIT ?", (notpix.REJECT_ATTR, args.top)):
        print(f"  {r[0]:.4f}  {r[1]:<24} {r[2]}")
    print(f"{n:,} candidates written; review them in "
          "pad browse at /label?q=rejectlike (keep or reject, closest first)")


def add_suspects(p):
    p.add_argument("--seed", type=int, default=0, help="the draw's random seed")
    p.add_argument("--certify", metavar="RULE",
                   help="instead of the pilot, a uniform draw from where rule"
                        " RULE fires: a suspects.RULES name or a round, e.g. v2")
    p.add_argument("--n", type=int, default=100,
                   help="cards for --certify (72 certifies a clean sweep at"
                        " two-sided lb 0.95, ~93 one with one miss)")
    p.add_argument("--uniform", type=int, metavar="N",
                   help="instead: deal N cards drawn uniformly over the whole"
                        " scored population - entry 45's unbiased stratum,"
                        " which a round only trickles 20 of")
    p.add_argument("--keep", type=int, metavar="N",
                   help="instead: deal N cards from the latest round's 100,000"
                        " surest keeps and N/3 from everything it scores >= 0.5")
    p.add_argument("--again", type=int, metavar="N",
                   help="instead: re-deal N answered cards blind, half uniform"
                        " and half where an out-of-fold fit scores 0.4-0.6, to"
                        " /label?q=again (self-agreement, § 14cw)")
    p.add_argument("--holdout", type=int, metavar="N",
                   help="instead: deal N uniform cards as the model search's"
                        " untouched test deck, to /label?q=holdout")
    p.add_argument("--retire", metavar="RULE",
                   help="instead: list the live images RULE fires on, if it has"
                        " cleared the bar on both looks (default: only list)")
    p.add_argument("--apply", action="store_true",
                   help="with --retire: retire exactly the ids that listing"
                        " wrote, undone by `pad restore --reason"
                        " reject_suspect:RULE`")


def cmd_suspects(db, args):
    """Draw the pilot deck, or one rule's certify cohort."""
    from . import suspects
    if args.uniform:
        return suspects.draw_uniform(db, args.uniform)
    if args.keep:
        return suspects.draw_keep(db, args.keep, args.keep // 3, args.seed)
    if args.again:
        suspects.draw_again(db, args.again // 2, args.again - args.again // 2, args.seed)
        for s, n, k, lo, hi, kr, rk in suspects.again_tally(db):
            print(f"  {s:<18} {k}/{n} agree [{lo:.3f}, {hi:.3f}]"
                  f"  keep->reject {kr}, reject->keep {rk}")
        return
    if args.holdout:
        return suspects.draw_holdout(db, args.holdout, args.seed)
    if args.retire:
        return suspects.retire_fires(db, args.retire, args.apply)
    if args.certify:
        fires, added = suspects.certify(db, args.certify, args.n, args.seed)
        print(f"{args.certify} fires on {fires:,} images; {added:,} cards added")
    else:
        print(f"{suspects.draw(db, args.seed):,} cards added")
        # realised, not planned: an image in two strata counts once, so a
        # cell can come out thinner than its WEIGHT
        for s, n in db.execute(
                "SELECT pad_json(value)->>'stratum', count(*) FROM image_facts"
                " WHERE attr = ? GROUP BY 1 ORDER BY 1", (suspects.ATTR,)):
            print(f"  {s:<24} {n} cards")
    print("label them in pad browse at /label?q=suspects")
    for s, n, neg, lo, hi in suspects.tally(db):
        print(f"  {s:<22} {neg}/{n} rejected [{lo:.2f}, {hi:.2f}]")


def add_bg(p):
    p.add_argument("--deal", type=int, default=0, metavar="PER",
                   help="deal PER random images of each background kind to /label?q=bg")
    p.add_argument("--deal-fg", type=int, default=0, metavar="PER",
                   help="deal PER pixel-art images of each FG_KINDS to /label?q=fg,"
                        " with the student's mask (GPU: stop the pipeline)")
    p.add_argument("--mask", action="store_true",
                   help="store the student's subject bbox and fraction as bg:subject on every"
                        " image with P(scene) < 0.5 (GPU: stop the pipeline)")
    p.add_argument("--scene", action="store_true",
                   help="refit the scene head and rescore every live image (CPU); the `scene` stage scores new rows")


def add_objects(p):
    p.add_argument("--deal", type=int, default=100, metavar="PER",
                   help="deal PER pixel-art images of each mask source (alpha, student) to"
                        " /label?q=obj with their pieces (student: GPU, or PAD_DEVICE=cpu)")
    p.add_argument("--train", type=int, metavar="N",
                   help="deal N student cards marked as training labels, outside the yardstick")
    p.add_argument("--recut", action="store_true",
                   help="cut the dealt cards again with the current code; a card whose"
                        " pieces moved goes back in the deck")
    p.add_argument("--store", action="store_true",
                   help="store every alpha image's pieces as obj:pieces and a label PNG (CPU)")
    p.add_argument("--taps", action="store_true",
                   help="deal the dropped join deck's proposals to /label?q=objj as tap cards, one"
                        " object each, with SAM 3's features stored beside them (GPU)")
    p.add_argument("--pairs", action="store_true",
                   help="deal the joined pieces of every fixed card to /label?q=objp as pair cards")
    p.add_argument("--merged", metavar="KEY",
                   help="deal the cards graded merged to /label?q=objp as pairs of neighbouring"
                        " sprites cut by the backdrop, their masks under KEY (CPU)")


def cmd_objects(db, args):
    """The object-pieces judging deck."""
    from . import objects
    if args.recut:
        n, moved = objects.recut(db)
        print(f"{n:,} cards recut, {moved:,} moved and back in /label?q=obj")
        return
    if args.taps:
        print(f"{objects.deal_taps(db):,} tap cards dealt to /label?q=objj")
        return
    if args.pairs:
        print(f"{objects.deal_joins(db):,} pair cards dealt to /label?q=objp")
        return
    if args.merged:
        print("pairs dealt to /label?q=objp, merged cards read, cards with a pair:", objects.deal_merged(db, key=args.merged))
        return
    if args.store:
        t0 = time.time()
        for done, n in objects.store(db):
            print(f"  {done:,}/{n:,} stored, {done / (time.time() - t0):.0f} img/s", flush=True)
        return
    if args.train:
        n = objects.deal(db, args.train, sources=("student",), deck="train")
    else:
        n = objects.deal(db, args.deal)
    print(f"{n:,} cards dealt to /label?q=obj")


def cmd_bg(db, args):
    """The background detector's judging deck."""
    from . import bg
    if args.deal:
        print(f"{bg.deal(db, args.deal):,} cards dealt to /label?q=bg")
    if args.deal_fg:
        print(f"{bg.deal_fg(db, args.deal_fg):,} cards dealt to /label?q=fg")
    if args.mask:
        t0 = time.time()
        for done, n in bg.mask_pass(db):
            if done % 51_200 < 1024 or done == n:
                print(f"  {done:,}/{n:,} boxed, {done / (time.time() - t0):.0f} img/s", flush=True)
    if args.scene:
        for done, n in bg.scene_score(db):
            if done % 200_000 < 20_000 or done == n:
                print(f"  {done:,}/{n:,} scored", flush=True)


def add_reask(p):
    p.add_argument("--deal", metavar="TASK",
                   help="deal re-ask cards for TASK (an answers.task, e.g. medium)"
                        " to /label?q=again; with --uniform or --ranked")
    p.add_argument("--uniform", type=int, metavar="N", help="N keys uniform over the eligible")
    p.add_argument("--ranked", type=int, metavar="N",
                   help="medium only: the N labels cleanlab rates least likely right")
    p.add_argument("--audit", action="store_true",
                   help="medium only: the labels the file's measurements contradict,"
                        " ahead of every card already dealt (entry 104.3)")
    p.add_argument("--split", action="store_true",
                   help="medium only: every plain 'pixel art' from before the true-pixel-art"
                        " button, ahead of every card already dealt")
    p.add_argument("--reconcile", action="store_true",
                   help="list store rows that disagree with what the log resolves to")
    p.add_argument("--apply", action="store_true", help="with --reconcile: write and act on them")
    p.add_argument("--readgate", action="store_true",
                   help="move v4's unanswered read cards to /label?q=readgate (entry 96)")


def cmd_reask(db, args):
    """The answer log (TODO entry 100): deal re-asks, reconcile, flip rates."""
    from . import answers, reject
    if args.readgate:
        print(f"{reject.readgate(db):,} cards moved to /label?q=readgate")
    if args.deal:
        if args.split:
            from . import medium
            n = answers.deal(db, args.deal, medium.split_ids(db), band="split", first=True)
            print(f"{n:,} split cards dealt to the front of /label?q=again")
        elif args.audit:
            n = answers.deal(db, args.deal, answers.audit(db), band="audit", first=True)
            print(f"{n:,} audit cards dealt to the front of /label?q=again")
        else:
            ids = (answers.ranked(db, args.ranked) if args.ranked
                   else answers.uniform(db, args.deal, args.uniform or 200))
            print(f"{answers.deal(db, args.deal, ids, band='ranked' if args.ranked else 'uniform'):,}"
                  f" {args.deal} cards dealt to /label?q=again")
    if args.reconcile:
        n, tally = 0, collections.Counter()
        for task, i, store, now, act, ids in answers.reconcile(db, args.apply):
            n += 1
            tally[(task, act)] += 1
            if n % 500 == 0:
                print(f"  {n:,} rows...", flush=True)
            if act and (args.apply and ids or not args.apply):
                print(f"  {task:<24} {i:>9} {store!s:>12} -> {now!s:<12} {act} {len(ids) or ''}")
        for (task, act), k in sorted(tally.items(), key=str):
            print(f"  {task:<24} {act or '-':<16} {k:,}")
        print(f"{n:,} store rows {'rewritten' if args.apply else 'disagree (dry run)'}")
    for t, n, k, lo, hi, dirs in answers.flips(db):
        print(f"  {t:<28} {k}/{n} flipped [{lo:.3f}, {hi:.3f}]  {dirs}")
    for band, n, k, lo, hi in answers.band_flips(db, "medium"):
        print(f"  medium, dealt {band:<16} {k}/{n} flipped [{lo:.3f}, {hi:.3f}]")


def cmd_pref_deck(db, args):
    """Score every pending card with the weighted taste model, so /label?q=prefhi
    can draw a deck ordered by predicted score instead of a uniform sample."""
    from . import pref
    total = 0
    for done, n in pref.score(db):
        total = n
        print(f"  {done:,}/{n:,}", flush=True)
    print(f"scored {total:,} pending cards; label them in pad browse at /label?q=prefhi")


def add_reject_gate(p):
    p.add_argument("--apply", action="store_true",
                   help="retire them (with byte copies and recolours); the undo is"
                        " pad restore --reason on the printed reason")
    # the vec lane runs this stage last and arrivals keep it busy, so a
    # corpus-wide backlog got one 20k chunk per ~10 min there: 6.17M rows was
    # ~2 days, and a standalone loop is ~40s a chunk (2026-09-23)
    p.add_argument("--backlog", action="store_true",
                   help="score (and, armed, retire) every pending row now, newest first")
    # a timestamp and not "all": a re-run with the same one skips what the
    # killed run already re-stamped
    p.add_argument("--rescore", metavar="BEFORE",
                   help="re-score (and, armed, retire) live rows last scored before this"
                        " UTC timestamp: a new model or cut reaching rows already stamped")
    # one process is one core (63% python + 27% its backend at 316 rows/s,
    # 2026-10-13), so 10M rows was 9 hours beside 19 idle cores
    p.add_argument("--shard", metavar="K/N", default="0/1",
                   help="with --rescore: only ids with id %% N = K, one process per K")


def cmd_reject_gate(db, args):
    """The arrival reject gate: what its cut takes of the rows it has scored."""
    from . import reject
    if args.backlog or args.rescore:
        t = time.time()
        k, n = map(int, args.shard.split("/"))
        ids = args.rescore and [r[0] for r in db.execute(
            "SELECT id FROM images WHERE state = 'live' AND reject_at < ? AND id % ? = ?"
            " ORDER BY id DESC", (args.rescore, n, k)).fetchall()]
        db.rollback()
        for done, total in reject.run(db, ids=ids or None):
            print(f"\n{time.strftime('%H:%M:%S')} scored {done:,}/{total:,}"
                  f" ({done / (time.time() - t):.0f} rows/s)", flush=True)
    ids = reject.over(db)
    scored, = db.execute("SELECT count(*) FROM images WHERE state = 'live'"
                         " AND reject_at IS NOT NULL").fetchone()
    print(f"{len(ids):,} of {scored:,} scored live rows over p >= {reject.DEFAULT}"
          f" ({', '.join(f'{s} p >= {v}' for s, v in reject.CUT.items())}) and no person's answer"
          f" ({'armed' if reject.ARMED else 'shadow: the stage retires nothing'})")
    if args.apply:
        n = reject.retire(db)
        print(f"\n{n:,} retired as '{reject.REASON}' or its recolours\n"
              f"undo: pad restore --reason '{reject.REASON}',"
              f" then --reason '{reject.REASON}: recolour of %'")


def add_medium(p):
    p.add_argument("--gate-deck", type=int, metavar="N",
                   help="deal N uniform cards over what medium.GATE holds back")
    p.add_argument("--gate-cut", type=float, metavar="P",
                   help="deal (or, with --retire-gate, retire) below this"
                        " P(pixel art) instead of medium.RETIRE")
    p.add_argument("--gate-floor", type=float, metavar="P",
                   help="with --gate-deck: deal a band [P, --gate-cut) rather"
                        " than a prefix, which is how a cut above the current"
                        " one gets answers at all")
    p.add_argument("--random-deck", type=int, metavar="N",
                   help="deal N uniform cards over unanswered live images (the"
                        " :random stratum the loss share divides by)")
    p.add_argument("--retire-gate", action="store_true",
                   help="report the gate cards' bound; retires the held-back images with --apply")
    p.add_argument("--apply", action="store_true", help="with --retire-gate")
    p.add_argument("--round", action="store_true",
                   help="fit on every answer so far, rescore the corpus and deal"
                        " the next deck; /label?q=medium runs this itself when it empties")
    p.add_argument("--fit", action="store_true",
                   help="instead: fit and print the held-out report, writing nothing")


def cmd_medium(db, args):
    """Pixel art or which medium: the held-out report, or the next round."""
    from . import medium
    if args.gate_deck:
        return medium.deal_gate(db, args.gate_deck, cut=args.gate_cut,
                                floor=args.gate_floor)
    if args.random_deck:
        return medium.deal_random(db, args.random_deck)
    if args.retire_gate:
        bands, lost_hi, share, done = medium.retire_gate(db, args.apply,
                                                         args.gate_cut or medium.RETIRE)
        print(f"{'band':>13} {'cards':>6} {'pix':>4} {'rate ub':>8} {'pool':>9} {'lost ub':>8}")
        for lo, hi, n, k, top, pool in bands:
            print(f"{lo:>5}-{hi:<7} {n:>6} {k:>4} "
                  + (f"{top:>8.3f} {pool:>9,} {top * pool:>8,.0f}" if n
                     else f"{'-':>8} {pool:>9,} {'-':>8}"))
        print(f"pixel art lost at 95% ub: {lost_hi:,.0f} = {share:.2%} of the corpus's,"
              f" against {medium.LOSS:.0%}; retired {done:,}")
        return

    if args.fit:
        m = medium.fit(db)
    elif args.round and (got := medium.next_round(db)):
        m = medium.load(got[0])
    else:
        m = None
    if m:
        r = m["report"]
        print(f"fitted on {m['n']:,} answers, {m['not_pixel']:,} not pixel art;"
              f" kinds {m['counts']}")
        print(f"  P(pixel art), family folds: AUC {r['auc']:.4f}")
        for s, v in r["sources"].items():
            print(f"  {s:<24} held out: AUC {v['auc']:.4f} (zero-shot {v['zero_shot']:.4f}),"
                  f" {v['not_pixel']}/{v['n']} not pixel art")
        print(f"  kind, family folds: balanced accuracy {r['kind_balanced']:.3f}")
        for k, (hit, n) in r["kind_recall"].items():
            print(f"    {k:<30} {hit}/{n}")
    print("label them in pad browse at /label?q=medium")
    for s, n, other, right in medium.tally(db):
        print(f"  {s:<32} {n} answered, {other} not pixel art, round's kind right {right}/{n}")


def add_palette(p):
    p.add_argument("--limit", type=int, help="tag at most N images this run")
    p.add_argument("--where", default="true", help="extra SQL filter on images")
    p.add_argument("--batch", type=int, default=2000,
                   help="rows per commit; the pass prints every batch")
    p.add_argument("--redo", action="store_true", help="re-tag images already tagged")
    p.add_argument("--top", type=int, default=13, help="print the N most common tags")


def cmd_palette(db, args):
    """Tag each image with the published palette its colours sit inside."""
    from . import palette

    for done, total in palette.run(db, args.limit, args.where, args.batch, args.redo):
        print(f"  scanned {done}/{total}", flush=True)
    for r in db.execute(
            "SELECT value, count(*) FROM image_facts WHERE attr = 'palette'"
            " GROUP BY value ORDER BY count(*) DESC LIMIT ?", (args.top,)):
        print(f"  {r[1]:>9,}  {r[0]}")
    print("browse them at /images?palette=<name>")


def add_geom(p):
    p.add_argument("--limit", type=int, help="fill at most N images this run")
    p.add_argument("--edges", action="store_true",
                   help="write the edge fact (flat | wraps) on opaque seam-0 rows instead")


def cmd_geom(db, args):
    """Fill seam / tile_unit / bbox / fill on rows measured before the columns existed."""
    import time

    from . import geom

    t = time.time()
    if args.edges:
        for flat, wraps, bad, last in geom.edges(db, args.limit):
            print(f"  flat {flat:,}  wraps {wraps:,}  unreadable {bad:,}  at id {last:,}"
                  f"  {(flat + wraps + bad) / (time.time() - t):,.0f} rows/s", flush=True)
        return
    for done, bad, last in geom.backfill(db, args.limit):
        print(f"  filled {done:,}  unreadable {bad:,}  at id {last:,}"
              f"  {(done + bad) / (time.time() - t):,.0f} rows/s", flush=True)


def add_retire_captions(p):
    p.add_argument("--ids", required=True,
                   help="file of image ids, one per line - the images whose"
                        " pixels actually changed")
    p.add_argument("--apply", action="store_true", help="without this, count only")


def cmd_retire_captions(db, args):
    """Move captions written from pixels that no longer exist out of the way."""
    from . import ingest

    ids = [int(x) for x in Path(args.ids).read_text().split()]
    n = db.execute("SELECT count(*) FROM captions WHERE image_id = ANY(?)"
                   " AND model NOT LIKE 'gt-%' AND model <> 'dataset'",
                   (ids,)).fetchone()[0]
    print(f"{len(ids):,} images, {n:,} model-written captions"
          " (gt-* and dataset stay)")
    if not args.apply:
        return print("dry run; pass --apply to move them")
    moved = 0
    for done, moved in ingest.retire_captions(db, ids):
        if done % 50000 < 5000:
            print(f"  {done:,}/{len(ids):,} images, {moved:,} captions moved",
                  flush=True)
    print(f"moved {moved:,} captions to `captions_retired`\n"
          "  restore with: INSERT INTO captions SELECT * FROM captions_retired"
          " ON CONFLICT DO NOTHING;  then `pad sync-tags`")


def add_sync_tags(p):
    p.add_argument("--window", type=int, default=20000, help="ids per transaction")


def cmd_sync_tags(db, args):
    """Rebuild `image_tags` from the wd-tagger captions, a window of ids at a time."""
    import time

    from . import ingest
    from .db import commit_retry

    top = db.execute("SELECT max(id) FROM images").fetchone()[0] or 0
    db.commit()
    rows, t = 0, time.time()
    # by id window and not by caption: a tag whose caption was retired has no
    # caption row to find it by, and has to go as well
    for lo in range(0, top + 1, args.window):
        ids = range(lo, lo + args.window)
        rows += commit_retry(db, lambda ids=ids: ingest.sync_tags(db, ids)) or 0
        if (lo // args.window) % 50 == 0:
            print(f"  id {lo:,}/{top:,}, {rows:,} tags, {time.time() - t:.0f}s",
                  flush=True)
    print(f"{rows:,} tags in {time.time() - t:.0f}s")


def add_visreg(p):
    p.add_argument("action", choices=["build", "train", "embed"],
                   help="build: the palette cache (resumable, ~2.2h on 12 cores),"
                        " then the SigLIP2 targets and the held-out authors."
                        " train: a run, resumed if its last.pt exists."
                        " embed: a checkpoint's vectors to an npz for"
                        " probes/multitask.py --extra")
    p.add_argument("--name", default="main", help="the run's directory under visreg/runs")
    p.add_argument("--steps", type=int, help="train: the schedule's length")
    p.add_argument("--batch", type=int, default=256, help="per view; VISReg wants >= 256")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lam", type=float, default=0.6)
    p.add_argument("--map", type=float, default=1.0,
                   help="the map's starting weight; 0 is the plain-VISReg arm of the ablation")
    p.add_argument("--keep", type=float, default=0.75, help="locals' token keep rate")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--minutes", type=float, help="train: stop after this long (calibration)")
    p.add_argument("--ckpt-blocks", type=int, default=12,
                   help="blocks under activation checkpointing: 12 is 5.9 GiB and 209 img/s at batch 256; 9, 6 and 0 OOM in the locals' forward, a global-view block holding over a GiB")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--limit", type=int, help="build: the first N rows only")
    p.add_argument("--ckpt", help="embed: the checkpoint")
    p.add_argument("--every", type=int, default=1, help="embed: every Nth cached row")


def cmd_visreg(db, args):
    """Entry 78's domain embedder: the palette cache, VISReg training, vectors."""
    from . import viscache, visreg

    if args.action == "build":
        viscache.build(db, args.limit)
        cache = viscache.Cache()
        print(f"  {len(cache):,} cached; targets and held-out authors next", flush=True)
        viscache.targets(db, cache)
        print(f"  held out: {viscache.held_out(db, cache).sum():,} rows", flush=True)
    elif args.action == "train":
        assert args.steps, "--steps: the schedule is a length, set from the calibration's rate"
        visreg.train(db, args.name, args.steps, batch=args.batch, lr=args.lr, lam=args.lam,
                     map_w=args.map, keep=args.keep, workers=args.workers, ckpt=args.ckpt_blocks,
                     compile=not args.no_compile,
                     limit_s=args.minutes * 60 if args.minutes else None)
    else:
        visreg.embed(args.ckpt, f"emb_visreg-{args.name}.npz", args.every)


def add_gen_train(p):
    p.add_argument("recipe", help="a TOML file with a [train] table, e.g. pad/gen/recipes/duo6.toml")
    p.add_argument("--out", required=True, help="checkpoint directory; its last.pt is resumed")
    p.add_argument("--hours", type=float, required=True, help="cumulative train hours to stop at")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a recipe value, e.g. train.ema=0.99 (TOML syntax, repeatable)")


def cmd_gen_train(db, args):
    """Train the generator LoRA under a recipe (pad/gen/README.md)."""
    import json

    from .gen import config, train
    t = config.load(args.recipe, config.Train, args.set)
    print(json.dumps(config.as_dict(t), indent=1), flush=True)
    train.train(t, args.out, args.hours)


def add_gen_draw(p):
    p.add_argument("recipe", help="a TOML file with a [draw] table, e.g. pad/gen/recipes/deploy.toml")
    p.add_argument("--lora", required=True, help="a checkpoint: last.pt, best.pt or s{h}h.pt")
    p.add_argument("--prompts", required=True, help="prompts.json")
    p.add_argument("--out", required=True)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a recipe value, e.g. draw.sampler.cfg=2 (TOML syntax, repeatable)")


def add_gen_reward(p):
    p.add_argument("step", choices=["prompts", "feats", "fit"])
    p.add_argument("args", nargs="*", help="feats: reals | text | NAME DRAWDIR [ARM]; fit: FAKES [W_MIS]")


def cmd_gen_reward(db, args):
    """EAM's frozen-feature reward (pad.gen.reward), one resumable step at a time."""
    from .gen import reward
    if args.step == "prompts":
        reward.prompts()
    elif args.step == "feats":
        reward.feats(*args.args)
    else:
        reward.fit(args.args[0], *(float(a) for a in args.args[1:]))


def add_gen_eam(p):
    p.add_argument("recipe", help="a TOML file with an [eam] table, e.g. pad/gen/recipes/eam.toml")
    p.add_argument("--out", required=True, help="checkpoint directory; its last.pt is resumed")
    p.add_argument("--hours", type=float, required=True, help="cumulative train hours to stop at")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a recipe value, e.g. eam.lam=2 (TOML syntax, repeatable)")


def cmd_gen_eam(db, args):
    """Tilt the generator by EAM's frozen reward (pad/gen/eam_train.py, todo/186)."""
    import json

    from .gen import config, eam_train
    e = config.load(args.recipe, config.Eam, args.set)
    print(json.dumps(config.as_dict(e), indent=1), flush=True)
    eam_train.train(e, args.out, args.hours)


def cmd_gen_draw(db, args):
    """Draw a prompt file with a generator checkpoint under a recipe."""
    import json

    from .gen import config, draw
    d = config.load(args.recipe, config.Draw, args.set)
    print(json.dumps(config.as_dict(d), indent=1), flush=True)
    draw.generate(d, args.lora, args.prompts, args.out)


# subcommand -> (runner, flag declarer or None). The help text is the runner's
# own first docstring line, so a command cannot describe itself twice.
COMMANDS = {
    "migrate":  (cmd_migrate, None),
    "authors":  (cmd_authors, add_authors),
    "ingest":   (cmd_ingest, add_ingest),
    "filter":   (cmd_filter, add_filter),
    "reject":   (cmd_reject, add_reject),
    "restore":  (cmd_restore, add_restore),
    "refetch":  (cmd_refetch, add_refetch),
    "purge":    (cmd_purge, add_purge),
    "dupes":    (cmd_dupes, add_dupes),
    "variants": (cmd_variants, add_variants),
    "clean":    (cmd_clean, add_clean),
    "split":    (cmd_split, add_split),
    "embed":    (cmd_embed, add_embed),
    "caption":  (cmd_caption, add_caption),
    "attrs":    (cmd_attrs, add_attrs),
    "focus":    (cmd_focus, add_focus),
    "notpix":   (cmd_notpix, add_notpix),
    "reject-like": (cmd_rejectlike, add_rejectlike),
    "suspects": (cmd_suspects, add_suspects),
    "reask":    (cmd_reask, add_reask),
    "bg":       (cmd_bg, add_bg),
    "objects":  (cmd_objects, add_objects),
    "medium":   (cmd_medium, add_medium),
    "palette":  (cmd_palette, add_palette),
    "geom":     (cmd_geom, add_geom),
    "reject-gate": (cmd_reject_gate, add_reject_gate),
    "pref-deck": (cmd_pref_deck, None),
    "retire-captions": (cmd_retire_captions, add_retire_captions),
    "sync-tags": (cmd_sync_tags, add_sync_tags),
    "align":    (cmd_align, add_align),
    "neighbours": (cmd_neighbours, add_neighbours),
    "outliers": (cmd_outliers, add_outliers),
    "snow": (cmd_snow, add_snow),
    "bench":    (cmd_bench, add_bench),
    "probe":    (cmd_probe, add_probe),
    "verify":   (cmd_verify, add_verify),
    "finetune": (cmd_finetune, add_finetune),
    "visreg":   (cmd_visreg, add_visreg),
    "gen-train": (cmd_gen_train, add_gen_train),
    "gen-draw": (cmd_gen_draw, add_gen_draw),
    "gen-reward": (cmd_gen_reward, add_gen_reward),
    "gen-eam": (cmd_gen_eam, add_gen_eam),
    "search":   (cmd_search, add_search),
    "scrape":   (cmd_scrape, add_scrape),
    "run":      (cmd_run, add_run),
    "browse":   (cmd_browse, add_browse),
    "evals":    (cmd_evals, add_evals),
    "status":   (cmd_status, add_status),
    "stats":    (cmd_stats, None),
    "dashviews": (cmd_dashviews, None),
}


def parser():
    ap = argparse.ArgumentParser(prog="pad")
    # the connection string, not a file. PAD_PG is the default (pg.URL).
    ap.add_argument("--db", default=None, metavar="URL")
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
