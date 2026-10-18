"""The read-only views: the grid, search, a single image, rejects, duplicates.

Nothing here writes except through `rej_button`, which every view shares.
`browse.py` is the server and the module docstring.
"""
import io
import urllib.parse

from PIL import Image
import numpy as np

from . import db as dbmod
from . import palettes
from . import outliers as out
from .align import GATE

from .browse_util import (HIDDEN, MANUAL, META_FIRST, PAGE, SCOPES, SORTS, SORT_LABELS,
        clear_btn, complete_ids, corpus_ref, e, empty, hot_axes, pagerbar, q,
        rej_button, rst_button, scoped, scoped_list, scoring, sel, shell, srcs_list,
        swatches)


SEM = 2000


def palettes_list():
    """The published palette dropdown, off `pad/palettes.py`'s slugs.

    Thirteen hardcoded lists, so no query: the source dropdown is a materialized
    view because `images.source` has 35 values that grow, and these never do.
    """
    return [("", "any palette")] + [(k, k) for k in palettes.PALETTES]

# the checkboxes behind "More filters", each with the one line that says what
# it does: the bar used to hold six of them labelled "has facets" and "was
# cleaned", explained only in a hover a phone never shows.
MORE = {
    "done": ("Fully processed", "every pipeline stage has run on it"),
    "style": ("Described", "style, colour and object facets are filled in"),
    "clean": ("Repaired", "the pipeline rewrote the file - restored its pixel grid or cut JPEG noise"),
    "onebit": ("1-bit dithered", "only black and white, shaded with dither patterns"),
    "rejectlike": ("Looks like a reject", "close to images someone already rejected, closest first"),
    "ungrounded": ("Caption mismatch", "no caption describes the picture well, worst first"),
}


def search(args):
    """Rows plus the total, for the filter bar. LIKE, not FTS: a debug tool that
    scans 400k rows in a second doesn't need an index to maintain."""
    # retirement is a `state` now, not a move to `rejects`: without this the
    # grid served 5.08M retired rows beside 6.19M live ones.
    where, p = ["state = 'live'"], []
    if args.get("src"):
        where.append("source = ?"); p.append(args["src"][0])
    if args.get("style"):
        where.append("id IN (SELECT image_id FROM image_facts"
                     " WHERE attr = 'style')")
    if args.get("clean"):
        where.append("clean_path IS NOT NULL AND clean_path <> path")
    # the review queue for `pad reject-like`: only the images it scored, and
    # ordered by that score below, the way `ungrounded` orders its own queue.
    if args.get("rejectlike"):
        where.append("id IN (SELECT image_id FROM image_facts"
                     " WHERE attr = 'reject_like')")
    # tagged by probes/onebit.py: stats.dither scores every 1-bit image 0
    if args.get("onebit"):
        where.append("id IN (SELECT image_id FROM image_facts WHERE attr = 'onebit')")
    # tagged by pad/palette.py: the published palette >= 90% of the image's
    # colours sit inside (entry 58). `value` is the palette slug.
    if args.get("palette"):
        where.append("id IN (SELECT image_id FROM image_facts"
                     " WHERE attr = 'palette' AND value = ?)")
        p.append(args["palette"][0])
    if args.get("done"):
        ids = complete_ids()
        where.append(f"id IN ({','.join(map(str, ids)) or 'NULL'})")
    for key, (_, sql) in SCOPES.items():
        if args.get(key):
            where.append(sql)
            p.append(args[key][0])
    # the review path for the align stage: worst-grounded first, so the
    # captions that describe some other image are the first page rather than
    # something you have to go looking for. Ordered by the *best* score any
    # source managed - an image where even the best source is far from the
    # picture is one nothing described correctly.
    # ...and only the ones actually below the calibrated gate, so the queue is
    # finite: unfiltered it was every scored image in the corpus, ordered.
    # the sort select and the older `?ungrounded=1` are the same request; the
    # url is in cli.py's help and in docs/measured/README.md, so it keeps working.
    sort = (args.get("sort") or [""])[0]
    ungrounded = bool(args.get("ungrounded")) or sort == "grounded"
    if ungrounded:
        where.append("id IN (SELECT image_id FROM align WHERE cos IS NOT NULL)"
                     " AND id NOT IN (SELECT image_id FROM align"
                     f" WHERE cos >= {GATE})")
    term = (args.get("q") or [""])[0].strip()
    rank = None
    # by meaning unless asked for text: a typed noun is a question about the
    # picture, and the text match is what found "robot" in 153,571 captions.
    if term and (args.get("match") or [""])[0] != "text":
        # the substring match below finds "robot" in 153,571 captions that
        # mention one in passing; this ranks the image vectors against the
        # phrase (`embed.search`, pixel_nouns' text tower). The nearest SEM
        # only, then the other filters: past that the HNSW walk is the cost.
        # ponytail: a fixed top-k, so a narrow filter can empty it.
        from . import embed
        hits = [r[0] for r in embed.search(dbmod.connect(), term, SEM)]
        where.append(f"id IN ({','.join(map(str, hits)) or 'NULL'})")
        rank = f"array_position(ARRAY[{','.join(map(str, hits)) or 'NULL'}]::bigint[], id)"
    elif term:
        # the text fields of meta, never the whole blob: see SCOPES above. The
        # blob LIKE prefilter is gone with it - `meta` is jsonb, so `->>` is a
        # key lookup rather than a parse of the whole document, and the LIKE it
        # was standing in front of cost 21s over 1.2M rows only as a text scan.
        #
        # One `?` repeated rather than sqlite's `?N`: db._sql rewrites a bare
        # `?` and nothing else, so a numbered parameter arrives as `%s1`.
        a = "?"
        # One `id IN (union of branches)`, and every branch a standalone
        # SELECT, because that is the only shape the trigram indexes can serve.
        # Written as `EXISTS(...) OR path LIKE ? OR id IN (...)` it was a
        # Seq Scan of `images` evaluating `path ~~ '%term%'` per row - 4.17s of
        # a 4.52s query, with the four subplans costing 170ms between them and
        # `idx_path_trgm` never opened: an OR that mixes a column predicate
        # with id-lists gives the planner nothing to bitmap together. As a
        # union each branch is its own Bitmap Index Scan and the outer query is
        # an id lookup: **0.26s** for the identical 32,344 rows
        # (docs/measured/bookkeeping.md § 14ft).
        #
        # the facets moved to image_facts, so what was two column LIKEs is one
        # lookup over the values the pivot reads.
        where.append(f"id IN ("
                     f" SELECT image_id FROM image_facts"
                     f"  WHERE attr IN ('style', 'objects') AND value LIKE {a}"
                     # the state predicate is what lets `idx_path_trgm_live` serve it
                     f" UNION ALL SELECT id FROM images WHERE state = 'live' AND path LIKE {a}"
                     f" UNION ALL SELECT image_id FROM image_side"
                     f"  WHERE meta->>'title' LIKE {a}"
                     f"     OR meta->>'description' LIKE {a}"
                     f"     OR meta->>'caption_normalized' LIKE {a}"
                     f" UNION ALL SELECT image_id FROM captions WHERE text LIKE {a})")
        p += [f"%{term}%"] * 6
    w = " AND ".join(where)
    page = int((args.get("p") or ["0"])[0])
    n = q(f"SELECT count(*) FROM images WHERE {w}", p)[0][0]
    # relevance only while no other order was picked: the 2,000 nearest
    # sorted by colours is a question too.
    order = (rank if rank and not sort else
             "(SELECT max(cos) FROM align a WHERE a.image_id = images.id) ASC"
             if ungrounded else
             "(SELECT conf FROM image_facts p WHERE p.image_id = images.id"
             " AND p.attr = 'reject_like') DESC"
             if args.get("rejectlike") else SORTS.get(sort, SORTS[""]))
    rows = q(f"SELECT id, width, height, n_colors, source FROM images WHERE {w}"
             f" ORDER BY {order} LIMIT {PAGE} OFFSET {page * PAGE}", p)
    return rows, n, page, term


def index(args):
    rows, n, page, term = search(args)
    sort = (args.get("sort") or [""])[0]
    cells = "".join(
        f'<div class="cell"><a href="/i/{r["id"]}" target="_blank">'
        f'<img loading="lazy" src="/t/{r["id"]}"><div class="ov">'
        f'<div class="meta" title="{e(r["source"])}"><span>{r["width"]}x'
        f'{r["height"]} {r["n_colors"]}c</span></div></div></a>'
        f'{rej_button(r["id"])}</div>'
        for r in rows)
    more_pages = (page + 1) * PAGE < n

    sem = bool(term) and (args.get("match") or [""])[0] != "text"
    # every active filter is a chip that takes itself off; the hidden inputs
    # carry the SCOPES ones, which have no control in the bar to keep them
    def off(k):
        rest = urllib.parse.urlencode({a: v[0] for a, v in args.items()
                                       if a not in (k, "p")})
        return f"/images?{rest}"

    on = [(k, f"{lab}: {args[k][0]}") for k, (lab, _) in SCOPES.items() if args.get(k)]
    hidden = "".join(f'<input type="hidden" name="{k}" value="{e(args[k][0])}">'
                     for k, _ in on)
    if args.get("src"):
        on.append(("src", f"source: {args['src'][0]}"))
    if args.get("palette"):
        on.append(("palette", f"palette: {args['palette'][0]}"))
    on += [(k, lab) for k, (lab, _) in MORE.items() if args.get(k)]
    chips = "".join(f'<a class="chip" href="{off(k)}" title="remove this filter">'
                    f"{e(lab)} &times;</a>" for k, lab in on)
    more = "".join(f'<label class="opt"><input type="checkbox" name="{k}" value="1"'
                   f'{" checked" if args.get(k) else ""}><span><b>{e(lab)}</b>'
                   f'<small>{e(why)}</small></span></label>'
                   for k, (lab, why) in MORE.items())
    n_more = sum(bool(args.get(k)) for k in MORE)
    match = (args.get("match") or [""])[0]
    radio = "".join(f'<label><input type="radio" name="match" value="{v}"'
                    f'{" checked" if match == v else ""}>{lab}</label>'
                    for v, lab in (("", "the picture"), ("text", "caption &amp; title text")))
    sorts = [("", "best match" if sem else "newest first")] + SORT_LABELS[1:]
    what = "best matches" if sem else "images"
    bar = f"""<form class="filters search">
<div class="qrow"><input type="search" name="q" value="{e(term)}" autofocus
  placeholder="Describe what you want - a knight with a sword, a cat girl, a forest at night"
  aria-label="search"><button class="btn primary">Search</button></div>
<div class="seg match" role="radiogroup" aria-label="search in"><span class="sub">search</span>{radio}</div>
{sel("sort", sorts, sort, "order")}
{sel("src", srcs_list(), (args.get("src") or [""])[0], "source")}
{sel("palette", palettes_list(), (args.get("palette") or [""])[0], "palette")}
<details class="more"{" open" if n_more else ""}><summary>More filters{f" ({n_more})" if n_more else ""}</summary>
<div class="opts">{more}</div>
<p class="sub">Reviewing look-alikes one at a time is quicker as a deck:
<a href="/label?q=rejectlike">walk the look-alikes &rsaquo;</a></p></details>
{hidden}
<div class="status"><span><span class="count">{n:,}</span> <span class="sub">{what}</span></span>
{chips}{clear_btn("/images", args)}<span class="sp"></span>
{pagerbar("/images", args, page, more_pages)}</div></form>"""
    body = (f'<div class="grid">{cells}</div>' if cells else
            empty("Nothing matches. Remove a filter, or search the caption text instead."))
    return shell("pad browse", "/images", bar + body, args)


# group on the word before the colon: every unreadable file carries its own
# exception text, which would otherwise be one option each. `duplicate of <id>`
# names its keeper rather than a kind and has no colon at all, so it gets its
# own case - 30,617 of the 39,254 groups were one keeper each, and the filter
# they built was a 9.7 MB page.
REJECT_KIND = ("CASE WHEN reason LIKE 'duplicate of %' THEN 'duplicate'"
               " ELSE split_part(reason, ':', 1) END")


def reject_kinds():
    """The `rejected because` dropdown.

    5.2s of GROUP BY over 1.5M rejects with no index on the expression, and it
    was rendered per request beside a page that only needs 60 rows
    (probes/browse_cost.py). It is a read of `dash_states`, which is every
    (state, reason) pair already counted, so the cache goes with it (§ 7).
    """
    return q(f"SELECT {REJECT_KIND}, sum(n)::bigint FROM dash_states"
             " WHERE state <> 'live' GROUP BY 1 ORDER BY 2 DESC")


def rejects(args):
    """What the ingest filter threw away, so a bad rule is visible rather than
    silent. The files are still on disk, so they can still be looked at."""
    KIND = REJECT_KIND
    reason = (args.get("reason") or [""])[0]
    w, p = ((f"{KIND} = ?", [reason]) if reason else ("true", []))
    w = f"state <> 'live' AND {w}"
    page = int((args.get("p") or ["0"])[0])
    n = q(f"SELECT count(*) FROM images WHERE {w}", p)[0][0]
    # `idx_retired` is a partial index on retired_at over exactly these rows:
    # page 1 was 45.2s of sorting 1.5M rows with no index on `at` (§ 14dx).
    rows = q(f"SELECT * FROM images WHERE {w} ORDER BY retired_at DESC"
             f" LIMIT {PAGE} OFFSET {page * PAGE}", p)
    by = reject_kinds()
    kinds = [("", "every reason")] + [(r[0], f"{r[0]} ({r[1]:,})") for r in by]
    cells = "".join(
        f'<div class="cell"><a><img loading="lazy"'
        f' src="/r?path={urllib.parse.quote(r["path"])}"><div class="ov">'
        f'<div class="meta" title="{e(r["path"])}"><span>{e(r["reason"])[:40]}'
        f'</span></div></div></a>{rst_button(r["id"])}</div>' for r in rows)
    bar = f"""<form class="filters">
{sel("reason", kinds, reason, "rejected because")}
<button class="btn">apply</button>
<span class="sp"></span>
<span class="count">{n:,}</span> <span class="sub">rejected &mdash; nothing is
deleted, <code>pad restore</code> puts them back</span>
{pagerbar("/rejects", {"reason": [reason]}, page, (page + 1) * PAGE < n)}
</form>"""
    return shell("pad rejects", "/rejects",
                 bar + (f'<div class="grid">{cells}</div>' if cells else
                        empty("Nothing was rejected for that reason.")), args)


def detail(id_):
    r = q("SELECT i.*, s.palette, s.true_palette, s.meta, s.artist_text,"
          " f.style, f.medium, f.perspective, f.time_of_day, f.setting, f.mood,"
          " f.objects, f.characters, f.items, f.scenery"
          " FROM images i LEFT JOIN image_side s ON s.image_id = i.id"
          " LEFT JOIN image_facets f ON f.image_id = i.id WHERE i.id=?", (id_,))
    if not r:
        return "<h3>no such image</h3>"
    r = dict(r[0])
    caps = q("SELECT model, text FROM captions WHERE image_id=? ORDER BY model", (id_,))
    meta = r["meta"] or {}
    keys = [k for k in META_FIRST if meta.get(k)] + \
           sorted(k for k in meta if k not in META_FIRST and meta[k] not in (None, "", []))
    rows = [
        ("source", f'{e(r["source"])} &middot; {e(r["license"] or "license unknown")}'),
        ("file", f'{e(r["path"])}<br>{r["format"]} {r["bytes"]:,} B'),
        ("size", f'{r["width"]}x{r["height"]}'
                 + (f' &rarr; native {r["native_w"]}x{r["native_h"]}' if r["native_w"] else "")
                 + f' &middot; scale {r["pixel_scale"]}x'),
        ("colours", f'{r["n_colors"]:,}' + (f' &rarr; true {r["true_colors"]:,}'
                                            if r["true_colors"] else "")),
        ("palette", swatches(r["true_palette"] or r["palette"])),
        ("alpha", f'{"yes" if r["has_alpha"] else "no"} ({r["alpha_ratio"]:.0%} clear)'),
        # next to the raw meta.title/selftext below it, because the only way to
        # judge the focus pass is to read what it was given beside what it kept
        ("artist text", "<i>not distilled yet</i>" if r["artist_text"] is None else
                        (f'<pre>{e(r["artist_text"])}</pre>' if r["artist_text"] else
                         "<i>the post said nothing about the image</i>")),
        ("style", f'{scoped("st", r["style"])} &middot; {e(r["medium"] or "-")}'),
        ("perspective", e(r["perspective"] or "-")),
        ("scene", f'{e(r["time_of_day"] or "-")} &middot; {e(r["setting"] or "-")}'
                  f' &middot; {e(r["mood"] or "-")}'),
        ("objects", scoped_list("obj", r["objects"])),
    ] + [
        (k, scoped_list("obj", r[k])) for k in ("characters", "items", "scenery")
    ] + [
        ("lossy", "recompressed, repaired" if r["was_lossy"] else "-"),
        ("groups", ", ".join(str(g) for g, in q(
            "SELECT group_id FROM membership WHERE image_id=? ORDER BY group_id",
            (id_,))) or "-"),
        ("state", e(r["state"]) + (f' &mdash; {e(r["reason"])}'
                                   if r["reason"] else "")),
    ]
    # the grounding score sits on the caption it scores, not in a row of its
    # own: "florence2 0.054" next to "a red flower" is the whole finding, and
    # separating them makes the reader join two tables by eye.
    cos = {a["source"]: a["cos"] for a in q(
        "SELECT source, cos FROM align WHERE image_id=?", (id_,))}
    rows += [(f'{c["model"]}' + (f' <b>{cos[c["model"]]:+.3f}</b>'
                                 if cos.get(c["model"]) is not None else ""),
              f'<pre>{e(c["text"])}</pre>') for c in caps] or \
            [("captions", "<i>none yet</i>")]
    # what a family member is read with instead of a merge of its own
    # (variants.captions, entry 17) - shown so it can be read against the image
    from . import variants
    fam = variants.captions(dbmod.connect(), [id_]).get(id_)
    if fam is not None:
        rows.append(("family text", f"<pre>{e(fam)}</pre>"))
    # author and family are SCOPES keys, so they are the filter rather than a
    # string to copy into the search box - which is also the only way either
    # scope is reachable at all (test_browse_reachable.py). The author link is
    # the resolved key (`image_author`), beside the uploader string in
    # meta.author it was resolved from: the two differ on a repost or a merge.
    for au in q("SELECT author, kind, source FROM image_author WHERE image_id=?", (id_,)):
        rows.append(("author", f'{scoped("author", au["author"])} &middot;'
                               f' {e(au["kind"])}, from {e(au["source"])}'))
    for k in keys:
        v = meta[k]
        v = ", ".join(map(str, v)) if isinstance(v, list) else v
        v = (scoped("fam", v) if k == "family" else
             f'<a href="{e(v)}" target="_blank">{e(v)}</a>' if str(v).startswith("http")
             else f"<pre>{e(v)}</pre>")
        rows.append((f"meta.{k}", v))
    table = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows)
    table += outlier_panel(id_)
    # both images when cleaning changed the file: seeing them side by side is the
    # only way to tell a real repair from an invented palette. Both are labelled
    # and linked to the file itself, so the original is a click rather than a
    # `?clean=` the reader has to know about.
    imgs = (f'<div><a href="/f/{id_}" target="_blank"><img src="/f/{id_}"></a>'
            '<br><span class="sub">original file</span></div>')
    if r["clean_path"] and r["clean_path"] != r["path"]:
        imgs += (f'<div><a href="/f/{id_}?clean=1" target="_blank">'
                 f'<img src="/f/{id_}?clean=1"></a>'
                 '<br><span class="sub">cleaned &mdash; what every stage sees'
                 "</span></div>")
    body = (f'<div class="cols" id="big"><div class="shots">{imgs}</div>'
            f'<div class="scroll"><table class="facts">{table}'
            f'<tr><td>verdict</td><td>{rej_button(id_)} &mdash; moves this row to '
            f'<a href="/rejects?reason={MANUAL}">{MANUAL}</a>; the file stays on '
            "disk</td></tr></table></div></div>"
            "<h3>visually similar</h3>"
            '<button class="btn" id="simbtn">find nearest neighbours</button>'
            '<div class="strip" id="sim"></div>'
            "<script>simbtn.addEventListener('click', () => {"
            "simbtn.disabled = true;"
            "sim.innerHTML = '<i>searching 1.2M vectors\u2026</i>';"
            f"fetch('/similar/{id_}').then(r => r.text())"
            ".then(t => { sim.innerHTML = t; simbtn.disabled = false; })});</script>")
    return shell(f"image {id_}", "/images", body)


def outlier_panel(id_):
    """Why this image is (or is not) an outlier — the same z-scores the list sorts by."""
    ids, score, z, names, raw, med, index = scoring()
    i = index.get(id_)
    if i is None:
        # Almost every image is outside scoring()'s sample, and this panel wants
        # one row, not a ranking: score it on its own against the sample's
        # medians. The whole-corpus matrix this used to read was 66.2s on the
        # first detail page of every process (docs/measured/bookkeeping.md § 14dz).
        ref, _, _ = corpus_ref()
        ids, score, z, names, raw = out.scores(
            dbmod.connect(), f"i.id = {int(id_)}", ref)
        if not len(ids):
            return '<tr><td>outliers</td><td><i>not measured yet</i></td></tr>'
        i = 0
    hot = hot_axes(z[i], names)
    body = "".join(
        f'<tr><td class="{"z" if abs(v) >= out.STRONG else "zlo"}">{e(n)} {v:+.1f}&sigma;</td>'
        f"<td>{raw[i][names.index(n)]:.4g} vs median {med[names.index(n)]:.4g} &mdash; "
        f"{e(out.AXES[n][2])}.<br><i>unusually {'high' if v > 0 else 'low'}: "
        f"{e(out.AXES[n][4 if v > 0 else 3])}</i></td></tr>" for n, v in hot)
    return (f'<tr><td>outlier score</td><td><span class="z">{score[i]:.1f}</span> '
            f'&nbsp;<a href="/outliers">all outliers</a></td></tr>'
            + (body or '<tr><td>axes</td><td>nothing beyond '
                       f'{out.MILD}&sigma; &mdash; an ordinary image</td></tr>'))

# everything at or above VETO is gone and the borderline is simply the top.
COSINE = ("clip", "text")
# `score` is the proposer's own number and only a proposing pass writes one
# (`dupes.EDGE`); the bookkeeping origins - `veto`, `arrival`, `dedupe`,
# `apply` - are written by `propose()` and the retirement paths with a `cos`
# and nothing else. Formatting that NULL was a 500 on every one of those tabs,
# and offering a "hash score" box that filters on it hid every row behind a
# predicate no row in the origin can satisfy.
SCORED = ("sha256", "phash", "dhash") + COSINE
# What the judged-pair filter offers. "to review" is the default because this
# is a queue: a pair already ruled on tells you nothing new until the ruling
# changes.
JUDGED_FILTER = [("todo", "not judged yet"), ("done", "already judged"),
                 ("all", "everything")]


def dupe_buttons(a, b, kind):
    """A link to judge this pair properly, and what is recorded if anything.

    Four relations, not two, and they are asked in /pairs where both images are
    big enough to compare - `duplicate or not` on a 96px thumbnail is how a
    recolour gets called a duplicate.
    """
    return (f'<span class="sub">{e(kind)}</span>' if kind else
            '<a class="btn" href="/pairs">judge in /pairs</a>')


def dupes_view(args):
    """The most similar pairs still in the store, worst-first for the threshold.

    Nothing above `dupes.VETO` survives a `--apply` pass, so the top of this
    list *is* the borderline the cut-off drew: the strongest pairs the current
    threshold declined to retire. Ruling on them is what says whether it is in
    the right place, and the panel above turns those rulings into the precision
    of each candidate cut-off.

    `?cos=` still sets a floor and `?cut=` still tightens the hash distance;
    neither recomputes anything, since the table holds every pair with its
    score. `sheets=no` drops pairs where either side is a sprite sheet: a
    sheet's phash describes its grid, not its art, so two unrelated sheets land
    within a few bits of each other however tight the threshold is - that class
    of false positive does not respond to `cut` and has to be looked at apart
    from the ones that do.
    """
    from . import dupes as dupmod

    by = q("SELECT origin, count(*) FROM dupe_edges GROUP BY 1 ORDER BY 2 DESC")
    if not by:
        return shell("pad dupes", "/dupes", '<p class="hint">nothing recorded yet '
                     "&mdash; run <code>python -m pad dupes</code>.</p>")
    method = (args.get("method") or [by[0][0]])[0]
    page = int((args.get("p") or ["0"])[0])
    cut = (args.get("cut") or [""])[0]
    sheets = (args.get("sheets") or [""])[0]
    cos = (args.get("cos") or [""])[0]
    seen = (args.get("judged") or ["todo"])[0]
    # -2 is "one side had no embedding", NULL is "not scored yet": neither is a
    # similarity, and both would sort to the same end of a ranking that is
    # entirely about similarity.
    w, p = ["origin=?", "cos IS NOT NULL", "cos > -2"], [method]
    if cos:
        w.append("cos >= ?")
        p.append(float(cos))
    if cut and method in SCORED:
        w.append("score >= ?" if method in COSINE else "score <= ?")
        p.append(float(cut))
    if sheets == "no":
        # nonzero and non-null: 0 is "examined, not a sheet", -1 "suspected",
        # n "cut into n cells" - only the first is safe to keep here
        w.append("NOT EXISTS (SELECT 1 FROM images i"
                 " WHERE i.id IN (d.a_id, d.b_id) AND coalesce(i.sheet, 0) <> 0)")
    if seen != "all":
        # by id on both sides now: a verdict outlives a retirement, which is
        # what `path` was the workaround for (redesign § 1).
        w.append(("NOT " if seen == "todo" else "")
                 + "EXISTS (SELECT 1 FROM pair_verdicts v"
                   "  WHERE (v.a_id = d.a_id AND v.b_id = d.b_id)"
                   "     OR (v.a_id = d.b_id AND v.b_id = d.a_id))")
    where = " AND ".join(w)
    # PAGE+1 rows instead of a count(*): the filtered count is the only thing on
    # this page that has to touch all 20M rows of the method, and it buys
    # nothing a "next" link does not.
    n = dict(by).get(method, 0)
    # the ORDER BY/LIMIT is its own subquery so that idx_dupe_rank drives it and
    # the sheet labels are 120 lookups. Joined flat, the planner led with `images`
    # and the first page went from 0.5s to 2.9s.
    rows = q(f"SELECT d.a_id, d.b_id, d.score, d.cos, coalesce(ia.sheet, 0),"
             f" coalesce(ib.sheet, 0)"
             f" FROM (SELECT a_id, b_id, score, cos FROM dupe_edges d WHERE {where}"
             f"  ORDER BY cos DESC, a_id LIMIT {PAGE + 1} OFFSET {page * PAGE}) d"
             f" JOIN images ia ON ia.id = d.a_id JOIN images ib ON ib.id = d.b_id"
             f" ORDER BY d.cos DESC, d.a_id", p)
    more, rows = len(rows) > PAGE, rows[:PAGE]
    verdicts = dupmod.judged(dbmod.connect(), [(r[0], r[1]) for r in rows])
    unit = (lambda s: f"{s:.4f}") if method in COSINE else (lambda s: f"{s:.0f} bits")
    fmt = lambda s: unit(s) if s is not None else e(method)  # noqa: E731
    cells = "".join(
        f'<div class="cell pair"><div class="two">'
        f'<a href="/i/{a}" target="_blank"><img loading="lazy" src="/t/{a}"></a>'
        f'<a href="/i/{b}" target="_blank"><img loading="lazy" src="/t/{b}"></a>'
        # six places, because everything that survived `--apply` sits within
        # 1e-5 of the veto: at four they all print 0.9900 and the ranking looks
        # like an arbitrary order over one value.
        f'</div><div class="meta"><span class="z">cos {c:.6f}</span>'
        f'<span>{fmt(score)} &middot; #{a} vs #{b}'
        f'{" &middot; sheet" if (sa or sb) else ""}</span></div>'
        f'<div class="verdict">'
        f"{dupe_buttons(a, b, verdicts.get(tuple(sorted((a, b)))))}"
        f"{rej_button(b)}</div></div>"
        for a, b, score, c, sa, sb in rows
        if a not in HIDDEN and b not in HIDDEN)

    scorebox = (f"""<label class="f"><span>{"min" if method in COSINE else "max"} hash score</span>
  <input type="number" name="cut" step="1" style="width:7rem" value="{e(cut)}"
         placeholder="none"></label>""" if method in SCORED else "")
    keep = {"method": [method], "judged": [seen],
            **({"cut": [cut]} if cut and method in SCORED else {}),
            **({"cos": [cos]} if cos else {}), **({"sheets": [sheets]} if sheets else {})}
    bar = f"""<form class="filters">
{sel("method", [(r[0], f"{r[0]} ({r[1]:,})") for r in by], method, "matched by")}
{sel("judged", JUDGED_FILTER, seen, "show pairs")}
<label class="f"><span>min cosine</span>
  <input type="number" name="cos" step="0.001" min="0" max="1" style="width:7rem"
         value="{e(cos)}" placeholder="none"></label>
{scorebox}
<label title="a sheet's phash describes its grid, not its art, so two unrelated sheets land a few bits apart however tight the threshold is"><input type="checkbox" name="sheets" value="no" {"checked" if sheets == "no" else ""}> hide sheet pairs</label>
<button class="btn">apply</button>
{clear_btn("/dupes", args)}
<span class="sp"></span>
<span class="count">{n:,}</span> <span class="sub">{e(method)} pairs recorded</span>
{pagerbar("/dupes", keep, page, more)}</form>"""
    body = (bar + '<div class="cards"><div class="card wide" id="cal">'
            '<h4>where the cut-off belongs</h4>'
            '<p class="note">reading the verdicts&hellip;</p></div></div>'
            f'<p class="hint">The strongest pairs the threshold left behind, '
            f"most similar first. Everything at or above <b>{dupmod.VETO}</b> was "
            "retired by <code>pad dupes --apply</code>, which deletes its rows, so "
            "this is the borderline itself rather than a page you have to reach. "
            "Say <b>duplicate</b> or <b>different</b> on a pair and the panel above "
            "recalculates what each candidate cut-off would have been worth. "
            "Rejecting moves the right-hand image to <code>rejects</code>; a "
            "verdict moves nothing.</p>"
            + (f'<div class="grid pairs">{cells}</div>' if cells else empty(
                "No pair here is still unjudged. Switch <b>show pairs</b> to "
                "<i>everything</i> to go back over them.")))
    return shell("pad dupes", "/dupes", body
                 + '<script src="/static/dupe.js"></script>', args)




def dupe_calibration():
    """The calibration panel's numbers, and one sentence of what they mean.

    Fetched after the page paints rather than rendered into it: the count of
    what a cut-off would retire is an index range over millions of rows, and
    the pairs are the thing you came to look at.
    """
    from . import dupes as dupmod

    db = dbmod.connect()
    cal = list(dupmod.calibration(db))
    rows = [{"cut": c, "n": n, "k": k, "prec": pr, "missed": miss,
             "veto": abs(c - dupmod.VETO) < 1e-9}
            for c, n, k, pr, miss in cal]
    judged = max((r["n"] for r in rows), default=0)
    pick = dupmod.suggest(cal)
    if not judged:
        note = ""
    elif pick is None:
        note = ("Not enough judged pairs yet to move anything: a precision over "
                "a handful of pairs is noise. Keep going.")
    else:
        n = db.execute("SELECT count(*) FROM dupe_edges WHERE cos >= ?", (pick,)
                       ).fetchone()[0]
        note = (f"The lowest cut-off still holding 0.95 precision is "
                f"<b>{pick:.3f}</b>, against <b>{dupmod.cut(db)}</b> in force. "
                f"{n:,} pairs sit at or above it. Lower is better as long as the "
                "precision holds - every step up costs real duplicates, which is "
                "the last column. The cut that holds suspects back is set on "
                "<a href=\"/pairs?draw=groups\">/pairs groups</a>, and nothing "
                "there or here retires anything.")
    return {"rows": rows, "judged": judged, "note": note}


def groups_view(args):
    """Sprite sheets, as sheets: the cut cells next to each other, which is the
    only way to see that a cut was wrong."""
    page = int((args.get("p") or ["0"])[0])
    kind = (args.get("kind") or [""])[0]
    w, p = ("g.kind = ?", [kind]) if kind else ("TRUE", [])
    n = q(f"SELECT count(*) FROM groups g WHERE {w}", p)[0][0]
    # `groups.size` was a stored count and is `membership`'s own count now:
    # one place says how big a group is, and it cannot go stale.
    gs = q(f"SELECT g.id, g.kind, (SELECT count(*) FROM membership m"
           f"   WHERE m.group_id = g.id) AS size"
           f" FROM groups g WHERE {w} ORDER BY g.id DESC"
           f" LIMIT 12 OFFSET {page * 12}", p)
    kinds = q("SELECT kind, count(*) FROM groups GROUP BY 1 ORDER BY 2 DESC")
    blocks = []
    for g in gs:
        cells = q("SELECT image_id FROM membership WHERE group_id = ?"
                  " ORDER BY image_id LIMIT 24", (g["id"],))
        strip = "".join(f'<a href="/i/{c[0]}" target="_blank">'
                        f'<img loading="lazy" src="/t/{c[0]}"></a>' for c in cells)
        blocks.append(f'<div class="card wide"><h4>{e(g["kind"])} #{g["id"]} &middot; '
                      f'{g["size"]} cells</h4><div class="strip">{strip}</div></div>')
    kinds = [("", "every kind")] + [(r[0], f"{r[0]} ({r[1]:,})") for r in kinds]
    bar = f"""<form class="filters">
{sel("kind", kinds, kind, "cut by")}
<button class="btn">apply</button>
<span class="sp"></span>
<span class="count">{n:,}</span> <span class="sub">sheets</span>
{pagerbar("/groups", {"kind": [kind]}, page, (page + 1) * 12 < n)}</form>"""
    return shell("pad groups", "/groups",
                 bar + (f'<div class="cards">{"".join(blocks)}</div>' if blocks else
                        empty("No sheet of that kind has been cut.")), args)


def avg_png(n=400, size=128):
    """The mean of n random sprites — the corpus's centre of mass, literally.

    Composited over nothing: transparent pixels are excluded per-pixel so a
    sprite on an empty canvas does not just darken the average.
    """
    rows = q("SELECT coalesce(clean_path, path) FROM images"
             f" WHERE id IN (SELECT id FROM images ORDER BY random() LIMIT {n})")
    acc = np.zeros((size, size, 3), np.float64)
    wt = np.zeros((size, size, 1), np.float64)
    for (path,) in rows:
        try:
            with Image.open(path) as im:
                a = np.asarray(im.convert("RGBA").resize((size, size), Image.NEAREST),
                               np.float64)
        except Exception:
            continue
        alpha = a[..., 3:] / 255.0
        acc += a[..., :3] * alpha
        wt += alpha
    out_im = Image.fromarray((acc / np.maximum(wt, 1e-6)).astype(np.uint8))
    buf = io.BytesIO()
    out_im.save(buf, "PNG")
    return buf.getvalue()


def similar(id_, k=13):
    """Nearest neighbours in SigLIP2 space, over the HNSW index.

    It was a brute-force vec0 scan - ~14s idle and **280s with both pipeline
    lanes at full tilt** (2026-09-09) - which is why it is still a separate
    fetch the detail page makes on demand. The index answers it approximately:
    recall@16 0.9912 at 16.7ms p50 with `hnsw.ef_search = 400`, which db.py
    sets on every connection (probes/hnsw_recall.py).

    `state = 'live'` is what keeps a retired image out, now that a retirement
    keeps its row and its vector instead of moving both to `emb_retired`.
    """
    rows = q("SELECT e.image_id, e.v <=> (SELECT v FROM emb_image WHERE image_id = ?)"
             " AS distance FROM emb_image e JOIN images i ON i.id = e.image_id"
             " WHERE i.state = 'live'"
             " ORDER BY e.v <=> (SELECT v FROM emb_image WHERE image_id = ?)"
             " LIMIT ?", (id_, id_, k))
    return "".join(
        f'<a href="/i/{r[0]}" target="_blank" title="cosine distance {r[1]:.3f}">'
        f'<img loading="lazy" src="/t/{r[0]}"></a>' for r in rows if r[0] != id_) \
        or "<i>not embedded yet</i>"
