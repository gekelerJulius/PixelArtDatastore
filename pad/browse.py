"""The review UI: look at what is actually in the library.

`pad browse`, then open localhost:8800. An overview dashboard (what is in the
store, what the pipeline has done to it, what it looks like statistically), the
corpus grid, the labels the models produced, the sprite sheets, the recorded
duplicates, the outlier ranking, and what the ingest filter threw away — plus a per-image detail page
that explains its outlier score axis by axis.

`/label` is the one view that writes rather than reads: one image and one
question - a single caption, a single tag, or the class chips - answered yes or
no and gone. An image comes back later carrying a different question, so the
ruler entry 14 is about (`verdicts`) fills in a keystroke at a time instead of
twelve decisions a card. The one card that asks for typing is the last one an
image can reach: every proposal about it rejected, so what it *is* has to be
written (`captions.model='gt-human'`).

**Nothing is reachable only by knowing a url.** Every query parameter a view
branches on has a control in that view's filter bar, or a link somewhere that
arrives with it set - `?st=` and `?fam=` were live filters for months that
nothing in the app could produce, and a debug tool whose features live in
someone's shell history is a tool with no features.
`tests/test_browse_reachable.py` walks the source and fails on the next one;
adding a parameter means adding its `sel()`, its `check()`, or its link.

stdlib http.server on purpose: this is a debug tool for one person on one
machine, and a web framework would be a dependency and a deploy story for a
page that is two SQL queries and an <img> grid.

The one thing it does not draw itself is charts: Chart.js comes from a CDN
<script> tag, because a plotting library is exactly the kind of thing not to
reimplement and a server-side one (matplotlib) would mean rendering, caching
and serving PNGs of things that want a tooltip. Offline, every panel still
renders its numbers and only the canvases stay blank.
"""
import collections
import contextlib
import html
import io
import itertools
import json
import math
import os
import time
import urllib.parse
from pathlib import Path
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

from . import db as dbmod
from . import facets
from . import ingest
from . import outliers as out
from . import variants
from .align import GATE
from .dupes import VETO
from .groups import MIN_STRONG_CELLS as CUT_WEAK

PAGE = 60
# The gallery justifies its rows to --row (app.css), so what is served has to
# cover what a row can stretch a cell to - at 96 the sprites were being blown
# up past their own pixels by the layout itself.
THUMB = 384         # gallery ceiling: a 1600px sheet is served at 384
THUMB_MIN = 160     # gallery floor: a 24px sprite is served at 168 (7x)
MANUAL = "manual_review"   # the reason a human click writes to `rejects`

# ids rejected in this process. The score matrix is a 4-second corpus-wide
# computation, so a click drops the image from the views instead of paying to
# rebuild it; `?refresh=1` (or a restart) picks up the real state.
HIDDEN = set()

# meta comes from whatever dataset supplied it, so it has no fixed shape - these
# are just the keys worth showing first when they happen to exist.
META_FIRST = ["title", "description", "caption_normalized", "tags", "category",
              "author", "score", "flair", "page", "sub", "created"]

# Pico supplies the typography, forms, buttons and the light/dark machinery;
# app.css is our layer on top of it (the sprite grid, the cards, the labelling
# deck). Served from here rather than a CDN: Chart.js already degrades to blank
# canvases offline, and a layout that does the same would make the tool
# unusable rather than plainer.
STATIC = ("pico.min.css", "app.css")


def static(name):
    """One of the two stylesheets, by exact name.

    A membership test, not a path join: this process already serves files the
    database names, and a second file server whose argument comes from the url
    is how the first one becomes a directory traversal.
    """
    if name not in STATIC:
        return None
    return (Path(__file__).parent / "static" / name).read_bytes()


def pagerbar(path, args, page, more):
    """prev / next as controls that are always there, greyed at the ends.

    A bare "next" link that disappears at the last page is indistinguishable
    from a page that forgot to render one.
    """
    def one(d, label):
        u = {**{a: v[0] for a, v in args.items()}, "p": page + d}
        dead = page + d < 0 or (d > 0 and not more)
        return (f'<a class="btn" aria-disabled="true">{label}</a>' if dead else
                f'<a class="btn" href="{path}?{urllib.parse.urlencode(u)}">{label}</a>')
    return (f'<span class="pager">{one(-1, "&lsaquo; prev")}'
            f'<span class="sub">page {page + 1}</span>{one(1, "next &rsaquo;")}</span>')


# Every view, in the order they are worked. `/label` carries its own queue
# switch rather than a second tab, so this list is the whole app.
VIEWS = (("/", "overview"), ("/images", "images"), ("/label", "label"),
         ("/pairs", "pairs"), ("/labels", "labels"), ("/groups", "sheets"),
         ("/cuts", "cuts"), ("/dupes", "dupes"), ("/outliers", "outliers"),
         ("/rejects", "rejects"))


def nav(here="", args=None):
    """The top bar: every view, the cache control and the theme switch.

    One definition, so the views cannot drift - and nothing in this app is
    reachable only by knowing a url to type. The tabs scroll sideways on a
    phone instead of collapsing into a menu: nine destinations behind a
    hamburger is the same hiding this bar exists to undo.
    """
    tabs = "".join(f'<a href="{u}" class="{"on" if u == here else ""}"'
                   f'{" aria-current=\"page\"" if u == here else ""}>{e(n)}</a>'
                   for u, n in VIEWS)
    return (f'<header class="topbar"><a class="brand" href="/">pad</a>'
            f'<nav class="tabs">{tabs}</nav>'
            f'<span class="tools">{refresh_btn(here, args)}'
            '<button class="icon" id="theme" title="switch light / dark">'
            '&#9680;</button></span></header>')


def refresh_btn(here, args):
    """`?refresh=1` as a button that says how stale the caches are.

    The dashboards are corpus-wide aggregates cached for the life of the
    process (see scoring()), so a page showing yesterday's numbers looks
    exactly like a page showing today's - the age is the only tell.
    """
    u = {a: v[0] for a, v in (args or {}).items() if a != "refresh"}
    age = time.time() - CACHED_AT
    ago = f"{age / 3600:.0f}h ago" if age > 5400 else (
        f"{age / 60:.0f} min ago" if age > 90 else f"{age:.0f}s ago")
    return (f'<a class="icon" href="{(here or "/").split("?")[0]}?'
            f'{urllib.parse.urlencode({**u, "refresh": 1})}"'
            f' title="recompute the cached aggregates">&#8635;'
            f' <span class="sub">{ago}</span></a>')


def shell(title, here, body, args=None, cls=""):
    """One page: head, top bar, content, and the global script.

    Not called `page`: every view already has a local `page` for its offset.
    """
    return (f'{head(title)}{nav(here, args)}<main class="{cls}">{body}</main>'
            f'<div id="toast"></div>{SCRIPT}')


# One delegated listener for the whole app: the reject buttons (the grid is 60
# cells deep, so per-button handlers are 60 closures for one behaviour) and the
# theme switch. Wrapped, because /label defines its own `toast` and `$`.
SCRIPT = """<script>
(function () {
  const toast = m => { const t = document.getElementById('toast');
    t.textContent = m; t.classList.add('on');
    clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove('on'), 2200); };

  const on = document.querySelector('.tabs a.on');
  if (on) on.scrollIntoView({inline: 'center', block: 'nearest'});

  const theme = document.getElementById('theme');
  if (theme) theme.addEventListener('click', () => {
    const d = document.documentElement;
    const now = d.dataset.theme ||
      (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark');
    d.dataset.theme = now === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem('pad-theme', d.dataset.theme); } catch (e) {}
  });

  document.addEventListener('click', e => {
    const b = e.target.closest('.rej');
    if (!b) return;
    e.preventDefault();
    b.disabled = true;
    fetch('/reject?id=' + b.dataset.id, {method: 'POST'}).then(r => {
      const cell = b.closest('.cell');
      if (!r.ok) { b.disabled = false; b.textContent = 'failed'; return; }
      r.text().then(n => toast('#' + b.dataset.id + ' moved to rejects'
        + (n > 1 ? ' with ' + (n - 1) + ' byte-identical cop' + (n > 2 ? 'ies' : 'y') : '')
        + ' \u2014 `pad restore` reverses it'));
      if (cell) cell.remove(); else b.textContent = 'rejected \u2713';
    });
  });
})();
</script>"""


def rej_button(id_):
    return f'<button class="rej" data-id="{int(id_)}">reject</button>'


def ar(w, h):
    """A cell's aspect ratio, which is what justifies the gallery's rows
    (app.css `--ar`). Clamped, because one 4000x8 strip on the page would
    otherwise take a whole row to itself and shrink everything else.
    """
    return f' style="--ar:{min(max(w / h, .3), 3.5):.3f}"' if w and h else ""


@lru_cache(maxsize=8192)
def imgsize(path):
    """`rejects` stores no dimensions and the rows are justified by ratio.
    PIL stops at the header, so 60 of these per page is a few milliseconds."""
    try:
        with Image.open(path) as im:
            return im.size
    except Exception:
        return (0, 0)


# Every write this server does, on a connection that cannot outlive the
# request. In WAL an open write transaction *is* the writer lock, and a handler
# that raised between its first UPDATE and its commit left one held on a
# connection the traceback still referenced - which no longer belongs to
# anything, and which the garbage collector frees whenever it feels like it.
# One failed /label/save at 15:40 on 2026-09-03 stopped every write in the
# store for three hours: the caption pass died twice, `pad variants` died, and
# the viewer showed nothing wrong, because the client did not read the 500
# either. `closing` makes the rollback happen when the handler returns.
def writer():
    return contextlib.closing(dbmod.connect())


def reject_image(id_):
    """Human verdict: move this image, its byte copies and its recolours to
    `rejects` with the manual reason. Returns how many rows went."""
    with writer() as db:
        row = db.execute("SELECT * FROM images WHERE id=?", (id_,)).fetchone()
        if not row:
            return 0
        ids = ingest.retire_family(db, row, MANUAL)
    HIDDEN.update(ids)
    return len(ids)


def q(sql, args=()):
    # a fresh connection per query: WAL means this is how a reader sees the
    # pipeline's and scraper's commits, and it costs a millisecond.
    return dbmod.connect().execute(sql, args).fetchall()


# `floor` is why the galleries are readable: half this corpus is 24px, and at
# native size in a 132px cell that is a speck. Upscaled by an *integer* factor
# only - 24 -> 96 is the artwork, 24 -> 132 is mush - and the browser is then
# only ever scaling down, so every grid keeps the file's own aspect ratio.
@lru_cache(maxsize=4096)
def thumb(path, size, floor=0):
    try:
        with Image.open(path) as im:
            im = im.convert("RGBA")
            if floor and 0 < max(im.size) < floor:
                f = -(-floor // max(im.size))
                im = im.resize((im.width * f, im.height * f), Image.NEAREST)
            im.thumbnail((size, size), Image.NEAREST)   # pixel art: never smooth
            buf = io.BytesIO()
            im.save(buf, "PNG")
            return buf.getvalue()
    except Exception:
        return None


def e(x):
    return html.escape(str(x if x is not None else ""))


def swatches(js):
    out = []
    for c in json.loads(js or "[]"):
        out.append(f'<span class="sw" style="background:{e(c[:7])}" title="{e(c)}"></span>')
    return "".join(out) or "-"


@lru_cache(maxsize=1)
def scoring():
    """Whole-corpus z-scores, computed once per process.

    393k rows x 20 axes is 60 MB of float and about a second of numpy, but it
    is a corpus-wide statistic: it cannot be paged, and recomputing it per
    request would make the view unusable. `?refresh=1` drops the cache after
    the pipeline has measured more images.
    """
    ids, score, z, names, raw = out.scores(dbmod.connect())
    # per column, not one nanmedian call: an axis nothing has been measured on
    # yet (emb_iso before the first --iso run) is all-NaN and warns otherwise.
    med = np.array([np.nanmedian(c) if len(ids) and not np.isnan(c).all() else np.nan
                    for c in raw.T])
    return ids, score, z, names, raw, med, {int(v): i for i, v in enumerate(ids)}


def hot_axes(z_row, names, limit=99):
    """The axes this image is actually an outlier on, worst first."""
    return [(names[j], z_row[j]) for j in np.argsort(-abs(z_row))[:limit]
            if abs(z_row[j]) >= out.MILD]


def outlier_view(args):
    ids, score, z, names, raw, med, _ = scoring()
    if not len(ids):
        return shell("pad outliers", "/outliers",
                     '<p class="hint">no stats yet &mdash; run '
                     "<code>python -m pad outliers</code> (or the pipeline).</p>")
    axis = (args.get("axis") or [""])[0]
    rank = abs(z[:, names.index(axis)]) if axis in names else score
    keep = np.ones(len(ids), bool)
    if args.get("src"):
        # filter in numpy, not SQL: the scores are one corpus-wide computation
        # and must stay cached across whatever the filter bar is doing.
        srcs = {r[0] for r in q("SELECT id FROM images WHERE source=?", (args["src"][0],))}
        keep = np.fromiter((int(i) in srcs for i in ids), bool, len(ids))
    keep &= rank >= out.MILD if axis in names else rank > 0
    if HIDDEN:
        keep &= ~np.isin(ids, list(HIDDEN))
    order = np.argsort(-np.where(keep, rank, -1))[:int(keep.sum())]
    page = int((args.get("p") or ["0"])[0])
    chunk = order[page * PAGE:(page + 1) * PAGE]

    dims = {r[0]: (r[1], r[2]) for r in (q(
        "SELECT id, width, height FROM images WHERE id IN"
        f" ({','.join('?' * len(chunk))})", [int(ids[i]) for i in chunk])
        if len(chunk) else [])}
    cells = []
    for i in chunk:
        top = hot_axes(z[i], names, 3)
        tip = "; ".join(f"{n} z={v:+.1f}" for n, v in top)
        cells.append(
            f'<div class="cell"{ar(*dims.get(int(ids[i]), (0, 0)))}>'
            f'<a href="/i/{ids[i]}" target="_blank">'
            f'<img loading="lazy" src="/t/{ids[i]}"></a><div class="ov">'
            f'<div class="meta"><span class="z">{rank[i]:.1f}</span>'
            f'{rej_button(ids[i])}</div>'
            f'<div class="meta" title="{e(tip)}"><span>'
            f'{e(", ".join(n for n, _ in top)) or "-"}</span></div></div></div>')

    more = (page + 1) * PAGE < keep.sum()
    legend = "".join(
        f"<tr><td>{e(n)}</td><td>{e(out.AXES[n][2])}</td>"
        f"<td>{e(out.AXES[n][3])}</td><td>{e(out.AXES[n][4])}</td>"
        f"<td>{med[names.index(n)]:.4g}</td></tr>" for n in names)
    bar = f"""<form class="filters">
{sel("axis", [("", "combined score")] + [(n, n) for n in names], axis, "rank by")}
{sel("src", srcs_list(), (args.get("src") or [""])[0], "source")}
<button class="btn">apply</button>
{clear_btn("/outliers", args)}
<span class="sp"></span>
<span class="count">{int(keep.sum()):,}</span>
<span class="sub">images with |z| &ge; {out.MILD}</span>
{pagerbar("/outliers", args, page, more)}</form>"""
    body = f"""{bar}
<p class="hint">Every axis is scored as a robust z: how many median-absolute-deviations
this image sits from the corpus median. The combined score adds up only the part of each
|z| past {out.MILD}, in quadrature &mdash; so both "extreme on one axis" and "odd on many"
rise to the top. The number under each thumbnail is that score
{"(or |z| on " + e(axis) + ")" if axis in names else ""}; the labels are the axes driving
it.</p>
{'<div class="grid">' + "".join(cells) + "</div>" if cells else
  empty("Nothing in this source is an outlier on that axis.")}
<h3>axes</h3><div class="scroll"><table class="tbl"><tr><th>axis</th><th>measures</th>
<th>unusually low means</th><th>unusually high means</th>
<th>corpus median</th></tr>{legend}</table></div>"""
    return shell("pad outliers", "/outliers", body, args)


# Exact, field-scoped filters. Free text over the meta blob conflates facets
# that mean different things: "robot" matched an author called pixelrobot and
# a URL containing it, so a tag cloud that linked into the free-text search
# showed images with nothing robotic in them. Provenance (who made it) and
# content (what is in it) never share a filter here. The content ones go
# through db's `image_tags` view, which is the same surface downstream users
# get, so the viewer cannot mean something different by "tag" than they do.
SCOPES = {
    "tag":    ("tag", "id IN (SELECT image_id FROM image_tags"
                      " WHERE kind = 'source' AND tag = ?)"),
    "obj":    ("object", "id IN (SELECT image_id FROM image_tags"
                         " WHERE kind = 'object' AND tag = ?)"),
    "st":     ("style", "style = ?"),
    "fam":    ("family", "json_extract(meta,'$.family') = ?"),
    "author": ("author", "json_extract(meta,'$.author') = ?"),
}


def scoped(key, value, text=None):
    """A facet as a link into the grid filtered by it.

    Every SCOPES key needs one of these somewhere, or the filter exists only
    for whoever knows the url - `?st=` and `?fam=` were live and unreachable
    for months. tests/test_browse_reachable.py is the check.
    """
    if value in (None, "", []):
        return "-"
    return (f'<a href="/images?{key}={urllib.parse.quote(str(value))}"'
            f' title="every image with this {SCOPES[key][0]}">{e(text or value)}</a>')


def scoped_list(key, js):
    """A json list column, each term a filter link."""
    return ", ".join(scoped(key, v) for v in json.loads(js or "[]")) or "-"


# `caption-joycaption` is left out on purpose: it is the sampled second opinion
# that is not meant to finish (see pipeline.STAGES), so requiring it would make
# "complete" empty forever. Every other stage is taken from the pipeline itself
# rather than restated here - a stage added there must not silently stop
# counting towards done.
SAMPLED = {"caption-joycaption"}


@lru_cache(maxsize=1)
def complete_ids():
    """Images no stage has work left on: through the pipeline and finished.

    8 seconds, because it is every stage's pending query ANDed together over
    1.2M rows - a corpus-wide question like scoring(), so it is computed once
    and `?refresh=1` drops it. Returned as ids rather than a predicate because
    there are a few hundred of them and an id list is what the filter can then
    apply for free.
    """
    from . import pipeline

    db = dbmod.connect()
    for name, dim in (("emb_image", 1152), ("emb_naflex", 1152), ("emb_text", 1024)):
        dbmod.vec_table(db, name, dim)
    where = " AND ".join(f"id NOT IN ({sql})" for name, _, sql, _ in pipeline.STAGES
                         if name not in SAMPLED)
    # ponytail: an id list in the query. Fine at a few hundred; if the corpus
    # ever finishes, hand `where` to search() as a predicate instead.
    return tuple(r[0] for r in db.execute(f"SELECT id FROM images WHERE {where}"))


# What the sort select offers. Ordered by id rather than added_at because the
# two agree and only one is indexed.
SORTS = {"": "id DESC", "old": "id ASC", "big": "width * height DESC",
         "small": "width * height ASC", "colours": "n_colors DESC"}
SORT_LABELS = [("", "newest first"), ("old", "oldest first"),
               ("big", "largest canvas"), ("small", "smallest canvas"),
               ("colours", "most colours"), ("grounded", "worst grounded")]


def sel(name, options, current, label=None):
    """One labelled <select> for the filter bar. `options` is (value, text)."""
    opts = "".join(f'<option value="{e(v)}"{" selected" if v == current else ""}>'
                   f"{e(t)}</option>" for v, t in options)
    return (f'<label class="f"><span>{e(label or name)}</span>'
            f'<select name="{name}">{opts}</select></label>')


def check(name, label, args, title=""):
    return (f'<label title="{e(title)}"><input type="checkbox" name="{name}" value="1"'
            f'{" checked" if args.get(name) else ""}> {e(label)}</label>')


def clear_btn(path, args, ignore=("p",)):
    """"clear" when anything is filtered, absent when nothing is.

    A filter bar with eight controls has no other way back to the whole
    corpus: unsetting a select is one thing, and a page filtered by four of
    them at once is a page you reload by hand.
    """
    on = [a for a in (args or {}) if a not in ignore and (args[a] or [""])[0] != ""]
    return (f'<a class="btn" href="{path}">clear {len(on)}</a>' if on else "")


def empty(msg):
    """What a filter that matched nothing says. A blank grid is
    indistinguishable from a view that failed to render one."""
    return f'<div class="card wide"><p class="hint">{msg}</p></div>'


def srcs_list():
    return [("", "all sources")] + [(r[0], r[0]) for r in
                                    q("SELECT source FROM images GROUP BY 1"
                                      " ORDER BY count(*) DESC")]


def search(args):
    """Rows plus the total, for the filter bar. LIKE, not FTS: a debug tool that
    scans 400k rows in a second doesn't need an index to maintain."""
    where, p = ["1"], []
    if args.get("src"):
        where.append("source = ?"); p.append(args["src"][0])
    if args.get("style"):
        where.append("style IS NOT NULL")
    if args.get("clean"):
        where.append("clean_path IS NOT NULL AND clean_path <> path")
    # the review queue for `pad reject-like`: only the images it scored, and
    # ordered by that score below, the way `ungrounded` orders its own queue.
    if args.get("rejectlike"):
        where.append("id IN (SELECT image_id FROM image_probes"
                     " WHERE attr = 'reject_like')")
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
    if term:
        # the text fields of meta, never the whole blob: see SCOPES above. The
        # blob LIKE stays as an AND-prefilter (it can only ever be wider than
        # the three extracts), so json_extract runs on the few thousand rows
        # that could match instead of all 1.2M — 21s down to 2s.
        a = f"?{len(p) + 1}"
        where.append(f"(style LIKE {a} OR objects LIKE {a} OR path LIKE {a}"
                     f" OR (meta LIKE {a} AND (json_extract(meta,'$.title') LIKE {a}"
                     f" OR json_extract(meta,'$.description') LIKE {a}"
                     f" OR json_extract(meta,'$.caption_normalized') LIKE {a}))"
                     f" OR id IN (SELECT image_id FROM captions WHERE text LIKE {a}))")
        p.append(f"%{term}%")
    w = " AND ".join(where)
    page = int((args.get("p") or ["0"])[0])
    n = q(f"SELECT count(*) FROM images WHERE {w}", p)[0][0]
    order = ("(SELECT max(cos) FROM align a WHERE a.image_id = images.id) ASC"
             if ungrounded else
             "(SELECT conf FROM image_probes p WHERE p.image_id = images.id"
             " AND p.attr = 'reject_like') DESC"
             if args.get("rejectlike") else SORTS.get(sort, SORTS[""]))
    rows = q(f"SELECT id, width, height, n_colors, source FROM images WHERE {w}"
             f" ORDER BY {order} LIMIT {PAGE} OFFSET {page * PAGE}", p)
    return rows, n, page, term


def index(args):
    rows, n, page, term = search(args)
    cells = "".join(
        f'<div class="cell"{ar(r["width"], r["height"])}>'
        f'<a href="/i/{r["id"]}" target="_blank">'
        f'<img loading="lazy" src="/t/{r["id"]}"></a><div class="ov">'
        f'<div class="meta" title="{e(r["source"])}"><span>{r["width"]}x'
        f'{r["height"]} {r["n_colors"]}c</span>{rej_button(r["id"])}</div></div></div>'
        for r in rows)
    more = (page + 1) * PAGE < n

    # active scoped filters ride along as hidden inputs, or the free-text box
    # would drop them on submit; the chip's link is how you take one off again
    def chip(k, label):
        rest = urllib.parse.urlencode({a: v[0] for a, v in args.items()
                                       if a not in (k, "p")})
        return (f'<input type="hidden" name="{k}" value="{e(args[k][0])}">'
                f'<a class="chip" href="/images?{rest}">{label}: {e(args[k][0])}'
                " &times;</a>")

    chips = "".join(chip(k, lab) for k, (lab, _) in SCOPES.items() if args.get(k))
    bar = f"""<form class="filters">
<input type="search" name="q" value="{e(term)}"
       placeholder="search captions, titles, objects">{chips}
{sel("src", srcs_list(), (args.get("src") or [""])[0], "source")}
{sel("sort", SORT_LABELS, (args.get("sort") or [""])[0], "order")}
{check("style", "has facets", args, "attrs has run on it")}
{check("clean", "was cleaned", args, "the pipeline rewrote the file")}
{check("rejectlike", "like a reject", args,
       "closest first to something a person already rejected")}
<a class="chip" href="/label?q=rejectlike"
   title="one at a time: keep or reject, with the reject it resembles beside it"
   >walk it as a deck &rsaquo;</a>
{check("done", "fully processed", args,
       "every pipeline stage done, except the sampled joycaption pass")}
<button class="btn">apply</button>
{clear_btn("/images", args)}
<span class="sp"></span>
<span class="count">{n:,}</span> <span class="sub">images</span>
{pagerbar("/images", args, page, more)}</form>"""
    body = (f'<div class="grid">{cells}</div>' if cells else
            empty("Nothing matches these filters."))
    return shell("pad browse", "/images", bar + body, args)


# group on the word before the colon: every unreadable file carries its own
# exception text, which would otherwise be one option each. `duplicate of <id>`
# names its keeper rather than a kind and has no colon at all, so it gets its
# own case - 30,617 of the 39,254 groups were one keeper each, and the filter
# they built was a 9.7 MB page.
REJECT_KIND = ("CASE WHEN reason LIKE 'duplicate of %' THEN 'duplicate'"
               " ELSE substr(reason, 1, instr(reason || ':', ':') - 1) END")


def rejects(args):
    """What the ingest filter threw away, so a bad rule is visible rather than
    silent. The files are still on disk, so they can still be looked at."""
    KIND = REJECT_KIND
    reason = (args.get("reason") or [""])[0]
    w, p = (f"{KIND} = ?", [reason]) if reason else ("1", [])
    page = int((args.get("p") or ["0"])[0])
    n = q(f"SELECT count(*) FROM rejects WHERE {w}", p)[0][0]
    rows = q(f"SELECT * FROM rejects WHERE {w} ORDER BY at DESC LIMIT {PAGE} OFFSET"
             f" {page * PAGE}", p)
    by = q(f"SELECT {KIND}, count(*) FROM rejects GROUP BY 1 ORDER BY 2 DESC")
    kinds = [("", "every reason")] + [(r[0], f"{r[0]} ({r[1]:,})") for r in by]
    cells = "".join(
        f'<div class="cell"{ar(*imgsize(r["path"]))}><img loading="lazy"'
        f' src="/r?path={urllib.parse.quote(r["path"])}"><div class="ov">'
        f'<div class="meta" title="{e(r["path"])}"><span>{e(r["reason"])[:40]}'
        "</span></div></div></div>" for r in rows)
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
    r = q("SELECT * FROM images WHERE id=?", (id_,))
    if not r:
        return "<h3>no such image</h3>"
    r = dict(r[0])
    caps = q("SELECT model, text FROM captions WHERE image_id=? ORDER BY model", (id_,))
    meta = json.loads(r["meta"] or "{}") if r["meta"] else {}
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
        ("group", e(r["group_id"] or "-")),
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
    # author and family are SCOPES keys, so they are the filter rather than a
    # string to copy into the search box - which is also the only way either
    # scope is reachable at all (test_browse_reachable.py)
    for k in keys:
        v = meta[k]
        v = ", ".join(map(str, v)) if isinstance(v, list) else v
        v = (scoped("author", v) if k == "author" else
             scoped("fam", v) if k == "family" else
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
        return '<tr><td>outliers</td><td><i>not measured yet</i></td></tr>'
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


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        args = urllib.parse.parse_qs(u.query)
        parts = u.path.strip("/").split("/")
        try:
            # every id-taking route validates its id here: /i, /t and /i/abc
            # used to raise out of the handler and be reported as a 500
            if parts[0] in ("t", "f", "i", "similar", "cut") and not (
                    len(parts) > 1 and parts[1].split(".")[0].isdigit()):
                return self.send_error(404)
            if args.get("refresh"):
                clear_caches()
            if parts[0] == "static" and len(parts) > 1:
                blob = static(parts[1])
                return (self._send(blob, "text/css; charset=utf-8") if blob
                        else self.send_error(404))
            if parts[0] == "avg.png":
                return self._send(avg_png(), "image/png")
            if parts[0] == "label" and len(parts) > 1:
                only = (args.get("only") or [""])[0]
                skip = {int(i) for i in (args.get("skip") or [""])[0].split(",") if i}
                focus, _ = label_focus((args.get("focus") or [""])[0],
                                       (args.get("until") or [""])[0])
                items = (label_details([int(only)]) if only.isdigit() else
                         label_items(int((args.get("n") or ["10"])[0]), skip,
                                     mode_of((args.get("q") or [""])[0]), focus)
                         if parts[1] == "queue.json" else
                         label_stats((args.get("focus") or [""])[0],
                                     (args.get("until") or [""])[0],
                                     mode_of((args.get("q") or [""])[0])))
                return self._send(json.dumps(items).encode(), "application/json")
            if parts[0] == "pairs" and len(parts) > 1:
                if parts[1] == "queue.json":
                    skip = set((args.get("skip") or [""])[0].split("~")) - {""}
                    draw = ("uniform" if (args.get("draw") or [""])[0] == "uniform"
                            else "boundary")
                    items = pair_items(int((args.get("n") or ["8"])[0]), skip, draw)
                    for it in items:      # the urls, so the page never builds one
                        it["srca"] = pair_src(it, "a")
                        it["srcb"] = pair_src(it, "b")
                    return self._send(json.dumps(items).encode(), "application/json")
                return self._send(json.dumps(pair_stats()).encode(),
                                  "application/json")
            if parts[0] == "cuts" and len(parts) > 1:
                mode = "regrid" if (args.get("q") or [""])[0] == "regrid" else "new"
                if parts[1] == "queue.json":
                    skip = {int(i) for i in (args.get("skip") or [""])[0].split(",") if i}
                    return self._send(json.dumps(cut_items(
                        int((args.get("n") or ["6"])[0]), skip, mode)).encode(),
                        "application/json")
                return self._send(json.dumps(
                    cut_stats() if mode == "new" else regrid_stats()).encode(),
                    "application/json")
            if parts[0] in ("cut", "cutdisk") and parts[1].split(".")[0].isdigit():
                blob = (cut_png if parts[0] == "cut" else cutdisk_png)(
                    int(parts[1].split(".")[0]))
                return (self._send(blob, "image/png") if blob
                        else self.send_error(404))
            if parts[:2] == ["dupes", "calibration.json"]:
                return self._send(json.dumps(dupe_calibration()).encode(),
                                  "application/json")
            if parts[0] == "pending.json":
                return self._send(json.dumps(pending_counts()).encode(),
                                  "application/json")
            if parts[0] == "similar":
                return self._send(similar(int(parts[1])).encode(),
                                  "text/html; charset=utf-8")
            if parts[0] in ("t", "f"):
                col = "clean_path" if (args.get("clean") or parts[0] == "t") else "path"
                row = q(f"SELECT coalesce({col}, path) FROM images WHERE id=?",
                        (int(parts[1]),))
                if not row and parts[0] == "f":
                    # a re-dealt card whose image was retired: its snapshot
                    # path, and only one `rejects` names, as /r insists
                    row = q("SELECT r.path FROM image_probes p JOIN rejects r"
                            " ON r.path = json_extract(p.value, '$.path')"
                            " WHERE p.image_id = ? AND p.attr = 'reject_suspect:again'",
                            (int(parts[1]),))
                blob = (thumb(row[0][0], THUMB, THUMB_MIN) if parts[0] == "t"
                        else thumb(row[0][0], 1024)) if row else None
                if not blob:
                    return self.send_error(404)
                return self._send(blob, "image/png")
            if parts[0] == "r":
                # only paths the rejects table names: this is still a file
                # server, and the query string must not choose the file.
                path = (args.get("path") or [""])[0]
                if not q("SELECT 1 FROM rejects WHERE path=?", (path,)):
                    return self.send_error(404)
                size = int((args.get("size") or [THUMB])[0])
                blob = thumb(path, size, min(THUMB_MIN, size))
                return self._send(blob, "image/png") if blob else self.send_error(404)
            # an unknown path is a 404, not the index: /nope/x used to render
            # the image grid, so a mistyped or renamed url looked like it worked
            if parts[0] not in ("", "images", "label", "labels", "groups", "outliers",
                                "rejects", "dupes", "pairs", "cuts", "i", "static"):
                return self.send_error(404)
            body = (label_view(mode_of((args.get("q") or [""])[0]),
                               (args.get("focus") or [""])[0],
                               (args.get("until") or [""])[0])
                    if parts[0] == "label" else
                    pairs_view(args) if parts[0] == "pairs" else
                    cuts_view(args) if parts[0] == "cuts" else
                    outlier_view(args) if parts[0] == "outliers" else
                    dupes_view(args) if parts[0] == "dupes" else
                    rejects(args) if parts[0] == "rejects" else
                    labels_view(args) if parts[0] == "labels" else
                    groups_view(args) if parts[0] == "groups" else
                    index(args) if parts[0] == "images" else
                    detail(int(parts[1])) if parts[0] == "i" else dash(args))
            self._send(body.encode(), "text/html; charset=utf-8")
        except Exception as ex:
            self.send_error(500, str(ex))

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        args = urllib.parse.parse_qs(u.query)
        if u.path in ("/label/save", "/label/undo"):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                got = (label_save(body) if u.path.endswith("save")
                       else label_undo(int(body["id"]), body.get("models"),
                                       body.get("path")))
            except Exception as ex:
                return self.send_error(500, str(ex))
            # an undo that brought an image back names the id it came back as
            return self._send(str(got).encode() if type(got) is int else b"ok",
                              "text/plain")
        if u.path == "/cuts/save":
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                cut_save(body)
            except Exception as ex:
                return self.send_error(500, str(ex))
            return self._send(b"ok", "text/plain")
        if u.path == "/pairs/save":
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                pair_save(body)
            except Exception as ex:
                return self.send_error(500, str(ex))
            return self._send(b"ok", "text/plain")
        if u.path != "/reject" or not (args.get("id") or [""])[0].isdigit():
            return self.send_error(404)
        try:
            n = reject_image(int(args["id"][0]))
        except Exception as ex:
            return self.send_error(500, str(ex))
        self._send(str(n).encode(), "text/plain") if n else self.send_error(404)

    def _send(self, blob, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(blob)))
        # The queue endpoints are asked for the same URL every time - `n` and
        # `skip` do not change while a session is committing - so a cached
        # response hands back the deck that was just judged, and the reviewer
        # sees the same few images over and over however correct the server is.
        # `no-cache` for the images rather than `no-store`: the bytes behind
        # /t/<id> are *not* immutable by name - they move whenever THUMB_MIN or
        # the clean lane does - and a stale grid reads exactly like a change
        # that did not work, which is the same trap ./restart-browse.sh exists
        # for. Revalidating 60 thumbnails off an in-process cache over loopback
        # is free.
        self.send_header("Cache-Control",
                         "no-store" if ctype.startswith(("text/html", "application/json"))
                         else "no-cache")
        self.end_headers()
        self.wfile.write(blob)

    def log_message(self, fmt, *a):
        # Silent for the file and thumbnail requests a grid makes 60 of, loud
        # for everything that decides something. A save that never arrived and
        # a save that arrived and was refetched look identical from the
        # browser; they do not look identical here.
        if not self.path.startswith(("/f/", "/r?", "/static/", "/i/")):
            super().log_message(fmt, *a)


def serve(port=8800, host="127.0.0.1"):
    """Localhost by default: this serves files named by the db and has no auth,
    so `--host 0.0.0.0` hands file-by-path to anyone on the LAN."""
    print(f"http://{'localhost' if host == '127.0.0.1' else host}:{port}")
    ThreadingHTTPServer((host, port), H).serve_forever()


# ---------------------------------------------------------------- dashboards
#
# Everything below is aggregate views: the corpus as numbers rather than as a
# grid of sprites. Two rules keep them usable on a 1.2M-row store:
#
# * every panel is one SQL aggregate, sampled with `id % N` where a full scan
#   would be seconds. A histogram of 62k images has the same shape as one of
#   1.2M and costs 2% of the read.
# * results are cached per process behind `?refresh=1`, like scoring().

CHARTJS = "https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js"
# when the corpus-wide caches were last filled - what the refresh button
# reports, so a dashboard of yesterday's numbers says so
CACHED_AT = time.time()
PAL = ["#7ab7ff", "#ffb454", "#8fd47b", "#ff8fa3", "#c39bff", "#5ad0c4", "#e0d060",
       "#ff9a76", "#9aa7ff", "#6fbf8f"]
SAMPLE = 20            # every 20th id: 62k rows, the shape of 1.2M

_cid = iter(range(1, 10**6))


def head(title):
    """Everything before the top bar: stylesheets, theme, Chart.js.

    The theme is applied from localStorage *before* the body paints. Read
    after, it is a white flash on a tool that is used in the dark.
    """
    return (f"<title>{e(title)}</title>"
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta name="color-scheme" content="dark light">'
            '<link rel="stylesheet" href="/static/pico.min.css">'
            '<link rel="stylesheet" href="/static/app.css">'
            "<script>try{var t=localStorage.getItem('pad-theme');"
            "if(t)document.documentElement.dataset.theme=t}catch(e){}</script>"
            f'<script src="{CHARTJS}"></script><script>if(window.Chart){{'
            # the chart palette comes from the same tokens the page does, so
            # the axes stay legible when the theme flips
            "var c=getComputedStyle(document.documentElement);"
            "Chart.defaults.color=c.getPropertyValue('--dim')||'#8b90a0';"
            "Chart.defaults.borderColor=c.getPropertyValue('--line')||'#262932';"
            "Chart.defaults.font.family='system-ui,sans-serif';"
            "Chart.defaults.plugins.tooltip.displayColors=false;}</script>")


def chart(title, cfg, note="", h=190, cls="card"):
    """One Chart.js canvas in a card. Renders the title and note even when the
    CDN is unreachable, so an offline dashboard degrades to its numbers."""
    i = next(_cid)
    return (f'<div class="{cls}"><h4>{e(title)}</h4>'
            f'<div style="height:{h}px;position:relative"><canvas id="k{i}"></canvas></div>'
            + (f'<p class="note">{note}</p>' if note else "")
            + f"<script>if(window.Chart)new Chart(k{i},{json.dumps(cfg)});</script></div>")


def cfg(kind, labels, datasets, **opts):
    o = {"maintainAspectRatio": False,
         "plugins": {"legend": {"display": len(datasets) > 1,
                                "labels": {"boxWidth": 10, "font": {"size": 10}}}},
         "elements": {"point": {"radius": 0}, "bar": {"borderRadius": 2}}}
    if kind != "doughnut":
        o["scales"] = {"x": {"grid": {"display": False},
                             "ticks": {"font": {"size": 10}, "maxRotation": 0,
                                       "autoSkipPadding": 12}},
                       "y": {"grid": {"color": "rgba(130,136,150,.25)"},
                             "ticks": {"font": {"size": 10}},
                             "beginAtZero": True}}
    o.update(opts)
    return {"type": kind, "data": {"labels": labels, "datasets": datasets}, "options": o}


def bars(labels, values, color=PAL[0], horizontal=False, **opts):
    if horizontal:
        opts["indexAxis"] = "y"
    return cfg("bar", list(labels), [{"data": list(values), "backgroundColor": color}], **opts)


def donut(labels, values, **opts):
    return cfg("doughnut", list(labels),
               [{"data": list(values), "backgroundColor": PAL, "borderWidth": 0}],
               plugins={"legend": {"display": True, "position": "right",
                                   "labels": {"boxWidth": 10, "font": {"size": 10}}}},
               cutout="55%", **opts)


def lines(labels, series, **opts):
    return cfg("line", list(labels),
               [{"label": n, "data": list(v), "borderColor": PAL[i % len(PAL)],
                 "backgroundColor": PAL[i % len(PAL)] + "33", "borderWidth": 1.6,
                 "fill": True, "tension": 0.25} for i, (n, v) in enumerate(series)],
               **opts)


def kpi(label, value, sub=""):
    return (f'<div class="kpi"><b>{value}</b><span>{e(label)}'
            + (f' &middot; {sub}' if sub else "") + "</span></div>")


def pct_bar(done, total):
    f = (done / total * 100) if total else 0
    return f'<div class="bar"><i style="width:{f:.1f}%"></i></div>'


def hist(values, bins=28, log=False):
    """(labels, counts) for a numpy histogram, formatted for a bar chart."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return [], []
    if log:
        v = np.log10(np.maximum(v, 1e-9))
    # 1-99th percentile, not min-max: one 20000x20000 atlas otherwise puts the
    # whole corpus in the first bin.
    lo, hi = np.percentile(v, [1, 99])
    if hi <= lo:
        lo, hi = v.min(), max(v.max(), v.min() + 1e-9)
    n, edges = np.histogram(np.clip(v, lo, hi), bins=bins, range=(lo, hi))
    mids = (edges[:-1] + edges[1:]) / 2
    fmt = (lambda x: f"{10**x:.4g}") if log else (lambda x: f"{x:.3g}")
    return [fmt(m) for m in mids], n.tolist()


@lru_cache(maxsize=1)
def sample():
    """The outlier score matrix over every SAMPLEth image — the distributions.

    out.scores() again rather than a second set of SQL: it already knows how
    each axis is derived, and on a 5% sample it costs 1.5s instead of 12.
    """
    return out.scores(dbmod.connect(), where=f"i.id % {SAMPLE} = 0")


@lru_cache(maxsize=1)
def totals():
    # one scan of `images` for the six columns it needs: as separate subqueries
    # this was six full scans of a 1.2M-row table, most of a cold dashboard.
    d = dict(q("SELECT count(*) img, count(DISTINCT source) srcs, sum(bytes) bytes,"
               " sum(clean_path IS NOT NULL) cleaned,"
               " sum(clean_path IS NOT NULL AND clean_path <> path) repaired,"
               " sum(style IS NOT NULL) faceted FROM images")[0])
    d.update(dict(q("SELECT (SELECT count(*) FROM stats) measured,"
                    " (SELECT count(*) FROM captions) caps,"
                    " (SELECT count(DISTINCT image_id) FROM captions) capped,"
                    " (SELECT count(*) FROM groups) groups,"
                    " (SELECT count(*) FROM rejects) rejects")[0]))
    for t in ("emb_image", "emb_naflex", "emb_text"):
        d[t] = q(f"SELECT count(*) FROM {t}")[0][0]
    return d


@lru_cache(maxsize=1)
def timeline(hours=96):
    """Rows added, rejected and captioned per hour. What the pipeline did lately."""
    cut = f"strftime('%s','now') - {hours * 3600}"
    def series(sql):
        return dict(q(sql))
    a = series(f"SELECT cast(added_at/3600 AS int), count(*) FROM images"
               f" WHERE added_at > {cut} GROUP BY 1")
    r = series(f"SELECT cast(at/3600 AS int), count(*) FROM rejects"
               f" WHERE at > {cut} GROUP BY 1")
    c = series(f"SELECT cast(created_at/3600 AS int), count(*) FROM captions"
               f" WHERE created_at > {cut} GROUP BY 1")
    keys = sorted(set(a) | set(r) | set(c))
    labels = [time.strftime("%d %b %H:%M", time.localtime(k * 3600)) for k in keys]
    return labels, [("ingested", [a.get(k, 0) for k in keys]),
                    ("rejected", [r.get(k, 0) for k in keys]),
                    ("captioned", [c.get(k, 0) for k in keys])]


def clear_caches():
    global CACHED_AT
    CACHED_AT = time.time()
    for f in (scoring, sample, totals, timeline, pending_counts, palette_top,
              dash_rows, label_rows, complete_ids, cut_queue):
        f.cache_clear()
    thumb.cache_clear()
    cut_png.cache_clear()


@lru_cache(maxsize=1)
def pending_counts():
    """pipeline.pending(), so the dashboard and `./status.py` cannot disagree.

    ~11s over this corpus (each stage is a NOT IN over a vec0 table), which is
    why the dashboard fetches it after render instead of blocking on it.
    """
    from . import pipeline
    return pipeline.pending(dbmod.connect())


@lru_cache(maxsize=1)
def palette_top(n=48):
    """The corpus palette: the colours that appear in most images' top-colour lists."""
    rows = q(f"SELECT j.value, count(*) c FROM images i,"
             f" json_each(coalesce(i.true_palette, i.palette)) j"
             f" WHERE i.id % {SAMPLE} = 0 GROUP BY 1 ORDER BY 2 DESC LIMIT {n}")
    return [(r[0], r[1]) for r in rows]


@lru_cache(maxsize=1)
def dash_rows():
    """The dashboard's plain SQL, in one cache: every panel is an aggregate over
    the whole table, so a warm reload should cost nothing."""
    return {
        "srcs": q("SELECT source, count(*) n, avg(width*height) area,"
                  " avg(n_colors) col FROM images GROUP BY 1 ORDER BY 2 DESC"),
        "caps": dict(q("SELECT i.source, count(DISTINCT c.image_id) FROM captions c"
                       " JOIN images i ON i.id = c.image_id GROUP BY 1")),
        "sizes": q("SELECT width || 'x' || height, count(*) c FROM images"
                   " GROUP BY 1 ORDER BY 2 DESC LIMIT 20"),
        "fmts": q("SELECT format, count(*) FROM images GROUP BY 1 ORDER BY 2 DESC LIMIT 7"),
        "scales": q("SELECT CASE WHEN pixel_scale > 8 THEN '>8' ELSE pixel_scale END,"
                    " count(*) FROM images GROUP BY 1 ORDER BY 2 DESC"),
        "reasons": q(f"SELECT {REJECT_KIND}, count(*)"
                     " FROM rejects GROUP BY 1 ORDER BY 2 DESC LIMIT 8"),
    }


@lru_cache(maxsize=1)
def label_rows():
    return {
        "styles": q("SELECT style, count(*) c FROM images WHERE style IS NOT NULL"
                    " GROUP BY 1 ORDER BY 2 DESC LIMIT 25"),
        "persp": q("SELECT perspective, count(*) FROM images WHERE perspective IS NOT NULL"
                   " GROUP BY 1 ORDER BY 2 DESC"),
        "objs": q("SELECT j.value, count(*) c FROM images i, json_each(i.objects) j"
                  " WHERE i.objects IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 40"),
        "tags": q(f"SELECT j.value, count(*) c FROM images i, json_each(i.meta,'$.tags') j"
                  f" WHERE i.id % {SAMPLE} = 0 GROUP BY 1 ORDER BY 2 DESC LIMIT 60"),
        # sampled like the tags: json_extract over 1.2M meta blobs is 4s, and
        # the ranking of 20 taxonomy families does not move on a 5% sample.
        "fam": q(f"SELECT json_extract(meta,'$.family'), count(*) c FROM images"
                 f" WHERE id % {SAMPLE} = 0 AND json_extract(meta,'$.family')"
                 f" IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 20"),
        # provenance, deliberately not part of any content query: an author
        # called "pixelrobot" is not a robot. See SCOPES in search().
        "authors": q(f"SELECT json_extract(meta,'$.author') a, count(*) c FROM images"
                     f" WHERE id % {SAMPLE} = 0 AND a IS NOT NULL AND a <> '[deleted]'"
                     f" GROUP BY 1 ORDER BY 2 DESC LIMIT 40"),
        "models": q("SELECT model, count(*) n, avg(length(text)) len, min(length(text)),"
                    " max(length(text)) FROM captions GROUP BY 1 ORDER BY 2 DESC"),
        "lens": [r[0] for r in q("SELECT length(text) FROM captions WHERE image_id % 7 = 0")],
    }


def dash(args):
    t = totals()
    img = max(t["img"], 1)
    ids, score, z, names, raw = sample()
    # per column and guarded, as in scoring(): an axis nothing has been measured
    # on yet (cap_iso before any captions) is all-NaN and warns otherwise.
    med = {n: (np.nanmedian(raw[:, i])
               if len(ids) and not np.isnan(raw[:, i]).all() else np.nan)
           for i, n in enumerate(names)}

    tiles = "".join([
        kpi("images", f'{t["img"]:,}'),
        kpi("sources", t["srcs"]),
        kpi("on disk", f'{(t["bytes"] or 0) / 2**30:,.1f} GB'),
        kpi("cleaned", f'{t["cleaned"] / img:.0%}', f'{t["repaired"]:,} repaired'),
        kpi("measured", f'{t["measured"] / img:.0%}'),
        # emb_image, not emb_naflex: the naflex stage is retired, so that count
        # is frozen and would drift *down* as a share of a growing corpus -
        # a dashboard reading "embedded 71%" and falling, for an embedder that
        # is at zero pending. This is the vector the pipeline maintains.
        kpi("embedded", f'{t["emb_image"] / img:.0%}', "siglip2"),
        kpi("captioned", f'{t["capped"] / img:.0%}', f'{t["caps"]:,} captions'),
        kpi("faceted", f'{t["faceted"] / img:.0%}'),
        kpi("sheets cut", f'{t["groups"]:,}'),
        kpi("rejected", f'{t["rejects"]:,}',
            f'{t["rejects"] / (t["rejects"] + img):.0%} of everything seen'),
    ])

    d = dash_rows()
    srcs, caps_by_src = d["srcs"], d["caps"]
    srctab = "".join(
        f'<tr><td><a href="/images?src={urllib.parse.quote(r["source"])}">{e(r["source"])}'
        f'</a></td><td class="n">{r["n"]:,}</td>'
        f'<td class="n">{r["area"]**0.5:.0f}px</td><td class="n">{r["col"]:.0f}</td>'
        f'<td class="n">{caps_by_src.get(r["source"], 0) / r["n"]:.0%}</td>'
        f'<td width="90">{pct_bar(caps_by_src.get(r["source"], 0), r["n"])}</td></tr>'
        for r in srcs)

    recent = q("SELECT id FROM images ORDER BY id DESC LIMIT 30")
    strip = "".join(f'<a href="/i/{r[0]}" target="_blank">'
                    f'<img loading="lazy" src="/t/{r[0]}"></a>' for r in recent)
    tl_labels, tl_series = timeline()

    sizes, fmts, scales, reasons = d["sizes"], d["fmts"], d["scales"], d["reasons"]

    def axis_hist(name, log=False, h=110):
        i = names.index(name)
        lab, cnt = hist(raw[:, i], 22, log)
        return chart(f"{name} — median {med[name]:.4g}",
                     bars(lab, cnt, PAL[i % len(PAL)]),
                     e(out.AXES[name][2]), h=h, cls="card half")

    stat_charts = "".join(axis_hist(n, out.AXES[n][1]) for n in names
                          if not np.isnan(med[n]))

    sw = "".join(f'<span class="sw swbig" style="background:{e(c[:7])};'
                 f'width:{max(6, w // 400)}px"'
                 f' title="{e(c)} in {w:,} sampled images"></span>'
                 for c, w in palette_top())

    avg_axes = "".join(
        f"<tr><td>{e(n)}</td><td class=n>{med[n]:.4g}</td><td>{e(out.AXES[n][2])}</td></tr>"
        for n in names if not np.isnan(med[n]))

    body = f"""<div class="kpis">{tiles}</div>

<h3>pipeline</h3>
<div class="cards"><div class="card wide" id="pend">
<p class="note">counting pending work…</p></div></div>
<script>
fetch('/pending.json').then(r => r.json()).then(d => {{
  const max = Math.max(1, ...d.map(s => s[1]));
  document.getElementById('pend').innerHTML =
    '<div class="scroll"><table class="tbl"><tr><th>stage</th><th>images pending</th><th></th></tr>' +
    d.map(s => `<tr><td>${{s[0]}}</td><td class="n">${{s[1].toLocaleString()}}</td>` +
      `<td width="60%"><div class="bar"><i style="width:${{100 * s[1] / max}}%;` +
      `background:${{s[1] ? '#ffb454' : '#8fd47b'}}"></i></div></td></tr>`).join('') +
    '</table></div><p class="note">Priority order, cheapest first, exactly as ' +
    '<code>pad run</code> sees it: each row is a SQL query over the columns that ' +
    'stage writes, so a stage at zero has genuinely no work left. Bars are ' +
    'relative to the largest backlog.</p>';
}});
</script>

<h3>recent activity</h3>
<div class="cards">
{chart("per hour, last 4 days", lines(tl_labels, tl_series), cls="card wide", h=210)}
<div class="card wide"><h4>latest arrivals</h4><div class="strip">{strip}</div></div>
</div>

<h3>where it came from</h3>
<div class="cards">
{chart("images per source", bars([r["source"] for r in srcs][:12],
                                [r["n"] for r in srcs][:12], horizontal=True), h=260)}
<div class="card"><h4>sources</h4><div class="scroll"><table class="tbl">
<tr><th>source</th><th>images</th><th>mean side</th><th>colours</th>
<th colspan=2>captioned</th></tr>
{srctab}</table></div></div>
</div>

<h3>what the files look like</h3>
<div class="cards">
{chart("canvas size (px², log)", bars(*hist(raw[:, names.index("area")], 26, True), PAL[1]),
       "sampled 1 in " + str(SAMPLE))}
{chart("colours per image (log)",
       bars(*hist(raw[:, names.index("n_colors")], 26, True), PAL[2]),
       "after cleaning, where cleaning ran")}
{chart("commonest exact sizes", bars([r[0] for r in sizes], [r[1] for r in sizes], PAL[3]))}
{chart("upscale factor", donut([str(r[0]) for r in scales], [r[1] for r in scales]))}
{chart("file format", donut([str(r[0]) for r in fmts], [r[1] for r in fmts]))}
{chart("rejected, by reason", donut([str(r[0]) for r in reasons], [r[1] for r in reasons]),
       '<a href="/rejects">browse them</a> — nothing is deleted')}
</div>

<h3>the average image</h3>
<div class="cards"><div class="card wide"><div class="avg">
<div><img src="/avg.png"><p class="note">mean of 400 random sprites,<br>at 128x128</p></div>
<div><h4>corpus palette</h4>{sw}
<p class="note">the colours appearing in most images' palettes, width by share.</p>
<h4 style="margin-top:14px">median on every axis</h4>
<table class="tbl">{avg_axes}</table></div>
</div></div></div>

<h3>distributions</h3>
<p class="hint">Each histogram is the whole corpus sampled 1 in {SAMPLE}, clipped to its
1st-99th percentile. These are the axes <a href="/outliers">outlier review</a> scores
against, so a long tail here is where the odd images live.</p>
<div class="cards">{stat_charts}</div>
"""
    return shell("pad overview", "/", body, args)


def labels_view(args):
    """Everything the models and the sources say *about* the images."""
    t = totals()
    d = label_rows()
    styles, persp, objs = d["styles"], d["persp"], d["objs"]
    tags, fam, models, lens = d["tags"], d["fam"], d["models"], d["lens"]
    authors = d["authors"]

    def cloud(rows, href):
        big = max([r[1] for r in rows], default=1)
        return "".join(
            f'<a href="{href}{urllib.parse.quote(str(r[0]))}" title="{r[1]:,}"'
            f' style="font-size:{10 + 14 * (r[1] / big) ** 0.4:.0f}px">{e(r[0])}</a>'
            for r in rows) or "<i>nothing yet</i>"

    modeltab = "".join(
        f'<tr><td>{e(r["model"])}</td><td class="n">{r["n"]:,}</td>'
        f'<td class="n">{r["n"] / max(t["img"], 1):.1%}</td>'
        f'<td class="n">{r["len"]:.0f}</td><td class="n">{r[3]}-{r[4]}</td></tr>'
        for r in models)

    body = f"""<p class="hint">What the ensemble and the source metadata claim about the corpus.
Every label links into the image search as an <em>exact</em> filter on its own
field, so a tag search returns images tagged that way and nothing else. Author is
a separate axis on purpose: matching it against content is how "robot" used to
return the work of an artist called pixelrobot. Facets exist only where <code>attrs</code> has run
({t["faceted"]:,} of {t["img"]:,}).</p>
<div class="cards">
<div class="card"><h4>captioners</h4><div class="scroll"><table class="tbl">
<tr><th>model</th><th>captions</th><th>coverage</th><th>avg chars</th><th>range</th></tr>
{modeltab}</table></div></div>
{chart("caption length (chars)", bars(*hist(lens, 24), PAL[4]), "sampled 1 in 7")}
{chart("perspective", donut([str(r[0]) for r in persp], [r[1] for r in persp]))
 if persp else '<div class="card"><h4>perspective</h4><p class="note">none yet</p></div>'}
{chart("styles", bars([str(r[0]) for r in styles][:14], [r[1] for r in styles][:14],
                      PAL[5], horizontal=True), h=260) if styles else ""}
<div class="card wide"><h4>content: objects named by attrs</h4>
<div class="cloud">{cloud(objs, "/images?obj=")}</div></div>
<div class="card wide"><h4>content: source tags (sampled 1 in {SAMPLE})</h4>
<div class="cloud">{cloud(tags, "/images?tag=")}</div></div>
<div class="card wide"><h4>provenance: authors (sampled 1 in {SAMPLE})</h4>
<div class="cloud">{cloud(authors, "/images?author=")}</div></div>
{chart(f"pixelgpt taxonomy families (1 in {SAMPLE})", bars([str(r[0])[3:] for r in fam],
       [r[1] for r in fam], PAL[6], horizontal=True), h=240) if fam else ""}
</div>"""
    return shell("pad labels", "/labels", body, args)


# --------------------------------------------------------------- labelling

# The proposals, in the order they are shown. Short first, so the eye lands on
# something readable: this is not a ranking of the models, it is how long each
# one takes to read. 'title' is the author's own words (artist_text, or the raw
# meta title when the focus pass has not run).
PROPOSERS = ["title", "dataset", "qwen3-vl", "merged", "joycaption",
             "wd-tagger", "florence2"]
QUEUE_N = 400
# Every deck this view can serve. Anything else in `?q=` is the subject deck:
# `?q=dither` was a live url after its sub-deck was folded into `attrs`, and it
# silently served a differently-drawn queue under the old name.
MODES = ("subject", "members", "attrs", "tags", "notpix", "rejectlike", "suspects", "again",
         "holdout")

# The facet deck's stratification. A row sits in one cell per axis; the cell's
# entitlement is its quota share of the deck and its spend is the answers
# already in it, so `spend / entitlement` summed over the axes is how starved
# this row's neighbourhood is. Smallest first (docs/measured/attributes.md § 14av).
#
# Two quota rules, because the axes answer different questions. **Provenance
# axes get sqrt of the candidate count**: opengameart's 390k rows stay ahead of
# r/blender's 110 without taking 40% of every deck, which is what a corpus-level
# prevalence needs and what round-robin over `source` got wrong by a factor of
# six on `outline` (§ 14au). **Score and probe axes get a flat quota**: those
# cells exist to resolve P(answer | score), and a bin holding a million rows is
# no more informative there than one holding four hundred (§ 14aq).
#
# A NULL cell is never a free ride. Every expression names a cell for every row
# - 'ditherz' for "the detector scored zero", 'p?' for "no probe" - because a
# missing axis would otherwise subtract a term and make the row cheaper: 214 of
# 400 cards came back scoreless on the cut that used NULL.
BIN = ("CASE WHEN st.{c} > 0 THEN '{c}' || max(0, min(15,"
       " cast((log10(st.{c}) + 4) * 4 AS int))) ELSE '{c}z' END")
AXES = (("src", "coalesce(i.source, '?')", "sqrt"),
        ("pal", "'c' || min(15, cast(log2(max(2, coalesce(i.true_colors,"
                " i.n_colors, 2))) AS int))", "sqrt"),
        ("bdi", BIN.format(c="dither"), "flat"),
        ("baa", BIN.format(c="aa"), "flat"),
        ("prb", "coalesce('p' || cast(pr.conf * 10 AS int), 'p?')", "flat"))
# The hash prefilter. The draw only ever serves QUEUE_N rows and orders by the
# same hash inside a cell anyway, so taking a fifth of the corpus costs nothing
# and is 5x off the five window sorts: 3.8s against 19s.
SLICE = 200000
# The hand-written override, read at the front of the attributes deck:
# `<image id><tab><attribute>` per line, in the order they are to be asked.
# `#` starts a comment. Set PAD_WORKLIST to point somewhere else.
WORKLIST = Path(os.environ.get("PAD_WORKLIST")
                or dbmod.DB_PATH.parent / "worklist.tsv")


@lru_cache(maxsize=4)
def _worklist(stamp):
    """The file parsed, keyed by (mtime, size) so an edit is picked up.

    `stamp is None` means there is no file, which is the normal state and not
    an error."""
    out = {}
    if stamp is None:
        return out
    for line in WORKLIST.read_text().splitlines():
        bits = line.split("#")[0].split()
        # a line naming an attribute nothing asks is skipped rather than
        # raised: the file is written by hand and by one-liners, and a typo
        # must not take the whole deck down mid-session.
        if len(bits) == 2 and bits[0].isdigit() and bits[1] in facets.ASKED:
            out.setdefault(int(bits[0]), []).append(bits[1])
    return out


def worklist():
    """{image_id: [attr, ...]} to ask first, in file order.

    The draw is a stratified sample over a million rows and a quota has no way
    to express "these 183, this question, now" - which is the one thing a
    person picking rows out by hand always wants. So the deck reads a list
    instead of growing a branch: the `edges@v2` images whose question changed
    under them (docs/measured/attributes.md § 14ap) are a file, and the next re-ask is
    another file rather than another special case in the SQL.

    Re-read whenever it changes, because a session runs for hours and whatever
    produced the list may write it again. Nothing has to remove a finished row:
    an entry drops out as soon as its attribute has an answer, so a spent list
    is an empty override rather than a stale one.
    """
    return _worklist(worklist_stamp())


def worklist_stamp():
    """The file's identity, or None. Also `label_queue`'s cache key: the draw
    is memoised per (mode, focus) and the head is computed inside it, so
    without this an edit is invisible until the cached 400 run short - which is
    hours, and the docstring above promises the opposite."""
    try:
        st = WORKLIST.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def worklist_head(focus=None):
    """The override's ids that still have a question left, in file order."""
    wl = worklist()
    if not wl:
        return []
    ph = ",".join(str(i) for i in wl)
    held = {}
    # live rows only, and their answers in one pass: a retired or mistyped id
    # would otherwise sit at the head of every fetch for the rest of the
    # session, handing back one card fewer each time and nothing to say why.
    for r in q(f"SELECT i.id, a.attr FROM images i LEFT JOIN attributes a"
               f" ON a.image_id = i.id WHERE i.id IN ({ph})"):
        held.setdefault(r[0], set()).add(r[1])
    # `held` is keyed by every id the join found, so its keys are the live
    # ones: a retired id has no row and must be dropped, not treated as an
    # image holding no answers. It read as the latter, and 6 rejects out of the
    # first list sat at the head of every fetch handing back one card fewer.
    return [i for i, attrs in wl.items() if i in held
            and any(a not in held[i] for a in attrs
                    if not focus or a == focus)]


# ids with nothing left to ask about, answered in this process. label_queue()
# is one 1.5M-row scan, so it is cached for the process and this is what keeps
# the cached list honest. It is *not* "answered once": a card settles one
# question, and an image with four left has to come back or the queue would
# empty itself after one keystroke per image.
JUDGED = set()


# Where entry 13's review queue starts. `notpix.FLOOR` (+0.049) is documented
# as a floor under any rule and catches 17% of real negatives; r/PixelArt sits
# at p50 -0.045 / p95 +0.002, so a queue at 0.000 catches 77% of them while
# flagging 6% of that source (docs/measured/embedder.md § 4e). It is a review queue and
# not a cutoff: what comes back from it is the precision the cutoff needs.
NOTPIX_QUEUE = 0.0


ROUND_AT = 0.0


def suspects_round():
    """An answered-out suspects deck deals its next round (TODO entry 43).

    Through gpu-job.sh rather than as a child: this server lives in its own
    scope, and `restart-browse.sh` would take a round down with it. The round
    locks and re-checks for unanswered cards itself, so asking twice is
    harmless; the ten minutes only stop a crashing round being relaunched on
    every poll of an empty queue.
    """
    import subprocess
    import sys

    global ROUND_AT
    if time.time() - ROUND_AT < 600:
        return
    ROUND_AT = time.time()
    root = Path(__file__).parent.parent
    subprocess.Popen(
        [str(root / "gpu-job.sh"), "suspects-round", "taskset", "-c", "8-19", "env",
         "PAD_DEVICE=cpu", "OMP_NUM_THREADS=12", sys.executable, "-m", "pad", "suspects",
         "--round"], cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@lru_cache(maxsize=16)  # one entry per queue in the switch below, per focus
def label_queue(mode="subject", focus=None, stamp=None):
    """Unjudged image ids, in the § 2c draw order, round-robin over sources.

    The same deterministic hash the montage sampling used
    (docs/measured/README.md, "Growing the hand-labelled set"), so labels written here
    extend the existing 826 instead of forming a second sample with its own
    weighting.

    Judged means "somebody answered *every* question about it": the view asks
    one thing per card, so an image with a verdict on two of its five captions
    still has three questions left and has to come back. Only a `no` on
    `is_pixel_art` takes a row out for good - nothing is arguing about the
    captions on a photograph. The count is over caption verdicts against the
    caption count, plus `human_medium`; a tag question rides along on an image
    the other two brought back rather than holding it in the queue on its own.

    Restricted to images carrying a third caption beyond the two every image
    has: a verdict on a row whose only proposals are florence2 and wd-tagger
    scores nothing anyone is arguing about, and the qwen3-vl pass is filling
    that in as it runs. That is a bias towards the slices entry 0 has reached,
    and it is the point.

    mode="members" is the subject queue restricted to non-representative
    members of a variant family - entry 17's question, which cannot be asked
    of the ruler as drawn: 102 of the 866 `opus` rows are in a family at all
    and 5 are members (docs/measured/duplicates.md § 13d), and manufacturing the arm
    costs 0.96s a row. It is the same draw and the same questions, so what it
    collects pools with everything else entry 14 gathers; all it changes is
    where the labels land.

    mode="attrs" is not that draw at all: it is the facet answer key, drawn by
    the AXES deficit above, and everything it writes is a stratum row. It used
    to be five decks - the § 2c one plus `?q=<facet>` plus two score-first
    sub-decks - and they are one query now.

    Both are preceded by `worklist()`, if there is one: an explicit list of
    (image, attribute) the deck asks before it draws anything.

    `focus` is that draw narrowed to one attribute (`?q=attrs&focus=edges`),
    which is the single-attribute deck back without a second query: the
    candidates become the rows lacking *that* answer, and the spend term counts
    *that* attribute's answers. Pooling was wrong the moment a column was
    short: an image answered on `dither` paid off its `edges` cell too, so the
    deck read a starved neighbourhood as fed and served it nothing.

    mode="notpix" is the other queue: worst-scoring first from `stats.notpix`,
    for entry 13. Deliberately *not* the § 2c draw - it is a different question
    ("is this pixel art at all", one `n` keystroke) asked of a deliberately
    biased sample, and mixing the two would poison the subject ruler with 400
    photographs. The third-caption restriction goes for the same reason:
    nothing in this queue is arguing about a caption.
    """
    if mode == "attrs":
        # The SEEN attributes' answer key (facets.ASKED), drawn by the deficit
        # over AXES above rather than by the § 2c hash. The hash draw is still
        # in here - it is the within-cell order - but the cells decide what gets
        # asked, because the § 2c draw is round-robin over `source` and that
        # spent 87% of the corpus's entitlement on 13% of it (§ 14au).
        #
        # **Every label this deck writes is a stratum row.** So was every label
        # the score-first and balanced sub-decks wrote; what changes is that
        # there is no unstratified deck left to pool with, and a corpus number
        # off these answers is the per-cell rate reweighted by the corpus
        # histogram, never the raw count. All five axes are stored columns, so
        # the stratum stays exactly reconstructible - that is the whole reason
        # the draw is allowed to be this opinionated.
        #
        # The four facets share one draw and one set of cells: the card asks
        # every question the image still lacks, because the cost of a label is
        # the decode and the look and not the keystroke, so their coverage moves
        # together and a per-attribute axis would buy resolution nothing spends.
        #
        # Three exclusions the subject ruler does not need: whole sheets, which
        # are provenance rather than a training unit and have no viewpoint of
        # their own; known non-pixel-art, which nothing here is arguing about;
        # and family members, because a recolour inherits its representative's
        # answers the way `variants.SHARED` already works.
        #
        # `notpix < 0` is the bottom 90% of that score: "anti-aliased" is
        # trivially true of a photograph, and 5 of the 12 first anti-aliased
        # answers were >20k colours. The gate takes 14% -> 5% unclear on `edges`
        # for 18% of the rows, and is deliberately not the is_pixel_art verdict,
        # which exists for 75 images.
        # One attribute or all four, in the two places the draw asks about
        # them: what counts as unanswered, and what counts as spent.
        only = f"'{focus}'" if focus else facets.ask_sql()
        cols = ", ".join(f"{e} {k}" for k, e, _ in AXES)
        frm = ("  FROM images i LEFT JOIN stats st ON st.image_id = i.id"
               "  LEFT JOIN image_probes pr ON pr.image_id = i.id"
               "   AND pr.attr = 'outline'")
        cand = (
            f"SELECT i.id id, {cols}{frm}"
            "  LEFT JOIN (SELECT image_id, count(*) n FROM attributes"
            f"              WHERE attr IN ({only}) GROUP BY 1) a"
            "         ON a.image_id = i.id"
            " WHERE i.clean_path IS NOT NULL AND coalesce(i.sheet, 0) <= 0"
            "   AND coalesce(st.notpix, 1) < 0.0"
            f"  AND {variants.not_inherited('i')}"
            # ...minus what this row's group already answers (facets.SETTLED):
            # under a focus that is `0 < 1 - 1`, which drops the group from the
            # deck outright. An image of a settled group that carries a *hand*
            # answer to the settled attribute loses one question early, because
            # this counts it twice - 44 rows of 248,798, against a second count
            # subquery in a CTE referenced sixteen times.
            f"  AND coalesce(a.n, 0) < {1 if focus else len(facets.ASKED)}"
            f"      - ({facets.settled_sql('i.source', focus)})"
            "   AND NOT EXISTS (SELECT 1 FROM verdicts v WHERE v.image_id = i.id"
            "                    AND v.model = 'is_pixel_art' AND v.ok = 0)"
            f"  AND (i.id * 2654435761) % 1000003 < {SLICE}")
        lab = (f"SELECT i.id id, {cols}{frm}"
               "  JOIN attributes a ON a.image_id = i.id"
               f" WHERE a.attr IN ({only}) AND a.value <> 'unclear'")
        # MATERIALIZED is load-bearing: `cand` is referenced sixteen times and
        # sqlite re-runs the whole scan for each reference without it, which is
        # 3.8s against minutes.
        cte = [f"cand AS MATERIALIZED ({cand})", f"lab AS MATERIALIZED ({lab})"]
        for k, _, w in AXES:
            e = "sqrt(count(*))" if w == "sqrt" else "1.0"
            cte += [f"q_{k} AS (SELECT {k} c, {e} e FROM cand GROUP BY 1)",
                    f"t_{k} AS (SELECT sum(e) s FROM q_{k})",
                    f"l_{k} AS (SELECT {k} c, count(*) n FROM lab GROUP BY 1)"]
        # `+ row_number()` is what keeps a cell level *within* one deck: on the
        # stored count alone every empty cell ties and the hash then serves them
        # in proportion to cell size, which is the unbiased draw again with
        # extra steps.
        need = " + ".join(
            f"(coalesce(l_{k}.n, 0) + row_number() OVER (PARTITION BY c.{k}"
            f"   ORDER BY (c.id * 2654435761) % 1000003)) * t_{k}.s / q_{k}.e"
            for k, _, _ in AXES)
        joins = "".join(f" JOIN q_{k} ON q_{k}.c = c.{k} JOIN t_{k}"
                        f" LEFT JOIN l_{k} ON l_{k}.c = c.{k}" for k, _, _ in AXES)
        # the override first, the draw behind it. Not merged into the SQL: a
        # hand-picked row has no business competing with a quota, and keeping
        # the list out of the query is what lets it be a file somebody edits
        # while the deck is open.
        head = worklist_head(focus)
        drawn = [r[0] for r in q(
            "SELECT id FROM (WITH " + ", ".join(cte)
            + f" SELECT id, {need} k FROM cand c{joins}) ORDER BY k LIMIT ?",
            (QUEUE_N,))]
        return head + [i for i in drawn if i not in set(head)]
    if mode == "tags":
        # the tag count is read out of wd-tagger's own comma list rather than
        # from a table of tags, because there is no such table: the chips have
        # always split that one caption. Comparing it against the `tag:%`
        # verdict count is what "has a tag left to judge" means, and it is a
        # scalar per row instead of a split-and-compare in Python over 400 rows.
        return [r[0] for r in q(
            "WITH t AS (SELECT image_id, length(x) - length(replace(x, ',', '')) + 1 n"
            "             FROM (SELECT image_id, trim(text, ' ,') x FROM captions"
            "                    WHERE model = 'wd-tagger') WHERE x <> '')"
            " SELECT i.id FROM images i JOIN t ON t.image_id = i.id"
            " WHERE i.clean_path IS NOT NULL"
            "   AND (SELECT count(*) FROM verdicts v WHERE v.image_id = i.id"
            "         AND v.model LIKE 'tag:%') < t.n"
            "   AND NOT EXISTS (SELECT 1 FROM verdicts v WHERE v.image_id = i.id"
            "                    AND v.model = 'is_pixel_art' AND v.ok = 0)"
            # the same § 2c draw as every other queue here, so per-tag precision
            # measured from this deck pools with the 450 verdicts entry 14's
            # labelling already produced as a side effect.
            " ORDER BY (i.id * 2654435761) % 1000003 LIMIT ?", (QUEUE_N,))]
    if mode == "rejectlike":
        # entry 35: `pad reject-like`'s ranking, closest to a manual reject
        # first, minus what has an answer. Not a sample and not meant to be one:
        # the yardstick is precision at the top of exactly this order, so the
        # deck serves it in that order and nothing else.
        return [r[0] for r in q(
            "SELECT p.image_id FROM image_probes p JOIN images i ON i.id = p.image_id"
            " WHERE p.attr = 'reject_like' AND NOT EXISTS (SELECT 1 FROM verdicts v"
            "   WHERE v.image_id = p.image_id AND v.model = 'reject_like')"
            " ORDER BY p.conf DESC LIMIT ?", (QUEUE_N,))]
    if mode == "suspects":
        # every round and `--certify` cohort, in the shuffled order each wrote
        # as `conf`; an image in two cohorts is one card, because one verdict
        # answers all of them
        ids = [r[0] for r in q(
            "SELECT p.image_id FROM image_probes p JOIN images i ON i.id = p.image_id"
            " WHERE ((p.attr = 'reject_suspect' OR p.attr LIKE 'certify:%')"
            "   AND NOT EXISTS (SELECT 1 FROM verdicts v"
            "     WHERE v.image_id = p.image_id AND v.model = 'reject_suspect'))"
            # an old keep asked again (`suspects.draw_reask`), shuffled in by
            # its conf: a person asked for a few per session, not their own deck
            "  OR (p.attr = 'reject_suspect:again' AND NOT EXISTS (SELECT 1 FROM verdicts v"
            "     WHERE v.image_id = p.image_id AND v.model = 'reject_suspect:again'))"
            " GROUP BY p.image_id ORDER BY min(p.conf) LIMIT ?", (QUEUE_N,))]
        if not ids:
            suspects_round()
        return ids
    if mode == "again":
        # the self-agreement deck's re-dealt cards (§ 14cw). No join to `images`: most of them were
        # rejected the first time, so their image is retired and lives on as a
        # snapshot path in `rejects` (`again_details`)
        return [r[0] for r in q(
            "SELECT p.image_id FROM image_probes p WHERE p.attr = 'reject_suspect:again'"
            " AND NOT EXISTS (SELECT 1 FROM verdicts v WHERE v.image_id = p.image_id"
            "   AND v.model = 'reject_suspect:again') ORDER BY p.conf LIMIT ?", (QUEUE_N,))]
    if mode == "holdout":
        # the model search's test deck: fresh images, so live ones only
        return [r[0] for r in q(
            "SELECT p.image_id FROM image_probes p JOIN images i ON i.id = p.image_id"
            " WHERE p.attr = 'reject_suspect:holdout' AND NOT EXISTS (SELECT 1 FROM verdicts v"
            "   WHERE v.image_id = p.image_id AND v.model = 'reject_suspect:holdout')"
            " ORDER BY p.conf LIMIT ?", (QUEUE_N,))]
    if mode == "notpix":
        return [r[0] for r in q(
            "SELECT s.image_id FROM stats s JOIN images i ON i.id = s.image_id"
            " WHERE s.notpix >= ? AND i.clean_path IS NOT NULL AND NOT EXISTS"
            "   (SELECT 1 FROM verdicts v WHERE v.image_id = s.image_id"
            "     AND v.model = 'is_pixel_art')"
            " ORDER BY s.notpix DESC LIMIT ?", (NOTPIX_QUEUE, QUEUE_N))]
    return [r[0] for r in q(
        "WITH multi AS (SELECT image_id, count(*) n FROM captions"
        "                WHERE model NOT LIKE 'gt-%'"
        "                GROUP BY image_id HAVING count(*) >= 3),"
        "     ans AS (SELECT image_id, count(*) n, sum(ok) ok FROM verdicts"
        "              WHERE model NOT LIKE 'tag:%' AND model <> 'is_pixel_art'"
        "                AND model NOT LIKE '%:notpix'"
        "              GROUP BY image_id),"
        # every verdict, tags included: a card answered is a card answered, and
        # the point of `warm` is not to show the image again today
        "     seen AS (SELECT image_id, max(at) at FROM verdicts GROUP BY image_id),"
        "     cand AS (SELECT i.id, coalesce(s.at, 0) > ?1 warm,"
        "                     ROW_NUMBER() OVER (PARTITION BY i.source"
        "                       ORDER BY (i.id * 2654435761) % 1000003) rn"
        "                FROM images i JOIN multi m ON m.image_id = i.id"
        "                LEFT JOIN ans a ON a.image_id = i.id"
        "                LEFT JOIN seen s ON s.image_id = i.id"
        "               WHERE i.clean_path IS NOT NULL"
        + ("" if mode != "members" else f" AND {variants.member('i')}") +
        "                 AND (coalesce(a.n, 0) < m.n OR i.human_medium IS NULL"
        # every proposal called wrong and no typed subject is an image with no
        # label at all - the one thing this queue must not leave behind. The
        # correlated EXISTS is reached only for that handful (a.ok = 0 is false
        # the moment any caption was accepted), so it costs nothing per row.
        "                      OR (a.ok = 0 AND NOT EXISTS"
        "                          (SELECT 1 FROM captions c WHERE c.image_id = i.id"
        "                            AND c.model = 'gt-human')))"
        "                 AND NOT EXISTS"
        "                     (SELECT 1 FROM verdicts v WHERE v.image_id = i.id"
        "                       AND v.model = 'is_pixel_art' AND v.ok = 0))"
        # answered-today last. An image needs several visits to be done, but
        # the draw order is stable, so the ones just answered sat at the head of
        # the next queue too: a reload replayed the deck that was just judged,
        # only asking the other half of it. A day is long enough that a repeat
        # is a fresh look rather than the same card again.
        " SELECT id FROM cand ORDER BY warm, rn, id LIMIT ?2",
        (time.time() - 86400, QUEUE_N))]


def mode_of(q):
    """A `?q=` value as a deck name, defaulting to the subject queue. Unknown
    names are not 404s and not their own deck: `?q=dither` outlived its sub-deck
    and went on serving a differently-drawn queue under a name nothing here
    recognised. Takes the string rather than `args` so it stays out of the
    reachability walk, which reads every function taking `args` as a view."""
    return q if q in MODES else "subject"


def focus_of(name):
    """`?focus=` as an attribute name, or None for the joint draw.

    Checked against `facets.ASKED` rather than trusted: it is interpolated into
    the deck's SQL (an `attr LIKE` and two `IN` lists), which a bound parameter
    cannot do inside a CTE built by name.
    """
    return name if name in facets.ASKED else None


def focus_need(focus, until):
    """What the override is waiting for: {attr, value, target, have, met}.

    A *per-value* target, because the shortage is a class and not a total:
    `edges` holds 67 `hard pixels` against 6 `anti-aliased`, so "300 more edges
    answers" would spend most of them re-confirming the majority class
    (docs/measured/attributes.md § 14al). `until=anti-aliased:100` says what the deck is
    actually for, and the moment it is met the focus lapses and the joint draw
    comes back on its own - an override nobody remembers to switch off is the
    stratification quietly disabled.

    No `until`, or one naming a value this attribute does not have, is a focus
    with no end but the control that set it. Not an error: `?focus=edges` alone
    is the single-attribute deck, which is the other half of what this is for.
    """
    if not focus:
        return None
    value, _, n = (until or "").rpartition(":")
    out = {"attr": focus, "value": None, "target": 0, "have": 0, "met": False}
    if value not in facets.values(focus) or not n.isdigit():
        return out
    have = q("SELECT count(*) FROM attributes WHERE attr = ? AND value = ?",
             (focus, value))[0][0]
    return {**out, "value": value, "target": int(n), "have": have,
            "met": have >= int(n)}


def label_focus(focus, until):
    """(effective focus, what it is waiting for) for one request.

    Takes the two strings rather than `args` for `mode_of`'s reason: a function
    taking `args` is a view to the reachability walk, and this one renders
    nothing. `label_view` is what puts both controls in the filter bar.
    """
    need = focus_need(focus_of(focus), until)
    return (None if not need or need["met"] else need["attr"]), need


def label_items(n=10, skip=(), mode="subject", focus=None):
    """The next `n` images to judge, with every proposal about each."""
    def take():
        return [i for i in label_queue(mode, focus, worklist_stamp())
                if i not in JUDGED and i not in HIDDEN and i not in skip][:n]
    ids = take()
    if len(ids) < n:                      # the cached list is spent
        label_queue.cache_clear()
        ids = take()
    if not ids and (fresh := label_queue(mode, focus, worklist_stamp())):
        # Every queue's SQL already excludes what has been answered, and joins
        # against `images` - a row `retire` actually moved is gone from there,
        # so an id still offered here cannot legitimately be in JUDGED or
        # HIDDEN either: both are this process's memory, and a reject-then-undo
        # (JUDGED) or a `retire_family` match that missed the byte-for-byte set
        # (HIDDEN) leaves an entry behind. The deck then reads "queue empty"
        # over a card it simply cannot see, and the suspects round refuses to
        # deal because `pending()` disagrees - wedged until someone restarts
        # the server, with nothing saying why (one card of v23's did, 2026-09-12).
        JUDGED.difference_update(fresh)
        HIDDEN.difference_update(fresh)
        ids = take()
    items = (again_details if mode == "again" else label_details)(ids)
    if mode == "suspects" and ids:
        # A re-ask rides in this deck but is answered as AGAIN: it must not
        # retire, and its verdict must not overwrite the first. Flagged here and
        # nowhere visible - the card renders as any fresh one, or it is not blind.
        ph = ",".join("?" * len(ids))
        again = {r[0] for r in q(
            "SELECT p.image_id FROM image_probes p WHERE p.attr = 'reject_suspect:again'"
            f" AND p.image_id IN ({ph}) AND NOT EXISTS (SELECT 1 FROM verdicts v"
            "   WHERE v.image_id = p.image_id AND v.model = 'reject_suspect:again')", ids)}
        for it in items:
            it["again"] = it["id"] in again
    return items


def again_details(ids):
    """The re-dealt cards, built the same way whether the image is live or
    retired. A card that renders differently once its image is gone - no
    cleaned file, a 404 size, a different route - tells the person what they
    answered the first time, and the second look is then not blind."""
    if not ids:
        return []
    ph = ",".join("?" * len(ids))
    snap = {i: (json.loads(v), src) for i, v, src in q(
        "SELECT p.image_id, p.value, coalesce(i.source, r.source) FROM image_probes p"
        " LEFT JOIN images i ON i.id = p.image_id"
        " LEFT JOIN rejects r ON r.path = json_extract(p.value, '$.path')"
        f" WHERE p.attr = 'reject_suspect:again' AND p.image_id IN ({ph})", ids)}
    return [{"id": i, "source": snap[i][1] or "", "size": "", "props": [], "tags": [],
             "medium": None, "attrs": {}, "settled": [], "task": [], "answered": {},
             "gt": False, "path": snap[i][0].get("path"), "like": None}
            for i in ids if i in snap]


def label_details(ids):
    """Everything the /label view shows about `ids`, in that order."""
    if not ids:
        return []
    ph = ",".join("?" * len(ids))
    caps = {}
    for c in q(f"SELECT image_id, model, text FROM captions"
               f" WHERE image_id IN ({ph}) AND model NOT LIKE 'gt-%'", ids):
        caps.setdefault(c[0], []).append((c[1], c[2]))
    # what the browser must not ask again. The queue hands back part-judged
    # images now, so this is what keeps a repeat on a *different* question.
    ans = {}
    for v in q(f"SELECT image_id, model, ok FROM verdicts WHERE image_id IN ({ph})",
               ids):
        ans.setdefault(v[0], {})[v[1]] = v[2]
    # the fourth question is only asked where every proposal was called wrong,
    # so the browser needs the verdicts themselves, not just which models have
    # one - and it must not ask twice for a subject already typed.
    gt = {r[0] for r in q(f"SELECT image_id FROM captions WHERE model = 'gt-human'"
                          f" AND image_id IN ({ph})", ids)}
    wl = worklist()
    attrs_held = {}
    for a in q(f"SELECT image_id, attr, value FROM attributes"
               f" WHERE image_id IN ({ph})", ids):
        attrs_held.setdefault(a[0], {})[a[1]] = a[2]
    # the reject each candidate sits closest to, served by /r, which only
    # hands out paths `rejects` names - so a probe row cannot choose a file
    like = {r[0]: {"src": "/r?size=512&path=" + urllib.parse.quote(r[1], safe=""),
                   "cos": r[2]}
            for r in q(f"SELECT image_id, value, conf FROM image_probes"
                       f" WHERE attr = 'reject_like' AND image_id IN ({ph})", ids)}
    items = []
    for r in q(f"SELECT id, path, source, width, height, native_w, native_h, meta,"
               f" artist_text, human_medium FROM images WHERE id IN ({ph})", ids):
        meta = json.loads(r["meta"] or "{}")
        title = r["artist_text"] or meta.get("title") or ""
        props = caps.get(r["id"], []) + ([("title", title)] if title.strip() else [])
        props.sort(key=lambda p: (PROPOSERS.index(p[0]) if p[0] in PROPOSERS
                                  else len(PROPOSERS), p[0]))
        # two sources that wrote the same words are one thing to read and one
        # decision: most scrapers stamp `description` with the title verbatim
        # (§ 7), and `dataset` is often that same string again. The verdict
        # still lands on every model behind the line.
        seen = {}
        for m, t in props:
            seen.setdefault(" ".join(t.lower().split()), []).append((m, t))
        # wd-tagger's line is a comma list, and it stays in `props` as a line
        # as well as coming back split: the two are different questions. The
        # line asks "does this name the subject", which is what bench.verdicts
        # scores; the chips ask which individual tags are wrong, which is the
        # per-tag precision entry 12 wants and could otherwise only get by
        # re-running the tagger for confidences (~3h of card).
        tags = [t.strip() for t in
                dict(caps.get(r["id"], [])).get("wd-tagger", "").split(",")]
        items.append({
            "id": r["id"], "source": r["source"],
            "size": f'{r["native_w"] or r["width"]}x{r["native_h"] or r["height"]}',
            "props": [{"models": [m for m, _ in g], "text": g[0][1]}
                      for g in seen.values()],
            "tags": [t for t in tags if t],
            "medium": r["human_medium"],
            "attrs": attrs_held.get(r["id"], {}),
            # not merged into `attrs`: a settled answer is the group's, not this
            # image's, and an explicit worklist entry still gets asked.
            "settled": facets.settled(r["source"]),
            # what the override asked for about this image, if anything: the
            # card asks that and skips the shuffle over what is missing.
            "task": wl.get(r["id"], []),
            "answered": ans.get(r["id"], {}),
            "gt": r["id"] in gt,
            # a rejected card's undo re-adds this file, under a new id
            "path": r["path"],
            "like": like.get(r["id"]),
        })
    # the id order of the IN clause is not the queue order, and the queue order
    # is the sample
    items.sort(key=lambda it: ids.index(it["id"]))
    return items


def reject_like_save(id_, keep, now, model="reject_like", notpix=False, retire=True):
    """Entry 35's one answer: keep, or reject into `rejects`.

    Both directions are a verdict row, because precision needs its denominator;
    and a reject is the real `reject_image`, not a flag - the deck is the grid's
    reject button with a keep beside it. The verdict stays under the id the
    image had, which `retire` deliberately leaves alone, so the rank and the
    answer outlive the retirement they caused (`notpix.reject_precision`).
    """
    with writer() as db:
        db.execute("INSERT OR REPLACE INTO verdicts(image_id, model, ok, at)"
                   " VALUES (?, ?, ?, ?)", (id_, model, int(keep), now))
        # Not `is_pixel_art`: that verdict is a "stop asking" flag - the subject
        # and tags queues both exclude an image that holds it with ok = 0 - and
        # these are kept precisely because they are worth labelling. Its own
        # name records the category and changes nothing that already reads.
        if notpix:
            db.execute("INSERT OR REPLACE INTO verdicts(image_id, model, ok, at)"
                       " VALUES (?, ?, 0, ?)", (id_, model + ":notpix", now))
        db.commit()
    if not keep and retire:
        reject_image(id_)
    JUDGED.add(id_)
    return True


def reject_like_undo(id_, path, attr="reject_like"):
    """Take back a keep, or put a rejected image back. Returns its id now.

    A reject went through `retire_family`, so undoing one is `ingest.restore`
    of that path, its byte copies and its recolours, each under a new id.
    The candidate row and the verdict are keyed by the old id: the probe row
    moves to the new one and the verdict goes, so the card comes back
    unanswered and the page asks for it under the id it has now.
    """
    with writer() as db:
        db.execute("DELETE FROM verdicts WHERE image_id=? AND model=?", (id_, attr))
        db.commit()
        if path and not db.execute("SELECT 1 FROM images WHERE id=?", (id_,)).fetchone():
            for p, new in ingest.restore(db, MANUAL, path=path, copies=True):
                if new and p == path:
                    db.execute("UPDATE image_probes SET image_id=? WHERE image_id=?"
                               " AND attr=?", (new, id_, attr))
                    db.commit()
                    HIDDEN.discard(id_)
                    id_ = new
    JUDGED.discard(id_)
    return id_


def label_save(d):
    """Write one image's verdicts (and the typed subject, when there is one)."""
    id_, now = int(d["id"]), time.time()
    if d.get("mode") == "rejectlike":
        return reject_like_save(id_, bool(d.get("keep")), now,
                                notpix=bool(d.get("notpix")))
    if d.get("mode") == "suspects":
        return reject_like_save(id_, bool(d.get("keep")), now, "reject_suspect",
                                bool(d.get("notpix")))
    if d.get("mode") == "again":
        # a measurement, never an action: see suspects.AGAIN
        return reject_like_save(id_, bool(d.get("keep")), now, "reject_suspect:again",
                                bool(d.get("notpix")), retire=False)
    if d.get("mode") == "holdout":
        return reject_like_save(id_, bool(d.get("keep")), now, "reject_suspect:holdout",
                                bool(d.get("notpix")))
    with writer() as db:
        wrong = set(d.get("wrong") or [])
        # one value per image, not a verdict per class: "what is this" has one
        # answer. It also settles is_pixel_art below, so the two cannot disagree.
        klass = d.get("medium")
        if klass:
            db.execute("UPDATE images SET human_medium=? WHERE id=?", (klass, id_))
        if d.get("attr"):
            # one row per (image, attribute); re-answering overwrites, which is
            # what `undo` and a corrected answer both need.
            db.execute("INSERT OR REPLACE INTO attributes(image_id, attr, value, at)"
                       " VALUES (?,?,?,?)", (id_, d["attr"], d["value"], now))
            # `writer()` is contextlib.closing, not a transaction: it closes the
            # connection and never commits, so an early return out of this block
            # is a save that answers 200 and writes nothing. It did, once.
            db.commit()
            # ...and the early return also skips the JUDGED bookkeeping at the
            # bottom, which is what keeps the 400-id cached queue honest. Without
            # it `label_items` never sees the list run short, never clears the
            # cache, and hands back the same twelve answered images forever: the
            # deck reads "queue empty" after about one image's worth of cards,
            # with 400k left to ask about.
            # the facet deck asks every question the image lacks, so its card
            # is done only when all of them are answered. When a deck asked one
            # attribute this had to be special-cased or the 400-id cached queue
            # handed the same twelve images back forever - the bug the comment
            # above is about, arriving by another door.
            # ...and under a focus the card *is* the image: the deck only
            # serves rows lacking that one attribute, so an image still missing
            # the other three has nothing left to ask here. Judged by the
            # all-four rule it would stay out of JUDGED, the cached 400 would
            # never run short, and the same twelve images would come back -
            # the bug above, arriving by a third door.
            held = {r[0] for r in db.execute(
                "SELECT attr FROM attributes WHERE image_id=?", (id_,))}
            task = worklist().get(id_)
            # a settled attribute is never asked, so it can never be held:
            # counting it as outstanding leaves the row out of JUDGED forever
            # and the cached 400 hands back the same twelve images - the bug the
            # comments above are about, arriving by a fourth door.
            src = db.execute("SELECT source FROM images WHERE id=?",
                             (id_,)).fetchone()
            need = len(facets.ASKED) - len(facets.settled(src[0] if src else ""))
            done = (all(a in held for a in task) if task
                    else bool(d.get("focus"))
                    or len(held & set(facets.ASKED)) >= need)
            JUDGED.add(id_) if done else JUDGED.discard(id_)
            return True
        if d.get("mode") == "notpix":
            # one verdict and only one. `enter` here means "yes, this is pixel art"
            # rather than "those captions are right": the review band is drawn
            # worst-score-first and a caption verdict from it would go straight
            # into the ruler entry 14 is building out of a sample chosen to be
            # unrepresentative. Both directions are written because precision needs
            # a denominator, not just the negatives.
            rows = [(id_, "is_pixel_art",
                     0 if (d.get("notpix") or (klass and klass != "pixel art")) else 1,
                     now)]
        else:
            rows = [(id_, m, 0 if m in wrong else 1, now) for m in (d.get("shown") or [])]
            # untouched is right, which is the whole reason the chips are cheap to
            # work: a tag row costs a tap only when the tagger is wrong. Written
            # only from the subject queue - the notpix band is drawn worst-score
            # first, so asserting a photograph's twelve tags correct because nobody
            # tapped them would be inventing a precision number, not measuring one.
            badtags = set(d.get("badtags") or [])
            rows += [(id_, "tag:" + t, 0 if t in badtags else 1, now)
                     for t in (d.get("tags") or [])]
            if d.get("notpix") or (klass and klass != "pixel art"):
                rows.append((id_, "is_pixel_art", 0, now))
            elif klass:
                rows.append((id_, "is_pixel_art", 1, now))
        db.executemany("INSERT OR REPLACE INTO verdicts(image_id, model, ok, at)"
                       " VALUES (?,?,?,?)", rows)
        text = (d.get("text") or "").strip()
        if text:
            db.execute("INSERT OR REPLACE INTO captions(image_id, model, text, created_at)"
                       " VALUES (?, 'gt-human', ?, ?)", (id_, text, now))
        db.commit()
        # the same predicate label_queue() selects on, asked of one row
        done = db.execute(
            "SELECT (SELECT count(*) FROM verdicts WHERE image_id=?1"
            "         AND model NOT LIKE 'tag:%' AND model <> 'is_pixel_art'"
            # `<model>:notpix` rides along with a keep and is not a caption
            # answered: counting it would halve the captions these images owe
            # the ruler, and they are kept precisely to go on labelling them.
            "         AND model NOT LIKE '%:notpix')"
            "       >= (SELECT count(*) FROM captions WHERE image_id=?1"
            "            AND model NOT LIKE 'gt-%')"
            "   AND (SELECT human_medium FROM images WHERE id=?1) IS NOT NULL"
            "   AND (coalesce((SELECT sum(ok) FROM verdicts WHERE image_id=?1"
            "                   AND model NOT LIKE 'tag:%'"
            "                   AND model NOT LIKE '%:notpix'"
            "                   AND model <> 'is_pixel_art'), 1) > 0"
            "     OR EXISTS (SELECT 1 FROM captions WHERE image_id=?1"
            "                 AND model = 'gt-human'))",
            (id_,)).fetchone()[0]
        # the tags deck writes no caption verdict, so `done` above is false for
        # every one of its cards. Its own predicate is the one label_queue()
        # selects on - no tag left unjudged - and without it the 400-id cache
        # never sees the list run short. See the attribute branch above for the
        # shape of that bug.
        if d.get("mode") == "tags":
            done = (db.execute(
                "SELECT (SELECT length(trim(text, ' ,'))"
                "         - length(replace(trim(text, ' ,'), ',', '')) + 1"
                "         FROM captions WHERE image_id=?1 AND model='wd-tagger')"
                "       - (SELECT count(*) FROM verdicts WHERE image_id=?1"
                "           AND model LIKE 'tag:%')", (id_,)).fetchone()[0] or 0) <= 0
        JUDGED.add(id_) if (done or d.get("mode") == "notpix") else JUDGED.discard(id_)
        return True


def label_undo(id_, models=None, path=None):
    """Take back one answer - or, with no models named, everything about it.

    One card writes one verdict now, so undo has to be that narrow: undoing an
    image wholesale would silently discard the four answers given before it.
    """
    if models in (["reject_like"], ["reject_suspect"], ["reject_suspect:holdout"]):
        return reject_like_undo(id_, path, models[0])
    with writer() as db:
        if models:
            ph = ",".join("?" * len(models))
            db.execute(f"DELETE FROM verdicts WHERE image_id=? AND model IN ({ph})",
                       [id_, *models])
            if "gt-human" in models:      # the typed subject is a caption row
                db.execute("DELETE FROM captions WHERE image_id=? AND model='gt-human'",
                           (id_,))
            if "is_pixel_art" in models:
                db.execute("UPDATE images SET human_medium=NULL WHERE id=?", (id_,))
            # an attribute answer is not a verdict row; `written()` names it
            # "attr:<name>" so one undo path can carry both.
            for m in models:
                if m.startswith("attr:"):
                    db.execute("DELETE FROM attributes WHERE image_id=? AND attr=?",
                               (id_, m[5:]))
        else:
            db.execute("DELETE FROM verdicts WHERE image_id=?", (id_,))
            db.execute("DELETE FROM captions WHERE image_id=? AND model='gt-human'",
                       (id_,))
            db.execute("UPDATE images SET human_medium=NULL WHERE id=?", (id_,))
        db.commit()
    JUDGED.discard(int(id_))
    return True


# Entry 14's bar: the ruler is the limiting instrument at +/-0.035, which is the
# size of every difference this backlog argues about, and +/-0.022 is what
# roughly 2,000 verdicts buys. Read here rather than left to arithmetic on the
# page, because "how many more" is the only question a labelling session asks.
CI_TARGET = 0.022


def label_stats(focus=None, until="", mode="subject"):
    """The live tally: per-model human accuracy, and how much ruler exists.

    `focus`/`until` ride along so the override's progress updates on the same
    five-answer beat as everything else: "am I done yet" is the one question a
    session under a target asks, and it is a count, not a bench pass.
    """
    from . import bench
    db = dbmod.connect()
    n = db.execute("SELECT count(DISTINCT image_id) FROM verdicts").fetchone()[0]
    gt = db.execute("SELECT count(*) FROM captions WHERE model IN"
                    " ('gt-opus','gt-human')").fetchone()[0]
    from . import notpix, suspects
    return {"images": n, "gt": gt, "focus": focus_need(focus_of(focus), until),
            "worklist": len(worklist_head(label_focus(focus, until)[0])),
            "attrs": [{"attr": a, "value": v, "n": k} for a, v, k in db.execute(
                "SELECT attr, value, count(*) FROM attributes"
                " GROUP BY 1, 2 ORDER BY 1, 3 DESC")],
            # `left` is entry 14's "am I done yet", the same question /pairs
            # answers for its proved relations: at a fixed accuracy a Wald half-
            # width falls as 1/sqrt(n), so reaching CI_TARGET costs
            # n*(ci/target)^2 verdicts *of this model*. An estimate, and the
            # only kind available - the accuracy it is computed at is itself
            # what is being measured.
            "target": CI_TARGET,
            "models": [{"model": m, "acc": a, "ci": c, "n": k,
                        "left": max(0, math.ceil(k * (c / CI_TARGET) ** 2) - k)}
                       for m, a, c, k in bench.verdicts(db)],
            # entry 13's whole point: the precision of the notpix ranking at
            # each candidate cutoff, updating as the queue is worked.
            "notpix": [{"at": c, "n": k, "neg": g, "prec": pr}
                       for c, k, g, pr in notpix.precision(db)],
            # entry 35's: of the top k of the reject-like ranking, how many a
            # person rejected, with the exact interval. Only for that deck:
            # every deck polls this on its five-answer beat, and the query
            # scans `image_probes`, whose key leads with the image and not the
            # attribute, so the subject ruler would pay it thirty times a minute
            # for a table it never shows.
            "rejectlike": ([{"k": f"top {k}", "n": n, "neg": g, "lo": lo, "hi": hi}
                            for k, n, g, lo, hi in notpix.reject_precision(db)]
                           if mode == "rejectlike" else
                           # a pilot read per axis:side, not a certification
                           [{"k": s, "n": n, "neg": g, "lo": lo, "hi": hi}
                            for s, n, g, lo, hi in suspects.tally(db)]
                           if mode == "suspects" else []),
            # What `suspects.next_round` counts, which is not what the deck can
            # show: the round will not deal while this is above zero, so an
            # empty deck with a pending card is a stall and must say so.
            "pending": suspects.pending(db) if mode == "suspects" else 0,
            "again": ([{"k": s, "n": n, "agree": k, "lo": lo, "hi": hi, "kr": kr, "rk": rk}
                       for s, n, k, lo, hi, kr, rk in suspects.again_tally(db)]
                      if mode == "again" else []),
            # a count and never a rate: the rate is the test, read once at the end
            "holdout": (list(db.execute(
                "SELECT count(v.ok), count(*) FROM image_probes p LEFT JOIN verdicts v"
                " ON v.image_id = p.image_id AND v.model = p.attr"
                " WHERE p.attr = 'reject_suspect:holdout'").fetchone())
                        if mode == "holdout" else None),
            "tags": bench.tag_precision(db),
            "media": [{"medium": m, "n": k} for m, k in db.execute(
                "SELECT human_medium, count(*) FROM images WHERE human_medium"
                " IS NOT NULL GROUP BY 1 ORDER BY 2 DESC")]}


LABEL_JS = r"""
// One card is one question about one image: a caption to confirm, a tag to
// confirm, or the class chips. The rest of what is known about that image goes
// aside into `later` and is spliced back a few cards on, so an image is seen
// several times being asked something different. Twelve decisions on one card
// is what made a session cost more attention than it was worth.
let Q = [], later = [], cur = null, skipped = [], last = null,
    sess = 0, streak = 0, best = 0, t0 = 0, pre = new Image();
// What `suspects.pending` counts, refreshed by tally(). It starts at 0 rather
// than unknown on purpose: the first render happens before any stats have
// arrived, so the empty state must read as "done" until something says
// otherwise, and tally() re-renders it when the two disagree.
let PENDING = 0;
// which queue this page is working: 'subject' is the ruler entry 14 grows,
// 'notpix' is entry 13's review band. One view, because the keystrokes are
// the same ones and the phone is the same phone.
const QMODE = new URLSearchParams(location.search).get('q') || 'subject';

const $ = s => document.querySelector(s);
// which file the deck shows. The stages all read the cleaned image, so that is
// the default - but a repair that invented a palette is only visible against
// the original, and reaching it used to mean editing the url.
let useClean = true;
// ...except on a re-dealt card: a retired image has no cleaned file, so the
// toggle would show every first-time reject differently from every keep
const shotSrc = it => '/f/' + it.id + (useClean && QMODE !== 'again' ? '?clean=1' : '');
// #shot is a div with a background, not an <img>, and that is the whole fix for
// the loupe on Android Firefox: Gecko's long-tap menu is attached to the image
// element itself and honours neither `contextmenu` preventDefault nor
// `-webkit-touch-callout`, so it opened over the loupe every time. A background
// has no such affordance on any browser. The `<img>` survives off-screen, to
// prefetch and to report the natural size `drawn()` needs.
const CHK = 'repeating-conic-gradient(var(--chk1) 0 25%, var(--chk2) 0 50%)';
let nat = { w: 1, h: 1 };
const shotImg = new Image();
shotImg.onload = () => { nat = { w: shotImg.naturalWidth, h: shotImg.naturalHeight }; };
function setShot(src) {
  shotImg.src = src || '';
  $('#shot').style.backgroundImage = (src ? 'url("' + src + '"), ' : 'none, ') + CHK;
}
const esc = t => t.replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'}[c]));
const toast = m => { const t = $('#toast'); t.textContent = m; t.classList.add('on');
                     clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove('on'), 1600); };
const shuffle = a => a.sort(() => Math.random() - 0.5);

// Every question this image still has no verdict for. `answered` is what the
// server already holds, so a repeat never asks the same thing twice - not even
// across sessions, which is what lets the queue hand back a part-judged image.
function questions(it) {
  const a = it.answered, judged = p => p.models.some(m => m in a);
  // the notpix band asks one thing only: see label_save, a caption verdict
  // drawn worst-score-first would poison the subject ruler.
  if (QMODE === 'notpix')
    return [{ it: it, kind: 'medium' }];
  // entry 35's deck asks one thing: keep this, or reject it like the one beside it
  if (QMODE === 'rejectlike')
    return it.like ? [{ it: it, kind: 'junk' }] : [];
  // the suspects deck asks the same, with no reject beside it: the rules it
  // calibrates never see one either, and a reference image primes the answer
  if (QMODE === 'suspects' || QMODE === 'again' || QMODE === 'holdout')
    return [{ it: it, kind: 'junk' }];
  // an override card asks exactly what the list named about this image, and
  // nothing else - that is the whole point of naming it.
  if (QMODE === 'attrs' && it.task && it.task.length) {
    const left = it.task.filter(a => !(a in it.attrs));
    if (left.length) return left.map(a => ({ it: it, kind: 'attr', attr: a }));
  }
  // under a focus the deck asks one attribute and nothing else - that is what
  // "label only edges for a while" means, and the draw behind it only serves
  // rows missing that answer. The fallback is not decoration: when a target is
  // met mid-session the server drops the focus and starts sending joint-draw
  // rows, and a card asking a question this image already answered is a card
  // with nothing on it.
  if (QMODE === 'attrs' && FOCUS && !(FOCUS in it.attrs)
      && !it.settled.includes(FOCUS))
    return [{ it: it, kind: 'attr', attr: FOCUS }];
  // one card per attribute this image has no answer for. Shuffled so a session
  // is not four passes of the same question - the eye calibrates to a repeated
  // question and starts answering the last card rather than this image.
  if (QMODE === 'attrs')
    return shuffle(Object.keys(ASKED)
                     .filter(a => !(a in it.attrs) && !it.settled.includes(a)))
             .map(a => ({ it: it, kind: 'attr', attr: a }));
  // the tags deck asks tags and nothing else: it is a different draw from the
  // subject ruler (no three-caption requirement), so a caption verdict
  // collected here would not pool with it.
  if (QMODE === 'tags')
    return it.tags.filter(t => !('tag:' + t in a))
             .map(t => ({ it: it, kind: 'tag', t: t }));
  // the fourth question, and the only one that is typed: every proposal about
  // this image has been called wrong, so nothing on it says what it is. It is
  // asked *after* the caption cards, never instead of them - a subject typed
  // while some proposal is still unjudged is a guess about what the rest said.
  const allwrong = it.props.length && it.props.every(p => judged(p)
                     && p.models.every(m => a[m] === 0));
  const qs = shuffle([].concat(
    it.medium ? [] : [{ kind: 'medium' }],
    it.props.filter(p => !judged(p)).map(p => ({ kind: 'caption', p: p })),
    it.tags.filter(t => !('tag:' + t in a)).map(t => ({ kind: 'tag', t: t })),
    allwrong && !it.gt ? [{ kind: 'subject' }] : []));
  return qs.map(x => Object.assign({ it: it }, x));
}

async function fill() {
  if (Q.length > 3) return;
  const r = await fetch('/label/queue.json?n=12&q=' + QMODE + '&focus='
                        + encodeURIComponent(FOCUS || '') + '&until='
                        + encodeURIComponent(UNTIL)
                        + '&skip=' + skipped.join(','));
  const have = new Set(Q.concat(later).map(c => c.it.id));
  for (const it of await r.json()) {
    if (have.has(it.id)) continue;
    const qs = questions(it);
    if (qs.length) Q.push(qs.shift());
    later.push(...qs);
  }
  // the repeats, mixed into the deck rather than queued behind every new image
  // - but only once `later` is genuinely backed up. Splicing them in eagerly
  // put the same image back four or five cards on, which reads as a queue
  // stuck on one image however different the question is.
  // ...or whenever Q has run short, whatever `later` holds. With four cards an
  // image, twelve images is 12 in Q and 36 in `later` - under the 40 - so the
  // deck used to read "queue empty" with 36 cards parked and only a reload got
  // them back. `have` keeps fill() from fetching those images again, so nothing
  // else was ever going to move them.
  while (later.length && (later.length > 40 || Q.length < 4))
    Q.splice(1 + Math.floor(Math.random() * Q.length), 0,
             later.splice(Math.floor(Math.random() * later.length), 1)[0]);
  // render() is what reads Q[0], and commit() calls it *before* awaiting the
  // save - so a queue that drained to empty while a fetch was in flight showed
  // "queue empty" over a full deck, and stayed there until a reload.
  if (!cur && Q.length) render();
}

// label, the thing being asked about, who proposed it
const ASK = {
  caption: c => ['does this describe the image?',
                 '&ldquo;' + esc(c.p.text) + '&rdquo;', c.p.models.join(' &middot; ')],
  tag: c => ['is this tag right?', esc(c.t) + '?', 'wd-tagger'],
  medium: c => ['what is this image?', '', ''],
  attr: c => [ASKED[c.attr][0], '', c.attr],
  // the reject it resembles, beside the question: "junk like *that*?" is a
  // judgement a person makes in a glance, "junk?" in the abstract is not
  // A suspects card has no `like`, on purpose (see questions()).
  junk: c => c.it.like
    ? ['keep this image? &nbsp;<b>no</b> moves it to rejects',
       '<img class="likeref" alt="" src="' + c.it.like.src + '">',
       'the manual reject it sits closest to &middot; cos '
       + c.it.like.cos.toFixed(3)]
    : QMODE === 'again'
    ? ['keep this image? &nbsp;<b>no</b> is recorded; nothing moves', '', '']
    : ['keep this image? &nbsp;<b>no</b> moves it to rejects', '', ''],
  subject: c => ['every caption here was wrong &mdash; what is it?', '',
                 'a few words; this becomes the ground truth a future '
                 + 'captioner is scored against'],
};

// the two questions answered by yes or no; the other two carry their own answer
const isYesNo = c => c && (c.kind === 'caption' || c.kind === 'tag'
                           || c.kind === 'junk');

function render() {
  cur = Q[0];
  $('#classes').hidden = !cur || (cur.kind !== 'medium' && cur.kind !== 'attr');
  $('#write').hidden = !cur || cur.kind !== 'subject';
  document.querySelectorAll('.yesno').forEach(b => { b.hidden = !isYesNo(cur); });
  // row 0 is otherwise unconditional, and "not pixel art" is an answer only a
  // keep-or-reject card can take
  document.querySelectorAll('.junkonly').forEach(
    b => { b.hidden = !cur || cur.kind !== 'junk'; });
  if (!cur) {
    setShot(null);
    $('#ask').innerHTML = '<h3>queue empty</h3><p class="sub">' + (QMODE === 'rejectlike'
      ? 'Every candidate has an answer. <code>pad reject-like</code> ranks a fresh set.'
      : QMODE === 'suspects'
      ? (PENDING > 0
         ? PENDING + ' card' + (PENDING > 1 ? 's' : '') + ' still unanswered that this '
           + 'deck cannot see, so the next round will not deal. Reload once; if it '
           + 'persists, <code>./restart-browse.sh</code>.'
         : 'Every card has an answer, so the next round is being fitted on them and '
           + 'dealt - a few minutes. Reload then; <code>logs/pad-job-suspects-round.log</code> '
           + 'says where it is.')
      : QMODE === 'again'
      ? 'Every re-dealt card has its second answer. <code>pad suspects --again 200</code> '
        + 'deals more.'
      : QMODE === 'holdout'
      ? 'Every test card has an answer. The frozen model is scored on them once.'
      : QMODE === 'notpix'
      ? 'Nothing left scoring above the notpix review band.'
      : QMODE === 'attrs'
      ? (FOCUS ? 'Every family representative in the draw has been asked about '
                 + FOCUS + '. Clear the focus for the other three.'
               : 'Every family representative in the draw has all four answers.')
      : 'Nothing left that has a third caption to judge. Let the captioner '
        + 'pass run, then reload.') + '</p>';
    return;
  }
  const a = ASK[cur.kind](cur);
  setShot(shotSrc(cur.it));
  $('#meta').innerHTML = '<a href="/i/' + cur.it.id + '" target="_blank">#' + cur.it.id
    + '</a> &middot; ' + cur.it.source + ' &middot; ' + cur.it.size;
  $('#ask').innerHTML = '<div class="chiplab">' + a[0] + '</div>'
    + (a[1] ? '<div class="q">' + a[1] + '</div>' : '')
    + (a[2] ? '<div class="sub">' + a[2] + '</div>' : '');
  if (cur.kind === 'subject') { $('#subj').value = ''; $('#subj').focus(); }
  const chips = cur.kind === 'medium' ? MEDIA
              : cur.kind === 'attr' ? ASKED[cur.attr][1] : null;
  if (chips)
    $('#classes').innerHTML = chips.map((m, i) =>
      '<span class="chip" data-class="' + esc(m) + '"><small>'
      + (i + 1) + '</small>' + esc(m) + '</span>').join('');
  if (Q[1]) pre.src = shotSrc(Q[1].it);   // the next image, decoded already
}

// One answer, in the shape label_save already takes: a caption question is a
// verdict on the models behind that one line, a tag question is one tag chip,
// a class question is the single value `human_medium` holds.
function payload(c, ans, notpix) {
  // a re-ask in the suspects deck saves as the again deck does: no retire
  const b = { id: c.it.id, mode: c.it.again ? 'again' : QMODE, focus: FOCUS, shown: [], wrong: [],
              tags: [], badtags: [], text: '' };
  if (c.kind === 'caption') { b.shown = c.p.models; if (!ans) b.wrong = c.p.models; }
  else if (c.kind === 'tag') { b.tags = [c.t]; if (!ans) b.badtags = [c.t]; }
  else if (c.kind === 'subject') b.text = ans;   // written as gt-human
  else if (c.kind === 'attr') { b.attr = c.attr; b.value = ans; }
  else if (c.kind === 'junk') { b.keep = ans; if (notpix) b.notpix = true; }
  else b.medium = ans;      // label_save settles is_pixel_art from it
  return b;
}
// what undo has to take back. 'gt-human' is not a verdict row at all - it is
// the caption the subject card wrote - and label_undo knows that.
const JUNKM = QMODE === 'suspects' ? 'reject_suspect'
            : QMODE === 'again' ? 'reject_suspect:again'
            : QMODE === 'holdout' ? 'reject_suspect:holdout' : 'reject_like';
// ...and the extra row belongs to the *answer*, not the card: only the notpix
// press writes it, so undo has to be told which press it is taking back.
const written = (c, notpix) => c.kind === 'caption' ? c.p.models
                   : c.kind === 'tag' ? ['tag:' + c.t]
                   : c.kind === 'subject' ? ['gt-human']
                   : c.kind === 'junk' ? (m => notpix ? [m, m + ':notpix'] : [m])(
                       c.it.again ? 'reject_suspect:again' : JUNKM)
                   : c.kind === 'attr' ? ['attr:' + c.attr] : ['is_pixel_art'];

function bar() {
  const rate = t0 ? (sess / ((Date.now() - t0) / 60000)).toFixed(1) : '–';
  $('#bar').innerHTML = sess + ' answered &middot; ' + rate + '/min &middot; '
    + 'streak <b>' + streak + '</b>' + (best > streak ? ' (best ' + best + ')' : '');
}

async function commit(ans, notpix) {
  // a class or subject question carries its own answer; yes/no is not one, and
  // `enter` reaches here from the keyboard whatever card is up.
  if (!cur || isYesNo(cur) === (typeof ans === 'string')) return;
  if (cur.kind === 'subject' && !(ans = ans.trim()))
    return toast('type what it is — that is the whole card');
  const c = cur, was = { medium: c.it.medium, gt: c.it.gt };
  // the card itself, not just its id: undo used to re-ask `questions()`, which
  // shuffles, so correcting an attribute handed back a *different* attribute of
  // the same image and the wrong answer stayed written.
  last = { id: c.it.id, models: written(c, notpix), card: c, was: was };
  last.models.forEach(m => { c.it.answered[m] = 1; });
  if (c.kind === 'medium') c.it.medium = ans;
  if (c.kind === 'attr') c.it.attrs[c.attr] = ans;
  if (c.kind === 'subject') { c.it.gt = true; $('#subj').blur(); }
  Q.shift(); sess++; streak++; best = Math.max(best, streak);
  t0 = t0 || Date.now();
  render(); bar();
  // fill() only *after* the verdict is written: the queue is "images with a
  // question left", so topping up first hands back the image just judged.
  // The response is checked, because the card is already gone: a 500 or a
  // dropped LAN used to lose the verdict silently and the image came back a
  // session later looking like a queue that repeats itself.
  const r = await fetch('/label/save',
                        { method: 'POST', body: JSON.stringify(payload(c, ans, notpix)) })
                  .catch(() => null);
  if (!r || !r.ok) {
    Q.push(c); last = null; sess--; streak = 0; bar();   // the back: cur is Q[0]
    toast('save failed — put back in the queue');
    if (!cur) render();
    return;
  }
  fill();
  if (c.kind === 'junk' && !ans && QMODE !== 'again' && !c.it.again)
    toast('#' + c.it.id + ' rejected · u puts it back');
  else if (notpix) toast('#' + c.it.id + ' kept, marked not pixel art');
  // the tally is a bench pass plus the notpix precision table, so it is not
  // worth a round trip per keystroke at 30+ answers a minute
  if (sess % 5 === 0) tally();
}

// How the override is doing, on the same five-answer beat as the rest of the
// tally: a target nobody can see is a session that runs past it. This is also
// where a met target arrives - the server has already stopped honouring the
// focus by then, so the page drops it too and the joint draw is back without a
// reload. With no focus the same strip says which attribute is thinnest, which
// is the one thing the deck's own stratification will not tell you.
let lapsed = false;
// the override ahead of the draw, when there is one: a list that is silently
// empty and a list that is silently ignored look identical from a card.
const wl = s => s.worklist
  ? 'worklist <b>' + s.worklist + '</b> left &middot; ' : '';
function focusbar(s) {
  const el = $('#focusbar'), f = s.focus;
  if (!el) return;              // the strip is the attributes deck's, only
  if (!f) {
    const n = {};
    s.attrs.forEach(a => { if (a.attr in ASKED) n[a.attr] = (n[a.attr] || 0) + a.n; });
    el.innerHTML = wl(s) + Object.keys(ASKED)
                     .map(a => a + ' <b>' + (n[a] || 0) + '</b>')
                     .join(' &middot; ');
    return;
  }
  el.innerHTML = wl(s) + '<b>' + f.attr + '</b> only &middot; ' + (f.value
    ? f.value + ' <b>' + f.have + '</b> / ' + f.target
    : 'no target');
  if (f.met && !lapsed) {
    lapsed = true; FOCUS = null;
    toast(f.value + ': ' + f.have + '/' + f.target + ' — back to the joint draw');
  }
}

async function tally() {
  const s = await (await fetch('/label/stats.json?q=' + QMODE + '&focus='
    + encodeURIComponent(FOCUS || '') + '&until=' + encodeURIComponent(UNTIL))).json();
  $('#judged').textContent = s.images.toLocaleString() + ' images judged';
  // an empty deck rendered before the first stats call says "every card has an
  // answer"; this is where that turns out to be false, so re-render it
  const was = PENDING;
  PENDING = s.pending || 0;
  if (!cur && PENDING !== was) render();
  focusbar(s);
  const row = (a, b, c) => '<tr><td>' + a + '</td><td>' + b + '</td><td>' + c
    + '</td></tr>';
  $('#tally').innerHTML = (QMODE === 'holdout'
    ? row('test deck', s.holdout[0] + ' of ' + s.holdout[1] + ' answered',
          'scored once, on the frozen model')
    : QMODE === 'again'
    // § 14cw: agreement with the first answer, per half, and which way it flipped
    ? s.again.map(p => row(esc(p.k), (p.agree / p.n).toFixed(3) + ' agree <span class="sub">['
        + p.lo.toFixed(3) + ', ' + p.hi.toFixed(3) + ']</span>',
        p.n + ' answered <span class="sub">' + p.kr + ' keep&rarr;reject, '
        + p.rk + ' reject&rarr;keep</span>'))
    : QMODE === 'rejectlike' || QMODE === 'suspects'
    // entry 35's yardstick: the fraction rejected inside the top k, its exact
    // interval, and how much of that k is answered - a partial read says so.
    // The suspects deck sends one row per axis:side in the same shape.
    ? s.rejectlike.map(p => row(esc(p.k), p.n
        ? (p.neg / p.n).toFixed(3) + ' rejected <span class="sub">['
          + p.lo.toFixed(2) + ', ' + p.hi.toFixed(2) + ']</span>'
        : 'nothing answered', p.n + ' answered'))
    : QMODE === 'notpix'
    ? s.notpix.map(p => row('cutoff ' + p.at.toFixed(3),
        p.prec === null ? '–' : p.prec.toFixed(3) + ' precision', p.neg + '/' + p.n))
    // the CI, and what closing it to CI_TARGET costs in cards. A captioner's
    // accuracy at +/-0.035 cannot separate any two arms this backlog argues
    // about, so the width is the number to watch and the count is the plan.
    : s.models.map(m => row(m.model, m.acc.toFixed(3) + ' &plusmn; '
        + '<b class="' + (m.ci <= s.target ? 'okw' : '') + '">'
        + m.ci.toFixed(3) + '</b>',
        'n=' + m.n + (m.left ? ' <span class="sub">+' + m.left + '</span>' : '')))
      .concat(s.tags.filter(t => t.n).map(t =>
        row('<i>' + esc(t.tag) + '</i>', t.prec.toFixed(3) + ' precision',
            'n=' + t.n)))
  ).concat(['rejectlike', 'suspects', 'again', 'holdout'].includes(QMODE) ? []
           : s.media.map(m => row(esc(m.medium), '', 'n=' + m.n))).join('');
}

const drop = id => {                        // every card of one image, gone
  Q = Q.filter(c => c.it.id !== id);
  later = later.filter(c => c.it.id !== id);
};

// One table, two input methods: every key and every button names an action
// here, so the phone cannot drift from the keyboard.
const ACT = {
  yes: () => commit(true),
  no: () => commit(false),
  // a keep that says why: the image stays, and the round it was dealt in counts
  // it against the bin's precision exactly as any other keep.
  // The card check is not the button's - row 0 generates a *keystroke* too, and
  // `p` unguarded reached `commit(true, ...)` on a caption or tag card, where
  // the yes/no guard passes and the payload is a plain yes. Two keys from `u`,
  // and it would have written silent accepts into the subject ruler.
  notpix: () => { if (cur && cur.kind === 'junk') commit(true, true); },
  write: () => commit($('#subj').value),
  skip: () => { if (cur) { skipped.push(cur.it.id); drop(cur.it.id); streak = 0;
                           bar(); render(); fill(); } },
  // the one action here that takes a row out of the corpus, and on a phone it
  // sits a thumb-width from `skip` - hence the confirm the keyboard also gets.
  retire: () => {
    if (!cur || !confirm('Reject #' + cur.it.id + ' as manual_review?')) return;
    const id = cur.it.id;
    fetch('/reject?id=' + id, { method: 'POST' })          // same ordering as commit()
      .then(() => { toast('rejected: manual_review — `pad restore` reverses it');
                    fill(); });
    drop(id); render();
  },
  // the filter bar's one action: read the three controls, write the url.
  focus: () => {
    const a = $('#focusform [name=focus]').value, uv = $('#uv'), un = $('#un');
    const p = new URLSearchParams({ q: 'attrs' });
    if (a) p.set('focus', a);
    if (a && uv.value) p.set('until', uv.value + ':' + un.value);
    location.search = p.toString();
  },
  undo: () => {
    if (!last) return toast('nothing to undo');
    const u = last, c = last.card; last = null;
    // a rejected card comes back through `pad restore`, under a new id, and
    // the server answers with it: the card is re-drawn from that one
    fetch('/label/undo', { method: 'POST', body: JSON.stringify(
                             { id: u.id, models: u.models, path: c.it.path }) })
      .then(r => r.text()).then(t => {
        if (/^\d+$/.test(t) && +t !== c.it.id) { c.it.id = +t; if (cur === c) render(); }
        toast('undone'); sess = Math.max(0, sess - 1); streak = 0; bar(); tally(); });
    u.models.forEach(m => { delete c.it.answered[m]; });
    if (c.kind === 'attr') delete c.it.attrs[c.attr];
    c.it.medium = u.was.medium; c.it.gt = u.was.gt;
    Q.unshift(c); render();
  },
};

document.addEventListener('click', e => {
  const w2 = e.target.closest('#which [data-src]');
  if (w2) {
    useClean = w2.dataset.src === 'clean';
    document.querySelectorAll('#which [data-src]').forEach(
      x => x.classList.toggle('on', x === w2));
    if (cur) setShot(shotSrc(cur.it));
    return;
  }
  const b = e.target.closest('[data-act]');
  if (b) { e.preventDefault(); return ACT[b.dataset.act](); }
  const c = e.target.closest('[data-class]');
  if (c) return commit(c.dataset.class);     // a class chip *is* the answer
});

document.addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey || !cur) return;
  // the subject card is the only one with a text field, and while it has the
  // focus every letter belongs to it - `s` must not skip the card being typed
  if (document.activeElement === $('#subj')) {
    if (e.key === 'Enter') { e.preventDefault(); ACT.write(); }
    else if (e.key === 'Escape') $('#subj').blur();
    return;
  }
  const keyed = cur.kind === 'medium' ? MEDIA
              : cur.kind === 'attr' ? ASKED[cur.attr][1] : null;
  if (keyed && e.key >= '1' && e.key <= '9' && keyed[+e.key - 1])
    return commit(keyed[+e.key - 1]);
  if (KEYS[e.key]) { e.preventDefault(); return ACT[KEYS[e.key]](); }
});

// The deck: swipe the image right for yes, left for no. Only the image drags,
// so the page still scrolls - which is why the gesture is not on the document,
// and why a mostly-vertical move hands control straight back to the browser.
const pane = $('#pane'), ghost = $('#ghost');
let sx = 0, sy = 0, live = false;
const THROW = 65;

function slide(dx) {
  pane.style.transition = dx ? 'none' : 'transform .18s';
  pane.style.transform = dx ? 'translateX(' + dx + 'px) rotate(' + dx / 45 + 'deg)' : '';
  ghost.textContent = dx > 0 ? '✓' : '✕';
  ghost.style.color = dx > 0 ? '#8ff0c0' : '#ffb3bb';
  ghost.style.opacity = Math.min(1, Math.abs(dx) / 90);
}

// A long press is the only gesture the deck had left: horizontal is yes/no,
// vertical is the page, and a tap is nothing. So it magnifies. The loupe rides
// above the finger, because the pixels being judged are the ones the finger is
// covering, and it tracks the finger until the touch ends - one gesture in and
// out, no zoom state to undo before the next card.
const loupe = $('#loupe'), ZOOM = 5, R = 84, LIFT = 76, HOLD = 280;
let hold = null, mag = false;

// #shot's background is `contain`, so the element's box is not the image's
// box. Mapping through the natural size is what keeps the loupe on the pixel
// touched - the same arithmetic `contain` does, run backwards.
function drawn() {
  const b = $('#shot').getBoundingClientRect();
  const s = Math.min(b.width / nat.w, b.height / nat.h);
  const w = nat.w * s, h = nat.h * s;
  return { x: b.x + (b.width - w) / 2, y: b.y + (b.height - h) / 2, w: w, h: h };
}

function magnify(cx, cy) {
  if (!shotImg.complete || !shotImg.naturalWidth) return;
  const d = drawn(), p = pane.getBoundingClientRect();
  const px = R - (cx - d.x) * ZOOM, py = R - (cy - d.y) * ZOOM;
  loupe.style.backgroundImage = 'url("' + shotImg.src + '"), ' + CHK;
  loupe.style.backgroundSize = (d.w * ZOOM) + 'px ' + (d.h * ZOOM) + 'px, 24px 24px';
  loupe.style.backgroundPosition = px + 'px ' + py + 'px, 0 0';
  const top = cy - p.y - R - LIFT;
  loupe.style.left = Math.max(0, Math.min(p.width - 2 * R, cx - p.x - R)) + 'px';
  // near the top of the pane there is no room above the finger, so it flips
  // under it rather than being clipped off the card.
  loupe.style.top = (top < 0 ? cy - p.y + LIFT - R : top) + 'px';
  loupe.classList.add('on');
  mag = true;
}

const unmagnify = () => { clearTimeout(hold); loupe.classList.remove('on'); mag = false; };

pane.addEventListener('touchstart', e => {
  if (e.touches.length > 1) { live = false; unmagnify(); return; }  // a pinch
  sx = e.touches[0].clientX; sy = e.touches[0].clientY;
  const x = sx, y = sy;
  hold = setTimeout(() => { live = false; slide(0); magnify(x, y); }, HOLD);
  live = isYesNo(cur);                       // those questions have no yes
}, { passive: true });

pane.addEventListener('touchmove', e => {
  if (mag) { e.preventDefault(); magnify(e.touches[0].clientX, e.touches[0].clientY); return; }
  const dx = e.touches[0].clientX - sx, dy = e.touches[0].clientY - sy;
  if (Math.abs(dx) > 8 || Math.abs(dy) > 8) clearTimeout(hold);   // a drag, not a hold
  if (!live) return;
  if (Math.abs(dy) > Math.abs(dx)) { live = false; slide(0); return; }  // a scroll
  e.preventDefault();
  slide(dx);
}, { passive: false });

pane.addEventListener('touchend', e => {
  const was = mag;
  unmagnify();
  if (!live || was) { live = false; return; }
  live = false;
  const dx = e.changedTouches[0].clientX - sx;
  slide(0);
  if (dx > THROW) ACT.yes();
  else if (dx < -THROW) ACT.no();
}, { passive: true });
pane.addEventListener('touchcancel', unmagnify, { passive: true });
// the long press belongs to the loupe. Without this Android opens its image
// menu over the loupe the instant it appears, and iOS the callout sheet.
pane.addEventListener('contextmenu', e => e.preventDefault());

// Desktop keeps the same gesture rather than a second one: hold the mouse down.
pane.addEventListener('pointerdown', e => {
  if (e.pointerType === 'touch') return;
  hold = setTimeout(() => magnify(e.clientX, e.clientY), HOLD);
});
pane.addEventListener('pointermove', e => {
  if (mag) magnify(e.clientX, e.clientY);
});
addEventListener('pointerup', unmagnify);

// discoverable once, then never again - the hint is only true on a phone.
if (matchMedia('(hover: none)').matches && !localStorage.loupeSeen) {
  setTimeout(() => toast('hold the image to magnify'), 900);
  localStorage.loupeSeen = 1;
}

// The value select's options belong to the attribute chosen beside it (four
// for `edges`, three for `dither`), so they are rebuilt here rather than
// rendered once. Applying is `ACT.focus` and the button is a plain button: a
// native form submit inside the filter bar did nothing on the machine this is
// used from, and every other control on this page already goes through the one
// delegated click listener.
const ff = $('#focusform');
if (ff) {
  const uv = $('#uv'), un = $('#un');
  const sync = () => {
    const keep = uv.value, a = $('#focusform [name=focus]').value;
    uv.innerHTML = '<option value="">no target</option>'
      + (a ? ASKED[a][1] : []).map(v =>
          '<option' + (v === keep ? ' selected' : '') + '>' + esc(v) + '</option>').join('');
    uv.disabled = un.disabled = !a;
  };
  $('#focusform [name=focus]').addEventListener('change', sync);
  sync();
}

fill().then(() => { render(); bar(); tally(); });
"""


# Every action the view has, once: the key that triggers it, the button face,
# and the row it sits in. The keyboard and the touch bar are generated from
# this, so a phone cannot end up with fewer actions than a desktop - which is
# what "nothing hidden behind a keypress" means here.
ACTIONS = [
    ("skip", "s", "skip", 0, ""),
    ("retire", "shift+X", "reject", 0, "danger"),
    ("undo", "u", "undo", 0, ""),
    # Row 0 and deliberately plain: the rare card that is not pixel art at all
    # but is worth keeping anyway - a photograph, a UI screenshot, a diagram the
    # generator or the notpix detector can learn from. It answers *keep*, so the
    # stratum counts it in its denominator and a bin that would retire it fails
    # its bound; the second row records what it is under `<model>:notpix`.
    ("notpix", "p", "not pixel art", 0, "junkonly"),
    ("no", "n", "&#10005;&nbsp; No", 1, "big no yesno"),
    ("yes", "y", "&#10003;&nbsp; Yes", 1, "big yes yesno"),
]


def label_view(mode="subject", focus="", until=""):
    # attrs.MEDIA itself, not a copy: the chips write `human_medium` and attrs
    # reads it back as a fact, so a value the enum does not have would be a
    # fact the model is forbidden to repeat.
    from .attrs import MEDIA
    media = json.dumps(MEDIA)
    asked = json.dumps(facets.ASKED)
    live, need = label_focus(focus, until)
    here = "/label" if mode == "subject" else f"/label?q={mode}"
    # `enter` is a second way to say yes; everything else is exactly the key
    # printed on its button.
    keys = json.dumps({k.replace("shift+", ""): a for a, k, *_ in ACTIONS}
                      | {"Enter": "yes"})
    rows = ""
    for r in (0, 1):
        btns = "".join(
            f'<button data-act="{a}" class="{cls}">{face}'
            f"<small>{e(key)}</small></button>"
            for a, key, face, row, cls in ACTIONS if row == r)
        rows += f'<div class="row">{btns}</div>'
    # the queue switch lives here rather than in the top bar: it is a property
    # of this view's work, and `?q=notpix` was previously a url you had to know
    queues = "".join(
        f'<a href="{u}" class="{"on" if u == here else ""}">{n}</a>'
        for u, n in (("/label", "subject ruler"),
                     ("/label?q=attrs", "attributes"),
                     ("/label?q=members", "recolour members"),
                     ("/label?q=tags", "tags"),
                     ("/label?q=notpix", "is it pixel art?"),
                     ("/label?q=rejectlike", "like a reject?"),
                     ("/label?q=suspects", "reject suspects"),
                     ("/label?q=again", "suspects again"),
                     ("/label?q=holdout", "suspects test deck")))
    # The override, as controls rather than as a url you have to know: `focus`
    # narrows the deck to one attribute and `until` says when that stops. Both
    # are one <form>, so the bar is the only way to set them and the walk in
    # tests/test_browse_reachable.py sees the names it needs.
    #
    # The value list belongs to the attribute (`edges` has four, `dither`
    # three), so it is rebuilt in the browser from ASKED, which this page
    # already holds; the two halves are combined into the single `until`
    # parameter on submit rather than being two parameters that only mean
    # anything together.
    vals = "".join(f'<option value="{e(v)}"{" selected" if need and v == need["value"] else ""}>'
                   f"{e(v)}</option>"
                   for v in facets.values(live or "edges"))
    attrs_opts = "".join(
        f'<option value="{e(a)}"{" selected" if a == live else ""}>{e(a)}</option>'
        for a in facets.ASKED)
    focus_bar = f"""<form class="f wide" id="focusform">
    <input type="hidden" name="q" value="attrs">
    <span>focus</span>
    <span class="segbits">
      <select name="focus"><option value="">all four</option>{attrs_opts}</select>
      <span class="sub">until</span>
      <select id="uv"><option value="">no target</option>{vals}</select>
      <input id="un" type="number" min="1" step="10"
             value="{(need and need['target']) or 100}">
      <!-- what `apply` writes; also what names `until` to the reachability
           walk in tests/test_browse_reachable.py -->
      <input type="hidden" name="until" value="{e(until)}">
      <button type="button" class="btn" data-act="focus">apply</button>
    </span></form>""" if mode == "attrs" else ""
    body = f"""<div class="filters">
  <span class="f wide"><span>queue</span><span class="seg scroll">{queues}</span></span>
  <span class="f"><span>showing</span><span class="seg" id="which">
    <button data-src="clean" class="on">cleaned</button>
    <button data-src="orig">original file</button></span></span>
  {focus_bar}
  <span class="sp"></span><span id="bar" class="sub">loading&hellip;</span>
  {'<span id="focusbar" class="sub"></span>' if mode == "attrs" else ""}
</div>
<div class="lab">
  <div class="pane" id="pane"><div id="shot"></div><div id="loupe"></div><div id="ghost"></div></div>
  <div class="side" id="side">
    <div class="sub" id="meta"></div>
    <div id="ask"></div>
    <div class="chips" id="classes" hidden></div>
    <div id="write" hidden><input id="subj" placeholder="what is it? e.g. a knight with a red shield"
      autocomplete="off" autocapitalize="off" spellcheck="false"
      enterkeyhint="done" inputmode="text">
      <button data-act="write">save subject <small>enter</small></button></div>
    <div class="actbar">{rows}</div>
    <div class="sub" id="judged"></div>
    <details{' open' if mode in ("rejectlike", "suspects", "again", "holdout") else ''}>
      {'''<p class="hint"><b>Suspects test deck.</b> Random images nobody
      has answered, set aside before the model search started: no candidate
      trains on them, and only the frozen winner is scored on them, once.
      Answer exactly as in the suspects deck - <kbd>n</kbd> rejects for real,
      <kbd>u</kbd> undoes. The tally shows a count and not a rate on
      purpose.</p>''' if mode == "holdout" else ''}
      {'''<p class="hint"><b>Suspects again.</b> Cards you already answered
      in the suspects deck, dealt a second time without your first answer:
      half drawn at random, half where the model is least sure. Answer as if
      new. <kbd>n</kbd> records a reject and moves nothing - this deck
      measures how often a person agrees with themselves, which is the
      ceiling every suspects model is chasing.</p>''' if mode == "again" else ''}
      <summary>how this queue is scored</summary>
      {'''<p class="hint"><b>Like a reject?</b> Every card is an image
      <code>pad reject-like</code> ranked close to one a person already threw
      away, closest first, with that reject shown beside it. <kbd>y</kbd>,
      <kbd>enter</kbd> or a swipe right keeps it; <kbd>n</kbd> or a swipe left
      moves it to <code>rejects</code>, and <kbd>u</kbd> puts the last one
      back. Both answers are kept, so the table reads what fraction of the top
      25, 50 and 100 were junk - the precision of the ranking, which is the
      whole question.</p>''' if mode == "rejectlike" else ''}
      {'''<p class="hint"><b>Reject suspects.</b> Each round fits a model on
      every answer so far and deals bands where it thinks the reject and train
      tiers end, a sample of each tier and a few random images - shuffled, and
      not told which. Would you reject it?
      <kbd>y</kbd> keeps, <kbd>n</kbd> rejects for real, <kbd>u</kbd> undoes.
      When the deck is empty the next round is dealt by itself. A
      <code>v&lt;N&gt;:top</code> row is that round's rule's precision; it
      retires nothing by itself until it has cleared 0.95 twice.</p>''' if mode == "suspects" else ''}
      <p class="hint">One image, one question, one answer &mdash;
      <kbd>y</kbd>/<kbd>n</kbd>, the buttons, or swipe the image right for yes
      and left for no. The class question is answered by its chip
      (<kbd>1</kbd>&hellip;<kbd>9</kbd>). Images come back later carrying a
      different question, so every field fills in without any card asking for
      more than one decision. An image whose every caption you rejected comes
      back once more asking you to type what it is &mdash; nothing else on it
      says, and that typed line is what a future captioner is scored
      against.</p>
      <p class="hint">{('The deck asks <b>' + e(live) + '</b> and nothing else.'
                        if live else 'The deck asks whichever of the four this'
                        ' image is missing, one question a card.')}
      Ahead of it comes the worklist at <code>{e(WORKLIST)}</code> if that file
      exists &mdash; one <code>&lt;image id&gt;&#9;&lt;attribute&gt;</code> per
      line, asked in that order, before anything is drawn. An entry disappears
      once it has an answer, so a finished list is an empty override and
      nothing has to tidy it up.</p>
      <p class="hint">The class is a label, never a filter: a photograph here
      becomes a labelled photograph, not a deleted one, and <code>attrs</code>
      is handed the answer instead of guessing it. A tag question is per-tag
      precision, which nothing else measures.</p>
      <p class="hint">Verdicts are per caption, so a captioner's accuracy here
      is measured directly instead of through <code>subject_hit</code>'s word
      match, and caption length cannot buy it a point.</p>
      <p class="hint">In the table, the bold figure after &plusmn; is the 95%
      interval's half-width and <code>+n</code> is roughly how many more
      verdicts <em>of that model</em> it takes to pull that interval in to
      &plusmn;<b>{CI_TARGET}</b> &mdash; the width at which two captioners can
      be told apart at all, since every difference this backlog argues about is
      about the size of the interval today. An estimate: the width falls as
      1/&radic;n at a fixed accuracy, and the accuracy is the thing being
      measured. The interval is the exact binomial one rather than Wald, which
      reports &plusmn;0.000 for a model that went 0 for 3 and made it the
      best-measured row on the page.</p>
    </details>
    <table id="tally" class="tbl"></table>
  </div>
</div>
<script>const MEDIA = {media};
const ASKED = {asked};
const KEYS = {keys};
// the *effective* override, not what the url asked for: `label_focus` has
// already dropped it if its target is met, so the page never decides that twice
let FOCUS = {json.dumps(live)};
const UNTIL = {json.dumps(until)};
{LABEL_JS}</script>"""
    args = {"q": [mode]} | ({"focus": [live], "until": [until]} if live else {})
    return shell("pad label", here, body, args, cls="label")

# --------------------------------------------------------- pair review
#
# The queue is drawn from *both* sides of the retirement boundary: the
# strongest pairs the cut-off spared, and a deterministic sample of the ones it
# took. Only one side is visible in `dupes` - retiring a pair deletes its rows -
# so the retired half is reconstructed from `rejects`, whose reason names the
# keeper and whose file is still on disk.
PAIR_N = 300


@lru_cache(maxsize=2)
def pair_queue(draw="boundary"):
    """[{side, a, b, apath, bpath, cos}] near the boundary, both sides of it.

    `draw="uniform"` is entry 16's audit and a different population: every
    retirement, sampled evenly, rather than the strongest surviving pairs
    interleaved with one retirement per keeper. The 12% of retirements that
    were not duplicates at all (docs/measured/duplicates.md § 14bk) was measured on the
    boundary draw, where the threshold is weakest by construction - so it says
    nothing yet about the pass as a whole, and only this draw can.
    """
    if draw == "uniform":
        return uniform_retirements()
    kept = [{"side": "kept", "a": r[0], "b": r[1], "apath": r[2], "bpath": r[3],
             "cos": r[4]}
            for r in q("SELECT d.a, d.b, coalesce(ia.clean_path, ia.path),"
                       " coalesce(ib.clean_path, ib.path), d.cos FROM dupes d"
                       " JOIN images ia ON ia.id=d.a JOIN images ib ON ib.id=d.b"
                       " WHERE d.method='dhash' AND d.cos > 0.98"
                       " ORDER BY d.cos DESC LIMIT ?", (PAIR_N,))]
    # the same deterministic hash order the label queue uses, so this is a
    # sample of the retired set rather than whatever `rejects` lists first.
    #
    # The keeper's *original* file, not its cleaned one: a retired image never
    # reached the clean stage, and comparing a repaired native-grid PNG against
    # a raw upload reports "different canvas" for every pair. Like for like, or
    # the exact test answers a question nobody asked.
    gone = [{"side": "retired", "a": r[1], "b": None, "apath": r[2],
             "bpath": r[0], "cos": None, "raw": True}
            # round-robin over the keeper, not straight down the hash order:
            # one keeper can have 34 duplicates, and they came out consecutive,
            # so the page showed the same left-hand image for a page and a half
            # and read as a queue that had stopped moving.
            for r in q("WITH p AS (SELECT r.path, i.id, i.path ipath,"
                       "   ROW_NUMBER() OVER (PARTITION BY i.id"
                       "     ORDER BY r.path) rn,"
                       "   (i.id * 2654435761) % 1000003 h"
                       "  FROM rejects r JOIN images i"
                       "    ON i.id = CAST(substr(r.reason, 14) AS INTEGER)"
                       "  WHERE r.reason LIKE 'duplicate of %')"
                       " SELECT path, id, ipath FROM p ORDER BY rn, h LIMIT ?",
                       (PAIR_N,))]
    # interleaved, not concatenated: a session that only ever reaches the top of
    # one list measures one side of the boundary and calls it the boundary.
    out = []
    for k, g in itertools.zip_longest(kept, gone):
        out += [x for x in (k, g) if x]
    return out


def uniform_retirements():
    """Every retirement, in a fixed permutation. One row per *retired image*,
    not one per keeper.

    The permutation rather than `ORDER BY random()`: an audit accumulates over
    days and restarts, and a fresh random draw each time makes the sample the
    process's, not the corpus's. Multiplying the rowid by a large odd constant
    is the same trick `/label` and `/cuts` already draw with.
    """
    return [{"side": "retired", "a": r[1], "b": None, "apath": r[2],
             "bpath": r[0], "cos": None, "raw": True}
            for r in q("SELECT r.path, i.id, i.path FROM rejects r JOIN images i"
                       "   ON i.id = CAST(substr(r.reason, 14) AS INTEGER)"
                       " WHERE r.reason LIKE 'duplicate of %'"
                       " ORDER BY (r.rowid * 2654435761) % 1000003 LIMIT ?",
                       (PAIR_N,))]


def pair_audit(draw="uniform"):
    """Entry 16's yardstick over whatever this deck is drawing: how often the
    retired image was not a copy, and how often it was not a duplicate at all.

    Both with exact intervals, because the number that matters is the *upper*
    end - 9 different sprites in 83 is a rate whose top end decides whether
    `pad restore --relation` is a fix or an over-reaction.
    """
    from scipy.stats import binomtest

    from . import dupes as dupmod

    keys = {tuple(sorted((it["apath"], it["bpath"])))
            for it in pair_queue(draw) if it["side"] == "retired"}
    got = collections.Counter(
        k for key, k in dupmod.judged(dbmod.connect()).items() if key in keys)
    n = sum(got[k] for k in dupmod.KINDS)
    if not n:
        return {"n": 0, "draw": draw}
    def ci(k):
        lo, hi = binomtest(k, n).proportion_ci()
        return {"k": k, "rate": k / n, "lo": float(lo), "hi": float(hi)}
    return {"n": n, "draw": draw, "notcopy": ci(n - got["copy"]),
            "notdupe": ci(got["frame"] + got["different"]),
            "counts": {k: got[k] for k in dupmod.KINDS}}


def pair_items(n=8, skip=(), draw="boundary"):
    """The next `n` pairs to judge, each with what the exact test already says."""
    from . import dupes as dupmod
    from . import variants

    db = dbmod.connect()
    done = dupmod.judged(db)
    queue = pair_queue(draw)
    # `reject both` records no verdict, so `done` cannot hide what it retired -
    # and the queue itself is cached for the life of the process. What it does
    # do is delete the images row, so liveness of the ids is the check: it
    # covers a pair retired from any other view too, and it is one query.
    # Not by path: `apath` is the *cleaned* file and `rejects` keys on the
    # original, so a repaired image would never match itself.
    ids = tuple({i for it in queue for i in (it["a"], it["b"]) if i})
    live = {r[0] for r in db.execute(
        "SELECT id FROM images WHERE id IN (%s)" % ",".join("?" * len(ids)),
        ids)} if ids else set()
    out = []
    for it in queue:
        key = tuple(sorted((it["apath"], it["bpath"])))
        if key in done or key in skip or len(out) >= n:
            continue
        if any(i not in live for i in (it["a"], it["b"]) if i):
            continue
        kind, dpix, dalpha = variants.relation(it["apath"], it["bpath"])
        out.append({**it, "auto": kind, "dpix": dpix, "dalpha": dalpha,
                    "key": "|".join(key)})
    return out


def pair_src(it, side):
    """The url that shows one side of a pair. A retired image has no id.

    Shows whichever file the comparison used, so what the reviewer sees is what
    the exact test read.
    """
    id_ = it["a"] if side == "a" else it["b"]
    if id_ is not None:
        return f"/f/{id_}" + ("" if it.get("raw") else "?clean=1")
    path = it["apath"] if side == "a" else it["bpath"]
    return "/r?size=900&path=" + urllib.parse.quote(path, safe="")


def pair_save(d):
    from . import dupes as dupmod

    a, b = d["key"].split("|")
    if d["kind"] == "reject":
        # deliberately writes no pair_verdicts row: that matrix scores what
        # `variants.relation()` said about a pair, and "neither of these is
        # worth keeping" is not an answer to the question it asks. A retired
        # image drops out of the queue on its own - `retire` deletes the dupes
        # rows, and the retired half of the queue joins through `images`.
        for id_ in d.get("ids") or ():
            reject_image(int(id_))
        return True
    with writer() as db:
        dupmod.judge(db, a, b, d["kind"], d.get("auto"))
    return True


def pair_stats():
    """The confusion matrix, and the cosine table it also feeds."""
    from . import dupes as dupmod

    db = dbmod.connect()
    cells, prec = dupmod.agreement(db)
    # `low` and `left` are the entry-16 yardstick, not decoration: a class is
    # measured when its *lower bound* clears BAR, and 32 of 32 reads 1.000 at a
    # bound of 0.891. `left` is what that costs in cards, so the queue can say
    # how far it has to go instead of leaving it to be worked out from n.
    return {"audit": pair_audit(),
            "cells": [{"auto": a, "said": k, "n": v} for (a, k), v in cells.items()],
            "prec": [{"auto": a, "n": n, "prec": pr, "low": lo, "left": left}
                     for a, (n, pr, lo, left) in prec.items()],
            "kinds": list(dupmod.KINDS),
            "bar": dupmod.BAR,
            "n": sum(v for v in cells.values()),
            "cal": dupe_calibration()}


PAIR_JS = r"""
let Q = [], cur = null, skipped = [], sess = 0, t0 = 0, pre = [new Image(), new Image()];
const $ = s => document.querySelector(s);
const esc = t => t.replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'}[c]));
const toast = m => { const t = $('#toast'); t.textContent = m; t.classList.add('on');
  clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove('on'), 1600); };

async function fill() {
  if (Q.length > 2) return;
  const r = await fetch('/pairs/queue.json?draw=' + DRAW + '&n=8&skip='
    + encodeURIComponent(skipped.join('~')));
  const got = await r.json();
  const have = new Set(Q.map(i => i.key));
  Q.push(...got.filter(i => !have.has(i.key)));
}

function render() {
  cur = Q[0];
  if (!cur) { $('#pairwrap').innerHTML = '<h3>queue empty</h3><p class="hint">'
    + 'Every pair near the boundary has a verdict. Widen PAIR_N in browse.py '
    + 'for more.</p>'; return; }
  $('#ia').src = cur.srca; $('#ib').src = cur.srcb;
  const side = cur.side === 'kept'
    ? '<b>both kept</b> &middot; cos ' + cur.cos.toFixed(6)
    : '<b>right one was retired</b> as a duplicate of the left';
  $('#meta').innerHTML = side + ' &middot; ' + (cur.a ? '#' + cur.a : 'no id')
    + ' vs ' + (cur.b ? '#' + cur.b : 'no id');
  // what the exact test already knows. It is shown, not hidden, on purpose:
  // the labels are here to score it, and a reviewer who cannot see its answer
  // cannot tell you it is wrong.
  $('#auto').innerHTML = cur.auto
    ? 'the exact test says <b>' + esc(cur.auto) + '</b> &mdash; a proof, so '
      + 'disagreeing with it is reporting a bug'
    : 'no exact answer: ' + (cur.dpix === null ? 'different canvas'
      : (100 * cur.dpix).toFixed(1) + '% of pixels differ, '
        + (100 * cur.dalpha).toFixed(1) + '% of the silhouette');
  document.querySelectorAll('[data-kind]').forEach(
    b => b.classList.toggle('hint-auto', b.dataset.kind === cur.auto));
  if (Q[1]) { pre[0].src = Q[1].srca; pre[1].src = Q[1].srcb; }
}

async function commit(kind) {
  if (!cur) return;
  const body = { key: cur.key, kind: kind, auto: cur.auto };
  Q.shift(); sess++; t0 = t0 || Date.now();
  render();
  await fetch('/pairs/save', { method: 'POST', body: JSON.stringify(body) });
  fill(); tally();
}

async function tally() {
  const s = await (await fetch('/pairs/stats.json')).json();
  const rate = t0 ? (sess / ((Date.now() - t0) / 60000)).toFixed(1) : '–';
  $('#bar').textContent = sess + ' this session · ' + rate + '/min · '
    + s.n.toLocaleString() + ' pairs judged';
  const cell = {};
  s.cells.forEach(c => cell[c.auto + '|' + c.said] = c.n);
  const head = '<tr><th>the test said</th>'
    + s.kinds.map(k => '<th>' + k + '</th>').join('')
    + '<th>agrees</th><th>at worst</th><th>cards left</th></tr>';
  $('#matrix').innerHTML = head + s.prec.map(p =>
    '<tr><td>' + esc(p.auto) + '</td>'
    + s.kinds.map(k => '<td class="n">' + (cell[p.auto + '|' + k] || '') + '</td>').join('')
    + '<td class="n">' + (p.prec === null ? '–' : p.prec.toFixed(3))
    + ' <span class="sub">n=' + p.n + '</span></td>'
    // the bound is the number the bar is read off, so it is the one that
    // carries the state: `ok` once the class is measured, plain while it is not
    + '<td class="n' + (p.low !== null && p.low >= s.bar ? ' ok' : '') + '">'
    + (p.low === null ? '–' : p.low.toFixed(3)) + '</td>'
    + '<td class="n">' + (p.left === null ? '–'
        : p.left === 0 ? 'done' : p.left) + '</td></tr>').join('');
  // "am I done yet", above the deck, for the classes that can be wrong. A
  // reviewer should not have to open the matrix and do a binomial in their head
  // to find out whether this session is worth another ten minutes. Every
  // unproved class, not the worst one: the deck serves whatever comes next and
  // a reviewer cannot pick a relation, so naming only one is a target nobody
  // can aim at - and it would always be whichever class is rarest.
  const todo = s.prec.filter(p => p.left !== null && p.left > 0)
                     .sort((a, b) => a.left - b.left);
  $('#goal').innerHTML = todo.length
    ? 'to prove ' + s.bar + ': ' + todo.map(p => esc(p.auto) + ' <b>+'
        + p.left + '</b> <span class="sub">(' + p.low.toFixed(3) + ' now)</span>'
      ).join(' \u00b7 ')
    : (s.prec.some(p => p.left === 0)
        ? 'every proved relation clears ' + s.bar
        : 'no proved relation judged yet');
  $('#calnote').innerHTML = s.cal.note || '';
  // entry 16's own number, on the uniform draw only: the boundary deck is a
  // sample of where the threshold is weakest and quoting a corpus-wide rate
  // off it is the mistake this second draw exists to avoid
  const a = s.audit;
  $('#audit').innerHTML = DRAW !== 'uniform' ? '' : (a.n < 20
    ? 'the audit needs about 80 cards for a rate as tight as the boundary one: '
      + '<b>' + a.n + '</b> so far'
    : 'of ' + a.n + ' uniformly drawn retirements, <b>'
      + (100 * a.notcopy.rate).toFixed(0) + '%</b> not a copy ['
      + (100 * a.notcopy.lo).toFixed(0) + ', ' + (100 * a.notcopy.hi).toFixed(0)
      + '] and <b>' + (100 * a.notdupe.rate).toFixed(0)
      + '%</b> not a duplicate at all [' + (100 * a.notdupe.lo).toFixed(0) + ', '
      + (100 * a.notdupe.hi).toFixed(0) + '] &mdash; against 17% and 12% at the '
      + 'boundary (§ 14bk)');
}

async function rejectBoth() {
  if (!cur) return;
  const ids = [cur.a, cur.b].filter(x => x);   // a retired side has no id
  const body = { key: cur.key, kind: 'reject', ids: ids };
  skipped.push(cur.key); Q.shift(); render();
  await fetch('/pairs/save', { method: 'POST', body: JSON.stringify(body) });
  toast('retired ' + ids.map(i => '#' + i).join(' + ')
        + ' \u2014 `pad restore --reason manual_review` reverses it');
  fill();
}

const KEYS = { c: 'copy', r: 'recolour', f: 'frame', d: 'different' };
document.addEventListener('click', e => {
  const b = e.target.closest('[data-kind]');
  if (b) { e.preventDefault(); return commit(b.dataset.kind); }
  const s = e.target.closest('[data-act="skip"]');
  if (s) { e.preventDefault(); skipped.push(cur.key); Q.shift(); render(); fill(); }
  const x = e.target.closest('[data-act="reject"]');
  if (x) { e.preventDefault(); return rejectBoth(); }
});
document.addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (KEYS[e.key]) { e.preventDefault(); return commit(KEYS[e.key]); }
  if (e.key === 's') { skipped.push(cur.key); Q.shift(); render(); fill(); }
  // shift+X, not x: the other keys here are one keystroke away from each other
  // and this is the only one that moves a file.
  if (e.key === 'X') { e.preventDefault(); return rejectBoth(); }
});
fill().then(() => { render(); tally(); });
"""

# One row, four relations, and the key that fires each. The order is the order
# they cost the corpus: a copy is the only one that is surplus, and `different`
# is a pair the detector should not have proposed at all.
PAIR_ACTIONS = [
    ("copy", "c", "the same image", "yes"),
    ("recolour", "r", "same drawing, different colours", ""),
    ("frame", "f", "same subject, another frame or pose", ""),
    ("different", "d", "two different images", "no"),
]


def pairs_view(args):
    from . import dupes as dupmod

    btns = "".join(
        f'<button data-kind="{k}" class="big"><b>{k}</b>'
        f"<small>{e(face)} &middot; {key}</small></button>"
        for k, key, face, _ in PAIR_ACTIONS)
    draw = "uniform" if (args.get("draw") or [""])[0] == "uniform" else "boundary"
    # the switch, not a url to know about: `?draw=` fails
    # tests/test_browse_reachable.py without it, which is the rule
    queues = "".join(
        f'<a href="{u}" class="{"on" if k == draw else ""}">{n}</a>'
        for k, u, n in (("boundary", "/pairs", "at the boundary"),
                        ("uniform", "/pairs?draw=uniform", "audit: any retirement")))
    ask = (f"the {PAIR_N} strongest pairs still standing, interleaved with a "
           "sample of the ones already retired" if draw == "boundary" else
           "retirements drawn evenly from the whole pass, not from the "
           "boundary - entry 16's audit")
    body = f"""<div class="filters">
  <span class="f wide"><span>queue</span><span class="seg">{queues}</span></span>
  <span class="f"><span class="sub">{ask}</span></span>
  <span class="sp"></span><span id="bar" class="sub">loading&hellip;</span>
</div>
<div class="goal"><span id="audit" class="sub"></span></div>
<div class="goal"><span id="goal" class="sub">loading&hellip;</span></div>
<div id="pairwrap">
  <div class="pairdeck">
    <figure><img id="ia"><figcaption class="sub">left</figcaption></figure>
    <figure><img id="ib"><figcaption class="sub">right</figcaption></figure>
  </div>
  <div class="sub" id="meta"></div>
  <div id="auto" class="autoline"></div>
  <div class="actbar"><div class="row">{btns}</div>
    <div class="row"><button data-act="skip">skip &middot; s</button>
      <button data-act="reject" class="danger">reject both &middot; shift+X
        <small>neither is worth keeping</small></button></div></div>
</div>
<details open>
  <summary>does the exact test agree with you?</summary>
  <p class="hint">Rows are what <code>variants.relation()</code> proved,
  columns what you said. <b>copy</b> and <b>recolour</b> are proofs, so
  anything off the diagonal there is a bug rather than a difference of
  opinion. <code>undecided</code> is the half no test can reach &mdash; that
  row is the measurement, and it is the only one labels can supply.</p>
  <p class="hint"><b>at worst</b> is the 95% lower bound on that precision and
  it is the column the bar is read off: a class is measured when it clears
  <b>0.98</b>, and 32 of 32 is a point estimate of 1.000 with a bound of 0.891.
  <b>cards left</b> is what closing that gap costs in cards if none of them
  disagrees &mdash; 183 from nothing, because the bound on a clean run is
  0.025<sup>1/n</sup> and nothing else. A class that has already missed shows a
  larger number, and there the misses are the thing to read rather than a count
  to label past. <code>recolour-merged</code> is a recolour whose colour map
  merged two shades, so answering <b>recolour</b> agrees with it.</p>
  <div class="scroll"><table class="tbl" id="matrix"></table></div>
  <p class="note" id="calnote"></p>
  <p class="hint">Only <b>copy</b> counts as a duplicate for the cosine
  cut-off. A recolour is a second drawing of the same thing in different
  colours &mdash; the best positive pair the embedder fine-tune will ever get,
  and a different answer to the colour half of what <code>attrs</code>
  conditions on. Retiring one is one stage deleting another stage's training
  data. The relation buttons move nothing; they measure. <b>reject both</b> is
  the exception, and it is a judgement about the art rather than the pair -
  both images go to <code>rejects</code> under <code>manual_review</code>,
  which <code>pad restore</code> reverses.</p>
</details>
<script>const DRAW = {json.dumps(draw)};{PAIR_JS}</script>"""
    return shell("pad pairs", "/pairs", body, args, cls="label")


# --------------------------------------------------------------------- /cuts
#
# Entry 38. The re-clean changed `images.sheet` in all three directions, and
# the flips *to* sheet are the half that cuts artworks into cells. The flip
# rate is measured to a tenth of a point (docs/measured/pixels-and-sheets.md § 14bp) and says
# nothing at all about whether a flip is *right*: 36% of the new sheets in the
# negatives group are `_weak` lattices passed on a 0.02 sheetness margin, which
# is banner, comic strip and poster-collage shape. This asks a person, one
# image at a time, with the cut drawn where the detector found it.
#
# No pass is booked off this page. It writes an answer key and reports the
# precision with its exact lower bound; the bound times the group size is the
# number the decision is actually made on - how many artworks a booked pass
# would cut up.

CUT_ATTR = "sheet_cut"      # in `attributes`: the human answer key, no new DDL
# id, then what the detector proposed. Written by probes/sheet_dry.py, which
# defaults it into the store for exactly this reason.
CUT_FLIPS = "sheet_flips.csv"
# `grid` is not a shade of the other two. A sheet cut on the wrong lattice
# costs junk cells - two sprites in one, or one sprite in four - and a drawing
# cut at all costs the drawing; the pass is booked on the second number, so
# folding them together would hide the one that decides it. #2122786 is the
# case: really a sheet, proposed 6x13, cells holding more than one element.
CUT_ACTIONS = [
    ("sheet", "y", "a sheet, and this is the cut", "yes"),
    ("grid", "b", "a sheet, but not this grid", ""),
    ("art", "n", "one artwork: do not cut", "no"),
    ("unclear", "u", "cannot tell from this", ""),
]


# Entry 38's remainder, asked on the same page because it is the same eye and
# the same key: 388 of the 1,245 surviving sheets propose a *different* grid
# than the one on disk, and ~163 of those are `dims()`' floor rather than a
# real disagreement (docs/measured/pixels-and-sheets.md § 14br). A re-cut retires its cells'
# captions, vectors and attrs and remakes them, so a re-cut onto the grid that
# is already there is pure waste - which is why this question is two grids side
# by side and not one, and why it is a separate attr and a separate queue.
REGRID_ATTR = "sheet_regrid"
REGRID_FILE = "sheet_regrid.csv"     # written by probes/sheet_regrid.py
REGRID_ACTIONS = [
    ("recut", "r", "the proposed cut is better", "yes"),
    ("keep", "k", "the cut on disk is as good or better", "no"),
    ("unclear", "u", "cannot tell from this", ""),
]
@lru_cache(maxsize=1)
def regrid_queue():
    """The surviving sheets whose repaired pixels propose a different grid.

    Same shape as `cut_queue`, and `disk` instead of `was`: the question is not
    "is this a sheet" (it is, and it is already cut) but "is the proposed cut
    better than the one that exists".
    """
    path = dbmod.STORE / REGRID_FILE
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines()[1:]:
        id_, disk, new = line.strip().split(",")
        r, c = (int(x) for x in new.split("x"))
        out.append({"id": int(id_), "disk": disk, "grid": new, "cells": r * c,
                    "weak": min(r, c) == 1 or r * c < CUT_WEAK})
    out.sort(key=lambda it: (it["id"] * 2654435761) % 1000003)
    return out


@lru_cache(maxsize=1)
def cut_queue():
    """The proposed cuts, hash-ordered: [{id, was, grid, cells}].

    Only the flips *to* a grid. A flip the other way creates nothing and is
    already applied (§ 14bp), so asking about it would spend the reviewer's
    hour on the half of the entry that was never in doubt.
    """
    path = dbmod.STORE / CUT_FLIPS
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines()[1:]:
        id_, was, new = line.strip().split(",")
        if "x" not in new:
            continue
        r, c = (int(x) for x in new.split("x"))
        out.append({"id": int(id_), "was": was, "grid": new, "cells": r * c,
                    # the shape the detector is known to still get wrong, and
                    # the reason this page exists rather than a booked pass
                    "weak": min(r, c) == 1 or r * c < CUT_WEAK})
    # the same deterministic hash order /label draws in: straight down the csv
    # is id order, which is upload order, which is one scrape at a time.
    out.sort(key=lambda it: (it["id"] * 2654435761) % 1000003)
    return out


def cut_items(n=6, skip=(), mode="new"):
    """The next `n` proposals with no answer yet, and what to show for each."""
    from . import groups

    db = dbmod.connect()
    attr = CUT_ATTR if mode == "new" else REGRID_ATTR
    done = {r[0] for r in db.execute(
        "SELECT image_id FROM attributes WHERE attr=?", (attr,))}
    out = []
    for it in (cut_queue() if mode == "new" else regrid_queue()):
        if it["id"] in done or it["id"] in skip:
            continue
        row = db.execute("SELECT id, source, native_w, native_h, clean_path"
                         " FROM images WHERE id=?", (it["id"],)).fetchone()
        if not row or not row["clean_path"]:
            continue                  # retired or unrecleaned since the census
        # the vector lookup, not the pixels: this endpoint must not decode six
        # images to draw a list, and /cut/<id>.png is about to decode this one.
        score = groups.sheetness(db, it["id"])
        out.append({**it, "src": f"/cut/{it['id']}.png",
                    "plain": f"/f/{it['id']}?clean=1", "source": row["source"],
                    "disk_src": f"/cutdisk/{it['id']}.png",
                    "w": row["native_w"], "h": row["native_h"], "score": score})
        if len(out) >= n:
            break
    return out


@lru_cache(maxsize=64)
def cut_png(id_):
    """The image with its proposed cut drawn on it, or None if it is not one.

    Recomputes the verdict rather than trusting the csv: the csv is a census
    taken at a moment, and a row re-cleaned since then must not be judged
    against a cut nothing would make any more.
    """
    from . import groups

    db = dbmod.connect()
    row = db.execute("SELECT id, source, clean_path FROM images WHERE id=?",
                     (id_,)).fetchone()
    if not row or not row["clean_path"]:
        return None
    try:
        a = np.asarray(Image.open(row["clean_path"]).convert("RGBA"))
    except Exception:
        return None
    grid = groups.verdict(db, row, a)
    if not isinstance(grid, tuple):
        return None
    buf = io.BytesIO()
    groups.overlay(a, grid).save(buf, "PNG")
    return buf.getvalue()


@lru_cache(maxsize=64)
def cutdisk_png(id_, size=900):
    """The cut that is *on disk*: this sheet's cells, laid back out at their own
    (row, col) with a gutter between them.

    Not `groups.overlay` of the old grid, because the old grid is stored
    nowhere - `split` keeps `meta.cell`, not the boxes it cut on, and the pixels
    that grid was computed from were overwritten by the re-clean. The cells are
    the honest half of the comparison anyway: they are exactly what a re-cut
    would retire. A gap is a cell `split()` dropped as blank or repeated, which
    is also the floor `dims()` reads too small (docs/measured/pixels-and-sheets.md § 14br).
    """
    db = dbmod.connect()
    cells = []
    for r in db.execute(
            "SELECT coalesce(clean_path, path) p, json_extract(meta,'$.cell') c"
            " FROM images WHERE json_extract(meta,'$.sheet_of')=?", (id_,)):
        try:
            cells.append((json.loads(r["c"]), Image.open(r["p"]).convert("RGBA")))
        except Exception:
            continue                        # a retired or unreadable cell
    cells = [(c, im) for c, im in cells if c]
    if not cells:
        return None
    rows = max(c[0] for c, _ in cells) + 1
    cols = max(c[1] for c, _ in cells) + 1
    w = max(im.width for _, im in cells)
    h = max(im.height for _, im in cells)
    f = max(1, size // max(w * cols, h * rows))     # integer, like the gallery
    g = max(2, f)                                   # the gutter, and the grid
    sheet = Image.new("RGBA", (cols * (w * f + g) + g, rows * (h * f + g) + g),
                      (255, 45, 149, 255))          # the same pink as overlay()
    for (r_, c_), im in cells:
        im = im.resize((im.width * f, im.height * f), Image.NEAREST)
        # onto an opaque tile first: a sprite is mostly transparent, and pasted
        # straight onto the pink the grid lines would run through the art
        tile = Image.new("RGBA", (w * f, h * f), (26, 26, 30, 255))
        tile.paste(im, (0, 0), im)
        sheet.paste(tile, (g + c_ * (w * f + g), g + r_ * (h * f + g)))
    buf = io.BytesIO()
    sheet.save(buf, "PNG")
    return buf.getvalue()


def cut_save(d):
    """One human answer per image, in the table that already holds them."""
    attr = CUT_ATTR if d.get("mode", "new") == "new" else REGRID_ATTR
    with writer() as db:
        db.execute("INSERT OR REPLACE INTO attributes(image_id, attr, value, at)"
                   " VALUES (?,?,?,?)",
                   (int(d["id"]), attr, d["kind"], time.time()))
        # `writer()` is closing(), not a transaction: without this the save
        # answers 200 and writes nothing.
        db.commit()
    return True


def cut_stats():
    """Precision per group, its exact lower bound, and what that costs.

    `unclear` is not a trial: it is the reviewer saying the question was not
    answerable from the image, and counting it either way would be answering
    for them. It is reported separately because a lot of it means the queue is
    asking the wrong thing.
    """
    from scipy.stats import binomtest

    queue = cut_queue()
    was = {it["id"]: it["was"] for it in queue}
    rows = collections.Counter(it["was"] for it in queue)
    cells = collections.Counter()
    weak = collections.Counter()
    for it in queue:
        cells[it["was"]] += it["cells"]
        weak[it["was"]] += it["weak"]
    got = collections.defaultdict(collections.Counter)
    for r in q("SELECT image_id, value FROM attributes WHERE attr=?", (CUT_ATTR,)):
        if r[0] in was:
            got[was[r[0]]][r[1]] += 1
    out = []
    for g in ("suspected", "not"):
        c = got[g]
        k, n = c["sheet"], c["sheet"] + c["grid"] + c["art"]
        # float(): scipy hands back np.float64 and json.dumps refuses it
        lo = float(binomtest(k, n).proportion_ci()[0]) if n else None
        # two failure modes, two bounds. `worst` is every row a booked pass
        # gets wrong; `worst_art` only the drawings it cuts up, which is the
        # unrecoverable half and the one entry 38 is booked on.
        art = float(binomtest(k + c["grid"], n).proportion_ci()[0]) if n else None
        out.append({"was": g, "rows": rows[g], "cells": cells[g],
                    "weak": weak[g], "n": n, "k": k, "unclear": c["unclear"],
                    "bad": c["grid"], "prec": k / n if n else None, "low": lo,
                    "worst": None if lo is None else int(round((1 - lo) * rows[g])),
                    "worst_art": None if art is None else int(round((1 - art) * rows[g]))})
    return {"groups": out, "judged": sum(sum(c.values()) for c in got.values()),
            "total": len(queue)}


def regrid_stats():
    """How many of the 388 proposed re-cuts are worth their cells.

    `keep` is not a failure of the detector - a re-cut that lands on the grid
    already on disk is *correct* and still pure waste, because it retires the
    cells' captions, vectors and attrs to remake the same pixels. So the number
    the entry is read off is the share worth doing and its exact lower bound
    against the whole queue: `worth` re-cuts to book, `waste` cells' worth of
    caption and vector to spend for nothing if all 388 are booked blind.
    """
    from scipy.stats import binomtest

    queue = regrid_queue()
    ids = {it["id"] for it in queue}
    cells = {it["id"]: it["cells"] for it in queue}
    got, keep_cells = collections.Counter(), 0
    for r in q("SELECT image_id, value FROM attributes WHERE attr=?", (REGRID_ATTR,)):
        if r[0] in ids:
            got[r[1]] += 1
            keep_cells += cells[r[0]] if r[1] == "keep" else 0
    k, n = got["recut"], got["recut"] + got["keep"]
    lo = float(binomtest(k, n).proportion_ci()[0]) if n else None
    return {"total": len(queue), "cells": sum(cells.values()),
            "judged": n + got["unclear"], "n": n, "recut": k,
            "keep": got["keep"], "unclear": got["unclear"],
            "share": k / n if n else None, "low": lo,
            "worth": None if lo is None else int(round(lo * len(queue))),
            "waste": None if not n else int(round((1 - k / n) * len(queue)))}


CUT_JS = r"""
let Q = [], cur = null, skipped = [], sess = 0, t0 = 0, pre = new Image();
const $ = s => document.querySelector(s);
const esc = t => String(t).replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'}[c]));

async function fill() {
  if (Q.length > 2) return;
  const r = await fetch('/cuts/queue.json?q=' + MODE + '&n=6&skip=' + skipped.join(','));
  const got = await r.json();
  const have = new Set(Q.map(i => i.id));
  Q.push(...got.filter(i => !have.has(i.id)));
}

function render() {
  cur = Q[0];
  if (!cur) { $('#cutwrap').innerHTML = '<h3>nothing left to judge</h3>'
    + '<p class="hint">Every proposed cut has an answer. Re-run '
    + '<code>probes/sheet_dry.py</code> after a detector change for a new list.'
    + '</p>'; return; }
  $('#img').dataset.bare = ''; $('#img').src = cur.src;
  if (MODE === 'regrid') $('#disk').src = cur.disk_src;
  $('#meta').innerHTML = '#' + cur.id + ' &middot; ' + esc(cur.source)
    + ' &middot; ' + cur.w + '&times;' + cur.h + ' &middot; proposed <b>'
    + esc(cur.grid) + '</b> = ' + cur.cells + ' cells &middot; '
    + (MODE === 'regrid' ? 'on disk <b>' + esc(cur.disk) + '</b>'
       : 'was <b>' + esc(cur.was === 'not' ? 'not a sheet' : 'suspected') + '</b>');
  // the detector's own confidence, shown rather than hidden: this page exists
  // to score it, and a reviewer who cannot see where it was unsure cannot say
  // that is where it is wrong.
  $('#auto').innerHTML = (cur.weak
      ? '<b>weak lattice</b> &mdash; a strip or a 2x2, decided by the '
        + 'embedding rather than by geometry'
      : 'strong lattice &mdash; geometry alone, no vote needed')
    + ' &middot; sheetness ' + (cur.score === null ? '<b>no vector</b>'
      : '<b>' + cur.score.toFixed(4) + '</b> (cut-off 0.02)');
  if (Q[1]) pre.src = Q[1].src;
}

async function commit(kind) {
  if (!cur) return;
  const id = cur.id;
  Q.shift(); sess++; t0 = t0 || Date.now();
  render();
  await fetch('/cuts/save', {method: 'POST',
    body: JSON.stringify({id: id, kind: kind, mode: MODE})});
  fill(); tally();
}

async function tally() {
  const s = await (await fetch('/cuts/stats.json?q=' + MODE)).json();
  const rate = t0 ? (sess / ((Date.now() - t0) / 60000)).toFixed(1) : '–';
  $('#bar').textContent = sess + ' this session · ' + rate + '/min · '
    + s.judged + ' of ' + s.total.toLocaleString() + ' judged';
  if (MODE === 'regrid') return regrid_tally(s);
  $('#matrix').innerHTML = '<tr><th>flips from</th><th>rows</th><th>cells</th>'
    + '<th>weak</th><th>judged</th><th>bad grid</th><th>precision</th>'
    + '<th>at worst</th><th>rows wrong</th><th>artworks cut</th></tr>'
    + s.groups.map(g => '<tr><td>' + esc(g.was === 'not' ? 'not a sheet' : 'suspected')
      + '</td><td class="n">' + g.rows.toLocaleString() + '</td>'
      + '<td class="n">' + g.cells.toLocaleString() + '</td>'
      + '<td class="n">' + (100 * g.weak / g.rows).toFixed(0) + '%</td>'
      + '<td class="n">' + g.n + (g.unclear ? ' <span class="sub">+' + g.unclear
          + ' unclear</span>' : '') + '</td>'
      + '<td class="n">' + g.bad + '</td>'
      + '<td class="n">' + (g.prec === null ? '–' : g.prec.toFixed(3)) + '</td>'
      + '<td class="n">' + (g.low === null ? '–' : g.low.toFixed(3)) + '</td>'
      + '<td class="n">' + (g.worst === null ? '–'
          : '&le; ' + g.worst.toLocaleString()) + '</td>'
      + '<td class="n">' + (g.worst_art === null ? '–'
          : '&le; ' + g.worst_art.toLocaleString()) + '</td></tr>').join('');
  const todo = s.groups.filter(g => g.n < 30);
  $('#goal').innerHTML = todo.length
    ? 'a bound worth quoting needs about 30 answers per group: '
      + todo.map(g => esc(g.was) + ' <b>+' + (30 - g.n) + '</b>').join(' · ')
    : 'both groups have a bound — read <b>artworks cut</b> and decide';
}

function regrid_tally(s) {
  $('#matrix').innerHTML = '<tr><th>queue</th><th>cells at risk</th>'
    + '<th>judged</th><th>re-cut</th><th>keep</th><th>share</th>'
    + '<th>at worst</th><th>worth cutting</th><th>wasted re-cuts</th></tr>'
    + '<tr><td class="n">' + s.total.toLocaleString() + '</td>'
    + '<td class="n">' + s.cells.toLocaleString() + '</td>'
    + '<td class="n">' + s.n + (s.unclear ? ' <span class="sub">+' + s.unclear
        + ' unclear</span>' : '') + '</td>'
    + '<td class="n">' + s.recut + '</td><td class="n">' + s.keep + '</td>'
    + '<td class="n">' + (s.share === null ? '–' : s.share.toFixed(3)) + '</td>'
    + '<td class="n">' + (s.low === null ? '–' : s.low.toFixed(3)) + '</td>'
    + '<td class="n">' + (s.worth === null ? '–' : '&ge; ' + s.worth) + '</td>'
    + '<td class="n">' + (s.waste === null ? '–' : '&asymp; ' + s.waste)
    + '</td></tr>';
  $('#goal').innerHTML = s.n < 30
    ? 'a bound worth quoting needs about 30 answers: <b>+' + (30 - s.n) + '</b>'
    : 'read <b>wasted re-cuts</b> against <b>worth cutting</b> and book or drop';
}

const KEYS = MODE === 'regrid' ? {r: 'recut', k: 'keep', u: 'unclear'}
                              : {y: 'sheet', b: 'grid', n: 'art', u: 'unclear'};
document.addEventListener('click', e => {
  const b = e.target.closest('[data-kind]');
  if (b) { e.preventDefault(); return commit(b.dataset.kind); }
  const s = e.target.closest('[data-act="skip"]');
  if (s) { e.preventDefault(); skipped.push(cur.id); Q.shift(); render(); fill(); }
  const g = e.target.closest('[data-act="grid"]');
  if (g) { e.preventDefault(); toggle(); }
});
// the overlay hides the thing it is asking about - a cell boundary drawn
// through a face is how a portrait reads as a 2x2 sheet - so one key takes it
// off and puts it back. A flag rather than comparing `img.src`: the browser
// resolves that to an absolute url and it never equals the relative one.
function toggle() { const i = $('#img');
  i.dataset.bare = i.dataset.bare ? '' : '1';
  i.src = i.dataset.bare ? cur.plain : cur.src; }
document.addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
  if (KEYS[e.key]) { e.preventDefault(); return commit(KEYS[e.key]); }
  if (e.key === 's') { skipped.push(cur.id); Q.shift(); render(); fill(); }
  if (e.key === 'g') { e.preventDefault(); toggle(); }
});
fill().then(() => { render(); tally(); });
"""


def cuts_view(args):
    mode = "regrid" if (args.get("q") or [""])[0] == "regrid" else "new"
    btns = "".join(
        f'<button data-kind="{k}" class="big {cls}"><b>{k}</b>'
        f"<small>{e(face)} &middot; {key}</small></button>"
        for k, key, face, cls in (CUT_ACTIONS if mode == "new" else REGRID_ACTIONS))
    src, probe = ((CUT_FLIPS, "sheet_dry") if mode == "new"
                  else (REGRID_FILE, "sheet_regrid"))
    warn = "" if (dbmod.STORE / src).exists() else (
        f'<p class="hint">No <code>{src}</code> in the store yet &mdash;'
        f' run <code>.venv/bin/python -m probes.{probe}</code> (minutes of'
        ' one core, read-only) to build the list.</p>')
    ask = ("every image the re-clean turned into a sheet, with the cut drawn"
           " where the detector found it" if mode == "new" else
           "the cut on disk, left, against the cut the repaired pixels propose")
    deck = ('<figure><img id="disk"><figcaption class="sub">the cells on disk'
            " &mdash; gaps are cells <code>split()</code> dropped"
            "</figcaption></figure>" if mode == "regrid" else "")
    # the same segmented switch /label carries, and for the same reason: `?q=`
    # is a property of this view's work, not a url to know about
    queues = "".join(
        f'<a href="{u}" class="{"on" if k == mode else ""}">{n}</a>'
        for k, u, n in (("new", "/cuts", "is it a sheet?"),
                        ("regrid", "/cuts?q=regrid", "is it the right cut?")))
    body = f"""<div class="filters">
  <span class="f wide"><span>queue</span><span class="seg">{queues}</span></span>
  <span class="f"><span class="sub">{ask}</span></span>
  <span class="sp"></span><span id="bar" class="sub">loading&hellip;</span>
</div>
<div class="goal"><span id="goal" class="sub">loading&hellip;</span></div>
{warn}
<div id="cutwrap">
  <div class="cutdeck">{deck}<figure><img id="img">
    <figcaption class="sub">press <b>g</b> to see it without the grid</figcaption>
  </figure></div>
  <div class="sub" id="meta"></div>
  <div id="auto" class="autoline"></div>
  <div class="actbar"><div class="row">{btns}</div>
    <div class="row"><button data-act="skip">skip &middot; s</button>
      <button data-act="grid">grid on / off &middot; g</button></div></div>
</div>
<details open>
  <summary>what these answers decide</summary>
  {REGRID_HELP if mode == "regrid" else CUT_HELP}
  <div class="scroll"><table class="tbl" id="matrix"></table></div>
</details>
<script>const MODE = {json.dumps(mode)};{CUT_JS}</script>"""
    return shell("pad cuts", "/cuts", body, args, cls="label")


CUT_HELP = """<p class="hint">Nothing on this page moves an image. It writes one row per
  answer into <code>attributes</code> under <code>{CUT_ATTR}</code>, and the
  table below is the yardstick entry 38 is gated on: <b>precision</b> is how
  often a proposed cut is the right cut, <b>at worst</b> its
  exact 95% lower bound, <b>rows wrong</b> that bound against the whole group,
  and <b>artworks cut</b> the same for the drawings alone &mdash; how many
  drawings a booked pass would cut into cells if the true rate is as bad as
  the answers still allow. A sheet on the wrong lattice (<b>b</b>) counts
  against the cut but not against that last number: it makes junk cells, which
  a re-cut fixes, not a drawing in 30 pieces. That is the number the
  pass is booked or refused on, because the trade this detector already made
  once is that a missed sheet is recoverable and an artwork cut into 30 pieces
  is garbage in the corpus forever.</p>
  <p class="hint"><b>weak</b> is the share of the group decided by the
  embedding rather than by geometry &mdash; a 1xN strip or a 2x2, passed on a
  0.02 sheetness margin. If the two groups' precisions differ, that column is
  the reason, and the cheap pass is the one with less of it.</p>"""

# The re-grid queue is a different trade and the page has to say so: the cut is
# not in doubt here, the *cost of redoing it* is.
REGRID_HELP = """<p class="hint">Nothing on this page moves an image either. It
  writes one row per answer under <code>sheet_regrid</code>, and the question is
  not whether this is a sheet &mdash; it is one, and it is already cut. It is
  whether the cut the repaired pixels propose is <i>better than the one on
  disk</i>. <code>pad split --redo</code> retires every cell it replaces, taking
  its captions, vectors and <code>attrs</code> with it, so a re-cut that lands
  on the grid already there is correct and still pure waste: <b>wasted
  re-cuts</b> is that share over the whole queue, <b>worth cutting</b> its exact
  95% lower bound. About two in five are expected to be waste before a single
  answer is given &mdash; <code>dims()</code> reads the cut from the cells that
  survived and <code>split()</code> drops the blank and repeated ones, so a
  sheet with one empty frame reads as a smaller grid than it was cut on
  (docs/measured/README.md &sect; 14br).</p>"""


# Ordering is always "most similar first" now. It used to flip with the method
# and with whether a cosine floor was set, which made sense while the table
# still held pairs above the veto - the borderline was somewhere in the middle
# of it. `pad dupes --apply` deletes the rows of every pair it retires, so
# everything at or above VETO is gone and the borderline is simply the top.
COSINE = ("clip", "text")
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
            f'<a class="btn" href="/pairs">judge in /pairs</a>')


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

    by = q("SELECT method, count(*) FROM dupes GROUP BY 1 ORDER BY 2 DESC")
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
    w, p = ["method=?", "cos IS NOT NULL", "cos > -2"], [method]
    if cos:
        w.append("cos >= ?")
        p.append(float(cos))
    if cut:
        w.append("score >= ?" if method in COSINE else "score <= ?")
        p.append(float(cut))
    if sheets == "no":
        # nonzero and non-null: 0 is "examined, not a sheet", -1 "suspected",
        # n "cut into n cells" - only the first is safe to keep here
        w.append("NOT EXISTS (SELECT 1 FROM images i WHERE i.id IN (d.a, d.b)"
                 " AND ifnull(i.sheet, 0) <> 0)")
    if seen != "all":
        w.append(("NOT " if seen == "todo" else "")
                 + "EXISTS (SELECT 1 FROM pair_verdicts v"
                   "  JOIN images ia ON ia.path = v.a JOIN images ib ON ib.path = v.b"
                   "  WHERE (ia.id = d.a AND ib.id = d.b)"
                   "     OR (ia.id = d.b AND ib.id = d.a))")
    where = " AND ".join(w)
    # PAGE+1 rows instead of a count(*): the filtered count is the only thing on
    # this page that has to touch all 20M rows of the method (57s for sheets=no,
    # 7.6s for a cut), and it buys nothing a "next" link does not.
    n = dict(by).get(method, 0)
    # the ORDER BY/LIMIT is its own subquery so that idx_dupes_cos drives it and
    # the sheet labels are 120 lookups. Joined flat, the planner led with `images`
    # and the first page went from 0.5s to 2.9s.
    rows = q(f"SELECT d.a, d.b, d.score, d.cos, ifnull(ia.sheet, 0),"
             f" ifnull(ib.sheet, 0), ia.path, ib.path"
             f" FROM (SELECT a, b, score, cos FROM dupes d WHERE {where}"
             f"  ORDER BY cos DESC, a LIMIT {PAGE + 1} OFFSET {page * PAGE}) d"
             f" JOIN images ia ON ia.id = d.a JOIN images ib ON ib.id = d.b"
             f" ORDER BY d.cos DESC, d.a", p)
    more, rows = len(rows) > PAGE, rows[:PAGE]
    verdicts = dupmod.judged(dbmod.connect(), [(r[6], r[7]) for r in rows])
    fmt = (lambda s: f"{s:.4f}") if method in COSINE else (lambda s: f"{s:.0f} bits")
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
        f"{dupe_buttons(a, b, verdicts.get(tuple(sorted((pa, pb)))))}"
        f"{rej_button(b)}</div></div>"
        for a, b, score, c, sa, sb, pa, pb in rows
        if a not in HIDDEN and b not in HIDDEN)

    keep = {"method": [method], "judged": [seen], **({"cut": [cut]} if cut else {}),
            **({"cos": [cos]} if cos else {}), **({"sheets": [sheets]} if sheets else {})}
    bar = f"""<form class="filters">
{sel("method", [(r[0], f"{r[0]} ({r[1]:,})") for r in by], method, "matched by")}
{sel("judged", JUDGED_FILTER, seen, "show pairs")}
<label class="f"><span>min cosine</span>
  <input type="number" name="cos" step="0.001" min="0" max="1" style="width:7rem"
         value="{e(cos)}" placeholder="none"></label>
<label class="f"><span>{"min" if method in COSINE else "max"} hash score</span>
  <input type="number" name="cut" step="1" style="width:7rem" value="{e(cut)}"
         placeholder="none"></label>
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
    return shell("pad dupes", "/dupes", body + DUPE_JS, args)


DUPE_JS = """<script>
(function () {
  const card = document.getElementById('cal');
  const pct = x => x === null ? '\u2013' : x.toFixed(3);

  async function cal() {
    const d = await (await fetch('/dupes/calibration.json')).json();
    card.innerHTML = '<h4>where the cut-off belongs</h4>' + (d.judged
      ? '<div class="scroll"><table class="tbl"><tr><th>cut-off</th>'
        + '<th>judged at or above</th><th>really duplicates</th>'
        + '<th>precision</th><th>real duplicates below it</th></tr>'
        + d.rows.map(r => '<tr' + (r.veto ? ' class="now"' : '') + '><td>'
            + r.cut.toFixed(3) + (r.veto ? ' &larr; in force' : '')
            + '</td><td class="n">' + r.n + '</td><td class="n">' + r.k
            + '</td><td class="n">' + pct(r.prec) + '</td><td class="n">'
            + r.missed + '</td></tr>').join('')
        + '</table></div><p class="note">' + d.note + '</p>'
      : '<p class="note">Nothing judged yet. Rule on a few pairs below and this '
        + 'fills in: precision is what the cut-off is chosen on.</p>');
  }

  cal();
})();
</script>"""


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
        n = db.execute("SELECT count(*) FROM dupes WHERE cos >= ?", (pick,)
                       ).fetchone()[0]
        note = (f"The lowest cut-off still holding 0.95 precision is "
                f"<b>{pick:.3f}</b>, against <b>{dupmod.VETO}</b> in force. "
                f"{n:,} pairs sit at or above it. Lower is better as long as the "
                "precision holds - every step up costs real duplicates, which is "
                "the last column. Changing it is an edit to <code>dupes.VETO</code> "
                "and a <code>pad dupes --apply</code> run, deliberately: nothing "
                "here retires anything.")
    return {"rows": rows, "judged": judged, "note": note}


def groups_view(args):
    """Sprite sheets, as sheets: the cut cells next to each other, which is the
    only way to see that a cut was wrong."""
    page = int((args.get("p") or ["0"])[0])
    kind = (args.get("kind") or [""])[0]
    w, p = ("kind = ?", [kind]) if kind else ("1", [])
    n = q(f"SELECT count(*) FROM groups WHERE {w}", p)[0][0]
    gs = q(f"SELECT id, kind, size FROM groups WHERE {w} ORDER BY id DESC"
           f" LIMIT 12 OFFSET {page * 12}", p)
    kinds = q("SELECT kind, count(*) FROM groups GROUP BY 1 ORDER BY 2 DESC")
    blocks = []
    for g in gs:
        cells = q("SELECT id FROM images WHERE group_id = ? ORDER BY id LIMIT 24", (g["id"],))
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
    """Nearest neighbours in SigLIP2 space. A brute-force vec0 scan over 1.2M
    vectors is ~14s idle and **280s measured with both pipeline lanes at full
    tilt** (2026-09-09, id 155, 12 neighbours, http 200), so it is a separate
    fetch the detail page makes on demand rather than part of rendering it.

    `emb_image`, not `emb_naflex`: this view and `pad search --on` were the
    whole consumer list for a second full-corpus encoder pass (~5.3h a pass,
    re-run in full after every re-clean and re-split), and `pad search` already
    defaulted to `emb_image`. The naflex stage is retired; the vectors it did
    write are kept, so `--on emb_naflex` still answers for the rows that have
    one.

    The repoint is not free *here*: `emb_naflex` was a later stage and so held
    fewer vectors, and now it is frozen while `emb_image` keeps growing, so this
    scan gets slower as the corpus does. That is one on-demand page against
    5.3h of card a pass, which is why it went the way it did - but an ANN index
    is the fix if this page is ever wanted interactively, and it is DDL, so it
    belongs in TODO entry 41's migration window rather than on its own.
    """
    rows = q("SELECT image_id, distance FROM emb_image WHERE embedding MATCH"
             " (SELECT embedding FROM emb_image WHERE image_id = ?) AND k = ?",
             (id_, k))
    return "".join(
        f'<a href="/i/{r[0]}" target="_blank" title="cosine distance {r[1]:.3f}">'
        f'<img loading="lazy" src="/t/{r[0]}"></a>' for r in rows if r[0] != id_) \
        or "<i>not embedded yet</i>"
