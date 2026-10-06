"""The review UI's shared half: the page shell, the helpers, the static files.

Split out of `browse.py` on 2026-09-14 (TODO entry 54), which was 3,353 lines
for eleven independent surfaces. This module is what all of them stand on and
imports nothing of theirs, so the rest of the package is a DAG:
`browse_util` -> `browse_views` -> `browse_review` -> `browse_dash` ->
`browse_label` -> `browse`. Read `browse.py` first; it is the server and the
docstring that explains the whole thing.
"""
import contextlib
import html
import io
import json
import time
import urllib.parse
from pathlib import Path
from functools import lru_cache

import numpy as np
from PIL import Image

from . import db as dbmod
from . import ingest
from . import outliers as out

PAGE = 60
# The gallery's cells are --cell wide (app.css), so what is served has to cover
# what a cell can stretch to - at 96 the sprites were being blown up past their
# own pixels by the layout itself.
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

# Pico supplies the typography, forms, buttons and the dark-theme machinery;
# app.css is our layer on top of it (the sprite grid, the cards, the labelling
# deck). Served from here rather than a CDN: Chart.js already degrades to blank
# canvases offline, and a layout that does the same would make the tool
# unusable rather than plainer.
STATIC = ("pico.min.css", "app.css",
          "label.js", "pair.js", "cut.js", "dupe.js", "ab.js")


def static(name):
    """One of the eight static files, by exact name, with its content type.

    A membership test, not a path join: this process already serves files the
    database names, and a second file server whose argument comes from the url
    is how the first one becomes a directory traversal.

    The first four `.js` were 880 lines of javascript inside python string literals,
    which no tool could read as javascript; they are read per request rather
    than at import, so editing one needs a browser reload and not
    ./restart-browse.sh (the html around them still does).
    """
    if name not in STATIC:
        return None, None
    kind = "text/javascript" if name.endswith(".js") else "text/css"
    return (Path(__file__).parent / "static" / name).read_bytes(), kind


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
# /pairs, /cuts and /ab have no tab: what is still owed of them is dealt as
# /label cards, and their tables are linked from its "stats & help"
VIEWS = (("/", "overview"), ("/images", "images"), ("/label", "label"),
         ("/labels", "labels"), ("/groups", "sheets"), ("/dupes", "dupes"),
         ("/outliers", "outliers"), ("/rejects", "rejects"))


def nav(here="", args=None):
    """The top bar: every view and the cache control.

    One definition, so the views cannot drift - and nothing in this app is
    reachable only by knowing a url to type. The tabs scroll sideways on a
    phone instead of collapsing into a menu: nine destinations behind a
    hamburger is the same hiding this bar exists to undo.
    """
    tabs = "".join(f'<a href="{u}" class="{"on" if u == here else ""}"'
                   f'{" aria-current=\"page\"" if u == here else ""}>{e(n)}</a>'
                   for u, n in VIEWS)
    mark = (
        '<svg class="brand-mark" viewBox="0 0 24 24" width="25" height="25" '
        'aria-hidden="true">'
        '<path d="M3 12 L12 3 L12 12 Z" fill="var(--accent)"/>'
        '<path d="M12 3 L21 12 L12 12 Z" fill="var(--brand-4)"/>'
        '<path d="M21 12 L12 21 L12 12 Z" fill="var(--brand-3)"/>'
        '<path d="M12 21 L3 12 L12 12 Z" fill="var(--brand-2)"/></svg>')
    return (f'<header class="topbar">'
            f'<a class="brand" href="/">{mark}'
            '<span class="brand-name">pad</span></a>'
            f'<nav class="tabs">{tabs}</nav>'
            f'<span class="tools">{refresh_btn(here, args)}</span></header>')


CHARTJS = "https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js"
# when the corpus-wide aggregate caches were last filled - what the refresh
# button reports, so a dashboard of yesterday's numbers says so. Here rather
# than with the dashboards that fill them: `refresh_btn` is on every page, and
# `browse_dash.clear_caches` reaches back through `touch()` instead, which is
# the one write and keeps this module a leaf.
CACHED_AT = time.time()


def touch():
    global CACHED_AT
    CACHED_AT = time.time()


def head(title):
    """Everything before the top bar: stylesheets, theme, Chart.js.

    One theme, dark, pinned before the body paints: Pico's dark rules are
    `:root:not([data-theme=light])` under a `prefers-color-scheme` query, so
    an OS set to light would otherwise serve Pico's light palette under our
    dark tokens. Set after the paint it is a white flash on a tool that is
    used in the dark.
    """
    return (f"<title>{e(title)}</title>"
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta name="color-scheme" content="dark">'
            '<link rel="stylesheet" href="/static/pico.min.css">'
            '<link rel="stylesheet" href="/static/app.css">'
            "<script>document.documentElement.dataset.theme='dark'</script>"
            f'<script src="{CHARTJS}"></script><script>if(window.Chart){{'
            # the chart axes read the same tokens the page does, so retuning
            # the palette in app.css does not leave them behind
            "var c=getComputedStyle(document.documentElement);"
            "Chart.defaults.color=c.getPropertyValue('--dim')||'#9aa0ab';"
            "Chart.defaults.borderColor=c.getPropertyValue('--line')||'#33363e';"
            "Chart.defaults.font.family='system-ui,sans-serif';"
            "Chart.defaults.plugins.tooltip.displayColors=false;}</script>")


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


# One delegated listener for the whole app: the reject buttons. The grid is 60
# cells deep, so per-button handlers are 60 closures for one behaviour.
# Wrapped, because /label defines its own `toast` and `$`.
SCRIPT = """<script>
(function () {
  const toast = m => { const t = document.getElementById('toast');
    t.textContent = m; t.classList.add('on');
    clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove('on'), 2200); };

  const on = document.querySelector('.tabs a.on');
  if (on) on.scrollIntoView({inline: 'center', block: 'nearest'});

  document.addEventListener('click', e => {
    const u = e.target.closest('.rst');
    if (u) {
      e.preventDefault();
      u.disabled = true;
      fetch('/restore?id=' + u.dataset.id, {method: 'POST'}).then(r => {
        if (!r.ok) { u.disabled = false; u.textContent = 'failed'; return; }
        r.text().then(n => toast('#' + u.dataset.id + ' restored'
          + (n > 1 ? ' with ' + (n - 1) + ' cop' + (n > 2 ? 'ies' : 'y') : '')));
        const cell = u.closest('.cell');
        if (cell) cell.remove(); else u.textContent = 'restored \u2713';
      });
      return;
    }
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


def rst_button(id_):
    return f'<button class="rej rst" data-id="{int(id_)}">restore</button>'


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


def restore_image(id_):
    """`reject_image` backwards: this row, and the byte copies and recolours
    retired with it, back to live. Returns how many came back."""
    with writer() as db:
        row = db.execute("SELECT * FROM images WHERE id=? AND state <> 'live'",
                         (id_,)).fetchone()
        if not row:
            return 0
        ids = [i for _, i in ingest.restore(db, row["reason"], path=row["path"],
                                            copies=True) if i]
    HIDDEN.difference_update(ids)
    return len(ids)


def q(sql, args=()):
    # a fresh connection per query, so a reader sees the pipeline's and the
    # scraper's commits. It costs a millisecond.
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
    """`palette` is jsonb, so it arrives as a list - but a caller may still
    hand over the text form, and both are one line."""
    if isinstance(js, str):
        js = json.loads(js or "[]")
    out = []
    for c in (js or []):
        out.append(f'<span class="sw" style="background:{e(c[:7])}" title="{e(c)}"></span>')
    return "".join(out) or "-"


# Half a percent of `image_stats` pages: ~34k rows. What the sample is for here
# is a *median* per axis, whose standard error at 34k rows is under a hundredth
# of the MAD it is divided by, and the corpus version was a 4.97M x 20 fetch at
# 66.2s (docs/measured/bookkeeping.md § 14dz). What it costs is the reach of
# `/outliers`, which ranks the sample and nothing else: 34k images is 560 pages
# of a queue nobody has ever paged past the first ten of.
SCORE_SAMPLE = 0.5


@lru_cache(maxsize=1)
def _sample():
    """The axis matrix over every SCORE_SAMPLEth image. One read, two readers.

    `scoring` and `corpus_ref` are the same rows, and the fetch is the whole
    cost of both, so reading it twice was 9.8s where one read is 0.3s.
    """
    return out.matrix(dbmod.connect(), "i.state = 'live'", sample=SCORE_SAMPLE)


@lru_cache(maxsize=1)
def corpus_ref():
    """(scale per axis, raw median per axis, names), off the sample.

    The half a single image needs: with it, one row's z-scores are one
    primary-key lookup instead of the whole ranking (`outlier_panel`).
    """
    return out.corpus(None, mat=_sample())


@lru_cache(maxsize=1)
def scoring():
    """Z-scores over the sample, computed once per process.

    `?refresh=1` drops the cache after the pipeline has measured more images.
    """
    ref, med, _ = corpus_ref()
    ids, score, z, names, raw = out.scores(None, ref=ref, mat=_sample())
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

    cells = []
    for i in chunk:
        top = hot_axes(z[i], names, 3)
        tip = "; ".join(f"{n} z={v:+.1f}" for n, v in top)
        cells.append(
            f'<div class="cell"><a href="/i/{ids[i]}" target="_blank">'
            f'<img loading="lazy" src="/t/{ids[i]}"><div class="ov">'
            f'<div class="meta"><span class="z">{rank[i]:.1f}</span></div>'
            f'<div class="meta" title="{e(tip)}"><span>'
            f'{e(", ".join(n for n, _ in top)) or "-"}</span></div></div></a>'
            f'{rej_button(ids[i])}</div>')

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
# through pg's `content_tags` view, which is the same surface downstream users
# get, so the viewer cannot mean something different by "tag" than they do.
SCOPES = {
    "tag":    ("tag", "id IN (SELECT image_id FROM content_tags"
                      " WHERE kind = 'source' AND tag = ?)"),
    "obj":    ("object", "id IN (SELECT image_id FROM content_tags"
                         " WHERE kind = 'object' AND tag = ?)"),
    "st":     ("style", "id IN (SELECT image_id FROM image_facets"
                        " WHERE style = ?)"),
    "fam":    ("family", "id IN (SELECT image_id FROM image_side"
                         " WHERE meta->>'family' = ?)"),
    "author": ("author", "id IN (SELECT image_id FROM image_author"
                         " WHERE author = ?)"),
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
    """A json list facet, each term a filter link."""
    if isinstance(js, str):
        js = json.loads(js or "[]")
    return ", ".join(scoped(key, v) for v in (js or [])) or "-"


# `caption-joycaption` is left out on purpose: it is the sampled second opinion
# that is not meant to finish (see pipeline.STAGES), so requiring it would make
# "complete" empty forever. Every other stage is taken from the pipeline itself
# rather than restated here - a stage added there must not silently stop
# counting towards done.
SAMPLED = {"caption-joycaption"}


@lru_cache(maxsize=1)
def complete_ids():
    """Images no stage has work left on: through the pipeline and finished.

    Every stage's pending query ANDed together - fifteen partial-index probes
    now rather than the 8 seconds of anti-joins it was. Returned as ids rather than a predicate because
    there are a few hundred of them and an id list is what the filter can then
    apply for free.
    """
    from . import pipeline

    db = dbmod.connect()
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
               ("colours", "most colours")]
# `sort=grounded` still works for the urls cli.py and docs print; the bar asks
# it as "Caption mismatch" under More filters, since it filters as well as sorts.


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
    """The source dropdown, off `dash_sources`.

    `images.source` had no index, so this GROUP BY was a full scan: **22.4s at
    6.66M rows** (probes/browse_cost.py), rendered by the filter bar on every
    grid and outlier page - the largest single cost of loading the gallery,
    larger than the query the page is about. It is 35 rows of a materialized
    view now, up to an hour stale, which is what the owner asked for (§ 7)."""
    return [("", "all sources")] + [(r[0], r[0]) for r in
                                    q("SELECT source FROM dash_sources"
                                      " ORDER BY n DESC")]
