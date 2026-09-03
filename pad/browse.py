"""The review UI: look at what is actually in the library.

`pad browse`, then open localhost:8800. An overview dashboard (what is in the
store, what the pipeline has done to it, what it looks like statistically), the
corpus grid, the labels the models produced, the sprite sheets, the recorded
duplicates, the outlier ranking, and what the ingest filter threw away — plus a per-image detail page
that explains its outlier score axis by axis.

`/label` is the one view that writes rather than reads: one image at a time
against every caption anyone wrote about it, keystrokes on the wrong ones, and
the result is the hand-labelled ruler entry 14 is about (`verdicts`, and typed
subjects as `captions.model='gt-human'`).

stdlib http.server on purpose: this is a debug tool for one person on one
machine, and a web framework would be a dependency and a deploy story for a
page that is two SQL queries and an <img> grid.

The one thing it does not draw itself is charts: Chart.js comes from a CDN
<script> tag, because a plotting library is exactly the kind of thing not to
reimplement and a server-side one (matplotlib) would mean rendering, caching
and serving PNGs of things that want a tooltip. Offline, every panel still
renders its numbers and only the canvases stay blank.
"""
import html
import io
import json
import time
import urllib.parse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

from . import db as dbmod
from . import ingest
from . import outliers as out
from .align import GATE
from .dupes import VETO

PAGE = 60
THUMB = 160
MANUAL = "manual_review"   # the reason a human click writes to `rejects`

# ids rejected in this process. The score matrix is a 4-second corpus-wide
# computation, so a click drops the image from the views instead of paying to
# rebuild it; `?refresh=1` (or a restart) picks up the real state.
HIDDEN = set()

# meta comes from whatever dataset supplied it, so it has no fixed shape - these
# are just the keys worth showing first when they happen to exist.
META_FIRST = ["title", "description", "caption_normalized", "tags", "category",
              "author", "score", "flair", "page", "sub", "created"]

CSS = """
body{background:#15161a;color:#ddd;font:13px/1.5 system-ui,sans-serif;margin:0;padding:16px}
a{color:#7ab7ff;text-decoration:none} a:hover{text-decoration:underline}
input,select{background:#22242b;color:#ddd;border:1px solid #3a3d47;padding:5px 7px;border-radius:4px}
.grid{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
.cell{width:164px;background:#1d1f25;border-radius:6px;padding:4px;text-align:center}
.cell img,#big img{image-rendering:pixelated;background:
  repeating-conic-gradient(#2c2f36 0 25%,#24262c 0 50%) 0 0/16px 16px}
.cell img{max-width:156px;max-height:156px}
.cell div{font-size:11px;color:#888;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
table{border-collapse:collapse} td{vertical-align:top;padding:2px 10px 2px 0}
td:first-child{color:#888;white-space:nowrap} .sw{display:inline-block;width:15px;height:15px;
  border:1px solid #000;vertical-align:middle}
#big img{max-width:46vw;max-height:70vh}
.z{color:#ffb454;font-weight:bold} .zlo{color:#7ab7ff} .hint{color:#888;max-width:64em}
.axis td{padding:3px 12px 3px 0;border-bottom:1px solid #24262c}
.rej{background:#3a2226;color:#ff9a9a;border:1px solid #5a3a3f;border-radius:4px;
  font-size:11px;padding:1px 6px;cursor:pointer} .rej:hover{background:#5a2c33}
.tabs{display:inline-flex;gap:2px;margin-right:10px;vertical-align:middle}
.tabs a{background:#22242b;border:1px solid #3a3d47;border-radius:4px;padding:5px 11px}
.tabs a.on{background:#7ab7ff;border-color:#7ab7ff;color:#15161a;font-weight:bold}
.tabs a:hover{text-decoration:none;background:#2e313a} .tabs a.on:hover{background:#7ab7ff}
.chip{display:inline-block;background:#22242b;border:1px solid #3a3d47;
  border-radius:12px;padding:3px 9px;margin-left:6px;font-size:12px}
.cell.pair{width:340px} .cell.pair img{max-width:160px}
.cols{display:flex;gap:24px;flex-wrap:wrap} pre{white-space:pre-wrap;max-width:52em;margin:2px 0}
"""


def src_options(selected=""):
    """The source filter's <option> list — the same one on every view."""
    return "".join(f'<option {"selected" if selected == r[0] else ""}>{e(r[0])}</option>'
                   for r in q("SELECT source FROM images GROUP BY 1 ORDER BY count(*) DESC"))


def pager(path, args, page, more, d):
    """prev/next link for `path`, carrying the current filters. "" when off the end."""
    k = page + d
    if k < 0 or (d > 0 and not more):
        return ""
    u = {**{a: v[0] for a, v in args.items()}, "p": k}
    return f'<a href="{path}?{urllib.parse.urlencode(u)}">{"prev" if d < 0 else "next"}</a>'


def nav(here=""):
    """The top-level views, as tabs. One definition, so they cannot drift."""
    return '<span class="tabs">' + "".join(
        f'<a href="{u}" class="{"on" if u == here else ""}">{n}</a>'
        for u, n in (("/", "overview"), ("/images", "images"), ("/label", "label"),
                     ("/label?q=notpix", "notpix"), ("/labels", "labels"),
                     ("/groups", "sheets"), ("/dupes", "dupes"), ("/outliers", "outliers"),
                     ("/rejects", "rejects"))) + "</span>"


# one delegated listener, no per-button handler: the grid is 60 cells deep and
# this is a debug tool, not an app.
SCRIPT = """<script>
document.addEventListener('click', e => {
  const b = e.target.closest('.rej');
  if (!b) return;
  e.preventDefault();
  b.disabled = true;
  fetch('/reject?id=' + b.dataset.id, {method: 'POST'}).then(r => {
    const cell = b.closest('.cell');
    if (!r.ok) { b.disabled = false; b.textContent = 'failed'; return; }
    if (cell) cell.remove(); else b.textContent = 'rejected \u2713';
  });
});
</script>"""


def rej_button(id_):
    return f'<button class="rej" data-id="{int(id_)}">reject</button>'


def reject_image(id_):
    """Human verdict: move this image to `rejects` with the manual reason."""
    db = dbmod.connect()
    row = db.execute("SELECT * FROM images WHERE id=?", (id_,)).fetchone()
    if not row:
        return False
    ingest.retire(db, row, MANUAL)
    HIDDEN.add(int(id_))
    return True


def q(sql, args=()):
    # a fresh connection per query: WAL means this is how a reader sees the
    # pipeline's and scraper's commits, and it costs a millisecond.
    return dbmod.connect().execute(sql, args).fetchall()


@lru_cache(maxsize=4096)
def thumb(path, size):
    try:
        with Image.open(path) as im:
            im = im.convert("RGBA")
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
        return (f"<style>{CSS}</style><p>no stats yet — run "
                "<code>python -m pad outliers</code> (or the pipeline).")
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
    sel = order[page * PAGE:(page + 1) * PAGE]

    cells = []
    for i in sel:
        top = hot_axes(z[i], names, 3)
        tip = "; ".join(f"{n} z={v:+.1f}" for n, v in top)
        cells.append(
            f'<div class="cell"><a href="/i/{ids[i]}" target="_blank">'
            f'<img loading="lazy" src="/t/{ids[i]}"></a>'
            f'<div class="z">{rank[i]:.1f} {rej_button(ids[i])}</div>'
            f'<div title="{e(tip)}">{e(", ".join(n for n, _ in top)) or "-"}</div></div>')

    srcopts = src_options(args.get("src", [""])[0])
    axopts = "".join(f'<option {"selected" if axis == n else ""}>{e(n)}</option>'
                     for n in names)
    more = (page + 1) * PAGE < keep.sum()
    prev, nxt = (pager("/outliers", args, page, more, d) for d in (-1, 1))
    legend = "".join(
        f"<tr><td>{e(n)}</td><td>{e(out.AXES[n][2])}</td>"
        f"<td>{e(out.AXES[n][3])}</td><td>{e(out.AXES[n][4])}</td>"
        f"<td>{med[names.index(n)]:.4g}</td></tr>" for n in names)
    return f"""{head("pad outliers")}
<form>{nav("/outliers")}
<select name="axis"><option value="">combined score</option>{axopts}</select>
<select name="src"><option value="">all sources</option>{srcopts}</select>
<button>go</button> &nbsp; <a href="/outliers?refresh=1">recompute</a> &nbsp;
<b>{int(keep.sum()):,}</b> images with |z| &ge; {out.MILD} &nbsp; {prev} {nxt}</form>
<p class="hint">Every axis is scored as a robust z: how many median-absolute-deviations
this image sits from the corpus median. The combined score adds up only the part of each
|z| past {out.MILD}, in quadrature — so both "extreme on one axis" and "odd on many" rise
to the top. The number under each thumbnail is that score
{"(or |z| on " + e(axis) + ")" if axis in names else ""}; the labels are the axes driving it.</p>
<div class="grid">{"".join(cells)}</div>
{SCRIPT}
<h3>axes</h3><table class="axis"><tr><td>axis</td><td>measures</td>
<td>unusually low means</td><td>unusually high means</td>
<td>corpus median</td></tr>{legend}</table>"""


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
    ungrounded = bool(args.get("ungrounded"))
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
             if ungrounded else "id DESC")
    rows = q(f"SELECT id, width, height, n_colors, source FROM images WHERE {w}"
             f" ORDER BY {order} LIMIT {PAGE} OFFSET {page * PAGE}", p)
    return rows, n, page, term


def index(args):
    rows, n, page, term = search(args)
    opts = src_options(args.get("src", [""])[0])
    cells = "".join(
        f'<div class="cell"><a href="/i/{r["id"]}" target="_blank">'
        f'<img loading="lazy" src="/t/{r["id"]}"></a>'
        f'<div title="{e(r["source"])}">{r["width"]}x{r["height"]} '
        f'{r["n_colors"]}c {rej_button(r["id"])}</div></div>' for r in rows)

    more = (page + 1) * PAGE < n
    chk = lambda k: "checked" if args.get(k) else ""      # noqa: E731
    # active scoped filters ride along as hidden inputs, or the free-text box
    # would drop them on submit; the chip's link is how you take one off again
    def chip(k, label):
        rest = urllib.parse.urlencode({a: v[0] for a, v in args.items() if a not in (k, "p")})
        return (f'<input type="hidden" name="{k}" value="{e(args[k][0])}">'
                f'<a class="chip" href="/images?{rest}">{label}: {e(args[k][0])} &times;</a>')

    chips = "".join(chip(k, lab) for k, (lab, _) in SCOPES.items() if args.get(k))
    return f"""{head("pad browse")}
<form>{nav("/images")} <input name="q" value="{e(term)}" placeholder="search captions, titles, objects" size=40>{chips}
<select name="src"><option value="">all sources</option>{opts}</select>
<label><input type=checkbox name="style" value=1 {chk('style')}> has facets</label>
<label><input type=checkbox name="clean" value=1 {chk('clean')}> was cleaned</label>
<label title="every pipeline stage done, except the sampled joycaption pass"><input type=checkbox name="done" value=1 {chk('done')}> fully processed</label>
<label title="worst-grounded first: the captions least like the image they describe"><input type=checkbox name="ungrounded" value=1 {chk('ungrounded')}> worst grounded</label>
<button>go</button> &nbsp;<b>{n:,}</b> images &nbsp; {pager("/images", args, page, more, -1)} {pager("/images", args, page, more, 1)}
</form>
<div class="grid">{cells}</div>{SCRIPT}"""


def rejects(args):
    """What the ingest filter threw away, so a bad rule is visible rather than
    silent. The files are still on disk, so they can still be looked at."""
    # group on the word before the colon: every unreadable file carries its own
    # exception text, which would otherwise be one tab each.
    KIND = "substr(reason, 1, instr(reason || ':', ':') - 1)"
    reason = (args.get("reason") or [""])[0]
    w, p = (f"{KIND} = ?", [reason]) if reason else ("1", [])
    page = int((args.get("p") or ["0"])[0])
    n = q(f"SELECT count(*) FROM rejects WHERE {w}", p)[0][0]
    rows = q(f"SELECT * FROM rejects WHERE {w} ORDER BY at DESC LIMIT {PAGE} OFFSET"
             f" {page * PAGE}", p)
    by = q(f"SELECT {KIND}, count(*) FROM rejects GROUP BY 1 ORDER BY 2 DESC")
    tabs = " &middot; ".join(f'<a href="/rejects?reason={urllib.parse.quote(r[0])}">'
                            f'{e(r[0])} ({r[1]:,})</a>' for r in by)
    cells = "".join(
        f'<div class="cell"><img loading="lazy" src="/r?path={urllib.parse.quote(r["path"])}">'
        f'<div title="{e(r["path"])}">{e(r["reason"])[:28]}</div></div>' for r in rows)
    nxt = (f'<a href="/rejects?reason={urllib.parse.quote(reason)}&p={page + 1}">next</a>'
           if (page + 1) * PAGE < n else "")
    return (head("pad rejects")
            + f'<form>{nav("/rejects")} all: {tabs} &nbsp; '
            f"<b>{n:,}</b> rejected &nbsp; {nxt}</form>"
            f'<div class="grid">{cells}</div>')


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
        ("style", f'{e(r["style"] or "-")} &middot; {e(r["medium"] or "-")}'),
        ("perspective", e(r["perspective"] or "-")),
        ("scene", f'{e(r["time_of_day"] or "-")} &middot; {e(r["setting"] or "-")}'
                  f' &middot; {e(r["mood"] or "-")}'),
        ("objects", e(", ".join(json.loads(r["objects"] or "[]")) or "-")),
    ] + [
        (k, e(", ".join(json.loads(r[k] or "[]")) or "-"))
        for k in ("characters", "items", "scenery")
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
    for k in keys:
        v = meta[k]
        v = ", ".join(map(str, v)) if isinstance(v, list) else v
        v = f'<a href="{e(v)}" target="_blank">{e(v)}</a>' if str(v).startswith("http") \
            else f"<pre>{e(v)}</pre>"
        rows.append((f"meta.{k}", v))
    table = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows)
    table += outlier_panel(id_)
    # both images when cleaning changed the file: seeing them side by side is the
    # only way to tell a real repair from an invented palette.
    imgs = f'<div><img src="/f/{id_}"><br>original</div>'
    if r["clean_path"] and r["clean_path"] != r["path"]:
        imgs += f'<div><img src="/f/{id_}?clean=1"><br>cleaned</div>'
    return (f"{head(f'image {id_}')}{nav()}"
            f'<div class="cols" id="big">{imgs}<table>{table}'
            f'<tr><td>verdict</td><td>{rej_button(id_)} &mdash; moves this row to '
            f'<a href="/rejects?reason={MANUAL}">{MANUAL}</a>; the file stays on disk'
            f"</td></tr></table></div>"
            f'<h3>visually similar</h3><div class="strip" id="sim">'
            f'<a href="#" onclick="fetch(\'/similar/{id_}\').then(r=>r.text())'
            f'.then(t=>sim.innerHTML=t);sim.textContent=\'searching 1.2M vectors…\';'
            f'return false">find nearest neighbours</a></div>'
            f"{SCRIPT}")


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
            if parts[0] in ("t", "f", "i", "similar") and not (
                    len(parts) > 1 and parts[1].isdigit()):
                return self.send_error(404)
            if args.get("refresh"):
                clear_caches()
            if parts[0] == "avg.png":
                return self._send(avg_png(), "image/png")
            if parts[0] == "label" and len(parts) > 1:
                only = (args.get("only") or [""])[0]
                skip = {int(i) for i in (args.get("skip") or [""])[0].split(",") if i}
                items = (label_details([int(only)]) if only.isdigit() else
                         label_items(int((args.get("n") or ["10"])[0]), skip,
                                     (args.get("q") or ["subject"])[0])
                         if parts[1] == "queue.json" else label_stats())
                return self._send(json.dumps(items).encode(), "application/json")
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
                blob = thumb(row[0][0], THUMB if parts[0] == "t" else 1024) if row else None
                if not blob:
                    return self.send_error(404)
                return self._send(blob, "image/png")
            if parts[0] == "r":
                # only paths the rejects table names: this is still a file
                # server, and the query string must not choose the file.
                path = (args.get("path") or [""])[0]
                if not q("SELECT 1 FROM rejects WHERE path=?", (path,)):
                    return self.send_error(404)
                blob = thumb(path, THUMB)
                return self._send(blob, "image/png") if blob else self.send_error(404)
            # an unknown path is a 404, not the index: /nope/x used to render
            # the image grid, so a mistyped or renamed url looked like it worked
            if parts[0] not in ("", "images", "label", "labels", "groups", "outliers",
                                "rejects", "dupes", "i"):
                return self.send_error(404)
            body = (label_view((args.get("q") or ["subject"])[0])
                    if parts[0] == "label" else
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
                (label_save(body) if u.path.endswith("save")
                 else label_undo(int(body["id"])))
            except Exception as ex:
                return self.send_error(500, str(ex))
            return self._send(b"ok", "text/plain")
        if u.path != "/reject" or not (args.get("id") or [""])[0].isdigit():
            return self.send_error(404)
        try:
            ok = reject_image(int(args["id"][0]))
        except Exception as ex:
            return self.send_error(500, str(ex))
        self._send(b"ok", "text/plain") if ok else self.send_error(404)

    def _send(self, blob, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(blob)))
        self.end_headers()
        self.wfile.write(blob)

    def log_message(self, *a):
        pass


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
PAL = ["#7ab7ff", "#ffb454", "#8fd47b", "#ff8fa3", "#c39bff", "#5ad0c4", "#e0d060",
       "#ff9a76", "#9aa7ff", "#6fbf8f"]
SAMPLE = 20            # every 20th id: 62k rows, the shape of 1.2M

DASH_CSS = """
h3{margin:22px 0 8px;font-size:15px} h4{margin:0 0 8px;font-size:12px;color:#aab}
.cards{display:flex;flex-wrap:wrap;gap:12px;align-items:flex-start}
.card{background:#1d1f25;border:1px solid #262932;border-radius:8px;padding:12px 14px;
  flex:1 1 340px;min-width:300px;max-width:100%}
.card.wide{flex:1 1 100%} .card.half{flex:1 1 480px}
.kpis{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:12px;
  margin-top:12px}
.kpi{background:#1d1f25;border:1px solid #262932;border-radius:8px;padding:10px 14px}
.kpi b{display:block;font-size:20px;color:#eef;font-weight:600;line-height:1.3}
.kpi span{font-size:11px;color:#888}
.note{color:#7d818e;font-size:11px;margin:6px 0 0}
.bar{background:#24262c;border-radius:3px;height:7px;overflow:hidden;min-width:80px}
.bar i{display:block;height:100%;background:#7ab7ff}
.tbl{width:100%;border-collapse:collapse;font-size:12px}
.tbl td,.tbl th{padding:3px 8px 3px 0;text-align:left;border-bottom:1px solid #24262c}
.tbl th{color:#888;font-weight:normal} .tbl td.n{text-align:right;color:#cfd3dd}
.cloud a{display:inline-block;margin:0 7px 4px 0;color:#9fb6d0}
.strip{display:flex;gap:6px;overflow-x:auto;padding-bottom:4px}
.strip img{height:88px;image-rendering:pixelated;background:#24262c;border-radius:4px}
.swbig{display:inline-block;height:26px;border:0} .avg{display:flex;gap:16px;flex-wrap:wrap}
.avg img{width:192px;height:192px;image-rendering:pixelated;border-radius:6px}
"""

_cid = iter(range(1, 10**6))


def head(title):
    # the viewport tag is for /label, which is used from a phone; every other
    # view is a wide table and only gains from not being scaled to 980px either
    return (f"<title>{e(title)}</title>"
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<style>{CSS}{DASH_CSS}</style>"
            f'<script src="{CHARTJS}"></script><script>if(window.Chart){{'
            "Chart.defaults.color='#8b90a0';Chart.defaults.borderColor='#262932';"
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
                       "y": {"grid": {"color": "#24262c"}, "ticks": {"font": {"size": 10}},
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
    for f in (scoring, sample, totals, timeline, pending_counts, palette_top,
              dash_rows, label_rows, complete_ids):
        f.cache_clear()
    thumb.cache_clear()


@lru_cache(maxsize=1)
def pending_counts():
    """pipeline.pending(), so the dashboard can never disagree with `pad run`.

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
        "reasons": q("SELECT substr(reason, 1, instr(reason || ':', ':') - 1), count(*)"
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
        kpi("embedded", f'{t["emb_naflex"] / img:.0%}', "naflex"),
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

    return f"""{head("pad overview")}{nav("/")}
<a href="/?refresh=1">recompute</a>
<div class="kpis">{tiles}</div>

<h3>pipeline</h3>
<div class="cards"><div class="card wide" id="pend">
<p class="note">counting pending work…</p></div></div>
<script>
fetch('/pending.json').then(r => r.json()).then(d => {{
  const max = Math.max(1, ...d.map(s => s[1]));
  document.getElementById('pend').innerHTML =
    '<table class="tbl"><tr><th>stage</th><th>images pending</th><th></th></tr>' +
    d.map(s => `<tr><td>${{s[0]}}</td><td class="n">${{s[1].toLocaleString()}}</td>` +
      `<td width="60%"><div class="bar"><i style="width:${{100 * s[1] / max}}%;` +
      `background:${{s[1] ? '#ffb454' : '#8fd47b'}}"></i></div></td></tr>`).join('') +
    '</table><p class="note">Priority order, cheapest first, exactly as ' +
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
<div class="card"><h4>sources</h4><table class="tbl">
<tr><th>source</th><th>images</th><th>mean side</th><th>colours</th>
<th colspan=2>captioned</th></tr>
{srctab}</table></div>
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

    return f"""{head("pad labels")}{nav("/labels")}
<a href="/?refresh=1">recompute</a>
<p class="hint">What the ensemble and the source metadata claim about the corpus.
Every label links into the image search as an <em>exact</em> filter on its own
field, so a tag search returns images tagged that way and nothing else. Author is
a separate axis on purpose: matching it against content is how "robot" used to
return the work of an artist called pixelrobot. Facets exist only where <code>attrs</code> has run
({t["faceted"]:,} of {t["img"]:,}).</p>
<div class="cards">
<div class="card"><h4>captioners</h4><table class="tbl">
<tr><th>model</th><th>captions</th><th>coverage</th><th>avg chars</th><th>range</th></tr>
{modeltab}</table></div>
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


# --------------------------------------------------------------- labelling

# The proposals, in the order they are shown. Short first, so the eye lands on
# something readable: this is not a ranking of the models, it is how long each
# one takes to read. 'title' is the author's own words (artist_text, or the raw
# meta title when the focus pass has not run).
PROPOSERS = ["title", "dataset", "qwen3-vl", "merged", "joycaption",
             "wd-tagger", "florence2"]
QUEUE_N = 400
# ids verdicted in this process. label_queue() is one 1.5M-row scan, so it is
# cached for the process and this is what keeps the cached list honest.
JUDGED = set()


# Where entry 13's review queue starts. `notpix.FLOOR` (+0.049) is documented
# as a floor under any rule and catches 17% of real negatives; r/PixelArt sits
# at p50 -0.045 / p95 +0.002, so a queue at 0.000 catches 77% of them while
# flagging 6% of that source (docs/measured.md § 4e). It is a review queue and
# not a cutoff: what comes back from it is the precision the cutoff needs.
NOTPIX_QUEUE = 0.0


@lru_cache(maxsize=2)
def label_queue(mode="subject"):
    """Unjudged image ids, in the § 2c draw order, round-robin over sources.

    The same deterministic hash the montage sampling used
    (docs/measured.md, "Growing the hand-labelled set"), so labels written here
    extend the existing 826 instead of forming a second sample with its own
    weighting.

    Restricted to images carrying a third caption beyond the two every image
    has: a verdict on a row whose only proposals are florence2 and wd-tagger
    scores nothing anyone is arguing about, and the qwen3-vl pass is filling
    that in as it runs. That is a bias towards the slices entry 0 has reached,
    and it is the point.

    mode="notpix" is the other queue: worst-scoring first from `stats.notpix`,
    for entry 13. Deliberately *not* the § 2c draw - it is a different question
    ("is this pixel art at all", one `n` keystroke) asked of a deliberately
    biased sample, and mixing the two would poison the subject ruler with 400
    photographs. The third-caption restriction goes for the same reason:
    nothing in this queue is arguing about a caption.
    """
    if mode == "notpix":
        return [r[0] for r in q(
            "SELECT s.image_id FROM stats s JOIN images i ON i.id = s.image_id"
            " WHERE s.notpix >= ? AND i.clean_path IS NOT NULL AND NOT EXISTS"
            "   (SELECT 1 FROM verdicts v WHERE v.image_id = s.image_id"
            "     AND v.model = 'is_pixel_art')"
            " ORDER BY s.notpix DESC LIMIT ?", (NOTPIX_QUEUE, QUEUE_N))]
    return [r[0] for r in q(
        "WITH multi AS (SELECT image_id FROM captions WHERE model NOT LIKE 'gt-%'"
        "                GROUP BY image_id HAVING count(*) >= 3),"
        "     cand AS (SELECT i.id, ROW_NUMBER() OVER (PARTITION BY i.source"
        "                       ORDER BY (i.id * 2654435761) % 1000003) rn"
        "                FROM images i JOIN multi m ON m.image_id = i.id"
        "               WHERE i.clean_path IS NOT NULL AND NOT EXISTS"
        "                     (SELECT 1 FROM verdicts v WHERE v.image_id = i.id))"
        " SELECT id FROM cand ORDER BY rn, id LIMIT ?", (QUEUE_N,))]


def label_items(n=10, skip=(), mode="subject"):
    """The next `n` images to judge, with every proposal about each."""
    def take():
        return [i for i in label_queue(mode)
                if i not in JUDGED and i not in HIDDEN and i not in skip][:n]
    ids = take()
    if len(ids) < n:                      # the cached list is spent
        label_queue.cache_clear()
        ids = take()
    return label_details(ids)


def label_details(ids):
    """Everything the /label view shows about `ids`, in that order."""
    if not ids:
        return []
    ph = ",".join("?" * len(ids))
    caps = {}
    for c in q(f"SELECT image_id, model, text FROM captions"
               f" WHERE image_id IN ({ph}) AND model NOT LIKE 'gt-%'", ids):
        caps.setdefault(c[0], []).append((c[1], c[2]))
    items = []
    for r in q(f"SELECT id, source, width, height, native_w, native_h, meta,"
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
        })
    # the id order of the IN clause is not the queue order, and the queue order
    # is the sample
    items.sort(key=lambda it: ids.index(it["id"]))
    return items


def label_save(d):
    """Write one image's verdicts (and the typed subject, when there is one)."""
    db = dbmod.connect()
    id_, now = int(d["id"]), time.time()
    wrong = set(d.get("wrong") or [])
    # one value per image, not a verdict per class: "what is this" has one
    # answer. It also settles is_pixel_art below, so the two cannot disagree.
    klass = d.get("medium")
    if klass:
        db.execute("UPDATE images SET human_medium=? WHERE id=?", (klass, id_))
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
    JUDGED.add(id_)
    return True


def label_undo(id_):
    db = dbmod.connect()
    db.execute("DELETE FROM verdicts WHERE image_id=?", (id_,))
    db.execute("DELETE FROM captions WHERE image_id=? AND model='gt-human'", (id_,))
    db.execute("UPDATE images SET human_medium=NULL WHERE id=?", (id_,))
    db.commit()
    JUDGED.discard(int(id_))
    return True


def label_stats():
    """The live tally: per-model human accuracy, and how much ruler exists."""
    from . import bench
    db = dbmod.connect()
    n = db.execute("SELECT count(DISTINCT image_id) FROM verdicts").fetchone()[0]
    gt = db.execute("SELECT count(*) FROM captions WHERE model IN"
                    " ('gt-opus','gt-human')").fetchone()[0]
    from . import notpix
    return {"images": n, "gt": gt,
            "models": [{"model": m, "acc": a, "ci": c, "n": k}
                       for m, a, c, k in bench.verdicts(db)],
            # entry 13's whole point: the precision of the notpix ranking at
            # each candidate cutoff, updating as the queue is worked.
            "notpix": [{"at": c, "n": k, "neg": g, "prec": pr}
                       for c, k, g, pr in notpix.precision(db)],
            "tags": bench.tag_precision(db),
            "media": [{"medium": m, "n": k} for m, k in db.execute(
                "SELECT human_medium, count(*) FROM images WHERE human_medium"
                " IS NOT NULL GROUP BY 1 ORDER BY 2 DESC")]}


LABEL_CSS = """
.lab{display:flex;gap:22px;align-items:flex-start;margin-top:10px}
.pane{flex:0 0 auto;text-align:center;position:relative;touch-action:pan-y}
/* width/height, not max-*: the subject is a 24px sprite as often as a 512px
   one, and constraining only the maximum showed the small ones at 24 physical
   pixels - unreadable, and the whole job is reading them. object-fit keeps the
   aspect, image-rendering keeps the pixels. */
#shot{width:min(52vw,760px);height:76vh;object-fit:contain;image-rendering:pixelated;
  background:repeating-conic-gradient(#2c2f36 0 25%,#24262c 0 50%) 0 0/24px 24px;
  border-radius:6px}
#ghost{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;
  font:bold 84px system-ui;opacity:0;pointer-events:none;text-shadow:0 2px 14px #000}
.side{flex:1 1 380px;min-width:340px;max-width:44em}
.p{position:relative;display:flex;gap:9px;background:#1d1f25;border:1px solid #2a2d35;border-left:3px solid
  #3ecf8e;border-radius:6px;padding:7px 9px;margin-bottom:7px;cursor:pointer;
  touch-action:manipulation;-webkit-tap-highlight-color:transparent}
.p.bad{border-left-color:#e05561;background:#241b1d;color:#7d7f88}
.p.bad .t{text-decoration:line-through}
.p .k{flex:0 0 auto;width:18px;height:18px;line-height:18px;text-align:center;
  border-radius:4px;background:#2c2f39;color:#9aa;font:11px monospace}
.p.bad .k{background:#5a2c33;color:#ffb} .p b{color:#8b90a0;font-weight:normal;font-size:11px}
/* 44em is about 30 lines at phone width, and the 99.9th percentile caption in
   the store is 982 characters - roughly 25. So the cut is for the genuine
   monster only (the longest is 1,275) and everything else reads in full;
   a caption you have to expand to read is a caption judged on half of itself.
   Sampled 1 in 97 over the non-gt captions, 2026-09-02. */
/* a caption is not always words: 8.7k florence2 rows carry a 121-character
   <pad> run, and any url in a post title is unbreakable too. Without this one
   of them widens the card past the viewport and the whole page scrolls
   sideways. */
.p .t{display:block;max-height:44em;overflow:hidden;overflow-wrap:anywhere}
/* A cut with no mark reads as a caption that simply ended there. */
.p.clip .t{-webkit-mask-image:linear-gradient(#000 62%,transparent);
  mask-image:linear-gradient(#000 62%,transparent)}
.p.open .t{max-height:none;-webkit-mask-image:none;mask-image:none}
/* the cut needs a way past it that is not the tap that marks the caption
   wrong - on a phone those are the same pixel, so the opener is its own
   target, sized for a thumb. */
.more{display:none;position:absolute;right:4px;bottom:2px;padding:5px 10px;
  border-radius:6px;background:#262932;color:#9aa;font-size:11px;
  touch-action:manipulation}
.p.clip .more,.p.open .more{display:block}
.more::after{content:'more ⌄'} .p.open .more::after{content:'less ⌃'}
.w{border-radius:3px} body.compose .w:hover,body.compose .w:active{background:#3a5f7a;cursor:pointer}
#subj{width:100%;font-size:16px;padding:9px;margin-top:4px}
/* One shape for both chip rows, two meanings, and the meanings are opposite:
   a class chip is a pick (`on`), a tag chip is a rejection (`bad`). They are
   told apart by colour and by a strike, never by position alone. */
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:2px 0 10px}
.chip{border:1px solid #333844;background:#1a1c22;color:#c8ccd4;border-radius:14px;
  padding:5px 11px;font-size:13px;cursor:pointer;user-select:none;line-height:1.3}
.chip:hover{border-color:#4a5163}
.chip.on{background:#1d3a5c;border-color:#3d7ab8;color:#dceaff}
.chip.bad{background:#3a1d22;border-color:#8b3a46;color:#ffb9c1;
  text-decoration:line-through}
.chiplab{color:#777;font-size:11px;letter-spacing:.04em;text-transform:uppercase;
  margin:8px 0 3px}
#hint{color:#888;font-size:12px;margin:4px 0 10px}
#hint b{color:#ffb454}
.keys{color:#777;font-size:12px;margin-top:14px;line-height:1.9}
kbd{background:#22242b;border:1px solid #3a3d47;border-bottom-width:2px;
  border-radius:4px;padding:1px 5px;font:11px monospace;color:#bbb}
#tally td{padding:1px 10px 1px 0;font-size:12px}
#toast{position:fixed;left:50%;bottom:22px;transform:translateX(-50%);background:#2a2d35;
  border:1px solid #3a3d47;border-radius:6px;padding:7px 14px;opacity:0;
  transition:opacity .2s;pointer-events:none;z-index:9}
#toast.on{opacity:1}
.sub{color:#8b90a0;font-size:12px}

/* the touch bar: hidden on a desktop, where the keys are faster and the
   buttons would only be a second way to say the same thing. */
.actbar{display:none}
.actbar button{flex:1;font:15px system-ui;color:#ddd;background:#22242b;
  border:1px solid #3a3d47;border-radius:9px;padding:13px 6px;touch-action:manipulation;
  -webkit-tap-highlight-color:transparent}
.actbar button:active{background:#31343d}
.actbar .big{font-size:17px;font-weight:600;padding:16px 6px}
.actbar .yes{background:#1e4634;border-color:#2c6b4f;color:#8ff0c0}
.actbar .no{background:#43222a;border-color:#6b3340;color:#ffb3bb}
.actbar .row{display:flex;gap:8px}

@media (max-width: 900px) {
  body{padding:8px 8px calc(150px + env(safe-area-inset-bottom))}
  .lab{flex-direction:column;gap:8px}
  /* the deck stays put while the captions scroll under it: on a phone the
     list is taller than the screen, and judging a caption you cannot see the
     image for is how a bad label gets written. */
  .pane{width:100%;position:sticky;top:0;z-index:4;background:#15161a;
    padding-bottom:6px}
  #meta{margin-bottom:6px}
  #shot{width:100%;height:34vh}
  .side{min-width:0;width:100%;max-width:none}
  .p{padding:11px 12px;font-size:14px} .p .k{width:22px;height:22px;line-height:22px}
  /* a thumb, not a mouse: 34px is the smallest chip that is reliably hit */
  .chip{padding:8px 13px;font-size:14px;min-height:34px}
  .keys{display:none}
  .actbar{display:flex;flex-direction:column;gap:8px;position:fixed;left:0;right:0;
    bottom:0;z-index:6;padding:8px 10px calc(8px + env(safe-area-inset-bottom));
    background:#15161af2;border-top:1px solid #2a2d35}
}
"""

LABEL_JS = r"""
let Q = [], cur = null, wrong = new Set(), skipped = [], last = null,
    sess = 0, t0 = 0, pre = new Image();
// the class the chips say this image is (one, or none yet), and the tags a tap
// has called wrong. Untapped tags are right - that is the whole economy of the
// row, since most of them are.
let klass = '', badtags = new Set();
// which queue this page is working: 'subject' is the ruler entry 14 grows,
// 'notpix' is entry 13's review band. One view, because the keystrokes are
// the same ones and the phone is the same phone.
const QMODE = new URLSearchParams(location.search).get('q') || 'subject';

const $ = s => document.querySelector(s);
const esc = t => t.replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'}[c]));
const toast = m => { const t = $('#toast'); t.textContent = m; t.classList.add('on');
                     clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove('on'), 1600); };

async function fill() {
  if (Q.length > 3) return;
  const r = await fetch('/label/queue.json?n=12&q=' + QMODE
                        + '&skip=' + skipped.join(','));
  const got = await r.json();
  const have = new Set(Q.map(i => i.id));
  Q.push(...got.filter(i => !have.has(i.id)));
}

function render() {
  cur = Q[0];
  if (!cur) { $('#side').innerHTML = '<h3>queue empty</h3><p>' + (QMODE === 'notpix'
      ? 'Nothing left scoring above the notpix review band.'
      : 'Nothing left that has a third caption to judge. Let the captioner '
        + 'pass run, then reload.'); return; }
  wrong.clear();
  $('#shot').src = '/f/' + cur.id + '?clean=1';
  $('#meta').innerHTML = '<a href="/i/' + cur.id + '" target="_blank">#' + cur.id
    + '</a> &middot; ' + cur.source + ' &middot; ' + cur.size;
  $('#props').innerHTML = cur.props.map((p, i) =>
    '<div class="p" data-i="' + i + '"><span class="k">' + (i + 1) + '</span><span>'
    + '<b>' + p.models.join(' &middot; ') + '</b><span class="t">'
    + esc(p.text).replace(/[A-Za-z][A-Za-z0-9\-\']*/g, w => '<span class="w">' + w + '</span>')
    + '</span></span><span class="more"></span></div>').join('');
  klass = cur.medium || '';
  badtags.clear();
  $('#classes').innerHTML = MEDIA.map(m =>
    '<span class="chip' + (m === klass ? ' on' : '') + '" data-class="' + m + '">'
    + esc(m) + '</span>').join('');
  // no tag chips in the notpix queue: see label_save, the band is the wrong
  // sample to assert a tagger correct from.
  $('#tagwrap').hidden = QMODE === 'notpix' || !cur.tags.length;
  $('#tags').innerHTML = cur.tags.map(t =>
    '<span class="chip" data-tag="' + esc(t) + '">' + esc(t) + '</span>').join('');
  $('#subj').value = '';
  requestAnimationFrame(reclip);
  compose(false);
  hint();
  if (Q[1]) pre.src = '/f/' + Q[1].id + '?clean=1';   // the next image, decoded already
}

// Which cards are cut, and so need their opener. Measured rather than
// guessed, and measured again on every event that rewraps the text: reading it
// once inside render() reported three-line cards that later wrapped to five,
// so the longest captions were the only ones that ever got the chip.
function reclip() {
  document.querySelectorAll('.p .t').forEach(
    t => t.closest('.p').classList.toggle('clip', t.scrollHeight > t.clientHeight + 2));
}
addEventListener('resize', reclip);
addEventListener('load', reclip);

// Tapping a caption means "this one is wrong"; tapping a *word* means "that is
// the subject". Both are the same pixel, so the second only exists while a
// subject is being written - which on a phone is the only way to have both.
function compose(on) {
  document.body.classList.toggle('compose', on);
  if (on) $('#subj').focus();
}

function hint() {
  const all = cur && wrong.size === cur.props.length;
  $('#hint').innerHTML = all
    ? '<b>every proposal wrong</b> — type the subject, or tap the right words above.'
    : (wrong.size ? wrong.size + ' marked wrong — ' : '')
      + 'swipe right (or <kbd>enter</kbd>) to accept the rest.';
  if (all) compose(true);
}

function mark(i) {
  wrong.has(i) ? wrong.delete(i) : wrong.add(i);
  $('.p[data-i="' + i + '"]').classList.toggle('bad', wrong.has(i));
  hint();
}
const models = ps => ps.reduce((a, p) => a.concat(p.models), []);

async function commit(extra) {
  if (!cur) return;
  const text = $('#subj').value.trim();
  // every proposal wrong and nothing typed is not a verdict, it is an image
  // with no label at all - which is the one thing this queue must not produce.
  if (QMODE !== 'notpix' && !text && !extra
      && wrong.size === cur.props.length) { hint(); return; }
  const body = Object.assign(
    { id: cur.id, mode: QMODE, shown: models(cur.props), text, medium: klass,
      tags: QMODE === 'notpix' ? [] : cur.tags, badtags: [...badtags],
      wrong: models([...wrong].map(i => cur.props[i])) }, extra || {});
  last = cur.id; Q.shift(); sess++; t0 = t0 || Date.now();
  render();
  // fill() only *after* the verdict is written: the queue is "images with no
  // verdict row", so topping up first hands back the image just judged and it
  // comes round again a few cards later. render() is already done, so the wait
  // is invisible - there are ~11 cards left to work through.
  await fetch('/label/save', { method: 'POST', body: JSON.stringify(body) });
  fill();
  tally();
}

async function tally() {
  const s = await (await fetch('/label/stats.json')).json();
  const rate = t0 ? (sess / ((Date.now() - t0) / 60000)).toFixed(1) : '–';
  $('#bar').textContent = sess + ' this session · ' + rate + '/min · '
    + s.images.toLocaleString() + ' judged · ' + s.gt.toLocaleString() + ' subjects';
  const row = (a, b, c) => '<tr><td>' + a + '</td><td>' + b + '</td><td>' + c
    + '</td></tr>';
  $('#tally').innerHTML = (QMODE === 'notpix'
    ? s.notpix.map(p => row('cutoff ' + p.at.toFixed(3),
        p.prec === null ? '–' : p.prec.toFixed(3) + ' precision', p.neg + '/' + p.n))
    : s.models.map(m => row(m.model, m.acc.toFixed(3) + ' &plusmn; '
        + m.ci.toFixed(3), 'n=' + m.n))
      .concat(s.tags.filter(t => t.n).map(t =>
        row('<i>' + esc(t.tag) + '</i>', t.prec.toFixed(3) + ' precision',
            'n=' + t.n)))
  ).concat(s.media.map(m => row(esc(m.medium), '', 'n=' + m.n))).join('');
}

// One table, two input methods: every key and every button names an action
// here, so the phone cannot drift from the keyboard.
const ACT = {
  accept: () => commit(),
  allwrong: () => {                          // twice takes it back
    const all = wrong.size === cur.props.length;
    cur.props.forEach((p, i) => { if (all === wrong.has(i)) mark(i); });
  },
  edit: () => compose(true),
  skip: () => { skipped.push(cur.id); Q.shift(); render(); fill(); },
  notpix: () => { toast('marked: not pixel art'); commit({ notpix: true }); },
  // the one action here that takes a row out of the corpus, and on a phone it
  // sits a thumb-width from `skip` - hence the confirm the keyboard also gets.
  retire: () => {
    if (!cur || !confirm('Reject #' + cur.id + ' as manual_review?')) return;
    fetch('/reject?id=' + cur.id, { method: 'POST' })      // same ordering as commit()
      .then(() => { toast('rejected: manual_review — `pad restore` reverses it');
                    fill(); });
    Q.shift(); render();
  },
  undo: () => {
    if (!last) return toast('nothing to undo');
    fetch('/label/undo', { method: 'POST', body: JSON.stringify({ id: last }) })
      .then(() => { toast('undone'); sess = Math.max(0, sess - 1); tally(); });
    fetch('/label/queue.json?n=1&q=' + QMODE + '&only=' + last).then(r => r.json())
      .then(it => { Q.unshift(...it); last = null; render(); });
  },
};
const KEYS = { a: 'allwrong', e: 'edit', '/': 'edit', s: 'skip', n: 'notpix',
               u: 'undo', X: 'retire' };

document.addEventListener('click', e => {
  const b = e.target.closest('[data-act]');
  if (b) { e.preventDefault(); return ACT[b.dataset.act](); }
  const c = e.target.closest('[data-class]');
  if (c) {                                    // pick one, or unpick it
    klass = klass === c.dataset.class ? '' : c.dataset.class;
    document.querySelectorAll('[data-class]').forEach(
      x => x.classList.toggle('on', x.dataset.class === klass));
    return hint();
  }
  const tg = e.target.closest('[data-tag]');
  if (tg) {
    const t = tg.dataset.tag;
    badtags.has(t) ? badtags.delete(t) : badtags.add(t);
    return tg.classList.toggle('bad', badtags.has(t));
  }
  const w = document.body.classList.contains('compose') && e.target.closest('.w');
  if (w) { const s = $('#subj'); s.value = (s.value + ' ' + w.textContent).trim();
           return s.focus(); }
  const p = e.target.closest('.p');
  if (!p) return;
  if (e.target.closest('.more')) return p.classList.toggle('open');
  mark(+p.dataset.i);
});
$('#subj').addEventListener('focus', () => compose(true));

document.addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const typing = document.activeElement === $('#subj');
  if (e.key === 'Enter') { e.preventDefault(); $('#subj').blur(); return commit(); }
  if (typing) { if (e.key === 'Escape') $('#subj').blur(); return; }
  if (!cur) return;
  if (e.key >= '1' && e.key <= '9' && cur.props[+e.key - 1]) return mark(+e.key - 1);
  if (KEYS[e.key]) { e.preventDefault(); return ACT[KEYS[e.key]](); }
});

// The deck: a swipe on the image decides, a tap on the list below marks. Only
// the image drags, so the captions still scroll - which is why the gesture is
// not on the document, and why a mostly-vertical move hands control straight
// back to the browser.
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

pane.addEventListener('touchstart', e => {
  sx = e.touches[0].clientX; sy = e.touches[0].clientY; live = true;
}, { passive: true });

pane.addEventListener('touchmove', e => {
  if (!live) return;
  const dx = e.touches[0].clientX - sx, dy = e.touches[0].clientY - sy;
  if (Math.abs(dy) > Math.abs(dx)) { live = false; slide(0); return; }  // a scroll
  e.preventDefault();
  slide(dx);
}, { passive: false });

pane.addEventListener('touchend', e => {
  if (!live) return;
  live = false;
  const dx = e.changedTouches[0].clientX - sx;
  slide(0);
  if (dx > THROW) ACT.accept();
  else if (dx < -THROW) ACT.allwrong();
}, { passive: true });

fill().then(() => { render(); tally(); });
"""


def label_view(mode="subject"):
    # attrs.MEDIA itself, not a copy: the chips write `human_medium` and attrs
    # reads it back as a fact, so a value the enum does not have would be a
    # fact the model is forbidden to repeat.
    from .attrs import MEDIA
    media = json.dumps(MEDIA)
    here = "/label?q=notpix" if mode == "notpix" else "/label"
    return f"""{head("pad label")}<style>{LABEL_CSS}</style>{nav(here)}
<span id="bar" class="sub">loading…</span>
<div class="lab">
  <div class="pane" id="pane"><img id="shot"><div id="ghost"></div></div>
  <div class="side" id="side">
    <div class="sub" id="meta"></div>
    <div class="chiplab">what is this image?</div>
    <div class="chips" id="classes"></div>
    <div id="props"></div>
    <div id="tagwrap" hidden>
      <div class="chiplab">wd-tagger &mdash; tap the wrong ones</div>
      <div class="chips" id="tags"></div>
    </div>
    <div id="hint"></div>
    <input id="subj" placeholder="subject — only needed when every proposal is wrong"
           autocomplete="off" autocapitalize="off" spellcheck="false"
           enterkeyhint="done" inputmode="text">
    <div class="keys">
      <kbd>1</kbd>…<kbd>9</kbd> mark that one <em>wrong</em> &middot;
      <kbd>a</kbd> all wrong &middot; <kbd>enter</kbd> accept the rest &middot;
      <kbd>e</kbd> type a subject, then click a word to add it<br>
      tap a class chip to say what the image is &middot; tap a wd-tagger chip
      to call that tag <em>wrong</em><br>
      <kbd>n</kbd> not pixel art &middot; <kbd>s</kbd> skip &middot;
      <kbd>u</kbd> undo &middot; <kbd>shift</kbd>+<kbd>X</kbd> reject as
      <code>manual_review</code> &mdash; ambiguous or bad, judge nothing about it
      <table id="tally"></table>
      <p class="hint" style="font-size:12px">The class is a label, never a
      filter: a photograph here becomes a labelled photograph, not a deleted
      one, and <code>attrs</code> is handed the answer instead of guessing it.
      Tag chips are untouched-is-right, so a row costs a tap only where the
      tagger is wrong &mdash; which is the per-tag precision nothing has ever
      measured.</p>
      <p class="hint" style="font-size:12px">Verdicts are per caption, so a
      captioner's accuracy here is measured directly instead of through
      <code>subject_hit</code>'s word match, and caption length cannot buy it a
      point. A typed subject is what a <em>future</em> captioner gets scored
      against, which is why the all-wrong case insists on one.</p>
    </div>
  </div>
</div>
<div class="actbar">
  <div class="row">
    <button data-act="edit">write subject</button>
    <button data-act="notpix">not pixel art</button>
    <button data-act="skip">skip</button>
    <button data-act="retire">reject</button>
    <button data-act="undo">undo</button>
  </div>
  <div class="row">
    <button class="big no" data-act="allwrong">&#10005;&nbsp; all wrong</button>
    <button class="big yes" data-act="accept">&#10003;&nbsp; accept</button>
  </div>
</div>
<div id="toast"></div>
<script>const MEDIA = {media};
{LABEL_JS}</script>"""


# a Hamming distance is a duplicate when it is small, a cosine when it is
# large, so "closest to the threshold" flips direction with the method.
COSINE = ("clip", "text")
# The cut-off lives in dupes because `pad dupes --apply` retires against it: the
# tab and the retirement have to agree, or the page shows pairs that are already
# gone. Overridable per request with ?cos=; the rows stay in the table either way.


def dupes_view(args):
    """Recorded duplicates as pairs, borderline first.

    Ordered by how close the score sits to the cut-off rather than by how
    duplicate the pair is: the first page is where a wrong `--threshold` or
    `--similarity` shows up, since everything past it is obvious and
    everything short of it was never recorded.

    The hash methods are filtered by the embedding veto (`dupes.cos`), not by
    the hash distance: 1.2M images share 542k distinct phashes, so phash
    distance 0 is 12.9M pairs and the 7-8 bit band has the cosine of two
    images picked at random - which is why every pair on the first page was a
    false positive. sha256 is exempt; byte-identical needs no second opinion.

    Ordered by that cosine ascending, so the top of page one is the weakest
    pair the veto still admits - the borderline of the cut-off actually in
    force. `?cos=` moves it, `?cut=` still tightens the hash distance, and
    neither recomputes anything: the table holds every pair with its score.

    `?sheets=no` drops pairs where either side is a sprite sheet. A sheet's
    phash describes its grid, not its art, so two unrelated sheets land within
    a few bits of each other however tight the threshold is - that class of
    false positive does not respond to `cut` and has to be looked at apart
    from the ones that do.
    """
    by = q("SELECT method, count(*) FROM dupes GROUP BY 1 ORDER BY 2 DESC")
    if not by:
        return (f"{head('pad dupes')}{nav('/dupes')}<p class=\"hint\">nothing recorded yet "
                "&mdash; run <code>python -m pad dupes</code>.")
    method = (args.get("method") or [by[0][0]])[0]
    page = int((args.get("p") or ["0"])[0])
    cut = (args.get("cut") or [""])[0]
    sheets = (args.get("sheets") or [""])[0]
    # sha256 is exempt: identical bytes are the ground truth the veto was
    # calibrated against, and 0.6% of those pairs score below it anyway
    # because the embedding sees the cleaned image and a sheet cut can differ.
    cos = (args.get("cos") or ["" if method == "sha256" else str(VETO)])[0]
    w, p = ["method=?"], [method]
    if cos:
        w.append("cos >= ?")
        p.append(float(cos))
    # weakest surviving pair first once the veto is on: that is the borderline
    order = "ASC" if (cos or method in COSINE) else "DESC"
    by_col = "cos" if cos else "score"
    if cut:
        w.append("score >= ?" if method in COSINE else "score <= ?")
        p.append(float(cut))
    if sheets == "no":
        # nonzero and non-null: 0 is "examined, not a sheet", -1 "suspected",
        # n "cut into n cells" - only the first is safe to keep here
        w.append("NOT EXISTS (SELECT 1 FROM images i WHERE i.id IN (d.a, d.b)"
                 " AND ifnull(i.sheet, 0) <> 0)")
    where = " AND ".join(w)
    # PAGE+1 rows instead of a count(*): the filtered count is the only thing on
    # this page that has to touch all 20M rows of the method (57s for sheets=no,
    # 7.6s for a cut), and it buys nothing a "next" link does not.
    n = dict(by).get(method, 0)
    # the ORDER BY/LIMIT is its own subquery so that idx_dupes_rank drives it and
    # the sheet labels are 120 lookups. Joined flat, the planner led with `images`
    # and the first page went from 0.5s to 2.9s.
    rows = q(f"SELECT d.a, d.b, d.score, d.cos, ifnull(ia.sheet, 0), ifnull(ib.sheet, 0) FROM"
             f" (SELECT a, b, score, cos FROM dupes d WHERE {where}"
             f"  ORDER BY {by_col} {order}, a LIMIT {PAGE + 1} OFFSET {page * PAGE}) d"
             f" JOIN images ia ON ia.id = d.a JOIN images ib ON ib.id = d.b"
             f" ORDER BY d.{by_col} {order}, d.a", p)
    more, rows = len(rows) > PAGE, rows[:PAGE]
    fmt = (lambda s: f"{s:.4f}") if method in COSINE else (lambda s: f"{s:.0f} bits")
    cells = "".join(
        f'<div class="cell pair"><a href="/i/{a}" target="_blank">'
        f'<img loading="lazy" src="/t/{a}"></a>'
        f'<a href="/i/{b}" target="_blank"><img loading="lazy" src="/t/{b}"></a>'
        f'<div class="z">{fmt(score)}{"" if c is None else f" &nbsp; cos {c:.3f}"}'
        f' &nbsp; #{a} vs #{b}{" &nbsp; sheet" if (sa or sb) else ""}'
        f' {rej_button(b)}</div></div>'
        for a, b, score, c, sa, sb in rows if a not in HIDDEN and b not in HIDDEN)
    shown = "" if len(w) == 1 else " (before filtering)"
    keep = {"method": [method], **({"cut": [cut]} if cut else {}),
            **({"cos": [cos]} if cos else {}), **({"sheets": [sheets]} if sheets else {})}
    tabs = " &middot; ".join(
        f'<a href="/dupes?{urllib.parse.urlencode({**keep, "method": r[0]}, doseq=True)}">'
        f'{e(r[0])} ({r[1]:,})</a>' for r in by)
    prev, nxt = (pager("/dupes", keep, page, more, d) for d in (-1, 1))
    # only sha256 still groups; the rest are pairs, and calling one side the
    # keeper was what made a 736k-member phash group look like a review queue
    lead = ("Left is the keeper, right the duplicate" if method == "sha256"
            else "One pair, both sides equal")
    sh = urllib.parse.urlencode({**keep, "sheets": "" if sheets else "no"}, doseq=True)
    return (f'{head("pad dupes")}{nav("/dupes")} {tabs} &nbsp; <b>{n:,}</b> '
            f"{e(method)} duplicates{shown} &nbsp; {prev} {nxt}"
            f' &nbsp; <a href="/dupes?{sh}">{"show" if sheets else "hide"} sheet pairs</a>'
            f'<p class="hint">{lead}; '
            f"{'least similar' if method in COSINE else 'most distant'} pairs first, so the "
            "top of this page is the borderline the threshold drew. If these are not "
            "duplicates the cut-off is too loose; if you have to page far to find a wrong "
            "one it is too tight &mdash; add <code>&amp;cos=0.995</code> (or "
            "<code>&amp;cut=4</code> for the hash distance) to try a tighter one against "
            "the pairs already recorded. Rejecting moves the duplicate to "
            "<code>rejects</code>.</p>"
            f'<div class="grid">{cells}</div>{SCRIPT}')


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
    tabs = " &middot; ".join(f'<a href="/groups?kind={urllib.parse.quote(r[0])}">'
                            f"{e(r[0])} ({r[1]:,})</a>" for r in kinds)
    nxt = (f'<a href="/groups?kind={urllib.parse.quote(kind)}&p={page + 1}">next</a>'
           if (page + 1) * 12 < n else "")
    prev = (f'<a href="/groups?kind={urllib.parse.quote(kind)}&p={page - 1}">prev</a>'
            if page else "")
    return (f'{head("pad groups")}{nav("/groups")} {tabs} &nbsp; <b>{n:,}</b> groups'
            f" &nbsp; {prev} {nxt}"
            f'<div class="cards" style="margin-top:12px">{"".join(blocks)}</div>')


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
    """Nearest neighbours in NaFlex space. A brute-force vec0 scan over 1.2M
    vectors is ~14s, so it is a separate fetch the detail page makes on demand
    rather than part of rendering it."""
    rows = q("SELECT image_id, distance FROM emb_naflex WHERE embedding MATCH"
             " (SELECT embedding FROM emb_naflex WHERE image_id = ?) AND k = ?",
             (id_, k))
    return "".join(
        f'<a href="/i/{r[0]}" target="_blank" title="cosine distance {r[1]:.3f}">'
        f'<img loading="lazy" src="/t/{r[0]}"></a>' for r in rows if r[0] != id_) \
        or "<i>not embedded yet</i>"
