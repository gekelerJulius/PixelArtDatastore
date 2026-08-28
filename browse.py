#!/usr/bin/env python
"""Look at what's actually in the library. `./browse.py` then open localhost:8800.

stdlib http.server on purpose: this is a debug tool for one person on one
machine, and a web framework would be a dependency and a deploy story for a
page that is two SQL queries and an <img> grid.
"""
import html
import io
import json
import sys
import urllib.parse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

from pad import db as dbmod
from pad import ingest
from pad import outliers as out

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
        for u, n in (("/", "images"), ("/outliers", "outliers"),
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
    if args.get("refresh"):
        scoring.cache_clear()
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
    return f"""<style>{CSS}</style><title>pad outliers</title>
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
    term = (args.get("q") or [""])[0].strip()
    if term:
        where.append("(meta LIKE ?1 OR style LIKE ?1 OR objects LIKE ?1 OR path LIKE ?1"
                     " OR id IN (SELECT image_id FROM captions WHERE text LIKE ?1))")
        p.append(f"%{term}%")
    w = " AND ".join(where)
    page = int((args.get("p") or ["0"])[0])
    n = q(f"SELECT count(*) FROM images WHERE {w}", p)[0][0]
    rows = q(f"SELECT id, width, height, n_colors, source FROM images WHERE {w}"
             f" ORDER BY id DESC LIMIT {PAGE} OFFSET {page * PAGE}", p)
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
    return f"""<style>{CSS}</style><title>pad browse</title>
<form>{nav("/")} <input name="q" value="{e(term)}" placeholder="search captions, meta, objects" size=40>
<select name="src"><option value="">all sources</option>{opts}</select>
<label><input type=checkbox name="style" value=1 {chk('style')}> has facets</label>
<label><input type=checkbox name="clean" value=1 {chk('clean')}> was cleaned</label>
<button>go</button> &nbsp;<b>{n:,}</b> images &nbsp; {pager("/", args, page, more, -1)} {pager("/", args, page, more, 1)}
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
    return (f"<style>{CSS}</style><title>pad rejects</title>"
            f'<form>{nav("/rejects")} all: {tabs} &nbsp; '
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
        ("style", e(r["style"] or "-")),
        ("perspective", e(r["perspective"] or "-")),
        ("objects", e(", ".join(json.loads(r["objects"] or "[]")) or "-")),
        ("lossy", "recompressed, repaired" if r["was_lossy"] else "-"),
        ("group", e(r["group_id"] or "-")),
    ]
    rows += [(c["model"], f'<pre>{e(c["text"])}</pre>') for c in caps] or \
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
    return (f"<style>{CSS}</style><title>image {id_}</title>{nav()}"
            f'<div class="cols" id="big">{imgs}<table>{table}'
            f'<tr><td>verdict</td><td>{rej_button(id_)} &mdash; moves this row to '
            f'<a href="/rejects?reason={MANUAL}">{MANUAL}</a>; the file stays on disk'
            f"</td></tr></table></div>{SCRIPT}")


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
            body = (outlier_view(args) if parts[0] == "outliers" else
                    rejects(args) if parts[0] == "rejects" else
                    detail(int(parts[1])) if parts[0] == "i" else index(args))
            self._send(body.encode(), "text/html; charset=utf-8")
        except Exception as ex:
            self.send_error(500, str(ex))

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        args = urllib.parse.parse_qs(u.query)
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


def demo():
    """One check: a row round-trips through search, detail and the thumbnailer."""
    rows, n, _, _ = search({})
    assert n and rows, "no images"
    id_ = rows[0]["id"]
    page = detail(id_)
    assert "palette" in page and "source" in page, page[:400]
    assert index({"q": ["pixel"], "clean": ["1"]}).count("<div class=\"cell\"") >= 0
    path = q("SELECT path FROM images WHERE id=?", (id_,))[0][0]
    assert thumb(path, THUMB)[:4] == b"\x89PNG"
    assert "rejected" in rejects({}) and "rejected" in rejects({"reason": ["blank"]})
    ids, sc, z, names, *_ = scoring()
    if len(ids):
        page = outlier_view({})
        assert "outlier" in page and "corpus median" in page
        assert "outlier score" in detail(int(ids[sc.argmax()])), "no panel on the worst image"
        assert "<div class=\"cell\"" in outlier_view({"axis": ["brightness"]})
    assert 'class="rej"' in index({}) and 'class="rej"' in page
    assert all('class="tabs"' in p for p in (index({}), rejects({}), detail(id_)))
    print(f"ok: {n:,} images, detail+thumb for id {id_}, {len(ids):,} scored")


if __name__ == "__main__":
    if "--check" in sys.argv:
        demo()
    else:
        port = int(sys.argv[1]) if len(sys.argv) > 1 else 8800
        print(f"http://localhost:{port}")
        ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
