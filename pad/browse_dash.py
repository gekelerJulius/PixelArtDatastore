"""The aggregate views: `/` and `/labels`, plus the Chart.js helpers.

The corpus as numbers rather than as a grid of sprites. `browse.py` is the
server and the module docstring.
"""
from functools import lru_cache
import json
import time
import urllib.parse

import numpy as np

from . import db as dbmod
from . import pg
from . import outliers as out

from .browse_util import (_sample, complete_ids, corpus_ref, e, q, scoring, shell,
                          srcs_list, thumb, touch)

from .status import BACKUP_STALE, last_backup
from .browse_views import REJECT_KIND, reject_kinds

from .browse_review import cut_png, cut_queue


# ---------------------------------------------------------------- dashboards
#
# Everything below is aggregate views: the corpus as numbers rather than as a
# grid of sprites. Two rules keep them usable on a 1.2M-row store:
#
# * every panel is one SQL aggregate, sampled with `id % N` where a full scan
#   would be seconds. A histogram of 62k images has the same shape as one of
#   1.2M and costs 2% of the read.
# * results are cached per process behind `?refresh=1`, like scoring().

# Categorical, so the constraint is that any two are told apart side by side,
# not that the set is pretty: these walk the hue circle from the gold accent
# at min pairwise CIE76 dE 22.9, every swatch at 4.85:1 or better on --panel.
# The all-warm set this replaced held three teals inside dE 9 of each other
# and two pinks inside 5.2, and stacked series in /dash read as one band.
PAL = ["#d9a443", "#6fb8d9", "#8fd06a", "#e0798f", "#9b7ae0", "#4fc9b0",
       "#e6884a", "#8fa0e8", "#c9cf5a", "#d97fc4"]
SAMPLE = pg.DASH_SAMPLE  # one row in 20: the shape of the corpus, not its rows

# ...taken by page rather than by `id % SAMPLE = 0`, which has no index and is
# therefore a full scan of `images` to return a twentieth of it: four of
# `dash_rows`'s six panels were that scan, 0.73-0.92s each and 4.34s for the
# call (§ 14eh). One in 20 is 5% of pages, so the estimator's multiplier is
# unchanged. SYSTEM draws whole pages and its rows are clustered by insertion
# order, which is why the *unsampled* `caps` stays unsampled: these five are
# shapes and rankings, and a page cluster moves a ranking far less than it
# moves a total.
TABLESAMPLE = f"TABLESAMPLE SYSTEM ({100 / SAMPLE})"

_cid = iter(range(1, 10**6))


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


def kpi(label, value, sub="", cls=""):
    return (f'<div class="kpi {cls}"><b>{value}</b><span>{e(label)}'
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
    return out.scores(dbmod.connect(), where=f"i.id % {SAMPLE} = 0 AND i.state = 'live'")


def totals():
    """The headline numbers. One scan of `images` and one of the views.

    It was six correlated subqueries over a 1.2M-row table, then one scan of
    six columns, and it is a read of `dash_sources` plus one pass over the
    stage stamps - which is why there is no cache on it any more (§ 7).
    """
    d = dict(q("SELECT count(*) img, sum(bytes) bytes,"
               " count(*) FILTER (WHERE clean_path IS NOT NULL) cleaned,"
               " count(*) FILTER (WHERE clean_path IS NOT NULL"
               "                  AND clean_path <> path) repaired,"
               " count(*) FILTER (WHERE measured_at IS NOT NULL) measured,"
               " count(*) FILTER (WHERE embedded_at IS NOT NULL) emb_image,"
               " count(*) FILTER (WHERE text_at IS NOT NULL) emb_text,"
               " count(*) FILTER (WHERE cap_wd_at IS NOT NULL"
               "                  OR cap_florence2_at IS NOT NULL) capped"
               " FROM images WHERE state = 'live'")[0])
    d["srcs"] = q("SELECT count(*) FROM dash_sources")[0][0]
    d["rejects"] = q("SELECT coalesce(sum(n), 0)::bigint FROM dash_states"
                     " WHERE state <> 'live'")[0][0]
    d["faceted"] = q("SELECT coalesce(sum(n), 0)::bigint FROM dash_facts"
                     " WHERE attr = 'style'")[0][0]
    d.update(dict(q("SELECT (SELECT count(*) FROM captions) caps,"
                    " (SELECT count(*) FROM groups) groups")[0]))
    return d


def timeline(hours=96):
    """Rows added, rejected and captioned per hour. What the pipeline did lately.

    Three hourly GROUP BYs over `images` and `captions` became one read of
    `dash_timeline`, which a pipeline phase refreshes (§ 7). Up to an hour
    stale by construction, which is what the owner asked for.
    """
    got = {}
    for kind, d, n in q("SELECT kind, d, n FROM dash_timeline"
                        " WHERE d > now() - make_interval(hours => ?)", (hours,)):
        got.setdefault(kind, {})[d] = n
    keys = sorted({d for s in got.values() for d in s})
    labels = [d.astimezone().strftime("%d %b %H:%M") for d in keys]
    return labels, [(k, [got.get(k, {}).get(d, 0) for d in keys])
                    for k in ("ingested", "rejected", "captioned")]


def clear_caches():
    """What is left of `?refresh=1`.

    Most of what was cached here is a view read now and needs no cache:
    `totals`, `timeline`, `dash_rows`, `label_rows`, `srcs_list`,
    `reject_kinds` and `palette_top` all come off a materialized view or a
    partial index, and `pending_counts` is fifteen near-empty index lookups
    where it was eleven seconds of anti-joins (§ 7). What stays is the numpy:
    `scoring`, `corpus_ref` and `sample` are numpy over a sample of the corpus,
    not queries.
    """
    touch()
    for f in (scoring, corpus_ref, _sample, sample, complete_ids, cut_queue):
        f.cache_clear()
    thumb.cache_clear()
    cut_png.cache_clear()


def pending_counts():
    """pipeline.pending(), so the dashboard and `./status.py` cannot disagree.

    Live and uncached, unlike every other number on this page: pipeline
    progress is the one thing that must not be an hour old, and it is now a
    handful of lookups on partial indexes that shrink towards empty as the
    backlog clears (§ 7). `pipeline.pending` runs them concurrently, so this
    costs the slowest stage's count and not the sum of fifteen - 6s to 2.1s,
    and the 2.1s is `attrs` alone.
    """
    from . import pipeline
    return pipeline.pending(dbmod.connect())


def palette_top(n=48):
    """The corpus palette: the colours that appear in most images' top-colour lists."""
    rows = q("SELECT colour, n FROM dash_palette ORDER BY n DESC LIMIT ?", (n,))
    return [(r[0], r[1]) for r in rows]


def dash_rows():
    """The dashboard's plain SQL. Every panel is an aggregate over the whole
    table, and the two that scan it (the source list, the reject reasons) read
    a materialized view instead; the rest are sampled or grouped on a column
    the core holds."""
    return {
        "srcs": q(f"SELECT i.source, count(*) * {SAMPLE} n,"
                  " avg(i.width*i.height)::float8 area, avg(i.n_colors)::float8 col"
                  f" FROM images i {TABLESAMPLE}"
                  " WHERE i.state = 'live'"
                  " GROUP BY 1 ORDER BY 2 DESC"),
        "caps": dict(q("SELECT i.source, count(*) FROM images i"
                       " WHERE i.state = 'live' AND (i.cap_wd_at IS NOT NULL"
                       " OR i.cap_florence2_at IS NOT NULL) GROUP BY 1")),
        "sizes": q(f"SELECT width || 'x' || height, count(*) c FROM images {TABLESAMPLE}"
                   " GROUP BY 1 ORDER BY 2 DESC LIMIT 20"),
        "fmts": q(f"SELECT format, count(*) FROM images {TABLESAMPLE}"
                  " GROUP BY 1 ORDER BY 2 DESC LIMIT 7"),
        "scales": q("SELECT CASE WHEN pixel_scale > 8 THEN '>8'"
                    f" ELSE pixel_scale::text END, count(*) FROM images {TABLESAMPLE}"
                    " GROUP BY 1 ORDER BY 2 DESC"),
        "reasons": q(f"SELECT {REJECT_KIND}, sum(n)::bigint FROM dash_states"
                     " WHERE state <> 'live' GROUP BY 1 ORDER BY 2 DESC LIMIT 8"),
    }


def label_rows():
    """The content panels. The facet counts come off `dash_facts`, which is
    every (attr, value, source) triple already counted; `content_tags` is what
    the object and tag clouds read, so the viewer's "tag" is the same surface
    downstream users get."""
    def facet(attr, limit):
        return q("SELECT value, n FROM dash_facts WHERE attr = ?"
                 " AND source = 'attrs' ORDER BY n DESC LIMIT ?", (attr, limit))
    return {
        "styles": facet("style", 25),
        "persp": facet("perspective", 200),
        "objs": q("SELECT tag, n FROM dash_tags WHERE kind = 'object'"
                  " ORDER BY n DESC LIMIT 40"),
        "tags": q("SELECT tag, n FROM dash_tags WHERE kind = 'source'"
                  " ORDER BY n DESC LIMIT 60"),
        "fam": q("SELECT v, n FROM dash_meta WHERE k = 'family'"
                 " ORDER BY n DESC LIMIT 20"),
        # provenance, deliberately not part of any content query: an author
        # called "pixelrobot" is not a robot. See SCOPES in search().
        "authors": q("SELECT v, n FROM dash_meta WHERE k = 'author'"
                     " ORDER BY n DESC LIMIT 40"),
        "models": q("SELECT model, count(*) n, avg(length(text))::float8 len,"
            " min(length(text)),"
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

    when, size, days = last_backup()
    stale = days > BACKUP_STALE
    tiles = "".join([
        kpi("last backup", f"{days:.1f}d ago" if when else "never",
            "over 3 days: is the Extern disk there?" if stale else f"{when:%b %d}, {size}",
            "bad" if stale else ""),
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
      `background:${{s[1] ? '#d9a443' : '#67b88a'}}"></i></div></td></tr>`).join('') +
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
