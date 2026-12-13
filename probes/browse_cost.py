"""Where a page of the web viewer spends its time, at today's corpus size.

Every figure is one call of the real view function or the real SQL, against
the live store with the pipeline running - which is the condition the viewer
is actually used in. Quoted in docs/measured/bookkeeping.md.

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.browse_cost
"""
import sys
import time

from pad import db as dbmod


def t(label, fn):
    a = time.perf_counter()
    try:
        n = fn()
    except Exception as exc:                       # a view that needs state
        print(f"{label:38} FAILED {type(exc).__name__}: {exc}")
        return
    print(f"{label:38} {time.perf_counter() - a:7.2f}s  {n}")


def main():
    db = dbmod.connect()
    q = lambda sql, p=(): db.execute(sql, p).fetchone()

    print("== the grid (browse_views.search) ==")
    from pad import browse_views as v
    for label, args in (
            ("page 0, no filter", {}),
            ("page 100, no filter", {"p": ["100"]}),
            ("page 0, sort=big", {"sort": ["big"]}),
            ("page 0, sort=colours", {"sort": ["colours"]}),
            ("page 0, src filter", {"src": ["pixilart"]}),
            ("page 0, q=knight", {"q": ["knight"]}),
    ):
        t(label, lambda a=args: len(v.search(a)[0]))

    print("\n== the two halves of a grid page ==")
    t("count(*) FROM images", lambda: q("SELECT count(*) FROM images")[0])
    t("rows only, id DESC LIMIT 60",
      lambda: len(db.execute("SELECT id,width,height,n_colors,source FROM images"
                             " ORDER BY id DESC LIMIT 60").fetchall()))
    t("rows only, OFFSET 6000",
      lambda: len(db.execute("SELECT id,width,height,n_colors,source FROM images"
                             " ORDER BY id DESC LIMIT 60 OFFSET 6000").fetchall()))
    t("rows only, ORDER BY width*height DESC",
      lambda: len(db.execute("SELECT id FROM images ORDER BY width*height DESC"
                             " LIMIT 60").fetchall()))

    print("\n== the filter bar, on every page ==")
    from pad import browse_util as u
    t("srcs_list()", lambda: len(u.srcs_list()))
    t("scoring() cold, as after a restart", lambda: len(u.scoring()))

    print("\n== the dashboards (first hit; lru_cached after) ==")
    from pad import browse_dash as d
    t("dash_rows()", lambda: len(d.dash_rows()))
    t("label_rows()", lambda: len(d.label_rows()))
    t("totals()", lambda: len(d.totals()))
    t("timeline()", lambda: len(d.timeline()))
    t("pending_counts()", lambda: len(d.pending_counts()))
    t("palette_top()", lambda: len(d.palette_top()))
    d.scoring()                         # cold in the filter bar above: per process
    t("dash() warm: the whole of /", lambda: len(d.dash({})))
    t("labels_view() warm", lambda: len(d.labels_view({})))

    print("\n== /label (cold first, as after a restart) ==")
    from pad import browse_label as lab
    t("label_items(deck) cold", lambda: len(lab.label_items(12, set(), "deck")))
    t("label_items(deck) warm", lambda: len(lab.label_items(12, set(), "deck")))
    t("label_stats(deck)", lambda: len(lab.label_stats("", "", "deck")))

    print("\n== other pages ==")
    last = q("SELECT max(image_id) FROM emb_image")[0]
    t("browse_views.detail()", lambda: len(v.detail(last)))
    t("browse_views.similar()", lambda: len(v.similar(last)))
    t("browse_views.dupes_view()", lambda: len(v.dupes_view({})))
    t("browse_views.groups_view()", lambda: len(v.groups_view({})))
    t("browse_views.rejects()", lambda: len(v.rejects({})))


if __name__ == "__main__":
    sys.exit(main())
