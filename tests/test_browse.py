"""The review UI renders against the live store.

Every view is a pure function from query args to HTML, so this needs no server
and no browser — but it does need real rows, because what it is guarding is
that a schema or column rename does not silently blank a page.
"""

from _store import add, fact, scratch
from pad import browse, browse_views


def test_views_render(db, tmp):
    rows, n, _, _ = browse.search({})
    assert n and rows, "no images in the store"
    id_ = rows[0]["id"]

    page = browse.detail(id_)
    assert "palette" in page and "source" in page, page[:400]
    assert 'class="rej"' in browse.index({}) and 'class="rej"' in page
    assert all('class="tabs"' in p for p in
               (browse.index({}), browse.rejects({}), page))
    assert "rejected" in browse.rejects({}) and "rejected" in browse.rejects(
        {"reason": ["blank"]})

    # not the newest live row's file: the scraper is writing it while we read
    from PIL import Image
    Image.new("P", (16, 16)).save(tmp / "t.png")
    assert browse.thumb(tmp / "t.png", browse.THUMB)[:4] == b"\x89PNG"


def test_outlier_views_render(db):
    ids, score, *_ = browse.scoring()
    if not len(ids):
        import pytest
        pytest.skip("no stats measured yet")
    page = browse.outlier_view({})
    assert "outlier" in page and "corpus median" in page
    assert '<div class="cell"' in browse.outlier_view({"axis": ["brightness"]})
    worst = browse.detail(int(ids[score.argmax()]))
    assert "outlier score" in worst, "no panel on the worst image"


def test_hist_is_robust_to_outliers():
    """The histogram must clip, not let one 20000x20000 atlas own every bin."""
    values = [1.0] * 1000 + [1e9]
    labels, counts = browse.hist(values, bins=10)
    assert sum(counts) == 1001 and len(labels) == 10
    assert browse.hist([], bins=4) == ([], [])
    assert browse.hist([float("nan")] * 5) == ([], [])
    # log bins label in the original units, not in decades
    labels, _ = browse.hist([10, 100, 1000, 10000], bins=4, log=True)
    assert float(labels[0]) > 1


def test_chart_config_is_valid_json():
    import json
    html = browse.chart("t", browse.bars(["a", "b"], [1, 2]), "note")
    cfgs = html.split("new Chart(", 1)[1].rsplit(");", 1)[0].split(",", 1)[1]
    assert json.loads(cfgs)["data"]["datasets"][0]["data"] == [1, 2]


def test_dashboards_render(db):
    for page in (browse.dash({}), browse.labels_view({}), browse.groups_view({})):
        assert 'class="tabs"' in page
    assert "new Chart" in browse.dash({}) and "new Chart" in browse.labels_view({})
    assert "images" in browse.dash({}) and "captioners" in browse.labels_view({})
    assert browse.avg_png(n=8, size=16)[:4] == b"\x89PNG"


def test_scoped_filters_do_not_match_other_fields(tmp_path, monkeypatch):
    """A tag filter must not match an author, a URL or a caption."""
    con = scratch()
    rows = [(1, '{"tags":["space"],"author":"nobody"}', '["robot"]'),
            (2, '{"tags":["robot"],"author":"pixelrobot"}', '["tree"]'),
            (3, '{"tags":["tree"],"author":"pixelrobot","title":"a robot"}',
             '["tree"]')]
    for id_, meta, objects in rows:
        add(con, f"{chr(96 + id_)}.png", id=id_, source="s", width=16, height=16,
            n_colors=4, palette="[]", meta=meta)
        fact(con, id_, "style", "flat")
        fact(con, id_, "objects", objects)
    # `?author=` filters on the resolved key, which `pad authors` writes
    con.execute("INSERT INTO image_author VALUES (2, 's/pixelrobot', 's/pixelrobot',"
                " 'person', 'scrape'), (3, 's/pixelrobot', 's/pixelrobot', 'person', 'scrape')")
    con.commit()
    monkeypatch.setattr(browse_views, "q",
                        lambda sql, p=(): con.execute(sql, p).fetchall())

    ids = lambda a: {r["id"] for r in browse.search(a)[0]}   # noqa: E731
    assert ids({"obj": ["robot"]}) == {1}
    assert ids({"tag": ["robot"]}) == {2}
    assert ids({"author": ["s/pixelrobot"]}) == {2, 3}
    assert ids({"q": ["robot"], "match": ["text"]}) == {1, 3}   # objects + title, not the author


def test_static_serves_only_the_named_files():
    """The one place a url names a file. Everything else this server hands out
    is named by the database, and a path join here would undo that."""
    assert browse.static("app.css")[0].startswith(b"/* pad's own layer")
    assert browse.static("pico.min.css")[0][:9] == b"@charset "
    assert browse.static("label.js")[1] == "text/javascript"
    for bad in ("../db.py", "/etc/passwd", "app.css/../../db.py", ""):
        assert browse.static(bad) == (None, None), bad


def test_every_tab_reaches_a_route_that_renders(db):
    """A tab pointing at a path the handler 404s is the exact failure the top
    bar exists to prevent, and it is one typo away."""
    import urllib.parse

    ROUTES = {"": browse.dash, "images": browse.index, "label": None,
              "labels": browse.labels_view, "groups": browse.groups_view,
              "dupes": browse.dupes_view, "outliers": browse.outlier_view,
              "rejects": browse.rejects, "pairs": browse.pairs_view,
              "cuts": browse.cuts_view, "ab": browse.ab_view, "style": browse.style_view}
    for url, name in browse.VIEWS:
        u = urllib.parse.urlparse(url)
        part = u.path.strip("/")
        assert part in ROUTES, f"{name} -> {url} is not a route"
        args = urllib.parse.parse_qs(u.query)
        view = ROUTES[part] or (lambda a: browse.label_view(
            (a.get("q") or ["deck"])[0]))
        page = view(args)
        assert f'href="{url}" class="on"' in page, f"{url} does not light its tab"


def test_the_pager_is_dead_rather_than_missing_at_the_ends():
    first = browse.pagerbar("/images", {}, 0, more=True)
    assert 'aria-disabled="true">&lsaquo; prev' in first and "p=1" in first
    last = browse.pagerbar("/images", {}, 3, more=False)
    assert 'aria-disabled="true">next' in last and "p=2" in last


def test_reject_reasons_group_by_kind_not_by_keeper(db):
    """`duplicate of 167919` names its keeper, not a kind: 30,617 of the 39,254
    groups were one keeper each, and the filter they built was a 9.7 MB page."""
    rows = browse.reject_kinds()
    assert len(rows) < 40, f"{len(rows)} reason groups"
    assert not any(k.startswith("duplicate of ") for k, _ in rows)


def test_scoped_links_land_on_a_real_filter():
    """A facet on the detail page is the filter, not a string to retype."""
    for key in browse.SCOPES:
        assert f"/images?{key}=" in browse.scoped(key, "a b")
    assert 'a%20b' in browse.scoped("st", "a b"), "the value must be url-quoted"
    assert "<script>" not in browse.scoped("obj", "<script>")
    assert browse.scoped("obj", None) == browse.scoped_list("obj", None) == "-"
    assert browse.scoped_list("obj", '["sword", "shield"]').count("<a ") == 2


def test_clear_button_appears_only_when_something_is_filtered():
    assert browse.clear_btn("/images", {}) == ""
    assert browse.clear_btn("/images", {"p": ["3"]}) == ""      # paging is not a filter
    assert browse.clear_btn("/images", {"src": [""]}) == ""     # nor an empty select
    assert 'href="/images"' in browse.clear_btn("/images", {"src": ["reddit"]})
    assert "clear 2" in browse.clear_btn("/images", {"src": ["r"], "style": ["1"]})


def test_the_active_tab_says_so_twice():
    """class for the eye, aria-current for everything else."""
    bar = browse.nav("/images")
    assert bar.count('aria-current="page"') == 1
    assert '<a href="/images" class="on" aria-current="page">' in bar
    assert all(f'href="{u}"' in bar for u, _ in browse.VIEWS)


def test_thumb_bounds(tmp_path):
    """Offline: a thumb is inside [THUMB_MIN, THUMB] and keeps its aspect ratio.

    The floor is an integer upscale, so a 24x12 sprite comes back 168x84 and not
    160x80 - an off-grid pair is exactly what the grid used to show.
    """
    import io

    from PIL import Image

    from pad import browse

    def served(w, h):
        p = tmp_path / f"{w}x{h}.png"
        Image.new("RGBA", (w, h), (255, 0, 0, 255)).save(p)
        return Image.open(io.BytesIO(browse.thumb(str(p), browse.THUMB,
                                                  browse.THUMB_MIN))).size

    assert served(24, 12) == (168, 84)         # floored, 7x: the next factor up
    assert served(800, 400) == (384, 192)      # capped
    assert served(200, 200) == (200, 200)      # already inside: untouched


def test_dupes_renders_an_origin_that_carries_no_score(monkeypatch):
    """`veto`, `arrival`, `dedupe` and `apply` rows have a `cos` and no `score`.

    Formatting that NULL was a 500 on every one of those tabs - which is four
    of the six origins the store actually holds - and the "hash score" box
    filtered on it, so setting it emptied a tab no row in it could satisfy.
    """
    con = scratch()
    ids = [add(con, f"d{i}.png", source="s", width=16, height=16, n_colors=4,
               state="live") for i in range(2)]
    con.execute("INSERT INTO dupe_edges (a_id, b_id, origin, cos, at)"
                " VALUES (?, ?, 'veto', 0.995, now())", tuple(ids))
    con.commit()
    monkeypatch.setattr(browse_views, "q",
                        lambda sql, p=(): con.execute(sql, p).fetchall())
    page = browse_views.dupes_view({"method": ["veto"], "judged": ["all"]})
    assert "0.995000" in page                      # the cosine still renders
    assert "hash score" not in page                # and the dead box is gone
