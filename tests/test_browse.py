"""The review UI renders against the live store.

Every view is a pure function from query args to HTML, so this needs no server
and no browser — but it does need real rows, because what it is guarding is
that a schema or column rename does not silently blank a page.
"""
from pad import browse


def test_views_render(db):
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

    path = browse.q("SELECT path FROM images WHERE id=?", (id_,))[0][0]
    assert browse.thumb(path, browse.THUMB)[:4] == b"\x89PNG"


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
