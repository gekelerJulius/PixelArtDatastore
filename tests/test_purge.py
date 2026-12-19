"""Purging frees the file and keeps every way back to it."""
from _store import add, scratch
import json
import os

import pytest

from pad import purge


@pytest.fixture(autouse=True)
def _store(tmp, monkeypatch):
    monkeypatch.setattr(purge, "STORE", tmp)


def test_files_leave_what_is_outside_the_store_and_stop_at_the_budget(tmp, monkeypatch):
    d = scratch()
    store = tmp / "store"
    store.mkdir()
    monkeypatch.setattr(purge, "STORE", store)
    theirs = _file(tmp, "owners-project.png")
    _rejects(d, [(theirs, "blank")] + [(_file(store, f"{k}.png", 2**20), "reject_gate:v5") for k in range(4)])
    assert purge.files(d, "deterministic", apply=True) == (0, 0) and os.path.exists(theirs)
    assert purge.files(d, "gate", apply=True, gb=2 / 1024) == (2, 2 * 2**20)
    assert len(os.listdir(store)) == 2


def _rejects(db, rows):
    """`rejects` is a state, not a table: one non-live images row per path."""
    for i, (path, reason, *rest) in enumerate(rows, 1):
        add(db, path, id=i, state="rejected", reason=reason,
            **({"meta": rest[0]} if rest else {}))
    db.commit()


def _file(tmp, name, size=1024):
    p = os.path.join(tmp, name)
    with open(p, "wb") as f:
        f.write(b"\0" * size)
    return p


def test_files_skip_live_paths_and_missing_ones(tmp):
    d = scratch()
    gone = _file(tmp, "dup.png")
    shared = _file(tmp, "live.png")         # rejected once, live again now
    _rejects(d, [(gone, "duplicate: of x"), (shared, "blank"),
                 (f"{tmp}/pack.zip!inner.png", "too small"),
                 (_file(tmp, "judged.png"), "manual_review")])
    # the same id, put back: a restore is one UPDATE and never a second row,
    # which is why "rejected once and live again" is not two paths any more.
    d.execute("UPDATE images SET state='live' WHERE path=?", (shared,))
    d.commit()

    n, b = purge.files(d, "deterministic", apply=True)
    assert (n, b) == (1, 1024), (n, b)      # only the duplicate: zip is not a file
    assert not os.path.exists(gone) and os.path.exists(shared)
    # the row - source, meta, sha - is what makes it reversible, never the file
    assert d.execute("SELECT count(*) FROM images").fetchone()[0] == 4
    assert purge.files(d, "review", apply=False)[0] == 0   # manual_review is never a purge pass (§ 14hk)
    assert os.path.exists(os.path.join(tmp, "judged.png"))


def test_files_keep_a_fresh_retirement(tmp):
    d = scratch()
    new, old = _file(tmp, "new.png"), _file(tmp, "old.png")
    _rejects(d, [(new, "blank"), (old, "blank")])
    d.execute("UPDATE images SET retired_at = now() - interval '2 hours' WHERE path=?", (new,))
    d.execute("UPDATE images SET retired_at = now() - interval '2 days' WHERE path=?", (old,))
    d.commit()
    assert purge.files(d, "deterministic", apply=True)[0] == 1
    assert os.path.exists(new) and not os.path.exists(old)


def test_files_never_purge_manual_review(tmp):
    """The tier's url is a post page, never the file: 13.5% [0.091, 0.190] of
    the sampled urls serve the row's own bytes, and 80% of the tier is a sheet
    cell whose cutter is gone (b36f521, 0/157 [0.000, 0.023]). Its file is the
    only copy, so a purge there is not reversible (§ 14hk)."""
    d = scratch()
    kept = _file(tmp, "review.png")
    _rejects(d, [(kept, "manual_review: not pixel art"),
                 (_file(tmp, "sus.png"), "reject_suspect: 0.91")])
    n, b = purge.files(d, "review", apply=True)
    assert (n, b) == (1, 1024), (n, b)      # only the suspect
    assert os.path.exists(kept) and not os.path.exists(os.path.join(tmp, "sus.png"))


def test_meta_keeps_the_url_and_only_deterministic_rows(tmp):
    d = scratch()
    m = {"url": "http://x/1", "author": "a", "description": "z" * 500,
         "tags": ["t"] * 50}
    _rejects(d, [("/a", "too small", json.dumps(m)),
                 ("/b", "reject_suspect:v31", json.dumps(m))])
    n, saved = purge.meta(d, apply=True)
    # jsonb, so it comes back as a dict rather than as the text that went in
    kept = dict(d.execute("SELECT i.path, s.meta FROM images i"
                          " JOIN image_side s ON s.image_id = i.id").fetchall())
    assert (n, saved > 500) == (1, True), (n, saved)
    assert kept["/a"] == {"url": "http://x/1", "author": "a"}
    assert kept["/b"] == m                  # a judgement keeps what a re-look needs


def _images_db(tmp):
    return scratch()


def _image(db, id_, path, clean_path, w, h, nw, nh, sha=None):
    add(db, path, id=id_, clean_path=clean_path, width=w, height=h,
        native_w=nw, native_h=nh, was_lossy=False, **({} if sha is None else
                                                      {"sha256": sha}))


def _png(tmp, name, size):
    from PIL import Image
    p = os.path.join(tmp, name)
    Image.new("RGBA", size, (1, 2, 3, 255)).save(p, "PNG")
    return p


def test_copies_drops_only_the_re_encodes(tmp):
    d = _images_db(tmp)
    # 1: clean changed nothing. 2: clean collapsed an 8x upscale. 3: the row
    # says nothing changed, but `width` is post-fit and the original is bigger -
    # the case only a header read can tell apart.
    rows = [(1, _png(tmp, "a.png", (16, 16)), _png(tmp, "a-d.png", (16, 16)),
             16, 16, 16, 16, 0),
            (2, _png(tmp, "b.png", (64, 64)), _png(tmp, "b-d.png", (8, 8)),
             64, 64, 8, 8, 0),
            (3, _png(tmp, "c.png", (99, 99)), _png(tmp, "c-d.png", (32, 32)),
             32, 32, 32, 32, 0)]
    for id_, p, cp, w, h, nw, nh, _ in rows:
        _image(d, id_, p, cp, w, h, nw, nh)
    d.commit()

    assert purge.copies(d, apply=False)[0] == 1           # dry run keeps the file
    assert os.path.exists(rows[0][2])
    n, b = purge.copies(d, apply=True)
    assert n == 1 and b > 0, (n, b)
    assert not os.path.exists(rows[0][2])                 # the copy is gone
    assert os.path.exists(rows[1][2]) and os.path.exists(rows[2][2])
    got = dict(d.execute("SELECT id, clean_path = path FROM images"))
    assert got == {1: True, 2: False, 3: False}, got


def test_recompress_is_lossless_including_under_transparent_pixels(tmp):
    import numpy as np
    from PIL import Image
    from pad import clean

    d = _images_db(tmp)
    # RGB under a fully transparent pixel: libwebp zeroes it unless `exact`,
    # which is invisible and changes variants.signature's hash.
    a = np.zeros((8, 8, 4), np.uint8)
    a[..., :3] = 200
    a[0, 0] = (7, 9, 11, 0)
    src = os.path.join(tmp, "src.png")
    Image.fromarray(a).save(src, "PNG")
    orig = os.path.join(tmp, "orig.png")
    Image.new("RGBA", (64, 64)).save(orig, "PNG")
    _image(d, 1, orig, src, 64, 64, 8, 8)
    d.commit()

    n, _ = purge.recompress(d, apply=True)
    assert n == 1
    new = d.execute("SELECT clean_path FROM images WHERE id=1").fetchone()[0]
    assert new.endswith(".webp") and not os.path.exists(src)
    with Image.open(new) as im:
        assert np.array_equal(np.asarray(im.convert("RGBA")), a)

    # ...and a file past libwebp's ceiling stays a PNG rather than failing
    assert clean._ext(20000, 4) == "png"


def test_links_shares_an_inode_only_when_the_bytes_match(tmp):
    d = _images_db(tmp)
    same = [_file(tmp, "x1.bin", 4096), _file(tmp, "x2.bin", 4096)]
    liar = _file(tmp, "x3.bin", 2048)            # same sha in the row, not on disk
    for i, p in enumerate([*same, liar], 1):
        _image(d, i, p, None, 1, 1, 1, 1, sha="deadbeef")   # all three claim to match
    d.commit()

    n, b = purge.links(d, apply=True)
    assert (n, b) == (1, 4096), (n, b)           # the liar is compared, not trusted
    assert os.stat(same[0]).st_ino == os.stat(same[1]).st_ino
    assert os.stat(liar).st_ino != os.stat(same[0]).st_ino
    assert os.path.getsize(liar) == 2048         # and is untouched
    assert purge.links(d, apply=True)[0] == 0    # idempotent: already one inode


def test_files_keep_a_labelled_image_unless_asked(tmp):
    d = scratch()
    judged, plain = _file(tmp, "judged.png"), _file(tmp, "plain.png")
    # a purgable tier: manual_review is never in a purge pass (§ 14hk), so the
    # LABELLED guard has to be tested on reject_suspect
    _rejects(d, [(judged, "reject_suspect: 0.91"), (plain, "reject_suspect: 0.87")])
    d.execute("INSERT INTO verdicts (image_id, model, ok, at) VALUES (1, 'reject_suspect', false, now())")
    d.commit()
    assert purge.files(d, "review", apply=True)[0] == 1
    assert os.path.exists(judged) and not os.path.exists(plain)
    assert purge.files(d, "review", apply=True, labelled=True)[0] == 1
    assert not os.path.exists(judged)


def test_files_keep_one_row_in_sample_on_every_pass(tmp, monkeypatch):
    d = scratch()
    monkeypatch.setattr(purge, "SAMPLE", 2)
    paths = [_file(tmp, f"{k}.png") for k in range(1, 5)]
    _rejects(d, [(p, "reject_gate:v5") for p in paths])
    assert purge.files(d, "gate", apply=True)[0] == 2
    assert purge.files(d, "gate", apply=True)[0] == 0      # the same two stay
    assert [os.path.exists(p) for p in paths] == [False, True, False, True]


def test_files_take_the_derived_file_and_null_the_row(tmp, monkeypatch):
    d = scratch()
    store = tmp / "store"
    (store / "derived").mkdir(parents=True)
    monkeypatch.setattr(purge, "STORE", store)
    orig, der = _file(store, "1.png"), _file(store / "derived", "1.webp", 512)
    lone = _file(store / "derived", "2.webp", 512)       # its original went in an earlier pass
    _rejects(d, [(orig, "reject_gate:v5"), (str(store / "2.png"), "reject_gate:v5"),
                 (_file(store, "3.png"), "reject_gate:v5")])
    d.execute("UPDATE images SET clean_path = ? WHERE id = 1", (der,))
    d.execute("UPDATE images SET clean_path = ? WHERE id = 2", (lone,))
    d.execute("UPDATE images SET clean_path = path, retired_at = now() WHERE id = 3")
    d.commit()
    assert purge.files(d, "gate", apply=True) == (2, 1024 + 512 + 512)
    assert not os.path.exists(der) and not os.path.exists(lone)
    assert [r[0] for r in d.execute("SELECT clean_path FROM images WHERE id < 3")] == [None, None]
    assert purge.files(d, "gate", apply=True, grace="0 hours")[0] == 1   # the fresh one, on request
