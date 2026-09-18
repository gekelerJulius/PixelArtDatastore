"""Purging frees the file and keeps every way back to it."""
import json
import os
import sqlite3

from pad import purge


def _db(tmp):
    d = sqlite3.connect(os.path.join(tmp, "t.db"))
    d.execute("CREATE TABLE rejects (path TEXT PRIMARY KEY, sha256 TEXT,"
              " source TEXT, reason TEXT NOT NULL, meta TEXT, at REAL NOT NULL)")
    d.execute("CREATE TABLE images (id INTEGER PRIMARY KEY, path TEXT UNIQUE,"
              " clean_path TEXT)")
    return d


def _file(tmp, name, size=1024):
    p = os.path.join(tmp, name)
    with open(p, "wb") as f:
        f.write(b"\0" * size)
    return p


def test_files_skip_live_paths_and_missing_ones(tmp):
    d = _db(tmp)
    gone = _file(tmp, "dup.png")
    shared = _file(tmp, "live.png")         # rejected once, an image again now
    rows = [(gone, "duplicate: of x"), (shared, "blank"),
            (f"{tmp}/pack.zip!inner.png", "too small"),
            (_file(tmp, "judged.png"), "manual_review")]
    d.executemany("INSERT INTO rejects (path, reason, at) VALUES (?,?,0)", rows)
    d.execute("INSERT INTO images (path) VALUES (?)", (shared,))

    n, b = purge.files(d, "deterministic", apply=True)
    assert (n, b) == (1, 1024), (n, b)      # only the duplicate: zip is not a file
    assert not os.path.exists(gone) and os.path.exists(shared)
    # the row - source, meta, sha - is what makes it reversible, never the file
    assert d.execute("SELECT count(*) FROM rejects").fetchone()[0] == 4
    assert purge.files(d, "review", apply=False)[0] == 1   # dry run keeps it
    assert os.path.exists(os.path.join(tmp, "judged.png"))


def test_meta_keeps_the_url_and_only_deterministic_rows(tmp):
    d = _db(tmp)
    m = json.dumps({"url": "http://x/1", "author": "a", "description": "z" * 500,
                    "tags": ["t"] * 50})
    d.executemany("INSERT INTO rejects (path, reason, meta, at) VALUES (?,?,?,0)",
                  [("/a", "too small", m), ("/b", "reject_suspect:v31", m)])
    n, saved = purge.meta(d, apply=True)
    kept = dict(d.execute("SELECT path, meta FROM rejects").fetchall())
    assert (n, saved > 500) == (1, True), (n, saved)
    assert json.loads(kept["/a"]) == {"url": "http://x/1", "author": "a"}
    assert kept["/b"] == m                  # a judgement keeps what a re-look needs


def _images_db(tmp):
    d = sqlite3.connect(os.path.join(tmp, "i.db"))
    d.row_factory = sqlite3.Row
    d.execute("CREATE TABLE images (id INTEGER PRIMARY KEY, path TEXT UNIQUE,"
              " clean_path TEXT, width INT, height INT, native_w INT,"
              " native_h INT, was_lossy INT)")
    return d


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
    d.executemany("INSERT INTO images VALUES (?,?,?,?,?,?,?,?)", rows)

    assert purge.copies(d, apply=False)[0] == 1           # dry run keeps the file
    assert os.path.exists(rows[0][2])
    n, b = purge.copies(d, apply=True)
    assert n == 1 and b > 0, (n, b)
    assert not os.path.exists(rows[0][2])                 # the copy is gone
    assert os.path.exists(rows[1][2]) and os.path.exists(rows[2][2])
    got = dict(d.execute("SELECT id, clean_path = path FROM images"))
    assert got == {1: 1, 2: 0, 3: 0}, got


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
    d.execute("INSERT INTO images VALUES (1,?,?,64,64,8,8,0)", (orig, src))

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
    for i, p in enumerate([*same, liar]):
        d.execute("INSERT INTO images VALUES (?,?,NULL,1,1,1,1,0)", (i, p))
    d.execute("ALTER TABLE images ADD COLUMN sha256 TEXT")
    d.execute("UPDATE images SET sha256='deadbeef'")   # all three claim to match

    n, b = purge.links(d, apply=True)
    assert (n, b) == (1, 4096), (n, b)           # the liar is compared, not trusted
    assert os.stat(same[0]).st_ino == os.stat(same[1]).st_ino
    assert os.stat(liar).st_ino != os.stat(same[0]).st_ino
    assert os.path.getsize(liar) == 2048         # and is untouched
    assert purge.links(d, apply=True)[0] == 0    # idempotent: already one inode
