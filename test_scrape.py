"""Parser and harvest bookkeeping. No network: `get` is replaced by a stub."""
import io
import json
import tempfile
import time
import urllib.parse
from pathlib import Path

from PIL import Image

from pad import scrape
from pad.db import connect


def png():
    # two colours, not one: a single flat colour is what features.reject calls
    # "blank", so a solid fixture never reaches the images table at all
    buf = io.BytesIO()
    im = Image.new("RGB", (8, 8), (255, 0, 0))
    im.putpixel((0, 0), (0, 255, 0))
    im.save(buf, "PNG")
    return buf.getvalue()


def test_parse():
    imgs, hrefs = scrape.parse(
        '<a href="/browse/cats"><img data-lazy_src="cdn/a.png" alt="A cat"></a>'
        '<img src="https://x.test/b.gif">', "https://freepixel.art/browse")
    assert [i["url"] for i in imgs] == ["https://freepixel.art/cdn/a.png",
                                        "https://x.test/b.gif"], imgs
    assert imgs[0]["alt"] == "A cat"
    assert hrefs == ["https://freepixel.art/browse/cats"]
    print("  parse: relative urls resolved, alt text kept")


def test_harvest(tmp):
    calls = []
    real_get, scrape.get = scrape.get, lambda url, **kw: calls.append(url) or png()
    try:
        db = connect(tmp / "t.db")
        items = [{"url": "https://x.test/a.png", "title": "A", "page": "https://x.test/"},
                 {"url": "https://x.test/b.png", "title": "B"},
                 {"url": "https://x.test/page.html", "title": "not an image"}]

        got = list(scrape.harvest(db, items, "test", "CC0", dest=tmp / "d"))
        assert [g[0] for g in got] == ["https://x.test/a.png",
                                       "https://x.test/b.png"], got
        assert all(err is None for _, _, err in got), got
        rows = db.execute("SELECT source, license, meta FROM images ORDER BY id").fetchall()
        assert len(rows) == 2 and rows[0]["source"] == "test"
        assert rows[0]["license"] == "CC0"
        assert json.loads(rows[0]["meta"])["title"] == "A"

        # second pass: every url is in `seen`, so nothing is fetched twice
        before = len(calls)
        assert list(scrape.harvest(db, items, "test", dest=tmp / "d")) == []
        assert len(calls) == before, "re-downloaded a url already seen"
        print("  harvest: metadata stored, non-images skipped, urls fetched once")

        db2 = connect(tmp / "t2.db")
        many = [{"url": f"https://x.test/{i}.png"} for i in range(10)]
        assert len(list(scrape.harvest(db2, many, "t", limit=3, dest=tmp / "e"))) == 3
        print("  harvest: --limit stops the crawl")
    finally:
        scrape.get = real_get


FRAGMENT = """
<shreddit-post permalink="/r/PixelArt/comments/abc/a_cat/" content-href="https://i.redd.it/x.png"
  created-timestamp="2026-08-26T00:14:35+0000" id="t3_abc" post-title="A cat"
  post-type="image" score="12" author="someone"></shreddit-post>
<shreddit-post permalink="/r/PixelArt/comments/def/g/" content-href="https://www.reddit.com/gallery/def"
  id="t3_def" post-title="A gallery" post-type="gallery" score="3" author="other"></shreddit-post>
<faceplate-partial src="/svc/shreddit/community-more-posts/new/?after=dDNfYWJj&name=PixelArt">
"""


def test_reddit_parse():
    posts, nxt = scrape._reddit_posts(FRAGMENT, "PixelArt")
    assert [h for h, _ in posts] == ["https://i.redd.it/x.png",
                                     "https://www.reddit.com/gallery/def"], posts
    meta = posts[0][1]
    assert meta["title"] == "A cat" and meta["author"] == "someone"
    assert meta["page"] == "https://www.reddit.com/r/PixelArt/comments/abc/a_cat/"
    assert nxt and "after=" in nxt, "lost the pagination cursor"
    # a direct image is taken as-is; a gallery has to be opened, so with no
    # browser context it yields nothing rather than saving the html page
    assert list(scrape._reddit_images(None, *posts[0])) == [{"url": "https://i.redd.it/x.png"} | meta]
    print("  reddit: post attrs, gallery split and cursor all parsed")


def test_reddit_dump(tmp):
    """A dump record must yield the direct url and rebuild gallery urls."""
    import subprocess
    from pad import scrape
    rows = [
        {"id": "aaa", "title": "knight", "author": "bob", "score": 5,
         "created_utc": 1600000000, "subreddit": "PixelArt", "selftext": "16x16",
         "permalink": "/r/PixelArt/comments/aaa/knight/",
         "url": "https://i.redd.it/knight.png"},
        {"id": "bbb", "title": "set", "score": 9, "permalink": "/r/PixelArt/c/bbb/",
         "url": "https://www.reddit.com/gallery/bbb",
         "media_metadata": {"m1": {"m": "image/png"}, "m2": {"m": "image/jpg"}}},
        {"id": "ccc", "title": "gone", "score": 3, "removed_by_category": "deleted",
         "url": "https://i.redd.it/gone.png"},
        {"id": "ddd", "title": "text post", "score": 1, "url": "https://example.com/x"},
        {"id": "eee", "title": "engine screenshot", "score": 2, "subreddit": "godot",
         "url": "https://i.redd.it/engine.png"},   # a skipped sub, e.g. a crosspost
    ]
    p = tmp / "PixelArt_submissions.zst"
    subprocess.run(["zstd", "-q", "-o", str(p)], check=True,
                   input="\n".join(json.dumps(r) for r in rows).encode())

    got = list(scrape.reddit_dump(str(p)))
    urls = [g["url"] for g in got]
    assert urls == ["https://i.redd.it/knight.png",
                    "https://i.redd.it/m1.png", "https://i.redd.it/m2.jpg"], urls
    assert got[0]["title"] == "knight" and got[0]["description"] == "16x16"
    assert got[0]["page"] == "https://www.reddit.com/r/PixelArt/comments/aaa/knight/"
    assert got[1]["score"] == 9
    assert "godot" in scrape.SKIP_SUBS and "godot" not in scrape.dump_subs(str(tmp))
    print("  reddit-dump: direct url kept, gallery ids rebuilt, removed/text/"
          "skipped-sub posts dropped")


def test_parallel_harvest(tmp):
    """workers>1 must keep order, keep per-host politeness, and survive errors."""
    import threading
    from pad import db, ingest, scrape

    hits, lock = [], threading.Lock()

    def fake_get(url, **kw):
        with lock:
            scrape.throttle(urllib.parse.urlparse(url).netloc, 0.05)
            hits.append((url, time.time()))
        if "bad" in url:
            raise OSError("dead host")
        return png()

    old, scrape.get = scrape.get, fake_get
    try:
        d = db.connect(tmp / "p.db")
        items = [{"url": f"https://h{i}.test/{'bad' if i % 3 else 'a'}{i}.png"}
                 for i in range(9)]
        got = list(scrape.harvest(d, iter(items), "par", dest=tmp / "par", workers=4))
    finally:
        scrape.get = old

    assert [u for u, _, _ in got] == [i["url"] for i in items], "order not preserved"
    assert sum(1 for _, id_, _ in got if id_) == 3, got
    assert sum(1 for _, _, e in got if e) == 6, got
    assert len(hits) == 9
    print("  parallel: order kept, failures isolated, every url fetched once")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        test_parse()
        test_reddit_parse()
        test_harvest(Path(d))
        test_reddit_dump(Path(d))
        test_parallel_harvest(Path(d))
    print("ok")


