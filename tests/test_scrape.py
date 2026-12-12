"""Parser and harvest bookkeeping. No network: `get` is replaced by a stub."""

from _store import scratch
import io
import json
import time
import urllib.parse

import pytest
from PIL import Image

from pad import scrape


@pytest.fixture(autouse=True)
def _disk(monkeypatch):
    # the real store's free space is not this file's input: at 95 GB free (under FLOOR_GB) every harvest test
    # parked in room() forever. test_nothing_lands_under_the_disk_floor sets its own floor.
    monkeypatch.setattr(scrape, "FLOOR_GB", 0.0)


def png():
    # two colours and 16x16: a flat colour is "blank" to features.reject and
    # anything smaller "too small", so neither ever reaches the images table
    buf = io.BytesIO()
    im = Image.new("RGB", (16, 16), (255, 0, 0))
    im.putpixel((0, 0), (0, 255, 0))
    im.save(buf, "PNG")
    return buf.getvalue()


def archive(files):
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def test_harvest_retries_what_was_not_an_answer(tmp, monkeypatch):
    """A timeout is asked again a day later with its title, until RETRY_TRIES;
    a 404 never is; a zip lands every image in it."""
    def two(c):
        buf = io.BytesIO()
        im = Image.new("RGB", (16, 16), c)
        im.putpixel((0, 0), (0, 0, 0))
        im.save(buf, "PNG")
        return buf.getvalue()

    flaky = {"a"}

    def fake(url, **kw):
        name = url.rsplit("/", 1)[1].split(".")[0]
        if name in flaky or name == "d":
            raise scrape.httpx.ReadTimeout("slow")
        if name == "b":
            req = scrape.httpx.Request("GET", url)
            raise scrape.httpx.HTTPStatusError("404", request=req, response=scrape.httpx.Response(404, request=req))
        return archive({"x/1.png": two((255, 0, 0)), "x/2.png": two((0, 0, 255))}) if url.endswith(".zip") \
            else two((0, 255, 0))
    monkeypatch.setattr(scrape, "get", fake)
    db = scratch()
    items = [{"url": f"https://x.test/{n}", "title": n} for n in ("a.png", "b.png", "c.zip", "d.png")]
    got = {u: (i, e) for u, i, e in scrape.harvest(db, items, "t", dest=tmp / "d")}
    assert got["https://x.test/c.zip"][0] and got["https://x.test/b.png"][1]
    assert sorted(m["member"] for (m,) in db.execute(
        "SELECT meta FROM image_side")) == ["x/1.png", "x/2.png"]

    assert list(scrape.retry(db)) == [], "not a day old yet"
    for attempt in (2, 3):
        db.execute("UPDATE seen SET at = at - 2 * ? * interval '1 second'",
                   (scrape.RETRY_AFTER,))
        (source, again), = scrape.retry(db)
        assert source == "t" and sorted(it["url"].rsplit("/", 1)[1] for it in again) == \
            (["a.png", "d.png"] if attempt == 2 else ["d.png"]), "a 404 is an answer"
        flaky.clear()
        list(scrape.harvest(db, again, source, dest=tmp / "d", again=True))
        assert db.execute("SELECT tries FROM seen WHERE url LIKE '%d.png'").fetchone()[0] == attempt
    assert db.execute("SELECT x.meta FROM image_side x JOIN seen s"
                      " ON s.image_id = x.image_id"
                      " WHERE s.url LIKE '%a.png'").fetchone()[0]["title"] == "a.png"
    db.execute("UPDATE seen SET at = at - 2 * ? * interval '1 second'",
                   (scrape.RETRY_AFTER,))
    assert list(scrape.retry(db)) == [], "asked RETRY_TRIES times"


def test_a_dead_host_skip_still_spends_the_url_s_tries(tmp, monkeypatch):
    """`DeadHost` is not an answer, so without this the row is due again every
    day forever: 2,362 reddit:aseprite urls churned nightly and ./status.py
    read the source as FAILING (2026-09-19). The host is asked for real -
    DEAD_AFTER live connection failures are what mark it, per process - so the
    skip is that url's ask and spends a try like any other."""
    monkeypatch.setattr(scrape, "get",
                        lambda url, **kw: (_ for _ in ()).throw(scrape.DeadHost("gone")))
    db = scratch()
    items = [{"url": "https://dead.test/x.png"}]
    for attempt in range(1, scrape.RETRY_TRIES + 1):
        list(scrape.harvest(db, items, "t", dest=tmp / "d", again=attempt > 1))
        assert db.execute("SELECT tries FROM seen").fetchone()[0] == attempt
        db.execute("UPDATE seen SET at = at - 2 * ? * interval '1 second'",
                   (scrape.RETRY_AFTER,))
    assert list(scrape.retry(db)) == [], "a dead host stops being due"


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
        db = scratch()
        items = [{"url": "https://x.test/a.png", "title": "A", "page": "https://x.test/"},
                 {"url": "https://x.test/b.png", "title": "B"},
                 {"url": "https://x.test/page.html", "title": "not an image"}]

        got = list(scrape.harvest(db, items, "test", "CC0", dest=tmp / "d"))
        assert [g[0] for g in got] == ["https://x.test/a.png",
                                       "https://x.test/b.png"], got
        assert all(err is None for _, _, err in got), got
        rows = db.execute("SELECT i.source, i.license, s.meta FROM images i"
                          " JOIN image_side s ON s.image_id = i.id"
                          " ORDER BY i.id").fetchall()
        assert len(rows) == 2 and rows[0]["source"] == "test"
        assert rows[0]["license"] == "CC0"
        assert rows[0]["meta"]["title"] == "A"

        # second pass: every url is in `seen`, so nothing is fetched twice
        before = len(calls)
        assert list(scrape.harvest(db, items, "test", dest=tmp / "d")) == []
        assert len(calls) == before, "re-downloaded a url already seen"
        print("  harvest: metadata stored, non-images skipped, urls fetched once")

        db2 = scratch()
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
    from pad import scrape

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
        d = scratch()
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



def test_get_retry_and_status_rules(monkeypatch):
    """The rules `get` keeps around httpx: which statuses are retried, which are
    an answer, and which hosts stop being asked at all.

    A MockTransport rather than the network, so this stays in the offline suite.
    """
    import httpx

    seen = []

    def handler(request):
        seen.append(request.url.path)
        return httpx.Response(int(request.url.path.strip("/")), content=b"x")

    monkeypatch.setattr(scrape, "_client",
                        httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(scrape.time, "sleep", lambda *_: None)   # skip the backoff
    monkeypatch.setattr(scrape, "_fails", {})
    monkeypatch.setattr(scrape, "_oks", {})

    assert scrape.get("https://h.test/200", delay=0) == b"x"

    for code in (403, 404, 410):
        seen.clear()
        with pytest.raises(httpx.HTTPStatusError):
            scrape.get(f"https://h.test/{code}", delay=0, retries=3)
        assert len(seen) == 1, f"{code} is an answer, not a hiccup: must not retry"

    seen.clear()
    with pytest.raises(httpx.HTTPStatusError):
        scrape.get("https://h.test/503", delay=0, retries=3)
    assert len(seen) == 3, "5xx must exhaust its retries"

    # a host that has failed DEAD_AFTER times and never answered is skipped
    scrape._fails["h.test"] = scrape.DEAD_AFTER
    scrape._oks.pop("h.test", None)
    seen.clear()
    with pytest.raises(httpx.ConnectError):
        scrape.get("https://h.test/200", delay=0)
    assert seen == [], "dead host must not be contacted at all"
    print("  get: 403/404/410 final, 5xx retried, dead hosts skipped")


def test_new_source_parsers(monkeypatch):
    """Pixilart's API record, a Pixeljoint artwork page, a Spriters game page,
    and Arctic Shift's paging - offline, off fragments of the real responses."""
    d = {"status": "success", "art": [
        {"title": "ak-47", "image_url": "https://art.pixilart.com/2755ff093428936.png",
         "url": "/art/ak-47-2755ff093428936", "likes_count": 3, "user": {"username": "x"}},
        {"title": "no image"}]}
    got = list(scrape._pixilart_items(d))
    assert [g["url"] for g in got] == ["https://art.pixilart.com/2755ff093428936.png"]
    assert got[0]["author"] == "x" and got[0]["page"].endswith("/art/ak-47-2755ff093428936")
    # the search endpoint wraps each artwork in an activity
    act = {"activity": [{"art": d["art"][0], "url": "/art/ak"}]}
    assert len(list(scrape._pixilart_items(act))) == 1

    page = ("<title>NeoPop Robert Redford @ PixelJoint.com</title>"
            "<img id='mainimg' src=\"/files/icons/full/20260911_2.gif\" alt='x'>")
    it = scrape._pixeljoint_item(page, "p")
    assert it["url"] == "https://pixeljoint.com/files/icons/full/20260911_2.gif"
    assert it["title"] == "NeoPop Robert Redford"
    assert scrape._pixeljoint_item("<html>deleted</html>", "p") is None
    og = '<meta property="og:image" content="https://pixeljoint.com/files/icons/full/dame.gif" />'
    assert scrape._pixeljoint_item(og, "p")["url"] == "https://pixeljoint.com/files/icons/full/dame.gif"
    assert scrape._pixeljoint_item(og.replace("files/icons/full", "img"), "p") is None

    game = ('<img src="/media/asset_icons/47/50365.png?updated=1755472996" '
            'alt="Mario &amp; Luigi - Super Mario Bros." loading="lazy">')
    sheet, = scrape._spriters_assets(game, "nes", "supermariobros")
    assert sheet["url"] == "https://www.spriters-resource.com/media/assets/47/50365.png"
    assert sheet["title"] == "Mario & Luigi - Super Mario Bros."

    # a png guess that 404s is corrected off the asset page, to a gif or a zip
    def missing(url, **kw):
        if url.endswith(".png"):
            req = scrape.httpx.Request("GET", url)
            raise scrape.httpx.HTTPStatusError("404", request=req, response=scrape.httpx.Response(404, request=req))
        return archive({"sheets/a.png": png(), "readme.txt": b"x"}) if url.endswith(".zip") else png()
    monkeypatch.setattr(scrape, "get", missing)
    it = sheet | {"_ext": "png"}
    for real, members in (("gif", [""]), ("zip", ["sheets/a.png"])):
        monkeypatch.setattr(scrape, "get_text", lambda u: f'<a href="/media/assets/47/50365.{real}?updated=1">'
                                                          '<img src="/media/assets/47/9.gif">')
        got, parts, err = scrape._fetch(it)
        assert err is None and got["_ext"] == real and got["url"].endswith("." + real)
        assert [m for m, _, _ in parts] == members

    calls = []

    def fake_get(url, **kw):
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
        calls.append(q["after"])
        n = 100 if len(calls) == 1 else 1
        return json.dumps({"data": [{"id": str(i), "created_utc": 1600000000 + i, "subreddit": "pico8",
                                     "url": f"https://i.redd.it/{len(calls)}_{i}.png"}
                                    for i in range(n)]}).encode()
    monkeypatch.setattr(scrape, "get", fake_get)
    items = list(scrape.arctic(sub="pico8", after=None))
    assert len(items) == 101 and calls[0] == "2005-01-01", calls
    assert calls[1] == str(1600000000 + 99 - 1), "page 2 must start a second before page 1's last post"


def test_pixilart_walks_every_id_once_and_resumes_below(tmp, monkeypatch):
    """Page p is the 11 public ids below p; a rerun takes only what is new."""
    ids = list(range(3, 400, 3))

    def fake(url):
        p = int(url.rsplit("/", 1)[1])
        return {"art": [{"id": i, "image_url": f"https://art.pixilart.com/{i}.png"}
                        for i in sorted((i for i in ids if i < p), reverse=True)[:11]]}
    monkeypatch.setattr(scrape, "_cf_json", fake)
    db = scratch()
    got = [it["url"] for it in scrape.pixilart(db)]
    assert sorted(got) == sorted(f"https://art.pixilart.com/{i}.png" for i in ids) and len(got) == len(ids)

    ids += [400, 401, 405]        # posted since; the rerun takes them, then jumps below
    again = [it["url"] for it in scrape.pixilart(db)]
    assert again[:3] == [f"https://art.pixilart.com/{i}.png" for i in (405, 401, 400)]
    assert len(again) < 3 + 2 * 11, "a rerun must not re-walk the ids it already has"


def test_rate_limit_cools_the_host_and_a_crawl_target_waits_it_out(monkeypatch):
    """A 429 holds every worker off the host (via `_last`, which throttle reads)
    instead of sleeping one request; a host that has answered PATIENT_AFTER times
    is waited out rather than failed; a stranger's still gives up; a lone 403 is
    an answer and a run of them is a limit."""
    import httpx

    replies = []

    def handler(request):
        return httpx.Response(replies.pop(0) if replies else 200, content=b"x",
                              headers={"retry-after": "7"})

    monkeypatch.setattr(scrape, "_client", httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(scrape.time, "sleep", lambda *_: None)
    for name in ("_fails", "_oks", "_strikes", "_refused", "_last"):
        monkeypatch.setattr(scrape, name, {})
    monkeypatch.setattr(scrape, "BLOCK_PROXY", "")

    scrape._oks["t.test"] = scrape.PATIENT_AFTER
    replies[:] = [429] * 6                         # more than `retries`
    before = time.time()
    assert scrape.get("https://t.test/a", delay=0, retries=3) == b"x"
    assert scrape._last["t.test"] >= before + 7, "Retry-After must hold the host"
    assert scrape._strikes["t.test"] == 5, "six strikes, one walked back by the success"

    replies[:] = [429] * 6
    with pytest.raises(httpx.HTTPStatusError):
        scrape.get("https://s.test/a", delay=0, retries=3)

    replies[:] = [403]
    with pytest.raises(httpx.HTTPStatusError):
        scrape.get("https://t.test/gone", delay=0)
    assert scrape._strikes["t.test"] == 5, "a lone 403 is not a limit"
    replies[:] = [403] * (scrape.REFUSED_RUN - 2)
    for _ in replies[:]:
        with pytest.raises(httpx.HTTPStatusError):
            scrape.get("https://t.test/gone", delay=0)
    replies[:] = [403]
    assert scrape.get("https://t.test/b", delay=0) == b"x", "the fifth 403 in a row is waited out"


def test_an_s3_denial_is_gone_and_a_host_that_never_answers_is_skipped(monkeypatch, capsys):
    """The 2026-10-18 stall: deleted ArtStation/Pixilart objects answer S3's
    403 AccessDenied, which cooled a crawl target forever. That body is an
    answer about the url; a real refusal past PATIENT_MAX is FAILING, skipped,
    and probed once per PROBE_EVERY until the host answers again."""
    import httpx

    replies = []

    def handler(request):
        code, body = replies.pop(0) if replies else (200, b"x")
        return httpx.Response(code, content=body)

    monkeypatch.setattr(scrape, "_client", httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(scrape.time, "sleep", lambda *_: None)
    for name in ("_fails", "_oks", "_strikes", "_refused", "_last", "_refusing", "_failing"):
        monkeypatch.setattr(scrape, name, {})
    scrape._oks["t.test"] = scrape.PATIENT_AFTER

    s3 = b'<?xml version="1.0"?>\n<Error><Code>AccessDenied</Code><Message>Access Denied</Message>'
    replies[:] = [(403, s3)] * (scrape.REFUSED_RUN + 2)
    for _ in range(scrape.REFUSED_RUN + 2):
        with pytest.raises(scrape.Gone):
            scrape.get("https://t.test/deleted", delay=0)
    assert not scrape._strikes.get("t.test") and scrape._kind(scrape.Gone("u")) in scrape.PERMANENT

    # refusing since before PATIENT_MAX: the next limit gives up instead of waiting
    scrape._refused["t.test"] = scrape.REFUSED_RUN
    scrape._refusing["t.test"] = time.time() - scrape.PATIENT_MAX
    replies[:] = [(403, b"<html>blocked")] * 10
    with pytest.raises(httpx.HTTPStatusError):
        scrape.get("https://t.test/a", delay=0)
    assert "!! FAILING HOST t.test" in capsys.readouterr().out
    with pytest.raises(scrape.FailingHost):
        scrape.get("https://t.test/b", delay=0)

    # an hour on, one probe goes through; it answers and the host is back
    scrape._failing["t.test"] -= scrape.PROBE_EVERY
    replies[:] = []
    assert scrape.get("https://t.test/c", delay=0) == b"x"
    assert "t.test" not in scrape._failing and "answering again" in capsys.readouterr().out


def test_nothing_lands_under_the_disk_floor(tmp, monkeypatch, capsys):
    class Parked(Exception):
        pass

    def parked(s):
        raise Parked

    monkeypatch.setattr(scrape, "FLOOR_GB", float("inf"))
    monkeypatch.setattr(scrape.time, "sleep", parked)
    monkeypatch.setattr(scrape, "get", lambda url, **kw: pytest.fail("fetched under the floor"))
    with pytest.raises(Parked):
        list(scrape.harvest(scratch(), [{"url": "https://x.test/a.png"}], "test", dest=tmp / "d"))
    assert "under the" in capsys.readouterr().out and not list((tmp / "d").iterdir())
