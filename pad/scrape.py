"""Scrapers. CPU and network only — runs alongside the GPU pipeline.

Every source is a generator of dicts:
    {"url": image url, "title", "description", "alt", "license", "page"}
`harvest` does the downloading, de-duplication and ingest for all of them, so a
new source is just a generator that yields those dicts.

Sites that answer a plain request get one (with a browser's headers and a
per-host delay). Sites behind Cloudflare go through the flaresolverr container
that is already running on this machine. Set PAD_PROXY=http://host:port to send
everything through gluetun/mullvad when an IP gets rate limited.

See docs/sources.md for what each source covers and its licence situation.
"""
import contextlib
import datetime
import hashlib
import html.parser
import io
import itertools
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import httpx
from PIL import Image

from . import db, features, ingest
from .db import utcnow
from .util import tmap

UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/140.0.0.0 Safari/537.36")
HEADERS = {
    "User-Agent": UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,"
              "image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
FLARESOLVERR = os.environ.get("PAD_FLARESOLVERR", "http://127.0.0.1:8191/v1")
SEARX = os.environ.get("PAD_SEARX", "http://127.0.0.1:8081")
PROXY = os.environ.get("PAD_PROXY")
DATA = db.STORE / "data"
# Below this much free space no scraper asks for another url. The disk reached
# 0 bytes free twice (2026-10-11, 2026-10-12) with every scraper still
# landing, and a full disk stops Postgres, not just the scrapers. The number
# is the owner's (2026-10-13) and is a stop, not headroom: 154.1 GB landed in
# the 24h before it was set (152.8 of it reddit-authors), so 100 GB is 16
# hours gross and the daily purge is what keeps the disk off it (§ 14ig).
FLOOR_GB = float(os.environ.get("PAD_DISK_FLOOR_GB", 100))
DELAY = 1.5                    # seconds between requests to the same host
# dumb static CDNs, no anti-bot and no rate limit worth respecting at this size
FAST_HOSTS = {"i.redd.it": 0.15, "preview.redd.it": 0.15, "external-preview.redd.it": 0.15,
              "img.itch.zone": 0.3, "freepixel.art": 0.3,
              # Cloudflare's edge serves these from cache (cf-cache-status HIT,
              # a year's max-age), so 0.1s does not reach Pixilart's origin
              "art.pixilart.com": 0.1, "artr2.pixilart.com": 0.1,
              # the API is the origin: one listing page a second is what the
              # 0.1s image rate needs at 11 artworks a page, and no faster
              "www.pixilart.com": 1.0,
              # not CDNs: one page and one image per artwork, so at 1.5s the
              # 165k Pixeljoint ids are 138h and Spriters' sheets days more
              "pixeljoint.com": 0.7, "www.spriters-resource.com": 0.75}
_last = {}
_throttle_lock = threading.Lock()


_client = None
_client_lock = threading.Lock()


def client():
    """One pooled httpx client for every download.

    urllib built a fresh opener per request, so all 1.25M downloads paid a full
    TCP and TLS handshake each: measured against one CDN host, 237ms median per
    small file against 28ms once the connection is kept alive. Thread-safe, so
    harvest's workers share it.
    """
    global _client
    with _client_lock:
        if _client is None:
            _client = httpx.Client(proxy=PROXY, follow_redirects=True,
                                   # the pool has to be at least as wide as the
                                   # worker count or the workers queue on it
                                   limits=httpx.Limits(max_connections=64,
                                                       max_keepalive_connections=32))
    return _client


def throttle(host, delay=DELAY):
    """Per-host rate limit. Locked: parallel workers exist so that several
    hosts run at once, so per-host politeness still has to hold."""
    delay = FAST_HOSTS.get(host, delay)
    with _throttle_lock:
        wait = _last.get(host, 0) + delay - time.time()
        _last[host] = time.time() + max(wait, 0)
    if wait > 0:
        time.sleep(wait)


def room(wait=600):
    """Block while the store's disk is under FLOOR_GB, saying so each `wait`.

    A wait and not an exit: run-all.sh restarts a job that exits non-zero in
    60s and ends one that exits 0 for good, and a parked walk keeps its place
    in the listing, which a restart pages back to."""
    while (free := shutil.disk_usage(db.STORE).free / 2**30) < FLOOR_GB:
        print(f"  disk: {free:.0f} GB free, under the {FLOOR_GB:.0f} GB floor;"
              " not landing (`pad purge` frees it)", flush=True)
        time.sleep(wait)


IMAGE_ACCEPT = "image/avif,image/webp,image/apng,image/*,*/*;q=0.8"

# Hosts behind Cloudflare that honour a cf_clearance cookie from another
# client: flaresolverr solves the challenge once and httpx carries the cookie
# with flaresolverr's own User-Agent, which the clearance is bound to. One
# browser round trip per expiry instead of one per page and one per sheet -
# and flaresolverr cannot return an image's bytes at all.
CF_HOSTS = {"www.spriters-resource.com"}
_cf, _cf_lock = {}, threading.Lock()
BLOCK_PROXY = os.environ.get("PAD_BLOCK_PROXY", "http://127.0.0.1:8889")
_blocked, _bclient = set(), []


def _cf_session(host, renew=False):
    """(User-Agent, Cookie header) earned by flaresolverr for `host`."""
    with _cf_lock:
        if renew or host not in _cf:
            body = json.dumps({"cmd": "request.get", "url": f"https://{host}/",
                               "maxTimeout": 60000}).encode()
            req = urllib.request.Request(FLARESOLVERR, body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                s = json.loads(r.read())["solution"]
            _cf[host] = (s["userAgent"], "; ".join(f"{c['name']}={c['value']}" for c in s["cookies"]))
        return _cf[host]


def _blocked_client():
    with _client_lock:
        if not _bclient:
            _bclient.append(httpx.Client(proxy=BLOCK_PROXY, follow_redirects=True))
    return _bclient[0]

# A 2012 reddit post links to hosts that died a decade ago. Retrying each dead
# url three times with backoff costs ~20s and buys nothing, and the archive has
# thousands of them. Once a host has failed this often without ever answering,
# stop paying the retry and the throttle for it.
#
# A skip still counts as that url's ask (`tries + 1` below), and the first
# version of this did not: `DeadHost` is not in PERMANENT, so 2,362 dead
# reddit:aseprite urls came back due every single day and `./status.py` read
# the source as FAILING forever (2026-09-19). The host *was* asked - five real
# connection failures are what marked it dead, and _fails/_oks are per-process,
# so every run re-derives that from live requests. A host that comes back
# answers one of those five, clears itself through _answered(), and the urls
# that still have tries left are asked for real.
DEAD_AFTER = 5
_fails, _oks = {}, {}


class DeadHost(httpx.ConnectError):
    """Skipped without a request, so it does not count as a retry's ask."""

# A refusal is a limit on *us* - not on the url - when it is a 429/503, or the
# fifth 403 in a row from one host. It holds every worker off that host (a
# per-request sleep let the other workers keep hitting it), for Retry-After or
# 30s doubling to 15 minutes, and a success walks it back one step. A host that
# has already answered PATIENT_AFTER times is a crawl target, so a limit there
# is waited out indefinitely rather than recorded as a failed url or a walked
# page; a stranger's host still gives up after `retries`, because one that
# always refuses would otherwise hold a worker forever. The owner's bar
# (2026-09-15): slow is fine, a banned IP is not.
COOL_BASE, COOL_MAX = 30, 900
REFUSED_RUN = 5
PATIENT_AFTER = 100
_strikes, _refused = {}, {}

# "Indefinitely" had no end: reddit-authors sat 22h on deleted ArtStation
# images, re-asking each every 900s up to strike 181, and retry:pixilart reached
# strike 1,705 the same way (2026-10-18). Both CDNs are S3 behind Cloudflare,
# and S3 answers a missing object with a 403 AccessDenied - while the same hosts
# served 200s to every live url. So that body is an answer about the url
# (S3_GONE, permanent like a 404), and any host still refusing PATIENT_MAX after
# its first refusal is declared FAILING in the log, skipped, and re-probed by
# one request each PROBE_EVERY: a host that is really limiting us gets its hour
# and comes back on its own; one that never does is a line in `pad status`.
S3_GONE = b"<Code>AccessDenied</Code>"
PATIENT_MAX, PROBE_EVERY = 3600, 3600
_refusing, _failing = {}, {}


class FailingHost(httpx.ConnectError):
    """Skipped: the host has refused everything for PATIENT_MAX."""


class Gone(Exception):
    """An S3 AccessDenied: the object is gone, an answer like a 404."""


def _skip(host):
    if _fails.get(host, 0) >= DEAD_AFTER and not _oks.get(host):
        raise DeadHost(f"{host}: dead host, skipped")
    with _throttle_lock:
        t = _failing.get(host)
        if t is None:
            return
        if time.time() - t < PROBE_EVERY:
            raise FailingHost(f"{host}: failing host, skipped")
        _failing[host] = time.time()       # this request is the probe; the rest wait


def _answered(host):
    _oks[host] = _oks.get(host, 0) + 1
    _strikes[host] = max(_strikes.get(host, 0) - 1, 0)
    _refused[host] = 0
    _refusing.pop(host, None)
    if _failing.pop(host, None):
        print(f"!! host {host} answering again", flush=True)


def _limited(host, code, headers=None):
    """True if `code` reads as a rate limit on us; if so the host is cooled."""
    if code == 403:
        _refused[host] = _refused.get(host, 0) + 1
    if code not in (429, 503) and not (code == 403 and _refused[host] >= REFUSED_RUN):
        return False
    n = _strikes[host] = _strikes.get(host, 0) + 1
    ra = str((headers or {}).get("retry-after", ""))
    wait = min(int(ra) if ra.isdigit() else COOL_BASE * 2 ** (n - 1), COOL_MAX)
    with _throttle_lock:
        _last[host] = max(_last.get(host, 0), time.time() + wait)
        since = _refusing.setdefault(host, time.time())
        if time.time() - since >= PATIENT_MAX:
            _failing[host] = time.time()
    if host in _failing:
        print(f"!! FAILING HOST {host}: {code} on everything for"
              f" {(time.time() - since) / 3600:.1f}h (strike {n}); skipping its urls,"
              f" one probe every {PROBE_EVERY // 60} min", flush=True)
    else:
        print(f"  cooling {host}: {code}, {wait}s (strike {n})", flush=True)
    return True


def get(url, timeout=20, retries=3, delay=DELAY, referer=None, accept=None):
    """Raw bytes, polite, with a host-wide cool-down on a rate limit and
    exponential backoff on other failures."""
    host = urllib.parse.urlparse(url).netloc
    # a reddit permalink can contain non-ascii; http headers are latin-1 only
    headers = HEADERS | ({"Referer": urllib.parse.quote(referer, safe=":/?#[]@!$&'()*+,;=%")}
                         if referer else {})
    if accept:                # i.redd.it content-negotiates: ask for text/html
        headers["Accept"] = accept   # and it hands back the post page, not the png
    _skip(host)
    attempt = 0
    while True:
        throttle(host, delay)
        if host in CF_HOSTS:
            headers["User-Agent"], headers["Cookie"] = _cf_session(host)
        try:
            c = _blocked_client() if host in _blocked else client()
            r = c.get(url, headers=headers, timeout=timeout)
            if r.status_code == 403 and host in CF_HOSTS and attempt < retries - 1:
                _cf_session(host, renew=True)     # the clearance expired
                attempt += 1
                continue
            r.raise_for_status()
            _answered(host)
            return r.content
        except httpx.HTTPStatusError as e:
            code = e.response.status_code
            if code == 403 and S3_GONE in e.response.content[:512]:
                _answered(host)            # the host is fine; the object is not
                raise Gone(url) from e
            limited = _limited(host, code, e.response.headers)
            # an exhausted 429 is the one sign of a limited IP: the host moves
            # to the VPN for the rest of the run (owner, 2026-09-15). Not reddit,
            # which refuses Mullvad outright (docs/sources.md).
            if (code == 429 and attempt >= retries - 1 and BLOCK_PROXY
                    and not host.endswith(("reddit.com", "redd.it"))):
                _blocked.add(host)
            if not (limited and _oks.get(host, 0) >= PATIENT_AFTER and host not in _failing):
                # 403/404/410 is an answer, not a hiccup: retrying it only spends
                # the throttle again on a url the host will keep refusing
                if code in (403, 404, 410) or attempt >= retries - 1:
                    _fails[host] = _fails.get(host, 0) + 1
                    raise
                if not limited:
                    time.sleep(2 ** attempt * 3)   # backoff: 3s, 6s
        except Exception:
            if attempt >= retries - 1:
                _fails[host] = _fails.get(host, 0) + 1
                raise
            time.sleep(2 ** attempt * 3)
        attempt += 1


def get_text(url, cf=False, retries=3, **kw):
    """HTML for a page. cf=True goes through flaresolverr (Cloudflare), whose
    own 200 wraps the site's status - so a limit there is read off the
    solution and cools the site's host, not the local container."""
    if not cf:
        return get(url, retries=retries, **kw).decode("utf-8", "replace")
    host = urllib.parse.urlparse(url).netloc
    body = json.dumps({"cmd": "request.get", "url": url,
                       "maxTimeout": 60000}).encode()
    for attempt in itertools.count():
        _skip(host)
        throttle(host, 0)                  # waits out a cool-down, nothing else
        throttle("flaresolverr", 2.0)
        req = urllib.request.Request(FLARESOLVERR, body,
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:  # local container, no proxy
            s = json.loads(r.read())["solution"]
        code = s.get("status") or 200
        if code < 400:
            _answered(host)
            return s["response"]
        if not (_limited(host, code, s.get("headers")) and _oks.get(host, 0) >= PATIENT_AFTER
                and host not in _failing) \
                and attempt >= retries - 1:
            raise urllib.error.HTTPError(url, code, "via flaresolverr", None, None)


class _Imgs(html.parser.HTMLParser):
    """<img> tags, plus <a href> — enough for every listing page here."""

    def __init__(self):
        super().__init__()
        self.imgs, self.hrefs = [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "img":
            src = a.get("src") or a.get("data-src") or a.get("data-lazy_src")
            if src:
                self.imgs.append({"url": src, "alt": a.get("alt") or "",
                                  "title": a.get("title") or ""})
        elif tag == "a" and a.get("href"):
            self.hrefs.append(a["href"])


def parse(page_html, base=""):
    p = _Imgs()
    p.feed(page_html)
    for i in p.imgs:
        i["url"] = urllib.parse.urljoin(base, i["url"])
    return p.imgs, [urllib.parse.urljoin(base, h) for h in p.hrefs]


# --- storage ----------------------------------------------------------------

EXT = ingest.EXT_RE   # one extension list, defined in ingest
# Most Spriters misses were zips of sheets (26 of 30 sampled); five opened held
# 12 to 231 pngs in 0.1 to 12MB. An archive lands member by member, and what is
# not pixel art in one is the reject and variant stages' to sort (owner,
# 2026-09-15).
ARCHIVE = re.compile(r"\.(zip)\b", re.I)


def _ext(url):
    path = urllib.parse.urlparse(url).path
    m = EXT.search(path) or ARCHIVE.search(path)
    return m and m.group(1).lower()


class NoImage(Exception):
    """An archive with no image in it: an answer, like a 404."""


def _features(blob):
    """features.extract, or None for ingest.add to retry and record why."""
    try:
        with Image.open(io.BytesIO(blob)) as im:   # header only, no decode
            big = im.width * im.height > BIG_PIXELS
    except Exception:
        big = False   # extract() will fail on it too, and record why
    try:
        with _big_decode if big else contextlib.nullcontext():
            return features.extract(None, blob)
    except Exception:
        return None


def _fetch(it):
    """Download one item and extract its features: (item, [(member, blob,
    feats)], err), member "" for a plain image. Errors come back as values: a
    dead url in a 250k-url archive must not stop the crawl, and must not stop its
    worker either.

    The feature extraction rides along here, on the worker, because it is 108ms
    of decode and hashing per image and on harvest()'s single ingest thread it
    was the ceiling on the whole crawl - 9 images/s, whatever the worker count.
    PIL, numpy and hashlib all drop the GIL, so it parallelises like the
    downloads do. Failure is not fatal: feats=None makes ingest.add retry it and
    record the real reason.
    """
    def download(it):
        # a dead host must fail fast: the archive is full of them and the
        # default timeout is sized for slow-but-alive servers
        return get(it["url"], referer=it.get("page") or None,
                   accept=IMAGE_ACCEPT, timeout=15, retries=2)

    try:
        try:
            blob = download(it)
        except httpx.HTTPStatusError as e:
            # a guessed url an item can correct (`resolve`): asked only on a
            # 404, so the guesses that land cost no extra request. A link that
            # is neither an image nor an archive keeps the original miss.
            url = e.response.status_code == 404 and it.get("resolve") and it["resolve"](it)
            ext = url and _ext(url)
            if not ext or url == it["url"]:
                raise
            it = it | {"url": url, "_ext": ext}
            blob = download(it)
        if it["_ext"] != "zip":
            return it, [("", blob, _features(blob))], None
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            parts = [(name, b, _features(b)) for name, b in _zip_images(zf)]
        if not parts:
            raise NoImage(it["url"])
        return it, parts, None
    except Exception as e:
        return it, [], e


# One oversized decode at a time. extract() peaks near 40 bytes/px, sized for a
# pipeline worker process with its own RLIMIT - but these are threads in one
# scope: an r/IndieDev post of eleven 7016x9921 jpegs (69.6MP, just over
# MAX_PIXELS so `thumbnail` cannot draft them) put 8 of them in flight at
# ~2.8GB each and oom-killed the 8G arctic scrape in 25s, on every restart
# (2026-09-15). At 12MP the other workers' share stays under 4GB.
# ponytail: a lock, not a byte budget; if a burst of 12MP images alone trips a
# cap, weigh by pixels with a Condition.
BIG_PIXELS = 12_000_000
_big_decode = threading.Lock()


# Until 2026-09-15 `seen` recorded a timeout exactly like a 404, and a url once
# in `seen` is never asked again, so every transient failure was lost for good.
# An answer stays final; anything else is asked again after a day. 401 is an
# answer too: all 2,029 of them were wixmp (DeviantArt) urls whose signed
# ?token= had expired, and retrying a dead token only re-spends the throttle
# (2026-10-20). 403 stays retryable - it can be a limit on us (_limited).
PERMANENT = ("401", "404", "410", "NoImage", "Gone")
RETRY_AFTER, RETRY_TRIES = 86400, 3


def _kind(err):
    code = getattr(getattr(err, "response", None), "status_code", None)
    return str(code) if code else type(err).__name__


def retry(db):
    """(source, items) for the failed downloads that are due: not an answer,
    last asked a day or more ago, asked fewer than RETRY_TRIES times. A row
    from before `seen.item` existed is asked bare, without its title."""
    rows = db.execute(
        "SELECT source, url, item FROM seen WHERE image_id IS NULL AND err IS NOT NULL"
        " AND err <> ALL(?) AND coalesce(tries, 1) < ? AND at < ? AND source <> ALL(?)"
        " ORDER BY source",
        (list(PERMANENT), RETRY_TRIES, utcnow() - datetime.timedelta(seconds=RETRY_AFTER),
         [f"reddit:{s}" for s in DROPPED_SUBS])).fetchall()
    print(f"retry: {len(rows)} urls", flush=True)
    for source, group in itertools.groupby(rows, key=lambda r: r[0]):
        items = []
        for _, url, item in group:
            it = json.loads(item) if item else {"url": url}
            if it.get("resolve"):
                it["resolve"] = globals()[it["resolve"]]
            items.append(it)
        yield source, items


def harvest(db, items, source, license=None, limit=None, dest=None, workers=1, again=False):
    """Download, ingest and remember. Yields (url, image_id_or_None, error).

    workers > 1 overlaps the downloads and the feature extraction; every db
    write stays on this thread. Worth it when the url list spans many hosts (a
    reddit archive links to a decade of hosts that no longer resolve, and each
    dead one costs a timeout) — and, since the extraction moved onto the workers
    too, worth it even against one host, where throttle() used to be the limit.
    again=True also asks urls `seen` holds as failed, which is `retry`'s pass.
    """
    dest = Path(dest or DATA / source.replace(":", "_"))
    dest.mkdir(parents=True, exist_ok=True)

    # A url is only in `seen` once it lands, so a listing that repeats an
    # artwork within the workers' read-ahead fetched it twice, and the second
    # copy's INSERT OR REPLACE wrote image_id NULL over the first: 1,836 of
    # 2,000 Pixilart `seen` rows on 2026-09-15. The window only has to cover
    # what is in flight.
    recent = {}

    def fresh():
        for it in items:
            ext = _ext(it["url"])
            if not ext or it["url"] in recent:
                continue
            row = db.execute("SELECT image_id FROM seen WHERE md5(url) = md5(?)",
                             (it["url"],)).fetchone()
            # ends the transaction that SELECT opened: `items` can be minutes
            # between urls (a reddit dump, a dry author walk) and this sat
            # "idle in transaction" for 16 of them, which a CREATE INDEX
            # CONCURRENTLY waited out (revision 0016, 2026-10-09)
            db.commit()
            if row and not (again and row[0] is None):
                continue
            # here, before the url is handed to a worker: what is already in
            # flight still lands (workers x ahead files), nothing new starts
            room()
            recent[it["url"]] = None
            if len(recent) > 4096:
                del recent[next(iter(recent))]
            yield it | {"_ext": ext}

    n = 0
    for it, parts, err in tmap(_fetch, fresh(), workers, ahead=4) if workers > 1 \
            else map(_fetch, fresh()):
        url, id_ = it["url"], None
        stem = hashlib.sha1(url.encode()).hexdigest()
        meta = {k: v for k, v in it.items() if k not in ("url", "_ext", "resolve") and v}
        for member, blob, feats in parts:
            try:
                # a member keeps its archive's sha1 in front, so the url still
                # names every file it landed
                p = dest / (f"{stem}!{re.sub(r'[^\w.-]+', '_', member)[-120:]}" if member
                            else f"{stem}.{it['_ext']}")
                if not p.exists():   # a re-run must never clobber a live file
                    p.write_bytes(blob)
                m = meta | ({"member": member} if member else {})
                new = ingest.add(db, p, source, it.get("license") or license,
                                 meta=json.dumps(m) if m else None, feats=feats)
                id_ = id_ or new
                # new is None => this path is already an images row, so the file
                # is the one that row points at. Deleting it here is how a re-run
                # wiped data/lpc; never unlink a path the db references.
                db.commit()   # per member: a 231-png archive is not one transaction
            except Exception as e:
                # or the aborted transaction fails the `seen` write below and
                # takes the whole crawl down with it
                db.rollback()
                err = e
        item = err and json.dumps(meta | {"url": url, "license": it.get("license") or license,
                                          "resolve": getattr(it.get("resolve"), "__name__", None)})
        # coalesce: a repeat that fails must not unland a url that landed
        # ON CONFLICT (md5(url)), not (url): a url has no length bound and
        # btree's is 2704 bytes. One row of 3,572,787 is over it - a 4,613-char
        # reddit preview url - and it failed the load outright, so the unique
        # index is on the hash (pg.py). Every read here goes through the same
        # expression or it is a sequential scan of 3.6M rows on a 10k/min path.
        db.execute("INSERT INTO seen (url, source, image_id, at, err, item, tries)"
                   " VALUES (?, ?, ?, ?, ?, ?, 1) ON CONFLICT (md5(url)) DO UPDATE SET"
                   " image_id = coalesce(EXCLUDED.image_id, seen.image_id), at = EXCLUDED.at,"
                   " err = EXCLUDED.err, item = EXCLUDED.item, tries = coalesce(seen.tries, 1) + ?",
                   (url, source, id_, utcnow(), err and _kind(err), item, 1))
        db.commit()   # short transactions: the pipeline writes to this db too
        n += 1
        yield url, id_, err
        if limit and n >= limit:
            break
    db.commit()



# --- sources ----------------------------------------------------------------

# fallback query expansion for image search: once "pixel art" repeats itself,
# "<thing> pixel art" pulls a fresh slice of the same index
THINGS = """sword shield potion coin chest knight wizard dragon slime goblin
skeleton zombie ghost robot spaceship alien planet star tree bush flower grass
rock mountain cave castle tower house cottage shop tavern church bridge fence
door window stairs table chair bed barrel crate lantern torch campfire well
fountain statue tombstone book scroll map key gem crystal ore pickaxe axe bow
arrow staff wand armour helmet boots ring amulet cat dog horse cow pig chicken
sheep wolf bear fox rabbit deer bird owl fish shark crab octopus snake spider
bat butterfly bee frog turtle dinosaur car truck train boat ship plane bicycle
apple bread cheese cake pie coffee tea mushroom carrot pumpkin sushi burger
pizza egg fire water ice lightning explosion smoke cloud rain snow sun moon
heart skull crown flag banner sign arrow button cursor healthbar inventory
portal teleporter elevator conveyor pipe gear machine computer terminal
forest desert beach ocean swamp jungle tundra volcano dungeon ruins temple
village town city street market farm windmill lighthouse train-station""".split()


def searx(query="pixel art", pages=10):
    """The SearXNG container already running on this machine.

    It aggregates Google/Bing/DuckDuckGo images behind one JSON endpoint, so we
    get general web image search without touching any of them directly.
    """
    for page in range(1, pages + 1):
        q = urllib.parse.urlencode(
            {"q": query, "categories": "images", "format": "json", "pageno": page})
        try:
            data = json.loads(get(f"{SEARX}/search?{q}", delay=0.5))
        except Exception:
            return
        if not data.get("results"):
            return
        for r in data["results"]:
            if not r.get("img_src"):
                continue
            yield {"url": r["img_src"], "title": r.get("title", ""),
                   "description": r.get("content", ""), "page": r.get("url", ""),
                   "query": query, "engine": r.get("engine", "")}


def searx_things(pages=3, things=THINGS):
    """"<thing> pixel art" over a noun list, for when one query is exhausted."""
    for t in things:
        yield from searx(f"{t} pixel art", pages=pages)


def freepixel(base="https://freepixel.art"):
    """freepixel.art — CC0 asset packs, server-rendered, alt text = pack name."""
    _, hrefs = parse(get_text(f"{base}/browse"), base)
    cats = sorted({h for h in hrefs if "/browse/" in h})
    for cat in [f"{base}/browse"] + cats:
        imgs, _ = parse(get_text(cat), base)
        for i in imgs:
            if "/cdn/" not in i["url"]:
                continue
            yield i | {"page": cat, "license": "CC0",
                       "title": i["alt"], "category": cat.rsplit("/", 1)[-1]}


def itch(listing="https://itch.io/game-assets/free/tag-pixel-art", pages=10):
    """itch.io free pixel-art asset packs: listing -> project page -> images.

    The listing only has 110px thumbnails; the project page has the full-size
    screenshots plus a real title and description.
    """
    for page in range(1, pages + 1):
        try:
            doc = get_text(f"{listing}?page={page}", cf=True)
        except Exception:
            break
        _, hrefs = parse(doc, listing)
        projects = sorted({h.split("?")[0] for h in hrefs
                           if re.match(r"https://[a-z0-9-]+\.itch\.io/[a-z0-9-]+$", h)})
        if not projects:
            break
        for proj in projects:
            try:
                p = get_text(proj, cf=True)
            except Exception:
                continue
            desc = re.search(r'<meta name="description" content="([^"]*)"', p)
            title = re.search(r"<title>([^<]*)</title>", p)
            imgs, _ = parse(p, proj)
            for i in imgs:
                if "img.itch.zone" not in i["url"] or "/original/" not in i["url"]:
                    continue
                yield i | {"page": proj, "license": "free (see project page)",
                           "title": (title.group(1) if title else "").strip(),
                           "description": desc.group(1) if desc else ""}


class _Posts(html.parser.HTMLParser):
    """<shreddit-post> carries the whole post as attributes: the direct image
    url, title, author, score, flair and timestamp. No JSON API needed."""

    def __init__(self):
        super().__init__()
        self.posts, self.next = [], None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "shreddit-post":
            self.posts.append(a)
        elif tag == "faceplate-partial" and "community-more-posts" in (a.get("src") or ""):
            self.next = a["src"]


# Subreddits that turn out to be mostly not pixel art: r/godot is engine
# screenshots, 3D scenes and editor captures. Skipped by dump_subs(), and
# checked per record too, so an explicit --sub godot yields nothing either.
SKIP_SUBS = {"godot"}

REDDIT_SORTS = ("new", "top", "hot")


def _reddit_posts(doc, sub):
    p = _Posts()
    p.feed(doc)
    out = []
    for a in p.posts:
        href = a.get("content-href") or ""
        meta = {"title": a.get("post-title", ""), "author": a.get("author", ""),
                "score": a.get("score"), "created": a.get("created-timestamp", ""),
                "flair": a.get("post-title-meta") or "", "sub": sub,
                "post_id": a.get("id", ""), "post_type": a.get("post-type", ""),
                "page": "https://www.reddit.com" + (a.get("permalink") or ""),
                "license": "unknown (reddit user post)"}
        out.append((href, meta))
    return out, p.next


def reddit(sub="PixelArt", sorts=REDDIT_SORTS, proxy=None, headless=True,
           pause=1.2):
    """Every image post in a subreddit, via a real browser.

    Reddit serves logged-out traffic only to browsers now — the .json endpoints
    and old.reddit both answer 403 — so this drives Chromium through playwright.
    The initial page load hands us the same cursor the infinite scroll uses
    (`community-more-posts?after=<base64 t3_id>`), and from there we page with
    the context's own fetch: same cookies, same TLS fingerprint, no scrolling.

    proxy: e.g. "http://127.0.0.1:8889" for gluetun/mullvad. Off by default —
    Reddit 403s Mullvad exit IPs outright, see docs/sources.md.
    """
    from playwright.sync_api import sync_playwright

    if sub in SKIP_SUBS:
        return
    proxy = proxy or os.environ.get("PAD_REDDIT_PROXY")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=headless, proxy={"server": proxy} if proxy else None)
        ctx = browser.new_context(user_agent=UA, locale="en-US",
                                  viewport={"width": 1400, "height": 1200})
        page = ctx.new_page()
        try:
            for sort in sorts:
                url = f"https://www.reddit.com/r/{sub}/{sort}/"
                r = page.goto(url, wait_until="domcontentloaded", timeout=60000)
                if not r or r.status >= 400:
                    print(f"reddit: {url} -> {r.status if r else 'no response'}")
                    continue
                page.wait_for_timeout(2500)
                posts, nxt = _reddit_posts(page.content(), sub)
                while True:
                    for href, meta in posts:
                        yield from _reddit_images(ctx, href, meta)
                    if not nxt:
                        break        # reddit stopped handing out cursors
                    time.sleep(pause)
                    try:
                        resp = ctx.request.get("https://www.reddit.com" + nxt,
                                               timeout=45000)
                        posts, nxt = _reddit_posts(resp.text(), sub)
                    except Exception as e:
                        print(f"reddit: {sort} paging stopped: {e}")
                        break
                    if not posts:
                        break
        finally:
            browser.close()


# preview.redd.it only serves a url that still carries its signature (&s=...),
# so the query string is part of the match, not something to trim off
GALLERY = re.compile(
    r"https://(?:i|preview)\.redd\.it/[\w.-]+\.(?:png|jpe?g|gif|webp)(?:\?[^\"'\s\\<>]*)?")


def _reddit_images(ctx, href, meta):
    """One post can be a direct image, a reddit gallery, or an off-site link."""
    if EXT.search(urllib.parse.urlparse(href).path or ""):
        yield {"url": href} | meta
        return
    if meta["post_type"] == "gallery" or "/gallery/" in href:
        try:                       # the gallery page lists every image inline
            doc = ctx.request.get(meta["page"], timeout=45000).text()
        except Exception:
            return
        for u in dict.fromkeys(GALLERY.findall(doc)):
            yield {"url": html.unescape(u)} | meta


# --- Hugging Face datasets --------------------------------------------------
# These arrive as zips on disk rather than one url at a time, so they get their
# own path into ingest instead of going through `harvest`.

def _zip_images(zf, prefix="", depth=1):
    """(member name, bytes) for images, recursing one level into nested zips.

    OpenGameArt submissions are often a zip of a zip; the inner files still
    belong to the outer submission's metadata.
    """
    import io
    import zipfile
    for name in zf.namelist():
        low = name.lower()
        if "__macosx/" in low or Path(name).name.startswith("._"):
            continue      # macOS resource forks: named .png, not images
        if any(low.endswith(e) for e in ingest.EXTS):
            yield prefix + name, zf.read(name)
        elif low.endswith(".zip") and depth:
            try:
                with zipfile.ZipFile(io.BytesIO(zf.read(name))) as inner:
                    yield from _zip_images(inner, f"{prefix}{name}!", depth - 1)
            except Exception:
                continue


def _ingest_bytes(db, dest, name, blob, source, license, meta):
    p = dest / re.sub(r"[^\w.!-]+", "_", name)[-120:]
    if p.exists():       # already ingested on an earlier run; leave it alone
        return None
    room()
    p.write_bytes(blob)
    return ingest.add(db, p, source, license,
                      meta=json.dumps(meta) if meta else None)


def hf_oga(db, patterns=("2D_Art*",), limit=None, token=None):
    """nyuuzyou/OpenGameArt-Mixed-Licenses — OpenGameArt with full metadata.

    Zip members are flat original filenames, which is exactly the `files[].name`
    in the sidecar jsonl, so every image gets its submission's title,
    description, tags, author and licence.
    """
    import zipfile
    from huggingface_hub import hf_hub_download, list_repo_files

    repo = "nyuuzyou/OpenGameArt-Mixed-Licenses"
    kind = patterns[0].split("*")[0].rstrip("_")
    dest = DATA / "oga"
    dest.mkdir(parents=True, exist_ok=True)

    jsonl = hf_hub_download(repo, f"{kind}.jsonl.zst", repo_type="dataset", token=token)
    by_name = {}
    raw = subprocess.run(["unzstd", "-c", os.path.realpath(jsonl)],
                         capture_output=True, check=True).stdout
    for line in raw.decode("utf-8", "replace").splitlines():
        rec = json.loads(line)
        meta = {k: rec.get(k) for k in
                ("url", "title", "author", "tags", "collections", "description")}
        meta["license"] = ", ".join(rec.get("licenses") or []) or None
        for f in rec.get("files") or []:
            by_name[f["name"]] = meta

    files = [f for f in list_repo_files(repo, repo_type="dataset", token=token)
             if f.endswith(".zip") and f.startswith(kind)]
    n = 0
    for f in sorted(files):
        path = hf_hub_download(repo, f, repo_type="dataset", token=token)
        with zipfile.ZipFile(path) as zf:
            for name, blob in _zip_images(zf):
                outer = name.split("!")[0]
                meta = dict(by_name.get(outer) or {"file": outer})
                try:
                    id_ = _ingest_bytes(db, dest, name, blob, "hf:opengameart",
                                        meta.pop("license", None), meta)
                    err = None
                except Exception as e:
                    id_, err = None, e
                db.commit()
                n += 1
                yield name, id_, err
                if limit and n >= limit:
                    db.commit()
                    return
    db.commit()


def hf_lpc(db, limit=None, token=None):
    """carlosuperb/lpc-4view-pixel-art-diffusion — LPC sprites with captions."""
    import csv
    import zipfile
    from huggingface_hub import hf_hub_download

    repo = "carlosuperb/lpc-4view-pixel-art-diffusion"
    dest = DATA / "lpc"
    dest.mkdir(parents=True, exist_ok=True)
    caps = {}
    for f in ("captions/captions.csv", "captions/captions_optimized.csv"):
        try:
            path = hf_hub_download(repo, f, repo_type="dataset", token=token)
        except Exception:
            continue
        with open(os.path.realpath(path), newline="") as fh:
            for row in csv.DictReader(fh):
                key = next((row[k] for k in row if "file" in k.lower() or "image" in k.lower()), None)
                if key:
                    caps.setdefault(Path(key).name, {}).update(row)

    path = hf_hub_download(repo, "images/train.zip", repo_type="dataset", token=token)
    n = 0
    with zipfile.ZipFile(path) as zf:
        for name, blob in _zip_images(zf):
            meta = caps.get(Path(name).name, {"file": name}) | {"dataset": repo}
            try:
                id_, err = _ingest_bytes(db, dest, name, blob, "hf:lpc-4view",
                                         "OGA-BY 3.0 / CC-BY-SA 3.0 (LPC)", meta), None
            except Exception as e:
                id_, err = None, e
            db.commit()
            n += 1
            yield name, id_, err
            if limit and n >= limit:
                break
    db.commit()


# --- reddit archive dumps ---------------------------------------------------

DUMP_DIR = "/srv/downloads/reddit-dump/reddit/subreddits25"
# a signed preview.redd.it url from 2015 is long expired, but the media id in
# it is permanent: i.redd.it/<id>.<ext> still serves the original.
MIME_EXT = {"image/png": "png", "image/jpg": "jpg", "image/jpeg": "jpg",
            "image/gif": "gif", "image/webp": "webp", "image/avif": "avif"}


def _dump_images(post):
    """Every image url a submission record points at."""
    url = post.get("url") or post.get("url_overridden_by_dest") or ""
    try:                            # 20 years of user input: some urls are junk
        if EXT.search(urllib.parse.urlparse(url).path or ""):
            yield url
    except ValueError:
        pass
    for mid, m in (post.get("media_metadata") or {}).items():
        ext = MIME_EXT.get(m.get("m", ""))
        if ext:                     # gallery item: rebuild the unexpiring url
            yield f"https://i.redd.it/{mid}.{ext}"


def dump_subs(d=None):
    """Every subreddit with a submissions dump on disk.

    The caller runs one harvest per sub rather than concatenating them, so each
    keeps its own `source` and its own directory under data/ - which is what
    `pad search --where source=...` and the licence audit both go on.
    """
    return sorted(n for p in Path(d or DUMP_DIR).glob("*_submissions.zst")
                  if (n := p.name.split("_")[0]) not in SKIP_SUBS)


def reddit_dump(path=None, sub="PixelArt"):
    """Stream a pushshift/Academic-Torrents `<sub>_submissions.zst` dump.

    The listing scraper can only reach ~1000 posts per sort; this reaches every
    submission the sub ever had. Records are ndjson, one per line, and carry
    title, selftext, author, score and flair, so the metadata is richer than
    the html scrape. Link rot is real on the older years — dead urls just fail
    in harvest() and get recorded as such.
    """
    path = path or f"{DUMP_DIR}/{sub}_submissions.zst"
    # ponytail: shelling out to zstd keeps the dependency list where it is;
    # `pip install zstandard` only pays off if we ever need random access.
    proc = subprocess.Popen(["zstd", "-dcq", path], stdout=subprocess.PIPE)
    try:
        for line in proc.stdout:
            try:
                p = json.loads(line)
            except Exception:
                continue            # a truncated tail must not lose the file
            yield from _post_items(p, sub)
    finally:
        proc.stdout.close()
        proc.terminate()


def _post_items(p, sub=None):
    """One pushshift-shaped submission record as harvest items. The dump and
    Arctic Shift serve the same record, so both go through here."""
    if p.get("removed_by_category") or p.get("subreddit", sub) in SKIP_SUBS:
        return
    meta = {"title": p.get("title", ""), "author": p.get("author", ""),
            "score": p.get("score"), "created": p.get("created_utc"),
            "flair": p.get("link_flair_text") or "",
            "description": (p.get("selftext") or "")[:2000],
            "sub": p.get("subreddit", sub), "post_id": p.get("id", ""),
            "page": "https://www.reddit.com" + (p.get("permalink") or ""),
            "license": "unknown (reddit user post)"}
    for u in dict.fromkeys(_dump_images(p)):
        yield {"url": u} | meta


# --- walk bookkeeping -------------------------------------------------------
# A listing page, a game page or an author is recorded in `seen` under a key
# that is not an image url, so a restarted crawl skips what it already walked
# instead of re-fetching 165k Pixeljoint pages. harvest's `fresh()` only asks
# `seen` about image urls, so the keys never collide with a download.

def _walked(db, key):
    row = db and db.execute("SELECT at FROM seen WHERE md5(url) = md5(?)",
                            (key,)).fetchone()
    return row[0] if row else None


def _walk(db, key, source):
    if db:
        db.execute("INSERT INTO seen (url, source, image_id, at) VALUES (?, ?, NULL, ?)"
                   " ON CONFLICT (md5(url)) DO UPDATE SET source = EXCLUDED.source,"
                   " at = EXCLUDED.at", (key, source, utcnow()))
        db.commit()


# --- Arctic Shift: the pushshift archive, kept current ------------------------
# The torrent dump ends 2025-12-31; this API serves the same records up to the
# day and answers by subreddit *or* by author, which the dump cannot. No auth,
# 100 posts a request, `x-ratelimit-reset` when pushed.
ARCTIC = "https://arctic-shift.photon-reddit.com/api/posts/search"
# The dump's subs first (catch-up from 2026-01-01), then pixel-art subs never
# scraped. Order is crawl order. The game subs (Terraria, StardewValley,
# Undertale, Deltarune, PixelDungeon) and the game-dev subs (gamedevscreens,
# IndieDev, RPGMaker, Unity2D, gamemaker, gbstudio, pico8, Playdate) are gone:
# a pixel-art game's screenshot passes medium by definition, and 52-97% of what
# each gave was its game, retired as `game-screenshot:<sub>` (owner 2026-10-18,
# docs/measured/bookkeeping.md § 14jk).
ARCTIC_SUBS = ("PixelArt", "AnimatedPixelArt", "PixelArtNSFW", "PixelArtTutorials", "aseprite",
               "PixelArt_NSFW", "PixelArtWallpapers", "spriteart", "PixelDailies")
# and `retry` skips their failed urls, which kept landing Terraria at 67/h
# after the drop (2026-10-19)
DROPPED_SUBS = ("Terraria", "StardewValley", "Undertale", "Deltarune", "PixelDungeon",
                "gamedevscreens", "IndieDev", "RPGMaker", "Unity2D", "gamemaker", "gbstudio",
                "pico8", "Playdate")
NEGATIVE_SUBS = ("itookapicture", "DigitalArt", "blender")   # docs/sources.md


def newest(db, source):
    """Epoch of the newest post already stored for `source`, live or retired.
    CAST, because the live scraper stored ISO strings (they cast to the year
    and lose to any dump epoch, which is what the catch-up wants)."""
    return db.execute(
        "SELECT max((s.meta->>'created')::bigint) FROM image_side s"
        " JOIN images i ON i.id = s.image_id WHERE i.source = ?"
        " AND s.meta->>'created' ~ '^[0-9]+$'", (source,)).fetchone()[0] or 0


def arctic(db=None, sub=None, author=None, after=None):
    """Every submission of `sub` (or by `author`) after `after`, oldest first."""
    q = {"subreddit": sub} if sub else {"author": author}
    if after is None:
        after = newest(db, f"reddit:{sub}") - 86400 if db and sub else 0
    # 'after' must be a valid date: 0 is refused, so "from the beginning" is a date
    after = int(after) if after and after > 0 else None
    while True:
        url = ARCTIC + "?" + urllib.parse.urlencode(
            q | {"sort": "asc", "limit": 100, "after": after or "2005-01-01"})
        posts = json.loads(get(url, accept="application/json", retries=5)).get("data") or []
        for p in posts:
            yield from _post_items(p, sub)
        if len(posts) < 100:
            return
        # one second back: posts sharing the last second would otherwise be lost
        # past the page edge; `seen` absorbs the repeats
        last = int(posts[-1]["created_utc"]) - 1
        after = last if last > (after or 0) else (after or 0) + 1


def good_authors(db, min_live=5, keep=0.9):
    """Reddit authors whose posts a person or a rule kept: at least `min_live`
    live images and `keep` of what they posted still live. A relation reject
    (copy, unsplit parent) is not a verdict on the author, so it is not counted.
    Most prolific first."""
    q = ("SELECT s.meta->>'author' a, count(*) FROM images i"
         " JOIN image_side s ON s.image_id = i.id WHERE i.source LIKE 'reddit:%'"
         " AND i.source NOT IN (" + ",".join(f"'reddit:{x}'" for x in NEGATIVE_SUBS)
         + ") AND {} GROUP BY a")
    live = dict(db.execute(q.format("i.state = 'live'")))
    bad = dict(db.execute(q.format(
        "i.state <> 'live' AND i.reason NOT LIKE 'unsplit%'"
        " AND i.reason NOT LIKE 'duplicate%'")))
    return sorted((a for a, n in live.items() if a and a != "[deleted]" and n >= min_live
                   and n / (n + bad.get(a, 0)) >= keep), key=lambda a: -live[a])


def reddit_authors(db):
    """Every post, in any subreddit, by an author `good_authors` names.
    Re-walks an author from a day before their last walk, so a rerun is the
    new posts only."""
    for a in good_authors(db):
        key = f"arctic:author:{a}"
        at = _walked(db, key)
        yield from arctic(author=a, after=at.timestamp() - 86400 if at else None)
        _walk(db, key, "reddit-authors:walked")


# --- Pixilart: its own JSON API -----------------------------------------------
# The gallery html is rendered by script and carried 5 full-size urls a page,
# which is why the html scraper found 40 images. The site's app reads
# /api/w/gallery/<sort>/<page> (github.com/gekelerJulius/pixilart_api_backend):
# 11 artworks a page with title, user, likes and the full-size url; no parameter
# makes a page longer. Cloudflare fronts it and refuses flaresolverr's
# cf_clearance from httpx - on its TLS fingerprint, because curl_cffi
# impersonating Chrome carries the same cookie: 5 of 5 pages at 0.17s, where a
# flaresolverr page took 0.85s behind a 2.0s throttle (2026-09-15). That was
# 3.3 artworks/s with the CDN at 0.3s binding too; both at FAST_HOSTS' rates are
# ~3x. flaresolverr now only earns the cookie, once per expiry.
PIXILART_API = "https://www.pixilart.com/api/w/gallery/{}/{}"


_impersonated = []


def _cf_json(url, tries=3):
    from curl_cffi import requests as curl
    host = urllib.parse.urlparse(url).netloc
    if not _impersonated:   # one consumer: harvest reads its items on one thread
        _impersonated.append(curl.Session(impersonate="chrome"))
    renew = False
    for _ in range(tries):
        try:
            throttle(host)
            ua, cookie = _cf_session(host, renew=renew)
            r = _impersonated[0].get(url, timeout=20, headers={
                "User-Agent": ua, "Cookie": cookie, "Accept": "application/json"})
            if r.status_code == 200:
                _answered(host)
                return r.json()
            renew = r.status_code == 403         # the clearance expired
            _limited(host, r.status_code, r.headers)
        except Exception:
            time.sleep(5)
    return None


def _pixilart_items(d):
    for a in (d or {}).get("art") or (d or {}).get("activity") or []:
        a = a.get("art", a) if isinstance(a.get("art"), dict) else a
        u = a.get("full_image_url") or a.get("image_url")
        if u:
            yield {"url": u, "title": a.get("title") or "", "description": a.get("description") or "",
                   "author": (a.get("user") or {}).get("username", ""), "score": a.get("likes_count"),
                   "views": a.get("views"), "created": a.get("created_at"),
                   "page": "https://www.pixilart.com" + a["url"] if a.get("url") else "",
                   "license": "unknown (pixilart user upload)"}


PIXILART_TOP = 10 ** 9


def pixilart(db=None):
    """Every public artwork, newest first.

    The API ignores the sort in its path and answers page p with the 11 public
    artworks whose id is below p (2026-09-15: page 31000 -> ids 30997..30954,
    31001 -> 31000..30955). Walking p up by one advanced one artwork per 2.2s
    flaresolverr page: 31,290 pages reached id 31k of 33,476,758, still in 2015.
    Asking next for the lowest id just returned tiles the ids with no overlap
    and no gap. A run walks down until it meets the previous run's first page,
    then resumes below the previous run's lowest.
    """
    walked = sorted((int(u.rsplit("/", 1)[1]) for (u,) in db.execute(
        "SELECT url FROM seen WHERE source = 'pixilart:id-walked'")), reverse=True) if db else []
    last_top = next((p for p in walked if p != PIXILART_TOP), None)
    q = PIXILART_TOP
    # pages 1-2 answer with the app's html; the oldest artworks are ids 3-8
    while q > 2:
        if last_top is not None and q <= last_top:
            q, last_top = walked[-1], None   # the rest down to here is walked
            continue
        url = PIXILART_API.format("new", q)
        d = _cf_json(url)
        if not isinstance(d, dict) or not isinstance(d.get("art"), list):
            time.sleep(60)      # not an answer, and a skipped page is a gap: ask again
            continue
        yield from _pixilart_items(d)
        _walk(db, url, "pixilart:id-walked")
        if not d["art"]:
            return
        q = min(a["id"] for a in d["art"])


# --- Pixeljoint: every artwork page, newest first ---------------------------
# Plain http, no Cloudflare, ids to ~165k. The gallery listing stops at 84
# pages, so the id space is the complete index: one page per id, ~0.8s each.
PIXELJOINT = "https://pixeljoint.com"


def _pixeljoint_item(doc, page):
    # 12,899 of the first 51,984 pages carry no `mainimg` and were walked with
    # nothing; og:image names the artwork on all 20 of those sampled, and equals
    # `mainimg` on 10 of 10 pages that have both. /files/icons/ keeps a
    # site-wide share image from standing in for a missing artwork.
    m = re.search(r"id=['\"]mainimg['\"][^>]*src=['\"]([^'\"]+)", doc) or \
        re.search(r"property=['\"]og:image['\"] content=['\"]([^'\"]*/files/icons/[^'\"]+)", doc)
    if not m:
        return None
    t = re.search(r"<title>(.*?) @ PixelJoint", doc)
    return {"url": urllib.parse.urljoin(PIXELJOINT, m.group(1)), "page": page,
            "title": html.unescape(t.group(1)) if t else "",
            "license": "unknown (pixeljoint user upload)"} | _pixeljoint_author(doc)


def _pixeljoint_author(doc):
    # the profile id beside the name: a name can be changed, /p/<id>.htm cannot
    m = re.search(r"Pixel Artist: </strong></td><td><a href='/p/(\d+)\.htm'[^>]*>([^<]*)</a>", doc)
    return {"author": html.unescape(m.group(2)).strip(), "author_id": m.group(1)} if m else {}


def pixeljoint(db=None, top=None):
    if top is None:
        top = max(map(int, re.findall(r"pixelart/(\d+)\.htm",
                                      get_text(PIXELJOINT + "/pixels/new_icons.asp?q=1"))))
    for i in range(top, 0, -1):
        page = f"{PIXELJOINT}/pixelart/{i}.htm"
        if not _walked(db, page):
            yield from _pixeljoint_page(db, page, "pixeljoint:page")


def _pixeljoint_page(db, page, walked_as):
    try:
        it = _pixeljoint_item(get_text(page, delay=1.0), page)
    except httpx.HTTPStatusError as e:
        if e.response.status_code not in (404, 410):
            return              # not an answer: left unwalked, a restart asks again
        it = None               # a deleted artwork 404s; the walk goes on
    except Exception:
        return
    if it:
        yield it
    _walk(db, page, walked_as)


def pixeljoint_recheck(db):
    """The walked pages that landed nothing, asked once more. Until 2026-09-15
    the parser knew only `mainimg`, so a quarter of the walk was marked done
    with its artwork unread. `-walked` keeps a rechecked page out of status's
    not-landed count and out of a rerun."""
    got = {p for (p,) in db.execute(
        "SELECT s.meta->>'page' FROM image_side s JOIN images i"
        " ON i.id = s.image_id WHERE i.source = 'pixeljoint'")}
    pages = [u for (u,) in db.execute("SELECT url FROM seen WHERE source = 'pixeljoint:page'")
             if u not in got]
    print(f"pixeljoint-recheck: {len(pages)} pages", flush=True)
    for page in pages:
        yield from _pixeljoint_page(db, page, "pixeljoint:recheck-walked")


def pixeljoint_authors(db):
    """The artist of every pixeljoint row that has none: the walk stored page
    and title and never read the name (TODO entry 109). A page that answers
    without one, or is gone, gets '' so the row leaves this pass's pending set.
    Lands no image, so it yields nothing; a generator because `harvest` is what
    the scrape command drives."""
    pages = {}
    for id_, page in db.execute(
            "SELECT s.image_id, s.meta->>'page' FROM image_side s JOIN images i"
            " ON i.id = s.image_id WHERE i.source = 'pixeljoint'"
            " AND s.meta->>'author' IS NULL AND s.meta->>'page' IS NOT NULL"):
        pages.setdefault(page, []).append(id_)
    print(f"pixeljoint-authors: {len(pages)} pages", flush=True)
    for n, (page, ids) in enumerate(pages.items(), 1):
        try:
            got = _pixeljoint_author(get_text(page, delay=1.0))
        except httpx.HTTPStatusError as e:
            if e.response.status_code not in (404, 410):
                continue        # not an answer: a rerun asks again
            got = {}
        except Exception:
            continue
        db.execute("UPDATE image_side SET meta = meta || ?::jsonb WHERE image_id = ANY(?)",
                   (json.dumps(got or {"author": ""}), ids))
        db.commit()
        if n % 500 == 0:
            print(f"  pixeljoint-authors: {n} of {len(pages)} pages", flush=True)
    yield from ()


# --- The Spriters Resource: ripped game sheets ------------------------------
# Every page and every sheet is behind Cloudflare, but here the cf_clearance
# cookie flaresolverr earns is honoured from httpx (`CF_HOSTS`), so only the
# challenge goes through the browser. Sheets land whole; `split` cuts them.
SPRITERS = "https://www.spriters-resource.com"
# pixel-era platforms first, 3D-era last (owner, 2026-09-15); any platform the
# nav lists that is not named here follows these in the nav's own order
SPRITERS_FIRST = ("nes", "snes", "game_boy_gbc", "game_boy_advance", "sega_genesis", "master_system",
                  "game_gear", "arcade", "neo_geo_ngcd", "neo_geo_pocket", "turbografx_16", "pc_computer",
                  "ms_dos", "ds_dsi", "mobile", "browser_games", "custom_edited", "playstation", "saturn",
                  "sega_cd", "sega_32x", "virtual_boy", "wonderswan_wsc", "commodore_64", "amiga_amiga_cd32",
                  "msx", "msx2", "zx_spectrum", "amstrad_cpc", "atari_2600", "atari_7800", "lynx", "psp",
                  "3ds", "pokemon_mini", "sharp_x68000", "pc_fx", "pico", "thumby")
SPRITERS_NOT = {"browse", "comments", "contact", "random", "stats", "user_login", "user_staff"}
SPRITERS_LATE = ("gamecube", "nintendo_64", "wii", "wii_u", "nintendo_switch", "playstation_2",
                 "playstation_3", "playstation_4", "playstation_5", "playstation_vita", "xbox",
                 "xbox_360", "xbox_one", "dreamcast")
SPRITERS_ICON = re.compile(r'src="/media/asset_icons/(\d+)/(\d+)\.(\w+)[^"]*"\s+alt="([^"]*)"')


def _spriters_real(it):
    """The download link the asset page names, for a guess that 404'd."""
    stem = re.escape(urllib.parse.urlparse(it["url"]).path.rsplit(".", 1)[0])
    m = re.search(stem + r"\.\w+", get_text(it["page"]))
    return m and SPRITERS + m.group(0)


def _spriters_assets(doc, plat, game):
    for folder, aid, _, alt in SPRITERS_ICON.findall(doc):
        # The icon's extension says nothing about the sheet's: a gif icon
        # usually fronts a png (2,873 of 2,979), and 11,515 of the first 71,807
        # assets missed on png-then-icon guesses - of 30 sampled, 26 were zips
        # and 4 gifs behind png icons. So png is guessed, which lands ~84% for
        # one request, and a 404 reads the asset page once for the real link.
        yield {"url": f"{SPRITERS}/media/assets/{folder}/{aid}.png", "title": html.unescape(alt),
               "page": f"{SPRITERS}/{plat}/{game}/asset/{aid}/", "platform": plat,
               "license": "unknown (game rip)", "resolve": _spriters_real}


def spriters_recheck(db):
    """Every asset whose guesses all missed before `_spriters_real` existed,
    resolved off its asset page (which answers without the game in the path).
    What comes back depends on the asset's age: 30 random misses were 26 zips
    and 4 gifs a png icon hid, and 267 of the lowest 277 ids landed, nearly all
    gifs whose png guess alone was ever asked. The first pass walked the zips
    past before archives landed, so a page counts as rechecked only under
    `spriters:zip-walked`."""
    miss, hit = set(), set()
    for url, id_ in db.execute("SELECT url, image_id FROM seen WHERE source = 'spriters'"):
        m = re.search(r"/media/assets/\d+/(\d+)\.\w+$", url)
        if m:
            (hit if id_ else miss).add(m.group(1))
    todo = sorted(miss - hit, key=int)
    print(f"spriters-recheck: {len(todo)} assets", flush=True)
    for aid in todo:
        page = f"{SPRITERS}/asset/{aid}/"
        if db.execute("SELECT 1 FROM seen WHERE md5(url) = md5(?)"
                      " AND source = 'spriters:zip-walked'", (page,)).fetchone():
            continue
        try:
            doc = get_text(page)
        except Exception:
            continue            # not an answer: a rerun asks again
        m = re.search(rf"/media/assets/\d+/{aid}\.\w+", doc)
        t = re.search(r"<title>(.*?)(?: - The Spriters Resource)?</title>", doc, re.S)
        if m and _ext(m.group(0)):
            yield {"url": SPRITERS + m.group(0), "title": html.unescape(t.group(1).strip()) if t else "",
                   "page": page, "license": "unknown (game rip)"}
        _walk(db, page, "spriters:zip-walked")


def spriters(db=None):
    nav = list(dict.fromkeys(re.findall(r'href="/([a-z0-9_]+)/"', get_text(SPRITERS + "/nes/"))))
    plats = [p for p in SPRITERS_FIRST if p in nav] + \
            [p for p in nav if p not in SPRITERS_FIRST + SPRITERS_LATE and p not in SPRITERS_NOT] + \
            [p for p in SPRITERS_LATE if p in nav]
    for plat in plats:
        for letter in "0ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            try:
                doc = get_text(f"{SPRITERS}/{plat}/{letter}/")
            except Exception:
                continue
            for game in dict.fromkeys(re.findall(rf'href="/{plat}/([a-z0-9_]+)/"', doc)):
                page = f"{SPRITERS}/{plat}/{game}/"
                if len(game) == 1 or _walked(db, page):
                    continue
                try:
                    yield from _spriters_assets(get_text(page), plat, game)
                except Exception:
                    continue
                _walk(db, page, "spriters:page")
