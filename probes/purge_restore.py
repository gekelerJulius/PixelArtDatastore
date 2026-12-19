"""Entry 65: is `meta.url` the backup the review tier's purge assumes it is?

`pad purge --files review` unlinks the file behind the `manual_review` rows;
`ingest.restore` only re-reads the path, so a purged one fails
`features.extract` and lands back `rejected` as `unreadable:`. The entry's gate
is the share of a 200-row sample of that tier whose url still serves the same
`sha256`: under ~50% the url is not the backup it looks like, and the tier
should never be purged.

The first pass of this probe fetched `meta.url` and hashed the bytes: 0 of 200.
That is not the whole story, and the number is worthless without the two
things it turned out to be hiding:

* `meta.url` on this tier is the **post page** (`opengameart.org/content/<slug>`),
  not the file - 128 of the 128 url-bearing rows answered with HTML, and all
  145,451 urls in the tier are that shape. The spriters, pixilart and reddit
  rows carry `meta.page` and no url at all, so the probe asks for whichever the
  row has, follows `scrape.parse`'s img/href links that name an image, and
  hashes each. That is what a restore branch would have to do, so it is what
  the yardstick measures.
* 80% of the tier is a **sheet cell** (`sheets/<post>_<row>_<col>.png`) cut by
  the cutter that was deleted with the concept (b36f521); `purge.refetch`
  already records that a re-cut is not byte-identical. The other 20% is a
  harvested file named `<sha1(url)>.<ext>`, whose landing url `seen` can give
  back - `refetch`'s route. Both routes are measured here, separately.

Read-only SQL plus sequential fetches through `scrape.get` - one worker, so
`throttle()`'s per-host DELAY is what paces it, no burst. Nothing is written:
no row, no file, no temp table.

    .venv/bin/python probes/purge_restore.py
"""
import hashlib
import io
import os
import re
import sys
import time
import zipfile
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pad import db as padb, scrape, util

N, REPORT, PAGE_LINKS = 200, 20, 12
# the same draw every run: md5(id) is a stable pseudo-random order over the
# population, so a re-run measures the same 200 rows and the bound is comparable
SAMPLE = ("SELECT i.id, i.path, i.sha256, i.source, s.meta->>'url' url,"
          " s.meta->>'page' page FROM images i"
          " LEFT JOIN image_side s ON s.image_id = i.id"
          " WHERE i.state <> 'live' AND i.reason LIKE 'manual_review%'"
          " ORDER BY md5(i.id::text) LIMIT ?")
STEM = re.compile(r"^([0-9a-f]{40})[.!]")


def served(blob, want):
    """True if the bytes - or one member of an archive they are - hash to `want`.
    The archive arm is `purge.refetch`'s rule: a zip url names every file it
    landed, so a member is the row's bytes as much as the whole archive is."""
    if hashlib.sha256(blob).hexdigest() == want:
        return True
    if zipfile.is_zipfile(io.BytesIO(blob)):
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            return any(hashlib.sha256(b).hexdigest() == want
                       for _, b in scrape._zip_images(zf))
    return False


def is_html(blob):
    head = blob[:64].lstrip().lower()
    return head.startswith(b"<!") or head.startswith(b"<html")


def links(page, base):
    """The page's image/archive urls, as `scrape`'s own matcher names them."""
    imgs, hrefs = scrape.parse(page.decode("utf-8", "ignore"), base)
    out = [i["url"] for i in imgs if scrape._ext(i["url"])]
    out += [h for h in hrefs if scrape._ext(h)]
    return list(dict.fromkeys(out))[:PAGE_LINKS]


def kind(err):
    """The answer the host gave, as `scrape._kind` names it."""
    code = getattr(getattr(err, "response", None), "status_code", None)
    return str(code) if code else type(err).__name__


def fetch(url, page):
    try:
        # polite: `get` throttles per host (DELAY 1.5s, FAST_HOSTS lower), cools
        # a host on a 429/503, and gives up on a 403/404/410 at once rather than
        # spending the throttle on it three times.
        return scrape.get(url, referer=page or None, accept=scrape.IMAGE_ACCEPT,
                          timeout=15, retries=2), None
    except Exception as e:
        return None, e


def main():
    d = padb.connect()
    pop = d.execute("SELECT count(*) FROM images"
                    " WHERE state <> 'live' AND reason LIKE 'manual_review%'"
                    ).fetchone()[0]
    rows = d.execute(SAMPLE, (N,)).fetchall()
    cells = sum("/sheets/" in r["path"] for r in rows)
    print(f"{len(rows)} of {pop:,} manual_review rows sampled: {cells} sheet cells,"
          f" {len(rows) - cells} harvested files, {sum(bool(r['url'] or r['page']) for r in rows)}"
          f" with a url or a page, {sum(os.path.exists(r['path']) for r in rows)}"
          " with a file", flush=True)

    # `seen` gives the landing url of a harvested path back by its sha1 stem,
    # exactly as purge.refetch does; one scan of the sampled sources.
    src = list({r["source"] for r in rows})
    want = {}
    for r in rows:
        if (m := STEM.match(os.path.basename(r["path"]))):
            want.setdefault(m.group(1), []).append(r)
    landing = {}
    for (u,) in d.execute("SELECT url FROM seen WHERE image_id IS NOT NULL"
                          " AND source = ANY(?)", (src,)):
        if (h := hashlib.sha1(u.encode()).hexdigest()) in want:
            landing[h] = u
    print(f"  {len(want)} rows have a sha1 stem, {len(landing)} of them named by"
          " `seen`", flush=True)

    same = dead = diff = 0
    by_route = Counter()
    kinds = Counter()
    cell_same = harvest_same = 0
    t0 = time.time()
    for n, r in enumerate(rows, 1):
        # the row's own pointer. `meta.url` on the opengameart rows is the post
        # page, and the reddit/spriters/pixilart rows carry `meta.page` with no
        # url at all, so the probe asks for whichever the row has.
        urls = []
        # the cheap route first: a harvested path names the url that landed it
        # by its sha1 stem, so `seen` gives it back in one fetch. The row's own
        # pointer is the post page on this tier, which costs a page plus its
        # image links.
        if (m := STEM.match(os.path.basename(r["path"]))) and (u := landing.get(m.group(1))):
            urls.append((u, r["page"], "seen"))
        if start := (r["url"] or r["page"]):
            urls.append((start, r["page"], "row"))
        if not urls:
            kinds["nothing to fetch"] += 1
            continue
        ok, got_bytes = False, False
        for url, page, route in urls:
            blob, err = fetch(url, page)
            if blob is None:
                kinds[kind(err)] += 1
                continue
            got_bytes = True
            if served(blob, r["sha256"]):
                ok = True
                by_route[route] += 1
                break
            if is_html(blob):
                for u in links(blob, url):
                    b2, e2 = fetch(u, url)
                    if b2 is None:
                        kinds[kind(e2)] += 1
                        continue
                    if served(b2, r["sha256"]):
                        ok = True
                        by_route[f"{route}->img"] += 1
                        break
                if ok:
                    break
        if ok:
            same += 1
            if "/sheets/" in r["path"]:
                cell_same += 1
            else:
                harvest_same += 1
        elif got_bytes:
            diff += 1
        else:
            dead += 1
        if n % REPORT == 0:
            print(f"  {n}/{len(rows)} asked, {same} same sha, {dead} dead, {diff}"
                  f" answered-not-matching, {time.time() - t0:.0f}s", flush=True)

    def line(k, n, label):
        lo, hi = util.ci(k, n)
        print(f"  {k:3}/{n:3} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]  {label}")

    print("\nthe gate number:")
    line(same, len(rows), f"of the whole sample serve their own bytes"
         f" ({sum(bool(r['url'] or r['page']) for r in rows)} had a url or a page,"
         f" {kinds['nothing to fetch']} had neither)")
    print("split by what the row is:")
    line(cell_same, cells, "sheet cells (cut by the deleted cutter)")
    line(harvest_same, len(rows) - cells, "harvested files (named by sha1(url))")
    print("the rest of the sample:")
    line(dead, len(rows), "dead: 404/410/403, timeout, DNS, connection refused")
    line(diff, len(rows), "answered with bytes that are not the file")
    print("routes that worked:", dict(by_route))
    print("answers:", dict(kinds.most_common()))
    lo, hi = util.ci(same, len(rows))
    print(f"\ngate: {'WIRE' if same / len(rows) >= 0.5 else 'CLOSE'}"
          f" (share {same / len(rows):.3f}, lower bound {lo:.3f})")


if __name__ == "__main__":
    main()
