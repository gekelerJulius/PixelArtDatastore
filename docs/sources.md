# Scraping sources

    pad scrape <source> [--limit N] [--pages N] [--query "..."] [--sub PixelArt]

CPU and network only, so it runs alongside the GPU pipeline (`pad run`).
Everything lands in `data/<source>/`, is inserted with `source`, `license` and a
`meta` JSON blob (title / description / alt text / tags / page url), and is then
picked up by the normal pipeline: clean → embed → gate → caption.

`seen(url)` records every url that has been fetched, so re-running a source is
cheap and only picks up what is new. A download that failed with anything but
an answer (404, 410, an archive with no image) keeps its kind in `seen.err` and
the walk's item in `seen.item`, and `pad scrape retry` (its own job in
`run-all.sh`, daily) asks it again a day later, three asks at most. A zip lands
every image inside it, each with `member` in its meta. Byte-identical files are dropped at ingest;
near-duplicates are left for `pad dupes` to judge.

## Working now

| source | what | licence | how |
|---|---|---|---|
| `lpc` | HF `carlosuperb/lpc-4view-pixel-art-diffusion` — LPC 4-view character sprites, with captions | OGA-BY 3.0 / CC-BY-SA 3.0 | `huggingface_hub`, zip + captions.csv |
| `oga` | HF `nyuuzyou/OpenGameArt-Mixed-Licenses` — all of OpenGameArt's 2D art (~5 GB) with title, author, tags, description | per submission (CC0 / CC-BY / GPL / OGA-BY) | zips + `2D_Art.jsonl.zst` sidecar; recurses one level into nested zips |
| `freepixel` | freepixel.art/browse, every category page | CC0 | plain HTTP, server-rendered, alt text = pack name |
| `searx` | general web image search through the local SearXNG container (Google/Bing/DDG images behind one JSON endpoint) | unknown | `format=json`, paged |
| `searx-things` | `"<thing> pixel art"` over a ~150-noun list, for when one query repeats itself | unknown | same |
| `pixilart` | pixilart.com, every public artwork, newest first; page p of the API is the 11 ids below p | unknown, user uploads | its app's JSON API `/api/w/gallery/<sort>/<page>` with flaresolverr's cf_clearance carried by curl_cffi impersonating Chrome (httpx's TLS fingerprint is refused), 11 artworks a page, ids walked downward; images straight off the CDN |
| `pixeljoint` | pixeljoint.com, every artwork page by id, newest first (~165k) | unknown, user uploads | plain http, `id='mainimg'` on `/pixelart/<id>.htm`, else its `og:image` |
| `spriters` | The Spriters Resource, every platform (pixel-era first, 3D-era last), every sheet | game rips | Cloudflare, but the cf_clearance cookie flaresolverr earns is honoured from httpx (`scrape.CF_HOSTS`); the png is guessed and a 404 reads the asset page for the real link, a gif or a zip of sheets; sheets land whole and `split` records their grid (it never cuts) |
| `arctic` | Arctic Shift, the pushshift archive kept current: `--sub all` is the dump subs' catch-up plus new pixel subs (game and game-dev subs dropped 2026-10-18: mostly screenshots, docs/measured/bookkeeping.md § 14jk) | unknown, user posts | JSON API, no auth, 100 posts a request |
| `reddit-authors` | every post, in any sub, by an author with 5+ live images and 90%+ kept | unknown, user posts | Arctic Shift by author; medium and the reject stage gate what is not pixel art |
| `itch` | itch.io free pixel-art asset packs | free, terms vary per project | flaresolverr; listing → project page → full-size screenshots + title + description |
| `reddit` | r/PixelArt and friends, every image post incl. galleries | unknown, user posts | headless Chromium via playwright, see below |

`all-easy` runs `lpc, oga, freepixel, searx` — the ones with no anti-bot in the way.

Licensing is not a filter here: this is a private research corpus, and the
owner's instruction (2026-09-15) is to take every pixel art image there is.
What is *not* pixel art, not good enough, or a copy is the pipeline's job
(pipeline.md, `GATE`), not the scraper's. `run-all.sh` runs the four crawls
above as separate jobs, one per host.

## Anti-blocking

Ordered by how much they cost us, cheapest first:

1. **Be boring.** Browser headers, a `Referer` from the page the image was found
   on (kills most hotlink 403s), one request per host per 1.5 s, exponential
   backoff on failure, and `seen` so nothing is ever fetched twice.
2. **flaresolverr** (`ghcr.io/flaresolverr/flaresolverr`, already running on
   :8191) for Cloudflare — a real headless browser solves the challenge and
   returns the HTML. Used by `itch`, and to earn the cookie `pixilart` and
   `spriters` then carry themselves. Override with
   `PAD_FLARESOLVERR`.
3. **SearXNG** (already running on :8081) instead of hitting Google/Bing
   directly. Override with `PAD_SEARX`.
4. **A host that exhausts its 429 retries moves to gluetun on its own**
   (`PAD_BLOCK_PROXY`, default :8889) for the rest of the run - reddit's hosts
   excepted, for the reason below.
5. **VPN for everything, only if an IP actually gets limited.** `PAD_PROXY=http://<host>:8888`
   routes every outbound request through a proxy. The `arr-gluetun`
   (mullvad/wireguard) container on this machine can be that proxy, but its
   HTTP proxy is currently off — set `HTTPPROXY=on` and publish `8888` on it,
   which means recreating the container and briefly interrupting qbittorrent.
   Not done, because nothing is being rate limited yet.

## Reddit

    pad scrape reddit --sub PixelArt

Reddit now serves logged-out traffic to browsers only: `old.reddit.com`,
`*.json` and `api.reddit.com` all answer 403 or the app shell, flaresolverr
included. So this one drives headless Chromium (playwright).

The new frontend makes that easy — every post is a `<shreddit-post>` element
whose *attributes* are the whole record:

    permalink content-href post-title author score created-timestamp post-type id

Load `/r/<sub>/<sort>/` once, take the cursor its infinite scroll uses
(`/svc/shreddit/community-more-posts/new/?after=<base64 t3_id>`), then page with
the browser context's own fetch — same cookies, same TLS fingerprint, no
scrolling and no rendering per page. Gallery posts are opened once to pull out
the individual `i.redd.it` urls.

Two things that cost an evening, both now handled:

- `i.redd.it` **content-negotiates**. Ask with a normal `Accept: text/html,…`
  and it returns the post page with a `.png` filename. Image downloads send an
  image-first `Accept`.
- Header values are latin-1, and reddit permalinks are not ascii, so the
  `Referer` is percent-encoded.

**The VPN makes this worse, not better.** Reddit 403s Mullvad exit IPs outright
(`old.reddit` returns a bare "Blocked" page), while the home IP with a real
browser is fine. So reddit runs direct by default. `--proxy` /
`PAD_REDDIT_PROXY` still routes it through gluetun if the home IP ever gets
limited — and the tunnel is verified working:

    $ curl -s https://ipinfo.io/ip                          # 92.209.235.25
    $ curl -s -x http://127.0.0.1:8889 https://ipinfo.io/ip # 193.32.127.181 (Mullvad, Zurich)

### The archive route (`reddit-dump`)

The listing scraper tops out at ~1000 posts per sort. The complete history comes
from the Academic Torrents per-subreddit pushshift dumps instead:

| | |
|---|---|
| torrent | `Subreddit comments/submissions 2005-06 to 2025-12` |
| infohash | `3e3f64dee22dc304cdd2546254ca1f8e8ae542b4` |
| size | 3.97 TB / 79,955 files — **select only the files you want** |
| we take | `PixelArt`, `AnimatedPixelArt`, `gamedevscreens`, `IndieDev`, `godot` (submissions + comments), 1.08 GB |
| lands in | `/srv/downloads/reddit-dump/reddit/subreddits25/` |

Downloaded through the existing gluetun/qBittorrent container, so it comes over
Mullvad. Add the magnet paused, wait for metadata, set every file to priority 0
and only then re-enable the handful you want — otherwise the client starts on
4 TB. Doing that through the qBittorrent API is a ten-line script; the one used here
lived in `scratchpad/` and was not kept.

Then: `PAD_PROXY=http://127.0.0.1:8889 pad scrape reddit-dump --sub PixelArt --workers 16`

`r/PixelArt` alone is **293,398 image urls across 245,988 posts** (2012-2025),
against 759 posts from the live scraper.

The dumps are exhausted - every pass after the first logged 0 new - and end on
2025-12-31. `arctic` serves the same records to the day and by author, so it
replaced this route in `run-all.sh`; `scrape._post_items` is shared, so a post
reads the same from either.

Two things the dump forces:

* **Gallery urls are rebuilt, not reused.** A stored `preview.redd.it` url is
  signed and expired; the media id inside it is permanent, so we reassemble
  `i.redd.it/<id>.<ext>` from `media_metadata`.
* **Link rot is the bottleneck, not bandwidth.** The 2012-2016 posts link to
  imageshack, gfycat, tumblr's old S3 and a thousand hosts that no longer
  resolve, and each dead one costs a connect timeout. Hence `--workers`
  (parallel across hosts, per-host throttle still serialised) and the dead-host
  short-circuit in `get()`. 95% of the urls are `i.redd.it` and do resolve.

### Coverage limit

Listing cursors run out well before "every post ever" — reddit stops handing
out `after` tokens after a few thousand. `new`, `hot` and `top` are walked to
exhaustion, which is every recent post plus the all-time popular ones. The
complete history is `reddit-dump` above.

## Deliberate negatives

Three subreddits are scraped as *not* pixel art, one per class that
contaminates the corpus: `reddit:itookapicture` (photograph),
`reddit:DigitalArt` (smooth digital painting), `reddit:blender` (3D render),
~120 each. They are a yardstick for `notpix`, not training data and not corpus
— `tests/test_notpix.py` scores the prompt lists against them, and
docs/measured/embedder.md § 4e is what they measure. They stay in `images` under their
own source names rather than in a scratch directory so the check is
re-runnable; `reddit:gamedevscreens` serves the same purpose by accident.

Top them up the same way they were made:

```bash
pad scrape reddit --sub itookapicture --limit 120
```

## Not built yet

- **Lexica** — `https://lexica.art/api/v1/search?q=` is one function away, but it
  is Stable Diffusion output, not human pixel art. Worth it only as a style
  contrast set.
- **Pinterest / Google Images / ArtStation direct** — `searx` already reaches
  their indexed images without touching their anti-bot. Direct crawling would
  need logged-in sessions.
