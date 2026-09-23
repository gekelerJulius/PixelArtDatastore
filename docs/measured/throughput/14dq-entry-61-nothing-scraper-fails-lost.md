# § 14dq. Entry 61: nothing a scraper fails on is lost, zips land, Pixilart 3.0x (2026-09-15)


**Transient failures.** `seen` recorded a timeout like a 404, and `harvest`
never asks a url `seen` holds, so every non-answer was lost for good. `seen` now
carries `err` (a status code or the exception's class), `item` (the walk's own
record, title and all) and `tries`. `pad scrape retry`, its own daily job, asks
again what is not an answer (404, 410, `NoImage`), a day after the last ask, up
to `RETRY_TRIES` 3 asks. A dead-host skip makes no request and is not counted.
Rows from before the column were backfilled from every `!!` line in
`logs/pad-scrape*.log*`: 90,335 logged urls, 89,586 of them 404/410, **749**
not (344 dead-host skips, 152 DNS failures, 80 `No space left on device`,
55 403, 33 401, 13 500). Its first pass asked the 671 that were a day old;
the old reddit hosts it asked are still dead.

**Zips.** Spriters' misses were mostly archives (26 of 30 sampled). An archive
now lands member by member, `sha1(url)!member` on disk and `member` in the
meta. In the first 5 minutes of `spriters-recheck`, **188 archives landed
28,029 images, ~149 each**, 3 KB on average; 1,659 were rejected at ingest
(too small or blank). About 11.5k assets remain to recheck, so if that ratio
holds this is **up to ~1.5M images**, twice the live corpus. That is ~5 GB of
disk, 269 GB free. It is also a pipeline backlog: at `embed-image`'s 61.5 img/s
(§ 14v) it is ~7h of card before the gate, split and suspects see it. What is
not pixel art, a copy or a frame is left to those stages (owner, 2026-09-15).

**Pixilart.** Cloudflare refuses flaresolverr's `cf_clearance` from httpx, but
curl_cffi impersonating Chrome carries the same cookie: 5 of 5 API pages at
0.17s, against 0.85s through flaresolverr behind a 2.0s throttle. Images come
from Cloudflare's cache (`cf-cache-status: HIT`, a year's max-age), so the CDN
throttle went 0.3s -> 0.1s and the API is held to 1.0s a page, 8 workers.
Over a 4.0-minute window: **598 images/min at 55 pages/min**, against 197/min
over the 7 minutes before (1,384), which is **3.0x**, with 0 cool-downs and
11 failures of 2,401. At ~45% of ids public, the 33.5M ids are ~15M artworks,
~17 days of walk rather than ~52.
