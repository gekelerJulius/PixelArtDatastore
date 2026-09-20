# § 14dp. Entries 59 and 60: the medium gate retired on its cards, and what each scraper yields (2026-09-15)


**The gate (entry 59).** The 110 `v2:gate` cards, dealt uniform over what
`medium.GATE` held back at 03:02, were answered as 104 not pixel art, 0 pixel
art, 4 `unclear` and 2 not reached (40 3d render, 35 UI or text, 16
photograph, 10 vector, 3 screenshot). The exact 95% lower bound on the
not-pixel-art share is **0.965 against `suspects.BAR` 0.95**, so
`pad medium --retire-gate --apply` retired **16,439** under
`medium:v2:gate, 104/104 gate cards not pixel art`. It retired no more than
that, on purpose: by the time it ran, 20,258 were held back, and 4,088 had
arrived after the deal (2,030 gamedevscreens and 1,461 IndieDev from Arctic
Shift, 137 Spriters, 118 r/PixelArt). Another 60 had been re-scored. None of
those could have drawn a card, so `retire_gate` now takes only images
ingested and scored before the cohort was dealt
(`tests/test_medium_gate.py`). Those later arrivals stay a skip until a
later deal covers them.

**Yield (entry 60)**, the first read of `pad status`'s new scrapers section,
over the 24h to 20:30:

| source | landed/h | gate passes | gated/h | urls not landed |
|---|---|---|---|---|
| spriters | 3,939 | 100% | 3,922 | 12,583 |
| pixeljoint | 2,107 | 100% | 2,107 | 152 |
| reddit:IndieDev | 1,426 | 67% | 954 | 4,536 |
| reddit:PixelArt | 1,143 | 99% | 1,133 | 3,504 |
| reddit:gamedevscreens | 477 | 74% | 354 | 1,391 |
| pixilart | 384 | 100% | 384 | 7,119 |

Every source clears the 100-gated-images-an-hour bar. The Arctic subs crawled
in the last hours (aseprite 5,776/h, PixelArtTutorials, pico8, gbstudio) are
not scored by `medium` yet. Spriters' failures are its png-then-gif guesses:
each asset asks both, and one of the two 404s by design. There were no real
rate limits: every "429" and "403" grepped from the logs and the flaresolverr
container was part of an asset id or a page number.

Pixilart is the weak one, for two reasons:
* **The listing repeats.** 27,921 `popular` pages walked gave 7,067 distinct
  urls, a quarter of a page new, steady from page 10 to page 27,929. At
  29 pages a minute through flaresolverr that is the whole 384/h.
* **Its "not landed" count was a bookkeeping artefact.** Of 2,000 sampled
  `seen` rows, 1,836 had image_id NULL for a file that *is* an images row. A
  repeat within the workers' read-ahead downloaded the artwork twice, and the
  second INSERT OR REPLACE overwrote the id. `harvest` now skips a url
  already in flight, which also halves those CDN requests.

**What changed for robustness**, to be read in the same table from here on:
* A 429 or 503, or the fifth 403 in a row from one host, cools the *host*.
  Every worker waits Retry-After, or 30s doubling to 15 min; before, each
  request slept 3s/6s while the other workers kept going.
* A host that has answered 100 times waits a limit out instead of recording
  the url as failed. A stranger's host still gives up after `retries`.
* flaresolverr's 200 wraps the site's own status, so a rate limit there used
  to read as an empty Pixilart page, and ten of them ended the listing with
  exit 0, which run-all.sh does not restart. The status is now read off the
  solution.
* Pixeljoint marked a page walked on *any* error, so a timeout lost the
  artwork for good. Only a 404/410 is walked now.
* `pad scrape` logs failures by kind on every progress line
  (`failed {404: 12, ...}`), and `pad status` prints each log's last one.
* Timeouts: 15s per phase for images, 20s for pages, 120s for flaresolverr.
