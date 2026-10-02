## 14fz. A resolved author or game on 97.4% of live rows; 76,940 uploads are proved reposts

`pad authors` (`pad/author.py`), entry 109, 2026-10-02. A census of
`image_author` after the pass, not a sample, so the counts carry no interval.

| family | live | person | game | distinct |
|---|---|---|---|---|
| pixilart | 5,779,453 | 5,748,613 | 0 | 770,126 |
| spriters | 1,549,083 | 0 | 1,549,083 | 10,166 |
| reddit | 359,778 | 353,588 | 0 | 80,139 |
| reddit-authors | 51,018 | 50,877 | 0 | 1,847 |
| pixeljoint | 145,717 | 1,290 | 0 | 721 |
| freepixel | 14,230 | 0 | 0 | 0 |
| hf (OpenGameArt) | 12,258 | 9,763 | 0 | 305 |
| pxart | 6,987 | 0 | 0 | 0 |
| itch | 4,477 | 4,440 | 0 | 343 |
| searx, knownworld | 1,062 | 0 | 0 | 0 |

**7,717,654 of 7,924,063 live rows (97.4%) have a person or a game**, against
a raw uploader string on 78.2% before: 6,168,571 a person (77.8%) and
1,549,083 a spriters game (19.5%), which is a split and sampling key and not
an author. pixeljoint is the open part: its backfill had read 4,000 of
164,004 pages when this was counted and fills at the scraper's pace (~45h).

The person share went *down* from the raw 78.2% because a repost is no longer
credited to its uploader. A copy family under two person keys means at most
one uploader drew it: **49,817 families, 76,940 rows flagged** (33,173 live),
the earliest post keeping the claim. Only 77 families (266 rows) lacked a date
on some member and were flagged whole. It is a pixilart finding - 73,911 of
the 76,940 - and concentrated: the most-flagged account has 405 later copies.

What this does not measure: whether the *earliest* post is the artist's (a
repost of something drawn off-site has no earlier copy here), and whether one
account is one hand. The second is the "same hand?" deck (`/pairs?draw=hand`,
`probes/author_hand.py tally`).
