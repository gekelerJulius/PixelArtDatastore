## 109. Who made this image: author claims, merges, and an author space

* **Status quo** - "author" is the raw string a scraper wrote into
  `image_side.meta->>'author'`, and "same person" is string equality that each
  consumer spells for itself (`viscache.held_out`, `visreg_eval.authors`,
  `scrape.good_authors`, `probes/groupprop.py`, the dashboard, `?author=`).
  Census of live rows, 2026-10-02 (7,924,033): a name on **6,195,966 (78.2%)**
  - pixilart 5,779,379, reddit 406,821 of 410,785, OpenGameArt 9,766 of
  12,258 - and none on spriters (1,549,083), pixeljoint (145,717), freepixel
  (14,230), pxart (6,987), itch (4,477). The name is the *uploader*: reposts,
  dev accounts and collections are counted as the artist. The same person on
  two sites is two authors, and one reddit author is one author per subreddit
  wherever the key includes `source`. Nothing reads the image.
* **Improvement** - author becomes a claim with a source, resolved in one
  place. Owner's requirements, 2026-10-02:
  1. **Scrapers write what the site knows.** pixeljoint's page names the
     artist ("Pixel Artist:" with a stable `/p/<id>.htm`) and all 145,717 pages
     are re-read at the scraper's pace. itch's artist is the page's subdomain.
     spriters has no artist: its **game** is stored as its own kind (from the
     page path on 952,043 rows, from the title on the other 597,040), used for
     splits and sampling weights and never as an author-style label. The
     uploader string in `meta` is never rewritten.
  2. **One key**: source family + lowercased name; `[deleted]` and empty are
     no author. Resolved into `image_author`, which every consumer reads.
  3. **Uploader is not always the artist.**
     a. Titles: 13,880 of 410,785 reddit titles (3.4%) carry `by` as a word and
        8,737 a credit marker (`u/x`, `@x`, "credit", "artist", "source", "not
        mine"); 48,563 claim their own work ("OC", "I made"). A regex flags,
        `qwen3-vl` through `attrs.ask` reads the flagged ones only. A name is
        written only if precision's lower bound on 300 hand-checked titles is
        **>= 95%**; below that the pass writes "uploader is not the artist" and
        no name.
     b. Copies: one copy family under two author keys means at least one is
        not the artist; the earliest post keeps the claim, and an account whose
        images are often the later copy is a reposter. No model.
     c. A row known to be a repost leaves the ground truth even when the real
        name is unknown.
  4. **Label noise first**: a "same hand?" deck over same-author pairs, so the
     ceiling of every author yardstick is a number before anything trains on it.
  5. **An author space**: a linear head on the stored vectors, fit on the
     cleaned labels within a source (author correlates with subject and with
     site). It is the direction to exclude from content search or look at alone
     (entry 103's subspace, with cleaner labels), and a *confirming* score. It
     is not a global merger: SigLIP2 is 0.246 mAP@10 on held-out authors, a
     verifier at corpus scale is mostly false merges at that base rate, and an
     unknown row's artist is almost never one of our handles.
  6. **Merges**: automatic for the same handle across subreddits. The same
     handle on two sites merges automatically when the author space agrees, at
     a cut where the 95% upper bound of wrong merges on ~150 of the owner's
     cards is **<= 5%**. No edit distance between handles (`pixelcat1` and
     `pixelcat2` are two people; the 1% sample had no case collision inside a
     family) - edit distance only matches free text (title, OCR) to a known
     handle. Every merge is an alias row and reversible.
  7. **Signatures**: "is the uploader's name written in the image" as a
     confirmation on rows that have a name. Open reading over the unknown rows
     only if **>= 10%** of 300 hand-read unknown-author images carry a readable
     signature. Rate measured on a sample before either is booked.
  8. **Unknown rows** get an anonymous cluster in the author space, its own
     attr, never an author.
* **Yardstick** - the pixilart held-out set (`viscache.held_out`) stays frozen
  so 0.246 and entry 98's +.037 remain comparable; a second set on cleaned
  labels (reposts out, merged names, every source) is reported beside it.
  Coverage: live rows with a resolved author or game, from 78.2%. Per part:
  title precision (3a), share of same-author pairs the owner calls a different
  hand (4), wrong-merge upper bound (6), signature rate (7).
* **Storage** - raw uploader in `meta`. Claims in `image_facts`: attr `author`
  with source `title` / `ocr` / `human`, attr `uploader_is_artist` with source
  `title` / `copy` / `ocr`, attr `author_cluster`. `author_alias (a, b, origin,
  score)` holds merges as edges, like `dupe_edges`. `image_author (image_id,
  author, kind, source)` is the resolved answer, rebuilt by `pad authors`.
* **Code ready** - yes: `pad/author.py`, `pad authors`, `probes/author_hand.py`,
  `probes/author_space.py`, `probes/author_merge.py`, `/pairs?draw=hand`.
* **Time** - ~500 of the owner's cards; ~45h of polite page reads for
  pixeljoint in the scrape job. No card: the three card passes are measured out.

**2026-10-02.** Parts 1, 2, 3b, 3c and 5 are in. A person or a game on 97.4%
of live rows; 49,817 copy families under two names, 76,940 rows flagged
(docs/measured/bookkeeping.md § 14fz). The author head is +0.024 [+0.019,
+0.029] mAP@10 on pixilart and +0.057 [+0.050, +0.063] on reddit, does not
cross sites, and cleaning the labels moves the frozen yardstick by 0.0003
(docs/measured/embedder.md § 14ga). 777 same-handle cross-site pairs are
scored; no merge is written. `?author=`, the image page and the dashboard
read `image_author`. Not switched, on purpose: `scrape.good_authors` (it
needs reddit's own spelling of the handle for the API, and its `seen` keys
would all change), `viscache.held_out` and `visreg_eval.authors` (frozen).

**2026-10-02, later.** Parts 3a, 7 and 8 are measured and all three stop
short of a pass.
* 3a: 29,303 titles read. The credited name is the maker on 238 of 300
  hand-read, 0.793 [0.743, 0.838] against the 0.95 bar: no name is written.
  The fallback flag is true on 0.71-0.80 of the same sample; a "by me" guard
  took 392 rows back and 11,348 stand, 4,315 live (docs/measured/bookkeeping.md
  § 14gb). Whether the flag stays at that precision is the owner's call.
* 7: a readable signature on 12 of 300 unknown-author images, 6.8% at the
  outside against the 10% bar; the uploader's handle in 0 of 300 named ones,
  upper bound 1.2%. No reading pass (§ 14gc).
* 8: no cut makes a cluster - 97.8% precision keeps 0.7% of same-artist pairs
  together on pixeljoint artists (docs/measured/embedder.md § 14gd).
  `author_cluster` is not written.
* `reposts` no longer flags one handle on two sites (2,184 pixeljoint rows had
  been flagged against their own reddit posts) and replaces its own claims on
  a re-run: 51,455 families, 80,762 rows (35,787 live), 2,719 fewer than the
  accumulated flags. 7,688,089 of 7,858,149 live rows (97.8%) have a person
  or a game.

**2026-10-02, evening.** The owner's call: a shared exact copy, rescale or
recolour is a merge signal without the space. `reposts` writes one
`author_alias` edge (`handle+copy`) per handle on two sites inside one proved
`copy` or `variant` family: 424 edges, 14,691 live rows folded into 381
authors. Of § 14ga's 777 scored candidates 133 share a family, at p50 cosine
0.963 against 0.905 for the rest (docs/measured/bookkeeping.md § 14ge). The
same pass: 51,538 families, 80,938 rows flagged.

**Left:**
1. The owner's deck, `/pairs?draw=hand`: 350 label-noise cards (240 same
   author, 110 different, pixilart and reddit) and 150 merge cards. Then
   `probes/author_hand.py tally` and `probes/author_merge.py apply`, `pad
   authors`.
2. The owner's call: keep the title flag at 0.71-0.80 true (a flagged row is
   unknown, an unflagged repost is a wrong label), or drop it - one `DELETE
   FROM image_facts WHERE source = 'title'` and `pad authors`.
3. `pad authors` again when the pixeljoint backfill ends.

**2026-10-17 (§ 14je)** - a model labelled 30 answered `hand` cards blind: 20/22 [0.708, 0.989] where both decided, 7/7 of its "same" right. Too few for the merge bar; a blind round on the other ~113 answered cards says whether it may pre-label the 357 open ones.

**2026-10-17 (§ 14jf)** - the larger round is not worth running. Read one card at a time, which beats a contact sheet by +0.158 [+0.022, +0.294], my "same" was wrong on 2 of 17 independent cards (ub 0.36 against the 5% merge bar). The open cards stay the owner's.
