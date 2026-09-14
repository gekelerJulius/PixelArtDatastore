# The shape of the thing

[pipeline.md](pipeline.md) says what each stage does and why it sits where it
does. This file says what depends on what — which is a different graph, and the
difference is the point: **the stage order is a cost ordering, not a dependency
ordering**, and three stages write columns that stages above them pend on. That
is why `pipeline._empty` is a TTL and not invalidation-by-dependency, and it is
the first thing to know before moving anything.

## 1. The data flow

Boxes are tables and columns; edges are "written by" / "read by". Dashed edges
are the ones that point *backwards* up the stage list.

```mermaid
flowchart TD
    subgraph src[" "]
      SCRAPE[scrape.py<br/>~10 sources] --> SEEN[(seen)]
      SCRAPE --> INGEST
      LOCAL[pad ingest DIR] --> INGEST
    end

    INGEST[ingest.add<br/>features.py] --> IMG[("images<br/>path, sha256, source, meta<br/>width/height, pixel_scale,<br/>n_colors, palette, phash, dhash")]
    INGEST -.rejected.-> REJ[(rejects)]

    IMG --> CLEAN[1 clean]
    CLEAN --> CP[["images.clean_path<br/>native_w/h, true_colors,<br/>true_palette, was_lossy"]]

    CP --> STATS[2 stats]  --> ST[(stats<br/>13 columns)]
    CP --> SIGN[2b sign]   --> SIG[["images.pix_sha, shape_sha<br/>variant_id -> groups"]]
    CP --> PIX[2c pixels<br/>dither + aa, one decode] --> ST
    CP --> EI[3 embed-image] --> EMBI[(emb_image<br/>vec0 1152)]

    EMBI --> SPLIT[4 split<br/>groups.sheetness]
    CP   --> SPLIT
    SPLIT --> SH[["images.sheet<br/>meta.sheet_of<br/>group_id -> groups"]]
    SPLIT ==new image rows==> IMG

    EMBI --> MED[6 medium] --> PRB[(image_probes<br/>medium:pixel, medium:kind)]
    MED --> ST
    CP --> F2[7 caption-florence2] --> CAP[(captions<br/>image_id, model, text)]
    CP --> WD[8 caption-wd-tagger] --> CAP

    EMBI --> ALIGN[9 align]
    CAP --> ALIGN
    AT[["images.artist_text"]] --> ALIGN
    ALIGN --> AL[(align<br/>image_id, source, cos)]

    CAP --> ET[10 embed-text] --> EMBT[(emb_text<br/>vec0 1024)]

    IMG --> FOCUS[11 artist-focus]
    CAP --> FOCUS
    FOCUS --> AT
    AT -.re-pends.-> ALIGN

    AL --> NB[12 neighbours]
    EMBI --> NB
    NB --> CAP
    CAP -.re-pends.-> ALIGN
    CAP -.re-pends.-> ET

    CAP --> ATTRS[13 attrs]
    AL --> ATTRS
    AT --> ATTRS
    SIG --> ATTRS
    ATTRS --> CAPM[["captions('merged')"]]
    ATTRS -.paused.-> FACETS[["images.style, medium,<br/>perspective, time_of_day,<br/>setting, mood, objects,<br/>characters, items, scenery"]]

    classDef cpu fill:#e8f0e8,stroke:#5a7
    classDef gpu fill:#f0e8e8,stroke:#a57
    class CLEAN,STATS,SIGN,PIX,SPLIT cpu
    class EI,MED,F2,WD,ALIGN,ET,FOCUS,NB,ATTRS gpu
```

**The backward edges are the whole scheduling problem:**

| Edge | Why it exists | What it costs |
|---|---|---|
| `split` → new `images` rows | a sheet's cells are first-class images | entry 38 cut 150,664 sprites and re-pended every stage from `clean` down |
| `artist-focus` (11) → `align` (9) | `artist` is a source `align` scores, written three stages later | `BATCH_FLOOR["align"] = 2048`, or align preempts every focus chunk and pays a 9 GB model swap each time |
| `neighbours` (12) → `align` (9), `embed-text` (10) | it writes a `captions` row | small: 1.7% of the corpus |
| ~~`caption-joycaption` (14) → `align`, `embed-text`, `attrs`~~ | was the worst of them — the *last* stage feeding three above it | **retired 2026-09-09**; it is why `EMPTY_TTL` is a clock, and the TTL stays for the three above |

The only true precondition written down as such is `CLEANED`
(`clean_path IS NOT NULL`), stated on every GPU stage because the two lanes run
concurrently. Everything else is enforced by ordering alone.

## 2. Module dependencies

```mermaid
flowchart LR
    db[db.py<br/>schema]
    util[util.py<br/>tmap]
    feat[features.py]
    fac[facets.py]

    ing[ingest.py] --> db & feat
    scr[scrape.py] --> ing & feat & util & db
    cl[clean.py] --> db & dup & feat & util & emb
    emb[embed.py] --> db & dup & ing & util & cap
    cap[caption.py] --> db & dup & ing & util
    var[variants.py] --> db & dup & util
    dup[dupes.py] -.lazy.-> ing
    grp[groups.py] --> db & dup & emb & feat & ing
    out[outliers.py] --> dup & feat & util
    px[pixels.py] --> dith[dither.py] & aaa[aa.py] & dup & feat & util
    med[medium.py] --> dup & np[notpix.py] & sus[suspects.py]
    np --> dup & emb
    al[align.py] --> dup & emb
    at[attrs.py] --> al & db & dup & util & var
    nb[neighbors.py] --> al & at & dup & emb & util
    ft[finetune.py] --> cap & db & emb & util
    ver[verify.py] --> al & bench & emb & nb
    bench[bench.py] --> at & cap & emb & ing

    pipe[pipeline.py] --> cl & emb & cap & al & at & nb & med & px & grp & out & var & db
    cli[cli.py] --> pipe & browse & bench & ver & ft & fac
    br[browse.py<br/>+ browse_util/_views/<br/>_review/_dash/_label] --> pipe & at & al & dup & fac & grp & ing & np & out & var & bench
    st[status.py] --> pipe & db

    style pipe fill:#ffe,stroke:#a90
    style br fill:#eef,stroke:#559
    style cli fill:#eef,stroke:#559
```

Three layers, and they are clean:

* **Leaves** — `db`, `util`, `features`, `facets` import nothing of ours, and
  neither does `dupes` at import time: every stage module imports it for
  `dupes.last()`, so its own imports stay inside the functions that need them.
* **Stage modules** — each owns one stage, exports its own `PENDING` /
  `UNSCORED` SQL so `pipeline.py` cannot drift from it, and imports only what
  it reads.
* **Drivers** — `pipeline`, `cli`, `browse`, `status`. `browse` is itself five
  modules in dependency order (`browse_util` -> `browse_views` ->
  `browse_review` -> `browse_dash` -> `browse_label`) behind a star re-export,
  split on 2026-09-14 out of one 3,353-line file; the yardstick was every view
  rendering byte-for-byte the same HTML against the live store.

There is no longer an edge the wrong way. There was one - `neighbors.py` →
`pipeline.py`, for `_free_vram()` - and it is gone since 2026-09-14: the
function drops the weights `embed.py` loads, so it lives there as
`embed.free_vram()` and both the scheduler and the one stage that needs it
mid-run call it from the leaf. `attrs.unload()` is the same concern reached the
other way round and is still the scheduler's (`pipeline._evict_llm`), which is
where it belongs - it asks *llama-swap* to drop a model this process never
loaded.

## 3. Where "what is true about this image" is stored

Four different shapes for one idea, and the schema does not know they are one
idea:

| Shape | Holds | Written by | Read by |
|---|---|---|---|
| Wide columns on `images` | `style`, `medium`, `perspective`, `time_of_day`, `setting`, `mood`, `objects`, `characters`, `items`, `scenery` | `attrs.run` — **currently paused** (`attrs.FIELDS_CAPTION`) | `image_facets` view → `image_tags` view → `browse`, search |
| Wide columns on `stats` | `dither`, `aa`, `notpix`, `noise`, `emb_iso`, `cap_iso` + 12 measurement axes | `outliers.run`, `pixels.run`, `medium.score` | `/outliers`, `/label` deck ordering |
| Tall `(image_id, attr, value)` | `attributes` — the human answer key<br/>`image_probes` — what an instrument claims | `/label`, `facets.probe` | `facets._fit`, scoring |
| Computed, stored nowhere | `facets.measured()` — size, colours, sheet_role, cutout, aspect | — | generator conditioning, `/label` draw |

`facets.py`'s docstring is the design that reconciles them (MEASURED /
SEEN / SAID, sorted by *instrument*), and § 12d is the measurement that
condemned the first row: `time_of_day` answered "not applicable" 98% of the
time, `setting` "no setting" 97%, `medium` "digital painting" 99.1%. The
columns, the two views built on them and `variants.SHARED` are all still shaped
around that first row. Its partial index is not: `idx_unfaceted` was dropped on
2026-09-14 because `style IS NULL` had become true of all but 3,209 rows, so the
index covered the whole table under the name of a pending set nothing reads.
`db.DROPPED` is the mechanism that removal needed - `CREATE IF NOT EXISTS` has
no inverse, so deleting a line from `SCHEMA` reaches new stores only.

`stats` has the problem `captions` and `align` were explicitly built to avoid.
Those two are tall — "the sources are data", so a new captioner needs no
migration. `stats` is wide, so a new axis is an `ALTER TABLE`, a hand-edited
pending predicate (`s.noise IS NOT NULL OR s.brightness IS NULL`, which names
the newest column by hand), and a corpus-wide refill.

## 4. Where "these two images are related" is stored

Six encodings of overlapping relations:

| Encoding | Relation | Exact? |
|---|---|---|
| `images.pix_sha` / `shape_sha` equality | copy / recolour | yes — an equivalence relation, so families are a `GROUP BY` |
| `groups(kind, size, rep)` + `images.variant_id` | copy, variant | yes, derived from the above |
| `groups(kind)` + `images.group_id` | sheet, animation | mixed: sheets from geometry, animations from a cosine band |
| `images.sheet` (NULL / 0 / −1 / n) | sheet role | geometry + `groups.sheetness` |
| `meta.$.sheet_of` (JSON, with an expression index) | cell → parent | the parent link, in a blob |
| `dupes(a, b, method, score, cos)` | near-duplicate | no — § 13: the cosine cannot tell a copy from a recolour from a frame, all at p50 0.98980 |
| `dupe_edges(path, keeper, relation, cos)` — **keyed by path** | suspected duplicate: every 2026-08-31 retirement, plus the live pairs at the veto | no — a suspicion every runner works last (`dupes.last`), until today's cosine or a person clears it |
| `pair_verdicts(a, b, kind)` — **keyed by path** | human verdict | the ground truth for the above |

`variants` is the newer and provably-correct half; `dupes` is the older
threshold-based half that § 13 retired as a classifier but that still holds
10.2M pair rows and three indexes, now read only to propose edges. `pair_verdicts` is keyed by path rather than id on
purpose (a verdict must survive a retirement and a `pad restore`) — which means
the corpus has two identifier conventions for the same object.

## 5. The invariants

These are the properties that make the whole thing restartable. Breaking any
one of them is how the incidents in `docs/measured/` happened.

1. **Pending is a query, never a queue.** Every stage's "what's left" is SQL
   over the columns that stage writes, exported from the module that writes
   them.
2. **A row that can never succeed must leave the pending set.** `clean_path =
   path` on an unreadable file, `""` for `artist_text`, `source='none'` in
   `align`, an all-NULL `stats` row, `""` for `shape_sha`. Every one of these
   is a "failed, and done" sentinel, and each was added after a stall.
3. **Nothing is deleted.** `ingest.retire` → `rejects`, reversible by
   `pad restore`. `retire-captions` for captions written from pixels that no
   longer exist.
4. **Transactions are per row or per small batch.** Four writers share one
   SQLite file (scraper, both lanes, browser).
5. **A facet is never copied onto a family member.** Inheritance is the
   `image_facets` view, so `images.style` keeps meaning "what attrs computed
   for *this* image" and a family split is a no-op.
6. **DDL is a separate step.** `connect()` refuses a stale store
   (`db.StaleSchema`) rather than migrating it, because `CREATE INDEX` over
   694k rows is minutes of exclusive lock and it killed two long passes. A
   *removal* needs `db.DROPPED`, since `CREATE IF NOT EXISTS` has no inverse
   and a line deleted from `SCHEMA` stays in every store that already has it.
7. **Nothing is retired on a threshold.** A suspected duplicate is an edge
   worked last, never a row removed; only a proved copy - equal bytes or equal
   pixels - is retired. A cosine cut retired 417,268 images and a third were
   wrong (§ 14by).

## 6. What each stage costs, corpus-wide

At 689,529 live images (2026-09-14 - the count halved when v31's reject tier
was retired, § 14dc, so an older figure in a rate below is the corpus that rate
was measured on, not today's), a full pass being rate times corpus; the rates
are in `docs/measured/`, and what actually pends is `./status.py`.

| Stage | Rate | One full pass | Necessary because |
|---|---|---|---|
| `clean` | ~50% of wall | continuous | everything downstream would measure the JPEG damage |
| `sign` | 1.0ms | ~22 min | one `attrs` call saved per recolour |
| `pixels` | 13.2ms, one decode for both | ~2.5 h | ships as the `dither` and `edges` SEEN answers |
| `embed-image` | 61.5 img/s | ~6.1 h | `notpix`, `dupes`, `split`, `align`, `neighbours`, outliers, every probe |
| `split` | — | — | a sheet is provenance, a cell is a training unit |
| `medium` | dot products on stored vectors, no tower | ~45 min | P(pixel art) at 0.948 held out, the `attrs.MEDIA` kind, and `stats.notpix` |
| `caption-florence2` | 145ms | ~54 h | the only describer most of the corpus has |
| `caption-wd-tagger` | 16ms | ~6.0 h | the opinion that can say nothing |
| `align` | 248 img/s | ~1.5 h | the only referee for confident invention |
| `embed-text` | 87 rows/s | ~4.3 h | text search, `stats.cap_iso` |
| `artist-focus` | 1 call / distinct text | ~1 day | writes the slot `attrs` trusts most |
| `neighbours` | 1.7% of rows | small | +0.078 subject accuracy where nothing else is grounded |
| `attrs` | 127 calls/min (§ 14ai) | once per family, on what pends | the reconciled description |

Retired, for having no consumer proportionate to their cost (the first two on
2026-09-09, `notpix` on 2026-09-14):

| Stage | Rate | One full pass | Why it went |
|---|---|---|---|
| `notpix` | ~250/s | ~45 min a pass | **retired 2026-09-14**: `medium._x`'s first 24 columns are its own prompt lists, so it recomputed a number the stage below it had, 1.2e-07 apart (§ 14de). `pad notpix` stays |
| `embed-naflex` | ~61 img/s | ~6.1 h a pass | nothing downstream read it; `/similar` repointed to `emb_image`. Its table went too on 2026-09-14 — 647,895 vectors, 5.5 GB, 14% of the file and of every backup; `pad embed --on naflex` rebuilds it |
| `caption-joycaption` | ~5s | ~78 days | never finished; now `pad caption joycaption --untitled-first` |

## 7. Propose, then verify — the half that survived

The caption stages were designed on one rule, which still holds: **a candidate
needs positive visual evidence to enter the result, and failure to disprove it
is not evidence.** The rest of that design was outside advice written before
anything was measured (the transcript is in git at `8911501`); what became of
it:

* **Several cheap opinions, each scored against the image.** florence2 and
  wd-tagger on everything, qwen3-vl on the slices entry 0 reached (§ 14t),
  joycaption on a sample, and the artist's words through `artist-focus`.
  `align` scores every source separately in SigLIP2 space, so "which of these
  describes the picture" is a rank, not a belief.
* **A gate, and an abstention behind it.** Below `align.GATE` (0.109) on every
  source, `neighbours` asks what the artists of the nearest images called
  theirs, and needs a `QUORUM` to write anything. An image with no
  determinable subject gets none.
* **The artist's text raises recall and never overrides the image**: it
  outranks the models in `attrs` only above `ARTIST_GATE` (§ 2f), and pasted
  into a single sighted call with nothing checking it, it is worth nothing
  (§ 14bv).

And what was measured and is dead:

| Proposed | What happened |
|---|---|
| Retry loops with exclusion lists; re-rolls | Buy nothing over the fixed order (§ 1, § 2) |
| One pass emitting the whole schema from the image | 11.2 img/min against 42-97 for a caption, no better on subject (§ 14t); one sighted call replacing four stages is -0.1233 subject (§ 14bv) |
| Localisation to confirm a candidate | Three instruments, one answer: SAM3's mask area AUC 0.557 (§ 14n, § 14p), LocateAnything-3B 0.5025 (§ 14cd) |
| One verifier precise enough to accept or reject a tag (98-99%) | No single instrument gets there; the cosine is 0.6170 on wd-tagger's own tags (§ 14p). An out-of-fold ensemble with the neighbour vote is **0.8038** (§ 14z) and is TODO entry 5; per-tag calibration needs `/label?q=tags` verdicts (§ 14ao) |
| Absence prompts, margins over competing labels | Survive only as `notpix`'s open-set prompt list, a ranking (§ 4e) |

## 8. Reading order for a change

* Changing a **stage's position** → this file § 1, then pipeline.md.
* Adding a **column** → db.py's `SCHEMA` *and* `ADDED_COLUMNS`, then
  `pad migrate` with the pipeline stopped, then `EXPLAIN QUERY PLAN` over every
  query the column introduces.
* Adding an **attribute** → `facets.ASKED`, and § 3 above for which of the four
  surfaces it belongs on.
* Adding a **captioner** → `captions` needs no migration; `attrs.DESCRIBERS`,
  `SMALL_FIRST`/`BIG_FIRST` and `align.UNSCORED` do.
