# The shape of the thing

[pipeline.md](pipeline.md) says what each stage does and why it sits where it
does; [dataset.md](dataset.md) lists every table. This file says what depends
on what — which is a different graph, and the difference is the point: **the
stage order is a cost ordering, not a dependency ordering**, and a stage
can re-pend one above it (`artist-focus` does; three did until 2026-10-16). That is why `pipeline._empty` is a TTL and
not
invalidation-by-dependency, and it is the first thing to know before moving
anything.

## 1. The data flow

Boxes are stages, cylinders are tables, `[[ ]]` are columns of `images`. Dashed
edges point *backwards* up the stage list.

```mermaid
flowchart TD
    SCRAPE[scrape.py] --> SEEN[(seen)]
    SCRAPE --> INGEST[ingest.add<br/>features.extract]
    LOCAL[pad ingest DIR] --> INGEST
    INGEST --> IMG[("images + image_side<br/>path, sha256, source, meta,<br/>size, n_colors, phash, n_frames")]

    IMG --> CLEAN[1 clean] --> CP[["clean_path, native_w/h,<br/>true_colors, was_lossy"]]
    CP --> SIGN[2b sign] --> SIG[["pix_sha, shape_sha"]]
    SIGN --> FAM[(groups + membership)]
    CP --> MEAS[2 measure] --> ST[(image_stats)]
    CP --> EI[3 embed-image] --> EMBI[(emb_image<br/>halfvec 1152, HNSW)]

    EMBI --> SPLIT[4 split] --> SH[["sheet, meta.grid"]]
    EMBI --> ARR[4b arrival] --> EDGE[(dupe_edges)]
    SIG --> ARR
    EMBI --> MED[6 medium] --> PIX[["pix_conf"]]
    MED --> FACTS[(image_facts)]
    MED --> ST
    EMBI --> REJ[6b reject] --> RP[["reject_p,<br/>state = rejected"]]
    ST --> REJ

    PIX --> GATE{{GATE}}
    TIER --> GATE
    EDGE --> GATE
    EMBI --> SCENE[6s scene] --> SP[["scene_p"]]
    EMBI --> NT[6n noun-tags] --> TAGS[(image_tags)]
    GATE --> QW[6c caption-qwen3-vl] --> CAP[(captions)]
    SP --> QW

    EMBI --> ALIGN[9 align]
    CAP --> ALIGN --> AL[(align)]
    CAP -.-> ET[10 embed-text<br/>on demand, retired] -.-> EMBT[(emb_text<br/>halfvec 1024)]
    GATE --> FOCUS[11 artist-focus] --> AT[["image_side.artist_text"]]

    FOCUS -.clears aligned_at.-> ALIGN

    PEOPLE[/label/] --> ANS[(answers, verdicts,<br/>pair_verdicts, image_facts)]
    ANS -.human_medium,<br/>frame / different.-> GATE
```

**The backward edges are the whole scheduling problem:**

| Edge | Why it exists | What it costs |
|---|---|---|
| `artist-focus` (11) → `align` (9) | it writes a source `align` scores, and clears `aligned_at` to say so (`neighbours` and `attrs` did too until 2026-10-16) | `BATCH_FLOOR["align"] = 2048`, or align preempts every focus chunk and pays a 9 GB model swap each time |
| a medium **round**, or a person's answer → `GATE` | a medium round rewrites every `pix_conf` | nothing to schedule: the gate is SQL over those scalars, so the image simply pends on the captioners |
| ~~`split` → new `images` rows~~ | a sheet's cells were images | **gone with the cut** (entry 74): a detection is one UPDATE |
| ~~`caption-joycaption` (14) → `align`, `embed-text`, `attrs`~~ | the *last* stage feeding three above it | **retired 2026-09-09**; it is why `EMPTY_TTL` is a clock |

The preconditions are written into each predicate in `pg.PENDING`
(`clean_path IS NOT NULL`, `embedded_at IS NOT NULL`, ...), not left to
ordering: the lanes run concurrently, and that is what stops an image being
embedded from the JPEG-damaged original.

## 2. Module layers

Top-level imports only; anything heavier (torch, another stage) is imported
inside the function that needs it. README.md's table says what each module is
for.

* **Leaves** — `pg` (schema, predicates), `util`, `features` import nothing of
  ours; `db` imports `pg` lazily. `dupes` (`db`, `util`) is imported by every
  stage module for `dupes.last()`, so its own heavier imports stay lazy.
* **Stage modules** — one per stage (`clean`, `variants`, `pixels`, `embed`,
  `groups`, `medium`, `reject`, `caption`, `align`, `attrs`,
  `neighbors`), each reading its predicate from `pg.PENDING` so the scheduler
  cannot drift from the runner. `ingest` is the only writer of `state`.
* **Scorers** — `outliers`, `dither`, `aa`, `snow`, `bg`, `notpix`, `facets`,
  `pref`: functions a stage or a deck calls, no stage of their own.
* **Drivers** — `pipeline`, `cli`, `status`, and `browse`, which is five
  modules in dependency order (`browse_util` -> `browse_views` ->
  `browse_review` -> `browse_dash` -> `browse_label`) behind a star re-export.
* **Offline** — `bench`, `verify`, `finetune`, `visreg` + `viscache`, `purge`;
  and `probes/`, which imports `pad` and is never imported by it.

No edge points the wrong way: `embed.free_vram()` is in the leaf so both the
scheduler and `neighbors` call it, and `pipeline._evict_llm` (asking
*llama-swap* to drop a model this process never loaded) stays the scheduler's.

## 3. Where "what is true about this image" is stored

| Shape | Holds | Written by |
|---|---|---|
| `images` scalars | what a filter or the gate reads per row: size, colours, `sheet`, `state`, `human_medium`, `pix_conf`, `reject_p` (`tier` is history: suspects' last round, unwritten since 2026-10-09), and one `*_at` stamp per stage | `ingest`, each stage |
| `image_side` | the wide, rarely-read half: `palette`, `true_palette`, `meta` (JSONB), `artist_text` | `ingest`, `clean`, `attrs.focus` |
| `image_stats` | one float per axis: the outlier axes, `noise`, `dither`, `aa`, `snow`, `notpix`, `emb_iso`, `cap_iso` | `pixels.run`, `medium.score`, `pad outliers` |
| `image_facts` `(image_id, attr, source, value, conf)` | every categorical claim, with whose it is: `human` (the `/label` answer key), `probe:<model>` (an instrument, with the confidence that lets it abstain), `attrs` (the paused facets) | `pg.FACT` — `/label`, `facets.probe`, `medium`, `suspects`, `attrs` |
| `image_tags` `(image_id, tag, source)` | wd-tagger's tags, one row each | the 2026-09 load only — see dataset.md |
| `captions` `(image_id, model, text)` | every model's free text, `merged`, `dataset`, `gt-opus` | `pg.CAPTION` |
| computed, stored nowhere | `facets.measured()` — size, colours, sheet role, cutout, aspect | — |

Tall tables on purpose: the sources are data, so a new captioner, probe or
question needs no migration. `image_stats` is the exception and a new axis is a
revision plus a refill of `measured_at`. Facets are read through the
`image_facets` view (a family member inherits its `rep`'s colour-independent
ones) and searched through `content_tags`. § 12d is why the `attrs` facets are
paused: `time_of_day` answered "not applicable" 98% of the time, `setting` "no
setting" 97%, `medium` "digital painting" 99.1%.

## 4. Where "these two images are related" is stored

| Encoding | Relation | Exact? |
|---|---|---|
| `images.pix_sha` / `shape_sha` equality | copy / recolour | yes — an equivalence relation |
| `groups(kind, rep)` + `membership(image_id, group_id)` | `copy`, `variant` (recolour), `animation` families; `rep` is the member expensive stages run on | derived from the above |
| `images.sheet` (NULL / 0 / −1 / n) + `meta.grid` | sheet role and its grid | geometry + `groups.sheetness`; nothing is cut |
| `dupe_edges(a_id, b_id, origin, relation, score, cos)` | a *suspected* duplicate, and the hash / embedding pairs that propose one | no — § 13: the cosine cannot tell a copy from a recolour from a frame. Every runner works it last (`dupes.last`) until today's cosine or a person clears it |
| `pair_verdicts(a_id, b_id, kind)` | a person's verdict: copy, recolour, frame, different | the ground truth for the above |

Everything is keyed by image id. Ids are immutable and survive retirement
(redesign § 1), which is what let the path-keyed tables of the SQLite era go.

## 5. The invariants

These are the properties that make the whole thing restartable. Breaking any
one of them is how the incidents in `docs/measured/` happened.

1. **Pending is a query, never a queue.** A predicate in `pg.PENDING` over a
   stamp the stage writes in the same statement as its result.
2. **A row that can never succeed must leave the pending set.** `clean_path =
   path` on an unreadable file, `""` for `artist_text` and `shape_sha`,
   `source='none'` in `align`, a stamp over NULL stats, `ingest.unusable`.
   Each was added after a stall.
3. **Nothing is deleted.** `ingest.retire` sets `state`; `pad restore` sets it
   back. `captions_retired` holds captions written from pixels that no longer
   exist. Only bytes go, through `pad purge`.
4. **Transactions are per row or per small batch.**
5. **A facet is never copied onto a family member.** Inheritance is the
   `image_facets` view, so a fact with source `attrs` keeps meaning "computed
   for *this* image" and a family split is a no-op.
6. **DDL is a separate step**: an Alembic revision, never `connect()`.
7. **A pass that rewrites a stored input clears every stamp computed from it.**
8. **Nothing is retired on a threshold.** A suspected duplicate is an edge
   worked last; only a proved copy - equal bytes or equal pixels - is retired.
   A cosine cut retired 417,268 images and a third were wrong (§ 14by). The
   two learned retirements (`suspects`' reject tier until that stage was
   retired, and `reject`) were each bounded by a human deck before they were
   armed.

## 6. What each stage costs

Per image; a full pass is the rate times `./status.py`'s live count (7,866,274 on
2026-10-05), and the gate means the captioners and below see only a fraction
of it. Each rate is dated by the section in `docs/measured/` it came from.

| Stage | Rate | Necessary because |
|---|---|---|
| `clean` | ~50% of wall while scraping | everything downstream would measure the JPEG damage |
| `sign` | 1.0ms | copies and recolours proved exactly, and a family's members inherit its facets |
| `measure` | ~22ms, one decode | the outlier axes, `dither` / `aa`, and a third of `reject`'s input |
| `embed-image` | 61.5 img/s | the whole `vec` lane, `align`, every probe |
| `split` | 32.8 rows/s | a sheet's grid, without cutting it |
| `arrival`, `medium`, `reject` | numpy over stored vectors; `reject` ~1,000 rows/s | the gate: the card is spent only on what is probably good pixel art |
| `scene`, `noun-tags` | numpy over stored vectors; `scene` 745 rows/s (§ 14hw) | which rows get a caption, and `content_tags`' tag arm, for no card (§ 14jd) |
| `caption-qwen3-vl` | 318.5 img/min on the 4B, card 89% (§ 14ja) | the one describer, on scene rows |
| `align` | 248 img/s | the only referee for confident invention |
| ~~`embed-text`~~ | 87-116 rows/s | **out of the pipeline 2026-10-05** (entry 121): only `pad search --on emb_text` and `cap_iso` read it; `pad embed text` fills it on demand (§ 14hh) |
| `artist-focus` | 1 call / distinct text | the artist's words, cut to what is about the picture |

`caption-florence2`, `caption-wd-tagger`, `neighbours` and `attrs` left on 2026-10-16/17 (todo/done/141-143). Retired
stages and why: [pipeline.md](pipeline.md) "Stages that left the list".

## 7. Propose, then verify — the half that survived

The caption stages were designed on one rule, which still holds: **a candidate
needs positive visual evidence to enter the result, and failure to disprove it
is not evidence.** The rest of that design was outside advice written before
anything was measured (the transcript is in git at `8911501`); what became of
it:

* **Several cheap opinions, each scored against the image** - as built until
  2026-10-16; since then qwen3-vl on scene rows, the noun head's tags and the
  artist's words are what is left (todo/done/141-143). florence2 and
  wd-tagger on everything, qwen3-vl on the slices entry 0 reached (§ 14t),
  joycaption on a sample, and the artist's words through `artist-focus`.
  `align` scores every source separately in SigLIP2 space, so "which of these
  describes the picture" is a rank, not a belief.
* **A gate, and an abstention behind it.** Below `align.GATE` (0.109) on every
  source, `neighbours` asked (until 2026-10-16) what the artists of the nearest images called
  theirs, and needed a `QUORUM` to write anything. An image with no
  determinable subject gets none.
* **The artist's text raises recall and never overrides the image**: it
  outranked the models in `attrs` only above `ARTIST_GATE` (§ 2f), and pasted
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
* Adding a **stage** → a predicate in `pg.PENDING` (its partial index comes
  with it), a `*_at` stamp, an Alembic revision, a runner whose first `ORDER
  BY` key is `dupes.last()`, one `STAGES` entry, a page under `docs/pipeline/`.
* Adding a **column** → `pg.py` and a revision, then `EXPLAIN` over every
  query the column introduces.
* Adding an **attribute** → `facets.ASKED`; the answer is an `image_facts` row.
* Adding a **captioner** → `captions` needs no migration; a reader of it
  does - `nouns.captions` is the one that picks a row's text.
* Adding a **`/label` deck or a view** → a row in `browse_label.QUEUE`, whose
  priority number is the only thing that places it in the default deck / the owning
  `browse_*` module, a control for every parameter, `./restart-browse.sh`.
