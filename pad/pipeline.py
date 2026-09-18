"""Priority pipeline: cheap work first, expensive work only when nothing
cheaper is left.

Stages are ordered by cost per image. The scheduler always runs the cheapest
stage that still has pending work, so a fresh batch of scraped images is
hashed, cleaned, embedded and deduplicated before any VLM time is spent on
anything — and an expensive stage resumes exactly where it left off once the
cheap backlog clears.

There is no queue and no daemon: "what needs doing" is a query over the same
columns the stages write, so the pipeline is restartable and crash-safe by
construction.

A stage also has to have *enough* work to be worth starting (MIN_BATCH). The
scraper trickles new images in continuously, so `clean` was never empty and,
being the cheapest stage, ran forever on chunks of four - 387 of 400 consecutive
chunks, while 289k images waited to be embedded and 510k to be captioned. The
threshold lets a trickle accumulate; a stage that is merely below it never
blocks anything, because a stage with any work at all still runs once every
stage above it is under threshold too.
"""
import queue
import threading
import time

from . import dupes, groups, medium, suspects, variants

CHUNK = 256
# Enough pending work to be worth the stage's fixed cost (a pool of spawned
# workers, or a model loaded into VRAM). Under it, the stage waits.
MIN_BATCH = 64

# The chunk multipliers below are all one measurement: a stage whose pending set
# is an anti-join against a side table (`stats`, `emb_image`, `image_probes`)
# scans `images` from id 1, and the done prefix is the corpus. At 689k rows that
# select was ~1-2s; at 6.60M (2026-09-18) it is **3.2-8.3s and rises with every
# image ingested** - `stats` 3.8s, `pixels` 3.5s, `split` 4.2s, `arrival` 5.8s,
# `suspects` 7.9s, `embed-image` 8.3s (probes/pending_plans.py and
# probes/lane_rates.py, docs/measured/bookkeeping.md § 14dw). It is flat in LIMIT - 4.92s at 2048
# rows against 5.42s at 64 - so the only lever that costs nothing is a longer
# chunk. Each multiplier below is set so the select is under ~6% of the stage at
# today's measured rate; they are not arbitrary and re-tuning one means
# re-measuring that rate. The real fix is a marker column with a partial index,
# the shape `idx_unclean` already has for `clean` (0.00s probe at the same
# corpus size) - TODO entry 70.


def _count(db, sql, *args):
    return db.execute(f"SELECT count(*) FROM ({sql})", args).fetchone()[0]


# A stage whose fixed cost is not the pool or the weights but a *model swap*,
# and how much work it has to have before that is worth paying. align is fed by
# the stage below it now that its pending set is per source: artist-focus writes
# artist_text to ~30% of a chunk, which is over MIN_BATCH, so align preempted
# every single focus chunk - llama-swap dropping the resident LLM, SigLIP2
# loading, and both again on the way back, ~8s a time against 24s of actual
# work. Only the first pass honours this; the tail still drains on the second,
# or the stage would never reach zero.
# Stages that never touch the card themselves: one http request per row to
# llama-swap, which is the process holding it.
LLM_ONLY = {"artist-focus", "attrs"}

# `arrival` rebuilds a faiss index over every phash per call (~1s) and
# `suspects` re-reads the round, the refs and the cosine cache, so neither is
# worth waking for a trickle of four.
BATCH_FLOOR = {"align": 2048, "arrival": 256, "suspects": 512}

# Stages known to have had a full chunk of work left. The probe below is not
# free: `id NOT IN (SELECT image_id FROM emb_image)` has to materialise 400k ids
# before it can answer even one row (0.6s), and the runner then pays the same
# scan again to fetch the rows - together 21% of the embed stage. A stage that
# just completed a *full* chunk demonstrably still had a backlog, so skip the
# probe until a runner comes back with less than a chunk, which is exactly when
# the answer can have turned into "no". Only ever an optimistic yes: a stale
# entry costs one runner call that returns 0 and clears it.
_has_work = set()

# ...and the other half, which costs more. LIMIT stops early only on a stage
# that *has* work; an empty one gets nothing from it, so `id NOT IN (SELECT
# image_id FROM emb_image)` materialises 690k ids to answer "none". Measured
# 2026-09-03 in the steady state - the cheap stages caught up, the backlog all
# at the bottom of the list - the GPU lane paid **7.8s of probing per step()**,
# 5.8s of it in the five empty stages it walks past to reach `align`, whose own
# chunk is ~8s of work (docs/measured/bookkeeping.md § 10b).
# ponytail: a plain TTL, not invalidation by dependency. Work arrives in a
# stage only when another stage commits a chunk, which takes tens of seconds at
# best, so noticing it up to a minute late cannot starve anything - the stage
# that would have preempted is doing useful work in the meantime. The exact
# rule needs the feeds-what graph, and joycaption feeding embed-text *upwards*
# is why "invalidate the stages below" is not it.
EMPTY_TTL = 60
_empty = {}


def _at_least(db, sql, n, name=None):
    """Does this stage have at least n rows pending? Stops looking once it does.

    The counts are for humans. The scheduler only ever needs a yes/no, and
    LIMIT lets sqlite stop at n rows instead of walking a 500k-row backlog to
    the end - every stage, every chunk.
    """
    if name in _has_work:
        return True
    if time.monotonic() - _empty.get((name, n), float("-inf")) < EMPTY_TTL:
        return False
    got = _count(db, f"SELECT 1 FROM ({sql}) LIMIT {int(n)}")
    # Keyed by the threshold, not just the stage: step() probes each stage
    # twice, at min_batch and then at 1, and a stage holding 10 rows answers no
    # to the first and yes to the second, so one key per stage would strand the
    # tail. Two keys remember each answer without confusing them.
    #
    # It is "fewer than n", not "none", because a stage parked *below its
    # floor* is the expensive case and a true zero was the only one cached:
    # `align` sat at 1,170 pending against BATCH_FLOOR 2048, so its 2.75s probe
    # ran ahead of every embed-text chunk and never once said zero - 4.4s a
    # chunk against the 1.74s the chunk actually costs, 58 rows/s where the
    # same code standalone does 147 (docs/measured/bookkeeping.md § 10c).
    if name and got < n:
        _empty[name, n] = time.monotonic()
    return got >= n


# Every runner takes several chunks a call: its own pending SELECT is paid per
# call whatever the LIMIT (see the note at the top), and with each lane holding
# nothing else a longer call delays no stage above it. `clean` keeps 8 - it is
# the one CPU stage with an index for its pending set (`idx_unclean`, 0.00s),
# so all it amortises is `dupes.last`'s 1.2s ordering over 1.1M pending rows.
def _clean(db, n):
    from . import clean
    return sum(1 for _ in clean.run(db, limit=n * 8))


# split's own precondition, and the one the runner is handed: `groups.run`
# picks its own rows, so a predicate stated only in STAGES below is not a
# precondition at all - the stage would count 64 embedded rows as pending and
# then cut 256 unembedded ones on geometry alone, which is exactly the split
# `sheetness` was added to stop. One string, used in both places.
SPLIT_READY = "id IN (SELECT image_id FROM emb_image)"


def _split(db, n):
    from . import groups
    # 8 chunks: 23.2 rows/s measured standalone, so the scheduler's 256 was 11s
    # of cutting behind a 4.2s select - 27% of the stage.
    return sum(1 for _ in groups.run(db, limit=n * 8, where=SPLIT_READY))


def _stats(db, n):
    from . import outliers
    # 32 chunks: 64.8 rows/s standalone, 4.9s of select - 13% of the stage at 8.
    return sum(1 for _ in outliers.run(db, limit=n * 32))


def _frames(db, n):
    from . import groups
    # 128 chunks. The pending query is ~6.5s whatever the LIMIT - the ORDER BY
    # `dupes.last` sorts the whole pending set through three correlated
    # subqueries before it takes any of it - against ~0.3ms a file of work, so
    # at the scheduler's 256 this stage would be 99% its own SELECT.
    return sum(1 for _ in groups.count_frames(db, limit=n * 128))


def pixels_pending():
    """pixels.PENDING - see neighbours_pending() below."""
    from .pixels import PENDING
    return PENDING


def _pixels(db, n):
    from . import pixels
    # 32 chunks: the cheapest per-row stage on the lane at 185.7 rows/s, so its
    # 3.5s select was 24% of it at 8.
    return sum(1 for _ in pixels.run(db, limit=n * 32))


def _sign(db, n):
    ids = variants.fill(db, limit=n * 8)
    variants.attach(db, ids)
    return len(ids)


# Every GPU stage reads COALESCE(clean_path, path), so a row picked up before
# the clean stage reaches it is embedded and captioned from the JPEG-damaged
# original. Serially that could not happen - clean had priority over everything.
# With the lanes running at once it can, so the dependency is stated instead of
# being a side effect of the ordering.
CLEANED = "clean_path IS NOT NULL"

# What the captioners are spent on (owner, 2026-09-15). Everything below them
# reads a caption - align, embed-text, artist-focus, neighbours, attrs - so
# holding an image back here holds it back from all of them. It waits for the
# three checks, and passes all of them:
#  * medium says pixel art at P >= medium.GATE, or a person said so;
#  * the latest suspects round put it in its train tier, or a person kept it,
#    or it could not be scored (suspects.tier_of);
#  * `dupes.arrive` has looked, and it is not a suspected duplicate.
# A skip, never a retirement: a new round rewrites the probe rows this reads,
# and a /pairs answer lifts `last()`, so an image re-pends by SQL alone.
GATE = (
    "(i.human_medium = 'pixel art' OR (coalesce(i.human_medium, 'unclear') = 'unclear'"
    " AND EXISTS (SELECT 1 FROM image_probes p WHERE p.image_id = i.id"
    f"   AND p.attr = '{medium.PIX}' AND p.conf >= {medium.GATE})))"
    " AND EXISTS (SELECT 1 FROM image_probes p WHERE p.image_id = i.id"
    f"   AND p.attr = '{suspects.TIER}' AND p.value IN ({','.join(repr(t) for t in suspects.PASS)}))"
    " AND EXISTS (SELECT 1 FROM image_probes p WHERE p.image_id = i.id"
    f"   AND p.attr = '{dupes.ARRIVAL}')"
    f" AND NOT {dupes.last('i.path')}")
# ...and the likeliest pixel art first, after the originals (`dupes.last`).
BY_PIXEL = (f"(SELECT -p.conf FROM image_probes p WHERE p.image_id = {{}}"
            f" AND p.attr = '{medium.PIX}')")


def _arrival(db, n):
    # 16 chunks: 42.6 rows/s standalone against a 5.8s select.
    return dupes.arrive(db, limit=n * 16)


def _tiers(db, n):
    # 64 chunks a call: the fixed half (corpus medians, the refs, the round) is
    # seconds, the per-row half is not
    return suspects.tiers(db, limit=n * 64)


def _embed(kind):
    def run(db, n):
        from . import embed
        if kind == "text":
            return max((done for done, _ in embed.run_texts(db, limit=n)), default=0)
        # 32 chunks at a time. The runner's pending SELECT is flat in LIMIT and
        # was 2.15s over 1.37M vectors (2026-09-16); at 6.60M images and 8.3s
        # (2026-09-18) a chunk of 8 x 256 was 33s of card behind 8s of sqlite,
        # and at 256 the card was idle ~2s of every ~6s - nvidia-smi read
        # 100% / 0% in step with the chunks. It is the GPU lane's first stage,
        # so a longer chunk delays nothing above it.
        return max((done for done, *_ in embed.run_images(
            db, limit=n * 32, where=CLEANED, model_name=kind)), default=0)
    return run


def _medium(db, n):
    from . import medium
    # 8 chunks, for embed-image's reason: 2.25s of SELECT against ~2.8s of
    # scoring at 256 rows, 2.12s at 2048
    return max((done for done, _ in medium.run(db, limit=n * 8)), default=0)


# an image whose source gave it a title already has the one description that
# outranks every model (see attrs.PROMPT). Spend the slow captioner on the rest.
UNTITLED_FIRST = ("COALESCE(json_extract(i.meta,'$.title'),"
                  " json_extract(i.meta,'$.text')) IS NOT NULL, i.id")


def _caption(backend, order="i.id", where=CLEANED):
    def run(db, n):
        from . import caption
        return sum(1 for _ in caption.run(db, backend, limit=n, where=where,
                                          order=order))
    return run


def neighbours_pending():
    """neighbors.PENDING. Each stage's pending set is defined in the module that
    writes it, so the two cannot drift; STAGES below reads them through these."""
    from .neighbors import PENDING
    return PENDING


def align_unscored():
    """align.UNSCORED - see neighbours_pending() above."""
    from .align import UNSCORED
    return UNSCORED


def _align(db, n):
    from . import align
    # 8 chunks at a time, as _neighbours does: 26% of this stage was its own
    # pending query at the scheduler's chunk of 256 (0.37s against ~1.03s of
    # work), and 4% at 2048. `batch` moves with `limit` because align.run's
    # 2048 default is the 2.6GiB activation cli.add_align warns about, and
    # limit=256 was the only reason it never materialised.
    return max((done for done, _ in align.run(db, limit=n * 8, batch=512)),
               default=0)


# True while llama-swap holds the ~9GB qwen3-vl the LLM stages share. They no
# longer evict it themselves (TODO entry 20): a chunk of `attrs` is ~4 minutes,
# so the unload fired ~15x an hour and the next stage was usually another LLM
# stage that just paid to load it again. Evict once, when the stage about to run
# is one that wants the card for itself.
_llm_resident = False


def _evict_llm(st_lane, name):
    global _llm_resident
    if _llm_resident and st_lane == GPU and name not in LLM_ONLY:
        from . import attrs
        attrs.unload()
        _llm_resident = False


def _drain(gen, tolerate=8):
    """Count a stage generator's (id, value, err) yields; give up on an outage.

    Every LLM stage reports a failed row as data and carries on, which is right
    for one bad row and wrong for a dead endpoint: `attrs.ask` waits 120s and
    retries before it raises, so a chunk of 256 rows against a down llama-swap
    costs nine hours during which the GPU lane runs nothing else. The
    end-of-chunk `errs and not done` test was the guard, and reaching the end of
    the chunk was the problem. Eight consecutive failures is already an outage;
    raising hands step() down to the next stage, which is what it already does
    for a bad chunk.

    Consecutive failures alone, deliberately - the first version also required
    that nothing had been written yet, copying the end-of-chunk test, and it
    never fired: `focus` answers a text shorter than FOCUS_MIN without calling
    the model at all, so one short row early in the chunk set done>0 and
    disabled the escape for the next eight hours. Measured 2026-09-02: eleven
    consecutive 2-minute failures, lane still held.
    """
    done = errs = 0
    for _, _value, err in gen:
        if err is None:
            done, errs = done + 1, 0
        else:
            errs += 1
            if errs >= tolerate:
                raise RuntimeError(f"{errs} rows failed in a row, {done} written")
    if errs and not done:
        raise RuntimeError(f"{errs} rows failed, none written")
    return done


# Same for focus, and here the drift had teeth: `attrs.focus` selects on
# `artist_text IS NULL` alone, so once the backlog thins it would spend LLM
# calls distilling rows that have no caption yet - rows `attrs` will not read -
# while the pending count this stage is scheduled on stayed where it was.
#
# "attrs has not answered this row" is the merged caption, not `style`. It was
# `style IS NULL` until attrs' facet half was paused (attrs.FIELDS_CAPTION):
# the stage stopped writing that column outside `--facets`, so the gate went
# from excluding every answered row to excluding **3,245 of 404,763** of them
# (2026-09-09) and focus was distilling text for rows the merge had already
# read. Exactly the drift the paragraph above describes, and the same fix the
# `attrs` pending clause took - both stages now test the column attrs writes.
FOCUS_READY = ("NOT EXISTS (SELECT 1 FROM captions c WHERE c.image_id = i.id"
               "             AND c.model = 'merged')"
               " AND EXISTS (SELECT 1 FROM captions c WHERE c.image_id = i.id)")


def _focus(db, n):
    from . import attrs, embed
    embed.free_vram()
    global _llm_resident
    _llm_resident = True
    return _drain(attrs.focus(db, limit=n, where=FOCUS_READY))


def _neighbours(db, n):
    from . import neighbors
    # 8 chunks' worth at a time. Reading 694k stored vectors out of sqlite to
    # build the kNN matrix costs 23s however many images are then compared
    # against it, so at the scheduler's chunk of 256 that fixed cost is 6% of
    # the stage and at 2048 it is under 1%.
    n *= 8
    # the kNN matmul wants 1.9GB of the card and the LLM behind it wants all of
    # it, so the matrix is built and dropped inside run() before the first ask.
    return _drain(neighbors.run(db, limit=n))


def _attrs(db, n):
    from . import attrs, embed
    embed.free_vram()
    global _llm_resident
    _llm_resident = True
    return _drain(attrs.run(db, limit=n, unload_after=False, order=BY_PIXEL.format("images.id")))


# (name, lane, pending-work query, runner). Order is the priority order within
# a lane; the lanes run concurrently, because a CPU stage and a GPU stage
# never contend for the same resource. Serialising them left half the machine
# idle both ways: `clean` alone needs ~50% of wall time just to keep up with the
# scraper, and the card sat out every minute of it.
#
# The CPU half is three lanes, not one. One lane is one stage at a time, so a
# scraping burst parked everything behind `clean`: on 2026-09-15 the Spriters
# zips landed 108k images in ten minutes, `clean` held the lane with 318k
# pending, and `stats`, `sign`, `pixels`, `split`, `arrival` and `suspects` sat
# at 110k-227k each with the machine 55% idle - and those last three are the
# gate every captioner waits on. `measure` shares clean's worker pool, so the
# lanes divide the pool rather than each wanting one; `vec` is the three that
# need the image's vector, and work on it in this process rather than on files.
CPU, MEASURE, VEC, GPU = "cpu", "measure", "vec", "gpu"

# Cheap-first is a rule about *batches*, and it starves a lane whose cheapest
# stage is fed forever. With the scrapers arriving at ~10k images/min, `stats`
# held the measure lane for good and `pixels` reached 507,631 pending having
# never run; `split` held the vec lane and `arrival`/`suspects` - the two checks
# the captioners' GATE waits on - sat at 114,207 (2026-09-16). These lanes take
# turns instead: their stages are milliseconds apiece and share one worker pool,
# so the order between them buys nothing that fairness does not.
# The GPU lane keeps strict priority: there an alternation is a model swap, and
# BATCH_FLOOR exists because those cost more than the chunk (§ 10b).
ROUND_ROBIN = {MEASURE, VEC}
_turn = {}


def _rotate(stages, lane):
    """`stages` starting after whichever of them ran last in this lane."""
    names = [st[0] for st in stages]
    i = names.index(_turn[lane]) + 1 if _turn.get(lane) in names else 0
    return stages[i:] + stages[:i]
STAGES = [
    ("clean", CPU, "SELECT id FROM images WHERE clean_path IS NULL", _clean),
    # `s.noise IS NOT NULL OR s.brightness IS NULL` and not bare existence: a
    # new stats column leaves every old row pending until it is refilled, while
    # an all-NULL failure row stays done. See outliers.run.
    ("stats", MEASURE, "SELECT id FROM images i WHERE clean_path IS NOT NULL AND NOT EXISTS"
     " (SELECT 1 FROM stats s WHERE s.image_id = i.id"
     "    AND (s.noise IS NOT NULL OR s.brightness IS NULL))", _stats),
    # 1.0ms an image of pure decode, and the cheapest thing that can save an
    # 0.96s one: a row is not offered to `attrs` until this has said whether it
    # is a recolour of something already answered. It is here rather than as a
    # manual `pad variants` pass because the scraper keeps arriving - a family
    # found once a quarter is a family that has already been paid for twice.
    ("sign", MEASURE, variants.PENDING, _sign),
    # the cheapest stage in the pipeline: one header read, no decode, no
    # dependency on `clean`. It is what makes "the animations" a set that SQL
    # can name - 5.6% of rows are GIF and 48% of the bytes, and every stage
    # indexes frame 0 of them (docs/measured/bookkeeping.md § 14dv).
    ("frames", MEASURE, groups.FRAMES_PENDING, _frames),
    # 18.2ms an image as two stages, 13.2ms as one (probes/pixels_decode.py):
    # `dither` and `aa` are opposite questions about the same pixels and the
    # decode was being paid twice. It is a stage rather than a one-off pass
    # because the two decks it orders (`/label?q=dither`, `/label?q=edges`)
    # have to keep working as the scraper arrives - an unscored row is
    # invisible to a sub-deck, not merely late.
    ("pixels", MEASURE, pixels_pending(), _pixels),
    ("embed-image", GPU,
     "SELECT id FROM images WHERE clean_path IS NOT NULL"
     " AND id NOT IN (SELECT image_id FROM emb_image)",
     _embed("siglip2")),
    # behind embed-image, not ahead of it as it used to be: deciding whether a
    # lattice of gutters is a sheet or a banner needs the image's own vector
    # (groups.sheetness), and geometry alone split one artwork in twenty. Still
    # far ahead of caption, which is the expensive stage a sheet's cells must be
    # cut before. An image the embed stage could not do never reaches this
    # query, so nothing can pend here forever.
    ("split", VEC,
     "SELECT id FROM images WHERE sheet IS NULL AND clean_path IS NOT NULL"
     " AND " + SPLIT_READY, _split),
    # the gate's two CPU checks, behind embed-image because both read the
    # vector: a proved copy retired and a near one marked before anything is
    # spent on it, then the latest suspects round's tier (see GATE)
    ("arrival", VEC, dupes.ARRIVAL_PENDING, _arrival),
    ("suspects", VEC, suspects.TIERS_PENDING, _tiers),
    # `embed-naflex` was here, and it is retired rather than reordered. NaFlex
    # does retrieve better (pad/bench.py) but nothing downstream reads it:
    # notpix, dupes, split, align, neighbours, the outlier scores and every
    # probe are all on `emb_image`, `pad search` already defaulted to
    # `emb_image`, and browse's /similar was the only caller left - repointed.
    # So it was a full second encoder pass over 1.18M images, ~5.3h and 5.4GB
    # of vec0, re-run in its entirety after every re-clean and re-split (entry
    # 34 re-pended 216,887 rows on it; entry 38 another 150,664), to serve one
    # view that `emb_image` serves. The vectors it had already written were
    # kept for five days and then dropped (the owner's call, 2026-09-14):
    # 647,895 of them, 5.5 GB, 14% of library.db and of every nightly backup
    # (the drop itself took 2.7s; the pages come back to the file, and the
    # backup shrinks on its next `VACUUM INTO`), read by
    # nothing, and `pad embed --on naflex` rebuilds them in ~6h if a consumer
    # ever appears. `IMAGE_MODELS["naflex"]` stays, so a bench can still score
    # the model. Re-add this entry if a consumer does appear.
    # `notpix` was here, a GPU stage of its own, and it is retired into the one
    # below it (TODO entry 53, 2026-09-14). `medium._x` builds `V @ PROMPTS.T`
    # whose first 24 columns are notpix.PIXEL then notpix.NOT_PIXEL in order, so
    # `medium.notpix_of` *is* `notpix.score_vectors` on the same vectors -
    # `medium.evaluate` had been reading it off those columns to report the
    # zero-shot baseline all along. Running it twice bought a second text-tower
    # load and ~45 min of card a pass for the same number: `medium.notpix_of`
    # against `notpix.score_vectors` loaded now is max 1.2e-07 over 3,000 rows,
    # which is float32 epsilon (probes/notpix_merge.py, § 14de). `medium.score`
    # writes `stats.notpix` now, the column keeps its own scale, and
    # `pad notpix` stays for a store with no round.
    #
    # The same probe found the column *stale* on 28.5% of rows, by up to 0.064
    # - more than `notpix.FLOOR` - because `emb_image` was re-embedded as one
    # encoder (§ 14l) and nothing clears a column whose pending set is
    # `notpix IS NULL`. Folding the write in here repairs it: a round rescores
    # the whole corpus. `pad notpix --redo` is the same repair without one.
    #
    # The learned successor: the latest frozen round over vectors embed-image
    # already wrote, no tower loaded. The EXISTS is what keeps a store with no
    # round from pending rows its runner has nothing to score with - the stall
    # the `IN images` comment below records, arriving by another door. `IN
    # images` because `notpix.run` had it: 251 `emb_image` rows whose image was
    # gone (ids 2678243-2678498, no `emb_retired` copy) pended and ran 0 rows
    # every 3s from 18:14 to 23:39 on 2026-09-12, while 310k caption rows
    # waited below.
    # On no lane's card: `medium.predict` is `V @ prompts.T`, a LightGBM booster
    # and a logistic head, all numpy over vectors read out of sqlite - the text
    # tower it needs was paid for when the round was frozen. It sat on the GPU
    # lane behind `embed-image` anyway, so with the scrapers arriving it never
    # ran (167,680 pending, 2026-09-16) and it is the gate's third check: nothing
    # can be captioned until it has answered. Here it is one of `vec`'s turns.
    ("medium", VEC,
     "SELECT image_id FROM emb_image WHERE image_id NOT IN"
     " (SELECT image_id FROM image_probes WHERE attr = 'medium:pixel')"
     " AND image_id IN (SELECT id FROM images)"
     " AND EXISTS (SELECT 1 FROM image_probes WHERE attr = 'medium:pixel')",
     _medium),
    ("caption-florence2", GPU,
     "SELECT id FROM images i WHERE clean_path IS NOT NULL AND NOT EXISTS"
     " (SELECT 1 FROM captions c WHERE c.image_id = i.id AND c.model = 'florence2')"
     " AND " + GATE,
     _caption("florence2", order=BY_PIXEL.format("i.id") + ", i.id", where=CLEANED + " AND " + GATE)),
    # 16ms an image (60/s, compiled), so by cost this belongs ahead of
    # florence2's 145ms - it is behind it because of a dependency, not a price.
    # `attrs` and `artist-focus` pend on "has any caption", and a row holding
    # nothing but a comma list of tags is not a row either of them should read.
    # Listing the tagger second means no row ever reaches that state.
    ("caption-wd-tagger", GPU,
     "SELECT id FROM images i WHERE clean_path IS NOT NULL AND NOT EXISTS"
     " (SELECT 1 FROM captions c WHERE c.image_id = i.id AND c.model ="
     " 'wd-tagger') AND " + GATE,
     _caption("wd-tagger", order=BY_PIXEL.format("i.id") + ", i.id", where=CLEANED + " AND " + GATE)),
    # grounding: every source's subject against the image, in the space
    # embed-image already filled. Same cost profile as notpix - one text
    # forward per distinct phrase, then a dot product - and it is what decides
    # which rows are worth an expensive model. Behind both captioners because
    # it scores whatever it finds and does not come back for a source that
    # arrived later.
    ("align", GPU,
     "SELECT id FROM images i WHERE id IN (SELECT image_id FROM emb_image)"
     " AND " + align_unscored(),
     _align),
    ("embed-text", GPU,
     "SELECT image_id FROM captions WHERE image_id NOT IN "
     "(SELECT image_id FROM emb_text) GROUP BY image_id",
     _embed("text")),
    # ahead of attrs and gated the same way, so it is only ever run on rows
    # attrs is about to read: it writes the one prompt slot attrs trusts above
    # every captioner, and a row focus has not reached would put the raw devlog
    # back into it. Same model on the same llama-swap, so no swap between them.
    ("artist-focus", GPU,
     "SELECT id FROM images i WHERE artist_text IS NULL AND meta IS NOT NULL"
     " AND " + FOCUS_READY,
     _focus),
    # only the images align says nothing describes - 1.7% of the corpus. It is
    # ahead of attrs for the same reason artist-focus is: it writes a source
    # attrs reads, and a row attrs has already merged would need redoing.
    ("neighbours", GPU, neighbours_pending(), _neighbours),
    # ...and only once per variant family. `attrs` is the stage that decides
    # whether this corpus is describable at all - 0.96s a call, 5.4 days for
    # the 484,753 rows that pend on it (docs/measured/throughput.md § 14g; it was 8.4s and
    # 68 days on the 35B) - and 26.6% of the signed corpus is a
    # recolour of another row, whose facets it would answer identically. The
    # other members read them through `image_facets`; see variants.SHARED for
    # what a palette can and cannot change.
    # pending is "has captions but no merged one". It was `style IS NULL` until
    # the facet half of this stage was paused (attrs.FIELDS_CAPTION): the stage
    # no longer writes `style`, and a pending set keyed on a column the stage
    # does not write is a stage that never finishes and starves everything
    # cheaper than it. Both correlated subqueries take
    # sqlite_autoindex_captions_1 as a covering index; 2.3s for the count over
    # 845,330 rows, the same shape the old clause had.
    ("attrs", GPU,
     "SELECT id FROM images i WHERE NOT EXISTS"
     " (SELECT 1 FROM captions c WHERE c.image_id = i.id AND c.model = 'merged')"
     " AND EXISTS (SELECT 1 FROM captions c WHERE c.image_id = i.id) AND "
     + variants.not_inherited(),
     _attrs),
    # `caption-joycaption` was here, last, and it is retired as a *stage*. At
    # ~5s an image it held 1,036,009 rows it was never going to finish (68
    # days), so it was a sampled pass wearing a stage's clothes - and being the
    # last stage while writing a `captions` row made it the one edge that
    # forced EMPTY_TTL to be a clock instead of invalidation by dependency: it
    # feeds `align`, `embed-text` and `attrs`, all of which are above it. Its
    # own successor is already measured - the same weights through llama.cpp at
    # Q8 are 25x faster and score above it (docs/measured/captioners.md § 2c), which is
    # what `pad caption joycaption --limit n` (or a qwen3-vl pass) is for. The
    # captions it wrote are kept and `attrs.DESCRIBERS` still ranks them.
    # Run it deliberately, on a sample, with UNTITLED_FIRST:
    #   pad caption joycaption --limit 5000 --untitled-first
]
LANES = (CPU, MEASURE, VEC, GPU)



def pending_iter(db):
    """(stage, count) per stage, yielded as each count lands.

    ~1s a stage over this corpus, so `pad status` prints them one at a time
    rather than making the whole dashboard wait ten seconds for the last one.
    """
    from .db import vec_table

    vec_table(db, "emb_image", 1152)   # the queries reference these
    vec_table(db, "emb_text", 1024)
    for name, _, sql, _ in STAGES:
        yield name, _count(db, sql)


def pending(db):
    """(stage, count) for every stage with work left, in priority order."""
    return list(pending_iter(db))


def gpu_busy(reserve_mb=2500):
    """True when someone else is using the GPU we would need.

    Lets the pipeline run in the background while the machine is in use: it
    gives way rather than fighting for VRAM, and picks up again when free.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        free, _ = torch.cuda.mem_get_info()
        # our own caching allocator holds VRAM between stages and would look
        # like a third party hogging the card - i.e. the pipeline would wait
        # forever for itself. Only memory we cannot reclaim counts as busy.
        free += torch.cuda.memory_reserved()
        return free / 1e6 < reserve_mb
    except Exception:
        return False


def step(db, chunk=CHUNK, skip_if_busy=True, min_batch=MIN_BATCH, lane=None):
    """Run one chunk of the cheapest stage with pending work.

    `lane` restricts the choice to one lane's stages; None considers all of them
    (the single-threaded behaviour, which `--serial` and `--once` still use).

    Returns (stage_name, items_done) or None when everything is complete.
    """
    stages = [st for st in STAGES if lane in (None, st[1])]
    # ...unless what holds the card is the model our own LLM stages loaded. Then
    # the busy card is ours to take back, and `_evict_llm` below does that the
    # moment a card-hungry stage is picked. Without this clause nothing
    # card-hungry was ever picked, so nothing evicted: on 2026-09-15 embed-image,
    # and behind it split, arrival, suspects and so the captioners' gate, sat
    # from 10:10 until a restart at 23:17 with ~102k pending (TODO entry 62).
    if skip_if_busy and not _llm_resident and any(st[1] == GPU for st in stages) \
            and gpu_busy():
        try:                          # give back what we can while we wait
            import torch; torch.cuda.empty_cache()
        except Exception:
            pass
        # loaded weights stay resident here on purpose: this branch expects to
        # get the card back shortly. The LLM stages, which do not, call
        # embed.free_vram() instead.
        #
        # ...but those same stages must not be *blocked* here, because what is
        # holding the card is llama-swap holding the 9GB model they are about to
        # talk to. Gating them on it deadlocks against ourselves: focus finishes
        # a chunk, the card reads as busy, the lane sleeps 60s waiting for the
        # model it needs to be unloaded, and then pays to load it again.
        # `neighbours` is not on this list - its kNN matmul does want the card.
        stages = [st for st in stages if st[0] in LLM_ONLY]
        if not stages:
            return ("waiting-for-gpu", 0)
    # first pass: the cheapest stage with a batch worth starting. Second pass:
    # nothing has a full batch, so the cheapest stage with anything at all -
    # which is what drains the last few rows and reaches `idle`.
    err = None
    if lane in ROUND_ROBIN:
        stages = _rotate(stages, lane)
    for threshold in (min(min_batch, chunk), 1):
        for (name, st_lane, sql, runner) in stages:
            want = max(threshold, BATCH_FLOOR.get(name, 0)) if threshold > 1 \
                else threshold
            memo = name in _has_work
            if _at_least(db, sql, want, name):
                # the turn is spent by being picked, not by succeeding: a stage
                # whose chunk raises must not keep the lane on the next step
                _turn[st_lane] = name
                _evict_llm(st_lane, name)
                try:
                    done = runner(db, chunk)
                    # a full chunk proves the backlog outlives this one; anything
                    # less means re-ask next time, so the tail still reaches idle
                    _has_work.add(name) if done >= chunk else _has_work.discard(name)
                    if not done and not memo:
                        # The query was just asked and said pending, and the
                        # runner took nothing: the two disagree. Returning here
                        # re-picked `notpix` every 3s for five hours and starved
                        # every stage below it. Carry on down the list, and say
                        # so as an error - "idle" would let `lanes` end the run.
                        # A 0 from a `_has_work` memo is only a drained backlog.
                        err = f"error {name}: pending by its query, but ran 0 rows"
                        continue
                    return name, done
                except Exception as e:
                    # an overnight run must survive one bad chunk: a CUDA OOM, a
                    # worker killed under its memory cap, a corrupt file no stage
                    # expected. Carry on down the stage list rather than
                    # returning: returning here is what let one unreadable file
                    # in embed-image stall every stage below it for nine hours.
                    db.rollback()
                    _has_work.discard(name)
                    err = f"error {name}: {e.__class__.__name__}: {e}"[:200]
    # nothing ran. loop() sleeps before retrying, so a permanent failure idles
    # instead of spinning.
    return (err, 0) if err else None


def loop(db, chunk=CHUNK, idle_sleep=60, once=False, skip_if_busy=True,
         min_batch=MIN_BATCH, lane=None):
    """Keep stepping until there is nothing left to do."""
    while True:
        got = step(db, chunk, skip_if_busy=skip_if_busy, min_batch=min_batch,
                   lane=lane)
        if got is None:
            yield "idle", 0
            if once:
                return
            time.sleep(idle_sleep)
            continue
        yield got
        if once:
            return
        if got[0] == "waiting-for-gpu" or got[0].startswith("error "):
            time.sleep(idle_sleep)


def lanes(chunk=CHUNK, idle_sleep=60, skip_if_busy=True, min_batch=MIN_BATCH,
          names=LANES):
    """One `loop` per lane, run concurrently. Yields (lane, stage, n).

    Each lane gets its own connection: sqlite3 objects belong to the thread that
    opened them, and WAL plus busy_timeout already makes two writers safe as long
    as both keep their transactions short - every stage here commits per row or
    per small batch, which is the same property the scraper already relies on.

    Ends when every lane is idle at once. A lane that dies takes only itself
    down; the yield says which, and the others keep working.
    """
    from .db import connect

    q = queue.Queue(64)

    def pump(lane):
        try:
            db = connect()
            for got in loop(db, chunk, idle_sleep, skip_if_busy=skip_if_busy,
                            min_batch=min_batch, lane=lane):
                q.put((lane, got))
        except Exception as e:
            q.put((lane, (f"error {lane}-lane: {e.__class__.__name__}: {e}"[:200], 0)))
        finally:
            q.put((lane, None))

    for lane in names:
        threading.Thread(target=pump, args=(lane,), daemon=True).start()
    live, idle = set(names), set()
    while live:
        lane, got = q.get()
        if got is None:
            live.discard(lane)
            continue
        idle = idle | {lane} if got[0] == "idle" else idle - {lane}
        yield (lane,) + got
        if idle >= live:      # everything still running has nothing left to do
            return

