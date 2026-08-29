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

CHUNK = 256
# Enough pending work to be worth the stage's fixed cost (a pool of spawned
# workers, or a model loaded into VRAM). Under it, the stage waits.
MIN_BATCH = 64


def _count(db, sql, *args):
    return db.execute(f"SELECT count(*) FROM ({sql})", args).fetchone()[0]


# Stages known to have had a full chunk of work left. The probe below is not
# free: `id NOT IN (SELECT image_id FROM emb_image)` has to materialise 400k ids
# before it can answer even one row (0.6s), and the runner then pays the same
# scan again to fetch the rows - together 21% of the embed stage. A stage that
# just completed a *full* chunk demonstrably still had a backlog, so skip the
# probe until a runner comes back with less than a chunk, which is exactly when
# the answer can have turned into "no". Only ever an optimistic yes: a stale
# entry costs one runner call that returns 0 and clears it.
_has_work = set()


def _at_least(db, sql, n, name=None):
    """Does this stage have at least n rows pending? Stops looking once it does.

    The counts are for humans. The scheduler only ever needs a yes/no, and
    LIMIT lets sqlite stop at n rows instead of walking a 500k-row backlog to
    the end - every stage, every chunk.
    """
    if name in _has_work:
        return True
    return _count(db, f"SELECT 1 FROM ({sql}) LIMIT {int(n)}") >= n


def _clean(db, n):
    from . import clean
    return sum(1 for _ in clean.run(db, limit=n))


def _split(db, n):
    from . import groups
    return sum(1 for _ in groups.run(db, limit=n))


def _stats(db, n):
    from . import outliers
    return sum(1 for _ in outliers.run(db, limit=n))


# Every GPU stage reads COALESCE(clean_path, path), so a row picked up before
# the clean stage reaches it is embedded and captioned from the JPEG-damaged
# original. Serially that could not happen - clean had priority over everything.
# With the lanes running at once it can, so the dependency is stated instead of
# being a side effect of the ordering.
CLEANED = "clean_path IS NOT NULL"


def _embed(kind):
    def run(db, n):
        from . import embed
        if kind == "text":
            return max((done for done, _ in embed.run_texts(db, limit=n)), default=0)
        return max((done for done, _ in embed.run_images(
            db, limit=n, where=CLEANED, model_name=kind)), default=0)
    return run


def _notpix(db, n):
    from . import notpix
    return max((done for done, _ in notpix.run(db, limit=n)), default=0)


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


def _attrs(db, n):
    from . import attrs
    return sum(1 for _ in attrs.run(db, limit=n))


# (name, lane, pending-work query, runner). Order is the priority order within
# a lane; the two lanes run concurrently, because a CPU stage and a GPU stage
# never contend for the same resource. Serialising them left half the machine
# idle both ways: `clean` alone needs ~50% of wall time just to keep up with the
# scraper, and the card sat out every minute of it.
CPU, GPU = "cpu", "gpu"
STAGES = [
    ("clean", CPU, "SELECT id FROM images WHERE clean_path IS NULL", _clean),
    ("stats", CPU, "SELECT id FROM images i WHERE clean_path IS NOT NULL AND NOT EXISTS"
     " (SELECT 1 FROM stats s WHERE s.image_id = i.id)", _stats),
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
    ("split", CPU,
     "SELECT id FROM images WHERE sheet IS NULL AND clean_path IS NOT NULL"
     " AND id IN (SELECT image_id FROM emb_image)", _split),
    # a second image vector, behind the first: SigLIP2-NaFlex reads the sprite
    # at its own aspect ratio and retrieves the right thing measurably more
    # often (see pad/bench.py). It is the vector `pad search` matches on;
    # emb_image stays because notpix, dupes and the outlier scores are built
    # on it and it is already computed for the whole corpus.
    ("embed-naflex", GPU,
     "SELECT id FROM images WHERE clean_path IS NOT NULL"
     " AND id NOT IN (SELECT image_id FROM emb_naflex)",
     _embed("naflex")),
    # cheap: one text-tower load, then a dot product per image against vectors
    # embed-image has already computed. Sits right behind it so a fresh scrape
    # is ranked for not-pixel-art review as soon as it is embedded.
    ("notpix", GPU,
     "SELECT image_id FROM emb_image WHERE image_id NOT IN"
     " (SELECT image_id FROM stats WHERE notpix IS NOT NULL)",
     _notpix),
    ("caption-florence2", GPU,
     "SELECT id FROM images i WHERE clean_path IS NOT NULL AND NOT EXISTS"
     " (SELECT 1 FROM captions c WHERE c.image_id = i.id AND c.model = 'florence2')",
     _caption("florence2")),
    ("embed-text", GPU,
     "SELECT image_id FROM captions WHERE image_id NOT IN "
     "(SELECT image_id FROM emb_text) GROUP BY image_id",
     _embed("text")),
    ("attrs", GPU,
     "SELECT id FROM images i WHERE style IS NULL AND EXISTS"
     " (SELECT 1 FROM captions c WHERE c.image_id = i.id)",
     _attrs),
    # the ensemble's second opinion, and the last thing the pipeline does. At
    # ~5s an image it will not finish a corpus of this size and is not meant to:
    # it is a sampled second opinion over whatever the cheap stages have already
    # covered, taken untitled-first. `pad bench caption` picked it over
    # qwen3-vl:8b, which was twice the cost and scored worse on every eval set.
    ("caption-joycaption", GPU,
     "SELECT id FROM images i WHERE clean_path IS NOT NULL AND NOT EXISTS"
     " (SELECT 1 FROM captions c WHERE c.image_id = i.id AND c.model ="
     " 'joycaption')",
     _caption("joycaption", UNTITLED_FIRST)),
]
LANES = (CPU, GPU)



def pending(db):
    """(stage, count) for every stage with work left, in priority order."""
    from .db import vec_table

    vec_table(db, "emb_image", 1152)   # the queries reference these
    vec_table(db, "emb_naflex", 1152)
    vec_table(db, "emb_text", 1024)
    return [(name, _count(db, sql)) for name, _, sql, _ in STAGES]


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
    if skip_if_busy and any(st[1] == GPU for st in stages) and gpu_busy():
        try:                          # give back what we can while we wait
            import torch; torch.cuda.empty_cache()
        except Exception:
            pass
        # ponytail: loaded model weights stay resident; unload them here too if
        # yielding the whole card to another process ever actually matters.
        return ("waiting-for-gpu", 0)
    # first pass: the cheapest stage with a batch worth starting. Second pass:
    # nothing has a full batch, so the cheapest stage with anything at all -
    # which is what drains the last few rows and reaches `idle`.
    err = None
    for threshold in (min(min_batch, chunk), 1):
        for (name, _, sql, runner) in stages:
            if _at_least(db, sql, threshold, name):
                try:
                    done = runner(db, chunk)
                    # a full chunk proves the backlog outlives this one; anything
                    # less means re-ask next time, so the tail still reaches idle
                    _has_work.add(name) if done >= chunk else _has_work.discard(name)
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


def demo():
    """The scheduler's one rule: cheap first, but only in worthwhile batches.

    A trickle into a cheap stage must not preempt a large backlog in an
    expensive one - that is what pinned the real pipeline to `clean` for 387 of
    400 consecutive chunks while 289k images waited to be embedded.
    """
    from . import db as dbmod

    d = dbmod.connect(":memory:")
    seen = []

    def runner(name, sql):
        # what a real stage reports: how many rows it actually found, capped at
        # the chunk. Returning a full `n` unconditionally is what would hide a
        # stale _has_work entry, so the fake has to be honest about running dry.
        def run(db, n):
            got = min(n, _count(db, sql))
            seen.append((name, got))
            return got
        return run

    cheap_sql = "SELECT id FROM images WHERE clean_path IS NULL"
    dear_sql = ("SELECT id FROM images i WHERE NOT EXISTS"
                " (SELECT 1 FROM stats s WHERE s.image_id = i.id)")
    stages = [("cheap", CPU, cheap_sql, runner("cheap", cheap_sql)),
              ("dear", CPU, dear_sql, runner("dear", dear_sql))]
    real, STAGES[:] = list(STAGES), stages
    _has_work.clear()

    def add(n, cleaned):
        for _ in range(n):
            cur = d.execute(
                "INSERT INTO images (path, sha256, added_at, width, height, pixel_scale,"
                " n_colors, palette, has_alpha, alpha_ratio, format, bytes, phash, dhash,"
                " clean_path) VALUES (?,'x',0,8,8,1,2,'[]',0,0.0,'PNG',1,0,0,?)",
                (f"/{len(seen)}-{_}-{cleaned}-{d.total_changes}", "/c" if cleaned else None))
            if cleaned:   # cleaned but unmeasured: pending for the expensive stage
                pass
        d.commit()

    try:
        add(500, cleaned=True)          # a big backlog for the expensive stage
        add(4, cleaned=False)           # ...and a trickle for the cheap one
        assert _at_least(d, stages[0][2], 1) and not _at_least(d, stages[0][2], MIN_BATCH)
        assert step(d, chunk=256, skip_if_busy=False)[0] == "dear", seen
        assert seen[-1] == ("dear", 256), seen

        add(MIN_BATCH, cleaned=False)   # now the cheap stage is worth starting
        assert step(d, chunk=256, skip_if_busy=False)[0] == "cheap", seen

        d.execute("INSERT INTO stats (image_id) SELECT id FROM images")   # nothing dear left
        d.commit()
        assert step(d, chunk=256, skip_if_busy=False)[0] == "cheap", seen
        d.execute("UPDATE images SET clean_path='/c'")                    # nothing left at all
        d.commit()
        # the probe memo must not outlive the work. "dear" completed a full
        # chunk before its backlog vanished, so it is trusted exactly once more,
        # comes back with 0, clears its own entry - and idle is reachable again.
        assert step(d, chunk=256, skip_if_busy=False) == ("dear", 0), seen
        assert not _has_work, _has_work
        assert step(d, chunk=256, skip_if_busy=False) is None, (seen, _has_work)

        # a lane only ever sees its own stages: the GPU lane must not pick up
        # cheap CPU work just because the CPU lane is behind, or the two threads
        # would run the same chunk twice.
        d.execute("UPDATE images SET clean_path=NULL")
        d.execute("DELETE FROM stats")
        d.commit()
        STAGES[1] = ("dear", GPU) + STAGES[1][2:]
        assert step(d, chunk=256, skip_if_busy=False, lane=GPU)[0] == "dear"
        assert step(d, chunk=256, skip_if_busy=False, lane=CPU)[0] == "cheap"
        assert step(d, chunk=256, skip_if_busy=False, lane=GPU)[0] == "dear"
        print(f"ok: trickle deferred to the backlog, then drained; {len(seen)} chunks")
    finally:
        STAGES[:] = real
        _has_work.clear()


if __name__ == "__main__":
    demo()
