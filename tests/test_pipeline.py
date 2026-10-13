"""The scheduler's one rule: cheap first, but only in worthwhile batches.

A trickle into a cheap stage must not preempt a large backlog in an expensive
one — that is what pinned the real pipeline to `clean` for 387 of 400
consecutive chunks while 289k images waited to be embedded.
"""
from _store import scratch, vec_table
import itertools
import pytest

from pad import attrs
from pad import pipeline
from pad.pipeline import CPU, GPU, MIN_BATCH, _at_least, _count, step

CHEAP_SQL = "SELECT id FROM images WHERE clean_path IS NULL"
DEAR_SQL = ("SELECT id FROM images i WHERE NOT EXISTS"
            " (SELECT 1 FROM image_stats s WHERE s.image_id = i.id)")


@pytest.fixture
def sched(monkeypatch):
    """An in-memory store and two fake stages standing in for STAGES.

    The fakes report how many rows they actually found, capped at the chunk.
    Returning a full `n` unconditionally is what would hide a stale `_has_work`
    entry, so the fake has to be honest about running dry.
    """
    d = scratch()
    seen = []

    def runner(name, sql):
        def run(db, n):
            got = min(n, _count(db, sql))
            seen.append((name, got))
            return got
        return run

    stages = [("cheap", CPU, CHEAP_SQL, runner("cheap", CHEAP_SQL)),
              ("dear", CPU, DEAR_SQL, runner("dear", DEAR_SQL))]
    monkeypatch.setattr(pipeline, "STAGES", stages)
    monkeypatch.setattr(pipeline, "_has_work", set())
    monkeypatch.setattr(pipeline, "_empty", {})

    rows = itertools.count()          # `path` is unique; this is the token

    def add(n, cleaned):
        for i in range(n):
            d.execute(
                "INSERT INTO images (path, sha256, added_at, width, height, pixel_scale, n_colors, has_alpha, alpha_ratio, format, bytes, phash, dhash, clean_path) VALUES (?, 'x', now(), 8, 8, 1, 2, false, 0.0, 'PNG', 1, 0, 0, ?)",
                (f"/{len(seen)}-{i}-{cleaned}-{next(rows)}", "/c" if cleaned else None))
        d.commit()

    return d, stages, seen, add


def test_trickle_does_not_preempt_a_backlog(sched):
    d, stages, seen, add = sched
    add(500, cleaned=True)          # a big backlog for the expensive stage
    add(4, cleaned=False)           # ...and a trickle for the cheap one

    assert _at_least(d, stages[0][2], 1)
    assert not _at_least(d, stages[0][2], MIN_BATCH)
    assert step(d, chunk=256, skip_if_busy=False)[0] == "dear", seen
    assert seen[-1] == ("dear", 256), seen

    add(MIN_BATCH, cleaned=False)   # now the cheap stage is worth starting
    pipeline._empty.clear()         # ...noticed within EMPTY_TTL, not instantly
    assert step(d, chunk=256, skip_if_busy=False)[0] == "cheap", seen


def test_a_stage_that_pends_but_runs_nothing_does_not_starve_the_ones_below(sched):
    """`notpix` pended 251 orphan vectors its runner never takes, and step()
    returned its 0 every 3s for five hours while caption waited (2026-09-12)."""
    d, stages, seen, add = sched
    add(MIN_BATCH, cleaned=False)   # the cheap stage's query says it has work...
    add(500, cleaned=True)
    stages[0] = ("cheap", CPU, CHEAP_SQL, lambda db, n: 0)   # ...its runner disagrees
    assert step(d, chunk=256, skip_if_busy=False) == ("dear", 256), seen

    d.execute("INSERT INTO image_stats (image_id) SELECT id FROM images")
    d.commit()
    pipeline._has_work.clear()
    pipeline._empty.clear()
    got = step(d, chunk=256, skip_if_busy=False)
    # sleeps in loop() rather than spinning, and is not "idle", which would end `lanes`
    assert got is not None and got[0].startswith("error cheap"), got


def test_an_empty_stage_is_probed_once_and_a_short_one_still_drains(sched):
    """The negative memo is the expensive half - an empty stage cannot answer
    from an index, so it walks the corpus to say "none" (5.8s of the GPU lane's
    7.8s per step, docs/measured/bookkeeping.md § 10b). It remembers "fewer than n", keyed
    by n: step() probes at MIN_BATCH and then at 1, and a stage holding four
    rows answers no to the first and yes to the second, so one key per stage
    would strand the tail. Remembering only a *zero* was the other way to get
    it wrong - it left a stage parked below its floor re-probing every chunk
    forever (docs/measured/bookkeeping.md § 10c)."""
    d, stages, seen, add = sched

    assert not _at_least(d, CHEAP_SQL, 1, "cheap")
    assert pipeline._empty.get(("cheap", 1)), "a true zero was not remembered"
    add(500, cleaned=False)                     # ...which the memo now hides
    assert not _at_least(d, CHEAP_SQL, 1, "cheap")
    pipeline._empty.clear()                     # as EMPTY_TTL does on its own
    assert _at_least(d, CHEAP_SQL, 1, "cheap")

    d.execute("DELETE FROM images WHERE id > 4"); d.commit()
    pipeline._empty.clear()
    assert not _at_least(d, CHEAP_SQL, MIN_BATCH, "cheap")
    assert pipeline._empty.get(("cheap", MIN_BATCH)), "below-floor answer not kept"
    assert _at_least(d, CHEAP_SQL, 1, "cheap"), "a short stage was memoised empty"
    # ...and the expensive probe stays memoised while the tail drains
    assert not _at_least(d, CHEAP_SQL, MIN_BATCH, "cheap")


def test_tail_drains_to_idle(sched):
    """The `_has_work` memo must not outlive the work it was recorded for."""
    d, _, seen, add = sched
    add(500, cleaned=True)                          # a backlog for "dear"
    add(4, cleaned=False)                           # ...a trickle for "cheap"
    step(d, chunk=256, skip_if_busy=False)          # "dear" completes a full chunk
    assert "dear" in pipeline._has_work

    add(MIN_BATCH, cleaned=False)                   # "cheap" is now worth starting
    pipeline._empty.clear()                         # ...as EMPTY_TTL does: "cheap"
    step(d, chunk=256, skip_if_busy=False)          # answered short on the step above
    d.execute("INSERT INTO image_stats (image_id) SELECT id FROM images")   # dear: done
    d.commit()
    step(d, chunk=256, skip_if_busy=False)
    d.execute("UPDATE images SET clean_path='/c'")  # nothing left at all
    d.commit()
    # "dear" is trusted exactly once more, comes back with 0, clears its own
    # entry — and idle is reachable again.
    assert step(d, chunk=256, skip_if_busy=False) == ("dear", 0), seen
    assert not pipeline._has_work, pipeline._has_work
    assert step(d, chunk=256, skip_if_busy=False) is None, (seen, pipeline._has_work)


def test_a_lane_only_runs_its_own_stages(sched):
    """Otherwise the two lane threads would run the same chunk twice."""
    d, stages, _, add = sched
    add(500, cleaned=False)
    stages[1] = ("dear", GPU) + stages[1][2:]
    assert step(d, chunk=256, skip_if_busy=False, lane=GPU)[0] == "dear"
    assert step(d, chunk=256, skip_if_busy=False, lane=CPU)[0] == "cheap"
    assert step(d, chunk=256, skip_if_busy=False, lane=GPU)[0] == "dear"


def test_every_stage_query_is_valid_sql():
    """The real STAGES list, not a fake: a typo in a pending-work query would
    otherwise only surface when that stage's turn came, hours in."""
    d = scratch()
    pipeline.pending(d)          # creates the vec0 tables the queries reference
    for name, lane, sql, _ in pipeline.STAGES:
        assert lane in pipeline.LANES, name
        d.execute(f"SELECT count(*) FROM ({sql})")   # raises on a bad query


def test_a_swap_heavy_stage_waits_for_a_real_batch(monkeypatch):
    """align is fed by the stage below it, and each alternation costs a model
    swap. A trickle over MIN_BATCH must not preempt; a real backlog must."""
    ran = []
    stages = [("align", pipeline.GPU, "SELECT 1", lambda db, n: (ran.append("align"), 1)[1]),
              ("artist-focus", pipeline.GPU, "SELECT 1",
               lambda db, n: (ran.append("focus"), 1)[1])]
    monkeypatch.setattr(pipeline, "STAGES", stages)
    monkeypatch.setattr(pipeline, "_has_work", set())
    pending = {"align": 100, "artist-focus": 5000}
    # _at_least is what the floor is applied to; stub the counting under it
    monkeypatch.setattr(pipeline, "_at_least",
                        lambda db, sql, n, name=None: pending[name] >= n)
    pipeline.step(None, chunk=256, skip_if_busy=False)
    assert ran == ["focus"], "100 unscored rows must not buy a model swap"
    pending["align"] = 4000
    pipeline.step(None, chunk=256, skip_if_busy=False)
    assert ran == ["focus", "align"]


def test_the_llm_stages_are_not_blocked_by_their_own_server(monkeypatch):
    """llama-swap holding 9GB is what makes the card look busy, and focus/attrs
    are the stages talking to it. Gating them on the free card sleeps 60s
    waiting for the model they are about to ask for again."""
    ran = []
    stages = [("embed-image", pipeline.GPU, "SELECT 1",
               lambda db, n: (ran.append("embed"), 1)[1]),
              ("artist-focus", pipeline.GPU, "SELECT 1",
               lambda db, n: (ran.append("focus"), 1)[1])]
    monkeypatch.setattr(pipeline, "STAGES", stages)
    monkeypatch.setattr(pipeline, "_has_work", set())
    monkeypatch.setattr(pipeline, "_at_least", lambda db, sql, n, name=None: True)
    monkeypatch.setattr(pipeline.util, "vram_mb", lambda: 500)
    monkeypatch.setattr(pipeline.util, "ram_gb", lambda: 64)
    monkeypatch.setattr(attrs, "resident", lambda: True)
    monkeypatch.setattr(pipeline, "_llm_resident", False)   # loaded before a restart
    assert pipeline.step(None, chunk=256)[0] == "artist-focus"
    assert ran == ["focus"]
    # and with nothing but card-hungry stages left, it still waits
    monkeypatch.setattr(pipeline, "STAGES", stages[:1])
    assert pipeline.step(None, chunk=256) == ("waiting-for-gpu", 0)
    # ...but `--serial` holds every lane in one list, and a busy card is no
    # reason to park the stages that never touch it
    monkeypatch.setattr(pipeline, "STAGES", stages[:1] + [
        ("clean", pipeline.CPU, "SELECT 1", lambda db, n: (ran.append("clean"), 1)[1])])
    assert pipeline.step(None, chunk=256)[0] == "clean"


def test_our_own_llm_on_the_card_is_evicted_for_a_stage_above_it(monkeypatch):
    """TODO entry 62: the model focus/attrs loaded made the card read busy, which
    hid embed-image, so `_evict_llm` never ran and the lane stayed on attrs for
    13 hours while the captioners' gate starved."""
    ran, unloads = [], []
    stages = [("embed-image", pipeline.GPU, "SELECT 1",
               lambda db, n: (ran.append("embed"), 1)[1]),
              ("attrs", pipeline.GPU, "SELECT 1", lambda db, n: (ran.append("attrs"), 1)[1])]
    monkeypatch.setattr(pipeline, "STAGES", stages)
    monkeypatch.setattr(pipeline, "_has_work", set())
    monkeypatch.setattr(pipeline, "_at_least", lambda db, sql, n, name=None: True)
    monkeypatch.setattr(pipeline.util, "vram_mb", lambda: 500)
    monkeypatch.setattr(pipeline.util, "ram_gb", lambda: 64)
    monkeypatch.setattr(pipeline, "_llm_resident", True)
    monkeypatch.setattr(attrs, "unload", lambda: unloads.append(1))
    assert pipeline.step(None, chunk=256)[0] == "embed-image"
    assert ran == ["embed"] and unloads == [1] and not pipeline._llm_resident


def test_the_cpu_lanes_take_turns_and_the_gpu_lane_does_not(monkeypatch):
    """Cheap-first starves a lane whose cheapest stage is fed forever: `stats`
    held the measure lane while `pixels` reached 507,631 pending having never
    run. The GPU lane keeps strict priority, where alternating is a model swap."""
    ran = []

    def stage(name, lane):
        return (name, lane, "SELECT 1", lambda db, n: (ran.append(name), 1)[1])

    monkeypatch.setattr(pipeline, "STAGES", [
        stage("stats", pipeline.MEASURE), stage("sign", pipeline.MEASURE),
        stage("pixels", pipeline.MEASURE),
        stage("embed-image", pipeline.GPU), stage("medium", pipeline.GPU)])
    monkeypatch.setattr(pipeline, "_has_work", set())
    monkeypatch.setattr(pipeline, "_turn", {})
    monkeypatch.setattr(pipeline, "_at_least", lambda db, sql, n, name=None: True)
    for _ in range(4):
        pipeline.step(None, chunk=256, skip_if_busy=False, lane=pipeline.MEASURE)
    assert ran == ["stats", "sign", "pixels", "stats"]
    ran.clear()
    for _ in range(3):
        pipeline.step(None, chunk=256, skip_if_busy=False, lane=pipeline.GPU)
    assert ran == ["embed-image"] * 3


def test_a_dead_endpoint_gives_the_lane_back_after_eight_rows():
    """`_drain` must not spend a whole chunk on an outage.

    Every failing row of `attrs` costs ~124s (ask() waits out llama-swap's
    load window before it raises), so the end-of-chunk guard alone was nine
    hours of a blocked GPU lane. Measured 2026-09-02: the lane logged nothing
    for 90 minutes while embed and both captioners sat pending on 351 rows.
    """
    import pytest
    from pad import pipeline

    seen = []

    def rows(errs):
        for i, err in enumerate(errs):
            seen.append(i)
            yield i, None if err else "written", RuntimeError("down") if err else None

    with pytest.raises(RuntimeError):
        pipeline._drain(rows([True] * 256))
    assert len(seen) == 8, seen

    # one success anywhere resets the run, and a mixed chunk still completes
    seen.clear()
    assert pipeline._drain(rows([True] * 7 + [False] + [True] * 7 + [False])) == 2
    assert len(seen) == 16

    # ...but an earlier success must not buy the outage a whole chunk. focus
    # answers a text under FOCUS_MIN without calling the model, so requiring
    # "nothing written yet" here meant the guard never fired at all.
    seen.clear()
    with pytest.raises(RuntimeError):
        pipeline._drain(rows([False] + [True] * 256))
    assert len(seen) == 9, seen


def test_every_stage_runs_on_the_rows_it_says_are_pending():
    """A stage's pending query and the rows its runner picks are one set.

    They are written twice - once in STAGES, once in the module that does the
    work - and they had drifted: `attrs.focus` selected on `artist_text IS NULL`
    alone while the stage was scheduled on "...and it has a caption and no
    facets yet", and `groups.run` cut sheets with no embedding while the stage
    claimed to wait for one. A stage scheduled on one set and working another is
    not resumable, it is just busy.
    """
    d = scratch()
    vec_table(d, "emb_image", 4)
    sql = dict((name, s) for name, _, s, _ in pipeline.STAGES)
    assert pipeline.SPLIT_READY in sql["split"]
    assert pipeline.FOCUS_READY in sql["artist-focus"]
    # and the runners' own queries accept them. `artist_text` is on image_side
    # now, which is what the runner joins.
    for where, extra in ((pipeline.SPLIT_READY, "sheet IS NULL"),
                         (pipeline.FOCUS_READY, "NOT EXISTS (SELECT 1 FROM"
                          " image_side s WHERE s.image_id = i.id"
                          " AND s.artist_text IS NOT NULL)")):
        d.execute(f"SELECT id FROM images i WHERE ({where}) AND {extra}").fetchall()
    # the gate is in both the captioners' pending sets and the rows they run on
    for name in ("caption-florence2", "caption-wd-tagger"):
        assert pipeline.GATE in sql[name], name
    d.execute(f"SELECT id FROM images i WHERE ({pipeline.CLEANED} AND {pipeline.GATE})"
              f" ORDER BY {pipeline.BY_PIXEL.format('i.id')}").fetchall()


def test_evict_llm_only_for_stages_that_want_the_card(monkeypatch):
    """TODO entry 20: the unload fires once, and not on the way to another LLM stage."""
    calls = []
    monkeypatch.setattr(pipeline, "_llm_resident", True)
    monkeypatch.setattr(attrs, "unload", lambda: calls.append(1))

    pipeline._evict_llm(pipeline.GPU, "attrs")          # same resident model
    pipeline._evict_llm(pipeline.CPU, "clean")          # not the card at all
    assert calls == [] and pipeline._llm_resident

    pipeline._evict_llm(pipeline.GPU, "embed-image")    # wants the 12GB
    pipeline._evict_llm(pipeline.GPU, "align")          # already gone
    assert calls == [1] and not pipeline._llm_resident


def test_every_runner_works_suspected_duplicates_last():
    """TODO entry 16's mechanism has no chokepoint: STAGES' SQL is count-only
    and each runner does its own SELECT, so the ordering is one clause written
    into every one of them - and one that is left out is a stage quietly
    captioning a restored duplicate ahead of an original. A source walk, so it
    costs nothing and runs offline."""
    import inspect

    from pad import align, caption, clean, embed, groups, neighbors, pixels
    from pad import bg, medium, notpix, reject, variants
    from pad import dupes as dupes_mod
    from pad import suspects

    # `outliers.run` is gone: its measure half merged into `pixels.run`, which
    # is the `measure` stage (redesign § 8).
    runners = (clean.run, variants.fill, pixels.run,
               embed.run_images, groups.run, notpix.run, medium.run, caption.run, align.pending,
               embed.run_texts, attrs.focus, neighbors.flagged, attrs.run,
               dupes_mod.arrive, suspects.tiers, reject.run, bg.scene_run)
    missing = [f"{f.__module__}.{f.__name__}" for f in runners
               if not any(k in (src := inspect.getsource(f))
                          for k in ("dupes.last(", "dupes.first("))
               and not (f.__module__ == "pad.dupes"
                        and ("{last()}" in src or "first(" in src))]
    assert not missing, missing
    # ...and it is still SQL once interpolated into the stage queries it orders
    d = scratch()
    from pad import dupes
    d.execute(f"SELECT id FROM images i ORDER BY {dupes.last()}").fetchall()
    for limit in (None, 5):
        d.execute(dupes.first("SELECT id FROM images i", "true", limit)).fetchall()


def test_the_gate_lets_through_only_what_passes_every_check():
    """medium and the arrival check, each able to hold an image back on its
    own, a person's answer outranking the model, and the suspects tier holding
    nothing: a live row has already survived the `reject` stage (pg.GATE)."""
    from pad import suspects

    d = scratch()
    for i in range(1, 7):
        d.execute("INSERT INTO images (id, path, sha256, source, added_at, width, height, pixel_scale, n_colors, has_alpha, alpha_ratio, format, bytes, phash, dhash) VALUES (?, ?, ?, 't', now(), 8, 8, 1, 2, false, 0.0, 'PNG', 1, 0, 0)",
                  (i, f"/x/{i}.png", str(i)))
    # three columns on the core now, not three correlated subqueries over
    # `image_probes`: the gate three GPU stages share was an anti-join per
    # stage per call (redesign § 14dw).
    probes = {1: (0.9, "train", True),       # passes
              2: (0.01, "train", True),      # medium holds it
              3: (0.9, "reject", True),      # suspects no longer holds it
              4: (0.9, "train", False),      # not checked for duplicates yet
              5: (0.01, "kept", True),       # a person said pixel art
              6: (0.9, "unscored", True)}    # a suspected duplicate
    for i, (p, tier, arrived) in probes.items():
        d.execute("UPDATE images SET pix_conf=?, tier=?,"
                  " arrival_at = CASE WHEN ? THEN now() END WHERE id=?",
                  (p, tier, arrived, i))
    d.execute("UPDATE images SET human_medium = 'pixel art' WHERE id = 5")
    d.execute("INSERT INTO dupe_edges (a_id, b_id, origin, cos, at)"
              " VALUES (6, 1, 'arrival', 0.999, now())")   # 6 is the suspect
    got = [i for i, in d.execute(f"SELECT id FROM images i WHERE {pipeline.GATE} ORDER BY id")]
    assert got == [1, 3, 5], got
    assert suspects.tier_of(0.1, True, False, 0.95, 0.17) == "train"
    assert suspects.tier_of(0.5, True, False, 0.95, 0.17) == "middle"
    assert suspects.tier_of(0.99, True, True, 0.95, 0.17) == "kept"
    assert suspects.tier_of(-1, True, False, 0.95, 0.17) == "unscored"


def test_a_stage_runs_when_it_fits_and_not_otherwise(monkeypatch):
    """One reserve for the whole lane parked the 2.4 GB tagger behind a
    stranger's 4 GB and let the 8.4 GB captioner start into an OOM. Each stage
    is asked against its own need, and the LLM's 9 GB only against a card that
    does not already hold it."""
    monkeypatch.setattr(pipeline, "_llm_resident", False)
    monkeypatch.setattr(attrs, "resident", lambda: False)
    monkeypatch.setattr(pipeline.util, "ram_gb", lambda: 64)
    monkeypatch.setattr(pipeline.util, "vram_mb", lambda: 3000)
    assert pipeline.fits("caption-wd-tagger") and pipeline.fits("clean")
    assert not pipeline.fits("embed-image") and not pipeline.fits("attrs")
    monkeypatch.setattr(pipeline.util, "vram_mb", lambda: 12000)
    assert pipeline.fits("attrs") and pipeline.fits("neighbours")
    monkeypatch.setattr(pipeline.util, "ram_gb", lambda: 12)
    assert not pipeline.fits("neighbours") and pipeline.fits("embed-image")


def test_imap_keeps_order_and_runs_no_more_than_there_is_room_for(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import os
    import threading
    import time
    from pad import util
    live, peak, lock = [0], [0], threading.Lock()

    def job(x):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.01)
        with lock:
            live[0] -= 1
        return x * 2

    with ThreadPoolExecutor(8) as ex:
        monkeypatch.setattr(util, "pool", lambda: ex)
        monkeypatch.setattr(util, "WORKERS", 8)
        monkeypatch.setattr(util, "ram_gb", lambda: 64)
        monkeypatch.setattr(util, "cores", lambda: 6)
        assert list(util.imap(job, range(40), chunksize=3)) == [x * 2 for x in range(40)]
        assert 2 <= peak[0] <= 6
        # a full machine stops at half the pool, and only RAM takes it lower
        peak[0] = 0
        monkeypatch.setattr(util, "cores", lambda: 2)
        assert len(list(util.imap(job, range(40)))) == 40 and peak[0] <= 4
        peak[0] = 0
        monkeypatch.setattr(util, "ram_gb", lambda: 1.2)
        assert len(list(util.imap(job, range(40)))) == 40 and peak[0] <= 2
    assert 2 <= util.cores() <= (os.cpu_count() or 2) and util.ram_gb() > 0
