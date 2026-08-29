"""The scheduler's one rule: cheap first, but only in worthwhile batches.

A trickle into a cheap stage must not preempt a large backlog in an expensive
one — that is what pinned the real pipeline to `clean` for 387 of 400
consecutive chunks while 289k images waited to be embedded.
"""
import pytest

from pad import db as dbmod
from pad import pipeline
from pad.pipeline import CPU, GPU, MIN_BATCH, _at_least, _count, step

CHEAP_SQL = "SELECT id FROM images WHERE clean_path IS NULL"
DEAR_SQL = ("SELECT id FROM images i WHERE NOT EXISTS"
            " (SELECT 1 FROM stats s WHERE s.image_id = i.id)")


@pytest.fixture
def sched(monkeypatch):
    """An in-memory store and two fake stages standing in for STAGES.

    The fakes report how many rows they actually found, capped at the chunk.
    Returning a full `n` unconditionally is what would hide a stale `_has_work`
    entry, so the fake has to be honest about running dry.
    """
    d = dbmod.connect(":memory:")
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

    def add(n, cleaned):
        for i in range(n):
            d.execute(
                "INSERT INTO images (path, sha256, added_at, width, height, pixel_scale,"
                " n_colors, palette, has_alpha, alpha_ratio, format, bytes, phash, dhash,"
                " clean_path) VALUES (?,'x',0,8,8,1,2,'[]',0,0.0,'PNG',1,0,0,?)",
                (f"/{len(seen)}-{i}-{cleaned}-{d.total_changes}", "/c" if cleaned else None))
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
    assert step(d, chunk=256, skip_if_busy=False)[0] == "cheap", seen


def test_tail_drains_to_idle(sched):
    """The `_has_work` memo must not outlive the work it was recorded for."""
    d, _, seen, add = sched
    add(500, cleaned=True)                          # a backlog for "dear"
    add(4, cleaned=False)                           # ...a trickle for "cheap"
    step(d, chunk=256, skip_if_busy=False)          # "dear" completes a full chunk
    assert "dear" in pipeline._has_work

    add(MIN_BATCH, cleaned=False)                   # "cheap" is now worth starting
    step(d, chunk=256, skip_if_busy=False)
    d.execute("INSERT INTO stats (image_id) SELECT id FROM images")   # dear: done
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
    d = dbmod.connect(":memory:")
    pipeline.pending(d)          # creates the vec0 tables the queries reference
    for name, lane, sql, _ in pipeline.STAGES:
        assert lane in (CPU, GPU), name
        d.execute(f"SELECT count(*) FROM ({sql})")   # raises on a bad query
