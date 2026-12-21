"""The job queue (pad/gen/jobs.py) on a fake card: ordering, one card job, preemption, gates, pipeline, adoption."""
import json

import pytest

from pad.gen import jobs as J


class Proc:
    def __init__(self, card, name):
        self.card, self.name = card, name

    def poll(self):
        return None if self.name in self.card.active else 0


class Card:
    def __init__(self):
        self.active, self.pipe, self.started, self.mem, self.stopped = set(), False, [], 64.0, []

    def active_jobs(self): return set(self.active)
    def pipeline_active(self): return self.pipe
    def stop_pipeline(self): self.pipe = False
    def start_pipeline(self): self.pipe = True
    def stop_job(self, name): self.active.discard(name); self.stopped.append(name)
    def mem_avail_gb(self): return self.mem
    def commit(self): return "abc"

    def launch(self, job, rc_file):
        self.active.add(job.name); self.started.append(job.name); self.rc = rc_file
        return Proc(self, job.name)

    def end(self, r, name, rc=0):
        (r.root / "state" / f"{name}.rc").write_text(str(rc)); self.active.discard(name)


@pytest.fixture
def q(tmp_path):
    card = Card()
    r = J.Runner(tmp_path / "jobs", card)

    def add(**kw):
        kw = {"cmd": "true", **kw}
        lines = [f"{k} = {json.dumps(v)}" for k, v in kw.items() if k != "gates"]
        for g in kw.get("gates", ()):
            lines.append("[[gates]]"); lines += [f"{k} = {json.dumps(v)}" for k, v in g.items()]
        (r.root / "queue" / f"{kw['name']}.toml").write_text("\n".join(lines) + "\n")
    return r, card, add, tmp_path


def status(r, n): return r.state(n)["status"]


def test_priority_order_one_card_job_and_the_pipeline(q):
    r, card, add, _ = q
    card.pipe = True
    add(name="low", priority=1); add(name="high", priority=9)
    r.tick()
    assert card.started == ["high"] and not card.pipe  # the pipeline is stopped before the card job
    r.tick()
    assert card.started == ["high"]  # never two card jobs
    card.end(r, "high"); r.tick()
    assert status(r, "high") == "done" and card.started == ["high", "low"]
    card.end(r, "low"); r.tick()
    assert status(r, "low") == "done" and card.pipe  # nothing left: the pipeline is back


def test_a_foreign_card_job_blocks_the_lane(q):
    r, card, add, _ = q
    card.active.add("mapT1")  # started by hand before the cutover
    add(name="a"); r.tick()
    assert card.started == []
    card.active.discard("mapT1"); r.tick()
    assert card.started == ["a"]


def test_preemption_pauses_through_the_stop_file_and_resumes(q):
    r, card, add, tmp = q
    out = tmp / "b"
    add(name="b", priority=1, out=str(out), preemptible=True); r.tick()
    add(name="x", priority=5); r.tick()
    assert (out / "stop").exists() and r.state("b")["stop_requested"]
    (out / "stop").unlink(); card.end(r, "b")  # the harness saw it: saved, deleted it, exited 0
    r.tick()
    assert status(r, "b") == "paused" and card.started == ["b", "x"]
    card.end(r, "x"); r.tick()
    assert card.started == ["b", "x", "b"] and r.state("b")["runs"] == 2


def test_a_pause_stops_the_steps_after_the_training(q):
    r, card, add, tmp = q
    out = tmp / "b"
    add(name="b", priority=1, out=str(out), preemptible=True); r.tick()
    add(name="x", priority=5); r.tick()
    (out / "stop").unlink()  # the harness saved and returned; the script went on to its read
    r.tick()
    assert card.stopped == ["b"] and status(r, "b") == "paused" and card.started == ["b", "x"]


def test_a_job_that_ends_before_its_pause_is_done(q):
    r, card, add, tmp = q
    add(name="b", priority=1, out=str(tmp / "b"), preemptible=True); r.tick()
    add(name="x", priority=5); r.tick()
    card.end(r, "b"); r.tick()  # the stop file is still there: it finished on its own
    assert status(r, "b") == "done" and not (tmp / "b" / "stop").exists()


def test_failures_skip_dependants_and_a_killed_scope_fails(q):
    r, card, add, _ = q
    add(name="a"); add(name="b", after=["a"]); r.tick()
    card.active.discard("a"); r.tick()  # no rc file: killed
    assert status(r, "a") == "failed" and status(r, "b") == "skipped"


def test_gates_read_metrics_jsonl(q):
    r, card, add, tmp = q
    m = tmp / "m.jsonl"
    add(name="a")
    add(name="s100", after=["a"], gates=[{"metrics": str(m), "key": "dino_fd32", "max": 8.3, "tag": "s0"}])
    add(name="t100", after=["a"], gates=[{"metrics": str(m), "key": "dino_fd32", "max": 6.0, "tag": "s0"}])
    r.tick()
    m.write_text(json.dumps({"tag": "s0", "metrics": {"dino_fd32": 7.0}}) + "\n")
    card.end(r, "a"); r.tick()
    assert status(r, "t100") == "skipped" and card.started[-1] == "s100"


def test_gates_read_a_flat_probe_jsonl(q):
    r, card, add, tmp = q
    m = tmp / "probe.jsonl"
    add(name="a")
    add(name="go", after=["a"], gates=[{"metrics": str(m), "key": "held", "max": 2.315}])
    r.tick()
    m.write_text("".join(json.dumps({"train_min": t, "held": h}) + "\n" for t, h in [(5150, 2.33), (5160, 2.31)]))
    card.end(r, "a"); r.tick()
    assert card.started[-1] == "go"


def test_eval_events_and_init_copy(q):
    r, card, add, tmp = q
    out = tmp / "run"
    (tmp / "parent.pt").write_text("w")
    add(name="run", out=str(out), init=str(tmp / "parent.pt")); r.tick()
    assert (out / "last.pt").read_text() == "w"
    with open(out / "metrics.jsonl", "a") as f:
        f.write(json.dumps({"step": 9, "tag": "", "metrics": {"fd": 1.5}, "new_best": [], "stale": 2}) + "\n")
    r.tick()
    ev = (r.root / "events.log").read_text()
    assert "run stall step 9 fd 1.5 new_best - stale 2" in ev


def test_hold_release_and_cpu_ram_check(q):
    r, card, add, _ = q
    add(name="c", lane="cpu", mem_gb=60); r.tick()
    assert card.started == []  # 64 GB free is not 60 + slack
    card.mem = 90; r.tick()
    assert card.started == ["c"]
    add(name="g"); r.hold("g"); r.tick()
    assert "g" not in card.started
    r.release("g"); r.tick()
    assert status(r, "g") == "running"


def test_bad_specs_are_refused():
    for d in ({"name": "a b", "cmd": "x"}, {"name": "a"}, {"name": "a", "cmd": "x", "colour": 1},
              {"name": "a", "cmd": "x", "preemptible": True}, {"name": "a", "cmd": "x", "gates": [{"metrics": "m", "key": "k"}]}):
        with pytest.raises(ValueError):
            J.parse(d)
