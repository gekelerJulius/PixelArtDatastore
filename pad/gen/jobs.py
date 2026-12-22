"""The one queue for card and CPU work (owner 2026-11-22), so a run is a spec in a queue, not a one-off launcher script.

A job is a TOML file in scratchpad/jobs/queue/ (`add` validates and copies it there; edit it in place to reorder):

    name = "deep1"                      # also the scope pad-job-<name> and the log logs/pad-job-<name>.log
    cmd = "scratchpad/queue_deep1.sh"   # a shell command, run from the repo root with PYTHONPATH unset
    lane = "gpu"                        # gpu: one at a time, pipeline down; cpu: cores 8-19, CUDA hidden, a RAM check
    priority = 50                       # higher first; a higher one preempts a running preemptible gpu job
    out = "scratchpad/deep1"            # the harness dir: its stop file pauses the job, its metrics.jsonl gives events
    preemptible = true                  # a pause: the harness stop file saves last.pt, then the scope stops; a rerun resumes
    init = "scratchpad/linksrp3/best.pt"  # copied to out/last.pt when that is missing (a fork)
    after = ["mapT1"]                   # runs once these are done; a failed or skipped one skips it
    gates = [{metrics = "scratchpad/x/metrics.jsonl", tag = "s512_T1.0", key = "dino_fd32", max = 8.3}]
                                        # (or a harness probe.jsonl, whose lines are flat: key = "held")
    mem_gb = 48                         # the scope's MemoryMax; a cpu job also waits for that much MemAvailable
    est_min = 150                       # for the ETA in `ls`
    note = "what it tells us"

The runner (`start` puts it in its own scope, pad-jobs) ticks every 20 s and owns every decision: never two card jobs (a
pad-job-* scope it did not start counts as one), the pipeline stopped while card work waits and restarted when none is
left, preemption by priority, and an event line in scratchpad/jobs/events.log for each start, pause, end, eval (from
metrics.jsonl, with the stall rule's new_best/stale) and skip. `wait` blocks on that file, for watchers. State is files
(state/<name>.json, <name>.rc written by the job's own shell), so a runner restart adopts running jobs.

  .venv/bin/python -m pad.gen.jobs add spec.toml | ls | start | hold NAME | release NAME | cancel NAME | retry NAME
  .venv/bin/python -m pad.gen.jobs wait [--name N] [--what start,pause,done,failed,eval,skip,stall]"""
import argparse
import dataclasses
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JOBS = ROOT / "scratchpad" / "jobs"
TICK_S = 20
RAM_SLACK_GB = 8      # a cpu job starts only with its mem_gb plus this free (a side job once OOM-killed a trainer)
CPU_SLOTS = 1
CPU_CORES = "8-19"    # cores 0-7 feed the card's data loaders (docs/rules/gpu.md)


@dataclasses.dataclass(frozen=True)
class Gate:
    metrics: str
    key: str
    tag: str | None = None
    max: float | None = None
    min: float | None = None


@dataclasses.dataclass(frozen=True)
class Job:
    name: str
    cmd: str
    lane: str = "gpu"
    priority: int = 0
    out: str = ""
    preemptible: bool = False
    init: str = ""
    after: tuple = ()
    gates: tuple = ()
    mem_gb: int = 48
    est_min: int = 0
    note: str = ""


def parse(d, where="spec"):
    """a dict -> Job; unknown or missing keys and bad values stop it here, not hours later on the card"""
    fields = {f.name for f in dataclasses.fields(Job)}
    if bad := set(d) - fields:
        raise ValueError(f"{where}: unknown keys {sorted(bad)}")
    if not {"name", "cmd"} <= set(d):
        raise ValueError(f"{where}: needs name and cmd")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", d["name"]):
        raise ValueError(f"{where}: name {d['name']!r} must be [A-Za-z0-9_-] (it names a scope)")
    if d.get("lane", "gpu") not in ("gpu", "cpu"):
        raise ValueError(f"{where}: lane is gpu or cpu")
    if d.get("preemptible") and not d.get("out"):
        raise ValueError(f"{where}: a preemptible job needs out (the harness dir its stop file goes in)")
    gfields = {f.name for f in dataclasses.fields(Gate)}
    for g in d.get("gates", ()):
        if set(g) - gfields or not {"metrics", "key"} <= set(g) or ("max" not in g and "min" not in g):
            raise ValueError(f"{where}: a gate is {{metrics, key, max and/or min, tag?}}, got {g}")
    return Job(**{**d, "after": tuple(d.get("after", ())), "gates": tuple(Gate(**g) for g in d.get("gates", ()))})


def last_metrics(path, tag=None):
    """the last eval line of a metrics.jsonl (optionally with this tag), or a metrics.json; None when there is none.
    A line with no "metrics" is read as it stands: the harness's probe.jsonl, the held CE every 10 train-min, so a run
    can be gated on its cheap tier at a set train time without an eval there"""
    p = ROOT / path
    if not p.exists():
        return None
    if p.suffix != ".jsonl":
        return json.loads(p.read_text())
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    rows = [r for r in rows if tag is None or r.get("tag") == tag]
    return rows[-1].get("metrics", rows[-1]) if rows else None


def gate_ok(g):
    """-> True, False, or None while its metrics do not exist yet"""
    m = last_metrics(g.metrics, g.tag)
    if m is None or g.key not in m:
        return None
    v = m[g.key]
    return (g.max is None or v <= g.max) and (g.min is None or v >= g.min)


class Card:
    """everything the runner does to the machine; the tests swap it for a fake"""

    def active_jobs(self):
        r = subprocess.run(["systemctl", "--user", "list-units", "pad-job-*", "--state=active", "--no-legend", "--plain"],
                           capture_output=True, text=True)
        return {ln.split()[0].removeprefix("pad-job-").removesuffix(".scope") for ln in r.stdout.splitlines() if ln.strip()}

    def pipeline_active(self):
        return subprocess.run(["systemctl", "--user", "is-active", "--quiet", "pad-pipeline.scope"]).returncode == 0

    def stop_pipeline(self):
        subprocess.run(["systemctl", "--user", "stop", "pad-pipeline.scope"])

    def stop_job(self, name):
        subprocess.run(["systemctl", "--user", "stop", f"pad-job-{name}.scope"])

    def start_pipeline(self):
        subprocess.run([str(ROOT / "run-all.sh")], cwd=ROOT)

    def mem_avail_gb(self):
        return next(int(x.split()[1]) for x in open("/proc/meminfo") if x.startswith("MemAvailable")) / 2 ** 20

    def commit(self):
        r = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True, text=True)
        return r.stdout.strip()

    def launch(self, job, rc_file):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # as gpu-job.sh: 12 GB has no slack for fragmentation
        sh = f"cd {ROOT} && {{ {job.cmd}\n}}; echo $? > {rc_file}"
        argv = ["bash", "-c", sh]
        if job.lane == "cpu":
            env.update(CUDA_VISIBLE_DEVICES="", PAD_DEVICE="cpu")
            argv = ["taskset", "-c", CPU_CORES] + argv
        os.makedirs(ROOT / "logs", exist_ok=True)
        log = open(ROOT / "logs" / f"pad-job-{job.name}.log", "a")
        # a scope of its own, as gpu-job.sh: the job outlives this runner, and MemoryMax caps it, not the desktop
        return subprocess.Popen(["systemd-run", "--user", "--scope", "--expand-environment=no", "-u", f"pad-job-{job.name}", "--collect",
                                 "-p", f"MemoryMax={job.mem_gb}G", "-p", "MemorySwapMax=0", *argv],
                                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)


class Runner:
    def __init__(self, root=JOBS, card=None, pipeline=True):
        self.root, self.card, self.pipeline = Path(root), card or Card(), pipeline
        for d in ("queue", "state"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.procs, self.bad = {}, set()

    # --- files
    def specs(self):
        out = {}
        for p in sorted((self.root / "queue").glob("*.toml"), key=lambda p: p.stat().st_mtime):
            try:
                j = parse(tomllib.loads(p.read_text()), p.name)
                if j.name != p.stem:
                    raise ValueError(f"{p.name}: name {j.name!r} differs from the file name")
                out[j.name] = j
            except (ValueError, tomllib.TOMLDecodeError) as e:
                if p.name not in self.bad:
                    self.bad.add(p.name); self.event(p.stem, "bad", str(e))
        return out

    def state(self, name):
        p = self.root / "state" / f"{name}.json"
        return json.loads(p.read_text()) if p.exists() else {"status": "queued"}

    def put(self, name, **kw):
        s = {**self.state(name), **kw}
        p = self.root / "state" / f"{name}.json"
        p.with_suffix(".tmp").write_text(json.dumps(s, indent=1)); os.replace(p.with_suffix(".tmp"), p)
        return s

    def event(self, name, what, detail=""):
        line = f"{datetime.datetime.now().isoformat(timespec='seconds')} {name} {what} {detail}".rstrip()
        with open(self.root / "events.log", "a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    def rc_file(self, name):
        return self.root / "state" / f"{name}.rc"

    # --- one decision round
    def tick(self):
        specs = self.specs()
        active = self.card.active_jobs()
        for p in list(self.procs.values()):
            p.poll()  # reap
        for n, j in specs.items():
            s = self.state(n)
            if s["status"] == "running":
                self.finish_if_ended(j, s, active)
            if j.out:
                self.eval_events(j)
        self.skip_dead(specs)
        for lane in ("gpu", "cpu"):
            self.schedule(lane, specs, active)

    def finish_if_ended(self, j, s, active):
        rc_p = self.rc_file(j.name)
        stop = ROOT / j.out / "stop" if j.out else None
        # the harness deletes the stop file once last.pt is saved. The pause is the whole job: a step after the training
        # in its script (a read) would otherwise run on a part-trained net and hold the card (bmerge2, 2026-11-26)
        saved = bool(s.get("stop_requested")) and stop is not None and not stop.exists()
        if saved and not rc_p.exists():
            self.card.stop_job(j.name)
        if rc_p.exists():
            rc = int(rc_p.read_text().strip() or -1); rc_p.unlink()
        elif not saved and (j.name in active or (j.name in self.procs and self.procs[j.name].poll() is None)):
            return
        else:
            rc = None  # the scope ended without the shell's rc: killed (OOM, a stop from outside, or the pause above)
        self.procs.pop(j.name, None)
        if saved:
            st = "cancelled" if s.get("cancel") else "held" if s.get("hold") else "paused"
            self.put(j.name, status=st, ended=time.time(), rc=rc, stop_requested=False)
            self.event(j.name, "pause" if st == "paused" else st, "resumes when the card frees" if st == "paused" else "")
        elif rc == 0 and s.get("stop_requested"):  # it ended on its own before it saw the stop file
            stop.unlink(); self.put(j.name, status="done", ended=time.time(), rc=0, stop_requested=False)
            self.event(j.name, "done", "rc 0 (ended before the pause)")
        elif rc == 0:
            self.put(j.name, status="done", ended=time.time(), rc=0)
            self.event(j.name, "done", "rc 0")
        else:
            st = "cancelled" if s.get("cancel") else "failed"
            self.put(j.name, status=st, ended=time.time(), rc=rc, stop_requested=False)
            self.event(j.name, st, f"rc {rc}; log logs/pad-job-{j.name}.log")

    def eval_events(self, j):
        p = ROOT / j.out / "metrics.jsonl"
        rows = p.read_text().splitlines() if p.exists() else []
        seen = self.state(j.name).get("evals_seen")
        if seen is None:  # a job from before this runner looked: older lines are history, not news
            self.put(j.name, evals_seen=len(rows)); return
        for ln in rows[seen:]:
            r = json.loads(ln)
            m = " ".join(f"{k} {v:.4g}" for k, v in r["metrics"].items())
            extra = f" new_best {','.join(r['new_best']) or '-'} stale {r['stale']}" if "stale" in r else ""
            self.event(j.name, "stall" if r.get("stale", 0) >= 2 else "eval",
                       f"step {r['step']} {r.get('tag') or ''} {m}{extra}".replace("  ", " "))
        if len(rows) > seen:
            self.put(j.name, evals_seen=len(rows))

    def skip_dead(self, specs):
        for n, j in specs.items():
            if self.state(n)["status"] != "queued":
                continue
            for a in j.after:
                if self.state(a)["status"] in ("failed", "skipped", "cancelled"):
                    self.put(n, status="skipped"); self.event(n, "skip", f"{a} did not finish"); break

    def runnable(self, j):
        s = self.state(j.name)
        if s["status"] not in ("queued", "paused") or any(self.state(a)["status"] != "done" for a in j.after):
            return False
        for g in j.gates:
            ok = gate_ok(g)
            if ok is None:
                if j.after:  # its inputs are done and the number is still missing: it will never come
                    self.put(j.name, status="skipped"); self.event(j.name, "skip", f"gate {g.key}: no metrics in {g.metrics}")
                return False
            if not ok:
                self.put(j.name, status="skipped")
                self.event(j.name, "skip", f"gate {g.key} {last_metrics(g.metrics, g.tag)[g.key]:.4g} not within "
                                           f"[{g.min}, {g.max}]")
                return False
        return True

    def schedule(self, lane, specs, active):
        mine = [j for j in specs.values() if j.lane == lane]
        running = [j for j in mine if self.state(j.name)["status"] == "running"]
        ready = sorted((j for j in mine if self.runnable(j)), key=lambda j: -j.priority)
        if lane == "gpu":
            foreign = active - set(specs)
            if running:
                r = running[0]
                if ready and ready[0].priority > r.priority and r.preemptible and not self.state(r.name).get("stop_requested"):
                    (ROOT / r.out / "stop").touch()
                    self.put(r.name, stop_requested=True)
                    self.event(r.name, "preempt", f"for {ready[0].name} (priority {ready[0].priority} > {r.priority})")
                return
            if foreign:
                return  # a card job this runner did not start, e.g. from before the cutover
            if ready:
                if self.card.pipeline_active():
                    self.card.stop_pipeline(); self.event("pipeline", "stop", f"for {ready[0].name}")
                self.start(ready[0])
            elif self.pipeline and not any(self.state(j.name)["status"] in ("queued", "paused") for j in mine) \
                    and not self.card.pipeline_active():
                self.card.start_pipeline(); self.event("pipeline", "start", "no card work queued")
        else:
            for j in ready[:max(0, CPU_SLOTS - len(running))]:
                if self.card.mem_avail_gb() < j.mem_gb + RAM_SLACK_GB:
                    return
                self.start(j)

    def start(self, j):
        if j.out:
            out = ROOT / j.out
            out.mkdir(parents=True, exist_ok=True)
            (out / "stop").unlink(missing_ok=True)  # a stale stop file would end the run at its first step
            if j.init and not (out / "last.pt").exists():
                shutil.copy(ROOT / j.init, out / "last.pt")
        self.rc_file(j.name).unlink(missing_ok=True)
        resumed = self.state(j.name)["status"] == "paused"
        self.procs[j.name] = self.card.launch(j, self.rc_file(j.name))
        s = self.state(j.name)
        m = ROOT / j.out / "metrics.jsonl" if j.out else None
        self.put(j.name, status="running", started=time.time(), commit=self.card.commit(), stop_requested=False,
                 runs=s.get("runs", 0) + 1, evals_seen=len(m.read_text().splitlines()) if m and m.exists() else 0)
        self.event(j.name, "start", f"{'resumed, ' if resumed else ''}{j.lane}, priority {j.priority}, "
                                    f"log logs/pad-job-{j.name}.log")

    # --- commands
    def hold(self, name, cancel=False):
        j, s = self.specs()[name], self.state(name)
        key = "cancel" if cancel else "hold"
        if s["status"] == "running":
            if not j.preemptible:
                raise SystemExit(f"{name} is running and not preemptible: stop it by hand (its own stop file)")
            (ROOT / j.out / "stop").touch()
            self.put(name, stop_requested=True, **{key: True})
        else:
            self.put(name, status="cancelled" if cancel else "held", **{key: True})
        self.event(name, key, "")

    def release(self, name, status="paused"):
        if status == "paused" and not self.state(name).get("runs"):
            status = "queued"  # held before it ever ran
        self.put(name, status=status, hold=False, cancel=False)
        self.event(name, "release" if status == "paused" else "retry", "")


def ls(r):
    rows = []
    for n, j in sorted(r.specs().items(), key=lambda x: (x[1].lane, -x[1].priority)):
        s = r.state(n)
        when = ""
        if s["status"] == "running":
            when = f"since {time.strftime('%H:%M', time.localtime(s['started']))}"
            if j.est_min:
                when += f", ETA {time.strftime('%H:%M', time.localtime(s['started'] + 60 * j.est_min))}"
        elif s.get("ended"):
            when = f"ended {time.strftime('%H:%M', time.localtime(s['ended']))}"
        rows.append((n, j.lane, str(j.priority), s["status"], when, j.note[:60]))
    w = [max(len(x[i]) for x in rows + [("name", "lane", "prio", "status", "when", "note")]) for i in range(6)]
    for x in [("name", "lane", "prio", "status", "when", "note")] + rows:
        print("  ".join(c.ljust(w[i]) for i, c in enumerate(x)).rstrip())


def wait(root, name=None, what=None):
    """block until a new events.log line matches, print it: one call per watcher wake-up"""
    p = Path(root) / "events.log"
    p.touch()
    with open(p) as f:
        f.seek(0, 2)
        while True:
            ln = f.readline()
            if not ln:
                time.sleep(5); continue
            parts = ln.split(maxsplit=3)
            if (name is None or parts[1] == name) and (what is None or parts[2] in what):
                print(ln.rstrip(), flush=True); return


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pad.gen.jobs", description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["add", "ls", "run", "start", "hold", "release", "cancel", "retry", "wait"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--name"); ap.add_argument("--what")
    ap.add_argument("--replace", action="store_true", help="add: overwrite a queued spec of the same name")
    ap.add_argument("--no-pipeline", action="store_true", help="run: leave the pipeline down when the queue is empty")
    a = ap.parse_args(argv)
    r = Runner(pipeline=not a.no_pipeline)
    if a.cmd == "add":
        for f in a.args:
            j = parse(tomllib.loads(Path(f).read_text()), f)
            dst = r.root / "queue" / f"{j.name}.toml"
            if dst.exists() and not (a.replace and r.state(j.name)["status"] != "running"):
                raise SystemExit(f"{j.name} is already queued (--replace to overwrite one that is not running)")
            shutil.copy(f, dst)
            (r.root / "state" / f"{j.name}.json").unlink(missing_ok=True)  # a reused name starts fresh
            print(f"queued {j.name} ({j.lane}, priority {j.priority})")
    elif a.cmd == "ls":
        ls(r)
    elif a.cmd == "run":
        print(f"runner up, tick {TICK_S} s, pipeline {'restarts when idle' if r.pipeline else 'stays down'}", flush=True)
        while True:
            r.tick(); time.sleep(TICK_S)
    elif a.cmd == "start":
        if subprocess.run(["systemctl", "--user", "is-active", "--quiet", "pad-jobs.scope"]).returncode == 0:
            print("pad-jobs is already running"); return
        log = open(ROOT / "logs" / "pad-jobs.log", "a")
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        subprocess.Popen(["systemd-run", "--user", "--scope", "-u", "pad-jobs", "--collect", "-p", "MemoryMax=2G",
                          sys.executable, "-m", "pad.gen.jobs", "run", *(["--no-pipeline"] if a.no_pipeline else [])],
                         cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
        print("pad-jobs started; log logs/pad-jobs.log, events scratchpad/jobs/events.log")
    elif a.cmd in ("hold", "cancel"):
        for n in a.args:
            r.hold(n, cancel=a.cmd == "cancel")
    elif a.cmd in ("release", "retry"):
        for n in a.args:
            r.release(n, "paused" if a.cmd == "release" else "queued")
    elif a.cmd == "wait":
        wait(r.root, a.name, a.what.split(",") if a.what else None)


if __name__ == "__main__":
    main()
