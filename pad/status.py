"""Is the background work alive, bounded and moving? One command, no guessing.

`pad status [seconds]`. Reads pipeline.pending() so the stage list can never
drift from what `pad run` actually does; pass a window to sample rates over
that many seconds instead of showing a standing count.
"""
import collections
import contextlib
import datetime
import glob
import pathlib
import re
import subprocess
import time

import psutil

from . import db as dbmod
from . import pipeline
from .db import utcnow

# Matched as a plain substring of the process's argv, not a pgrep regex: the
# `[p]ad` spelling this used to need (so pgrep would not match its own caller)
# is a trap that has bitten a pkill here before, and psutil never sees a shell.
JOBS = {"pad-pipeline": "-m pad run",
        "pad-scrape": "-m pad scrape"}
# ...and which of them is a daemon. `pad run` loops until there is no work, so
# not running is a fault worth the same word as a crash. `pad scrape` is one
# pass per start and exits when it reaches the end of every source, which is
# where the reddit dumps are now - so "DOWN" reads as a failure for the one job
# whose normal resting state it is.
ONESHOT = {"pad-scrape"}

LOG = "logs/pad-pipeline.log"
# One chunk as `pad run` logs it: "16:34:09  [gpu] artist-focus: 256".
CHUNK_LINE = re.compile(r"^(\d\d):(\d\d):(\d\d)\s+\[\w+\] (\S+): (\d+)$")
# Long enough to contain a chunk of the slow stages (artist-focus lands one
# every ~5 min, joycaption less often), short enough that a stage which stopped
# an hour ago reads as stopped.
PROGRESS_WINDOW = 900
# absolute: the browse server shows this too and does not run from the repo root
BACKUP_LOG = pathlib.Path(__file__).resolve().parent.parent / "logs/pad-backup.log"
# the timer runs daily, so past 3 days at least two runs in a row have failed;
# 2026-09-23's did, silently, on an external disk nobody had mounted since a reboot
BACKUP_STALE = 3


def last_backup(path=BACKUP_LOG):
    """(when, size, days old) of the newest snapshot backup-db.sh logged writing.
    Its log, not the disk: listing the disk would wake and mount it."""
    ok = []
    with contextlib.suppress(FileNotFoundError), open(path) as f:
        ok = [ln for ln in f if " wrote " in ln]
    if not ok:
        return None, None, float("inf")
    ts, _, rest = ok[-1].partition(" wrote ")
    when = datetime.datetime.fromisoformat(ts)
    return when, rest.rsplit("(", 1)[-1].rstrip(")\n"), \
        (datetime.datetime.now(when.tzinfo) - when).total_seconds() / 86400


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def prop(unit, name):
    """A systemd scope property as an int, or None.

    Every numeric property here can come back as "[not set]" or "infinity"
    rather than a number — MemoryCurrent does it whenever the scope has no
    memory accounting, which is the normal state for a unit started outside
    run-all.sh. int() on that is a crash in a dashboard whose whole job is to
    still print when something is wrong.
    """
    raw = sh(f"systemctl --user show {unit}.scope -p {name} --value")
    return int(raw) if raw.isdigit() else None


def procs():
    """(unit, pid, elapsed, cgroup MB now, peak RSS MB, limit, scoped) per process.

    Both numbers, because they answer different questions: cgroup-now includes
    the clean stage's worker children (and reclaimable page cache), while VmHWM
    is the parent's all-time peak and never falls - reading the peak as "now" is
    how a spike that ended hours ago looked like a live leak.
    """
    live = []
    # the interpreter only, not every process whose argv mentions the pattern:
    # run-all.sh starts each job under an out-of-scope `bash -c ... "$@"`
    # restart wrapper that carries the whole command line in its own argv, so
    # the substring match finds the wrapper too - and reports it as a
    # DUPLICATE, which is the one flag here that has to mean something real.
    for proc in psutil.process_iter(["name", "cmdline", "create_time"]):
        with contextlib.suppress(psutil.Error):
            if (proc.info["name"] or "").startswith("python"):
                live.append((" ".join(proc.info["cmdline"] or ()), proc))
    for unit, pat in JOBS.items():
        found = [(cmd, p) for cmd, p in live if pat in cmd]
        if not found:
            yield unit, None, "", None, 0, None, True
            continue
        # every match, not the first: a second `pad run` started by hand held
        # 7.8 GB of VRAM for thirteen hours while this printed one healthy line,
        # because next() found the stray and then read MemoryCurrent off the
        # scope the *other* process was in. A duplicate has to be visible, and
        # the cgroup numbers only belong to the process actually in the scope.
        for cmd, proc in found:
            age = datetime.timedelta(seconds=int(time.time() - proc.info["create_time"]))
            # the scope the process is really in: run-all.sh gives each scrape
            # host its own (pad-scrape-pixilart, ...), and matching the bare
            # `pad-scrape.scope` flagged all three UNSCOPED and two DUPLICATE
            m = re.search(rf"/({unit}(?:-[\w-]+)?)\.scope", cgroup_of(proc.pid))
            scoped, name = bool(m), m.group(1) if m else unit
            cur = prop(name, "MemoryCurrent") if scoped else None
            # run-all.sh runs one `pad run --lane X` per lane, so four processes
            # in the scope is the healthy state and the same lane twice is the
            # duplicate (a lane napping between idle passes is simply absent)
            lane = re.search(r"--lane (\w+)", cmd)
            yield (name + (":" + lane.group(1) if lane else ""), proc.pid, str(age),
                   None if cur is None else cur / 2**20, peak_rss_mb(proc.pid),
                   prop(name, "MemoryMax") if scoped else None, scoped)


def cgroup_of(pid):
    try:
        with open(f"/proc/{pid}/cgroup") as fh:
            return fh.read()
    except OSError:
        return ""


def peak_rss_mb(pid):
    """All-time peak RSS. Not psutil: its memory_info() exposes rss but no
    high-water mark, and VmHWM is the only place Linux keeps one."""
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0


def recent_rates(path=LOG, window=PROGRESS_WINDOW, now=None):
    """{stage: items/min} from the chunks logged in the last `window` seconds.

    The runner's own log is the only per-stage throughput record that costs
    nothing to read. Sampling instead (what `pad status <seconds>` does) means
    holding the command open for longer than the slowest stage's chunk takes,
    which for joycaption is minutes.

    The rate is over the whole window rather than the span between the chunks
    inside it, so one chunk in fifteen minutes reads as slow instead of as
    infinitely fast.
    """
    if now is None:
        t = time.localtime()
        now = t.tm_hour * 3600 + t.tm_min * 60 + t.tm_sec
    try:
        with open(path) as fh:
            lines = collections.deque(fh, 3000)
    except OSError:
        return {}
    done = collections.Counter()
    for ln in reversed(lines):
        m = CHUNK_LINE.match(ln.strip())
        if not m:
            continue
        h, mi, sec, name, n = m.groups()
        # the timestamps carry no date, so age wraps at midnight; walking
        # backwards and stopping at the first line outside the window keeps a
        # line from ~24h ago (whose modulo would look current) out of the sum.
        if (now - (int(h) * 3600 + int(mi) * 60 + int(sec))) % 86400 > window:
            break
        done[name] += int(n)
    return {k: v * 60 / window for k, v in done.items() if v}


def human(minutes):
    """A duration a human can compare at a glance. 700k images at 3/min is a
    number of minutes nobody can read."""
    if minutes < 90:
        return f"{minutes:.0f}m"
    if minutes < 48 * 60:
        return f"{minutes / 60:.0f}h"
    return f"{minutes / 1440:.0f}d"


# TODO entry 60's yardstick: a source landing fewer gated images an hour than
# this, or failing more urls than it lands, is fixed or stopped.
SCRAPE_BAR = 100


def scrapers(con, hours=24):
    """Per source over the last `hours`: live images landed an hour, the share
    medium's gate passes, the gated images an hour that implies, and urls that
    did not land (a download error, a duplicate, an unusable file). `seen`
    rather than the logs for the counts, because the arctic chain logs five
    sources into one file; the logs keep the failures' kinds."""
    from . import medium, scrape
    import datetime
    import shutil

    t0 = utcnow() - datetime.timedelta(hours=hours)
    # `pix_conf` on the core, not a join to the facts: the same read as the
    # captioners' gate, and one index scan rather than 6.6M lookups (pg.py).
    q = ("SELECT source, count(*),"
         " extract(epoch FROM max(added_at) - min(added_at))::float8,"
         " count(pix_conf), count(*) FILTER (WHERE pix_conf >= ?), sum(bytes)::float8"
         " FROM images WHERE added_at > ? AND source <> 'local' GROUP BY 1")
    fails = dict(con.execute(
        "SELECT source, count(*) FILTER (WHERE image_id IS NULL) FROM seen"
        " WHERE at > ? AND source NOT LIKE '%:%walked' AND source NOT LIKE '%:page'"
        " GROUP BY 1", (t0,)).fetchall())
    rows = sorted(con.execute(q, (medium.GATE, t0)).fetchall(), key=lambda r: -r[1])
    # Gross: what landed, before the reject stage retires most of it and the
    # daily purge takes those files back, so the real date is later. `bytes`
    # is the original alone; derived/ adds to it.
    free = shutil.disk_usage(dbmod.STORE).free / 2**30
    day = sum(r[5] or 0 for r in rows) / 2**30 * 24 / hours
    left = free - scrape.FLOOR_GB
    print(f"disk           {free:,.0f} GB free, {day:.1f} GB/day landed: "
          + ("scrapers PARKED under" if left < 0 else f"{left / day:.0f} days to" if day else "above")
          + f" the {scrape.FLOOR_GB:.0f} GB floor", flush=True)
    print(f"scrapers ({hours}h)        landed/h  gate  gated/h  not landed", flush=True)
    for src, n, span, scored, ok, _ in rows:
        # over its own span: the arctic chain finishes one sub and starts the
        # next, and a finished sub over the whole window reads as LOW
        h = max((span or 0) / 3600, 1)
        share = ok / scored if scored else None
        gated = n / h * share if share is not None else None
        bad = fails.get(src, 0)
        flag = ("  LOW" if gated is not None and gated < SCRAPE_BAR else "") + \
               ("  FAILING" if bad > n else "")
        print(f"  {src:24} {n / h:8.0f}  " + (f"{share:4.0%}  {gated:7.0f}" if share is not None
                                              else "   ?        ?") + f"  {bad:10}{flag}", flush=True)
    print("  failures by kind, from each log's last progress line:")
    for log in sorted(glob.glob("logs/pad-scrape*.log")):
        last = sh(f"grep -E 'failed [{{]' {log} | tail -1")
        if last:
            print(f"    {log[5:-4]:22} {last.strip()}", flush=True)
        # the hosts scrape._limited gave up on, by each host's last word in the
        # log's recent tail (a failing host re-says it every probe): a stall on
        # one CDN read as a healthy 24h rate here for a day (2026-10-18)
        said = {}
        for line in sh(f"tail -n 50000 {log} | grep -aE '^!! (FAILING HOST|host) '").splitlines():
            w = line.split()
            said[w[3 if w[1] == "FAILING" else 2].rstrip(":")] = line
        for host, line in said.items():
            if "FAILING" in line:
                print(f"    {log[5:-4]:22} {line}", flush=True)


def report(con, window=0):
    """Print the whole dashboard. `window` > 0 samples throughput over it."""
    seen_units = set()
    for unit, pid, age, cur, hwm, cap, scoped in procs():
        if not pid:
            # a caught-up lane exits on "idle: 0" and sleeps 60s in the scope's
            # loop, so with all four asleep at once there is no `pad run` to
            # find - which printed DOWN over a healthy pipeline (2026-10-20)
            up = sh(f"systemctl --user is-active {unit}.scope").strip() == "active"
            print(f"{unit:21} " + ("not running (one pass per start)" if unit in ONESHOT
                                   else "idle (scope up, lanes between passes)" if up
                                   else "DOWN"), flush=True)
            continue
        # "no accounting" is a normal state (a scope started outside
        # run-all.sh), not an error: say so and keep printing.
        used = "n/a" if cur is None else f"{cur:.0f} MB"
        cap = "none" if cap is None else f"{cap / 2**30:.0f}G"
        flag = ("" if scoped else "  UNSCOPED (no memory cap)") + (
            "  DUPLICATE" if unit in seen_units else "")
        seen_units.add(unit)
        print(f"{unit:21} pid {pid}  up {age}  cgroup {used} / {cap}"
              f"  (peak rss {hwm:.0f} MB){flag}", flush=True)

    # An OOM inside a scope kills only the job; CONSTRAINT_NONE took the machine
    # (and PyCharm) down with it. Distinguishing the two is the whole point.
    # systemd-oomd is a third killer that leaves no kernel oom-kill line at all:
    # it killed the pipeline once while this said "oom (24h) 0", so count it too.
    oom = sh("journalctl -k --since '24 hours ago' | grep oom-kill || true")
    # `--user`, not `--user-unit '*.scope'`: the glob makes journalctl match
    # every unit name in the journal against it and took 82s of this command's
    # 92s. Plain --user with journalctl's own -g is 0.6s over a strictly larger
    # set of records, so nothing an oomd kill could hide in is lost.
    oomd = sh("journalctl --user --since '24 hours ago' -q --no-pager "
              "-g 'systemd-oomd killed' | wc -l")
    print(f"oom (24h)      {oom.count('oom-kill:')} "
          f"({oom.count('CONSTRAINT_MEMCG')} contained, "
          f"{oom.count('CONSTRAINT_NONE')} machine-wide, {oomd} oomd)",
          flush=True)

    when, size, days = last_backup()
    msg = (f"last backup    {when:%Y-%m-%d %H:%M} ({days:.1f}d ago, {size})"
           if when else "last backup    none logged")
    print(f"\033[31m{msg}  OLDER THAN 3 DAYS - see logs/pad-backup.log\033[0m"
          if days > BACKUP_STALE else msg, flush=True)

    def line(name, n, delta=None, eta=""):
        d = f"  ({delta:+.0f}/min)" if delta is not None else ""
        print(f"  {name:18} {n:>9}{d}{eta}", flush=True)

    total = con.execute("SELECT count(*) FROM images WHERE state='live'").fetchone()[0]
    seen = con.execute("SELECT count(*) FROM seen").fetchone()[0]

    # Everything above is milliseconds; the pending counts are ~1s a stage over
    # this corpus. So print the cheap answers first and stream the stage lines
    # as they land - the dashboard used to show nothing for ten seconds and
    # then all of it at once, which read as "hung" rather than "counting".
    if not window:
        print("counts")
        line("images", total)
        line("urls seen", seen)
        print("last chunks")
        print(sh(f"grep -E ': [0-9]+$' {LOG} | tail -5"), flush=True)
        # only the stages that actually moved recently: a rate of 0 over the
        # window is "not running", not "will never finish", and printing an
        # infinite ETA against every idle stage buries the two that are live.
        rates = recent_rates()
        print("pending", flush=True)
        for name, n in pipeline.pending_iter(con):
            rate = rates.get(name, 0)
            line(name, n, rate or None,
                 f"  eta {human(n / rate)}" if n and rate else "")
        scrapers(con)   # last: a scan of the day's images, ~3s
        return

    before = pipeline.pending(con)
    time.sleep(window)
    con = dbmod.connect()   # WAL: a fresh connection to see the writers' commits
    after = pipeline.pending(con)
    rate = {n: (c - dict(before)[n]) * 60 / window for n, c in after}
    total2 = con.execute("SELECT count(*) FROM images WHERE state='live'").fetchone()[0]
    seen2 = con.execute("SELECT count(*) FROM seen").fetchone()[0]

    print("counts")
    line("images", total, (total2 - total) * 60 / window)
    line("urls seen", seen, (seen2 - seen) * 60 / window)
    print("pending")
    for name, n in after:
        line(name, n, rate.get(name))

    print("last chunks")
    print(sh(f"grep -E ': [0-9]+$' {LOG} | tail -5"))
