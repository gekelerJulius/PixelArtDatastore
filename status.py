#!/usr/bin/env python
"""Is the background work alive, bounded and moving? One command, no guessing.

Reuses pipeline.STAGES so the stage list can never drift from what `pad run`
actually does. Pass a number to sample rates over that many seconds.
"""
import subprocess
import sys
import time

from pad import db as dbmod
from pad import pipeline

# [p]ad, not pad: pgrep -f matches its own caller's command line otherwise,
# which has bitten a pkill here before.
JOBS = {"pad-pipeline": "bin/python -m [p]ad run",
        "pad-scrape": "bin/python -m [p]ad scrape"}


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def procs():
    """(unit, pid, elapsed, cgroup MB now, peak RSS MB, limit) for each job.

    Both numbers, because they answer different questions: cgroup-now includes
    the clean stage's worker children (and reclaimable page cache), while VmHWM
    is the parent's all-time peak and never falls - reading the peak as "now" is
    how a spike that ended hours ago looked like a live leak.
    """
    for unit, pat in JOBS.items():
        pid = sh(f"pgrep -f '{pat}' | head -1")
        if not pid:
            yield unit, None, "", 0, 0, ""
            continue
        hwm = int(sh(f"awk '/VmHWM/{{print $2}}' /proc/{pid}/status") or 0) / 1024
        cur = int(sh(f"systemctl --user show {unit}.scope -p MemoryCurrent --value") or 0)
        yield (unit, pid, sh(f"ps -o etime= -p {pid}").strip(), cur / 2**20, hwm,
               sh(f"systemctl --user show {unit}.scope -p MemoryMax --value"))


def main():
    window = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    con = dbmod.connect()

    for unit, pid, age, cur, hwm, cap in procs():
        if not pid:
            print(f"{unit:14} DOWN")
            continue
        cap = f"{int(cap) / 2**30:.0f}G" if cap.isdigit() else cap or "none"
        print(f"{unit:14} pid {pid}  up {age}  cgroup {cur:.0f} MB / {cap}"
              f"  (peak rss {hwm:.0f} MB)")

    # An OOM inside a scope kills only the job; CONSTRAINT_NONE took the machine
    # (and PyCharm) down with it. Distinguishing the two is the whole point.
    # systemd-oomd is a third killer that leaves no kernel oom-kill line at all:
    # it killed the pipeline once while this said "oom (24h) 0", so count it too.
    oom = sh("journalctl -k --since '24 hours ago' | grep oom-kill || true")
    oomd = sh("journalctl --user-unit '*.scope' --since '24 hours ago' "
              "| grep -c 'systemd-oomd killed' || true")
    print(f"oom (24h)      {oom.count('oom-kill:')} "
          f"({oom.count('CONSTRAINT_MEMCG')} contained, "
          f"{oom.count('CONSTRAINT_NONE')} machine-wide, {oomd} oomd)")

    before = pipeline.pending(con)
    total = con.execute("SELECT count(*) FROM images").fetchone()[0]
    seen = con.execute("SELECT count(*) FROM seen").fetchone()[0]
    if window:
        time.sleep(window)
        con = dbmod.connect()   # WAL: a fresh connection to see the writers' commits
        after = pipeline.pending(con)
        rate = {n: (c - dict(before)[n]) * 60 / window for n, c in after}
        total2 = con.execute("SELECT count(*) FROM images").fetchone()[0]
        seen2 = con.execute("SELECT count(*) FROM seen").fetchone()[0]
    else:
        after, rate = before, {}

    def line(name, n, delta=None):
        d = f"  ({delta:+.0f}/min)" if delta is not None else ""
        print(f"  {name:18} {n:>9}{d}")

    print("counts")
    line("images", total, (total2 - total) * 60 / window if window else None)
    line("urls seen", seen, (seen2 - seen) * 60 / window if window else None)
    print("pending")
    for name, n in after:
        line(name, n, rate.get(name))

    print("last chunks")
    print(sh("grep -E ': [0-9]+$' pad-pipeline.log | tail -5"))


if __name__ == "__main__":
    main()
