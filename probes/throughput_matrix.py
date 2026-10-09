"""One stage's standalone rate under a synthesised scenario, with what the
machine was doing beside it (docs/measured/throughput.md § 14hp).

A rate alone is not a measurement (CLAUDE.md): each line carries the card's
utilisation and peak VRAM, the process tree's user and sys CPU, its peak RSS
and the kernel's compaction stalls over the same window. The hogs are the
scenario - busy loops for a contested CPU, a tensor for a card someone else
holds, touched pages for RAM that is gone - and they die with the probe.

    systemctl --user stop pad-pipeline.scope
    .venv/bin/python -m probes.throughput_matrix clean --secs 60 --cpu-hog 12
    .venv/bin/python -m probes.throughput_matrix embed-image --vram-hog 6000
    .venv/bin/python -m probes.throughput_matrix arrival --balloon 40

The stage does its real work: every runner is resumable, so the rows a cell
measures are rows the pipeline no longer owes.
"""
import argparse
import subprocess
import sys
import threading
import time

import psutil

VM = ("compact_stall", "thp_fault_alloc", "workingset_refault_file", "pgscan_direct")


def vmstat():
    with open("/proc/vmstat") as f:
        got = dict(line.split() for line in f)
    return {k: int(got.get(k, 0)) for k in VM}


def tree_cpu():
    """(user, sys) seconds of this process and every live descendant."""
    me = psutil.Process()
    u = s = 0.0
    for p in [me] + me.children(recursive=True):
        try:
            t = p.cpu_times()
            u, s = u + t.user, s + t.system
        except psutil.Error:
            pass
    return u, s


def tree_rss():
    me = psutil.Process()
    n = 0
    for p in [me] + me.children(recursive=True):
        try:
            n += p.memory_info().rss
        except psutil.Error:
            pass
    return n


def hogs(a):
    """Start the scenario; returns the processes to kill."""
    out = []
    # A transient service, not a child: `util.cores()` subtracts this process's
    # own tree from the machine's busy time, so a hog started with Popen is
    # read as ours and the stage does not give way to it - the scenario would
    # measure nothing. `stop pad-hog` in main()'s finally is what ends them.
    if a.cpu_hog or a.vram_hog:
        loops = "".join(f"{sys.executable} -c 'while True: pass' & " for _ in range(a.cpu_hog))
        card = (f"{sys.executable} -c \"import torch,time;"
                f"x=torch.empty({a.vram_hog}<<20,dtype=torch.uint8,device='cuda');"
                "time.sleep(1e6)\" & " if a.vram_hog else "")
        subprocess.run(["systemd-run", "--user", "-u", "pad-hog", "--collect", "-q",
                        "sh", "-c", loops + card + "wait"], check=True)
        from pad import util
        t0, free = time.monotonic(), util.vram_mb()
        while a.vram_hog and util.vram_mb() > free - 0.9 * a.vram_hog:
            assert time.monotonic() - t0 < 90, "the vram hog never came up"
            time.sleep(1)
    if a.balloon:
        # leave `balloon` GB available: take the rest and touch it - a repeated
        # byte, because `bytearray(n)` is calloc and its untouched zero pages
        # leave MemAvailable where it was. Its own
        # scope with a wall, so an overshoot kills the balloon and not the desktop
        take = psutil.virtual_memory().available / 2**30 - a.balloon
        if take > 1:
            out.append(subprocess.Popen(
                ["systemd-run", "--user", "--scope", "--collect", "-q",
                 "-p", f"MemoryMax={int(take) + 1}G", "-p", "MemorySwapMax=0",
                 sys.executable, "-c",
                 f"import time;x=b'\\1'*({int(take)}<<30);print('up',flush=True);time.sleep(1e6)"],
                stdout=subprocess.PIPE))
            out[-1].stdout.readline()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--secs", type=float, default=60)
    ap.add_argument("--cpu-hog", type=int, default=0, help="busy loops beside the stage")
    ap.add_argument("--vram-hog", type=int, default=0, help="MB of card held by a stranger")
    ap.add_argument("--balloon", type=float, default=0, help="GB of RAM left available")
    ap.add_argument("--note", default="")
    a = ap.parse_args()

    from pad import pipeline
    from pad.db import connect

    run = {st[0]: st[3] for st in pipeline.STAGES}[a.stage]
    lane = {st[0]: st[1] for st in pipeline.STAGES}[a.stage]
    db = connect()
    gpu, stop = [], threading.Event()

    def watch():
        while not stop.wait(1):
            got = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw",
                 "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            gpu.append([float(x) for x in got.split(",")])
            rss[0] = max(rss[0], tree_rss())

    rss = [0]
    held = hogs(a)
    try:
        if lane == pipeline.GPU:
            run(db, 8)                     # the model load is not the rate
        threading.Thread(target=watch, daemon=True).start()
        v0, (u0, s0), t0, n = vmstat(), tree_cpu(), time.monotonic(), 0
        while time.monotonic() - t0 < a.secs:
            got = run(db, pipeline.CHUNK)
            if not got:
                break
            n += got
        dt = time.monotonic() - t0
        (u1, s1), v1 = tree_cpu(), vmstat()
    finally:
        stop.set()
        for p in held:
            p.kill()
        subprocess.run(["systemctl", "--user", "stop", "pad-hog"], capture_output=True)
    line = (f"{a.stage:18s} cpu-hog {a.cpu_hog:2d} vram-hog {a.vram_hog:5d} "
            f"balloon {a.balloon:4.0f} | {n:7d} rows {dt:6.1f}s {n / dt:7.1f}/s | "
            f"user {(u1 - u0) / dt:5.1f} sys {(s1 - s0) / dt:5.1f} cores | "
            f"rss {rss[0] / 2**30:5.1f}G | compact_stall {(v1['compact_stall'] - v0['compact_stall']) / dt:6.1f}/s "
            f"refault {(v1['workingset_refault_file'] - v0['workingset_refault_file']) / dt:8.0f}/s")
    if gpu and lane == pipeline.GPU:
        line += (f" | gpu {sum(g[0] for g in gpu) / len(gpu):3.0f}% "
                 f"vram {max(g[1] for g in gpu):5.0f}MB {sum(g[2] for g in gpu) / len(gpu):3.0f}W")
    print(line + (f" | {a.note}" if a.note else ""), flush=True)


if __name__ == "__main__":
    main()
