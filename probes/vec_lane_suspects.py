"""Entry 136's yardstick: what the `suspects` stage cost the vec lane, read off
the scheduler's own log (docs/measured/throughput.md § 14ii).

    probes/vec_lane_suspects.py [N]   # N vec chunks on each side (20,000)

A chunk's wall is the gap to the previous `[vec]` line, and only back-to-back
chunks count: after an `idle` line the lane slept an unlogged while, and a
gap in which no lane logged for ten minutes is a stop. The split
is the stage's last logged chunk. It is a census of the log, not a sample, so
there is no interval - the spread across stages is the thing to read.
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

LOG = Path(__file__).parent.parent / "logs" / "pad-pipeline.log"
LINE = re.compile(r"(\d\d):(\d\d):(\d\d)  \[vec\] ([a-z-]+): (\d+)")
STAMP = re.compile(r"(\d\d):(\d\d):(\d\d)  \[")
STOP = 600
GATE = ("arrival", "medium", "reject")


def chunks():
    prev, quiet, last = None, False, None
    for line in LOG.open(errors="replace"):
        # a progress line without a newline can sit in front of the stamp
        any_ = STAMP.search(line)
        if any_:
            now = int(any_[1]) * 3600 + int(any_[2]) * 60 + int(any_[3])
            # no lane logged for STOP seconds: the pipeline was down, and the
            # gap is not a chunk. One overnight stop read as a 28,792 s
            # `medium` chunk, 92% of that stage's total.
            quiet |= last is not None and (now - last) % 86400 > STOP
            last = now
        m = LINE.search(line)
        if not m:
            continue
        h, mi, s, stage, n = m.groups()
        t = int(h) * 3600 + int(mi) * 60 + int(s)
        if prev is not None and prev[1] != "idle" and stage != "idle" and not quiet:
            yield stage, int(n), (t - prev[0]) % 86400
        else:
            yield stage, int(n), None
        prev, quiet = (t, stage), False


def read(part):
    secs, rows = defaultdict(float), defaultdict(int)
    for stage, n, dt in part:
        if dt is not None and stage != "idle":
            secs[stage] += dt
            rows[stage] += n
    return secs, rows


def main(n=20_000):
    all_ = list(chunks())
    last = max(i for i, c in enumerate(all_) if c[0] == "suspects")
    for name, part in (("with suspects", all_[max(0, last + 1 - n):last + 1]),
                       ("without", all_[last + 1:last + 1 + n])):
        secs, rows = read(part)
        busy = sum(secs.values())
        print(f"\n{name}: {len(part):,} vec lines, {busy / 3600:.1f} h back to back")
        for st in sorted(secs, key=secs.get, reverse=True):
            print(f"  {st:<10} {secs[st]:>9,.0f} s {secs[st] / busy:>6.1%} {rows[st]:>10,} rows"
                  f" {1000 * secs[st] / max(rows[st], 1):>8.1f} s/1k")
        gate = sum(secs[s] for s in GATE) + secs["suspects"]
        arrived = max(rows["arrival"], 1)
        print(f"  the gate's stages per 100k arrivals: {100_000 * gate / arrived / 60:.1f} min"
              f" ({100_000 * secs['suspects'] / arrived / 60:.1f} of it suspects)")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:2]))
