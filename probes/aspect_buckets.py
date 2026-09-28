"""TODO 89: what the sprite model's square resolution stages do to the corpus,
and what equal-area buckets would do instead.

`sprite-model.md` trains at 32 -> 64 -> 128, native, no upscale, so a sprite
that is not square is padded with alpha 0 to the stage's square. This counts,
over the live single-subject rows (`sheet = 0`, cleaned), how much of each
stage is padding and how many wide sprites the `native_w <= 128 AND native_h <=
128` cut leaves out, then the same for equal-area buckets (owner, 2026-09-28):

* a stage is a pixel budget s*s, not a long side. Its buckets are every w x h on
  a grid of s/8 with w*h <= s*s, the largest h for each w, aspect at most 4:1.
* a sprite goes to the smallest stage with a bucket that holds it, and into the
  holding bucket nearest its aspect, least waste breaking a tie. Native pixels, never resized.
* a bucket under 1% of its stage is removed and its sprites re-placed in the
  next-best bucket that holds them, smallest first, until every bucket clears
  1% - so a rare shape is padded rather than given its own.

`native_w` is the restored grid (`clean` writes it after undoing the upscale),
so it is the drawn size and is not divided by `pixel_scale` again.

    env PYTHONPATH=$PWD .venv/bin/python probes/aspect_buckets.py
"""
import math
from collections import Counter, defaultdict

from pad import db

STAGES = (32, 64, 128)
MAX_RATIO = 4
FLOOR = 0.01


def buckets(s):
    g = s // 8
    out = []
    for w in range(g, MAX_RATIO * s + 1, g):
        h = (s * s // w) // g * g
        if h and max(w, h) <= MAX_RATIO * min(w, h):
            out.append((w, h))
    return out


def fits(b, w, h):
    return b[0] >= w and b[1] >= h


def place(sizes, s, allowed):
    """{bucket: count} for the sprites `sizes` ({(w, h): n}) in stage s."""
    got = Counter()
    for (w, h), n in sizes.items():
        opts = [b for b in allowed if fits(b, w, h)]
        if opts:
            # nearest aspect first: by waste alone a 100x100 sprite lands in
            # 112x144 (16,128 px) over 128x128 (16,384), which took 737k
            # squares out of the square bucket on the first run
            got[min(opts, key=lambda b: (abs(math.log(b[0] * h / (b[1] * w))),
                                         b[0] * b[1]))] += n
    return got


def stage_of(w, h):
    for s in STAGES:
        if any(fits(b, w, h) for b in buckets(s)):
            return s
    return None


def report(name, sizes):
    total = sum(sizes.values())
    print(f"\n== {name}: {total:,} live single-subject rows")
    # the square design: stage = smallest s with both sides <= s, padded to s*s
    sq = defaultdict(Counter)
    for (w, h), n in sizes.items():
        s = next((s for s in STAGES if w <= s and h <= s), None)
        sq[s][(w, h)] += n
    ea = defaultdict(Counter)
    for (w, h), n in sizes.items():
        ea[stage_of(w, h)][(w, h)] += n
    print(f"square: {sum(sum(c.values()) for s, c in sq.items() if s):,} admitted,"
          f" {sum(sq[None].values()):,} over 128")
    print(f"equal-area: {sum(sum(c.values()) for s, c in ea.items() if s):,} admitted,"
          f" {sum(ea[None].values()):,} over budget or past 4:1")
    for s in STAGES:
        sqn = sum(sq[s].values())
        sqfill = sum(w * h * n for (w, h), n in sq[s].items()) / max(sqn * s * s, 1)
        nonsq = sum(n for (w, h), n in sq[s].items() if not 0.95 <= w / h <= 1.05)
        print(f"\n  stage {s}: square design {sqn:,} rows, {sqfill:.3f} of each"
              f" canvas is sprite, {nonsq / max(sqn, 1):.3f} non-square")
        sizes_s = ea[s]
        allowed = buckets(s)
        while True:
            got = place(sizes_s, s, allowed)
            n = sum(got.values())
            small = [b for b in allowed if got[b] < FLOOR * n and b != (s, s)]
            if not small:
                break
            allowed.remove(min(small, key=lambda b: got[b]))
        lost = sum(sizes_s.values()) - n
        fill = sum(w * h * c for (w, h), c in sizes_s.items()
                   if any(fits(b, w, h) for b in allowed)) / max(
            sum(b[0] * b[1] * c for b, c in got.items()), 1)
        print(f"  equal-area {n:,} rows ({lost:,} lost to the 1% cut),"
              f" {fill:.3f} of each canvas is sprite, {len(allowed)} buckets:")
        for b, c in sorted(got.items(), key=lambda kv: -kv[1]):
            print(f"    {b[0]:>4} x {b[1]:<4} {c:>10,}  {c / n:.3f}")


def main():
    d = db.connect()
    pre, train = Counter(), Counter()
    for w, h, tier, n in d.execute(
            "SELECT native_w, native_h, tier, count(*) FROM images"
            " WHERE state = 'live' AND clean_path IS NOT NULL"
            "   AND native_w IS NOT NULL AND COALESCE(sheet, 0) = 0"
            " GROUP BY 1, 2, 3"):
        if tier != "reject":
            pre[(w, h)] += n
        if tier == "train":
            train[(w, h)] += n
    report("sprite-pretrain (tier != reject)", pre)
    report("tier = train", train)


if __name__ == "__main__":
    main()
