"""A captioner challenger's gate: the difference, its bound, and the size split.

Two rules this repo has paid for, in one script. **A tie is not a result until
it has a bound**: `pad bench caption` prints subj@12 per model and nothing
about whether 0.365 and 0.376 are the same number, and on 200 rows they are.
**The ranking flips with sprite size** - florence2 wins below 32px and
joycaption at 128px (§ 2d), which is why `attrs.rank()` is size-conditional -
so a pooled score can hide the only slice a challenger is wanted for.

Paired throughout: every model is scored on the same images and the bootstrap
resamples *images*, not captions, because the same sprite is easy or hard for
all of them and independent resampling would widen every interval.

Reads stored captions only - no card, no model - so it is a minute over rows
`pad bench caption` has already written.

  probes/capgate.py qwen3-vl eagle2.5-8b,florence2,joycaption -n 200
"""
import sys
import os

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pad import bench, db as padb

REF = sys.argv[1] if len(sys.argv) > 1 else "qwen3-vl"
NAMES = (sys.argv[2] if len(sys.argv) > 2 else "eagle2.5-8b").split(",")
N = int(sys.argv[sys.argv.index("-n") + 1]) if "-n" in sys.argv else 200
SET = sys.argv[sys.argv.index("--set") + 1] if "--set" in sys.argv else "opus"
# the native grid, not the file: a 24x24 sprite exported at 8x is a 192px PNG
# of a 24px drawing, and it is the drawing the captioner has to read.
SMALL = 32

d = padb.connect()
ids, _, truth, _, _ = bench.evalset(d, N, source=SET)
q = ",".join(map(str, ids))
side = {r[0]: max(r[1] or 0, r[2] or 0) for r in d.execute(
    f"SELECT id, COALESCE(native_w,width), COALESCE(native_h,height)"
    f" FROM images WHERE id IN ({q})")}
got = {m: dict(d.execute(
    f"SELECT image_id, text FROM captions WHERE model=? AND image_id IN ({q})",
    (m,))) for m in [REF] + NAMES}

# one row per image that has a subject to score at all; '?' labels carry none.
keep = [k for k, t in enumerate(truth) if bench.subject_words(t)]
small = np.array([side.get(ids[k], 0) < SMALL for k in keep])


def hits(m):
    return np.array([float(bench.subject_hit(got[m].get(ids[k], ""), truth[k],
                                             bench.BUDGET)) for k in keep])


def paired(a, b, n=10000, seed=0):
    """(mean difference, 95% CI) over images, resampled as pairs."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(a), size=(n, len(a)))
    dif = (a - b)[idx].mean(1)
    return float((a - b).mean()), tuple(np.percentile(dif, [2.5, 97.5]))


def mde(a, b, n=10000, seed=1):
    """The smallest true difference this many rows could have detected.

    Half-width of the paired interval under the null: an effect below it is
    invisible here whatever the model does, which is what "no significant
    difference" has to be quoted against.
    """
    _, (lo, hi) = paired(a, b, n, seed)
    return (hi - lo) / 2


ref = hits(REF)
cov = {m: np.mean([bool(got[m].get(ids[k])) for k in keep]) for m in [REF] + NAMES}
print(f"{len(keep)} scorable rows of {len(ids)} drawn from '{SET}';"
      f" {small.sum()} below {SMALL}px native, {(~small).sum()} at or above")
print(f"{'model':16}{'cov':>6}{'subj@12':>9}{'d vs ' + REF:>14}{'95% CI':>18}"
      f"{'<32px':>8}{'>=32px':>8}")
print(f"{REF:16}{cov[REF]:6.2f}{ref.mean():9.3f}{'':14}{'':18}"
      f"{ref[small].mean():8.3f}{ref[~small].mean():8.3f}")
for m in NAMES:
    h = hits(m)
    dif, (lo, hi) = paired(h, ref)
    print(f"{m:16}{cov[m]:6.2f}{h.mean():9.3f}{dif:+14.3f}"
          f"   [{lo:+.3f}, {hi:+.3f}]{h[small].mean():8.3f}{h[~small].mean():8.3f}")
    print(f"{'':16}minimum detectable difference at these n: +-{mde(h, ref):.3f}"
          f"  ({'inside' if abs(dif) < mde(h, ref) else 'outside'} it)")
    # ...and the same difference inside each size band, which is the number
    # that decides a size-conditional lane: a pooled tie can be a win on one
    # side of 32px and a loss on the other, and here it is exactly that.
    for label, m_ in (("<32px", small), (">=32px", ~small)):
        dd, (l_, h_) = paired(h[m_], ref[m_])
        print(f"{'':16}{label:>7}: {dd:+.3f}  [{l_:+.3f}, {h_:+.3f}]"
              f"  n={int(m_.sum())}")
