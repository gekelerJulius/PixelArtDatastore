# Does A's speck count follow the window (part 23)? Per bench window: the real window's 1 px regions against the mean
# over a chain's draws (several seeds' eval dirs); the log-log slope says whether A sees busyness but shrinks it to the
# mean (slope 0..1) or ignores it (0). Shrinkage is the case for a detail input to A.
#   .venv/bin/python probes/palette/speck_track.py EVAL_DIR[,EVAL_DIR...]
import pickle
import sys

import numpy as np

sys.path[:0] = [".", "probes/palette"]


def main(dirs):
    from busy_split import sizes
    reals, draws = None, []
    for d in dirs.split(","):
        p = pickle.load(open(f"{d}/draws.pkl", "rb"))
        draws.append([(sizes(np.asarray(a)[..., :3]) == 1).sum() for a in p["draw"]])
        reals = reals if reals is not None else np.array([(sizes(np.asarray(a)[..., :3]) == 1).sum() for a in p["real"]])
    dr = np.mean(draws, 0)
    x, y = np.log1p(reals), np.log1p(dr)
    slope, icept = np.polyfit(x, y, 1)
    seed_r = np.corrcoef(np.log1p(draws[0]), np.log1p(draws[1]))[0, 1] if len(draws) > 1 else float("nan")
    print(f"1 px regions a window: real median {np.median(reals):.0f}, drawn {np.median(dr):.0f}; log-log r "
          f"{np.corrcoef(x, y)[0, 1]:.2f}, slope {slope:.2f}; seed-to-seed r {seed_r:.2f}")
    for lo, hi in ((0, 10), (10, 50), (50, 200), (200, 10 ** 6)):
        k = (reals >= lo) & (reals < hi)
        print(f"  real {lo}-{hi}: {k.sum()} windows, real mean {reals[k].mean():.0f}, drawn mean {dr[k].mean():.0f}")


if __name__ == "__main__":
    main(sys.argv[1])
