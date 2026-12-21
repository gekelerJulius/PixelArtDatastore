"""Is a run still moving? The draw evals' metrics against train-min over a window of evals, pooled across the legs'
metrics.jsonl files (one row per train-min; the first file to give a train-min wins): each metric's OLS slope per
1,000 train-min with its 95% interval (t on n - 2), and the window's mean and spread. A single eval moves follow top5
by about +-.04 and DINO FD32 by about +-1 (todo 222), so a trend needs the slope's interval, not two evals.

    .venv/bin/python probes/palette/words_trend.py M1.jsonl [M2.jsonl ...] [--from 4320] [--to 99999] [--json OUT]
"""
import argparse
import json

import numpy as np
from scipy import stats

KEYS = ("cap_follow_top5", "cap_follow_top1", "cap_dino_fd32", "cap_clip_fd32", "cap_struct_auc", "cap_colour_auc",
        "cap_stat_gap", "held_pix_ce", "held_pal_ce", "held_plan_ce", "held_front1_ce", "held_front2_ce")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--from", dest="lo", type=float, default=4320)
    ap.add_argument("--to", dest="hi", type=float, default=99999)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    rows = {}
    for f in a.files:
        for line in open(f):
            d = json.loads(line)
            t, m = round(d["train_min"]), d["metrics"]
            if a.lo <= t <= a.hi and "cap_follow_top5" in m:
                rows.setdefault(t, m)
    ts = np.array(sorted(rows), float)
    out = {"train_min": ts.tolist(), "metrics": {}}
    print(f"{len(ts)} evals, {ts.min():.0f} to {ts.max():.0f} train-min")
    for k in KEYS:
        y = np.array([rows[int(t)].get(k, np.nan) for t in ts])
        ok = ~np.isnan(y)
        if ok.sum() < 4:
            continue
        r = stats.linregress(ts[ok] / 1000, y[ok])
        h = stats.t.ppf(0.975, ok.sum() - 2) * r.stderr
        out["metrics"][k] = {"mean": float(y[ok].mean()), "sd": float(y[ok].std(ddof=1)), "slope": r.slope,
                             "lo": r.slope - h, "hi": r.slope + h, "n": int(ok.sum())}
        print(f"{k:18s} mean {y[ok].mean():8.4f} sd {y[ok].std(ddof=1):.4f}  slope/1000 min {r.slope:+.4f} "
              f"[{r.slope - h:+.4f}, {r.slope + h:+.4f}]")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
