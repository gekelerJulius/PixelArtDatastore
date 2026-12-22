"""Does the DUO generator copy its training set? Each deploy draw's nearest training row by SigLIP2 cosine,
against the same statistic for the bench's held-out reals (HOLD keeps them out of training, so they are what
"close because the subject is common" looks like). A copying generator shows draws nearer their neighbour than
held-out reals are; the paired prompt makes the difference per prompt.

    .venv/bin/python -m probes.duo_memo scratchpad/iris_palsample/<arm dir> [more dirs]
"""
import json
import sys

import numpy as np

BENCH, IDS = "scratchpad/scene128", "scratchpad/iris_caption/ids_128_512_4.json"


def main(dirs):
    from pad import db, dupes
    hold = json.load(open(f"{BENCH}/real_ids.json"))
    tr = sorted(set(json.load(open(IDS))) - set(hold))  # superset of the run's rows: ev and the AREA cut stay in
    conn = db.connect()
    ti, T = dupes.vectors(conn, device="cpu", where=f"image_id IN ({','.join(map(str, tr))})", live=False)
    hi, H = dupes.vectors(conn, device="cpu", where=f"image_id IN ({','.join(map(str, hold))})", live=False)
    T, H = T.float().numpy(), H.float().numpy()
    at = {int(i): k for k, i in enumerate(hi)}
    real = (H[[at[i] for i in hold]] @ T.T).max(1)
    print(f"{len(ti)} training vectors; held-out reals' NN cos p50 {np.median(real):.4f} p90 {np.quantile(real, .9):.4f}"
          f" max {real.max():.4f}")
    rng = np.random.default_rng(0)
    for d in dirs:
        z = np.load(f"{d}/samples.npz", allow_pickle=True)
        V = np.load(f"{d}/vecs.npz")["pal"].astype(np.float32)
        p = np.array([int(j[0]) for j in z["jobs"]])
        S = V @ T.T
        nn, arg = S.max(1), S.argmax(1)
        diff = nn - real[p]
        boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
        top = np.argsort(-nn)[:5]
        print(f"{d.split('/')[-1]:34s} NN cos p50 {np.median(nn):.4f} p90 {np.quantile(nn, .9):.4f} max {nn.max():.4f}"
              f"  draw - real {diff.mean():+.4f} [{np.quantile(boot, .025):+.4f}, {np.quantile(boot, .975):+.4f}]"
              f"  >= 0.95: {(nn >= .95).sum()}  top {[(int(p[k]), int(ti[arg[k]]), round(float(nn[k]), 3)) for k in top]}")


if __name__ == "__main__":
    main(sys.argv[1:])
