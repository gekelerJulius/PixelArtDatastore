"""The gap the front-only contrastive term pushes (Train.contrast_front, owner 2026-12-16), read before it trains

At the draw's first state (every pixel, palette channel and plan code hidden, hide's FRONT) each bench row with a
caption is scored under its own composed caption and under the next row's, exactly as loss()'s NEG does: the plan
group's CE (each level's mean CE, the levels averaged) under the other caption minus under its own. The term adds
weight * relu(margin - gap), so the gap's spread says which margins act on most rows and which on almost none. Also
each level's gap, and the mean gap's 95% bootstrap interval.

    taskset -c 8-19 env -u PYTHONPATH HF_HUB_OFFLINE=1 .venv/bin/python probes/palette/one3_front_gap.py CKPT \
        [--recipe pad/gen/recipes/one3_pyr13.toml] [--rows 256]
"""
import argparse
import sys

import numpy as np
import torch

sys.path[:0] = ["."]
from pad.gen import config  # noqa: E402
from pad.gen import one3 as O  # noqa: E402


@torch.no_grad()
def front_gap(net, D, rows, r, bs=32):
    """-> (rows, 1 + levels) gaps: the plan group's, then each level's, coarsest first"""
    a = net.arch
    m, pal, sig, taste, geo, plan = D.batch(rows, np.random.default_rng(0), flip=False)
    cap = D.caption(rows, np.random.default_rng(0))
    x, px, qx, use = O.hide(m, pal, np.random.default_rng(1), 1.0, plan=plan, pk=a.pk, pyr=a.pyr, pyr_w=a.pyr_w,
                            pal_w=a.pal_w, front=1.0)
    assert O.first_state(qx, [*a.pyr, a.pk]).all()
    out = []
    for c in (cap, cap.roll(1, 0)):
        parts = []
        for i in range(0, len(rows), bs):
            s = slice(i, i + bs)
            v = O.loss(net, m[s], pal[s], x[s], px[s], c[s], taste[s], geo[s], True, [q[s] for q in plan],
                       [q[s] for q in qx], [u[s] for u in use])
            parts.append(torch.stack(v[2:], 1))
        out.append(torch.cat(parts))
    return (out[1] - out[0]).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--recipe", default="pad/gen/recipes/one3_pyr13.toml")
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--data", default="", help="the v3 folder, if not the recipe's")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    r = config.load(a.recipe, O.Train, [])
    D = O.Data(a.data or r.data, "cpu", r.rej, plan=True, pyr=r.arch.pyr, pk=r.arch.pk, text=r.text, pw=tuple(r.pw))
    D.crops()
    ema = torch.optim.swa_utils.AveragedModel(O.Net(r.arch))
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ema.load_state_dict(ck["ema"])
    net = ema.module.eval()
    print(f"{a.ckpt} step {ck['step']} ({ck['t'] / 60:.0f} train-min)", flush=True)
    rows = O.bench(D, a.rows)
    rows = rows[np.diff(D.tx["off"])[D.row_img[rows]] > 0]
    g = front_gap(net, D, rows, r)
    plan = g[:, 0][np.isfinite(g[:, 0])]
    boot = np.random.default_rng(0).choice(plan, (2000, len(plan))).mean(1)
    print(f"{len(plan)} caption rows at the first state; plan gap mean {plan.mean():.3f} "
          f"[{np.percentile(boot, 2.5):.3f}, {np.percentile(boot, 97.5):.3f}]")
    print("quantiles 10/25/50/75/90:", " ".join(f"{v:.3f}" for v in np.percentile(plan, [10, 25, 50, 75, 90])))
    names = [f"{s}x{s}" for s in [1 << i for i in range(len(r.arch.pyr))]] + ["plan16"]
    print("each level's mean gap:", "  ".join(f"{n} {np.nanmean(g[:, i + 1]):.3f}" for i, n in enumerate(names)))
    for mg in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
        act = np.maximum(mg - plan, 0)
        print(f"margin {mg}: {np.mean(plan < mg):.0%} of rows below it, mean relu(margin - gap) {act.mean():.3f}")


if __name__ == "__main__":
    main()
