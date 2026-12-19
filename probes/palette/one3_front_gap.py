"""The gaps the front-only contrastive terms push (Train.contrast_front, contrast_pal), read before they train

Each bench row with a caption is scored under its own caption and under the next row's, as loss()'s NEG does, at each
group's first state:

    plan   the draw's first state: every pixel, palette channel and plan code hidden (hide's FRONT). The gap is the
           plan group's CE (each level's mean CE, the levels averaged) under the other caption minus under its own.
    pal    the palette's first state spans the 1 x 1 and 2 x 2 codes being drawn (pal_w starts after them), so it is
           read at both ends: everything hidden (pal0), and the real 1 x 1 and 2 x 2 given (pal2). The gap is the
           palette's training CE (by token, mixed with by pixel at the recipe's pal_area), as the term reads it.

A term adds weight * relu(margin - gap), so each gap's spread says which margins act on most rows and which on almost
none. Also each plan level's gap and each mean gap's 95% bootstrap interval. A words recipe (arch.words) reads the
caption's words, encoded by the frozen Qwen3 (pad.gen.words.Encoder); a vector recipe the composed caption vector.
The rows' gaps go into OUT, and with --base (an earlier OUT on the same rows) each state's change is read paired by
row: kg_session.py's gate reads whether a term has widened its gap past what training alone does.

    taskset -c 8-19 env -u PYTHONPATH HF_HUB_OFFLINE=1 .venv/bin/python probes/palette/one3_front_gap.py CKPT \
        [--recipe pad/gen/recipes/one3_words.toml] [--rows 256] [--out OUT.json] [--base EARLIER.json]
"""
import argparse
import json
import sys

import numpy as np
import torch

sys.path[:0] = ["."]
from pad.gen import config  # noqa: E402
from pad.gen import one3 as O  # noqa: E402


@torch.no_grad()
def gaps(net, D, rows, r, cap, bs=16):
    """-> {state: (rows, ...) gaps}: plan (the group's, then each level's, coarsest first), pal0, pal2"""
    a = net.arch
    ks = [*a.pyr, a.pk]
    m, pal, _, taste, geo, plan = D.batch(rows, np.random.default_rng(0), flip=False)
    xh, ph = torch.where(m == O.PAD, O.PAD, O.MASK), torch.full_like(pal, O.CMASK)
    hid = [torch.where(q == k + 1, q, k + 2) for q, k in zip(plan, ks)]
    states = {"plan": hid, "pal0": hid, "pal2": [*plan[:2], *hid[2:]]}
    use = [torch.ones(len(rows), dtype=torch.bool, device=m.device)] * 3
    out = {}
    for name, qx in states.items():
        if name == "plan":
            assert O.first_state(qx, ks).all()
        per = []
        for c in (cap, cap.roll(1, 0)):
            parts = []
            for i in range(0, len(rows), bs):
                s = slice(i, i + bs)
                with torch.autocast(m.device.type, O.amp_dtype(m.device.type), enabled=m.device.type == "cuda"):
                    f = net(xh[s], ph[s], c[s], taste[s], geo[s], [q[s] for q in qx])
                    gs, lvs, pa, _ = O._ce(f, m[s], pal[s], xh[s], ph[s], [q[s] for q in plan], [q[s] for q in qx],
                                          [u[s] for u in use], net.levels())
                tok = gs[1][0]
                parts.append(torch.stack([gs[2][0], *[v for v, _ in lvs]], 1) if name == "plan" else
                             (tok + r.pal_area * (pa - tok))[:, None])
            per.append(torch.cat(parts))
        out[name] = (per[1] - per[0]).float().cpu().numpy()
    return out


def summary(g, name):
    """-> one state's gap: mean, its bootstrap CI, quantiles and the share of rows under each margin"""
    boot = np.random.default_rng(0).choice(g, (2000, len(g))).mean(1)
    s = {"mean": float(g.mean()), "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
         "q10_25_50_75_90": [float(v) for v in np.percentile(g, [10, 25, 50, 75, 90])],
         "below": {str(mg): float(np.mean(g < mg)) for mg in (0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)}}
    print(f"{name}: {len(g)} rows, mean gap {s['mean']:.3f} [{s['ci'][0]:.3f}, {s['ci'][1]:.3f}]; quantiles 10/25/50/"
          f"75/90 " + " ".join(f"{v:.3f}" for v in s["q10_25_50_75_90"]) + "; rows below margin " +
          " ".join(f"{k}: {v:.0%}" for k, v in s["below"].items()), flush=True)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--recipe", default="pad/gen/recipes/one3_words.toml")
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--data", default="", help="the v3 folder, if not the recipe's")
    ap.add_argument("--out", default="")
    ap.add_argument("--base", default="", help="an earlier OUT on the same rows: each state's change, paired by row")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    r = config.load(a.recipe, O.Train, [])
    words = bool(r.arch.words)
    from pad.util import device
    dev = device()  # the card when there is one: kg_session.py's gate reads a snapshot on GPU 1
    D = O.Data(a.data or r.data, dev, r.rej, plan=True, pyr=r.arch.pyr, pk=r.arch.pk, text=r.text, pw=tuple(r.pw),
               words=r.words)
    D.crops()
    rows = O.bench(D, a.rows)
    if words:
        from pad.gen.words import Encoder
        rows = rows[D.caps.has(rows)]
        cap = Encoder(dev)(list(D.caps.get(rows)))  # the sentence alone, as the bench's follow reads it
    else:
        rows = rows[np.diff(D.tx["off"])[D.row_img[rows]] > 0]
        cap = D.caption(rows, np.random.default_rng(0))
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net = O.Net(r.arch)
    net.load_state_dict({k.removeprefix("module."): v for k, v in ck["ema"].items() if k != "n_averaged"})
    net.eval().to(dev)
    print(f"{a.ckpt} step {ck['step']} ({ck['t'] / 60:.0f} train-min), {len(rows)} caption rows", flush=True)
    g = gaps(net, D, rows, r, cap)
    res = {"ckpt": a.ckpt, "step": ck["step"], "train_min": round(ck["t"] / 60, 1), "rows": int(len(rows))}
    res["plan"] = summary(g["plan"][:, 0], "plan, first state")
    names = [f"{s}x{s}" for s in [1 << i for i in range(len(r.arch.pyr))]] + ["plan16"]
    res["plan_levels"] = {n: float(np.nanmean(g["plan"][:, i + 1])) for i, n in enumerate(names)}
    print("each plan level's mean gap:", "  ".join(f"{n} {v:.3f}" for n, v in res["plan_levels"].items()))
    res["pal0"] = summary(g["pal0"][:, 0], "palette, everything hidden")
    res["pal2"] = summary(g["pal2"][:, 0], "palette, real 1x1 and 2x2 given")
    res["row_gaps"] = {"plan": g["plan"][:, 0].tolist(), "pal0": g["pal0"][:, 0].tolist(),
                       "pal2": g["pal2"][:, 0].tolist()}
    if a.base:
        b = json.load(open(a.base))
        res["base"], res["change"] = a.base, {}
        for k, v in res["row_gaps"].items():
            d = np.asarray(v) - np.asarray(b["row_gaps"][k])
            boot = np.random.default_rng(0).choice(d, (2000, len(d))).mean(1)
            res["change"][k] = [float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
            print(f"paired change {k}: {d.mean():+.3f} [{res['change'][k][1]:+.3f}, {res['change'][k][2]:+.3f}] against "
                  f"{b['train_min']:.0f} train-min", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
