"""At what scale does one3's pixel stage break a shape? Given the real plan and palette (the ladder's L5), the draws'
pixels are "speckle and fragments where the real has clean shapes" (todo 221), and the free draw's DINO FD32 gap is
mostly left at L5 (19.3 against 29.3 free and a 3.5 floor, todo 222). Rule 68: redraw real holes of growing size,
and the smallest size where the fill departs from the real is the scale of the error.

Each bench row keeps its real plan (every level), palette and pixels outside one square hole of S px placed at random
inside the image; the hole is drawn by phase B with the eval's sampler, from the row's own composed caption. Inside
the hole, against the real pixels there:
  frag   same-slot 4-connected regions per 100 pixels (CLEAR a region of its own), the fill's over the real's as a
         log ratio: above 0, the fill cuts the real's shapes into more pieces
  lone   the share of coloured pixels with no 4-neighbour of their slot, fill minus real
  same   the share of hole pixels equal to the real's (how much of the content the context pins)
The schedule counts the given pixels (draw()'s START), so under a fixed-step spec a small hole is committed in the
last pass or two, all at once: an arm with eb (EB-sampler) spreads the hole's own entropy over its passes instead, and
an 8 px hole at steps=64 is filled about a pixel a pass. A log ratio that falls to ~0 there puts the fragments in the
parallel commits, not in what the model knows. Otherwise, a log ratio already high at 8 px puts the error in local pixel modelling (the convs and the detail branch);
one that grows with the hole puts it in the global structure the trunk draws.

    env -u PYTHONPATH .venv/bin/python probes/palette/one3_holes.py CKPT --out OUT.json [--sizes 8,16,32,64,128]
        [--first 32] [--recipe R] [--spec S] [--set ...]
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
from scipy import ndimage

sys.path[:0] = ["."]
from pad.gen import config
from pad.gen import one3 as O
from pad.util import boot


def regions(a):
    """-> same-value 4-connected regions in A (2-D ints)"""
    n = 0
    for v in np.unique(a):
        n += ndimage.label(a == v)[1]
    return n


def lone(a):
    p = np.pad(a, 1, constant_values=-1)
    same = sum((p[1 + dy:p.shape[0] - 1 + dy, 1 + dx:p.shape[1] - 1 + dx] == a)
               for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)))
    col = a < O.K
    return float((same[col] == 0).mean()) if col.any() else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--recipe", default="pad/gen/recipes/one3_words.toml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--spec", default="ps=2,tend=0.6,pclock=1,asteps=16,carry=0,cfg=2")
    ap.add_argument("--sizes", default="8,16,32,64,128")
    ap.add_argument("--first", type=int, default=32)
    ap.add_argument("--weights", default="ema", choices=("ema", "net"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    r = config.load(a.recipe, O.Train, a.set)
    D = O.Data(r.data, "cpu", r.rej, plan=True, pyr=r.arch.pyr, pk=r.arch.pk, text=r.text, pw=tuple(r.pw),
               words=r.words)
    D.crops()
    rows = O.bench(D)[:a.first]
    m, pal, _, taste, geo, plan = D.batch(rows, np.random.default_rng(0), flip=False)
    sig = D.caption_words(rows, np.random.default_rng(0))  # held()'s and the eval's composed caption
    D.enc = None
    size = torch.from_numpy(D.ix[rows][:, 2:4].astype(np.int64))
    net = O.Net(r.arch).eval()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    pre = "module." if a.weights == "ema" else ""
    net.load_state_dict({k.removeprefix(pre).removeprefix("_orig_mod."): v for k, v in ck[a.weights].items()
                         if k != "n_averaged" and k.startswith(pre)})
    step = ck.get("step")
    del ck
    spec = O.parse_draw(a.spec, pe=r.pe)
    out = {"ckpt": a.ckpt, "step": step, "rows": int(len(rows)), "spec": a.spec, "sizes": {}}
    rng = np.random.default_rng(5)
    for s in (int(v) for v in a.sizes.split(",")):
        t0 = time.time()
        hole = torch.zeros(m.shape, dtype=torch.bool)
        ok = np.zeros(len(rows), bool)
        for j, (h, w) in enumerate(size.tolist()):
            if min(h, w) < s:
                continue
            y, x = rng.integers(0, h - s + 1), rng.integers(0, w - s + 1)
            hole[j, y:y + s, x:x + s] = True
            ok[j] = True
        x0 = torch.where(hole, O.MASK, m)
        xd, _ = O.draw(net, sig, taste, geo, size, spec, seed=11, start=(x0, pal), given=list(plan), phases="B")
        fr, lo, sm = [], [], []
        for j in np.flatnonzero(ok):
            hj = hole[j].numpy()
            ys, xs = np.nonzero(hj)
            sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
            fill, real = xd[j].numpy()[sl], m[j].numpy()[sl]
            fr.append(np.log(regions(fill) / regions(real)))
            lo.append(lone(fill) - lone(real))
            sm.append(float((fill == real).mean()))
        fr, lo, sm = map(np.array, (fr, lo, sm))
        res = {"n": int(ok.sum()), "secs": round(time.time() - t0),
               "frag_logratio": [float(fr.mean()), *map(float, boot(np.mean, fr))],
               "frag_ratio_geo": float(np.exp(fr.mean())),
               "lone_diff": [float(lo.mean()), *map(float, boot(np.mean, lo))], "same": float(sm.mean()),
               "rows": rows[ok].tolist(), "per_row": {"frag_log": fr.tolist(), "lone": lo.tolist()}}
        out["sizes"][s] = res
        print(f"hole {s:3d} px  n {res['n']:3d}  frag x{res['frag_ratio_geo']:.2f}  log {res['frag_logratio'][0]:+.3f} "
              f"[{res['frag_logratio'][1]:+.3f}, {res['frag_logratio'][2]:+.3f}]  lone {res['lone_diff'][0]:+.4f}  "
              f"same {res['same']:.3f}  {res['secs']}s", flush=True)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
