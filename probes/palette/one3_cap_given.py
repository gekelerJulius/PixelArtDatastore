"""Where does a draw lose its caption? (todo/219, caption following; owner 2026-12-12)

  CE (default, a few minutes)  each plan level's held CE at its draw-time frontier (the coarser levels given, as
                               held() reads front*) and the phase B pixels' (held()'s masks), conditioned on the
                               image vector, the row's own composed caption, another row's caption and no text. Own
                               minus shuffled is what the caption tells the model at that state: the pressure CE puts
                               on following it, and what a contrastive term would push.
  --draw N                     N bench rows drawn from their caption with nothing given, the real 1 x 1 code given,
                               the real 1 x 1 and 2 x 2 given, and every plan level given; cap_follow_* of each (the
                               draw's SigLIP2 vector against the N captions) and of the reals. If giving the top
                               brings following back, the first commitment loses the caption; if not, the levels
                               below drift from it. CPU: about 10 minutes per 32 rows and setting.

    taskset -c 8-19 env -u PYTHONPATH HF_HUB_OFFLINE=1 .venv/bin/python probes/palette/one3_cap_given.py CKPT [--draw 128]

  --first N: the first N caption rows of the 256-row bench instead of a bench of --rows (todo/221 read 64 of them on
  one3_pyr13 at 2355 train-min with --recipe pad/gen/recipes/one3_pyr13.toml --first 64)
  --kind whole|window: one kind of row only (weakness review 2026-12-16: a window's caption is a noun bag off its own
  vector, a whole image's the composed caption deploy gives); --rowfile NPZ reads the union of its row arrays
"""
import argparse
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path[:0] = ["."]
from pad.gen import config  # noqa: E402
from pad.gen import one3 as O  # noqa: E402


def conds(D, rows, sig):
    """-> {name: (b, SIG)} on the rows that have a caption: image vector, own caption, a shuffled one, none"""
    cap = D.caption(rows, np.random.default_rng(0))
    return {"image": sig, "own": cap, "shuffled": cap.roll(1, 0), "none": torch.zeros_like(sig)}


@torch.no_grad()
def ce_table(net, D, rows, r):
    a = net.arch
    m, pal, sig, taste, geo, plan = D.batch(rows, np.random.default_rng(0), flip=False)
    x, px, qx, use = O.hide(m, pal, np.random.default_rng(1), 1.0, plan=plan, pk=a.pk, pyr=a.pyr, pyr_w=a.pyr_w,
                            pal_w=a.pal_w, phase_a=r.phase_a, pal_joint=r.pal_joint)
    ks = [*a.pyr, a.pk]
    names = [f"front{q.shape[1]}" for q in plan] + ["pix"]
    out = {}
    for cn, cv in conds(D, rows, sig).items():
        vals = []
        for j in range(len(plan)):  # held()'s frontier: level j and everything finer hidden
            q2 = [u if i < j else torch.where(u == kk + 1, u, kk + 2) for i, (u, kk) in enumerate(zip(plan, ks))]
            xh, ph = torch.where(m == O.PAD, O.PAD, O.MASK), torch.full_like(pal, O.CMASK)
            v = [O.loss(net, m[i:i + 32], pal[i:i + 32], xh[i:i + 32], ph[i:i + 32], cv[i:i + 32], taste[i:i + 32],
                        geo[i:i + 32], True, [u[i:i + 32] for u in plan], [u[i:i + 32] for u in q2])[3 + j]
                 for i in range(0, len(rows), 32)]
            vals.append(float(torch.cat(v).nanmean()))
        v = [O.loss(net, m[i:i + 32], pal[i:i + 32], x[i:i + 32], px[i:i + 32], cv[i:i + 32], taste[i:i + 32],
                    geo[i:i + 32], True, [u[i:i + 32] for u in plan], [u[i:i + 32] for u in qx],
                    [u[i:i + 32] for u in use])[0] for i in range(0, len(rows), 32)]
        vals.append(float(torch.cat(v).nanmean()))
        out[cn] = vals
        print(f"  {cn} done", flush=True)
    print(f"{'nats':>10} " + " ".join(f"{n:>8}" for n in names))
    for cn, vals in out.items():
        print(f"{cn:>10} " + " ".join(f"{v:8.4f}" for v in vals))
    print(f"{'shuf-own':>10} " + " ".join(f"{s - o:8.4f}" for s, o in zip(out["shuffled"], out["own"])))
    print(f"{'none-own':>10} " + " ".join(f"{s - o:8.4f}" for s, o in zip(out["none"], out["own"])))


@torch.no_grad()
def follow_given(net, D, rows, r, spec):
    from pad.gen.judges import Heads
    TJ = Heads("cpu")
    m, pal, sig, taste, geo, plan = D.batch(rows, np.random.default_rng(0), flip=False)
    size = torch.from_numpy(D.ix[rows][:, 2:4])
    cv = D.caption(rows, np.random.default_rng(0))
    T = cv.float().numpy()
    rr = [O.render(m[j].numpy(), pal[j].numpy(), *(int(v) for v in size[j]))[1] for j in range(len(rows))]
    res = {"real": O.follow(TJ(rr)["vec"], T, "")}
    print("real " + "  ".join(f"{k} {v:.4f}" for k, v in res["real"].items()), flush=True)
    n = len(plan)
    for name, g in (("free", []), ("top", plan[:1]), ("top+2x2", plan[:2]), ("all plan", plan[:n])):
        t0 = time.time()
        _, ims4 = O._draws(net, cv, taste, geo, size, spec, 0, given=g)
        res[name] = O.follow(TJ(ims4)["vec"], T, "")
        print(f"{name} ({time.time() - t0:.0f} s) " + "  ".join(f"{k} {v:.4f}" for k, v in res[name].items()),
              flush=True)
    print(f"chance top1 {1 / len(rows):.4f} top5 {5 / len(rows):.4f} (rows with a caption: "
          f"{int((np.abs(T).sum(1) > 0).sum())})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--recipe", default="pad/gen/recipes/one3_pyr6.toml")
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--draw", type=int, default=0, help="also the follow draws on this many bench rows")
    ap.add_argument("--spec", default=O.EVAL_DRAW + ",asteps=16")
    ap.add_argument("--first", type=int, default=0, help="the first N caption rows of bench(D) (overrides --rows)")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--rowfile", default="", help="an npz of row arrays: their union instead of bench(D)")
    ap.add_argument("--kind", choices=["", "whole", "window"], default="",
                    help="only whole images (composed captions) or only windows (noun-bag captions)")
    ap.add_argument("--data", default="", help="the data root instead of the recipe's")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    r = config.load(a.recipe, O.Train, [])
    D = O.Data(a.data or r.data, "cpu", r.rej, plan=True, pyr=r.arch.pyr, pk=r.arch.pk, text=r.text, pw=tuple(r.pw))
    if r.crop_text:  # a window row's vector is the tower on the window, as training reads it
        D.crops()
    ema = torch.optim.swa_utils.AveragedModel(O.Net(r.arch))
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ema.load_state_dict(ck["ema"])
    net = ema.module.eval()
    print(f"{a.ckpt} step {ck['step']} ({ck['t'] / 60:.0f} train-min)", flush=True)
    if a.rowfile:
        z = np.load(a.rowfile)
        rows = np.unique(np.concatenate([z[k] for k in z]))
    else:
        rows = O.bench(D, 256 if a.first else a.rows)
    if a.kind:
        rows = rows[D.win[rows] == (a.kind == "window")]
    rows = rows[np.diff(D.tx["off"])[D.row_img[rows]] > 0][:a.first or None]
    print(f"{len(rows)} bench rows with a caption", flush=True)
    ce_table(net, D, rows, r)
    if a.draw:
        follow_given(net, D, rows[:a.draw], r, O.parse_draw(a.spec, pe=r.pe, pp=r.pp))


if __name__ == "__main__":
    main()
