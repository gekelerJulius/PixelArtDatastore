"""Does one3_words' fork read as its parent before a step (todo 222 B's gate)? The parent's checkpoint grown into the
words recipe (one3_grow), then the bench rows' held CE per group, paired by row: the parent on no caption (the
path the fork's -8 word bias starts it on), the parent on its own caption vector, and the fork on the words of
each row's composed caption (pad.gen.words). The fork should sit on the first within noise, and the gap to the
second is what the words have to win back.

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/palette/one3_words_fork.py CKPT [--caps caps.npz] \
        [--first 64] [--set 'train.data="..."'] --out OUT.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path[:0] = ["."]
from pad.gen import config
from pad.gen import one3 as O
from pad.util import boot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--old", default="pad/gen/recipes/one3_pyr13.toml")
    ap.add_argument("--recipe", default="pad/gen/recipes/one3_words.toml")
    ap.add_argument("--caps", default="", help="the caption cache under data; '' writes one with no caption (tags only)")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--first", type=int, default=64)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    import importlib.util
    spec = importlib.util.spec_from_file_location("one3_grow", "probes/palette/one3_grow.py")
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    ro, rw = config.load(a.old, O.Train, a.set), config.load(a.recipe, O.Train, a.set)
    caps = a.caps
    if not caps:  # one captioned row of each kind, so Data takes the words path; the bench rows read tags alone
        from pad.gen.words import build
        kind = np.load(f"{rw.data}/kind.npy")
        z = np.load(f"{rw.data}/side.npz")
        pool = np.flatnonzero(~z["held2"] & ~(z["rej"][z["row_img"]] >= rw.rej))
        caps = "_fork_caps.npz"
        build({int(pool[kind[pool] == 0][0]): "", int(pool[kind[pool] == 1][0]): ""}, f"{rw.data}/{caps}")
    D = O.Data(rw.data, "cpu", rw.rej, plan=True, pyr=rw.arch.pyr, pk=rw.arch.pk, words=caps)  # no text2: light
    if rw.crop_text:
        D.crops()
    Dv = O.Data(ro.data, "cpu", ro.rej, plan=True, pyr=ro.arch.pyr, pk=ro.arch.pk, text=ro.text, pw=tuple(ro.pw))
    if ro.crop_text:
        Dv.crops()
    rows = O.bench(D)[:a.first]
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    parent = O.Net(ro.arch)
    parent.load_state_dict({k[7:]: v for k, v in ck["ema"].items() if k.startswith("module.")})
    gk, added, n = G.grow(ck, ro, rw)
    fork = O.Net(rw.arch)
    fork.load_state_dict({k[7:]: v for k, v in gk["ema"].items() if k.startswith("module.")})
    del ck, gk
    print(f"grown: {len(added)} tensors, {n / 1e6:.2f}M params", flush=True)

    def per_row(net, D, sig_of):
        """-> {group: (rows,) CE} under held()'s masks, the condition from SIG_OF(m, sig, rows)"""
        torch.manual_seed(0)
        m, pal, sig, taste, geo, plan = D.batch(rows, np.random.default_rng(0), flip=False)
        x, px, qx, use = O.hide(m, pal, np.random.default_rng(1), 1.0, plan=plan, pk=rw.arch.pk, pyr=rw.arch.pyr,
                                pyr_w=rw.arch.pyr_w, pal_w=rw.arch.pal_w, phase_a=rw.phase_a,
                                pal_joint=rw.pal_joint)
        cond = sig_of(sig)
        out = []
        with torch.no_grad():
            for i in range(0, len(rows), 16):
                sl = slice(i, i + 16)
                out.append(O.loss(net.eval(), m[sl], pal[sl], x[sl], px[sl], cond[sl], taste[sl], geo[sl], True,
                                  [u[sl] for u in plan], [u[sl] for u in qx], [u[sl] for u in use]))
        names = ("pix", "pal", "plan")
        return {k: torch.cat(v).numpy() for k, v in zip(names, zip(*out))}

    texts = D.caption_text(rows, np.random.default_rng(0))
    res = {"none": per_row(parent, Dv, lambda s: s * 0),
           "vector": per_row(parent, Dv, lambda s: Dv.caption(rows, np.random.default_rng(0))),
           "fork": per_row(fork, D, lambda s: D.caption_words(rows, np.random.default_rng(0)))}
    out = {"rows": len(rows), "caps": a.caps or "none (tags only)", "example": texts[:3]}
    for g in ("pix", "pal", "plan"):
        for k in ("vector", "fork"):
            d = res[k][g] - res["none"][g]
            ok = ~np.isnan(d)
            out[f"{g}_{k}_minus_none"] = [float(np.nanmean(d)), *map(float, boot(np.mean, d[ok]))]
        out[f"{g}_none"] = float(np.nanmean(res["none"][g]))
    print(json.dumps(out, indent=1))
    json.dump(out, open(a.out, "w"), indent=1)
    if not a.caps:
        os.remove(f"{rw.data}/{caps}")


if __name__ == "__main__":
    main()
