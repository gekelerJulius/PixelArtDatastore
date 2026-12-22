"""Does a one3_words checkpoint read the caption sentence, or only the tags (todo 222 B)? The bench rows' held CE
per group under held()'s fixed masks, the same rows and masks under each text, paired by row:

    none     no words (the fork's start: its -8 word bias reads as the parent on no caption)
    tags     the row's tags alone (", ".join(nouns) + "."), the text 91% of the first words run's rows trained on
    caption  the Qwen3-VL sentence alone
    both     sentence then tags, as compose() writes them when it keeps both
    compose  compose()'s draw (the eval's and the run's held probe's text since every bench row has a caption)

tags against none is the architecture's gain on the parent's kind of condition; caption against tags says whether
the sentence adds to the nouns or is read as noise (the run trained on few sentences until the cache grows).

    env -u PYTHONPATH .venv/bin/python probes/palette/words_cond.py CKPT [CKPT ...] [--weights ema|net] \
        [--first 256] [--set 'train.data="..."'] --out OUT.json
"""
import argparse
import json
import sys

import numpy as np
import torch

sys.path[:0] = ["."]
from pad.gen import config
from pad.gen import one3 as O
from pad.gen.words import compose
from pad.util import boot

MODES = ("none", "tags", "caption", "both", "compose")


def texts(D, rows):
    """-> {mode: [str]} each bench row's text under each mode"""
    caps, tags = D.caps.get(np.asarray(rows)), D.tags(rows)
    tg = [", ".join(t) + "." if len(t) else "" for t in tags]
    rng = np.random.default_rng(0)  # held()'s draw: the run's probe saw these compose() texts
    return {"none": [""] * len(rows), "tags": tg, "caption": list(caps),
            "both": [" ".join(p for p in (c, t) if p) for c, t in zip(caps, tg)],
            "compose": [compose(c, t, rng) for c, t in zip(caps, tags)]}


@torch.no_grad()
def per_row(net, m, pal, taste, geo, plan, sig, a, phase_a, pal_joint):
    """-> {group: (rows,) CE}: held()'s groups and frontier levels (one3._held), kept per row so modes pair"""
    torch.manual_seed(0)  # held()'s masks
    x, px, qx, use = O.hide(m, pal, np.random.default_rng(1), 1.0, plan=plan, pk=a.pk, pyr=a.pyr, pyr_w=a.pyr_w,
                            pal_w=a.pal_w, phase_a=phase_a, pal_joint=pal_joint)
    n, B = len(m), 32
    gs = [O.loss(net, m[i:i + B], pal[i:i + B], x[i:i + B], px[i:i + B], sig[i:i + B], taste[i:i + B],
                 geo[i:i + B], True, [u[i:i + B] for u in plan], [u[i:i + B] for u in qx],
                 [u[i:i + B] for u in use]) for i in range(0, n, B)]
    names = ("pix", "pal", "plan", *(f"plan{2 ** i}" for i in range(len(a.pyr))), "plan16")
    out = {k: torch.cat(v).float().numpy() for k, v in zip(names, zip(*gs))}
    xh, ph = torch.where(m == O.PAD, O.PAD, O.MASK), torch.full_like(pal, O.CMASK)
    for j, (q, k) in enumerate(zip(plan, [*a.pyr, a.pk])):
        qx = [u if i < j else torch.where(u == kk + 1, u, kk + 2) for i, (u, kk) in enumerate(zip(plan, [*a.pyr, a.pk]))]
        r = [O.loss(net, m[i:i + B], pal[i:i + B], xh[i:i + B], ph[i:i + B], sig[i:i + B], taste[i:i + B],
                    geo[i:i + B], True, [u[i:i + B] for u in plan], [u[i:i + B] for u in qx])[3 + j]
             for i in range(0, n, B)]
        out[f"front{q.shape[1]}"] = torch.cat(r).float().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--recipe", default="pad/gen/recipes/one3_words.toml")
    ap.add_argument("--caps", default="caps.npz", help="the caption cache under data")
    ap.add_argument("--weights", default="ema", choices=("ema", "net"))
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--first", type=int, default=256)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    rw = config.load(a.recipe, O.Train, a.set)
    D = O.Data(rw.data, "cpu", rw.rej, plan=True, pyr=rw.arch.pyr, pk=rw.arch.pk, words=a.caps)
    if rw.crop_text:
        D.crops()
    rows = O.bench(D)[:a.first]
    have = D.caps.has(rows)
    rows = rows[have]  # a sentence to compare: rows without one read the same under caption as under none
    T = texts(D, rows)
    from pad.gen.words import Encoder
    enc = Encoder("cpu")
    W = {k: enc(v) for k, v in T.items()}
    del enc
    m, pal, _, taste, geo, plan = D.batch(rows, np.random.default_rng(0), flip=False)
    out = {"rows": int(len(rows)), "bench_with_caption": float(have.mean()), "weights": a.weights,
           "example": {k: v[:2] for k, v in T.items()}, "ckpts": {}}
    for path in a.ckpts:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = O.Net(rw.arch).eval()
        sd = {k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in ck[a.weights].items()
              if k != "n_averaged"}
        net.load_state_dict(sd)
        step, t = ck.get("step"), ck.get("t")
        del ck
        res = {k: per_row(net, m, pal, taste, geo, plan, W[k], rw.arch, rw.phase_a, rw.pal_joint) for k in MODES}
        r = {"step": step, "train_min": None if t is None else round(t / 60, 1),
             "mean": {k: {g: float(np.nanmean(v)) for g, v in res[k].items()} for k in MODES}, "diff": {}}
        for k, base in (("tags", "none"), ("caption", "tags"), ("both", "tags"), ("compose", "tags"),
                        ("caption", "none")):
            for g in res[k]:
                d = res[k][g] - res[base][g]
                ok = ~np.isnan(d)
                r["diff"][f"{g}: {k} - {base}"] = [float(d[ok].mean()), *map(float, boot(np.mean, d[ok]))]
        out["ckpts"][path] = r
        print(json.dumps({"ckpt": path, **{kk: r[kk] for kk in ("step", "train_min")},
                          **{kk: [round(x, 4) for x in v] for kk, v in r["diff"].items()
                             if kk.split(":")[0] in ("pix", "pal", "plan", "plan1", "front1")}}, indent=1), flush=True)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
