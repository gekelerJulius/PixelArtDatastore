"""Does a one3_words checkpoint's palette read the caption (todo 222, after the words ladder)? The ladder put the
follow gap in the drawn palette: the real plan alone took follow top5 from .078 to .129, the real palette on top to
.438 (reals .859). words_cond.py read the palette CE barely moved by any text (-0.05 nats under the sentence against
-1.3 at the 1 x 1 plan level). This reads where: per palette slot (slot 0 is the commonest colour by area) and per
text, paired by row, in the two states the draw's palette is committed from:

    front  everything hidden: plan, palette, pixels (the draw's start; the caption is all there is)
    plan   every real plan level given, the palette and pixels hidden (where the ladder's L4 draws its palette)

Per slot group: the channel CE over the slots the image uses, the predicted colour's RGB distance to the real one (the
expectation of each channel's distribution over its 256 values), and the NONE CE over the slots it does not use (how
many colours). The texts are words_cond.py's: none, tags, caption (the Qwen3-VL sentence), compose (the eval's draw).
A slot the caption names ("a peach background") should move under the sentence; if slot 0 does not, the palette's
path to the word tokens is the gap, not its steps.

With --ceiling, also: how often does the sentence name a colour near the real one? Each colour word the bench row's sentence
holds (a fixed lexicon, CSS-like RGB, "light"/"dark" ignored) against slot 0 and slot 1: the nearest named colour's
RGB distance, against the training mean's. A bound on what a reader of the words could get, not a fit.

--ceiling N: does the sentence say the colour at all? A ridge regression from the sentence's mean Qwen3 state to slot
0's and slot 1's RGB, fitted on N captioned training rows (5-fold, then on all of them for the bench rows), against
the training mean and against the net's expected colour on the bench rows (front, caption). The net's expectation and
the ridge's prediction are both a point fit to squared error, so their RGB distances compare.

    env -u PYTHONPATH .venv/bin/python probes/palette/words_pal.py CKPT [--weights ema|net] [--first 64] \
        [--set 'train.data="..."'] [--ceiling 4000] [--share] --out OUT.json
"""
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = ["."]
from pad.gen import config  # noqa: E402
from pad.gen import one3 as O  # noqa: E402
from pad.util import boot  # noqa: E402

sys.path[:0] = ["probes/palette"]
from words_cond import texts  # noqa: E402

MODES = ("none", "tags", "caption", "compose")
GROUPS = {"s0": (0, 1), "s1": (1, 2), "s2-3": (2, 4), "s4-7": (4, 8), "s8-15": (8, 16), "s16+": (16, O.K)}
STATES = ("front", "plan")


@torch.no_grad()
def per_slot(net, m, pal, plan, sig, taste, geo, a, state, B=16, keep_ev=False):
    """-> (ce (n, K) mean channel CE of each slot, dist (n, K) predicted colour's RGB distance, none_ce (n, K) the
    NONE CE): the palette wholly hidden, the pixels too, the plan hidden (front) or real (plan)"""
    dv = next(net.parameters()).device  # the card when there is one: a T4 beside a trainer, not its CPU cores
    m, pal, sig, taste, geo = (x.to(dv) for x in (m, pal, sig, taste, geo))
    plan = [q.to(dv) for q in plan]
    ks = [*a.pyr, a.pk]
    planx = [torch.where(q == k + 1, q, k + 2) for q, k in zip(plan, ks)] if state == "front" else list(plan)
    xh, ph = torch.where(m == O.PAD, O.PAD, O.MASK), torch.full_like(pal, O.CMASK)
    ces, ds, evs = [], [], []
    for i in range(0, len(m), B):
        sl = slice(i, i + B)
        _, cl, _ = net(xh[sl], ph[sl], sig[sl], taste[sl], geo[sl], [q[sl] for q in planx])
        ces.append(F.cross_entropy(cl.permute(0, 3, 1, 2), pal[sl], reduction="none").mean(-1))  # (b, K)
        p = cl[..., :O.NONE].float().softmax(-1)  # each channel's value given it is a colour
        ev = (p * torch.arange(O.NONE, dtype=p.dtype, device=dv)).sum(-1)  # (b, K, 3)
        ds.append((ev - pal[sl].clamp(max=255).float()).norm(dim=-1))
        evs.append(ev)
    return torch.cat(ces).cpu().numpy(), torch.cat(ds).cpu().numpy(), torch.cat(evs).cpu().numpy() if keep_ev else None


LEX = {"black": (0, 0, 0), "white": (255, 255, 255), "grey": (128, 128, 128), "gray": (128, 128, 128),
       "silver": (192, 192, 192), "red": (200, 30, 30), "crimson": (220, 20, 60), "maroon": (128, 0, 0),
       "pink": (255, 160, 190), "magenta": (255, 0, 255), "purple": (128, 50, 160), "violet": (150, 90, 200),
       "lavender": (200, 180, 240), "blue": (40, 80, 220), "navy": (0, 0, 128), "cyan": (0, 220, 230),
       "teal": (0, 128, 128), "turquoise": (64, 224, 208), "green": (40, 160, 50), "lime": (150, 230, 50),
       "olive": (128, 128, 0), "yellow": (250, 220, 40), "gold": (230, 180, 40), "golden": (230, 180, 40),
       "orange": (250, 140, 30), "peach": (255, 200, 160), "beige": (230, 210, 170), "tan": (210, 180, 140),
       "brown": (130, 80, 40), "cream": (255, 250, 210), "khaki": (195, 176, 145), "salmon": (250, 128, 114),
       "coral": (255, 127, 80), "rust": (183, 65, 14), "indigo": (75, 0, 130), "mint": (170, 240, 200),
       "sky": (135, 206, 235), "ivory": (255, 255, 240), "bronze": (205, 127, 50), "copper": (184, 115, 51),
       "amber": (255, 191, 0), "aqua": (0, 255, 255), "emerald": (80, 200, 120), "scarlet": (255, 36, 0)}


def named(caps, real, used, mu):
    """-> {share: rows whose sentence names a colour, nearest: [slot 0, slot 1] mean RGB distance of the nearest named
    colour on those rows, mean: the training mean's on the same rows}"""
    import re
    near, base, n = [[], []], [[], []], 0
    for c, r, u in zip(caps, real, used):
        cols = [LEX[w] for w in re.findall(r"[a-z]+", c.lower()) if w in LEX]
        if not cols:
            continue
        n += 1
        cv = np.array(cols, np.float32)
        for j in range(2):
            if u[j]:
                near[j].append(float(np.linalg.norm(cv - r[j], axis=-1).min()))
                base[j].append(float(np.linalg.norm(r[j] - mu[j])))
    return {"share": n / max(len(caps), 1), "nearest": [float(np.mean(v)) for v in near],
            "mean": [float(np.mean(v)) for v in base]}


def ceiling(D, enc, bench_rows, n, B=64):
    """-> {cv: {mean, ridge}, bench: {mean, ridge}} slot 0's and 1's RGB distance (mean over rows using the slot):
    a ridge from the sentence's mean Qwen3 state, 5-fold on N captioned training rows, and fitted on all of them for
    BENCH_ROWS"""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import cross_val_predict
    if getattr(D, "pool", None) is None:
        D.words_pool()
    pool = D.pool[D.caps.has(D.pool)]
    rows = np.sort(np.random.default_rng(0).choice(pool, n, replace=False))

    def feats(rr):
        caps = list(D.caps.get(np.asarray(rr)))
        out = []
        for i in range(0, len(caps), B):
            h = enc(caps[i:i + B]).float()
            on = (h.abs().sum(-1) > 0).float()[..., None]
            out.append(((h * on).sum(1) / on.sum(1).clamp(min=1)).cpu().numpy())
        return np.concatenate(out)

    def target(rr):
        rr = np.asarray(rr)  # the palettes alone, as Data.batch reads them: a slot past the image's count is unused
        return D.pals[rr][:, :2].astype(np.float32), np.arange(2)[None] < D.npal[rr][:, None]

    X, (Y, U) = feats(rows), target(rows)
    Xb, (Yb, Ub) = feats(bench_rows), target(bench_rows)
    res = {"n": int(n), "cv": {"mean": [], "ridge": []}, "bench": {"mean": [], "ridge": []}}
    for j in range(2):
        u = U[:, j]
        r = RidgeCV(alphas=np.logspace(-1, 4, 11))
        pr = cross_val_predict(r, X[u], Y[u, j], cv=5)
        mu = Y[u, j].mean(0)
        res["cv"]["mean"].append(float(np.linalg.norm(Y[u, j] - mu, axis=-1).mean()))
        res["cv"]["ridge"].append(float(np.linalg.norm(Y[u, j] - pr, axis=-1).mean()))
        r.fit(X[u], Y[u, j])
        ub = Ub[:, j]
        res["bench"]["mean"].append(float(np.linalg.norm(Yb[ub, j] - mu, axis=-1).mean()))
        res["bench"]["ridge"].append(float(np.linalg.norm(Yb[ub, j] - r.predict(Xb[ub]), axis=-1).mean()))
    mu = [Y[U[:, j], j].mean(0) for j in range(2)]
    res["named_bench"] = named(list(D.caps.get(np.asarray(bench_rows))), Yb, Ub, mu)
    res["named_train"] = named(list(D.caps.get(rows)), Y, U, mu)
    return res


def share(D, rows, rw, n=8):
    """-> {by_token, by_pixel: [slot 0's, slots 0-3's] share of the palette term's weight}: the recipe's hide() on
    ROWS (N seeds), each row's hidden channel tokens weighted as loss() weights them (by token: 1 / hidden; by pixel:
    the slot's pixels / the hidden tokens' pixels), the shares averaged over the rows the term reads"""
    m, pal, *_, plan = D.batch(rows, np.random.default_rng(0), flip=False)
    a = rw.arch
    px_on = torch.stack([(m == k).flatten(1).sum(1) for k in range(O.K)], 1).float()
    tok, pix = [], []
    for sd in range(n):
        torch.manual_seed(sd)
        _, px, _, use = O.hide(m, pal, np.random.default_rng(sd), rw.rp, rw.pe, plan, rw.pp, a.pk, a.pyr, a.pyr_w,
                               a.pal_w, rw.phase_a, rw.pal_joint, rw.front, rw.sparse, rw.sparse_t, rw.texp, rw.tmix)
        hc = ((px == O.CMASK) & use[1][:, None, None]).float()
        w = px_on[..., None] * hc
        ok = w.sum((1, 2)) > 0
        for out, v in ((tok, hc), (pix, w)):
            per = v.sum(2) / v.sum((1, 2)).clamp(min=1e-6)[:, None]  # (b, K) each slot's share of the row's term
            out.append(torch.stack([per[:, 0], per[:, :4].sum(1)], 1)[ok])
    return {"by_token": torch.cat(tok).mean(0).tolist(), "by_pixel": torch.cat(pix).mean(0).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--recipe", default="pad/gen/recipes/one3_words.toml")
    ap.add_argument("--caps", default="caps.npz", help="the caption cache under data")
    ap.add_argument("--weights", default="ema", choices=("ema", "net"))
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--first", type=int, default=64)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--share", action="store_true", help="only slot 0's share of the palette term, by token and by "
                    "pixel, under the recipe's hide(): no net")
    ap.add_argument("--ceiling", type=int, default=0, help="captioned training rows for the ridge ceiling; 0 skips it")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    rw = config.load(a.recipe, O.Train, a.set)
    D = O.Data(rw.data, "cpu", rw.rej, plan=True, pyr=rw.arch.pyr, pk=rw.arch.pk, words=a.caps)
    if rw.crop_text:
        D.crops()
    rows = O.bench(D)[:a.first]
    rows = rows[D.caps.has(rows)]
    if a.share:
        v = share(D, rows, rw)
        print("share (slot 0, slots 0-3): " + json.dumps(v), flush=True)
        json.dump(v, open(a.out, "w"), indent=1)
        return
    T = texts(D, rows)
    from pad.gen.words import Encoder
    from pad.util import device
    dev = device()
    enc = Encoder(dev)
    W = {k: enc(T[k]) for k in MODES}
    C = ceiling(D, enc, rows, a.ceiling) if a.ceiling else None
    if C is not None:
        print("ceiling: " + json.dumps(C), flush=True)
    del enc
    m, pal, _, taste, geo, plan = D.batch(rows, np.random.default_rng(0), flip=False)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net = O.Net(rw.arch).eval().to(dev)
    net.load_state_dict({k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in ck[a.weights].items()
                         if k != "n_averaged"})
    net.to(dev)
    step, t = ck.get("step"), ck.get("t")
    del ck
    used = (pal < O.NONE).all(-1).numpy()  # (n, K): the slots the image uses
    out = {"ckpt": a.ckpt, "step": step, "train_min": None if t is None else round(t / 60, 1), "rows": int(len(rows)),
           "weights": a.weights, "colours_mean": float(used.sum(1).mean()), "states": {}}
    for st in STATES:
        R = {k: per_slot(net, m, pal, plan, W[k], taste, geo, rw.arch, st) for k in MODES}
        res = {"mean": {}, "diff": {}}
        for k in MODES:
            ce, d = R[k][:2]
            for g, (lo, hi) in GROUPS.items():
                u = used[:, lo:hi]
                res["mean"][f"{k} {g}"] = {"ce": float(ce[:, lo:hi][u].mean()), "dist": float(d[:, lo:hi][u].mean()),
                                           "none_ce": float(ce[:, lo:hi][~u].mean()) if (~u).any() else None}
        for k, base in (("tags", "none"), ("caption", "none"), ("caption", "tags"), ("compose", "none")):
            for g, (lo, hi) in GROUPS.items():
                u = used[:, lo:hi]
                for name, i in (("ce", 0), ("dist", 1)):
                    # a row's mean over its used slots in the group, paired by row; rows without one leave out
                    num = lambda v: np.where(u, v[:, lo:hi], 0).sum(1)
                    has = u.sum(1) > 0
                    dv = (num(R[k][i]) - num(R[base][i]))[has] / u.sum(1)[has]
                    res["diff"][f"{g} {name}: {k} - {base}"] = [float(dv.mean()), *map(float, boot(np.mean, dv))]
        out["states"][st] = res
        print(f"== {st} (rows {len(rows)}, {out['colours_mean']:.1f} colours an image)", flush=True)
        for g in GROUPS:
            print(f"  {g:6s} " + "  ".join(f"{k} ce {res['mean'][f'{k} {g}']['ce']:.3f} d {res['mean'][f'{k} {g}']['dist']:5.1f}"
                                         for k in MODES), flush=True)
        for kk, v in res["diff"].items():
            if kk.split(" ")[0] in ("s0", "s1", "s2-3", "s16+") and ("caption - none" in kk or "tags - none" in kk):
                print(f"    {kk:28s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]", flush=True)
        json.dump(out, open(a.out, "w"), indent=1)
    if C is not None:
        ev = per_slot(net, m, pal, plan, W["caption"], taste, geo, rw.arch, "front", keep_ev=True)[2]
        u = used[:, :2]
        real = pal[:, :2].clamp(max=255).float().numpy()
        C["bench"]["net_front_caption"] = [float(np.linalg.norm(ev[:, j] - real[:, j], axis=-1)[u[:, j]].mean())
                                           for j in range(2)]
        out["ceiling"] = C
        print("ceiling (slot 0, slot 1 RGB distance): " + json.dumps(C), flush=True)
    ex = []  # what a caption names against what the palette predicts for slot 0, a few rows
    for j in range(min(4, len(rows))):
        ex.append({"caption": T["caption"][j], "real_s0": pal[j, 0].tolist()})
    out["examples"] = ex
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
