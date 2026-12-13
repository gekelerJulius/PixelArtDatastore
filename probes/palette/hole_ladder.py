"""The hole test (todo/211, idea-survey 09): does A's local drawing fail, or only its whole draw?

A bench window keeps its real links everywhere except one k x k hole placed on a boundary (its position drawn with
weight = the real cuts inside it, and a ring of r = max(4, k // 4) inside the window around it). A redraws only the
hole (draw.draw_a's `known`) at the deploy draw's settings (sq schedule, revise 0.3), with steps scaled to the hole:
S = max(32, 512 * k^2 / 4096), so 2-32 links commit a step, as the deploy draw's 24 on average. Region B paints all
three arms with the bench real's own palette:

* test: A's hole links, B seed s;
* control: the real links, the same B seed s;
* floor: the real links, B seed s + 1 (B's own noise, the C2ST's floor);
* noise: the hole's links coin flips at the window's real join rate, B seed s (the C2ST's positive control: a judge
  that misses this has no power).

Two reads a hole size:

* **C2ST**: a small CNN told control crops from test crops (and, for the floor, control from floor crops), the crop the
  hole plus its ring. Out-of-fold AUC over 5 folds split by bench window, with a 95% bootstrap CI over windows.
* **Local stats inside the hole**, intensive, so the sizes compare with each other and with a full draw:
  * cut share of the hole's links;
  * lone pixels (no 4-neighbour join);
  * regions a hole pixel;
  * bad cuts a 1,000 hole links (a cut whose two ends the drawn joins connect).

  `--full DIR...` adds the same stats over whole windows from eval dirs' links.npz, as the full-draw rung.

    python -m probes.palette.hole_ladder A.pt B.pt --out DIR [--sizes 4,8,16,32] [--seeds 100,200,300,400] [--reps 4]
"""
import argparse
import json
import os

import numpy as np


def holes(ins, cut, k, r, rng):
    """-> (n, 2) top-left of each window's hole, -1 where none fits; weight = real cuts inside the hole"""
    n, G = ins.shape[:2]
    out = np.full((n, 2), -1)
    c = k + 2 * r
    for j in range(n):
        a = ins[j].astype(np.int64)
        ia = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        ic = np.pad(cut[j].astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        box = lambda I, s: I[s:, s:][:G - s + 1, :G - s + 1] - I[:-s, s:][:G - s + 1, :G - s + 1] \
            - I[s:, :-s][:G - s + 1, :G - s + 1] + I[:-s, :-s][:G - s + 1, :G - s + 1]
        full = box(ia, c) == c * c                                  # crop top-left (y, x): the whole crop inside
        w = box(ic, k)[r:r + full.shape[0], r:r + full.shape[1]] * full  # cuts inside the hole at that crop
        if w.sum() == 0:
            continue
        p = w.ravel() / w.sum()
        y, x = divmod(int(rng.choice(p.size, p=p)), full.shape[1])
        out[j] = y + r, x + r
    return out


def masks(pos, k, G, nl):
    """-> hole (n, G, G) bool and hid (n, G, G, nl) bool: a link is hidden when either end is in the hole"""
    import torch
    from pad.gen.edgecol import nets as N
    H = torch.zeros(len(pos), G, G, dtype=torch.bool)
    for j, (y, x) in enumerate(pos):
        if y >= 0:
            H[j, y:y + k, x:x + k] = True
    hid = torch.zeros(len(pos), G, G, nl, dtype=torch.bool)
    for ch, (dy, dx) in enumerate(N.OFF[:nl]):
        sa, sb = N._sl(dy, dx)
        hid[..., ch][sa] = H[sa] | H[sb]
    return H, hid


def local_stats(lk, real, v, H, hid, ins):
    """per window, inside the hole: cut share, lone share, regions a pixel, bad cuts a 1,000 links -> dict of (n,) arrays,
    for the drawn and the real links"""
    import torch
    from pad.gen.edgecol import nets as N
    out = {}
    for name, L in (("drawn", lk), ("real", real)):
        hv = hid & v
        nlink = hv.sum((1, 2, 3)).clamp(min=1).float()
        cut = ((L < 0.5) & hv).sum((1, 2, 3)) / nlink
        lo, _ = N.lone(L, v)
        npx = (H & ins).sum((1, 2)).clamp(min=1).float()
        lone = (lo & H).sum((1, 2)) / npx
        lab = N.labels((L > 0.5) & v, ins)
        nreg = torch.tensor([len(torch.unique(lab[j][H[j] & ins[j]])) for j in range(len(lab))]) / npx
        bad = torch.zeros(len(L))
        for ch, (dy, dx) in enumerate(N.OFF[:L.shape[-1]]):
            sa, sb = N._sl(dy, dx)
            b_ = (L[..., ch][sa] < 0.5) & v[..., ch][sa] & hid[..., ch][sa] & (lab[sa] == lab[sb])
            bad += b_.sum((1, 2)).float()
        out[name] = {"cut": cut.numpy(), "lone": lone.numpy(), "regions_px": nreg.numpy(), "bad_per_1k": (1000 * bad / nlink).numpy()}
    return out


def c2st(x0, x1, groups, dev, folds=5, epochs=8, seed=0):
    """out-of-fold AUC of a small CNN telling x0 (label 0) from x1 (label 1), folds by group -> (auc, lo, hi)"""
    import torch
    from torch import nn
    from sklearn.metrics import roc_auc_score
    X = torch.from_numpy(np.concatenate([x0, x1])).permute(0, 3, 1, 2).float() / 127.5 - 1
    y = np.r_[np.zeros(len(x0)), np.ones(len(x1))]
    g = np.r_[groups, groups]
    fold = np.random.default_rng(seed).permutation(groups.max() + 1)[g] % folds
    score = np.zeros(len(y))
    for f in range(folds):
        torch.manual_seed(seed + f)
        net = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 64, 3, padding=1), nn.GELU(),
                            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GELU(), nn.Conv2d(64, 64, 3, padding=1), nn.GELU(),
                            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        Xt, yt = X[tr].to(dev), torch.from_numpy(y[tr]).float().to(dev)
        for _ in range(epochs):
            for b in torch.randperm(len(tr), device=dev).split(256):
                xb = Xt[b]
                if torch.rand(1) < 0.5:
                    xb = xb.flip(3)
                loss = nn.functional.binary_cross_entropy_with_logits(net(xb)[:, 0], yt[b])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():
            score[te] = torch.cat([net(X[te][i:i + 1024].to(dev))[:, 0] for i in range(0, len(te), 1024)]).cpu().numpy()
    auc = roc_auc_score(y, score)
    rng, boots, ug = np.random.default_rng(seed), [], np.unique(groups)
    for _ in range(200):  # resample bench windows, both labels of a window together
        pick = rng.choice(ug, len(ug))
        idx = np.concatenate([np.flatnonzero(g == w) for w in pick])
        boots.append(roc_auc_score(y[idx], score[idx]))
    return float(auc), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("a"), ap.add_argument("b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", default="4,8,16,32")
    ap.add_argument("--seeds", default="100,200,300,400")
    ap.add_argument("--reps", type=int, default=4, help="holes a window a seed, each its own draw")
    ap.add_argument("--full", nargs="*", default=[], help="eval dirs whose links.npz give the full-draw rung's stats")
    args = ap.parse_args()
    import torch
    from pad.gen import tokens as T
    from pad.gen.edgecol import draw as D, eval as E, nets as N
    torch.set_float32_matmul_precision("high")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    bench = E.load_bench(dev)
    btk, bins, bpv, bpl = bench["btk"], bench["bins"], bench["bpv"], bench["bpl"]
    A, sa = E.load_net(args.a, dev)
    B, _ = E.load_net(args.b, dev)
    nl, G = A.arch.nl, btk.shape[1]
    v, real = N.valid(btk, nl), N.alinks(btk, nl)
    allow = N.colstats(btk)
    ins_np = bins.cpu().numpy()
    cut_np = ((real < 0.5) & v).any(-1).cpu().numpy()
    res = {"a": [args.a, sa], "b": args.b, "sizes": {}}

    def paint(lk, seed):
        dm = torch.cat([D.draw_b(B, bpv[i:i + 64], bins[i:i + 64], allow[i:i + 64], bpl[i:i + 64], lk[i:i + 64], D.BDraw(),
                                 seed=seed + i) for i in range(0, len(btk), 64)]).cpu().numpy()
        return [np.asarray(T.fill(dm[j, :r_.shape[0], :r_.shape[1]].astype(np.uint8), bench["own"][j]))[..., :3]
                for j, r_ in enumerate(bench["reals"])]

    for k in (int(x) for x in args.sizes.split(",")):
        r, steps = max(4, k // 4), max(32, round(512 * k * k / 4096))
        d = D.ADraw(steps=steps, sched="sq", revise=0.3)
        crops = {"test": [], "control": [], "floor": [], "noise": []}
        grp, stats = [], []
        for s in (int(x) for x in args.seeds.split(",")):
            for rep in range(args.reps):
                rng = np.random.default_rng([s, rep, k])
                pos = holes(ins_np, cut_np, k, r, rng)
                H, hid = (t.to(dev) for t in masks(pos, k, G, nl))
                known = v & ~hid
                with torch.no_grad():
                    lk = torch.cat([D.draw_a(A, btk[i:i + 64], bpl[i:i + 64], d, seed=10007 * s + 101 * rep + k + i,
                                             pv=bpv[i:i + 64], known=known[i:i + 64]) for i in range(0, len(btk), 64)])
                    bseed = 7919 * s + 31 * rep + k
                    rate = ((real * v).sum((1, 2, 3)) / v.sum((1, 2, 3)).clamp(min=1))[:, None, None, None]
                    coin = (torch.rand(real.shape, device=dev, generator=torch.Generator(dev).manual_seed(bseed)) < rate).float()
                    ims = {"test": paint(lk, bseed), "control": paint(real, bseed), "floor": paint(real, bseed + 1),
                           "noise": paint(torch.where(hid, coin, real) * v, bseed)}
                ok = np.flatnonzero(pos[:, 0] >= 0)
                for arm, im in ims.items():
                    crops[arm] += [im[j][pos[j, 0] - r:pos[j, 0] + k + r, pos[j, 1] - r:pos[j, 1] + k + r] for j in ok]
                grp += ok.tolist()
                st = local_stats(lk.cpu(), real.cpu(), v.cpu(), H.cpu(), hid.cpu(), bins.cpu())
                stats.append({a: {m: x[ok] for m, x in st[a].items()} for a in st})
            print(f"k {k}: seed {s} drawn", flush=True)
        grp = np.array(grp)
        cr = {a: np.stack(x) for a, x in crops.items()}
        np.savez_compressed(f"{args.out}/crops_{k}.npz", groups=grp, **cr)
        auc = c2st(cr["control"], cr["test"], grp, dev)
        floor = c2st(cr["control"], cr["floor"], grp, dev)
        power = c2st(cr["control"], cr["noise"], grp, dev)
        loc = {a: {m: float(np.mean(np.concatenate([x[a][m] for x in stats]))) for m in stats[0][a]} for a in ("drawn", "real")}
        res["sizes"][k] = {"steps": steps, "ring": r, "n": int(len(grp)), "c2st": auc, "floor": floor, "noise": power, "local": loc}
        print(f"k {k} ({steps} steps, {len(grp)} holes): C2ST {auc[0]:.3f} [{auc[1]:.3f}, {auc[2]:.3f}], floor {floor[0]:.3f} "
              f"[{floor[1]:.3f}, {floor[2]:.3f}], noise {power[0]:.3f} | " + "  ".join(f"{m} {loc['drawn'][m]:.4f}/{loc['real'][m]:.4f}"
                                                         for m in loc["drawn"]), flush=True)
        sheet = np.concatenate([np.concatenate([cr["control"][i], cr["test"][i]], 1) for i in range(0, min(len(grp), 64 * 8), 8)])
        from PIL import Image
        Image.fromarray(np.kron(sheet, np.ones((4, 4, 1), np.uint8))).save(f"{args.out}/sheet_{k}.png")
    for path in args.full:  # the full-draw rung: every inside link "hidden"
        z = np.load(f"{path}/links.npz")
        lk, rl, vv = (torch.from_numpy(z[x]).float() for x in ("drawn", "real", "valid"))
        vb = vv.bool()
        ins = vb.any(-1)
        st = local_stats(lk, rl, vb, ins, vb, ins)
        res.setdefault("full", {})[path] = {a: {m: float(x.mean()) for m, x in st[a].items()} for a in st}
        print(f"full {path}: " + "  ".join(f"{m} {res['full'][path]['drawn'][m]:.4f}/{res['full'][path]['real'][m]:.4f}"
                                           for m in st["drawn"]), flush=True)
    with open(f"{args.out}/result.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
