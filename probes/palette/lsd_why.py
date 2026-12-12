"""Why lsd1 (A + an LSD head, part 29) tied: five theories, read on the CPU from the bench and the saved reads.

1 known:    a ridge probe on hold1's trunk features predicts the LSDs as well as lsd1's head (the trunk knew shape)
2 conflict: on lsd1's trunk the LSD gradient is large against the BCE's, or points against it
3 transfer: lsd1's drawn regions are no closer to the reals' in LSD statistics than hold1's
4 reach:    the drawn-real gap sits in what a 13x13 window cannot see (region sizes, counts)
5 bias:     lsd1 over-predicts joins on held masks (its draws join 0.739 against the reals' 0.722)
6 follows:  calibrated on true context, lsd1 joins more than hold1 when the known links carry a draw's error: a share
            of the known cuts shown as joins (leaks), as a draw's early merges are
7 early:    lsd1 over-joins where a draw starts, almost every link hidden, with its own first guess fed back (SELF)

taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.palette.lsd_why"""
import glob
import json

import numpy as np

HOLD1, LSD1 = "scratchpad/hold1/best.pt", "scratchpad/lsd1/last.pt"
READS = {"hold1": ["scratchpad/lsd1/read", "scratchpad/base2/read"], "lsd1": ["scratchpad/lsd1/read_last"]}
SEEDS = (100, 200, 300, 400)


def masked(net, m, pl, g, rate=0.5):  # noqa: ARG001
    """a held mask as a_loss draws it, no self-conditioning first guess -> net inputs + targets"""
    import torch
    from pad.gen.edgecol import nets as N
    a = net.arch
    lk, v = N.alinks(m, a.nl), N.valid(m, a.nl)
    hid = v & (torch.rand(v.shape, generator=g) < rate)
    return lk, v, hid, (v & ~hid).float(), N.ncol(m) if a.cnt else None


def trunk(net, m, pl, g, grad=False):
    """-> logits (b, G, G, 4), h (b, G, G, w), lk, v, hid"""
    import torch
    from pad.gen.edgecol import nets as N
    torch.manual_seed(0)  # regfeat's region ids
    lk, v, hid, kn, cnt = masked(net, m, pl, g)
    box = {}
    hk = net.out.register_forward_hook(lambda mod, i, o: box.__setitem__("h", i[0]))
    with torch.set_grad_enabled(grad):
        o = net(lk, kn, m != N.OUTT, pl, None, None, cnt)
    hk.remove()
    return o, box["h"], lk, v, hid


def r2(p, y):
    return 1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def ridge(xtr, ytr, xte, lam=1e-2):
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    xa = np.c_[(xtr - mu) / sd, np.ones(len(xtr))]
    w = np.linalg.solve(xa.T @ xa + lam * len(xa) * np.eye(xa.shape[1]), xa.T @ ytr)
    return np.c_[(xte - mu) / sd, np.ones(len(xte))] @ w


def main():
    import torch
    from pad.gen.edgecol import eval as E, nets as N
    torch.set_num_threads(12)
    bench = E.load_bench("cpu")
    held = bench["held"][:4]
    nets = {k: E.load_net(p, "cpu")[0] for k, p in (("hold1", HOLD1), ("lsd1", LSD1))}
    out = {}

    # 1 known, 5 bias: one held mask per batch, shared by both nets
    feats = {k: [] for k in nets}
    tgt, head, cal = [], [], {k: [] for k in nets}
    for i, (m, pl) in enumerate(held):
        for k, net in nets.items():
            o, h, lk, v, hid = trunk(net, m, pl, torch.Generator().manual_seed(i))
            ins = m != N.OUTT
            feats[k].append(h[ins].float().numpy())
            p = o.float().sigmoid()
            cal[k].append((float(p[hid].mean()), float(lk[hid].mean()),
                           float(torch.nn.functional.binary_cross_entropy(p[hid], lk[hid]))))
            if k == "lsd1":
                tgt.append(N.lsds(lk, v, ins)[ins].numpy())
                head.append(net.lsd(h)[ins].float().detach().numpy())
    y, hd = np.concatenate(tgt), np.concatenate(head)
    n = len(y) // 2
    out["known"] = {"lsd1_head_r2": r2(hd[n:], y[n:]).round(3).tolist()}
    for k in nets:
        x = np.concatenate(feats[k])
        out["known"][f"{k}_probe_r2"] = r2(ridge(x[:n], y[:n], x[n:]), y[n:]).round(3).tolist()
    out["bias"] = {k: dict(zip(("p_hidden", "true_hidden", "bce"), np.mean(c, 0).round(4).tolist()))
                   for k, c in cal.items()}

    # 6 follows: known cuts leaked to joins; p on the hidden true cuts, against the same masks unleaked
    out["follows"] = {}
    for leak in (0.0, 0.05, 0.15):
        for k, net in nets.items():
            pc, pj = [], []
            for i, (m, pl) in enumerate(held):
                g = torch.Generator().manual_seed(i)
                lk, v, hid, kn, cnt = masked(net, m, pl, g)
                x = torch.where((kn > 0) & (lk < 0.5) & (torch.rand(v.shape, generator=g) < leak), 1.0, lk)
                torch.manual_seed(0)
                with torch.no_grad():
                    p = net(x, kn, m != N.OUTT, pl, None, None, cnt).float().sigmoid()
                pc.append(float(p[hid & (lk < 0.5)].mean())); pj.append(float(p[hid & (lk > 0.5)].mean()))
            out["follows"][f"{k}@{leak}"] = {"p_true_cut": round(np.mean(pc), 4), "p_true_join": round(np.mean(pj), 4)}

    # 7 early: mean p against the truth on hidden links, at draw-start rates, with and without the first guess fed
    out["early"] = {}
    for rate in (0.9, 0.99):
        for k, net in nets.items():
            for sc in (False, True):
                r_ = []
                for i, (m, pl) in enumerate(held):
                    g = torch.Generator().manual_seed(i)
                    lk, v, hid, kn, cnt = masked(net, m, pl, g, rate)
                    torch.manual_seed(0)
                    with torch.no_grad():
                        o = net(lk, kn, m != N.OUTT, pl, None, None, cnt).float()
                        if sc:
                            torch.manual_seed(0)
                            o = net(lk, kn, m != N.OUTT, pl, None, o.sigmoid() * (1 - kn), cnt).float()
                    p = o.sigmoid()
                    r_.append((float(p[hid].mean()), float(lk[hid].mean()),
                               float(torch.nn.functional.binary_cross_entropy(p[hid], lk[hid]))))
                out["early"][f"{k}@{rate}{'+self' if sc else ''}"] = dict(
                    zip(("p_hidden", "true_hidden", "bce"), np.mean(r_, 0).round(4).tolist()))

    # 2 conflict: gradients of the two terms on lsd1's trunk (heads excluded), on its training loss's masks
    net = nets["lsd1"].train()
    ps = [p for n_, p in net.named_parameters() if not n_.startswith(("out.", "lsd."))]
    gs = {"bce": [], "lsd": []}
    for i, (m, pl) in enumerate(held[:2]):
        o, h, lk, v, hid = trunk(net, m, pl, torch.Generator().manual_seed(i), grad=True)
        ins = m != N.OUTT
        terms = {"bce": torch.nn.functional.binary_cross_entropy_with_logits(o.float()[hid], lk[hid]),
                 "lsd": ((net.lsd(h).float() - N.lsds(lk, v, ins)) ** 2).mean(-1)[ins].mean()}
        for t, l in terms.items():
            gs[t].append(torch.cat([g_.flatten() for g_ in torch.autograd.grad(l, ps, retain_graph=True)]))
    gb, gl = torch.stack(gs["bce"]).mean(0), torch.stack(gs["lsd"]).mean(0)
    out["conflict"] = {"bce_norm": float(gb.norm()), "lsd_norm": float(gl.norm()),
                       "cos": float(torch.nn.functional.cosine_similarity(gb, gl, 0))}
    net.eval()

    # 3 transfer, 4 reach: the saved draws against their reals, on the paired gate seeds
    ins = (bench["btk"] != N.OUTT)
    out["draws"] = {}
    for k, dirs in READS.items():
        rows = []
        for d in sorted(sum((glob.glob(f"{r}/*/") for r in dirs), [])):
            if json.load(open(f"{d}spec.json"))["spec"]["seed"] not in SEEDS:
                continue
            z = np.load(f"{d}links.npz")
            v = torch.from_numpy(z["valid"])
            st = {}
            for which in ("drawn", "real"):
                lk = torch.from_numpy(z[which]).float()
                L = N.lsds(lk, v, ins)[ins].numpy()
                lab = N.labels(torch.from_numpy(z[which]) & v, ins)
                sizes = [np.bincount(lab[i][ins[i]].flatten().numpy()) for i in range(len(lab))]
                sizes = [s_[s_ > 0] for s_ in sizes]
                st[which] = {"L": L, "count": np.array([len(s_) for s_ in sizes]),
                             "big": np.array([s_.max() / s_.sum() for s_ in sizes]),
                             "size": np.concatenate([np.repeat(s_, s_) for s_ in sizes])}  # a pixel's region size
            w1 = lambda a, b: float(np.abs(np.quantile(a, np.linspace(0, 1, 201)) - np.quantile(b, np.linspace(0, 1, 201))).mean())
            rows.append({**{f"lsd{j}_w1": w1(st["drawn"]["L"][:, j], st["real"]["L"][:, j]) for j in range(6)},
                         "count_w1": w1(st["drawn"]["count"], st["real"]["count"]),
                         "big_w1": w1(st["drawn"]["big"], st["real"]["big"]),
                         "logsize_w1": w1(np.log(st["drawn"]["size"]), np.log(st["real"]["size"])),
                         "count_drawn": float(st["drawn"]["count"].mean()), "count_real": float(st["real"]["count"].mean())})
        out["draws"][k] = {c: round(float(np.mean([r[c] for r in rows])), 4) for c in rows[0]} | {"n_seeds": len(rows)}
    # the floor: the same gaps between two halves of the reals (odd and even windows)
    z = np.load(f"{READS['hold1'][0]}/" + sorted(glob.glob(f"{READS['hold1'][0]}/*/"))[0].split("/")[-2] + "/links.npz")
    lk, v = torch.from_numpy(z["real"]), torch.from_numpy(z["valid"])
    half = {}
    for j, sl in enumerate((slice(0, None, 2), slice(1, None, 2))):
        L = N.lsds(lk[sl].float(), v[sl], ins[sl])[ins[sl]].numpy()
        lab = N.labels(lk[sl] & v[sl], ins[sl])
        sz = [np.bincount(lab[i][ins[sl][i]].flatten().numpy()) for i in range(len(lab))]
        half[j] = (L, np.array([(s_ > 0).sum() for s_ in sz]))
    w1 = lambda a, b: float(np.abs(np.quantile(a, np.linspace(0, 1, 201)) - np.quantile(b, np.linspace(0, 1, 201))).mean())
    out["floor"] = {**{f"lsd{j}_w1": round(w1(half[0][0][:, j], half[1][0][:, j]), 4) for j in range(6)},
                    "count_w1": round(w1(half[0][1], half[1][1]), 2),
                    "lsd_std": half[0][0].std(0).round(3).tolist()}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
