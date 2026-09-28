"""A nonlinear content head: emb_image -> the caption subject's text vector (TODO 105).

§ 14fd fitted the linear version and ruled out every span of it, but its
learning curve was flat (+0.0026 from 80k to 220k rows). That says the linear
map is saturated, not that the pairs are exhausted. So this fits MLPs on the
same pairs, with the same strip, the same md5 split and the same cached text
vectors, and scores the prediction itself as an embedding. There is no span to
keep, so `probes/content_eval.py head` reads f(X), either as-is or blended back
into X.

Controls (owner, 2026-09-28): the ridge refitted on the same rows, and the
1-hidden MLP fitted to shuffled targets. Unweighted only, because the
agreement arm tied the unweighted one on every read in § 14fd.

Training leaves out every image a read scores - the KnownWorld sprites,
§ 14ed's eval families, the kind-head labels, the opus subjects - and the
neighbour pool (`mod(id, 8) = 0`). Otherwise a head that memorised a caption
would score it as retrieval.

    systemctl --user stop pad-pipeline.scope
    ./gpu-job.sh content-head env PYTHONPATH=$PWD .venv/bin/python probes/content_head.py
"""
import time

import numpy as np

from pad import bench
from pad import db as dbmod
from probes import content_ridge as cr
from probes.colour_axes import families, paired

LAM = 1e-4  # § 14fd's best on the unweighted arm; the grid's edge was checked there
HEADS = {"mlp1": 1, "mlp2": 2, "shuffled": 1}


def excluded(d):
    """Every id one of content_eval's reads scores."""
    out = set(bench.evalset(d, 1000, source="gt:knownworld")[0])
    out |= {i for i, _ in families(d, 20_000)[1]}
    out |= {r[0] for r in d.execute("SELECT id FROM images WHERE human_medium IS NOT NULL")}
    out |= set(bench.evalset(d, 10_000, source="opus")[0])
    return out


def head(depth, width=2048, dim=1152):
    import torch

    class Head(torch.nn.Module):
        # the linear skip starts the MLP at the ridge's hypothesis class, so a
        # miss cannot be blamed on a head that could not even be linear
        def __init__(s):
            super().__init__()
            s.lin = torch.nn.Linear(dim, dim)
            layers, k = [], dim
            for _ in range(depth):
                layers += [torch.nn.Linear(k, width), torch.nn.GELU(), torch.nn.Dropout(0.1)]
                k = width
            s.mlp = torch.nn.Sequential(*layers, torch.nn.Linear(k, dim))

        def forward(s, x):
            return s.lin(x) + s.mlp(x)

    return Head()


def train(net, X, Y, Xv, Yv, epochs=300, patience=8, bs=1024):
    """Cosine loss, early-stopped on a validation slice of the fit half.

    60 epochs was the first cap, and both heads were still climbing at it
    (mlp1 val 0.7247 at epoch 22, 0.7318 at 59), which is not a ceiling.
    """
    import torch
    F = torch.nn.functional
    net = net.cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    X, Y = torch.from_numpy(X).cuda(), torch.from_numpy(Y).cuda()
    best, state, stale = -1.0, None, 0
    for ep in range(epochs):
        net.train()
        for b in torch.randperm(len(X), device="cuda").split(bs):
            loss = 1 - F.cosine_similarity(net(X[b]), Y[b]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = cr.cos(predict(net, Xv), Yv).mean()
        print(f"      epoch {ep:2d}: train loss {loss.item():.4f}  val cos {v:.4f}", flush=True)
        if v > best + 1e-4:
            best, stale = v, 0
            state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        elif (stale := stale + 1) >= patience:
            break
    net.load_state_dict(state)
    return net


def predict(net, X, chunk=65536):
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(X), chunk):
            out.append(net(torch.from_numpy(np.ascontiguousarray(X[s:s + chunk])).cuda()).cpu().numpy())
    return np.vstack(out)


def unit(A):
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-9)


def transforms():
    """{arm: X -> X'} over the saved heads: the prediction alone, and blended into X.

    The prediction is centred on the mean caption vector first. That vector is
    the shuffled floor (0.5653 cos to every caption), identical for every image,
    so left in it would compress every cosine towards one value.
    """
    import torch
    saved = torch.load(f"{cr.CACHE}-heads.pt", weights_only=False)
    ybar, W = saved["ybar"], saved["ridge"]
    fs = {"ridge": lambda X: X @ W.T}
    for name, depth in HEADS.items():
        net = head(depth).cuda()
        net.load_state_dict(saved[name])
        fs[name] = lambda X, net=net: predict(net, X)
    out = {}
    for name, f in fs.items():
        out[f"{name} alone"] = lambda X, f=f: unit(f(X) - ybar)
        for a in (0.5, 1, 2):
            out[f"{name} +{a:g}"] = lambda X, f=f, a=a: unit(X + a * unit(f(X) - ybar))
    return out


def main():
    import torch
    d = dbmod.connect()
    t0 = time.time()
    ids, txt, _ = cr.rows(d)
    X, ok = cr.load_vectors(d, ids)
    X = unit(X)
    Y = cr.encode("merged", txt).astype(np.float32)  # § 14fd's cache, no tower
    X, Y = X[ok], Y[ok]
    ids = np.array([i for i, o in zip(ids, ok) if o])
    print(f"  {len(ids):,} pairs ({time.time() - t0:.0f}s)", flush=True)

    ne = cr.EVAL_N  # the same md5 tail § 14fd held out
    drop = excluded(d)
    keep = np.array([i not in drop and i % 8 for i in ids[:-ne]], bool)
    Xf, Yf, Xe, Ye = X[:-ne][keep], Y[:-ne][keep], X[-ne:], Y[-ne:]
    print(f"  fit {len(Xf):,} (dropped {(~keep).sum():,} scored or pool images),"
          f" held out {ne:,}")
    nv = len(Xf) // 10
    Xt, Yt, Xv, Yv = Xf[:-nv], Yf[:-nv], Xf[-nv:], Yf[-nv:]

    print("\n  held-out cos(prediction, caption vector)")
    W = cr.ridge(Xf, Yf, LAM)
    c0 = cr.cos(Xe @ W.T, Ye)
    print(f"    ridge            {c0.mean():.4f}", flush=True)
    saved = {"ridge": W, "ybar": Yf.mean(0)}
    rng = np.random.default_rng(0)
    for name, depth in HEADS.items():
        torch.manual_seed(0)
        y = Yt[rng.permutation(len(Yt))] if name == "shuffled" else Yt
        print(f"    {name}:", flush=True)
        t1 = time.time()
        net = train(head(depth), Xt, y, Xv, Yv if name != "shuffled" else Yv[rng.permutation(nv)])
        c = cr.cos(predict(net, Xe), Ye)
        dm, lo, hi = paired(c0, c)
        print(f"    {name:<16} {c.mean():.4f}  ({dm:+.4f} [{lo:+.4f},{hi:+.4f}] on the ridge,"
              f" {time.time() - t1:.0f}s)", flush=True)
        saved[name] = net.state_dict()
    torch.save(saved, f"{cr.CACHE}-heads.pt")
    print(f"\n  wrote {cr.CACHE}-heads.pt")


if __name__ == "__main__":
    main()
