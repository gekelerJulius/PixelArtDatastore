"""Is the 1 x 1 code's gap a trunk or a head problem? The model's held front1 (everything hidden, image vector in)
sits at ~5.7 nats where an MLP on the image vector reaches 3.42 (one3_cap_code.py). Here the frozen EMA net runs the
front state on N rows and the feature its 1 x 1 head reads (the mean of the block tokens) is kept. Fitted on the same
rows: a linear head and an MLP on that feature, and an MLP on the raw image vector. Feature MLP near the vector MLP:
the trunk carries the code and the head / its loss share is the limit. Feature MLP near the model's own CE: the
trunk does not extract it. CPU only.

    taskset -c 8-19 .venv/bin/python probes/palette/one3_front_feat.py CKPT [--recipe R] [--train 40000] [--held 4000]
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
from probes.palette.one3_cap_code import fit  # noqa: E402


@torch.no_grad()
def feats(net, D, rows, bs=32):
    """-> (feature (n, d), the model's own 1 x 1 logits (n, K + 1), code (n,), image vector (n, SIG))"""
    a, out, keep = net.arch, [], {}
    hk = net.pyrhead[0].register_forward_hook(lambda mod, i, o: keep.update(f=i[0].flatten(0, -2), lg=o.flatten(0, -2)))
    t0 = time.time()
    for i in range(0, len(rows), bs):
        m, pal, sig, taste, geo, plan = D.batch(rows[i:i + bs], np.random.default_rng(0), flip=False)
        qx = [torch.where(u == kk + 1, u, kk + 2) for u, kk in zip(plan, [*a.pyr, a.pk])]
        net(torch.where(m == O.PAD, O.PAD, O.MASK), torch.full_like(pal, O.CMASK), sig, taste, geo, qx)
        out.append((keep["f"].float(), keep["lg"].float(), plan[0].flatten(), sig.float()))
        if i == 0 or (i // bs) % 100 == 0:
            print(f"  {i + bs} rows, {time.time() - t0:.0f}s", flush=True)
    hk.remove()
    return [torch.cat(v) for v in zip(*out)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--recipe", default="pad/gen/recipes/one3_pyr4.toml")
    ap.add_argument("--train", type=int, default=40000)
    ap.add_argument("--held", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=2048)
    a = ap.parse_args()
    torch.set_num_threads(12)
    r = config.load(a.recipe, O.Train, [])
    D = O.Data(r.data, "cpu", r.rej, plan=True, pyr=r.arch.pyr, pk=r.arch.pk)
    ema = torch.optim.swa_utils.AveragedModel(O.Net(r.arch))
    ema.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["ema"])
    net = ema.module.eval()
    rng = np.random.default_rng(0)
    tr = np.sort(rng.choice(D.pool, a.train, replace=False))
    he = np.sort(rng.choice(D.held, a.held, replace=False))
    (f, lg, y, s), (fh, lgh, yh, sh) = feats(net, D, tr), feats(net, D, he)
    K = r.arch.pyr[0] + 2
    print(f"\n{len(tr)} train rows, {len(he)} held rows; 1 x 1 code at the front state, held CE (nats) / top-1 / top-5")
    top = lgh.topk(5, 1).indices
    yc = yh.clamp(max=K - 2)  # the head has no OUT; a row all OUT does not occur at 1 x 1
    print(f"{'the model head':>22}{float(F.cross_entropy(lgh, yc)):>7.2f}{float((top[:, 0] == yc).float().mean()):>7.3f}"
          f"{float((top == yc[:, None]).any(1).float().mean()):>7.3f}", flush=True)
    fn = lambda v, mu, sd: (v - mu) / sd  # noqa: E731
    mu, sd = f.mean(0), f.std(0) + 1e-6
    sv = lambda v: F.normalize(v, dim=-1)  # noqa: E731
    for name, x, xh, hid in (("feature linear", fn(f, mu, sd), fn(fh, mu, sd), 0),
                             ("feature mlp", fn(f, mu, sd), fn(fh, mu, sd), a.hidden),
                             ("image vector mlp", sv(s), sv(sh), a.hidden)):
        ce, t1, t5 = fit(x, y, xh, yh, K, hid, a.epochs)
        print(f"{name:>22}{ce:>7.2f}{t1:>7.3f}{t5:>7.3f}", flush=True)


if __name__ == "__main__":
    main()
