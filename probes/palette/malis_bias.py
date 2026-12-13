"""Does a MALIS weighting push A's link rate? (part 29; malis1 drew half its links cut, the reals 28%.)

On hold1, calibrated, the plain BCE's logit gradient sums to about zero: it pushes no rate. A weighted term's
sum of w (p - y) over hidden links, normalised as nets.a_loss normalises it, is its push: > 0 lowers the logits
(more cuts). Read for the old equal halves (malis1), the class-share weighting (malis2), and label-free weights:
plain MALIS on A's own map (the known links and A's guesses, no truth: malis.weights with every link called a join),
a link's weight the pixel pairs it decides in A's own spanning forest, raised to train.malis_pow (0.5, 1, 2), with
the effective share of hidden links that carry the term (ess). A weight that reads only the input leaves each link's
optimum at P(y | x), so its push is no bias of the loss: it is the net's own error on the links that decide the layout
(> 0: A over-joins them). At 50 and 90% hidden. argv[1]: the net (hold1/best.pt by default).

taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.palette.malis_bias"""
import sys

import numpy as np


def main():
    import torch
    from pad.gen.edgecol import eval as E, malis as M, nets as N
    torch.set_num_threads(12)
    bench = E.load_bench("cpu")
    net = E.load_net(sys.argv[1] if len(sys.argv) > 1 else "scratchpad/hold1/best.pt", "cpu")[0]
    off = np.array(N.OFF[:4], np.int64)
    for rate in (0.5, 0.9):
        rows = []
        for i, (m, pl) in enumerate(bench["held"]):
            g = torch.Generator().manual_seed(i)
            lk, v = N.alinks(m, 4), N.valid(m, 4)
            hid = v & (torch.rand(v.shape, generator=g) < rate)
            kn = (v & ~hid).float()
            torch.manual_seed(0)
            with torch.no_grad():
                p = net(lk, kn, m != N.OUTT, pl, None, None, N.ncol(m)).float().sigmoid()
            w = torch.from_numpy(M.weights(torch.where(kn > 0, lk, p).numpy(), lk.numpy(), v.numpy(), off))
            d, h = p - lk, hid.float()
            n = h.sum((1, 2, 3), keepdim=True).clamp(min=1)
            push = {"plain": (d * h).sum((1, 2, 3)) / n.flatten()}
            old = new = 0
            for y_ in (lk, 1 - lk):
                wp = w * h * y_
                wn = wp / wp.sum((1, 2, 3), keepdim=True).clamp(min=1)
                old = old + 0.5 * (wn * d).sum((1, 2, 3))
                new = new + ((wn * (h * y_).sum((1, 2, 3), keepdim=True) / n) * d).sum((1, 2, 3))
            wf = torch.from_numpy(M.weights(torch.where(kn > 0, lk, p).numpy(), np.ones(lk.shape, np.float32), v.numpy(),
                                            off)) * h
            push |= {"malis1_halves": old, "malis2_share": new}
            for pw in (0.5, 1.0, 2.0):  # train.malis_pow (malis4 0.5, malis3 1, malis5 2)
                wq = wf ** pw
                push[f"free_pow{pw:g}"] = ((wq / wq.sum((1, 2, 3), keepdim=True).clamp(min=1)) * d).sum((1, 2, 3))
                # effective number of weighted links, as a share of the hidden ones: how few links carry the term
                ess = wq.sum((1, 2, 3)) ** 2 / (wq ** 2).sum((1, 2, 3)).clamp(min=1e-9)
                push[f"ess_pow{pw:g}"] = ess / n.flatten()
            rows.append({k: float(x.mean()) for k, x in push.items()} | {"abs_d": float((d.abs() * h).sum() / h.sum())})
        print(f"rate {rate}: " + "  ".join(f"{k} {np.mean([r[k] for r in rows]):+.4f}" for k in rows[0]))


if __name__ == "__main__":
    main()
