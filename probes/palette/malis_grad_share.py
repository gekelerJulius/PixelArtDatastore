"""Where does the plain BCE's gradient go? (owner 2026-11-26: does the plain loss waste its pressure on links inside
finished regions?) On hold1, per hidden link, the logit gradient |p - y|, split by the link's label-free MALIS weight
(nets.a_loss's: the pixel pairs it decides in A's own maximin forest): weight 0 (it closes a cycle: both ends already
joined, a link inside a region), the top 1% of the merging links, and the rest. At 50 and 90% hidden.

taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.palette.malis_grad_share"""
import numpy as np


def main():
    import torch
    from pad.gen.edgecol import eval as E, malis as M, nets as N
    torch.set_num_threads(12)
    bench = E.load_bench("cpu")
    net = E.load_net("scratchpad/hold1/best.pt", "cpu")[0]
    off = np.array(N.OFF[:4], np.int64)
    for rate in (0.5, 0.9):
        acc = np.zeros((3, 2))  # rows: weight 0, rest, top 1%; cols: link count, gradient mass
        for i, (m, pl) in enumerate(bench["held"]):
            g = torch.Generator().manual_seed(i)
            lk, v = N.alinks(m, 4), N.valid(m, 4)
            hid = v & (torch.rand(v.shape, generator=g) < rate)
            kn = (v & ~hid).float()
            torch.manual_seed(0)
            with torch.no_grad():
                p = net(lk, kn, m != N.OUTT, pl, None, None, N.ncol(m)).float().sigmoid()
            aff = torch.where(kn > 0, lk, p).numpy()
            w = M.weights(aff, np.ones(aff.shape, np.float32), v.numpy(), off)[hid.numpy()]
            d = (p - lk).abs()[hid].numpy()
            top = w >= np.quantile(w[w > 0], 0.99)
            for k, sel in enumerate((w == 0, (w > 0) & ~top, top)):
                acc[k] += sel.sum(), d[sel].sum()
        share = acc / acc.sum(0)
        print(f"rate {rate}: " + "  ".join(f"{n} links {s[0]:.3f} grad {s[1]:.3f} (mean |p-y| {a[1] / a[0]:.3f})"
                                           for n, s, a in zip(("w=0", "rest", "top1%"), share, acc)))


if __name__ == "__main__":
    main()
