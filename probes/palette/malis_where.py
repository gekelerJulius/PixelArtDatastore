"""Where does each A's link error sit, by the size of the true regions a link touches? (part 29: after label-free
MALIS, A cuts a little too much on average, and malis4 split more than malis3 with no larger total push.) On the held
bench at 50 and 90% hidden: mean p - y on hidden links, true joins and true cuts apart, bucketed by the smaller true
region at the link's two ends. p - y < 0 on joins is cutting inside a region (splits, specks); > 0 on cuts is leaking.

taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.palette.malis_where [NET ...]"""
import sys

import numpy as np

NETS = ["scratchpad/hold1/best.pt", "scratchpad/malis3/last.pt", "scratchpad/malis3s/last.pt",
        "scratchpad/malis4/last.pt"]
EDGES = np.array([1, 2, 4, 16, 64, 256])  # buckets [1], [2,3], [4,15], [16,63], [64,255], [256+]


def main(nets):
    import torch
    from pad.gen.edgecol import eval as E, nets as N
    torch.set_num_threads(12)
    bench = E.load_bench("cpu")
    for path in nets:
        net = E.load_net(path, "cpu")[0]
        for rate in (0.5, 0.9):
            acc = np.zeros((2, len(EDGES), 2))  # (join/cut, bucket, [sum p - y, count])
            for i, (m, pl) in enumerate(bench["held"]):
                g = torch.Generator().manual_seed(i)
                lk, v = N.alinks(m, 4), N.valid(m, 4)
                hid = v & (torch.rand(v.shape, generator=g) < rate)
                kn = (v & ~hid).float()
                torch.manual_seed(0)
                with torch.no_grad():
                    p = net(lk, kn, m != N.OUTT, pl, None, None, N.ncol(m)).float().sigmoid()
                lab = N.labels(lk.bool() & v, m != N.OUTT)
                size = torch.stack([torch.bincount(x.flatten(), minlength=x.numel())[x] for x in lab]).float()
                for c, (dy, dx) in enumerate(N.OFF[:4]):
                    # the far end's region size; links that leave the window are not valid, so the wrap is masked
                    far = torch.roll(size, (-dy, -dx), (1, 2))
                    h = hid[..., c]
                    b = np.searchsorted(EDGES, torch.minimum(size, far)[h].numpy(), "right") - 1
                    y = lk[..., c][h].numpy()
                    d = p[..., c][h].numpy() - y
                    for cls, sel in ((0, y > 0.5), (1, y < 0.5)):
                        acc[cls, :, 0] += np.bincount(b[sel], d[sel], len(EDGES))
                        acc[cls, :, 1] += np.bincount(b[sel], minlength=len(EDGES))
            mean = acc[..., 0] / np.maximum(acc[..., 1], 1)
            print(f"{path.split('/')[1]:8s} {rate}: joins " + " ".join(f"{x:+.4f}" for x in mean[0])
                  + " | cuts " + " ".join(f"{x:+.4f}" for x in mean[1]))
    print("buckets: the smaller true region at the link's ends 1, 2-3, 4-15, 16-63, 64-255, 256+; hidden links per"
          f" bucket at 0.9 (joins | cuts): {acc[0, :, 1].astype(int).tolist()} | {acc[1, :, 1].astype(int).tolist()}")


if __name__ == "__main__":
    main(sys.argv[1:] or NETS)
