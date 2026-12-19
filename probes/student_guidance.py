"""The guidance term of each student checkpoint, read off held-out scenes without sampling.

For N of scene128's reals, each noised at the same t and eps for every checkpoint: the conditional x-prediction's
error, the size of the guidance term |x_c - x_u| / |x_c - z| (how much the caption moves the prediction relative to
the step itself), the CFG-3 prediction's error, and the luminance energy above half Nyquist of x_c and of the CFG-3
prediction (critic_why's hf, on the prediction rather than a sample). A checkpoint whose guidance grew while its
conditional error did not overshoots at CFG 3, and that shows in the last two columns before it shows in a sample.

    systemd-run --user --scope -q -p MemoryMax=24G taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD \\
        OMP_NUM_THREADS=12 .venv/bin/python probes/student_guidance.py CKPT[:W] ...
"""
import json
import pickle
import sys

import numpy as np

BENCH, TEXT, N, TS = "scratchpad/scene128", "scratchpad/student_bench/cool_raw/text", 32, (0.95, 0.8, 0.6, 0.4, 0.2)


def hf(x):
    """x (3, h, w) in [-1, 1] -> energy share above half Nyquist of its luma."""
    L = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2])
    f = np.abs(np.fft.fftshift(np.fft.fft2(L - L.mean()))) ** 2
    h, w = L.shape
    yy, xx = np.ogrid[-(h // 2):h - h // 2, -(w // 2):w - w // 2]
    return float(f[np.sqrt((yy / (h / 2)) ** 2 + (xx / (w / 2)) ** 2) > 0.5].sum() / max(f.sum(), 1e-9))


def main():
    import torch
    from probes import student as s
    from probes.student_swap import load
    torch.set_grad_enabled(False)
    prompts = json.load(open(f"{BENCH}/prompts.json"))
    tv, toff = s.text_cache([p[0] for p in prompts], TEXT)
    want = json.load(open(f"{BENCH}/real_ids.json"))
    by = {i: a for i, a, _ in pickle.load(open(f"{BENCH}/data.pkl", "rb"))}
    pick = [k for k in range(len(want)) if max(by[want[k]].shape[:2]) <= 256][:N]  # CPU time: the smaller scenes
    print(f"{len(pick)} scenes, t {TS}")
    print(f"{'ckpt':34s} {'t':>5s} {'err_c':>8s} {'guide':>8s} {'err_cfg3':>9s} {'hf_c':>7s} {'hf_cfg3':>8s}  (real hf {{}})")
    for spec in sys.argv[1:]:
        net, cfg = load(spec, "cpu")
        rows = {t: [] for t in TS}
        for k in pick:
            a = by[want[k]][..., :3]
            x0 = torch.from_numpy(a).permute(2, 0, 1)[None].float() / 127.5 - 1
            h, w = a.shape[:2]
            H, W = s.side(h), s.side(w)
            x = torch.zeros(1, 3, H, W)
            x[..., :h, :w] = x0
            m = torch.zeros(1, 1, H, W)
            m[..., :h, :w] = 1
            y = torch.from_numpy(np.asarray(tv[toff[k]:toff[k + 1]], np.float32))[None]
            ym = torch.ones(y.shape[:2], dtype=torch.bool)
            g = torch.Generator().manual_seed(k)
            eps = torch.randn(x.shape, generator=g)
            for t in TS:
                z = (1 - t) * x + t * eps
                xc, xu = net(torch.cat([z, z]), torch.cat([m, m]), torch.full((2,), t), torch.cat([y, y]),
                             torch.cat([ym, torch.zeros_like(ym)])).chunk(2)
                xg = xu + 3 * (xc - xu)
                sl = (0, slice(None), slice(0, h), slice(0, w))
                c, u, gg, zz, r = xc[sl], xu[sl], xg[sl], z[sl], x[sl]
                rows[t].append([float((c - r).square().mean()), float((c - u).norm() / (c - zz).norm()),
                                float((gg - r).square().mean()), hf(c.numpy()), hf(gg.clamp(-1, 1).numpy()), hf(r.numpy())])
        for t in TS:
            v = np.array(rows[t]).mean(0)
            print(f"{spec[-34:]:34s} {t:5.2f} {v[0]:8.4f} {v[1]:8.4f} {v[2]:9.4f} {v[3]:7.4f} {v[4]:8.4f}  ({v[5]:.4f})", flush=True)
        del net


if __name__ == "__main__":
    main()
