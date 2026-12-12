"""T3's ceiling check: how much of a window's links its guide (nets.guide_in) gives away with no model at all. Each
link's score is minus the Oklab distance between its two pixels' guide colours; the AUC against the real link, and
the AUC on the boundary pixels only (a pixel with at least one cut among its links), at each blur sigma, shift and noise, alone and as T3 trains (shift 0.5, noise 0.03). A net that
reads the guide well should beat these.

    taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.palette.t3_guide_info
"""
import numpy as np


def main():
    import torch
    from sklearn.metrics import roc_auc_score
    from pad.gen.edgecol import nets as N
    from pad.gen.edgecol.eval import load_bench
    torch.set_num_threads(2)
    b = load_bench("cpu")
    m = b["btk"].long()
    pv = b["bpv"].float()
    lk, v = N.alinks(m, 4).bool(), N.valid(m, 4).bool()
    bnd = (v & ~lk).any(-1, keepdim=True).expand_as(v)
    for sig, sh, no in ((1e-3, 0, 0), (0.5, 0, 0), (1, 0, 0), (2, 0, 0), (1e-3, 0.5, 0), (1e-3, 0, 0.03), (0.5, 0.5, 0.03),
                        (1, 0.5, 0.03), (2, 0.5, 0.03)):
        g = N.guide_in(m, pv, (sig, sig), sh, no, torch.Generator().manual_seed(0))[:, :3].permute(0, 2, 3, 1)
        d = torch.zeros(lk.shape)
        for k, (dy, dx) in enumerate(N.OFF):
            a, e = N._sl(dy, dx)
            d[a + (k,)] = (g[a] - g[e]).norm(dim=-1)
        auc = lambda mask: roc_auc_score(lk[mask].numpy(), -d[mask].numpy())
        print(f"sigma {sig} shift {sh} noise {no}: link AUC {auc(v):.4f}  on boundary pixels {auc(v & bnd):.4f}", flush=True)


if __name__ == "__main__":
    main()
