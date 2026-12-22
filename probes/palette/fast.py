# Exact inference speedups (owner 2026-11-22 speed pass), as patches so the do-not-edit model files stay untouched.
#   .venv/bin/python probes/palette/fast.py <script.py> [args]   runs the script with the patches in place.
# links_reg.labels warm start: A's regfeat relabels from scratch every draw step, but A's known joins only grow, so the
# last call's labels are a valid start: label propagation converges to the smallest initial label over each component,
# and when the old joins are a subset of the new ones every old component sits inside a new one, so that minimum is
# still the component's smallest pixel index. The subset is checked on every call; any other call starts cold.
import os
import runpy
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import links_reg as LR  # noqa: E402

_last = {}


def labels(j, ins, cap=1000):
    p = _last.get("j")
    if p is None or p.shape != j.shape or p.device != j.device or not torch.equal(_last["ins"], ins) or bool((p & ~j).any()):
        lab = torch.arange(j.shape[1] * j.shape[2], device=j.device).view(1, *j.shape[1:3]).expand(*j.shape[:3])
    else:
        lab = _last["lab"]
    b, G = j.shape[:2]
    for _ in range(cap):
        old, lab = lab, lab.clone()
        for ch, (dy, dx) in enumerate(LR.OFF):
            sa, sb = LR._sl(dy, dx)
            m = j[..., ch][sa]
            mn = torch.minimum(lab[sa], lab[sb])
            lab[sa] = torch.where(m, torch.minimum(lab[sa], mn), lab[sa])
            lab[sb] = torch.where(m, torch.minimum(lab[sb], mn), lab[sb])
        f = lab.view(b, -1)
        for _ in range(3):
            f = f.gather(1, f)
        lab = f.view(b, G, G)
        if torch.equal(lab, old):
            _last.update(j=j.clone(), ins=ins.clone(), lab=lab)
            return lab
    raise RuntimeError("label propagation did not converge")


def _check():
    """warm labels equal cold ones along a growing join set, and after a shrink"""
    g = torch.Generator().manual_seed(0)
    ins = torch.rand(4, 64, 64, generator=g) < 0.9
    r = torch.rand(4, 64, 64, 4, generator=g)
    for q in (0.05, 0.2, 0.4, 0.5, 0.3, 0.55):  # 0.3 shrinks: must fall back to cold
        j = r < q
        assert torch.equal(labels(j, ins), _cold(j, ins)), q
    print("fast labels ok")


_cold = LR.labels
LR.labels = labels

if __name__ == "__main__":
    if len(sys.argv) < 2:
        _check()
        sys.exit()
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
