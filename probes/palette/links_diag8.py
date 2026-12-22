# How much would diagonal links add? On real held-out windows: pixels with no same-colour 4-neighbour (a lone pixel to the
# 4-link map) and how many of them have a same-colour diagonal (dither / thin diagonal lines the 4-links cannot tell from
# noise). CPU: LINKS=1 DEV=cpu N=64 CUDA_VISIBLE_DEVICES= taskset -c 8-19 scratchpad/diag8.sh
import os, sys
import torch
os.environ.setdefault("LINKS", "1")
sys.path[:0] = [".", "scratchpad", "probes/palette"]
import mdm_diag
from mdm import OUTT, G

if __name__ == "__main__":
    held, _, _ = mdm_diag.data()
    n = lone4 = lone8 = diag_only = 0
    cut4_diag = cut4 = 0
    for m, pv, pl in held:
        ins = m != OUTT
        p = torch.nn.functional.pad(m, (1, 1, 1, 1), value=OUTT + 1)
        sh = lambda dy, dx: p[:, 1 + dy:1 + dy + G, 1 + dx:1 + dx + G]
        eq = lambda dy, dx: (sh(dy, dx) == m) & ins
        e4 = eq(0, 1) | eq(1, 0) | eq(0, -1) | eq(-1, 0)
        ed = eq(1, 1) | eq(1, -1) | eq(-1, 1) | eq(-1, -1)
        n += int(ins.sum()); lone4 += int((ins & ~e4).sum()); lone8 += int((ins & ~e4 & ~ed).sum())
        diag_only += int((ins & ~e4 & ed).sum())
    print(f"inside pixels {n}: lone to the 4-links {lone4 / n:.4f}, lone to 8 neighbours {lone8 / n:.4f}, "
          f"4-lone with a same-colour diagonal {diag_only / n:.4f} ({diag_only / max(lone4, 1):.2f} of the 4-lone)")
