"""arl2's CPU gate (idea-survey 02 I1, 08 T2): how much of arl1's bad cuts the local valid-partition rule
(part_table) forbids. It was built as an arch.valid_part knob and removed on this read (2026-11-29). A token that breaks the rule always makes a bad cut (p joins two
neighbours that are cut, or joins one and cuts its joined partner). The rest close through longer paths, which only a
union-find over the drawn prefix would catch. Reads arl1's saved draws at T 0.7-1 (read_t, seed 0) and the bench reals.

    taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.palette.arl2_gate
"""
import glob
import json
import sys

import numpy as np

sys.path.insert(0, "probes/palette")
from pad.gen.edgecol import arlink as R  # noqa: E402


# the four pairs among a pixel's backward neighbours (bits 0 left, 1 up, 2 up-left, 3 up-right) whose link is already
# drawn: left-up (the left pixel's up-right bit), left-up-left (its up bit), up-left-up (the up pixel's left bit) and
# up-up-right (the up-right pixel's left bit)
PAIRS = ((0, 1), (0, 2), (2, 1), (1, 3))


def part_table():
    """-> (16, 16) bool [the pairs' links as bits, class]: a joined pair is joined to p together or not at all, a cut pair
    not both. Every real token passes (a link is a same-colour relation); so does a missing link, whose bit allowed()
    masks"""
    import torch
    c, k = torch.arange(R.NT)[None], torch.arange(16)[:, None]
    ok = torch.ones(16, R.NT, dtype=torch.bool)
    for j, (a, b) in enumerate(PAIRS):
        ia, ib = c >> a & 1, c >> b & 1
        ok &= torch.where((k >> j & 1).bool(), ia == ib, (ia & ib) == 0)
    return ok


def pair_bits(tp, ys=None, xs=None):
    """tp (b, G + 1, G + 2) padded tokens -> (b, G, G), or (b, n) at pixels ys, xs: the four pairs' links as bits"""
    if ys is None:
        L, U, UR = tp[:, 1:, :-2], tp[:, :-1, 1:-1], tp[:, :-1, 2:]
    else:
        L, U, UR = tp[:, ys + 1, xs], tp[:, ys, xs + 1], tp[:, ys, xs + 2]
    return (L >> 3 & 1) | (L >> 1 & 1) << 1 | (U & 1) << 2 | (UR & 1) << 3  # NONE (16) reads as no link


def main():
    import torch
    from hyp_ar import bad_cuts
    tab = part_table()
    assert tab[0b0001, 0b0011] and not tab[0b0000, 0b0011] and not tab[0b0001, 0b0001]
    for d in sorted(glob.glob("scratchpad/arl1/read_t/*/")) + [None]:
        z = np.load((d or "scratchpad/arl1/read_t/15707_e7a6e4d57f/") + "links.npz")
        lk, v = (z["drawn"] if d else z["real"]).astype(bool), z["valid"].astype(bool)
        t, vb = R.tokens(torch.from_numpy(lk)), R.tokens(torch.from_numpy(v))
        ok = (R.allowed(vb) & tab[pair_bits(R._pad(t))]).gather(-1, t[..., None])[..., 0]
        has = vb > 0
        bad, nv = bad_cuts(lk, v, 64)
        tag = f"T {json.load(open(d + 'spec.json'))['spec']['a']['temp']}" if d else "real"
        print(f"{tag}: tokens breaking the local rule {1000 * (~ok & has).sum() / has.sum():.2f} per 1000 "
              f"({int((~ok & has).sum())}); bad cuts {1000 * bad.sum() / nv.sum():.2f} per 1000 links ({int(bad.sum())})")


if __name__ == "__main__":
    main()
