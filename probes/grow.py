"""Depth growth: is the student's high-t band capacity-bound? (todo 174, 2026-10-27)

w3's held-out x0 loss above t 0.7 stopped falling 3.5 h into a 26 h trunk (L_S 0.9: 0.1059 -> 0.1023), and hi_re,
1 h of high-t-only training off w3 with 2.5x the high-t samples per step, moved t 0.7 by 0.2%. So samples are not
the bound there, and the noise-scale reading (time-budget.md) does not say why it is flat. Doubling the depth from
w3's own function separates "too small" from "nothing left to learn": each block is followed by a copy whose two
output projections are zero, so the grown net starts as exactly w3 and only its extra capacity can move the loss.

    .venv/bin/python -m probes.grow SRC.pt DST.pt    # then train DST with DEPTH=2x, as hi_re was trained off w3
"""
import sys


def grow(sd):
    """Net state dict -> the same function at twice the depth: block i at 2i, a zero-output copy of it at 2i + 1."""
    out = {k: v for k, v in sd.items() if not k.startswith("blocks.")}
    for k, v in sd.items():
        if k.startswith("blocks."):
            _, i, rest = k.split(".", 2)
            out[f"blocks.{2 * int(i)}.{rest}"] = v
            # the residual writes are proj and mlp.2: zero, so x passes through. qkv and mlp.0 keep the copy's
            # weights, not random ones, so the first gradient into the new block is not noise
            z = rest.startswith(("proj.", "mlp.2."))
            out[f"blocks.{2 * int(i) + 1}.{rest}"] = v.clone().zero_() if z else v.clone()
    return out


if __name__ == "__main__":
    import torch
    ck = torch.load(sys.argv[1], map_location="cpu")
    # no optimiser state or averages: the moments are per shape, and student.py starts both from these weights
    torch.save({"net": grow(ck["net"]), "opt": [], "state": ck["state"]}, sys.argv[2])
