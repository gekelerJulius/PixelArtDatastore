"""Exact linear mix of two LoRAs: delta = a*B1A1 + (1-a)*B2A2, by stacking ranks. (2026-10-29)

Mixing A and B separately is not linear in the update BA, so the ranks are concatenated instead: the sampler reads
r off the checkpoint (lora_alpha = r keeps the scale at 1), so the 2r adapter loads with no other change. Used to
test whether the PLAN LoRA's content gain and deploy's DDO format sit on one line between the two weight sets.

    .venv/bin/python probes/lora_mix.py A.pt B.pt a OUT.pt
"""
import sys

import torch


def mix(a, b, w):
    out = {}
    for k, v in a.items():
        if "lora_A" in k:
            out[k] = torch.cat([v, b[k]], 0)
        elif "lora_B" in k:
            out[k] = torch.cat([w * v, (1 - w) * b[k]], 1)
        else:
            raise KeyError(f"not a LoRA weight: {k}")
    return out


if __name__ == "__main__":
    A, B, w, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
    la, lb = (torch.load(p, map_location="cpu", weights_only=False)["lora"] for p in (A, B))
    assert la.keys() == lb.keys()
    torch.save({"lora": mix(la, lb, w), "mix": [A, B, w]}, out)
