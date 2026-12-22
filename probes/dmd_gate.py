"""DMD2's kill-gate: can Iris-LoRA sit on the card as the real score beside a training student, and at what cost.
DMD2 asks no backward through the teacher, only a CFG forward on the student's noised samples per step, so the
numbers that decide it are Iris's resident memory and one guided forward's time at the display sizes scenes use
(K x native). The text is a random stand-in of a caption's length: it moves neither number.

    ./gpu-job.sh dmd-gate env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/dmd_gate.py
"""
import json
import os
import time

from probes.iris_head import K
from probes.iris_lora import TARGETS
from probes.iris_roundtrip import config, load
from probes.iris_teacher import LORA

SIDES = (128, 192, 256, 384)  # native; Iris sees K x


def main():
    import torch
    from peft import LoraConfig, inject_adapter_in_model
    cfg = config()
    model = load(cfg).requires_grad_(False)
    ck = torch.load(LORA)
    r = next(v.shape[0] for k, v in ck["lora"].items() if "lora_A" in k)
    model = inject_adapter_in_model(LoraConfig(r=r, lora_alpha=r, target_modules=TARGETS), model)
    model.load_state_dict({k: v.to(torch.bfloat16) for k, v in ck["lora"].items()}, strict=False)
    model = model.to(torch.bfloat16).eval().cuda()
    del ck
    torch.cuda.synchronize()
    res = {"resident_gb": round(torch.cuda.memory_allocated() / 1e9, 2), "k": K}
    d = cfg.text_encoder.dim
    y = torch.randn(2, 96, 12, d, device="cuda", dtype=torch.bfloat16)  # layerwise: 12 of the encoder's layers
    ym = torch.ones(2, 96, dtype=torch.long, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for s in SIDES:
            z = torch.randn(2, 3, K * s, K * s, device="cuda", dtype=torch.bfloat16)
            tm = torch.full((2,), 500.0, device="cuda")
            torch.cuda.reset_peak_memory_stats()
            for i in range(4):  # the first carries the position tables' build
                if i == 1:
                    torch.cuda.synchronize()
                    t0 = time.time()
                model(z, tm, y, y_mask=ym)
            torch.cuda.synchronize()
            res[str(s)] = {"s_per_cfg_forward": round((time.time() - t0) / 3, 3),
                           "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            print(s, res[str(s)], flush=True)
    print(json.dumps(res), flush=True)
    os.makedirs("scratchpad/dmd_gate", exist_ok=True)
    with open("scratchpad/dmd_gate/gate.json", "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
