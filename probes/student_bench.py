"""The student on the scene bench, scored by bench.py like every Iris arm (one table, one scale).

Draws scene128's 128 captions at their own sizes from a student checkpoint (its sigma_rel 0.10 average when it
has one, as best.pt's choice reads it) into OUT/samples.npz, then score on the CPU:

    env -u PYTHONPATH PYTHONPATH=$PWD CKPT=scratchpad/student/corpus_repa/last.pt CFG=3 \\
        STUDENT_BENCH_OUT=scratchpad/student_bench/x .venv/bin/python probes/student_bench.py
    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu OMP_NUM_THREADS=12 BENCH=scratchpad/scene128 \\
        MIN_SIDE=128 MAX_SIDE=512 .venv/bin/python probes/bench.py scratchpad/student_bench/x

A checkpoint trained before T_SIZE wants T_SIZE=0 here, so its sampler spends steps where its training did.
"""
import json
import os

import numpy as np

CKPT = os.environ.get("CKPT", "scratchpad/student/corpus_repa/last.pt")
OUT = os.environ.get("STUDENT_BENCH_OUT", "scratchpad/student_bench/last")
CFG, STEPS = float(os.environ.get("CFG", "3")), int(os.environ.get("STEPS", "50"))
BENCH = os.environ.get("BENCH", "scratchpad/scene128")


def main():
    import torch
    torch.set_float32_matmul_precision("high")
    from pad import util
    from probes import student as s
    dev = util.device(fallback=False)
    os.makedirs(OUT, exist_ok=True)
    with open(f"{BENCH}/prompts.json") as fh:
        prompts = json.load(fh)  # [caption, h, w]: whole pictures, so no crop line
    tv, toff = s.text_cache([p[0] for p in prompts], f"{OUT}/text")
    ck = torch.load(CKPT, map_location=dev)
    rp = ck["net"].get("rp.2.weight")
    net = s.build(rp.shape[0] if rp is not None else 0).to(dev).eval()
    net.load_state_dict(ck["net"])
    ema = "ema" in ck
    if ema:
        with torch.no_grad():
            for p, e in zip(net.parameters(), ck["ema"][1]):
                p.copy_(e)
    jobs = []
    for k, (_, h, w) in enumerate(prompts):
        y = torch.from_numpy(np.asarray(tv[toff[k]:toff[k + 1]], np.float32))[None].to(dev)
        y = y.to(torch.bfloat16) if dev == "cuda" else y
        jobs.append(((s.side(h), s.side(w)), (h, w), y, torch.ones(y.shape[:2], dtype=torch.bool, device=dev)))
    ims = s.generate(net, jobs, dev, steps=STEPS, cfg=CFG)
    cfg = {"ckpt": CKPT, "step": ck["state"]["step"], "train_s": round(ck["state"]["train_s"]), "ema": ema,
           "cfg": CFG, "steps": STEPS, "t_size": s.T_SIZE}
    np.savez(f"{OUT}/samples.npz", student=np.array(ims, dtype=object), cfg=json.dumps(cfg),
             jobs=np.c_[np.arange(len(ims)), np.zeros(len(ims), int)])
    print(json.dumps(cfg), flush=True)


if __name__ == "__main__":
    main()
