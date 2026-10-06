"""Entry 129, second look: why FP8 training measured slower than bf16 at
batch 2, and whether a bigger batch changes that.

Three questions, each answered on the card with the pipeline stopped:
1. the raw GEMM: torch._scaled_mm (e4m3, tensorwise scale) against a bf16
   matmul at EoMT-L's shapes, as M = batch x 1805 tokens grows - the ceiling
   on anything FP8 training can win;
2. the step: img/s and peak memory at batch 2/4/8 (checkpointed, compiled),
   bf16 against FP8 tensorwise and rowwise;
3. the share: the same step with the matched loss swapped for a plain mean,
   and with fused AdamW, so what FP8 cannot touch is a number.

    systemctl --user stop pad-pipeline.scope
    ./gpu-job.sh fp8-sweep bash -c '.venv/bin/python probes/fp8_sweep.py gemm; for b in 2 4 8; do
        for a in bf16 tensorwise rowwise; do for v in plain fused noloss; do
        .venv/bin/python probes/fp8_sweep.py $b $a $v; done; done; done'

One arm per process: a compiled model's memory is not handed back when it is
dropped, so the second arm in one process ran out of the card at batch 2.
"""
import sys, time
sys.path.insert(0, ".")
sys.path.insert(0, "probes")

import torch

from eomt_gate import model, step

dev = torch.device("cuda")


def gemm(M, K, N, n=50):
    a = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    b = torch.randn(N, K, device=dev, dtype=torch.bfloat16)
    a8, b8 = a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn)
    one = torch.ones((), device=dev)
    out = {}
    for name, f in (("bf16", lambda: a @ b.t()),
                    ("fp8", lambda: torch._scaled_mm(a8, b8.t(), one, one, out_dtype=torch.bfloat16))):
        for _ in range(5):
            f()
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(n):
            f()
        torch.cuda.synchronize()
        out[name] = 2 * M * K * N * n / (time.time() - t) / 1e12
    return out


if __name__ == "__main__":
    if sys.argv[1] == "gemm":
        print("== raw GEMM, TFLOPS (ViT-L: qkv/proj 1024->1024, fc1 1024->4096, fc2 4096->1024)", flush=True)
        for b in (2, 4, 8, 16):
            M = b * 1808       # 1805 tokens, rounded to the 16 FP8 needs
            for K, N in ((1024, 1024), (1024, 4096), (4096, 1024)):
                r = gemm(M, K, N)
                print(f"  batch {b:2d} M={M:6d} {K}x{N}: bf16 {r['bf16']:.0f}, fp8 {r['fp8']:.0f}"
                      f" ({r['fp8'] / r['bf16']:.2f}x)", flush=True)
        sys.exit()
    b, arm, v = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    tag = f"batch {b} {arm} {v}"
    try:
        m = model(None if arm == "bf16" else "train", train=True, compile_=True,
                  recipe="rowwise" if arm == "rowwise" else None)
        t, s = step(m, 6, b=b, fused=v != "plain", loss=v != "noloss")
        print(f"  {tag}: {t:.2f} s/step = {b / t:.2f} img/s, GPU {s.util:.0f}%, peak {s.peak:.1f} GiB", flush=True)
    except Exception as e:
        print(f"  {tag}: failed - {type(e).__name__}: {str(e)[:200]}", flush=True)
