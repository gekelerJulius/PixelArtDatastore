# Speed pass (2026-11-22): A's forward runs 105 ms for 64 windows at any batch size, about 1.2 TFLOP at 11 TFLOPS, so
# the card is busy but slow. Where the CUDA time goes (torch.profiler), and whether channels_last weights (the input is
# already NHWC-strided) speed up the dilated convs, with the max logit difference and the share of flipped decisions.
import os
import sys
import time

import torch

sys.path[:0] = [".", "scratchpad", "probes/palette"]
os.environ.setdefault("LINKS", "1")
import links_mdm3 as L3  # noqa: E402
import links_reg as LR  # noqa: E402
from mdm import PK  # noqa: E402

dev = "cuda"


def ms(f, n=10):
    f(); torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        f()
    torch.cuda.synchronize()
    return (time.time() - t) / n * 1000


def main():
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = os.environ.get("BENCHMARK", "0") == "1"
    net = LR.make_net().to(dev).eval()
    ck = torch.load(os.environ.get("CKPT", "scratchpad/linksrp3/best.pt"), map_location=dev)["ema"]
    net.load_state_dict({k[7:]: x for k, x in ck.items() if k.startswith("module.")})
    g = torch.Generator(dev).manual_seed(0)
    b, NL = 64, L3.NL
    kn = (torch.rand(b, 64, 64, NL, generator=g, device=dev) < 0.5).float()
    lk = (torch.rand(b, 64, 64, NL, generator=g, device=dev) < 0.7).float() * kn
    ins = torch.ones(b, 64, 64, dtype=torch.bool, device=dev)
    pl = torch.randint(0, PK, (b, 16, 16), device=dev, generator=g)
    cnt = torch.randint(1, 65, (b,), device=dev, generator=g)
    soft = torch.rand(lk.shape, device=dev, generator=g) * (1 - kn)
    at = (kn == 0).any(-1).nonzero()

    def f():
        return net(lk, kn, ins, pl, at, soft, cnt)

    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        ref = f().float()
        print(f"eager {ms(f):.1f} ms (cudnn.benchmark {torch.backends.cudnn.benchmark})", flush=True)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
            f(); torch.cuda.synchronize()
        print(p.key_averages().table(sort_by="cuda_time_total", row_limit=15, max_name_column_width=60), flush=True)
        net.to(memory_format=torch.channels_last)
        out = f().float()
        print(f"channels_last {ms(f):.1f} ms  max |dlogit| {float((out - ref).abs().max()):.4f}  "
              f"decisions flipped {float(((out > 0) != (ref > 0)).float().mean()):.5f}", flush=True)


if __name__ == "__main__":
    main()
