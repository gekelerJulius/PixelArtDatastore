"""Does a full fine-tune of PixelDiT-T2I (1.3B) fit the 4070, and at what s/step? (TODO 184; 2026-11-01)

Iris-3B's full fine-tune does not fit the card, so M2's capacity question (adapter vs all weights,
moonshots.md) has never been asked locally. PixelDiT is 1.3B: bf16 weights 2.6 GB + bf16 grads 2.6 GB + 8-bit
AdamW states 2.6 GB is ~8 GB before activations, which per-block checkpointing keeps small. The weights stay bf16
with no fp32 master, so the optimizer rounds stochastically: at lr 1e-5 a plain bf16 update is below the weight's
ulp and rounds to nothing. Text features are random tensors of Gemma's shape - training caches them, Gemma is not
on the card.

    PYTHONPATH=. .venv/bin/python probes/pixeldit_fullft_mem.py [SIDE|HxW ...]   (default 256 384 512; batch via PD_B)
"""
import os
import sys
import time


def checkpointed(blocks, compiled=False):
    """Wrap each block so its activations are recomputed in backward; state-dict keys gain a `.blk` level, so this
    runs after the weights are loaded. compiled: torch.compile(dynamic=True) twice over - the bare block for no_grad
    calls, the checkpointed call for grad calls (needs pixeldit_draw.fast first: inductor has no complex ops).
    Compiling the block *inside* the checkpoint dies with CheckpointError (the recompute picks a different graph
    than the forward did); the two graphs measured 1.47x on the no_grad CFG pair at 1024^2 and 1.39x on a train
    fwd+bwd (probes/pixeldit_speed.py, 2026-11-01). Neither graph is registered, so the state dict is unchanged."""
    import torch
    from torch.utils.checkpoint import checkpoint

    class Ck(torch.nn.Module):
        def __init__(self, blk):
            super().__init__()
            self.blk = blk
            object.__setattr__(self, "ng", torch.compile(blk, dynamic=True) if compiled else blk)
            object.__setattr__(self, "g", torch.compile(self.ck, dynamic=True) if compiled else self.ck)

        def ck(self, *a):
            return checkpoint(self.blk, *a, use_reentrant=False)

        def forward(self, *a):
            return self.g(*a) if torch.is_grad_enabled() else self.ng(*a)
    if compiled:  # patch and pixel blocks share ck's code object, and train/rollout/batch shapes each take a guard
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    for i, b in enumerate(blocks):
        blocks[i] = Ck(b)


def main(*sides):
    import torch
    from torchao.optim import AdamW8bit

    from pad import util
    from probes.pixeldit_draw import load
    torch.set_float32_matmul_precision("high")
    dev = util.device(fallback=False)
    config, _, _, model = load(dev, text=False)
    checkpointed(model.core.patch_blocks)
    checkpointed(model.core.pixel_blocks)
    model.train()
    opt = AdamW8bit(model.parameters(), lr=1e-5, bf16_stochastic_round=True)
    B, L = int(os.environ.get("PD_B", "1")), config.text_encoder.model_max_length
    for side in sides or ("256", "384", "512"):
        h, w = map(int, side.split("x")) if "x" in side else (int(side),) * 2
        torch.cuda.reset_peak_memory_stats()
        times = []
        for step in range(4):
            x0 = torch.rand(B, 3, h, w, device=dev) * 2 - 1
            y = torch.randn(B, 1, L, 2304, device=dev, dtype=torch.bfloat16)
            t = torch.rand(B, device=dev)
            n = torch.randn_like(x0)
            xt = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * n
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.autocast("cuda", torch.bfloat16):
                out = model(xt, t * 1000, y)["x"]
            loss = (out.float() - (n - x0)).pow(2).mean()
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            times.append(time.time() - t0)
        print(f"side {side} batch {B}: peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB, "
              f"{sum(times[1:]) / 3:.2f} s/step (first {times[0]:.2f}), loss finite {bool(torch.isfinite(loss))}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
