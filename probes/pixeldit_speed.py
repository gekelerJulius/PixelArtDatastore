"""PixelDiT step pieces under each speed option, one option per process (TODO 184; 2026-11-01, card alone):
    eager    per-section split, no_grad pair at batch 2/4 (and 8 at 512), train fwd+bwd b1
    rope     eager with real-valued RoPE (inductor has no complex ops) - max diff against eager
    best     real RoPE + the bare block compiled for no_grad calls, the checkpoint wrapper compiled for grad calls
             (run 1's compA and compB: compiling the inner block under a checkpoint picks a different graph in
             the recompute and dies with CheckpointError; float8 in the grad path dies on token counts not /16)
    fp8ng    best + torchao float8 on the patch blocks' Linears for no_grad calls only
    cudnn    best + SDPA restricted to cuDNN then flash attention
    sweep    best over ten fresh canvases: whether a new shape recompiles
Each writes scratchpad/pixeldit_speed_<mode>.pt (outputs) so modes compare across processes.
    PYTHONPATH=. .venv/bin/python probes/pixeldit_speed.py MODE
"""
import sys
import time

import torch

from pad import util
from probes import pixeldit_draw as pd

MODE = sys.argv[1]
torch.set_float32_matmul_precision("high")
torch._dynamo.config.cache_size_limit = 64
dev = util.device(fallback=False)
config, _, _, model = pd.load(dev, text=False)
core = model.core
L = config.text_encoder.model_max_length
SHAPES = [(1024, 1024), (1008, 1008), (960, 960), (512, 512), (480, 480)]
if MODE == "sweep":  # first-call cost of new canvases: is a shape a recompile?
    SHAPES = [(1024, 1024), (1104, 944), (880, 1184), (1216, 864), (976, 1072), (1344, 784), (512, 512), (560, 464), (432, 608), (656, 400)]
    SHAPES = SHAPES[:int(__import__("os").environ.get("NSH", "10"))]


def rope_real(xq, xk, freqs_cis):
    c, s = freqs_cis[None, :, None, :, 0], freqs_cis[None, :, None, :, 1]

    def r(x):
        a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
        return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(3).type_as(x)
    return r(xq), r(xk)


def realify(obj, name):
    f = getattr(obj, name)

    def g(*a, **k):
        p = f(*a, **k)
        return torch.view_as_real(p).contiguous() if p.is_complex() else p
    setattr(obj, name, g)


if MODE != "eager":
    import pixdit_core.modules as M
    import pixdit_core.pixeldit_t2i as T
    M.apply_rotary_emb = T.apply_rotary_emb = rope_real
    realify(core, "fetch_pos")
    realify(core, "fetch_pos_text")
    for b in core.pixel_blocks:
        realify(b, "_fetch_pos")
        # the PiT block looks its RoPE up in a dict keyed by the canvas, inside forward: compiled, that key is a guard
        # and every new canvas a recompile (sweep: 4-6 s a shape, past cache_size_limit within 64 of ~400 canvases)
        b._fetch_pos = torch.compiler.disable(b._fetch_pos)

from torch.utils.checkpoint import checkpoint  # noqa: E402

COMP = MODE not in ("eager", "rope")


def fp8copy(blk):  # a float8 twin sharing blk's weights, for no_grad calls only: float8's weight-grad matmul needs the
    import copy    # token count divisible by 16, which a 63x63-patch canvas is not
    from torchao.float8 import convert_to_float8_training
    cp = copy.deepcopy(blk, {id(p): p for p in blk.parameters()})
    convert_to_float8_training(cp, module_filter_fn=lambda m, n: isinstance(m, torch.nn.Linear)
                               and m.in_features % 16 == 0 and m.out_features % 16 == 0)
    return cp


class Ck(torch.nn.Module):
    def __init__(self, blk, fp8):
        super().__init__()
        self.blk = blk
        ng = fp8copy(blk) if fp8 else blk
        object.__setattr__(self, "ng", torch.compile(ng, dynamic=True) if COMP else ng)  # unregistered: no state-dict keys
        object.__setattr__(self, "g", torch.compile(self.ck, dynamic=True) if COMP else self.ck)

    def ck(self, *a):
        return checkpoint(self.blk, *a, use_reentrant=False)

    def forward(self, *a):
        return self.g(*a) if torch.is_grad_enabled() else self.ng(*a)


for blocks in (core.patch_blocks, core.pixel_blocks):
    for i, b in enumerate(blocks):
        blocks[i] = Ck(b, MODE == "fp8ng" and blocks is core.patch_blocks)
if MODE == "cudnn":
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    _sdpa = F.scaled_dot_product_attention

    def sdpa(*a, **k):
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION]):
            return _sdpa(*a, **k)
    F.scaled_dot_product_attention = sdpa

caches = [m for m in model.modules() if hasattr(m, "_pos_cache")]
ev = {}
if MODE == "eager":  # where the forward goes: text+patch blocks vs pixel blocks vs the rest
    def mark(k):
        def h(*_):
            ev[k] = torch.cuda.Event(enable_timing=True)
            ev[k].record()
        return h
    core.patch_blocks[0].register_forward_pre_hook(mark("p0"))
    core.patch_blocks[-1].register_forward_hook(mark("p1"))
    core.pixel_blocks[0].register_forward_pre_hook(mark("x0"))
    core.pixel_blocks[-1].register_forward_hook(mark("x1"))


def net(z, t, y):
    for m in caches:
        m._pos_cache.clear()
    with torch.autocast("cuda", torch.bfloat16):
        return model(z.to(torch.bfloat16), t, y)["x"].float()


def timed(f, n):
    f()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        out = f()
    torch.cuda.synchronize()
    return (time.time() - t0) / n, out


def inputs(b, h, w):
    g = torch.Generator(dev).manual_seed(0)
    return (torch.randn(b, 3, h, w, device=dev, generator=g), torch.full((b,), 500.0, device=dev),
            torch.randn(b, 1, L, 2304, device=dev, dtype=torch.bfloat16, generator=g))


outs = {}
for h, w in SHAPES:
    z, t, y = inputs(2, h, w)
    model.eval()
    t0 = time.time()
    with torch.no_grad():
        net(z, t, y)
    torch.cuda.synchronize()
    first = time.time() - t0
    with torch.no_grad():
        s2, out = timed(lambda: net(z, t, y), 5)
    outs[(h, w)] = out.cpu()
    line = f"{MODE} {h}x{w}: first {first:.1f} s, no_grad pair {s2:.3f} s"
    if ev:
        p, x = ev["p0"].elapsed_time(ev["p1"]) / 1e3, ev["x0"].elapsed_time(ev["x1"]) / 1e3
        line += f" [patch {p:.3f} pixel {x:.3f} rest {s2 - p - x:.3f}]"
    if MODE in ("eager", "best", "fp8ng") and h in (1024, 512):
        for b in ((4,) if h == 1024 else (4, 8)):
            zb, tb, yb = inputs(b, h, w)
            with torch.no_grad():
                sb, _ = timed(lambda: net(zb, tb, yb), 3)
            line += f", batch {b} {sb:.3f} s ({sb / b * 2:.3f} per pair)"
    model.train()

    def train():
        net(z[:1], t[:1], y[:1]).pow(2).mean().backward()
        model.zero_grad(set_to_none=True)
    t0 = time.time()
    train()
    torch.cuda.synchronize()
    tfirst = time.time() - t0
    s_tr, _ = timed(train, 2)
    print(f"{line}, train b1 first {tfirst:.1f} s then {s_tr:.3f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB",
          flush=True)
    torch.cuda.reset_peak_memory_stats()
    assert torch.isfinite(out).all(), "non-finite output"

torch.save(outs, f"scratchpad/pixeldit_speed_{MODE}.pt")
try:
    ref = torch.load("scratchpad/pixeldit_speed_eager.pt")
    for k in [k for k in SHAPES if k in ref]:
        d = (outs[k] - ref[k]).flatten()
        print(MODE, k, f"max |d| {float(d.abs().max()):.4f}  mean |d| {float(d.abs().mean()):.5f}  "
              f"cos {float(torch.nn.functional.cosine_similarity(outs[k].flatten(), ref[k].flatten(), 0)):.6f}  "
              f"|x| mean {float(ref[k].abs().mean()):.3f}", flush=True)
except FileNotFoundError:
    pass
