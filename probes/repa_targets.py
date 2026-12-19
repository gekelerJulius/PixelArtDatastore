"""TODO 90: what each REPA target costs, before build step 5 benches which aligns best.

REPA aligns each patch of the DiT's hidden state to an encoder's feature for
that patch, so the stored `emb_image` (one pooled vector) serves REG's global
token and nothing else. The entry's four options are priced here on the two
axes that decide whether they can run at all, neither of which needs a DiT:

* on the fly - forward-only img/s of each encoder at the input a sprite stage
  would hand it, set beside a ~300M stand-in DiT's train step on the same card,
  so the encoder's share of a step is a number and not "the encoder sets the
  step time";
* cached - bytes an image for a g x g pooled token grid, times the sets the
  sprite model trains on.

Inputs are random tensors of the right shape: a ViT's forward cost does not
read the pixels, and the loader already decodes for the DiT. Which target
*aligns* best is the bench the entry leaves to build step 5.

    systemctl --user stop pad-pipeline.scope
    ./gpu-job.sh repa env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.repa_targets
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.repa_targets --cache
"""
import json
import subprocess
import sys
import time

import torch

BATCH = 64
ITERS = 20

# (label, repo, side, naflex max patches or None). Sides are what a 128 stage
# sprite becomes for each: SigLIP2 wants 384 whatever the sprite; DINO reads
# the sprite at an integer NEAREST multiple (128 -> 8x8 patches of 16px,
# 256 -> 16x16), and DINOv2's patch 14 makes 224 its 16x16 grid.
ENCODERS = [
    ("siglip2 so400m @384 (27x27)", "google/siglip2-so400m-patch14-384", 384, None),
    ("naflex so400m, 64 patches (8x8)", "google/siglip2-so400m-patch16-naflex", 128, 64),
    ("naflex so400m, 256 patches (16x16)", "google/siglip2-so400m-patch16-naflex", 256, 256),
    ("dinov3-s16 @128 (8x8)", "facebook/dinov3-vits16-pretrain-lvd1689m", 128, None),
    ("dinov3-s16 @256 (16x16)", "facebook/dinov3-vits16-pretrain-lvd1689m", 256, None),
    ("dinov2-s14 @224 (16x16)", "facebook/dinov2-small", 224, None),
    ("dinov2-b14 @224 (16x16), REPA's default", "facebook/dinov2-base", 224, None),
]

# What lands in sprite-model.md's stages 32-128, per § 14fh's equal-area table:
# the train tier, and `sprite-pretrain` (tier != reject, sheet = 0).
SETS = {"train tier": 810 + 21_861 + 183_769, "sprite-pretrain": 147_871 + 269_334 + 991_907}
DIMS = {"siglip2/naflex": 1152, "dinov2-b": 768, "dinov3-s/dinov2-s": 384}


def card():
    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,memory.used",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    u, w, m = (float(x) for x in out.split(","))
    return {"util": u, "watts": w, "mib": m}


def timed(step, n=ITERS):
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for i in range(n):
        step()
        if i == n // 2:
            seen = card()  # read mid-run, while the kernels are queued
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n, seen


def encoder(repo, side, naflex):
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    m = AutoModel.from_pretrained(repo, dtype=torch.bfloat16 if "dino" in repo else torch.float16)
    vis = getattr(m, "vision_model", m).cuda().eval()
    if naflex:
        proc = AutoImageProcessor.from_pretrained(repo)
        x = proc(images=[Image.new("RGB", (side, side))] * BATCH, max_num_patches=naflex,
                 return_tensors="pt")
        kw = {"pixel_values": x["pixel_values"].cuda().half(),
              "pixel_attention_mask": x["pixel_attention_mask"].cuda(),
              "spatial_shapes": x["spatial_shapes"].cuda()}
    else:
        kw = {"pixel_values": torch.randn(BATCH, 3, side, side, device="cuda", dtype=vis.dtype)}
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        tokens = vis(**kw).last_hidden_state.shape[1]
        dt, seen = timed(lambda: vis(**kw))
    peak = torch.cuda.max_memory_allocated() / 2**30
    del m, vis
    torch.cuda.empty_cache()
    return {"img_s": BATCH / dt, "tokens": tokens, "peak_gib": peak, **seen}


def dit(tokens=256, width=1024, depth=24, batch=16):
    """A plain pre-norm transformer at the size sprite-model.md targets
    (~300M) and a 128 stage's token count at patch 8. Not PixelDiT - its
    pixel-level blocks add work - so this is a floor on the real step, which
    makes the encoder shares below upper bounds. Batch 16 because 32 does not
    fit 12 GB without activation checkpointing."""
    layer = torch.nn.TransformerEncoderLayer(width, width // 64, 4 * width, batch_first=True,
                                             norm_first=True, activation="gelu")
    net = torch.nn.TransformerEncoder(layer, depth, enable_nested_tensor=False).cuda()
    params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, fused=True)
    x = torch.randn(batch, tokens, width, device="cuda")

    def step():
        with torch.autocast("cuda", torch.bfloat16):
            loss = net(x).float().pow(2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    dt, seen = timed(step, 10)
    del net, opt
    torch.cuda.empty_cache()
    return {"params_m": params / 1e6, "img_s": batch / dt, **seen}


def cache():
    print("cache, GB (fp16):")
    for g in (1, 2, 4, 8, 16):
        for dname, d in DIMS.items():
            per = g * g * d * 2
            print(f"  {g:>2}x{g:<2} {dname:18} {per / 1024:8.1f} KB/img  " +
                  "  ".join(f"{k}: {n * per / 1e9:8.1f}" for k, n in SETS.items()))


def main():
    if "--cache" in sys.argv:  # the arithmetic alone, no card
        return cache()
    out = {"dit": dit()}
    print("stand-in DiT", json.dumps(out["dit"]), flush=True)
    for label, repo, side, naflex in ENCODERS:
        r = encoder(repo, side, naflex)
        r["share_of_step"] = out["dit"]["img_s"] / (out["dit"]["img_s"] + r["img_s"])
        out[label] = r
        print(label, json.dumps(r), flush=True)
    cache()


if __name__ == "__main__":
    main()
