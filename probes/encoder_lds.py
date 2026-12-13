"""Which frozen encoder has spatial structure on pixel art: student-architecture.md's kill-gate 2, which picks
REPA's target or rules REPA out before a training run.

iREPA (arXiv 2512.10794) found REPA's gFID follows the spatial self-similarity of the target's patch tokens
across 27 encoders (|r| > 0.85) and not their linear-probe accuracy (|r| 0.26); SAM2-S at 24% ImageNet beat
encoders at 80%. Its metric is LDS = E[cos(t, t') | d < r] - E[cos(t, t') | d >= r] over patch-token pairs,
r = half the grid side. Every encoder here was trained on photos, so the ranking on our images is the question.
`pixels` is the floor: an encoder that does not beat the raw 14-16 px RGB patches adds no structure.

Each image goes in as sprite_gate's REPA target does: integer NEAREST up past the encoder's side, then the
encoder's own bilinear finish to its square input (CLAUDE.md: the model's final resize is the model's business).

    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 PYTHONPATH=$PWD .venv/bin/python probes/encoder_lds.py
"""
import json
import os
import pickle
import time

import numpy as np

OUT = os.environ.get("ENCODER_LDS_OUT", "scratchpad/encoder_lds")
N_SPRITE = 256
ENCODERS = {  # name -> (repo, input side)
    "pixels": (None, 224),
    "dinov2-s": ("facebook/dinov2-small", 224),
    "dinov2-b": ("facebook/dinov2-base", 224),
    "dinov3-s": ("facebook/dinov3-vits16-pretrain-lvd1689m", 224),
    "dinov3-b": ("facebook/dinov3-vitb16-pretrain-lvd1689m", 224),
    "siglip2": ("google/siglip2-so400m-patch14-384", 384),
    "sam2.1-s": ("facebook/sam2.1-hiera-small", 1024),
}


def lds(h):
    """(g, g, D) patch tokens -> LDS at r = g / 2."""
    g = h.shape[0]
    f = h.reshape(g * g, -1)
    f = f / np.linalg.norm(f, axis=1, keepdims=True).clip(1e-8)
    yx = np.stack(np.meshgrid(np.arange(g), np.arange(g), indexing="ij"), -1).reshape(-1, 2)
    d = np.linalg.norm(yx[:, None] - yx[None], axis=-1)
    k = f @ f.T
    return float(k[(d > 0) & (d < g / 2)].mean() - k[d >= g / 2].mean())


def images():
    from probes import iris_caption
    with open("scratchpad/scene128/data.pkl", "rb") as fh:
        scenes = [a for _, a, _ in pickle.load(fh)]
    sprites = [a for _, a, _ in iris_caption.data() if max(a.shape[:2]) <= 128][:N_SPRITE]  # sprite_gate's eval rows
    return {"scenes": scenes, "sprites": sprites}


def encoder(name):
    """-> fn((1, 3, S, S) float [0, 1]) -> (g, g, D) numpy patch grid."""
    import torch
    import torch.nn.functional as F

    from pad import util
    repo, side = ENCODERS[name]
    dev = util.device()
    if repo is None:
        return lambda x: F.unfold(x, 16, stride=16)[0].T.reshape(side // 16, side // 16, -1).numpy()
    from transformers import AutoImageProcessor, AutoModel
    pp = AutoImageProcessor.from_pretrained(repo)
    mean, std = (torch.tensor(getattr(pp, k), device=dev)[:, None, None] for k in ("image_mean", "image_std"))
    if name.startswith("sam"):
        from transformers import Sam2Model
        m = Sam2Model.from_pretrained(repo).vision_encoder
    else:
        m = AutoModel.from_pretrained(repo)
        m = getattr(m, "vision_model", m)
    m = m.to(dev).eval()
    skip = 1 + getattr(m.config, "num_register_tokens", 0)

    def run(x):
        with torch.no_grad():
            px = ((x.to(dev) - mean) / std)
            if name.startswith("sam"):
                h = m(pixel_values=px).last_hidden_state  # (1, g, g, D) after the Hiera trunk
                return h[0].float().cpu().numpy()
            h = m(pixel_values=px).last_hidden_state
            h = h if name.startswith("siglip") else h[:, skip:]
            g = int(round(h.shape[1] ** 0.5))
            return h[0].float().reshape(g, g, -1).cpu().numpy()
    return run


def prep(a, side):
    import torch
    import torch.nn.functional as F
    x = torch.from_numpy(a).permute(2, 0, 1)[None].float() / 255
    x = F.interpolate(x, scale_factor=-(-side // min(a.shape[:2])), mode="nearest")
    return F.interpolate(x, size=(side, side), mode="bilinear", antialias=True).clamp(0, 1)


def main():
    os.makedirs(OUT, exist_ok=True)
    sets = images()
    rep = {}
    for name, (_, side) in ENCODERS.items():
        t0 = time.time()
        run = encoder(name)
        rep[name] = {}
        for s, ims in sets.items():
            v = [lds(run(prep(a, side))) for a in ims]
            rep[name][s] = {"lds": round(float(np.mean(v)), 4), "se": round(float(np.std(v) / np.sqrt(len(v))), 4)}
        print(f"{name:10s} {rep[name]}  {time.time() - t0:.0f}s", flush=True)
        with open(f"{OUT}/lds.json", "w") as fh:
            json.dump(rep, fh, indent=1)


if __name__ == "__main__":
    main()
