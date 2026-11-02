"""PixelDiT-T2I (NVIDIA, 1.3B, pixel space) drawing scene128 zero-shot: does a pretrained pixel model already know the
objects the from-scratch student lacks? (TODO 184; 2026-11-01)

The student is 97M from scratch on under one epoch of 1.1M pixel-art rows, so its R@1 gap to Iris (0.41 against 0.90)
is object knowledge it never had the data to learn (layout_metrics: its coarse layout already ties Iris's). PixelDiT is
the same shape as the student (patch-16 transformer + pixel-level blocks, no VAE) and was trained on web scale, so it
is the candidate initialisation. Each prompt is drawn at an integer multiple of its canvas and BOX-reduced back to
it, as layout_gate draws SANA; `_fin` adds the deploy palette finish student_swap's FINISH uses. The multiple is set by
canvas *area* (size): at long side <= 512 the 0.10 Mpx k=1 canvases scored R@1 0.06 and 0.25 Mpx ones 0.71, while at
1024^2 area every k from 2 to 8 held 0.84-1.00 and odd k was no worse than even (0.926 against 0.865), so it is the
model's training area that matters and not patch alignment. PD_FT loads probes/pixeldit_ft's weights.

    PYTHONPATH=. .venv/bin/python probes/pixeldit_draw.py NAME     (-> scratchpad/student_bench/NAME{,_fin})

Needs github.com/NVlabs/PixelDiT cloned at PIXELDIT_REPO (its t2i/ is imported as is) and the checkpoint at
PIXELDIT_CKPT; it runs on this venv (torch 2.14, transformers 5.17), not the repo's pinned torch 2.5.
"""
import json
import os
import sys
import time

import numpy as np

REPO = os.environ.get("PIXELDIT_REPO", "/home/juli/PixelDiT")
CKPT = os.environ.get("PIXELDIT_CKPT", "/home/juli/models/pixeldit/pixeldit_t2i_v1.pth")
CONFIG = f"{REPO}/t2i/configs/PixelDiT_1024px_pixel_diffusion_stage3.yaml"
AREA_HI, AREA_LO = 1024 ** 2, 512 ** 2
AREA = int(os.environ.get("PD_AREA", str(AREA_HI)))
FT = os.environ.get("PD_FT")
# 1.47x on the CFG pair at 1024^2, outputs equal to bf16 rounding (fast(), pixeldit_fullft_mem.checkpointed)
COMPILE = os.environ.get("PD_COMPILE", "1") == "1"
STEPS, CFG =  int(os.environ.get("PD_STEPS", "25")), float(os.environ.get("PD_CFG", "4.5"))  # the paper's GenEval/DPG setting
NEG = os.environ.get("PD_NEG", "")
SEED = int(os.environ.get("SEED", "0"))
# Iris's in-sampler projection (iris_palsample.make_solver): every x0 onto the k-grid, and from T_FIT onto a palette
# fitted to that x0, refitted until T_FREEZE. PixelDiT drew free and was snapped once at the end, and 8 h of DUO
# drifted 93 of 128 draws onto one hue while Iris h18, trained through its projection, read colour AUC 0.73 (TODO 184)
PROJ = os.environ.get("PD_PROJ", "0") == "1"
BENCH = os.environ.get("BENCH", "scratchpad/scene128")
ROOT = "scratchpad/student_bench"


def size(h, w, area=AREA, grid=16):
    """Native (h, w) -> (k, H, W): the integer NEAREST factor whose canvas area is closest to `area` on a log scale,
    stepped down while the canvas passes 1.1x the area (nearest-k alone reached 1.5 Mpx at small k, and the full
    fine-tune ran out of the card there: 7.7 GiB at 1 Mpx) or its long side 1.5x the square's (a 4:1 strip at full
    area is outside every aspect bucket the model trained on), and the canvas ceil'd to the patch grid. Never below 1:
    nothing is shrunk."""
    import math
    k0 = math.sqrt(area / (h * w))
    k = max(1, min((math.floor(k0), math.ceil(k0)), key=lambda c: abs(math.log(max(c, 1) / k0))))
    while k > 1 and (k * k * h * w > 1.1 * area or k * max(h, w) > 1.5 * math.sqrt(area)):
        k -= 1
    return k, -(-h * k // grid) * grid, -(-w * k // grid) * grid


class Project:
    """iris_palsample's Projected.project as DPM_Solver's correcting_x0_fn, on the image's region of the canvas (the
    padding is left as drawn). Straight-through: the value is the projected x0, the gradient the block mean's, as
    Projected.rollout's, so DUO's rollout trains through what the deploy draw does."""

    def __init__(self, k, top, left, h, w, n):
        self.k, self.box, self.n, self.pal = k, (top, top + h * k, left, left + w * k), n, None

    def __call__(self, x0, t):
        import torch
        import torch.nn.functional as F
        os.environ.setdefault("PRESET", "deploy")  # T_FIT and PALFIT are read on import
        from probes import iris_palsample as ps
        from probes.pixcolor import from_oklab, lloyd, nearest, oklab
        a, b, c, d = self.box
        soft = F.avg_pool2d(x0[:, :, a:b, c:d].float(), self.k)
        hard = soft.detach()
        t = float(t.flatten()[0]) - 1e-6  # solver times are float32: 0.2 reads 0.2000000003 and missed T_FIT 0.2
        if t <= ps.T_FIT:
            with torch.no_grad():
                _, _, h, w = hard.shape
                lab = oklab(hard.permute(0, 2, 3, 1))
                if self.pal is None:
                    self.pal = ps.fit(lab, self.n)
                elif t > ps.T_FREEZE:
                    self.pal = lloyd(lab.reshape(1, -1, 3) if ps.PALFIT == "all" else ps.interior(lab), self.pal)
                hard = from_oklab(nearest(lab.reshape(1, -1, 3), self.pal)).reshape(1, h, w, 3).permute(0, 3, 1, 2)
        out = x0.clone()
        out[:, :, a:b, c:d] = F.interpolate(soft + (hard - soft).detach(), scale_factor=self.k, mode="nearest").to(x0.dtype)
        return out


def load(dev, text=True):
    import pyrallis
    import torch
    sys.path.insert(0, f"{REPO}/t2i")
    sys.path.insert(0, REPO)
    from diffusion.model.builder import build_model, get_tokenizer_and_text_encoder
    from diffusion.utils.config import PixDiTConfig, model_init_config
    config = pyrallis.parse(config_class=PixDiTConfig, config_path=CONFIG, args=[])
    tok, te = get_tokenizer_and_text_encoder(name=config.text_encoder.text_encoder_name, device=dev) if text else (None, None)
    model = build_model(config.model.model, use_fp32_attention=config.model.get("fp32_attention", False),
                        **model_init_config(config, latent_size=config.model.image_size))
    sd = torch.load(CKPT, map_location="cpu")["state_dict"]
    sd.pop("pos_embed", None)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if FT:
        model.load_state_dict(torch.load(FT, map_location="cpu", weights_only=False)["model"])
    print(f"PixelDiT {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M; missing {missing}, unexpected {unexpected}", flush=True)
    return config, tok, te, model.eval().to(dev, torch.bfloat16)


def fast(core):
    """RoPE in real arithmetic, so torch.compile can fuse it: the repo's apply_rotary_emb goes through
    view_as_complex, which inductor cannot lower. Same rotation; outputs match eager to bf16 rounding (cos 0.99982
    against eager's 0.99990 with itself, probes/pixeldit_speed.py). Global: patches the PixelDiT modules in place."""
    import torch
    import pixdit_core.modules as M
    import pixdit_core.pixeldit_t2i as T

    def rope(xq, xk, freqs_cis):
        c, s = freqs_cis[None, :, None, :, 0], freqs_cis[None, :, None, :, 1]

        def r(x):
            a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
            return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(3).type_as(x)
        return r(xq), r(xk)

    def real(f):
        def g(*a, **k):
            p = f(*a, **k)
            return torch.view_as_real(p).contiguous() if p.is_complex() else p
        return g
    M.apply_rotary_emb = T.apply_rotary_emb = rope
    core.fetch_pos, core.fetch_pos_text = real(core.fetch_pos), real(core.fetch_pos_text)
    for b in core.pixel_blocks:
        b = getattr(b, "blk", b)
        # PiT looks its RoPE up in a dict keyed by the canvas inside forward: compiled, the key is a guard and every
        # new canvas a 4-6 s recompile, past the cache limit within 64 of training's ~400 canvases
        b._fetch_pos = torch.compiler.disable(real(b._fetch_pos))


def encode(config, tok, te, prompts, dev):
    """inference.visualize's text path: the CHI preamble, then the last model_max_length tokens plus BOS."""
    import torch
    L = config.text_encoder.model_max_length
    chi = "\n".join(config.text_encoder.chi_prompt) if config.text_encoder.chi_prompt else ""
    n_all = len(tok.encode(chi)) + L - 2 if chi else L
    sel = [0] + list(range(-L + 1, 0))
    out = []
    with torch.no_grad():
        for p in prompts:
            t = tok([chi + p], max_length=n_all, padding="max_length", truncation=True, return_tensors="pt").to(dev)
            out.append((te(t.input_ids, t.attention_mask)[0][:, None][:, :, sel], t.attention_mask[:, sel]))
        nt = tok(NEG, max_length=L, padding="max_length", truncation=True, return_tensors="pt").to(dev)
        null = te(nt.input_ids, nt.attention_mask)[0][:, None]
    return out, null


def main(name):
    import torch
    from PIL import Image

    from pad import util
    torch.set_float32_matmul_precision("high")
    dev = util.device(fallback=False)
    prompts = json.load(open(f"{BENCH}/prompts.json"))
    config, tok, te, model = load(dev)
    embs, null = encode(config, tok, te, [p[0] for p in prompts], dev)
    del te
    torch.cuda.empty_cache()  # Gemma's 5 GB is done once every prompt is encoded
    if COMPILE:
        fast(model.core)
        torch._dynamo.config.cache_size_limit = 64
        for blocks in (model.core.patch_blocks, model.core.pixel_blocks):
            for i, b in enumerate(blocks):
                blocks[i] = torch.compile(b, dynamic=True)
    from diffusion import DPMS
    ims, t0 = [], time.time()
    for j, ((cap, h, w), (e, m)) in enumerate(zip(prompts, embs)):
        k, H, W = size(h, w)
        g = torch.Generator(dev).manual_seed(SEED * 10 ** 4 + j)
        z = torch.randn(1, 3, H, W, device=dev, generator=g)
        hw = torch.tensor([[float(H), float(W)]], device=dev)
        t, l = (H - h * k) // 2, (W - w * k) // 2
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            sol = DPMS(model.forward_with_dpmsolver, condition=e, uncondition=null, guidance_type="classifier-free",
                       cfg_scale=CFG, model_type="flow", schedule="FLOW", interval_guidance=[0, 1],
                       model_kwargs=dict(data_info={"img_hw": hw, "aspect_ratio": hw[:, :1] / hw[:, 1:]}, mask=m))
            if PROJ:
                os.environ.setdefault("PRESET", "deploy")  # T_FIT and PALFIT are read on import
                from probes import iris_palsample as ps
                sol.correcting_x0_fn = Project(k, t, l, h, w, ps.budget(cap))
            x = sol.sample(z, steps=STEPS, order=2, skip_type="time_uniform_flow", method="multistep",
                           flow_shift=config.scheduler.flow_shift)
        a = ((x[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        ims.append(np.asarray(Image.fromarray(a[t:t + h * k, l:l + w * k]).resize((w, h), Image.BOX)))
        if j % 16 == 15:
            print(f"draw {j + 1}/{len(prompts)} {(time.time() - t0) / (j + 1):.2f} s each", flush=True)
    s_per = round((time.time() - t0) / len(ims), 2)
    os.environ.setdefault("PRESET", "deploy")
    from probes import iris_palsample as ps
    from probes import student as s
    fin = [ps.finish(((s.snap(torch.from_numpy(a).to(dev).permute(2, 0, 1).float() / 127.5 - 1, ps.budget(p[0])) + 1) * 127.5)
                     .round().byte().permute(1, 2, 0).cpu().numpy(), ps.DITHER_HOLD == "all" or ps.DITHER_HOLD == "1" and "dither" in p[0].lower())
           for a, p in zip(ims, prompts)]
    cfg = {"model": "PixelDiT-1300M-1024px", "ft": FT, "area": AREA, "steps": STEPS, "cfg": CFG, "neg": NEG, "seed": SEED, "s_per_image": s_per, "compile": COMPILE, "proj": PROJ}
    for n, arr in ((name, ims), (f"{name}_fin", fin)):
        os.makedirs(f"{ROOT}/{n}", exist_ok=True)
        np.savez(f"{ROOT}/{n}/samples.npz", student=np.array(arr + [None], dtype=object)[:-1], cfg=json.dumps(cfg),
                 jobs=np.c_[np.arange(len(arr)), np.zeros(len(arr), int)])
    print(name, json.dumps(cfg), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
