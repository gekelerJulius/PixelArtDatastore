"""Gate 2 of paradigm.md: SANA composes, a palette-index renderer draws (2026-10-27).

pix_render.py's MaskGIT refiner decides every pixel as a palette index, so it cannot blur, but trained on Iris's
x0 at t <= 0.3 it only restated its condition (§ 14jx). Here the condition is the SANA LoRA's one-step x0 at mid t
of a real, so the renderer has to invent the detail SANA's look lacks, and the target is that real. A draw takes
the same path: SANA's draw is renoised to t and its one-step x0 is the condition (x0()), so training and drawing
read one distribution. The palette at draw time is the draw's own k-means at the prompt's budget, as student_pal's.

    LORA=... ./gpu-job.sh sana-pairs .venv/bin/python -m probes.sana_pairs pairs OUT.pkl     # pix_render's PIX_PAIRS
    LORA=... .venv/bin/python -m probes.sana_pairs draw SRC_DIR OUT_DIR [T]    # SRC's samples.npz "ims" -> "render"
    LORA=... PAL=real|soft .venv/bin/python -m probes.sana_pairs recon OUT_DIR [T]    # the ceiling, on scene128's reals
"""
import os
import sys
import time

import numpy as np

N = int(os.environ.get("N_PAIRS", "6000"))
T_LO, T_HI = float(os.environ.get("T_LO", "0.2")), float(os.environ.get("T_HI", "0.6"))
# gate 2's pairs ran under student's default DATA=sprites, so the renderer trained on 64-128 px pictures and was
# benched on scene128 (long side 128-474, p50 192). Scene pairs: DATA=all MIN_LONG=128
MIN_LONG = int(os.environ.get("MIN_LONG", "0"))


def x0(pipe, a, cap, t, g, dev):
    """Native uint8 rgb -> SANA's one-step x0 of it noised to t, BOX-returned to native, as Oklab float16."""
    import torch
    import torch.nn.functional as F

    from probes import sana_ft
    from probes.iris_palsample import oklab
    h, w = a.shape[:2]
    k = sana_ft.canvas(h, w)[0]
    H, W = sana_ft.ceil_grid(h * k), sana_ft.ceil_grid(w * k)
    x = torch.from_numpy(sana_ft.enlarge(a, k, H, W)).permute(2, 0, 1)[None].to(dev)  # edge-padded to the grid
    with torch.no_grad():
        z0 = pipe.vae.encode(x).latent * pipe.vae.config.scaling_factor
        e, m = sana_ft.text(pipe, [cap], dev)
        zt = (1 - t) * z0 + t * torch.randn(z0.shape, generator=g, device=dev)
        with torch.autocast("cuda", torch.bfloat16):
            v = pipe.transformer(zt.to(torch.bfloat16), encoder_hidden_states=e, encoder_attention_mask=m,
                                 timestep=torch.full((1,), t * 1000, device=dev), return_dict=False)[0]
        im = pipe.vae.decode((zt - t * v.float()) / pipe.vae.config.scaling_factor).sample.clamp(-1, 1)
    top, left = (H - h * k) // 2, (W - w * k) // 2
    im = F.avg_pool2d(im[..., top:top + h * k, left:left + w * k], k)[0].permute(1, 2, 0)
    return oklab(im.float()).half().cpu().numpy()


def setup():
    import torch

    from pad import util
    from probes import sana_ft
    torch.set_float32_matmul_precision("high")
    dev = util.device(fallback=False)
    pipe = sana_ft.load(dev, train=False)
    sana_ft.set_lora(pipe, os.environ["LORA"])
    return pipe, dev


def pairs(out):
    import pickle

    import torch

    from probes import student as s
    rs = s.rows()
    near = s.near_hold([r[0] for r in rs[:s.N_EVAL]])
    rng = np.random.default_rng(0)
    pool = [i for i in range(s.N_EVAL, len(rs)) if rs[i][0] not in near and min(rs[i][1].shape[:2]) >= 64
            and max(rs[i][1].shape[:2]) >= MIN_LONG]
    print(f"pairs: {len(pool)} candidates, drawing {min(N, len(pool))}", flush=True)
    pick = rng.permutation(pool)[:N]
    pipe, dev = setup()
    g = torch.Generator(dev).manual_seed(0)
    res, t0 = [], time.time()
    for n, i in enumerate(pick):
        iid, a, cap = rs[i][:3]
        # the caption rides along for its colour budget (pix_adv); pix_render.split reads fields 1 and 2
        res.append((iid, a[..., :3], x0(pipe, a[..., :3], cap, float(rng.uniform(T_LO, T_HI)), g, dev), cap))
        if n % 200 == 199:
            print(f"pairs {n + 1}/{len(pick)} {(time.time() - t0) / (n + 1):.2f} s each", flush=True)
    with open(out, "wb") as fh:
        pickle.dump(res, fh)


def draw(src, out, t="0.4"):
    """SANA's draws (src/samples.npz "ims") -> renoised to t, x0, rendered by pix_render into palette indices."""
    import json

    import torch

    from probes import pix_adv
    from probes import pix_render as pr
    from probes.chroma_scale import scale
    from probes.iris_palsample import budget, kmeans, oklab
    prompts = json.load(open("scratchpad/scene128/prompts.json"))
    ims = np.load(f"{src}/samples.npz", allow_pickle=True)["ims"]
    # PAL_SRC: another arm's draws of the same prompts to take the palette from. The palette is the pixel critic's
    # lever (recon: 0.526 from the real's palette, 0.657 from the x0's), and the w3 finish's draws carry corpus colours
    z = np.load(f"{os.environ['PAL_SRC']}/samples.npz", allow_pickle=True) if os.environ.get("PAL_SRC") else None
    pal_ims = z[z.files[0]] if z is not None else ims
    pipe, dev = setup()
    path = os.environ.get("RENDER", f"{pr.OUT}/best.pt")
    m = pr.load(path).to(dev)
    head = pix_adv.load_pal(path)  # a pix_adv checkpoint draws its palette as it trained: x0 k-means + its head
    head = head.to(dev) if head is not None else None
    g = torch.Generator(dev).manual_seed(0)
    res, t0 = [], time.time()
    for k, (a, pa, (cap, h, w)) in enumerate(zip(ims, pal_ims, prompts)):
        soft = torch.from_numpy(x0(pipe, a, cap, float(t), g, dev).astype(np.float32)).to(dev)
        if head is not None:
            with torch.no_grad():
                pal = pix_adv.palette(head, soft, budget(cap))
        else:
            lab = oklab(torch.from_numpy(pa[..., :3].astype(np.float32) / 127.5 - 1).to(dev)).reshape(1, -1, 3)
            pal = kmeans(lab, budget(cap), iters=8)  # the draw's own contrast, not the softer x0's
        idx = pr.render(m, soft.permute(2, 0, 1)[None], pal, seed=k)
        # student_pal's x0.8: SANA's draws are oversaturated (paradigm.md gate 1), and the palette is taken from them;
        # a learned palette was trained against the critics at chroma 1
        chroma = float(os.environ.get("CHROMA", "1.0" if head is not None else "0.8"))
        res.append(scale(pr.paint(pal.cpu(), idx.cpu())[0], chroma))
        if k % 16 == 15:
            print(f"render {k + 1}/{len(ims)} {(time.time() - t0) / (k + 1):.2f} s each", flush=True)
    os.makedirs(out, exist_ok=True)
    o = np.empty(len(res), object)
    o[:] = res
    np.savez(f"{out}/samples.npz", render=o)


def recon(out, t="0.3"):
    """The ceiling of C: scene128's reals -> x0 at t -> rendered, so the composition is the real one. PAL=real takes the
    palette from the real (as training does), PAL=soft from the x0 at CHROMA (as a draw takes it from SANA's draw).
    Comparable with paradigm.md gate 1's reals through the palette finish (pixel 0.571, KID 0.005)."""
    import pickle

    import torch

    from probes import pix_render as pr
    from probes.chroma_scale import scale
    from probes.iris_palsample import budget, kmeans, oklab
    with open("scratchpad/scene128/data.pkl", "rb") as fh:
        rows = pickle.load(fh)
    pipe, dev = setup()
    m = pr.load(os.environ.get("RENDER", f"{pr.OUT}/best.pt")).to(dev)
    g = torch.Generator(dev).manual_seed(0)
    real_pal = os.environ.get("PAL", "real") == "real"
    res = []
    for k, (_, a, cap) in enumerate(rows):
        a = a[..., :3]
        soft = torch.from_numpy(x0(pipe, a, cap, float(t), g, dev).astype(np.float32)).to(dev)
        src = oklab(torch.from_numpy(a.astype(np.float32) / 127.5 - 1).to(dev)) if real_pal else soft
        pal = kmeans(src.reshape(1, -1, 3), budget(cap), iters=8)
        im = pr.paint(pal.cpu(), pr.render(m, soft.permute(2, 0, 1)[None], pal, seed=k).cpu())[0]
        res.append(im if real_pal else scale(im, float(os.environ.get("CHROMA", "0.8"))))
    os.makedirs(out, exist_ok=True)
    o = np.empty(len(res), object)
    o[:] = res
    np.savez(f"{out}/samples.npz", render=o)


if __name__ == "__main__":
    {"pairs": pairs, "draw": draw, "recon": recon}[sys.argv[1]](*sys.argv[2:])
