"""DC-AE's decoder fine-tuned on the corpus, encoder frozen (todo 174, § 14km's follow-up, 2026-10-28).

The snapped VAE round trip alone reads SigLIP 0.827 at sana_ft's 512 canvas and 0.655 at 1024 (§ 14km): the lost
detail is the decoder's, not the transformer's. A frozen encoder keeps the latent space, so the SANA LoRA and every
stored draw stay valid and the decode costs what it did. The target is the NEAREST enlargement itself, so every
k x k cell is one colour and L1 against it asks for exactly the flat, hard-edged cell a pixel-art decode should be.

    ./gpu-job.sh dcae-dec .venv/bin/python -m probes.dcae_dec OUT_DIR   # resumes from OUT_DIR/last.pt
    DCAE_DEC=OUT_DIR/best.pt python -m probes.siglip_why vae 512,1024   # the gate: snapped round trip
"""
import math
import os
import sys
import time

import numpy as np

os.environ.setdefault("DATA", "corpus")
TOPS = [int(t) for t in os.environ.get("DEC_TOPS", "512,1024").split(",")]  # both canvases a draw may use
CROP = int(os.environ.get("DEC_CROP", "8"))  # latent cells per side of a training crop: 256 px
BATCH = int(os.environ.get("DEC_BATCH", "8"))
LR = float(os.environ.get("DEC_LR", "2e-5"))  # low: the decoder is good everywhere but the cell edge
EVAL_S = float(os.environ.get("EVAL_S", "1800"))
N_EVAL = 64


def canvas(a, top):
    """-> (enlarged canvas tensor [3, H, W] in [-1, 1], k)"""
    import torch

    from probes import sana_ft
    h, w = a.shape[:2]
    k = max(1, top // max(h, w))
    H, W = sana_ft.ceil_grid(h * k), sana_ft.ceil_grid(w * k)
    return torch.from_numpy(sana_ft.enlarge(a, k, H, W)).permute(2, 0, 1), k


def crops(v, rs, idx, top, rng, dev):
    """-> (latents, targets) of CROP x CROP latent cells, one random window per row, encoded whole (no grad) so a
    crop's latents are the ones a full draw would carry."""
    import torch
    zs, xs = [], []
    for i in idx:
        x, _ = canvas(rs[i][1], top)
        x = x[None].to(dev)
        with torch.no_grad():
            z = v.encode(x).latent
        c = min(CROP, z.shape[2], z.shape[3])
        t, l = rng.integers(0, z.shape[2] - c + 1), rng.integers(0, z.shape[3] - c + 1)
        zs.append(z[..., t:t + c, l:l + c])
        xs.append(x[..., t * 32:(t + c) * 32, l * 32:(l + c) * 32])
    c = min(z.shape[-1] for z in zs)  # a picture under CROP cells sets the batch's size
    return torch.cat([z[..., :c, :c] for z in zs]), torch.cat([x[..., :c * 32, :c * 32] for x in xs])


def evaluate(v, rs, ev, dev):
    """Held-out L1 of the whole decode, per canvas, and the share of k x k cells that snap to one colour."""
    import torch
    out = {}
    v.eval()
    for top in TOPS:
        l1 = []
        for i in ev:
            x, _ = canvas(rs[i][1], top)
            x = x[None].to(dev)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                y = v.decode(v.encode(x).latent).sample.float().clamp(-1, 1)
            l1.append(float((y - x).abs().mean()))
        out[top] = float(np.mean(l1))
    v.train()
    return out


def main(out):
    import torch
    from diffusers import AutoencoderDC

    from pad import util
    from probes import sana_ft
    from probes import student as s
    torch.set_float32_matmul_precision("high")
    dev = util.device(fallback=False)
    os.makedirs(out, exist_ok=True)
    rs = s.rows()
    near = s.near_hold([r[0] for r in rs[:s.N_EVAL]])
    train = [i for i in range(s.N_EVAL, len(rs)) if rs[i][0] not in near]
    ev = train[-N_EVAL:]  # corpus rows the decoder never sees; scene128 is the gate's, through siglip_why
    train = train[:-N_EVAL]
    print(f"dcae dec: {len(train)} rows, {len(ev)} held out, tops {TOPS}", flush=True)
    v = AutoencoderDC.from_pretrained(sana_ft.REPO, subfolder="vae").to(dev).train()
    v.encoder.requires_grad_(False)
    params = list(v.decoder.parameters())
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    st = {"step": 0, "train_s": 0.0, "best": math.inf, "evals": {}}
    if os.path.exists(f"{out}/last.pt"):
        ck = torch.load(f"{out}/last.pt", map_location="cpu")
        v.decoder.load_state_dict(ck["dec"])
        opt.load_state_dict(ck["opt"])
        st = ck["state"]
        print(f"resumed at step {st['step']}, {st['train_s'] / 3600:.2f} h", flush=True)

    def checkpoint():
        e = evaluate(v, rs, ev, dev)
        st["evals"][st["step"]] = e
        mean = float(np.mean(list(e.values())))
        print(f"eval step {st['step']}: " + " ".join(f"top{k} {x:.4f}" for k, x in e.items()) + f" mean {mean:.4f}",
              flush=True)
        better = mean < st["best"]
        st["best"] = min(mean, st["best"])
        dec = {k: x.detach().cpu() for k, x in v.decoder.state_dict().items()}
        torch.save({"dec": dec, "opt": opt.state_dict(), "state": st}, f"{out}/last.pt.tmp")
        os.replace(f"{out}/last.pt.tmp", f"{out}/last.pt")
        if better:
            torch.save({"dec": dec, "state": st}, f"{out}/best.pt")

    if st["step"] == 0:
        checkpoint()  # the untuned decoder's line
    rng = np.random.default_rng(st["step"])
    since, run, t_log = st["train_s"], [], time.time()
    while True:
        t0 = time.time()
        z, x = crops(v, rs, rng.choice(train, BATCH, replace=False), int(rng.choice(TOPS)), rng, dev)
        with torch.autocast("cuda", torch.bfloat16):
            y = v.decode(z).sample.float()
        loss = (y - x).abs().mean()
        if not torch.isfinite(loss):  # DC-AE's bf16 decode goes NaN on some inputs; skip rather than poison Adam
            print(f"step {st['step']}: non-finite loss, skipped", flush=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        st["step"] += 1
        st["train_s"] += time.time() - t0
        run.append(loss.item())
        if time.time() - t_log > 120:
            print(f"step {st['step']} {st['train_s'] / 3600:.2f} h l1 {np.mean(run):.4f} "
                  f"{st['step'] / max(st['train_s'], 1):.2f} it/s", flush=True)
            run, t_log = [], time.time()
        if st["train_s"] - since >= EVAL_S:
            since = st["train_s"]
            checkpoint()


if __name__ == "__main__":
    main(sys.argv[1])
