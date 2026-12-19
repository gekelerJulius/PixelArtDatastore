"""Gate 1 of docs/generation/first-approach.md: does Iris-3B's pixel-space prior
carry the owner's 4s and 5s, and at which integer scale?

Draws the owner's human 4s and 5s (lossless, gated), takes a centred
grid-aligned native crop of at most CROP x CROP (each side floored to 16),
composites it onto a key colour not in its palette (alpha.md; Iris is RGB),
and upscales it NEAREST by k in KS. Then, with the empty prompt and no CFG -
the question is the prior, not the text:

* `one-step t` - noise to t and read the model's clean estimate x0 = xt - t v
  once. This is what gate 3's categorical head would replace, so its error is
  the head's headroom;
* `sdedit t`   - noise to t and integrate Iris's own DPM-Solver++ to 0 in
  SD_STEPS steps: whether the prior pulls art toward photographs;
* `klein-vae`  - FLUX.2 klein's VAE round trip of the same crop at the same k,
  the latent route's floor on identical images (§ 14jn measured it on sprites).

Each output is block-medianed at the true k and snapped to the crop's true
palette, the oracle reading of § 14jn's `raw_structure`. It is scored by the
share of pixels that land on their true palette entry, by the closest-shade gap,
and by the survival of near-colour 2x2 checkerboards (probes/dither_vae.py's
windows). Outputs are written losslessly under OUT first, so an interrupted run
resumes and the CPU half re-runs alone with --cpu-only.

    systemctl --user stop pad-pipeline.scope
    ./gpu-job.sh iris-rt env PYTHONPATH=$PWD .venv/bin/python probes/iris_roundtrip.py
    ./gpu-job.sh iris-bench env PYTHONPATH=$PWD .venv/bin/python probes/iris_roundtrip.py --bench  # gate 2
"""
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from pad import answers, db, pg, util
from probes.dither_vae import windows
from probes.klein_vae_roundtrip import composite

IRIS = os.environ.get("IRIS_DIR", "scratchpad/iris")
OUT = os.environ.get("IRIS_RT_OUT", "scratchpad/iris_rt")
N, CROP, KS = 64, 256, (1, 2, 4)
ONE_STEP, SDEDIT, SD_STEPS = (0.1, 0.3, 0.5, 0.7), (0.3, 0.5), 12
GAPS = ((0, 4), (4, 8), (8, 16), (16, 32), (32, 256))


def sample(conn):
    return conn.execute(f"""
        SELECT i.id, i.clean_path FROM image_facts f JOIN images i ON i.id = f.image_id
        WHERE f.attr = 'pref' AND f.source = 'human' AND f.value IN ('4', '5')
          AND f.{answers.NOT_BULK} AND i.state = 'live' AND {pg.gate_sql()}
          AND i.was_lossy = false AND i.clean_path IS NOT NULL
          AND least(i.native_w, i.native_h) >= 64
        ORDER BY {pg.draw('i.id')} LIMIT {N}""").fetchall()


def crop(path):
    rgb, _ = composite(path)
    h, w = (min(CROP, s) // 16 * 16 for s in rgb.shape[:2])
    y, x = (rgb.shape[0] - h) // 2, (rgb.shape[1] - w) // 2
    return np.ascontiguousarray(rgb[y:y + h, x:x + w])


def to_png(t, dst):
    a = ((t[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(a).save(dst)


def config():
    from iris3b.config import inference_config
    from omegaconf import OmegaConf
    return inference_config(OmegaConf.to_container(OmegaConf.load(f"{IRIS}/config.yaml")),
                            [f"text_encoder.null_embed_dir={OUT}"])


def load(cfg):
    import torch
    from iris3b.models.dit import IrisDiT
    from safetensors.torch import load_file
    torch.set_float32_matmul_precision("high")
    with torch.device("meta"):
        model = IrisDiT(cfg.model)
    model.load_state_dict(load_file(f"{IRIS}/model.safetensors"), strict=True, assign=True)
    # bf16 weights: fp32 is 12 GB, the whole card (CLAUDE.md: bf16 by default)
    return quantize(model.eval().to("cuda", torch.bfloat16), os.environ.get("QUANT", "bf16"))


def big(m, _name=""):
    """The 299 trunk Linears hold 2.985 of Iris's 2.988B; embedders, pixel blocks and the head stay bf16 as QLoRA
    keeps its small layers."""
    import torch
    return isinstance(m, torch.nn.Linear) and m.weight.numel() >= 2**20


def quantize(model, kind):
    """In place, before the LoRA is injected (peft picks its layer class from the base layer's type). int8 is
    torchao's per-channel weight-only (3.0 GB); nf4 is bitsandbytes' QLoRA layer (1.6 GB), quantised when it moves
    to the card."""
    import torch
    if kind == "int8":
        from torchao.quantization import Int8WeightOnlyConfig, quantize_
        quantize_(model, Int8WeightOnlyConfig(), filter_fn=big)
    elif kind == "nf4":
        import bitsandbytes as bnb
        for name, m in list(model.named_modules()):
            if big(m):
                q = bnb.nn.Linear4bit(m.in_features, m.out_features, m.bias is not None, compute_dtype=torch.bfloat16,
                                      quant_type="nf4", device=m.weight.device)
                q.weight = bnb.nn.Params4bit(m.weight.data, requires_grad=False, quant_type="nf4")
                if m.bias is not None:
                    q.bias = m.bias
                q = q.to(m.weight.device)  # Params4bit quantises on its first move
                parent, _, leaf = name.rpartition(".")
                setattr(model.get_submodule(parent), leaf, q)
        model.is_loaded_in_4bit = True  # what peft's dispatcher reads to choose its bnb LoRA layer
    elif kind != "bf16":
        raise ValueError(kind)
    return model


def gpu_pass(rows):
    import iris3b.text  # noqa: F401  (registers the encoder)
    import torch
    from iris3b.flow.solver import FlowDPMSolver
    from iris3b.registry import TEXT_ENCODERS

    os.makedirs(OUT, exist_ok=True)
    cfg = config()
    # the 4B encoder and the 3B DiT do not share 12 GB: encode the one prompt
    # this probe uses, then free the card before the DiT loads
    enc = TEXT_ENCODERS.build(cfg.text_encoder.name, cfg.text_encoder, device="cuda")
    null = enc.null("")
    y, ymask = null.embeddings.cuda().to(torch.bfloat16), null.mask.cuda()
    del enc
    torch.cuda.empty_cache()

    model = load(cfg)

    def fn(x, tm, yy):
        return model(x.to(torch.bfloat16), tm, yy, y_mask=ymask).x.float()

    from diffusers import AutoencoderKLFlux2

    from probes.klein_vae_roundtrip import REPO
    vae = AutoencoderKLFlux2.from_pretrained(REPO, subfolder="vae", torch_dtype=torch.bfloat16).cuda().eval()
    g = torch.Generator("cuda")
    t0, done = time.time(), 0
    for n, (id_, path) in enumerate(rows):
        truth = f"{OUT}/{id_}.truth.npy"
        if not os.path.exists(truth):
            try:
                np.save(truth, crop(path))
            except Exception as e:  # noqa: BLE001  (an unreadable file is a skipped row, said so)
                print(f"skip {id_}: {e}", flush=True)
                continue
        rgb = np.load(truth)
        for k in KS:
            x = torch.from_numpy(rgb.repeat(k, 0).repeat(k, 1)).cuda().permute(2, 0, 1)[None]
            x = x.float() / 127.5 - 1
            g.manual_seed(id_ % 2**31)
            eps = torch.randn(x.shape, generator=g, device="cuda")
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                for t in ONE_STEP:
                    dst = f"{OUT}/{id_}.k{k}.one{t}.png"
                    if not os.path.exists(dst):
                        xt = (1 - t) * x + t * eps
                        to_png(xt - t * fn(xt, torch.full((1,), t * 1000, device="cuda"), y), dst)
                        done += 1
                for t in SDEDIT:
                    dst = f"{OUT}/{id_}.k{k}.sd{t}.png"
                    if not os.path.exists(dst):
                        s = FlowDPMSolver(fn, prediction="v")
                        # start the solver at t, not at pure noise
                        s.time_grid = lambda steps, shift, t=t: np.linspace(t, 0, steps + 1).tolist()
                        to_png(s.sample((1 - t) * x + t * eps, y, steps=SD_STEPS), dst)
                        done += 1
                dst = f"{OUT}/{id_}.k{k}.klein.png"
                if not os.path.exists(dst):
                    to_png(vae.decode(vae.encode(x.to(torch.bfloat16)).latent_dist.mode()).sample, dst)
        if n % 8 == 0:
            print(f"gpu {n}/{len(rows)} rows, {done} outputs, {time.time() - t0:.0f}s,"
                  f" {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB peak", flush=True)


def bench(k=4, side=1024, batch=1, steps=200, rank=64, ac="full"):
    """Gate 2: one training step of the recipe at 1 MP - LoRA on every block
    Linear, the native-grid categorical head on the last block's tokens, full
    activation checkpointing, bf16 autocast. Text features are random tensors
    of the encoder's shape: cost does not depend on their values, and cached
    features are what training would read."""
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, inject_adapter_in_model

    cfg = config()
    model = load(cfg)
    model.requires_grad_(False)
    model = inject_adapter_in_model(LoraConfig(r=rank, lora_alpha=rank, target_modules=[
        "q_proj", "k_proj", "v_proj", "attn_gate", "attn_proj", "q_proj_x", "k_proj_x", "v_proj_x",
        "q_proj_y", "k_proj_y", "v_proj_y", "proj_x", "proj_y", "attn_gate_x", "attn_gate_y",
        "w1", "w2", "w3"]), model)
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
    model.train()
    model.activation_checkpointing = ac
    a = 16 // k
    head = torch.nn.Linear(cfg.model.hidden_size, a * a * 3 * 256, device="cuda")
    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    print(f"trainable {sum(p.numel() for p in params) / 1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(params, 1e-4)
    depth, n = cfg.model.depth, side // k
    y = torch.randn(batch, cfg.text_encoder.max_length, len(cfg.text_encoder.hidden_layers),
                    cfg.text_encoder.dim, device="cuda", dtype=torch.bfloat16)
    ymask = torch.ones(batch, cfg.text_encoder.max_length, device="cuda", dtype=torch.long)
    torch.cuda.reset_peak_memory_stats()
    times, smi = [], []
    for step in range(steps):
        t0 = time.time()
        x0 = torch.randint(0, 256, (batch, 3, n, n), device="cuda")
        up = (x0.float() / 127.5 - 1).repeat_interleave(k, 2).repeat_interleave(k, 3)
        t = torch.sigmoid(torch.randn(batch, device="cuda"))
        xt = (1 - t.view(-1, 1, 1, 1)) * up + t.view(-1, 1, 1, 1) * torch.randn_like(up)
        with torch.autocast("cuda", torch.bfloat16):
            out = model(xt, t * 1000, y, capture=(depth,), y_mask=ymask)
            logits = head(out.features[depth])  # [B, L, a*a*3*256]
        g = n // a
        # token (gy, gx) owns art pixels [gy*a:(gy+1)*a, gx*a:(gx+1)*a]
        target = x0.view(batch, 3, g, a, g, a).permute(0, 2, 4, 3, 5, 1).reshape(batch, g * g, -1)
        # CE stays fp32: a bf16 logsumexp over 256 classes is where the error lands
        loss = F.cross_entropy(logits.float().view(-1, 256), target.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        times.append(time.time() - t0)
        if step % 20 == 10:
            smi.append(util.smi())
            print(f"step {step} {times[-1]:.2f}s loss {loss.item():.3f} smi {smi[-1]}", flush=True)
    sec = float(np.median(times[steps // 4:]))
    print(f"\nk={k} side={side} batch={batch} rank={rank} ac={ac}: {sec:.2f} s/step median over"
          f" {len(times) - steps // 4}, {batch / sec:.2f} img/s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
          f" allocated / {torch.cuda.max_memory_reserved() / 2**30:.1f} reserved; smi (util%, W, MiB): {smi}")


def score(job):
    id_, k, mode = job
    t = np.load(f"{OUT}/{id_}.truth.npy").astype(np.int16)
    h, w = t.shape[:2]
    out = np.asarray(Image.open(f"{OUT}/{id_}.k{k}.{mode}.png").convert("RGB"), np.float32)
    raw = np.median(out.reshape(h, k, w, k, 3), axis=(1, 3))
    pal = np.unique(t.reshape(-1, 3), axis=0)
    tree = cKDTree(pal.astype(float))
    ok = (pal[tree.query(raw.reshape(-1, 3))[1]].reshape(t.shape) == t).all(-1)
    d, _ = windows(t)
    win = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
    return {"id": id_, "k": k, "mode": mode, "structure": float(ok.mean()),
            "dither": float(win[d].mean()) if d.sum() >= 20 else None,
            "gap": float(tree.query(pal.astype(float), k=2, p=np.inf)[0][:, 1].min()) if len(pal) > 1 else 255.0,
            "colours": len(pal)}


def report(res):
    by = defaultdict(list)
    for r in res:
        by[(r["k"], r["mode"])].append(r)
    print("\nshare of native pixels on their true palette entry (oracle scale + palette)")
    print(f"{'k':>2} {'mode':>9} {'n':>4} {'mean':>7} {'>=.99 [95% CI]':>24} "
          + " ".join(f"gap{a}-{b}" for a, b in GAPS) + "  dither2x2 (n)")
    for (k, m), rs in sorted(by.items()):
        n = len(rs)
        c = sum(r["structure"] >= 0.99 for r in rs)
        lo, hi = util.ci(c, n)
        gaps = []
        for a, b in GAPS:
            g = [r["structure"] for r in rs if a <= r["gap"] < b]
            gaps.append(f"{np.mean(g):.3f}({len(g)})" if g else "-")
        dd = [r["dither"] for r in rs if r["dither"] is not None]
        print(f"{k:>2} {m:>9} {n:>4} {np.mean([r['structure'] for r in rs]):7.3f} "
              f"{c / n:.3f} [{lo:.3f}, {hi:.3f}] " + " ".join(gaps)
              + (f"  {np.mean(dd):.3f} ({len(dd)})" if dd else ""))
    # same images, same k: Iris against klein's VAE, paired
    print("\npaired against klein-vae at the same k: mean structure diff [95% CI]")
    for (k, m), rs in sorted(by.items()):
        if m == "klein":
            continue
        kl = {r["id"]: r["structure"] for r in by[(k, "klein")]}
        a = np.array([r["structure"] for r in rs if r["id"] in kl])
        b = np.array([kl[r["id"]] for r in rs if r["id"] in kl])
        if len(a):
            lo, hi = util.boot(lambda u, v: float(np.mean(u - v)), a, b)
            print(f"{k:>2} {m:>9} n={len(a):>3} {np.mean(a - b):+.3f} [{lo:+.3f}, {hi:+.3f}]")


def main():
    if "--bench" in sys.argv:
        import torch
        # full checkpointing: 1024 b1 2.54 s/step, 512 b1 0.61 and batching
        # buys nothing at 100% card (1.64 -> 1.60 -> 1.45 img/s at b1/2/4);
        # what is left to buy is the recompute
        for side, b, ac in ((512, 1, "none"), (512, 1, "selective_op"), (1024, 1, "selective_op"),
                            (1024, 1, "selective_layer")):
            try:
                bench(side=side, batch=b, steps=120, ac=ac)
            except torch.OutOfMemoryError as e:  # the batch that does not fit is the answer
                print(f"side {side} batch {b} ac {ac}: OOM {str(e)[:120]}", flush=True)
            finally:
                torch.cuda.empty_cache()
        return
    conn = db.connect()
    rows = sample(conn)
    conn.close()
    print(f"{len(rows)} rows", flush=True)
    if "--cpu-only" not in sys.argv:
        gpu_pass(rows)
    modes = [f"one{t}" for t in ONE_STEP] + [f"sd{t}" for t in SDEDIT] + ["klein"]
    jobs = [(id_, k, m) for id_, _ in rows for k in KS for m in modes
            if os.path.exists(f"{OUT}/{id_}.k{k}.{m}.png")]
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(score, jobs, chunksize=8))
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(res, f)
    report(res)


if __name__ == "__main__":
    main()
