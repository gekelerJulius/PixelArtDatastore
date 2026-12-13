"""SANA-0.6B fine-tuned on the corpus as the student's layout stage (todo 174, 2026-10-27).

layout_gate.py's untuned SANA, renoised to t 0.6 and finished by w3, took scene128's R@1 from 0.484 to 0.914 and KID
from 0.172 to 0.082 - the layout the student never learnt from 1.36M pixel-art images alone. The pixel critic still
found it at AUC 0.854 against w3's 0.631: the finish keeps SANA's own "pixel art" look (muddy dark texture, more
detail than the corpus draws) because t 0.6 leaves the composition and its tone. This teaches SANA the corpus's look.

LoRA first, because it fits beside Gemma on the card and a look is what a LoRA moves; full weights when it plateaus.
The canvas is the integer NEAREST enlargement that keeps the long side <= 512, cut to SANA's 32 px grid (canvas()):
training crops the few pixels past the grid, a draw is made at the grid size above and cropped back, so the BOX that
returns it to native size divides by exactly k and every cell comes back one colour.

    DATA=corpus ./gpu-job.sh sana-ft .venv/bin/python -m probes.sana_ft OUT_DIR    # resumes from OUT_DIR/last.pt
"""
import math
import os
import sys
import time

import numpy as np

os.environ.setdefault("DATA", "corpus")
REPO = os.environ.get("SANA_REPO", "Efficient-Large-Model/Sana_600M_512px_diffusers")
# 1024 because at 512 one latent holds 32x32 native pixels on half of scene128 and the snapped VAE round trip alone
# reads SigLIP 0.827; at 1024 it is 0.655, inside the palette band (§ 14km)
TOP, GRID = int(os.environ.get("SANA_TOP", "512")), 32
RANK = int(os.environ.get("SANA_RANK", "64"))
LR = float(os.environ.get("SANA_LR", "1e-4"))
TOKENS = int(os.environ.get("SANA_TOKENS", "2048"))  # latent tokens per batch: 8 pictures at 512^2
EVAL_S = float(os.environ.get("EVAL_S", "1800"))  # the 30-minute checkpoint clock, train time
EVAL_SIG = (0.3, 0.6, 0.9)
DROP = 0.1  # empty caption, for CFG
SHIFT = 3.0  # the scheduler's flow_shift at 512
TARGETS = ["to_q", "to_k", "to_v", "to_out.0", "conv_inverted", "conv_point"]


def canvas(h, w):
    """Native (h, w) -> (k, H, W): the NEAREST factor and its grid-cut size (floor; a draw uses ceil_grid)."""
    k = max(1, TOP // max(h, w))
    return k, max(GRID, h * k // GRID * GRID), max(GRID, w * k // GRID * GRID)


def ceil_grid(n):
    return -(-n // GRID) * GRID


def enlarge(a, k, H, W):
    """Native uint8 rgb -> (H, W, 3) float in [-1, 1]: integer NEAREST up, centre crop (or edge pad when the
    picture is below one grid cell on a side)."""
    a = np.repeat(np.repeat(a, k, 0), k, 1)
    ph, pw = max(0, H - a.shape[0]), max(0, W - a.shape[1])
    if ph or pw:
        a = np.pad(a, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)), mode="edge")
    t, l = (a.shape[0] - H) // 2, (a.shape[1] - W) // 2
    return a[t:t + H, l:l + W].astype(np.float32) / 127.5 - 1


def buckets(shapes):
    """-> {(H, W): [row index]} by canvas size."""
    out = {}
    for i, (h, w) in enumerate(shapes):
        out.setdefault(canvas(h, w)[1:], []).append(i)
    return out


def load(dev, train=True):
    import torch
    from diffusers import SanaPipeline
    from peft import LoraConfig
    pipe = SanaPipeline.from_pretrained(REPO, torch_dtype=torch.bfloat16).to(dev)
    pipe.vae.to(torch.float32)  # DC-AE decodes to NaN in bf16 on some inputs
    if os.environ.get("DCAE_DEC"):  # probes/dcae_dec.py's decoder; the encoder and so the latent space are untouched
        pipe.vae.decoder.load_state_dict(torch.load(os.environ["DCAE_DEC"], map_location="cpu")["dec"])
    if TOP > 512:
        pipe.vae.enable_tiling()  # the fp32 decode of a 1024 latent did not fit even alone; tiled it is 0.79 s
    pipe.set_progress_bar_config(disable=True)
    pipe.transformer.add_adapter(LoraConfig(r=RANK, lora_alpha=RANK, init_lora_weights="gaussian",
                                            target_modules=TARGETS))
    if train:
        pipe.transformer.enable_gradient_checkpointing()
    return pipe


def lora_state(pipe):
    from peft import get_peft_model_state_dict
    return {k: v.detach().cpu() for k, v in get_peft_model_state_dict(pipe.transformer).items()}


def set_lora(pipe, path):
    import torch
    from peft import set_peft_model_state_dict
    set_peft_model_state_dict(pipe.transformer, torch.load(path, map_location="cpu")["lora"])


def text(pipe, caps, dev):
    """Prompt embeddings as SanaPipeline.__call__ makes them, so training and drawing read the same conditioning."""
    import inspect

    from diffusers import SanaPipeline
    chi = inspect.signature(SanaPipeline.__call__).parameters["complex_human_instruction"].default
    e, m, _, _ = pipe.encode_prompt(caps, do_classifier_free_guidance=False, device=dev,
                                    max_sequence_length=300, complex_human_instruction=chi)
    return e, m


def loss_of(pipe, x, caps, sig, noise, dev):
    """Flow-matching MSE per picture: z = (1 - s) x0 + s eps, target eps - x0, as SANA was trained."""
    import torch
    with torch.no_grad():
        # one picture at a time: 8 at 512^2 through DC-AE's fp32 encoder ran the card out of memory
        x0 = torch.cat([pipe.vae.encode(xi[None]).latent for xi in x]) * pipe.vae.config.scaling_factor
        e, m = text(pipe, caps, dev)
    if noise is None:
        noise = torch.randn_like(x0)
    s = sig.view(-1, 1, 1, 1)
    z = (1 - s) * x0 + s * noise
    with torch.autocast("cuda", torch.bfloat16):
        v = pipe.transformer(z.to(torch.bfloat16), encoder_hidden_states=e, encoder_attention_mask=m,
                             timestep=sig * 1000, return_dict=False)[0]
    return ((v.float() - (noise - x0)) ** 2).mean((1, 2, 3))


def batch(rs, idx, dev):
    import torch
    h, w = rs[idx[0]][1].shape[:2]
    k, H, W = canvas(h, w)
    x = np.stack([enlarge(rs[i][1], canvas(*rs[i][1].shape[:2])[0], H, W) for i in idx])
    return torch.from_numpy(x).permute(0, 3, 1, 2).to(dev), [rs[i][2] for i in idx]


def evaluate(pipe, rs, ev, dev):
    """Held-out flow loss at EVAL_SIG with fixed noise per row, one row at a time (rows differ in canvas)."""
    import torch
    g = torch.Generator(dev).manual_seed(0)
    out = {s: [] for s in EVAL_SIG}
    pipe.transformer.eval()
    with torch.no_grad():
        for i in ev:
            x, caps = batch(rs, [i], dev)
            n = None
            for s in EVAL_SIG:
                x0s = (1, 32, x.shape[2] // GRID, x.shape[3] // GRID)
                n = torch.randn(x0s, generator=g, device=dev) if n is None else n
                out[s].append(float(loss_of(pipe, x, caps, torch.full((1,), s, device=dev), n, dev)[0]))
    pipe.transformer.train()
    return {s: float(np.mean(v)) for s, v in out.items()}


def checkpoint(pipe, opt, st, rs, ev, dev, out):
    import torch
    e = evaluate(pipe, rs, ev, dev)
    st["evals"][st["step"]] = e
    mean = float(np.mean(list(e.values())))
    print(f"eval step {st['step']}: " + " ".join(f"s{k} {v:.4f}" for k, v in e.items()) + f" mean {mean:.4f}",
          flush=True)
    better = mean < st["best"]
    st["best"] = min(mean, st["best"])
    ck = {"lora": lora_state(pipe), "opt": opt.state_dict(), "state": st, "rank": RANK}
    torch.save(ck, f"{out}/last.pt.tmp")
    os.replace(f"{out}/last.pt.tmp", f"{out}/last.pt")
    if better:
        torch.save({"lora": ck["lora"], "state": st, "rank": RANK}, f"{out}/best.pt")


def main(out):
    import torch

    from pad import util
    from probes import student as s
    torch.set_float32_matmul_precision("high")
    dev = util.device(fallback=False)
    os.makedirs(out, exist_ok=True)
    rs = s.rows()
    near = s.near_hold([r[0] for r in rs[:s.N_EVAL]])
    ev = list(range(min(128, s.N_EVAL)))
    train = [i for i in range(s.N_EVAL, len(rs)) if rs[i][0] not in near]
    bk = buckets([rs[i][1].shape[:2] for i in train])
    bk = {key: [train[j] for j in v] for key, v in bk.items()}
    keys = list(bk)
    pw = np.array([len(bk[key]) for key in keys], np.float64)
    print(f"sana ft: {len(train)} rows in {len(keys)} canvases, {len(ev)} held out", flush=True)
    pipe = load(dev)
    params = [p for p in pipe.transformer.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    st = {"step": 0, "train_s": 0.0, "best": math.inf, "evals": {}}
    if os.path.exists(f"{out}/last.pt"):
        ck = torch.load(f"{out}/last.pt", map_location="cpu")
        set_lora(pipe, f"{out}/last.pt")
        opt.load_state_dict(ck["opt"])
        st = ck["state"]
        print(f"resumed at step {st['step']}, {st['train_s'] / 3600:.2f} h", flush=True)
    if st["step"] == 0:  # the untuned model's held-out loss, the line the LoRA has to go under
        e = evaluate(pipe, rs, ev, dev)
        st["evals"][0] = e
        print("eval step 0: " + " ".join(f"s{k} {v:.4f}" for k, v in e.items()), flush=True)
    rng = np.random.default_rng(st["step"])
    since, run, t_log = st["train_s"], [], time.time()
    while True:
        t0 = time.time()
        key = keys[rng.choice(len(keys), p=pw / pw.sum())]
        # capped: a 32x64 canvas is 2 latent tokens, and 1,024 captions through Gemma ran the card out of memory
        n = min(16, max(1, TOKENS // (key[0] // GRID * key[1] // GRID)))
        idx = list(rng.choice(bk[key], size=min(n, len(bk[key])), replace=False))
        x, caps = batch(rs, idx, dev)
        if rng.random() < 0.5:  # mirror, unless the caption says left or right
            keep = [bool(s.LR_WORDS.search(c)) for c in caps]
            x = torch.stack([xi if kp else xi.flip(-1) for xi, kp in zip(x, keep)])
        caps = ["" if rng.random() < DROP else c for c in caps]
        u = torch.sigmoid(torch.randn(len(idx), device=dev))  # logit-normal, then SANA's shift
        sig = SHIFT * u / (1 + (SHIFT - 1) * u)
        loss = loss_of(pipe, x, caps, sig, None, dev).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        st["step"] += 1
        st["train_s"] += time.time() - t0
        run.append(loss.item())
        if time.time() - t_log > 120:
            print(f"step {st['step']} {st['train_s'] / 3600:.2f} h loss {np.mean(run):.4f} "
                  f"{st['step'] / max(st['train_s'], 1):.2f} it/s {util.vram_mb()} MB free", flush=True)
            run, t_log = [], time.time()
        if st["train_s"] - since >= EVAL_S:
            since = st["train_s"]
            checkpoint(pipe, opt, st, rs, ev, dev, out)


if __name__ == "__main__":
    main(sys.argv[1])
