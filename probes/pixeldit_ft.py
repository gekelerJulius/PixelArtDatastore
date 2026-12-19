"""PixelDiT-T2I (1.3B, pixel space), all weights fine-tuned on the corpus (TODO 184; 2026-11-01).

Zero-shot at its 1024 training area PixelDiT + the deploy finish ties Iris h18 on scene128 R@1 (-0.008
[-0.078, +0.062]) at KID 0.064, and loses on the critics (pixel +0.224, siglip +0.352) the way untuned SANA did;
drawn at 384-512 half of it was glitch blocks (R@1 0.24). So a canvas is sized by *area*, not long side: the
integer NEAREST factor whose canvas is closest to AREA on a log scale (pixeldit_draw.size), edge-padded to the
16 px patch grid. Nothing is ever shrunk; a draw is BOX-reduced by exactly k. MIX of the steps train at 512^2 area
instead, so the model relearns the 4x cheaper canvas its released weights drifted away from.

Gemma (5 GB) and the full fine-tune (8.3 GiB at batch 2, probes/pixeldit_fullft_mem.py) do not share the card, so the text
features of a fixed train subset and the eval rows are encoded once into TEXT (bf16 as int16, 1.4 MB a caption)
and Gemma is dropped before the first step.

All weights rather than an adapter: the full step is 0.31 s at 512 and an adapter still pays the whole backward
through the frozen base, so it saves little time for a capacity cap (owner, 2026-11-01).

    ./gpu-job.sh pd-ft .venv/bin/python -m probes.pixeldit_ft OUT_DIR   # resumes from OUT_DIR/last.pt
"""
import json
import math
import os
import sys
import time

import numpy as np

os.environ.setdefault("DATA", "corpus")
LR = float(os.environ.get("PD_LR", "1e-5"))
# pictures per step, all on one canvas. Not accumulation: that keeps the whole 2.6 GB of bf16 grads resident through
# every later backward and ran out of the card at 10.2 GiB, while under per-block checkpointing a picture's activations
# are cheap - batch 2 at 1024^2 peaks at 8.28 GiB (probes/pixeldit_fullft_mem.py). Batch 3 measured 9.44 there and
# still ran out on the 1.1 Mpx canvases beside the desktop's 0.6 GB, with 0.9 GiB lost to shape fragmentation
B = int(os.environ.get("PD_B", "2"))
MIX = float(os.environ.get("PD_MIX", "0.25"))  # share of pictures drawn at 512^2 area
N_TEXT = int(os.environ.get("PD_NTEXT", "6000"))  # ponytail: a fixed cached subset, extend it when a run nears an epoch of it
N_EV = 64
TEXT = os.environ.get("PD_TEXT", "scratchpad/pixeldit_text")
EVAL_S = float(os.environ.get("EVAL_S", "1800"))  # the 30-minute checkpoint clock, train time
EVAL_SIG = (0.3, 0.6, 0.9)
DROP = 0.1  # the empty caption, for CFG
SHIFT = 4.0  # the stage-3 config's flow_shift, applied to a logit-normal draw as its train.py does
CLIP = 0.1  # the stage-3 config's gradient_clip


def weights(model):
    """State dict with checkpointed()'s `.blk` level taken out, so pixeldit_draw loads it into an unwrapped model."""
    return {k.replace(".blk.", "."): v.detach().cpu() for k, v in model.state_dict().items()}


def enlarge(a, k, H, W):
    """Native uint8 rgb -> (3, H, W) float in [-1, 1]: integer NEAREST up, edge-padded centred to the grid - the
    crop pixeldit_draw takes back out of a draw."""
    a = np.repeat(np.repeat(a, k, 0), k, 1)
    ph, pw = H - a.shape[0], W - a.shape[1]
    a = np.pad(a, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)), mode="edge")
    return np.ascontiguousarray(a.transpose(2, 0, 1), np.float32) / 127.5 - 1


def text_cache(rs, idx, dev):
    """-> (int16 memmap (n, L, 2304), mask (n, L), null emb, null mask) for rows idx, in that order; built once."""
    import torch

    from probes import pixeldit_draw as pd
    os.makedirs(TEXT, exist_ok=True)
    meta = f"{TEXT}/meta.json"
    if os.path.exists(meta) and json.load(open(meta))["idx"] == [int(i) for i in idx]:
        z = np.load(f"{TEXT}/mask_null.npz")
        L = z["mask"].shape[1]
        return np.memmap(f"{TEXT}/emb.i16", np.int16, "r", shape=(len(idx), L, 2304)), z["mask"], \
            torch.from_numpy(z["null"]).view(torch.bfloat16), z["null_mask"]
    config, tok, te, _ = pd.load(dev)
    L = config.text_encoder.model_max_length
    emb = np.memmap(f"{TEXT}/emb.i16", np.int16, "w+", shape=(len(idx), L, 2304))
    mask = np.zeros((len(idx), L), np.int64)
    t0 = time.time()
    for j0 in range(0, len(idx), 64):
        out, null = pd.encode(config, tok, te, [rs[i][2] for i in idx[j0:j0 + 64]], dev)
        for j, (e, m) in enumerate(out, j0):
            emb[j] = e[0, 0].to(torch.bfloat16).view(torch.int16).cpu().numpy()
            mask[j] = m[0].cpu().numpy()
        print(f"text {j0 + len(out)}/{len(idx)} {(time.time() - t0) / (j0 + len(out)):.3f} s each", flush=True)
    emb.flush()
    nt = tok(pd.NEG, max_length=L, padding="max_length", truncation=True, return_tensors="pt")
    np.savez(f"{TEXT}/mask_null.npz", mask=mask, null=null[0, 0].to(torch.bfloat16).view(torch.int16).cpu().numpy(),
             null_mask=nt.attention_mask[0].numpy())
    json.dump({"idx": [int(i) for i in idx]}, open(meta, "w"))
    del te
    torch.cuda.empty_cache()
    return text_cache(rs, idx, dev)


def main(out):
    import torch

    from pad import util
    from probes import pixeldit_draw as pd
    from probes import student as s
    from probes.pixeldit_fullft_mem import checkpointed
    torch.set_float32_matmul_precision("high")
    dev = util.device(fallback=False)
    os.makedirs(out, exist_ok=True)
    rs = s.rows()
    near = s.near_hold([r[0] for r in rs[:s.N_EVAL]])
    train = [i for i in range(s.N_EVAL, len(rs)) if rs[i][0] not in near]
    rng0 = np.random.default_rng(0)
    idx = list(range(N_EV)) + sorted(rng0.choice(train, size=min(N_TEXT, len(train)), replace=False).tolist())
    emb, mask, null, _ = text_cache(rs, idx, dev)
    print(f"pixeldit ft: {len(idx) - N_EV} cached train rows of {len(train)}, {N_EV} held out, lr {LR}", flush=True)
    config, _, _, model = pd.load(dev, text=False)
    checkpointed(model.core.patch_blocks)
    checkpointed(model.core.pixel_blocks)
    model.train()
    params = list(model.parameters())
    caches = [m for m in model.modules() if hasattr(m, "_pos_cache")]
    from torchao.optim import AdamW8bit
    # bf16 weights, no fp32 master: at lr 1e-5 a plain bf16 update is under the weight's ulp and rounds to nothing
    opt = AdamW8bit(params, lr=LR, weight_decay=0.0, bf16_stochastic_round=True)
    print(f"{sum(p.numel() for p in params) / 1e6:.1f}M trainable", flush=True)
    st = {"step": 0, "train_s": 0.0, "best": math.inf, "evals": {}}
    if os.path.exists(f"{out}/last.pt"):
        ck = torch.load(f"{out}/last.pt", map_location="cpu", weights_only=False)
        with torch.no_grad():
            for n, v in model.state_dict().items():
                v.copy_(ck["model"][n.replace(".blk.", ".")])
        opt.load_state_dict(ck["opt"])
        st = ck["state"]
        print(f"resumed at step {st['step']}, {st['train_s'] / 3600:.2f} h", flush=True)

    def canvas(j, area):
        return pd.size(*rs[idx[j]][1].shape[:2], area=area)

    def item(j, area):
        return torch.from_numpy(enlarge(rs[idx[j]][1], *canvas(j, area)))[None].to(dev)

    def text(js):
        """Cached features for rows js (None = the empty caption) -> (len(js), 1, L, 2304) on the card."""
        return torch.stack([null if j is None else torch.from_numpy(np.asarray(emb[j])).view(torch.bfloat16)
                            for j in js]).to(dev)[:, None]

    # 88% of the cached rows share a canvas with 3+ others at either area, so a batch is a row and its canvas-mates
    buckets = {}
    for area in (pd.AREA_HI, pd.AREA_LO):
        for j in range(N_EV, len(idx)):
            buckets.setdefault((area, canvas(j, area)[1:]), []).append(j)

    def loss_of(x, js, sig, noise):
        y = text(js)
        s4 = sig.view(-1, 1, 1, 1)
        z = (1 - s4) * x + s4 * noise
        with torch.autocast("cuda", torch.bfloat16):
            v = model(z.to(torch.bfloat16), sig * 1000, y)["x"]
        return ((v.float() - (noise - x)) ** 2).mean()

    def evaluate():
        g = torch.Generator(dev).manual_seed(0)
        res = {sg: [] for sg in EVAL_SIG}
        model.eval()
        with torch.no_grad():
            for j in range(N_EV):
                x = item(j, pd.AREA_HI)
                n = torch.randn(x.shape, generator=g, device=dev)
                for sg in EVAL_SIG:
                    res[sg].append(float(loss_of(x, [j], torch.full((1,), sg, device=dev), n)))
        model.train()
        return {sg: float(np.mean(v)) for sg, v in res.items()}

    def save(e):
        st["evals"][st["step"]] = e
        mean = float(np.mean(list(e.values())))
        print(f"eval step {st['step']} {st['train_s'] / 3600:.2f} h: "
              + " ".join(f"s{k} {v:.4f}" for k, v in e.items()) + f" mean {mean:.4f}", flush=True)
        better = mean < st["best"]
        st["best"] = min(mean, st["best"])
        w = weights(model)
        torch.save({"model": w, "opt": opt.state_dict(), "state": st}, f"{out}/last.pt.tmp")
        os.replace(f"{out}/last.pt.tmp", f"{out}/last.pt")
        if better:
            torch.save({"model": w, "state": st}, f"{out}/best.pt")

    if st["step"] == 0:  # the untuned model's held-out loss, the line the fine-tune has to go under
        e = evaluate()
        st["evals"][0] = e
        print("eval step 0: " + " ".join(f"s{k} {v:.4f}" for k, v in e.items()), flush=True)
    rng = np.random.default_rng(st["step"] + 1)
    since, run, t_log = st["train_s"], [], time.time()
    while True:
        t0 = time.time()
        j = int(rng.integers(N_EV, len(idx)))  # a uniform row, so a bucket is drawn in proportion to its size
        area = pd.AREA_LO if rng.random() < MIX else pd.AREA_HI
        pool = [i for i in buckets[(area, canvas(j, area)[1:])] if i != j]
        js = [j] + [int(i) for i in rng.choice(pool, size=min(B - 1, len(pool)), replace=False)] if pool else [j]
        xs = []
        for i in js:
            x = item(i, area)
            if rng.random() < 0.5 and not s.LR_WORDS.search(rs[idx[i]][2]):  # mirror, unless the caption says a side
                x = x.flip(-1)
            xs.append(x)
        x = torch.cat(xs)
        u = torch.sigmoid(torch.randn(len(js), device=dev))
        sig = SHIFT * u / (1 + (SHIFT - 1) * u)
        loss = loss_of(x, [None if rng.random() < DROP else i for i in js], sig, torch.randn_like(x))
        loss.backward()
        run.append(loss.item())
        torch.nn.utils.clip_grad_norm_(params, CLIP)
        opt.step()
        opt.zero_grad(set_to_none=True)
        # PixelDiT keeps a full-resolution sin-cos map per canvas shape on the card and never evicts it: over the ~1,000
        # canvases here that filled it (10.1 GiB at step 184 against 8.5 for any one shape); a map is ms to rebuild
        for m in caches:
            m._pos_cache.clear()
        st["step"] += 1
        st["train_s"] += time.time() - t0
        if time.time() - t_log > 120:
            print(f"step {st['step']} {st['train_s'] / 3600:.2f} h loss {np.mean(run):.4f} "
                  f"{st['train_s'] / st['step']:.2f} s/step peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
            run, t_log = [], time.time()
        if st["train_s"] - since >= EVAL_S:
            since = st["train_s"]
            save(evaluate())


if __name__ == "__main__":
    main(sys.argv[1])
