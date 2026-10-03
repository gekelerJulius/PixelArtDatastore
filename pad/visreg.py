"""Entry 78's model side: a ViT-S/8 over RGBA, trained with VISReg plus a map
into SigLIP2's stored vectors. The cache and the views are `viscache.py`.

VISReg is reimplemented from Algorithm 1 of arXiv 2606.02572: its code is
CC BY-NC 4.0 and was pulled, so nothing here is copied from it.
"""
import math
import os
import subprocess
import sys
import time

import numpy as np

from . import util, viscache

DIM = 1920          # last 4 CLS + patch mean, 5 x 384: the stored vector
TARGET = 1152       # SigLIP2 so400m, emb_image
PROJ = 256
SLICES = 4096
N_GLOBAL = 2


def _torch():
    import torch
    return torch


def net(ckpt=12):
    """The backbone plus its two heads, as one Module."""
    import timm
    torch = _torch()
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            # dynamic_img_size: the same pos_embed serves 128px globals and 64px
            # locals, resampled as DINO does.
            self.vit = timm.models.vision_transformer.VisionTransformer(
                img_size=viscache.G, patch_size=8, in_chans=4, embed_dim=384, depth=12,
                num_heads=6, num_classes=0, dynamic_img_size=True)
            # the paper's projector: 3 layers, BN + GELU, on the last two CLS
            # (appendix A.1) - not the last one alone, which the TODO had as "as
            # the paper does".
            self.proj = nn.Sequential(
                nn.Linear(768, 2048), nn.BatchNorm1d(2048), nn.GELU(),
                nn.Linear(2048, 2048), nn.BatchNorm1d(2048), nn.GELU(),
                nn.Linear(2048, PROJ))
            self.map = nn.Linear(DIM, TARGET)
            self.ckpt = ckpt     # blocks recomputed in backward, from the first

        def forward(self, x, keep=1.0):
            """uint8 (N, H, W, 4) -> (stored vector (N, DIM), projection (N, PROJ))."""
            from torch.utils.checkpoint import checkpoint
            m = self.vit
            x = x.permute(0, 3, 1, 2).float().div_(127.5).sub_(1)
            t = m._pos_embed(m.patch_embed(x))
            if keep < 1:        # token drop on the locals: a throughput knob as much as an aug
                n = t.shape[1] - 1
                k = torch.rand(t.shape[0], n, device=t.device).argsort(1)[:, :int(n * keep)]
                t = torch.cat([t[:, :1], t[:, 1:].gather(1, k[..., None].expand(-1, -1, t.shape[2]))], 1)
            t = m.norm_pre(t)
            cls = []
            for i, b in enumerate(m.blocks):
                t = checkpoint(b, t, use_reentrant=False) if i < self.ckpt and self.training else b(t)
                if i >= len(m.blocks) - 4:
                    cls.append(m.norm(t[:, 0]))
            vec = torch.cat(cls + [m.norm(t[:, 1:]).mean(1)], 1)
            return vec, self.proj(torch.cat(cls[-2:], 1))

    return Net()


def visreg(z, lam, slices=SLICES, n_global=N_GLOBAL):
    """(loss, parts) for projections z (V, B, D), the first `n_global` views global.

    Shape quantiles are per view - each view's batch is sorted on its own - so B,
    the per-view batch, is what the bs16 failures in the paper's issue #6 were
    about. Keep it >= 256.
    """
    torch = _torch()
    z = z.float()
    _, b, d = z.shape
    pred = (z - z[:n_global].mean(0)).square().mean()
    mu = z.mean(1, keepdim=True)
    c = z - mu
    std = c.square().mean(1).add(1e-6).sqrt()
    scale = (1 - std).square().mean()
    center = mu.square().mean()
    w = torch.randn(d, slices, device=z.device)
    w = w / w.norm(dim=0)
    p = torch.sort((c / std.detach()[:, None]) @ w, dim=1).values
    q = torch.distributions.Normal(0.0, 1.0).icdf(
        torch.arange(1, b + 1, device=z.device) / (b + 1))
    shape = (p - q[None, :, None]).square().mean()
    loss = (1 - lam) * pred + lam * (scale + shape + center)
    return loss, {"pred": pred, "scale": scale, "shape": shape, "center": center}


def _loader(ds, batch, workers, train, pin=True):
    torch = _torch()
    # `pin` off on the CPU: pinning takes a CUDA context, and on a card the
    # pipeline has filled that is an OOM for a pass that never touches it
    return torch.utils.data.DataLoader(
        ds, batch_size=batch, shuffle=train, drop_last=train, num_workers=workers,
        pin_memory=pin, persistent_workers=train, prefetch_factor=4)


def _smi():
    r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,memory.used",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return r.stdout.strip().replace(", ", "/")


def _cos(a, b, c):
    """a -> b by cosine over progress c in [0, 1]."""
    return b + (a - b) * 0.5 * (1 + math.cos(math.pi * min(max(c, 0.0), 1.0)))


def _lr(c, warm):
    """Linear warmup, then cosine to 1/1000 (the paper's schedule), over progress c."""
    return c / warm if c < warm else _cos(1.0, 1e-3, (c - warm) / (1 - warm))


def train(db, name, steps, batch=256, lr=1e-3, lam=0.6, wd=0.05, warm=0.02,
          map_w=1.0, map_floor=0.1, keep=0.75, workers=12, every_h=4.0, ckpt=12,
          compile=True, limit_s=None, log_every=50):
    """Train or resume run `name`. `limit_s` stops early, for the calibration.

    Checkpoints `last.pt` every 20 minutes, so an interruption costs at most that,
    and keeps a numbered one every `every_h` hours for the yardsticks' curve,
    each scored on the spot by `score` while training waits.
    """
    torch = _torch()
    cache = viscache.Cache()
    held = viscache.held_out(db, cache)
    tgt, has = viscache.targets(db, cache)
    rows = np.flatnonzero((cache.hw[:, 0] > 0) & ~held)
    print(f"visreg {name}: {len(rows):,} train rows, {held.sum():,} held out,"
          f" {has[rows].mean():.3f} with a SigLIP2 target", flush=True)
    out = viscache.ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=True)

    dev = os.environ.get("PAD_DEVICE") or "cuda"      # cpu: the smoke test, not a run
    torch.backends.cuda.matmul.allow_tf32 = True
    model = net(ckpt).to(dev)
    decay = [p for n, p in model.named_parameters() if p.ndim > 1 and "pos_embed" not in n]
    rest = [p for n, p in model.named_parameters() if not (p.ndim > 1 and "pos_embed" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": wd},
                             {"params": rest, "weight_decay": 0.0}], lr=lr, fused=dev == "cuda")
    step = 0
    if (out / "last.pt").exists():
        s = torch.load(out / "last.pt", map_location=dev)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        step = s["step"]
        print(f"  resumed at step {step:,}", flush=True)
    # two static graphs, globals and locals: dynamic shapes made the token-drop
    # count a symbolic float the checkpoint could not lift (AssertionError in
    # _lift_symbols_in_symint, torch 2026-09-25)
    fwd = torch.compile(model, dynamic=False) if compile else model
    model.train()

    def save(path):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                    "args": dict(steps=steps, batch=batch, lr=lr, lam=lam, map_w=map_w)}, str(path) + ".tmp")
        os.replace(str(path) + ".tmp", path)

    ds = viscache.Views(cache, rows)
    t0 = t_log = t_last = time.time()
    t_keep = t0
    seen = 0
    while step < steps:
        for g, l, r in _loader(ds, batch, workers, True):
            c = step / steps
            for pg in opt.param_groups:
                pg["lr"] = lr * _lr((step + 1) / steps, warm)
            w_map = map_w * _cos(1.0, map_floor, c)
            b = g.shape[0]
            g = g.to(dev, non_blocking=True).flatten(0, 1)
            l = l.to(dev, non_blocking=True).flatten(0, 1)
            ri = r.numpy()
            t_b = torch.from_numpy(np.asarray(tgt[ri], np.float32)).to(dev, non_blocking=True)
            h_b = torch.from_numpy(has[ri]).to(dev, non_blocking=True)
            with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
                vg, zg = fwd(g)
                _, zl = fwd(l, keep)
                z = torch.cat([zg.view(b, N_GLOBAL, -1).transpose(0, 1),
                               zl.view(b, viscache.LOCALS, -1).transpose(0, 1)])
                loss, parts = visreg(z, lam)
                cos = torch.nn.functional.cosine_similarity(
                    model.map(vg.view(b, N_GLOBAL, -1)[:, 0]).float(), t_b, dim=1)
                mapl = ((1 - cos) * h_b).sum() / h_b.sum().clamp(min=1)
                total = loss + w_map * mapl
            opt.zero_grad(set_to_none=True)
            total.backward()
            opt.step()
            step += 1
            seen += b
            now = time.time()
            if step % log_every == 0:
                with torch.no_grad():
                    sd = zg.float().std(0).mean().item()
                rate = seen / (now - t_log)
                print(f"  {step:,}/{steps:,} loss {loss.item():.4f} "
                      + " ".join(f"{k} {v.item():.4f}" for k, v in parts.items())
                      + f" map {mapl.item():.4f} (w {w_map:.2f}) z-std {sd:.3f}"
                      f" lr {opt.param_groups[0]['lr']:.2e} | {rate:.0f} img/s,"
                      f" {torch.cuda.max_memory_allocated() / 2**30 if dev == 'cuda' else 0:.1f} GiB,"
                      f" card {_smi()} (util%/W/MiB)", flush=True)
                t_log, seen = now, 0
            if now - t_last > 1200:
                save(out / "last.pt")
                t_last = now
            if now - t_keep > every_h * 3600:
                save(out / f"step-{step:07d}.pt")
                if dev == "cuda":
                    score(out / f"step-{step:07d}.pt")
                t_keep = t_log = t_last = time.time()
                seen = 0
            if step >= steps or (limit_s and now - t0 > limit_s):
                break
        if limit_s and time.time() - t0 > limit_s:
            break
    save(out / "last.pt")
    if step >= steps:
        save(out / f"step-{step:07d}.pt")
        if dev == "cuda":
            score(out / f"step-{step:07d}.pt")
    return out


def score(path):
    """probes/visreg_eval.py on `path`, blocking, so the run pauses rather than
    sharing the card. A separate process: whatever it throws, the run goes on -
    a lost curve point is cheaper than a lost day of card."""
    _torch().cuda.empty_cache()     # the eval's model + batches fit in what training leaves
    t = time.time()
    print(f"== score {path.name}", flush=True)
    r = subprocess.run([sys.executable, "-u", "probes/visreg_eval.py", str(path)],
                       cwd=os.path.dirname(os.path.dirname(__file__)),
                       env={**os.environ, "PAD_DEVICE": "cuda"})
    print(f"== score {path.name} {'ok' if r.returncode == 0 else f'FAILED rc {r.returncode}'}"
          f" in {time.time() - t:.0f}s", flush=True)


def load(path, dev=None):
    torch = _torch()
    dev = dev or util.device()
    model = net(ckpt=0)
    model.load_state_dict(torch.load(path, map_location="cpu")["model"])
    return model.to(dev).eval(), dev


def vectors(model, dev, cache, rows, batch=512, workers=8):
    """The stored vector (fp16, DIM) of G1 for each cache row in `rows`, in order."""
    torch = _torch()
    out = np.empty((len(rows), DIM), np.float16)
    k = 0
    with torch.no_grad(), torch.autocast(dev.split(":")[0], torch.bfloat16, enabled=dev != "cpu"):
        for x, _ in _loader(viscache.Views(cache, rows, train=False), batch, workers, False,
                            dev != "cpu"):
            v = model(x.to(dev, non_blocking=True))[0].float()
            out[k:k + len(v)] = v.cpu().numpy()
            k += len(v)
    return out


def embed(path, out_name, every=1):
    """Every `every`-th readable cache row's vector into STORE/out_name as the
    (ids, D) npz `probes/multitask.py --extra` reads."""
    cache = viscache.Cache()
    rows = np.flatnonzero(cache.hw[:, 0] > 0)[::every]
    model, dev = load(path)
    t = time.time()
    D = vectors(model, dev, cache, rows)
    print(f"  {len(rows):,} in {time.time() - t:.0f}s = {len(rows) / (time.time() - t):.0f} img/s,"
          f" card {_smi()}", flush=True)
    np.savez(viscache.STORE / out_name, ids=cache.ids[rows], D=D)
