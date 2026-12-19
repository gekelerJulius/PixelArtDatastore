"""Gate 3 of docs/generation/first-approach.md: does a categorical head read
exact colours off Iris-3B's frozen body better than Iris's own MSE head does?

Rows are gated, live and lossless, with `pref_pred` >= 3.5 and both sides
>= 128 native. Each contributes a centred 128² native crop, composited onto
a key colour (probes/klein_vae_roundtrip.composite) and shown at k = 4 (512²),
the training size § 14jr chose. The body is frozen with the empty prompt, so
its forward runs under no_grad. Only the head trains:

* per art pixel, the token of its 16 px patch through a shared Linear to
  256-d, plus the k x k block mean of x_t over that pixel, then a GELU and
  256 -> 3 x 256 logits, trained by CE on the native colour. The block
  mean is what the stock pixel head reads too; without it the comparison
  would be the token against the token plus the pixels;
* training t is uniform on (0, 1). This file reads accuracy per t, which is
  where a later shift should put its mass, so it does not sweep a shift.

Evaluated on held-out crops at fixed t with fixed noise, both heads from the
same forward:
* `exact`: share of native pixels whose 8-bit colour is exactly right, from
  the CE head's argmax, and from the stock x0 = x_t - t v block-medianed and
  rounded;
* `structure`: the same after snapping to the crop's true palette (the oracle
  reading of § 14jn/14jq, generous to the stock head);
* `colours`: distinct colours in the output against the truth's.

The head checkpoints on a 30-minute train-time clock (`last.pt`, plus
`best.pt` when the held-out exact at t = 0.1 improves). A rerun resumes from
`last.pt`, and the crops are cached.

    systemctl --user stop pad-pipeline.scope
    ./gpu-job.sh iris-head env PYTHONPATH=$PWD .venv/bin/python probes/iris_head.py
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pad import db, pg, util
from probes.iris_roundtrip import config, load
from probes.klein_vae_roundtrip import composite

OUT = os.environ.get("IRIS_HEAD_OUT", "scratchpad/iris_head")
# display scale, crop side, art pixels per patch side (Iris patches are 16 display px). IRIS_K
# is for scenes: at 4 a 1,792-token cap holds 169 px a side, at 2 338 and at 1 677 (5s p50 400)
K = int(os.environ.get("IRIS_K", "4"))
NATIVE, A = 128, 16 // K
N_EVAL, TRAIN_S, EVAL_S = 256, float(os.environ.get("TRAIN_S", "5400")), 1800
EVAL_T = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
BATCH, LR = 8, 1e-3


def rows():
    conn = db.connect()
    got = conn.execute(f"""{pg.random_ids(700_000)}
        SELECT i.id, i.clean_path FROM p JOIN images i USING (id)
        JOIN image_facts f ON f.image_id = i.id AND f.attr = 'pref_pred' AND f.conf >= 3.5
        WHERE i.state = 'live' AND {pg.gate_sql()} AND i.was_lossy = false
          AND i.clean_path IS NOT NULL AND least(i.native_w, i.native_h) >= {NATIVE}
        ORDER BY {pg.draw('i.id')}""").fetchall()
    conn.close()
    return [tuple(r) for r in got]  # db's Row does not pickle into the pool


def crop(job):
    try:
        rgb, _ = composite(job[1])
    except Exception:  # noqa: BLE001  (an unreadable file is a dropped row; the count says how many)
        return None
    if min(rgb.shape[:2]) < NATIVE:  # native_w/h can predate a re-clean
        return None
    y, x = (rgb.shape[0] - NATIVE) // 2, (rgb.shape[1] - NATIVE) // 2
    return rgb[y:y + NATIVE, x:x + NATIVE]


def crops():
    path = f"{OUT}/crops.npy"
    if os.path.exists(path):
        return np.load(path)
    os.makedirs(OUT, exist_ok=True)
    rs = rows()
    t0 = time.time()
    with ProcessPoolExecutor(12) as ex:
        got = [c for c in ex.map(crop, rs, chunksize=32) if c is not None]
    a = np.stack(got)
    print(f"{len(a)} crops of {len(rs)} rows in {time.time() - t0:.0f}s", flush=True)
    np.save(path, a)
    return a


def make_head(dim):
    import torch
    from torch import nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Linear(dim, A * A * 256)
            self.pix = nn.Linear(3, 256)
            self.out = nn.Sequential(nn.GELU(), nn.Linear(256, 3 * 256))

        def forward(self, tokens, xt):
            b, ell, _ = tokens.shape
            g = int(ell ** 0.5)
            h = self.tok(tokens).view(b, g, g, A, A, 256).permute(0, 1, 3, 2, 4, 5)
            h = h.reshape(b, g * A, g * A, 256)
            m = torch.nn.functional.avg_pool2d(xt, K).permute(0, 2, 3, 1)  # [b, n, n, 3]
            return self.out(h + self.pix(m)).view(b, g * A, g * A, 3, 256)

    return Head()


def score(truth, ce, stock):
    """truth, ce, stock: (n, n, 3) uint8. -> exact, structure, colours, for both."""
    from scipy.spatial import cKDTree
    pal = np.unique(truth.reshape(-1, 3), axis=0)
    tree = cKDTree(pal.astype(float))
    out = {"truth_colours": len(pal)}
    for name, a in (("ce", ce), ("stock", stock)):
        out[f"{name}_exact"] = float((a == truth).all(-1).mean())
        snap = pal[tree.query(a.reshape(-1, 3).astype(float))[1]].reshape(truth.shape)
        out[f"{name}_structure"] = float((snap == truth).all(-1).mean())
        out[f"{name}_colours"] = len(np.unique(a.reshape(-1, 3), axis=0))
    return out


def main():
    import iris3b.text  # noqa: F401  (registers the encoder)
    import torch
    import torch.nn.functional as F
    from iris3b.registry import TEXT_ENCODERS

    data = crops()
    ev, tr = data[:N_EVAL], data[N_EVAL:]
    print(f"{len(tr)} train / {len(ev)} eval crops", flush=True)
    cfg = config()
    null_path = f"{OUT}/null.pt"
    if not os.path.exists(null_path):
        enc = TEXT_ENCODERS.build(cfg.text_encoder.name, cfg.text_encoder, device="cuda")
        null = enc.null("")
        torch.save({"y": null.embeddings.cpu(), "mask": null.mask.cpu()}, null_path)
        del enc
        torch.cuda.empty_cache()
    null = torch.load(null_path)
    model = load(cfg).requires_grad_(False)
    depth = cfg.model.depth
    head = make_head(cfg.model.hidden_size).cuda()
    opt = torch.optim.AdamW(head.parameters(), LR)
    state = {"step": 0, "train_s": 0.0, "best": -1.0}
    if os.path.exists(f"{OUT}/last.pt"):
        ck = torch.load(f"{OUT}/last.pt")
        head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        print(f"resumed at step {state['step']}, {state['train_s']:.0f}s", flush=True)

    def body(x, t):
        b = x.shape[0]
        y = null["y"].cuda().to(torch.bfloat16).expand(b, *null["y"].shape[1:])
        m = null["mask"].cuda().expand(b, -1)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            o = model(x.to(torch.bfloat16), t * 1000, y, capture=(depth,), y_mask=m)
        return o.features[depth].float(), o.x.float()

    def up(u8):  # (b, n, n, 3) uint8 on cuda -> display x in [-1, 1]
        return (u8.permute(0, 3, 1, 2).float() / 127.5 - 1).repeat_interleave(K, 2).repeat_interleave(K, 3)

    def evaluate():
        head.eval()
        res = {t: [] for t in EVAL_T}
        g = torch.Generator("cuda")
        for i in range(0, len(ev), BATCH):
            u8 = torch.from_numpy(ev[i:i + BATCH]).cuda()
            x = up(u8)
            for t in EVAL_T:
                g.manual_seed(i)
                xt = (1 - t) * x + t * torch.randn(x.shape, generator=g, device="cuda")
                tok, v = body(xt, torch.full((len(u8),), t, device="cuda"))
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    ce = head(tok, xt).float().argmax(-1).byte()
                x0 = ((xt - t * v).clamp(-1, 1) + 1) * 127.5
                n = NATIVE
                stock = x0.view(len(u8), 3, n, K, n, K).median(5).values.median(3).values
                stock = stock.round().byte().permute(0, 2, 3, 1)
                for j in range(len(u8)):
                    res[t].append(score(ev[i + j], ce[j].cpu().numpy(), stock[j].cpu().numpy()))
        head.train()
        return res

    def report(res):
        print(f"\nstep {state['step']}, {state['train_s']:.0f}s of head training, {len(ev)} held-out crops")
        print(f"{'t':>5} {'ce exact':>9} {'stock':>7} {'diff [95% CI]':>24} {'ce struct':>10} {'stock':>7}"
              f" {'diff [95% CI]':>24} {'colours ce/stock/truth (median)':>32}")
        for t, rs in res.items():
            def col(key, rs=rs):
                return np.array([r[key] for r in rs])
            row = f"{t:5.2f}"
            for m in ("exact", "structure"):
                a, b = col(f"ce_{m}"), col(f"stock_{m}")
                lo, hi = util.boot(lambda u, w: float(np.mean(u - w)), a, b)
                row += f" {a.mean():9.3f} {b.mean():7.3f} {np.mean(a - b):+.3f} [{lo:+.3f}, {hi:+.3f}]"
            row += (f"   {np.median(col('ce_colours')):.0f} / {np.median(col('stock_colours')):.0f}"
                    f" / {np.median(col('truth_colours')):.0f}")
            print(row, flush=True)
        return float(np.mean([r["ce_exact"] for r in res[0.1]]))

    def save(name):
        torch.save({"head": head.state_dict(), "opt": opt.state_dict(), "state": state}, f"{OUT}/{name}")

    if "--eval-only" in sys.argv:
        report(evaluate())
        return
    rng = np.random.default_rng(state["step"])
    last_ck, t_log = state["train_s"], time.time()
    while state["train_s"] < TRAIN_S:
        t0 = time.time()
        u8 = torch.from_numpy(tr[rng.integers(0, len(tr), BATCH)]).cuda()
        # augment inside the medium: flips and right-angle turns only
        u8 = torch.rot90(u8, int(rng.integers(4)), (1, 2))
        if rng.random() < 0.5:
            u8 = u8.flip(2)
        x = up(u8)
        t = torch.rand(BATCH, device="cuda")
        xt = (1 - t.view(-1, 1, 1, 1)) * x + t.view(-1, 1, 1, 1) * torch.randn_like(x)
        tok, _ = body(xt, t)
        with torch.autocast("cuda", torch.bfloat16):
            logits = head(tok, xt)
        # CE in fp32: a bf16 logsumexp over 256 classes is where the error lands
        loss = F.cross_entropy(logits.float().reshape(-1, 256), u8.long().reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        state["step"] += 1
        state["train_s"] += time.time() - t0
        if time.time() - t_log > 60:
            print(f"step {state['step']} {state['train_s']:.0f}s loss {loss.item():.3f}"
                  f" smi {util.smi()}", flush=True)
            t_log = time.time()
        if state["train_s"] - last_ck >= EVAL_S:
            acc = report(evaluate())
            if acc > state["best"]:
                state["best"] = acc
                save("best.pt")
            save("last.pt")
            last_ck = state["train_s"]
    save("last.pt")
    report(evaluate())


if __name__ == "__main__":
    main()
