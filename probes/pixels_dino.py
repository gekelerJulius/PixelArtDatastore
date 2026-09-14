"""Entry 52: a very small DINOv3 on pixels that were never downscaled.

Every head here reads SigLIP2 at 384, so a large image reaches it resized and
edges/dither - the pixel-level tasks - score worst. This embeds the labelled
set entry 51's harness reads with `dinov3-vits16` (21M) on a fixed 384x384 of
the cleaned file:

* a side over 384 is centre-cropped, never downscaled, so pixels stay pixels;
* an image that fits is upscaled nearest-neighbour by the largest integer that
  still fits (`caption.prepare`'s reason: a bicubic upsample turns every hard
  edge into a gradient), then padded with the normalisation mean, which is 0.

The feature is the CLS token beside the mean patch token, 768 wide. A crop can
miss the subject of a sheet or a scene, so the npz records which rows were
cropped and `--report` counts them per task.

    ./gpu-job.sh dino-embed env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.pixels_dino
    ./gpu-job.sh dino-time  env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.pixels_dino --time-epoch 1000
    ./gpu-job.sh dino-lora  env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.pixels_dino --lora
    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu .venv/bin/python -m probes.pixels_dino --score
    ./gpu-job.sh mt-dino    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.multitask --extra dino_s16.npz
"""
import argparse
import os
import time

import numpy as np

from pad import db as dbmod
from pad.clean import DERIVED

REPO = "facebook/dinov3-vits16-pretrain-lvd1689m"
SIDE = 384
OUT = dbmod.STORE / "dino_s16.npz"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def canvas(path, side=SIDE):
    """(side x side x 3 uint8, cropped) or None if it will not decode. The pad
    is the normalisation mean, so it normalises to ~0; uint8 so the LoRA arm's
    cache of every labelled file is 2.2 GB of RAM rather than 8.7."""
    from PIL import Image
    try:
        im = Image.open(path)
        w, h = im.size
        if w > side or h > side:
            l, t = max(0, (w - side) // 2), max(0, (h - side) // 2)
            im = im.crop((l, t, l + min(w, side), t + min(h, side)))
        else:
            k = side // max(w, h)
            im = im.resize((w * k, h * k), Image.NEAREST) if k > 1 else im
        a = np.asarray(im.convert("RGB"))
    except Exception:
        return None
    out = np.empty((side, side, 3), np.uint8)
    out[:] = np.round(MEAN * 255).astype(np.uint8)
    y0, x0 = (side - a.shape[0]) // 2, (side - a.shape[1]) // 2
    out[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = a
    return out, w > side or h > side


def fixed(path, side=SIDE):
    """`canvas`, normalised to float32."""
    got = canvas(path, side)
    return None if got is None else ((got[0] / np.float32(255) - MEAN) / STD, got[1])


def paths(db, ids):
    live = dict(db.execute("SELECT id, clean_path FROM images WHERE clean_path IS NOT NULL"))
    return [live.get(int(i)) or os.path.join(DERIVED, f"{int(i)}.png") for i in ids]


def features(model, px):
    """CLS beside the mean patch token; the register tokens sit between them."""
    h = model(pixel_values=px).last_hidden_state
    skip = 1 + model.config.num_register_tokens
    return np.hstack([h[:, 0].float().cpu().numpy(), h[:, skip:].mean(1).float().cpu().numpy()])


def batches(files, rows, size, workers=8):
    from pad.util import tmap

    def prep(chunk):
        got = [(r, x) for r in chunk if (x := fixed(files[r])) is not None]
        if not got:
            return None
        return ([r for r, _ in got], np.stack([x for _, (x, _) in got]).transpose(0, 3, 1, 2),
                [c for _, (_, c) in got])
    chunks = (rows[k:k + size] for k in range(0, len(rows), size))
    return (b for b in tmap(prep, chunks, workers) if b is not None)


def embed(db, ids, batch=128):
    import torch
    from transformers import AutoModel
    from probes.multitask import device
    dev = device()
    model = AutoModel.from_pretrained(REPO, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    files = paths(db, ids)
    got, D, crop, t0 = [], [], [], time.time()
    with torch.no_grad():
        for rs, x, c in batches(files, np.arange(len(ids)), batch):
            D.append(features(model, torch.as_tensor(x, device=dev, dtype=model.dtype)))
            got += rs
            crop += c
            if len(got) % (batch * 20) < batch:
                print(f"  {len(got):,}/{len(ids):,} {len(got) / (time.time() - t0):.0f} img/s", flush=True)
    print(f"  embedded {len(got):,} of {len(ids):,} ({len(ids) - len(got)} would not decode),"
          f" {len(got) / (time.time() - t0):.0f} img/s", flush=True)
    return ids[got], np.vstack(D).astype(np.float32), np.array(crop)


def time_epoch(db, n, batch=64, r=16):
    """One LoRA epoch on n reject cards: the number the fold budget is priced from."""
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel
    from pad import suspects
    from probes.multitask import device

    dev = device()
    _, y, ids, _ = suspects._training(db)
    k = np.random.default_rng(0).permutation(len(ids))[:n]
    ids, y = np.asarray(ids)[k], torch.tensor(y[k], dtype=torch.float32)
    files = paths(db, ids)
    model = AutoModel.from_pretrained(REPO, dtype=torch.bfloat16).to(dev)
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.1,
                                             target_modules="all-linear"))
    head = torch.nn.Linear(2 * model.config.hidden_size, 1).to(dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad] + list(head.parameters()), 1e-4)
    model.train()
    t0, seen = time.time(), 0
    for rs, x, _ in batches(files, np.random.default_rng(1).permutation(len(ids)), batch):
        with torch.autocast(dev, dtype=torch.bfloat16):
            h = model(pixel_values=torch.as_tensor(x, device=dev)).last_hidden_state
            skip = 1 + model.config.num_register_tokens
            f = torch.cat([h[:, 0], h[:, skip:].mean(1)], 1).float()
        loss = F.binary_cross_entropy_with_logits(head(f)[:, 0], y[rs].to(dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        seen += len(rs)
    torch.cuda.synchronize()
    s = time.time() - t0
    print(f"  one epoch: {seen} cards in {s:.1f}s = {seen / s:.1f} img/s train,"
          f" peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    return seen / s


# ------------------------------------------------------------ the LoRA arm
#
# Nested, because § 14cv's LightGBM trained on vectors from the tower that had
# memorised those very cards: each outer fold's tower embeds its test rows, and
# the training rows' vectors come from five inner towers that never saw them.
# One seed (the owner's call, 2026-09-14): 30 towers at ~11.5 min each against
# ~13h for three. The folds are one partition over every labelled image, shape
# families together and near-copies of the test side out (`multitask.exclude`),
# so a test row is unseen by every task's loss, not only its own.

CACHE = dbmod.STORE / "dino_s16_canvas.u8"
LORA = dbmod.STORE / "dino_lora"


def build_cache(db, ids):
    """Every labelled file decoded once; 30 towers x 4 epochs would otherwise
    decode ~1.8M PNGs and the card would wait on them."""
    from pad.util import tmap
    n = len(ids)
    if CACHE.exists() and CACHE.stat().st_size == n * SIDE * SIDE * 3:
        return np.fromfile(CACHE, np.uint8).reshape(n, SIDE, SIDE, 3)
    arr = np.lib.format.open_memmap(str(CACHE) + ".tmp.npy", "w+", np.uint8, (n, SIDE, SIDE, 3))
    files, t0 = paths(db, ids), time.time()
    for k, got in enumerate(tmap(canvas, files, 8)):
        arr[k] = got[0] if got else np.round(MEAN * 255).astype(np.uint8)
        if k % 5000 == 0:
            print(f"  cache {k:,}/{n:,} ({time.time() - t0:.0f}s)", flush=True)
    arr.flush()
    np.asarray(arr).tofile(CACHE)
    os.remove(str(CACHE) + ".tmp.npy")
    return np.fromfile(CACHE, np.uint8).reshape(n, SIDE, SIDE, 3)


def targets(d):
    """Per task, a label for every row of d["ids"]: NaN / -1 where it has none."""
    from probes import multitask as mt
    n, out = len(d["ids"]), {}
    for t in mt.TASKS:
        r, y = d["rows"][t], d["y"][t]
        if t in mt.BINARY:
            a = np.full(n, np.nan, np.float32)
            a[r] = y
            out[t] = (a, None, None)
        else:
            cls = np.array(sorted(set(y)))
            a = np.full(n, -1, np.int64)
            a[r] = np.searchsorted(cls, y)
            cnt = np.bincount(a[r], minlength=len(cls))
            out[t] = (a, cls, (len(y) / (len(cls) * cnt)).astype(np.float32))
    return out


def tower(d, pix, tg, train, embed_rows, epochs=4, batch=64, r=16, lr=1e-4, seed=0):
    """Fine-tune on `train`, pick the epoch on a 10% slice of it, and return
    (768-d features, {task: head output}) for `embed_rows`."""
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel
    from probes import multitask as mt

    dev = "cuda"
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    train = rng.permutation(train)
    val, fit = train[:len(train) // 10], train[len(train) // 10:]
    model = get_peft_model(AutoModel.from_pretrained(REPO, dtype=torch.bfloat16).to(dev),
                           LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.1, target_modules="all-linear"))
    skip = 1 + model.config.num_register_tokens
    heads = torch.nn.ModuleDict({t: torch.nn.Linear(768, 1 if c is None else len(c))
                                 for t, (_, c, _) in tg.items()}).to(dev)
    Y = {t: torch.as_tensor(a, device=dev) for t, (a, _, _) in tg.items()}
    CW = {t: None if w is None else torch.as_tensor(w, device=dev) for t, (_, _, w) in tg.items()}
    UW = torch.as_tensor(np.where(d["uni"], suspects_uw(), 1.0), dtype=torch.float32, device=dev)
    mean = torch.as_tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.as_tensor(STD, device=dev).view(1, 3, 1, 1)

    # a task's rows share sqrt(n) of the sampling mass: reject's 17k cards do
    # not drown outline's 204, and outline's 204 are not replayed 80 times an epoch
    mass = np.zeros(len(d["ids"]))
    for t in mt.TASKS:
        have = np.isin(d["rows"][t], fit)
        mass[d["rows"][t][have]] += np.sqrt(have.sum()) / max(1, have.sum())
    p = mass[fit] / mass[fit].sum()

    def feats(rows):
        x = torch.as_tensor(pix[np.sort(rows)], device=dev).permute(0, 3, 1, 2).float().div_(255)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(pixel_values=((x - mean) / std)).last_hidden_state
        return torch.cat([h[:, 0], h[:, skip:].mean(1)], 1).float(), np.sort(rows)

    def loss_of(f, rows):
        idx = torch.as_tensor(rows, device=dev)
        total = 0.0
        for t, head in heads.items():
            yt, o = Y[t][idx], head(f)
            if tg[t][1] is None:
                m = ~torch.isnan(yt)
                if m.any():
                    w = UW[idx][m] if t == "reject" else None
                    total = total + F.binary_cross_entropy_with_logits(o[m, 0], yt[m], weight=w)
            elif (yt >= 0).any():
                total = total + F.cross_entropy(o, yt, weight=CW[t], ignore_index=-1)
        return total

    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad] + list(heads.parameters()),
                            lr, weight_decay=0.01)
    steps = len(fit) // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps)
    best, state, t0 = np.inf, None, time.time()
    for ep in range(epochs):
        model.train()
        heads.train()
        for _ in range(steps):
            f, rows = feats(rng.choice(fit, batch, p=p))
            loss = loss_of(f, rows)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        heads.eval()
        with torch.no_grad():
            vl = float(np.mean([loss_of(*feats(val[k:k + 256])).item() for k in range(0, len(val), 256)]))
        print(f"    epoch {ep}: val loss {vl:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if vl < best:
            best = vl
            state = ({k: v.detach().clone() for k, v in model.state_dict().items() if "lora_" in k},
                     {k: v.detach().clone() for k, v in heads.state_dict().items()})
    model.load_state_dict(state[0], strict=False)
    heads.load_state_dict(state[1])
    D, H = [], {t: [] for t in heads}
    order = np.sort(embed_rows)
    with torch.no_grad():
        for k in range(0, len(order), 256):
            f, _ = feats(order[k:k + 256])
            D.append(f.cpu().numpy())
            for t, head in heads.items():
                o = head(f).float().cpu().numpy()
                H[t].append(1 / (1 + np.exp(-o[:, 0])) if tg[t][1] is None else o)
    del model, opt
    torch.cuda.empty_cache()
    return order, np.vstack(D), {t: np.concatenate(v) for t, v in H.items()}


def suspects_uw():
    from pad import suspects
    return suspects.UNIFORM_WEIGHT


def lora(db):
    from sklearn.model_selection import GroupKFold
    from probes import multitask as mt

    d = mt.load(db)
    pix = build_cache(db, d["ids"])
    tg = targets(d)
    LORA.mkdir(exist_ok=True)
    n, t0 = len(d["ids"]), time.time()
    outer = list(GroupKFold(5, shuffle=True, random_state=0).split(np.zeros(n), groups=d["shape"]))
    for k, (_, test) in enumerate(outer):
        train = np.flatnonzero(~mt.exclude(d, test))
        inner = list(GroupKFold(5, shuffle=True, random_state=1).split(train, groups=d["shape"][train]))
        jobs = [(f"o{k}i{j}", train[np.flatnonzero(~mt.exclude(d, train[ite])[train])], train[ite])
                for j, (_, ite) in enumerate(inner)] + [(f"o{k}", train, test)]
        for name, fit_rows, emb_rows in jobs:
            path = LORA / f"{name}.npz"
            if path.exists():
                continue
            print(f"  tower {name}: {len(fit_rows):,} training rows, embeds {len(emb_rows):,}"
                  f" ({(time.time() - t0) / 60:.0f} min)", flush=True)
            rows, D, H = tower(d, pix, tg, fit_rows, emb_rows)
            np.savez(path, rows=rows, ids=d["ids"][rows], D=D, train=d["ids"][fit_rows],
                     **{f"head_{t}": v for t, v in H.items()})
    print(f"towers done in {(time.time() - t0) / 3600:.1f}h", flush=True)


def score(db):
    """The towers against everything else, on the outer folds' test rows.

    Arms per task: today's head; LightGBM over entry 51's features; the same
    plus the frozen DINOv3 vector; the same plus the LoRA vector - out-of-fold
    on the training side, the outer tower's on the test side; and the outer
    tower's own head. One seed, paired bootstrap."""
    import json
    from sklearn.model_selection import GroupKFold
    from probes import multitask as mt

    d = mt.load(db)
    tg = targets(d)
    fz = np.load(OUT)
    at = {int(i): k for k, i in enumerate(fz["ids"])}
    Dz = fz["D"][[at[int(i)] for i in d["ids"]]]
    n = len(d["ids"])
    outer = list(GroupKFold(5, shuffle=True, random_state=0).split(np.zeros(n), groups=d["shape"]))
    runs = {t: {"te": [], "y": [], "arms": {}} for t in mt.TASKS}
    for k, (_, test) in enumerate(outer):
        train = np.flatnonzero(~mt.exclude(d, test))
        Dl = np.full((n, 768), np.nan, np.float32)
        head = {}
        for j in range(5):
            c = np.load(LORA / f"o{k}i{j}.npz")
            Dl[c["rows"]] = c["D"]
        c = np.load(LORA / f"o{k}.npz")
        Dl[c["rows"]] = c["D"]
        pos = {int(r): q for q, r in enumerate(c["rows"])}
        for t in mt.TASKS:
            r, y = d["rows"][t], d["y"][t]
            lab = dict(zip(r, y))
            tr = r[np.isin(r, train)]
            te = r[np.isin(r, test)]
            if t == "reject":
                te = te[d["uni"][te]]
            ytr, w = np.array([lab[x] for x in tr]), mt.weights(d, tr) if t == "reject" else None
            h = c[f"head_{t}"][[pos[int(x)] for x in te]]
            arms = {"base": mt.base(d, t, tr, te),
                    "lgbm": mt.out(t, mt.gbm(t, d["F"][tr], ytr, w), d["F"][te]),
                    "frozen": mt.out(t, mt.gbm(t, np.hstack([d["F"], Dz])[tr], ytr, w), np.hstack([d["F"], Dz])[te]),
                    "lora": mt.out(t, mt.gbm(t, np.hstack([d["F"], Dl])[tr], ytr, w), np.hstack([d["F"], Dl])[te]),
                    "head": h if tg[t][1] is None else tg[t][1][h.argmax(1)]}
            runs[t]["te"].append(te)
            runs[t]["y"].append(np.array([lab[x] for x in te]))
            for a, p in arms.items():
                runs[t]["arms"].setdefault(a, []).append(np.asarray(p))
        print(f"  outer fold {k} scored", flush=True)
    rep = {}
    for t, r in runs.items():
        y = np.concatenate(r["y"])
        P = {a: np.concatenate(v) for a, v in r["arms"].items()}
        rep[t] = {"n": len(y), "ids": [int(d["ids"][x]) for x in np.concatenate(r["te"])],
                  "y": np.asarray(y).tolist(), "pred": {a: p.tolist() for a, p in P.items()}}
        for a, p in P.items():
            line = f"    {t:<9} {a:<6} {mt.metric(t, y, p):.4f}"
            for ref in ("base", "lgbm", "frozen"):
                if a != ref and not (a == "frozen" and ref != "base" and ref != "lgbm") and \
                        ["base", "lgbm", "frozen", "lora", "head"].index(a) > ["base", "lgbm", "frozen"].index(ref):
                    lo, hi = mt.paired(t, y, p, P[ref])
                    line += f"  vs {ref} {mt.metric(t, y, p) - mt.metric(t, y, P[ref]):+.4f} [{lo:+.4f}, {hi:+.4f}]"
            print(line, flush=True)
        if t == "edges":
            te = np.concatenate(r["te"])
            inside = d["source"][te] == "reddit:PixelArt"
            from collections import Counter
            maj = Counter(y[inside]).most_common(1)[0][1] / inside.sum()
            print("    edges in r/PixelArt on %d (majority %.3f): " % (inside.sum(), maj) +
                  ", ".join(f"{a} {np.mean(p[inside] == y[inside]):.3f}" for a, p in P.items()), flush=True)
    (dbmod.STORE / "dino_lora_score.json").write_text(json.dumps(rep))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-epoch", type=int)
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--score", action="store_true")
    args = ap.parse_args()
    db = dbmod.connect()
    if args.time_epoch:
        return time_epoch(db, args.time_epoch)
    if args.lora:
        return lora(db)
    if args.score:
        return score(db)
    from probes import multitask as mt
    d = mt.load(db)
    ids, D, crop = embed(db, d["ids"])
    np.savez(OUT, ids=ids, D=D, cropped=crop)
    row = {int(i): c for i, c in zip(ids, crop)}
    for t in mt.TASKS:
        c = [row.get(int(d["ids"][r])) for r in d["rows"][t]]
        print(f"  {t:<9} {sum(bool(x) for x in c):,} of {len(c):,} labels cropped,"
              f" {sum(x is None for x in c)} without a file", flush=True)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
