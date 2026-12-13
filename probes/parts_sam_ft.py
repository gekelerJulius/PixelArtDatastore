"""Does SAM 3's tracker cut pixel-art parts better once its decoder has seen
exact ones? Zero-shot it finds 36 of the 50 graded parts from three taps, 43
with the right one of its three masks picked (probes/parts_teachers.py), and
its cuts are ragged by eye. Here the prompt encoder and the mask decoder
train on labels that are exact by construction, with taps simulated as that
probe simulates them, and the vision encoder stays frozen: the tap deck's
stored features (`objects.tap_feats`) stay valid for whatever this makes.

    half: LPC characters stacked from the generator's layers - each layer one
          part (hair, a shirt, boots, a held weapon); the bare body is no
          target, it is what the parts leave over
    half: `objects.compose` layouts of alpha sprites - each sprite one target,
          the "held thing / worn thing" kind of part the pair cards graded

Yardsticks, every EVAL_S of train time: the 50 graded crops (top mask and
best-of-three, IoU >= 0.5 inside the object) and 200 parts of LPC layers no
training character used. `best.pt` is chosen on the 50 crops, so its count is
selected on the yardstick - the owner's tap cards are the clean test.

    probes/parts_sam_ft.py train OUT [--minutes=60] [--lr=3e-5]     # OUT is parts_teachers's
"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
# run with -I (LPC is a download): the repo is then not on the path by itself
sys.path[:0] = [str(Path(__file__).parent.parent), str(Path(__file__).parent)]
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import parts_teachers as G
import objects_bank
from pad import objects, util

LPC = Path("/home/juli/Datasets/LPC/gen")
RUN = G.OUT / "ft"
B, K = 4, 4             # images a step, targets an image
MINUTES = float(next((a[10:] for a in sys.argv if a.startswith("--minutes=")), 60))
LR = float(next((a[5:] for a in sys.argv if a.startswith("--lr=")), 3e-5))
EVAL_S, SAVE_S = 600, 1800
# (category, chance it is worn): one part label each, in this order
WORN = (("body", 1.0), ("head", 1.0), ("hair", 0.8), ("torso", 0.9), ("legs", 0.9), ("feet", 0.7), ("headwear", 0.25), ("weapons", 0.3))
BODY = {"body": "body/bodies/", "head": "head/heads/"}     # those two folders also hold wings, tails, ears, eyes


def lpc_bank():
    """({category: [definition's layers]}, the same of the held-out fifth)."""
    out = ({}, {})
    for n, f in enumerate(sorted((LPC / "sheet_definitions").rglob("*.json"))):
        d = json.loads(f.read_text())
        cat = f.relative_to(LPC / "sheet_definitions").parts[0]
        layers = [d[k] for k in sorted(d) if k.startswith("layer_")]
        if not layers or not str(layers[0].get("male", "")).startswith(BODY.get(cat, "")):
            continue
        # a body and a head are too few to hold any out
        for held in ((0, 1) if cat in BODY else (int(n % 5 == 0),)):
            out[held].setdefault(cat, []).append(layers)
    return out


def lpc(rng, cats):
    """(RGBA, part labels) of one walk frame of a character stacked from the
    generator's layers by zPos; a pixel is the part of the topmost layer."""
    bt = ("male", "female")[rng.integers(2)]
    row, col = int(rng.integers(4)), int(rng.integers(9))      # walk.png: 4 facings x 9 frames of 64 px
    stack = []
    for part, (cat, p) in enumerate(WORN, 1):
        if rng.random() > p:
            continue
        for layer in cats[cat][rng.integers(len(cats[cat]))]:
            if bt not in layer:
                continue
            d = LPC / "spritesheets" / layer[bt]
            fs = [d / "walk.png"] if (d / "walk.png").exists() else sorted((d / "walk").glob("*.png"))
            if fs:
                a = np.asarray(Image.open(fs[rng.integers(len(fs))]).convert("RGBA"))[row * 64:row * 64 + 64, col * 64:col * 64 + 64]
                if a.shape[:2] == (64, 64):
                    stack.append((layer["zPos"], part, a))
    out, lab = np.zeros((64, 64, 4), np.uint8), np.zeros((64, 64), np.int32)
    for _, part, a in sorted(stack, key=lambda s: s[0]):
        m = a[..., 3] > 127
        out[m], lab[m] = a[m], part
    out[..., 3] = (lab > 0) * 255
    return out, lab


def sample(seed, cats, split=0):
    """(RGB image as SAM is shown it, [K target masks on its grid], [K x 3
    taps in its pixels]): an LPC character or a sprite layout."""
    rng = np.random.default_rng(seed)
    while True:
        if rng.random() < 0.5 or split:
            a, lab = lpc(rng, cats)
            ys, xs = np.nonzero(lab)
            if not len(ys):
                continue
            pad = int(rng.integers(1, 9))
            a = np.pad(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1], ((pad, pad), (pad, pad), (0, 0)))
            lab = np.pad(lab[ys.min():ys.max() + 1, xs.min():xs.max() + 1], pad)
            # the deck's grey under alpha, or a flat ground as a ripped sheet has
            back = np.array([40, 40, 40] if rng.random() < 0.5 else rng.integers(0, 256, 3), np.uint8)
            rgb = np.where(a[..., 3:] > 0, a[..., :3], back)
            ids = [i for i in np.unique(lab) if i > 1 and (lab == i).sum() >= 12]
        else:
            spr = objects_bank.SPR[0]
            got = []
            while len(got) < int(rng.choice([1, 2, 2, 3, 4, 6])):
                s = objects_bank.sprite(spr[rng.integers(len(spr))][1])
                if s is not None and s[1].max() == 1:
                    got.append(s[0])
            b = objects_bank.BACK[0]
            rgb, lab = objects.compose(got, rng, objects_bank.scene(b[rng.integers(len(b))][1]) if rng.random() < 0.4 else None, hard=True)
            rgb = np.asarray(rgb)
            ids = [i for i in np.unique(lab) if i and (lab == i).sum() >= 16]
        if not ids or max(lab.shape) > G.SIDE:
            continue
        k = max(1, G.SIDE // max(lab.shape))
        im = Image.fromarray(np.ascontiguousarray(rgb[..., :3]))
        ids = [ids[j] for j in rng.integers(0, len(ids), K)]
        return (im.resize((im.width * k, im.height * k), Image.NEAREST), [lab == i for i in ids],
                [[[x * k + k / 2, y * k + k / 2] for x, y in G.taps(lab == i, rng)] for i in ids])


def forward(model, proc, dev, ims, pts):
    """(mask logits, predicted IoUs) for a batch: [B, K, 3, h, w], [B, K, 3]."""
    inp = proc(images=ims, input_points=pts, input_labels=[[[1] * len(p) for p in ps] for ps in pts], return_tensors="pt").to(dev)
    with torch.autocast("cuda", torch.bfloat16):
        with torch.no_grad():
            emb = model.get_image_embeddings(inp["pixel_values"])
        o = model(image_embeddings=emb, input_points=inp["input_points"], input_labels=inp["input_labels"], multimask_output=True)
    return o.pred_masks.float(), o.iou_scores.float(), inp["original_sizes"]


def loss(logits, scores, gt):
    """SAM's own: focal:dice 20:1 on the best of the three masks, and the
    IoU head taught each mask's real IoU - the deck shows the mask it ranks
    first. BCE for focal: the targets are not rare here, a part is a fifth of
    its crop."""
    t = gt[:, :, None].expand_as(logits)
    bce = F.binary_cross_entropy_with_logits(logits, t, reduction="none").mean((-1, -2))
    p = logits.sigmoid()
    dice = 1 - (2 * (p * t).sum((-1, -2)) + 1) / (p.sum((-1, -2)) + t.sum((-1, -2)) + 1)
    with torch.no_grad():
        a, b = logits > 0, t > 0.5
        iou = (a & b).sum((-1, -2)) / (a | b).sum((-1, -2)).clamp(min=1)
    return (20 * bce + dice).min(2).values.mean() + F.mse_loss(scores, iou), iou


def found(model, proc, dev, rows):
    """(top mask, best of three) IoUs for rows of (image, target on the
    native grid, clip or None, taps in the image's pixels)."""
    out = []
    for im, part, clip, pts in rows:
        with torch.no_grad():
            logits, scores, sizes = forward(model, proc, dev, [im], [[pts]])
        ms = proc.post_process_masks(logits.cpu(), sizes)[0][0].numpy() > 0
        ious = [G.iou(G.down(m, part.shape) & (True if clip is None else clip), part) for m in ms]
        out.append((ious[int(scores[0, 0].argmax())], max(ious)))
    return np.array(out)


def gate_rows():
    rows = []
    for it in G.items():
        im = Image.open(G.OUT / "set" / f"{it['k']}.png").convert("RGB")
        k = im.width // it["part"].shape[1]
        rows.append((im, it["part"], it["obj"], [[float(x * k + k / 2), float(y * k + k / 2)] for x, y in it["taps"]]))
    return rows


def train():
    from transformers import Sam3TrackerModel, Sam3TrackerProcessor
    torch.set_float32_matmul_precision("high")
    dev = util.device()
    model, proc = Sam3TrackerModel.from_pretrained(objects.SAM).to(dev), Sam3TrackerProcessor.from_pretrained(objects.SAM)
    # eval throughout: the encoder is frozen, and its features must be the ones the deck stored
    model.eval().requires_grad_(False)
    heads = torch.nn.ModuleList([model.prompt_encoder, model.mask_decoder]).requires_grad_(True)
    opt = torch.optim.AdamW(heads.parameters(), LR, weight_decay=0.01)
    cats, held = lpc_bank()
    print({c: (len(v), len(held.get(c, ()))) for c, v in cats.items()}, f"{sum(p.numel() for p in heads.parameters()):,} trained", flush=True)
    gate, val = gate_rows(), []
    for s in range(50):
        im, gts, pts = sample(10**9 + s, held, 1)
        val += [(im, g, None, p) for g, p in zip(gts, pts)]
    RUN.mkdir(parents=True, exist_ok=True)

    def evaluate(step, spent):
        g, v = found(model, proc, dev, gate), found(model, proc, dev, val)
        hit = (g >= 0.5).sum(0)
        lo, hi = util.ci(int(hit[0]), len(g))
        print(f"step {step} {spent / 60:.0f} min | graded parts top {hit[0]}/{len(g)} [{lo:.2f}, {hi:.2f}] best-of-3 {hit[1]}"
              f" mean IoU {g[:, 0].mean():.3f} | held LPC top {(v[:, 0] >= 0.5).mean():.3f} best-of-3 {(v[:, 1] >= 0.5).mean():.3f}"
              f" mean IoU {v[:, 0].mean():.3f}", flush=True)
        return int(hit[0]), float(g[:, 0].mean())

    best = evaluate(0, 0)
    pool, seed = ThreadPoolExecutor(8), 0
    queue = [pool.submit(sample, s, cats) for s in range(4 * B)]
    spent, last_eval, last_save, step, t0, run = 0.0, 0.0, 0.0, 0, time.time(), []
    while spent < MINUTES * 60:
        got = [queue.pop(0).result() for _ in range(B)]
        seed += B
        queue += [pool.submit(sample, 4 * B + seed + j, cats) for j in range(B)]
        logits, scores, _ = forward(model, proc, dev, [g[0] for g in got], [g[2] for g in got])
        # a soft target where a native pixel straddles the decoder's grid
        gt = torch.stack([F.interpolate(torch.from_numpy(np.stack(g[1])).float()[None], logits.shape[-2:], mode="area")[0] for g in got]).to(dev)
        l, iou = loss(logits, scores, gt)
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(heads.parameters(), 1.0)
        opt.step()
        step += 1
        run.append((float(l), float(iou.max(2).values.mean())))
        spent += time.time() - t0
        t0 = time.time()
        if step % 50 == 0:
            r = np.mean(run[-50:], 0)
            print(f"  step {step} {spent / step:.2f} s/step loss {r[0]:.3f} train best-of-3 IoU {r[1]:.3f}", flush=True)
        if spent - last_eval >= EVAL_S or spent >= MINUTES * 60:
            last_eval, now = spent, evaluate(step, spent)
            t0 = time.time()
            if now > best:
                best = now
                torch.save(heads.state_dict(), RUN / "best.pt")
        if spent - last_save >= SAVE_S or spent >= MINUTES * 60:
            last_save = spent
            torch.save(heads.state_dict(), RUN / "last.pt")
    print("best (top found, mean IoU) on the graded parts:", best, flush=True)


if __name__ == "__main__":
    {"train": train}[sys.argv[1]]()
