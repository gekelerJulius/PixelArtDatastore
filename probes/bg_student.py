"""A much smaller student than BiRefNet_lite for ToonOut's masks (entry 106):
SegFormer-b0, 3.7M parameters, ADE20k weights, one output channel. It reads
`probes/bg_distill.py`'s cached teacher masks (ToonOut@1024 at 512), so run
that first with the same n.

    ./gpu-job.sh bg-student .venv/bin/python probes/bg_student.py [n_train] [size] [epochs]

Same yardsticks as bg_distill: held-out IoU against the teacher, the f:fg
cards the owner called right at IoU >= 0.9, and img/s beside nvidia-smi.
"""
import subprocess, sys, time
from pathlib import Path

import numpy as np
sys.path.insert(0, ".")
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

from pad import db as d, bg, util

N_TRAIN = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 512
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 20
BATCH, LR = 16, 2e-4
CACHE = Path(f"scratchpad/bg_distill_{N_TRAIN}")
dev = "cuda"
db = d.connect()
ids = list(np.load(CACHE / "ids.npy"))
T = np.load(CACHE / "teacher.npy")
paths = dict(db.execute("SELECT id, clean_path FROM images WHERE id = ANY(?)", (ids,)).fetchall())
N = len(ids)
tr, va = np.arange(N_TRAIN), np.arange(N_TRAIN, N)
val_ids = [ids[k] for k in va]


class Student(torch.nn.Module):
    """SegFormer's logits come out at a quarter of the input; `run` and
    `bg.subject` both read `model(x)[-1]` at the input's size."""

    def __init__(self):
        super().__init__()
        self.m = SegformerForSemanticSegmentation.from_pretrained(
            "nvidia/segformer-b0-finetuned-ade-512-512", num_labels=1, ignore_mismatched_sizes=True)

    def forward(self, x):
        return [F.interpolate(self.m(pixel_values=x).logits, size=x.shape[-2:], mode="bilinear")]


def smi():
    return subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw",
                             "--format=csv,noheader,nounits", "-lms", "500"],
                            stdout=subprocess.PIPE, text=True)


def smi_read(p):
    p.terminate()
    u = np.array([tuple(map(float, l.split(","))) for l in p.stdout.read().split("\n") if l.strip()])
    return f"GPU {u[2:, 0].mean() if len(u) > 2 else u[:, 0].mean():.0f}%"


def run(model, batch, what):
    """P(subject) at 512 as uint8, plus img/s on the model and wall."""
    out = np.zeros((len(what), 512, 512), np.uint8)
    p = next(model.parameters())
    gpu, t0, mon = 0.0, time.time(), smi()
    chunks = [what[k:k + batch] for k in range(0, len(what), batch)]
    load = lambda c: torch.stack([bg.model_x(paths[i], SIZE) for i in c])
    k = 0
    for x in util.tmap(load, chunks, workers=8):
        torch.cuda.synchronize()
        t = time.time()
        with torch.no_grad(), torch.autocast("cuda", torch.float16):
            pr = model(x.to(dev, p.dtype))[-1].float().sigmoid()
            pr = F.interpolate(pr, size=(512, 512), mode="area")[:, 0]
        torch.cuda.synchronize()
        gpu += time.time() - t
        out[k:k + len(x)] = (pr.cpu().numpy() * 255).round()
        k += len(x)
    return out, f"{len(what) / gpu:.0f} img/s on the model, {len(what) / (time.time() - t0):.0f} wall, {smi_read(mon)}"


def iou(a, b):
    u = (a | b).sum()
    return 1.0 if u == 0 else (a & b).sum() / u


def val_line(name, P):
    v = np.array([iou(T[k] < 128, P[j] < 128) for j, k in enumerate(va)])
    print(f"  {name:24s} held-out IoU median {np.median(v):.3f}, >= 0.9 {(v >= .9).mean():.0%},"
          f" < 0.5 {(v < .5).sum()}", flush=True)


fg = dict(db.execute("""SELECT DISTINCT ON (image_id) image_id, value FROM answers
  WHERE task = 'f:fg' ORDER BY image_id, at DESC""").fetchall())
right = [i for i, v in fg.items() if v == "right"]
fgp = dict(db.execute("SELECT id, clean_path FROM images WHERE id = ANY(?)", (right,)).fetchall())


def fg_line(name, model):
    with torch.autocast("cuda", torch.float16):
        ok = [iou(bg.fg_mask(i), bg.subject(model, fgp[i], bg.fg_mask(i).shape, SIZE) < 128)
              for i in right]
    print(f"  {name:24s} f:fg rights {sum(x >= .9 for x in ok)}/{len(ok)} at IoU >= 0.9,"
          f" median {np.median(ok):.3f}", flush=True)


stu = Student().float().eval().to(dev)
_, rate = run(stu, 32, val_ids)
print(f"segformer-b0@{SIZE} batch 32: {rate}", flush=True)
Tt = torch.from_numpy(T[tr])
# read from the files each epoch rather than cached: 20k inputs at 512 are
# 31 GB of fp16, and decode keeps ~195 img/s against a 20k epoch
batch_of = lambda b: (torch.stack([bg.model_x(paths[ids[k]], SIZE) for k in b]), Tt[b])

opt = torch.optim.AdamW(stu.parameters(), lr=LR, weight_decay=1e-2)
steps = EPOCHS * (N_TRAIN // BATCH)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.1)
scaler = torch.amp.GradScaler()
rng = np.random.default_rng(0)
for ep in range(EPOCHS):
    stu.train()
    t0, tot = time.time(), 0.0
    perm = rng.permutation(N_TRAIN)
    for x, t in util.tmap(batch_of, [perm[s:s + BATCH] for s in range(0, N_TRAIN - BATCH + 1, BATCH)],
                          workers=10):
        x = x.to(dev)
        t = t.to(dev).float()[:, None] / 255
        if SIZE != 512:
            t = F.interpolate(t, size=(SIZE, SIZE), mode="area")
        # flips and right-angle turns only: pixel art augments inside the medium
        if rng.random() < 0.5:
            x, t = x.flip(-1), t.flip(-1)
        k = int(rng.integers(4))
        x, t = x.rot90(k, (-2, -1)), t.rot90(k, (-2, -1))
        with torch.autocast("cuda", torch.float16):
            logit = stu(x)[-1]
        logit = logit.float()
        p = logit.sigmoid()
        inter = (p * t).sum((2, 3))
        soft_iou = 1 - (inter + 1) / (p.sum((2, 3)) + t.sum((2, 3)) - inter + 1)
        loss = F.binary_cross_entropy_with_logits(logit, t) + soft_iou.mean()
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        tot += loss.item()
    stu.eval()
    print(f"epoch {ep + 1}: loss {tot / (N_TRAIN // BATCH):.4f}, {time.time() - t0:.0f}s", flush=True)
    if (ep + 1) % 5 == 0 or ep + 1 == EPOCHS:
        P1, _ = run(stu, 32, val_ids)
        val_line(f"segformer-b0@{SIZE} e{ep + 1}", P1)
fg_line(f"segformer-b0@{SIZE}", stu)
torch.save(stu.state_dict(), CACHE / f"segformer_b0_{SIZE}.pt")
