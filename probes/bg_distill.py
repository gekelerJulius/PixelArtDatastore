"""Can BiRefNet_lite at 512 learn ToonOut at 1024 (entry 106)? A pilot on the
card, before a corpus mask pass is booked on either.

    ./gpu-job.sh bg-distill .venv/bin/python probes/bg_distill.py [n_train] [--teacher-only]

Teacher masks are ToonOut@1024 on random live pixel-art images without alpha
(the pass's population), area-downsampled to the student's 512. The student
fine-tunes on them with flips only (pixel art augments inside the medium) and
frozen norm statistics - BiRefNet's train mode switches on its
deep-supervision heads, which a pilot does not need. Scored three ways against
the zero-shot lite and ToonOut@512:
  * backdrop IoU against the teacher on held-out images;
  * the f:fg cards the owner called right on ToonOut's mask, at IoU >= 0.9
    (ToonOut@512 kept 15/21 on the CPU, lite 10/21 - § 14fg);
  * img/s at batch 1 and 8, fp16, with nvidia-smi's utilisation beside it.
"""
import subprocess, sys, time
from pathlib import Path

import numpy as np
sys.path.insert(0, ".")
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageSegmentation

from pad import db as d, bg, util

N_TRAIN = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
N_VAL = 300 if N_TRAIN >= 1000 else 20   # the small one is a smoke test
EPOCHS, BATCH, LR = 4, 4, 3e-5
CACHE = Path(f"scratchpad/bg_distill_{N_TRAIN}")
CACHE.mkdir(parents=True, exist_ok=True)
dev = "cuda"
db = d.connect()


def smi():
    return subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw",
                             "--format=csv,noheader,nounits", "-lms", "500"],
                            stdout=subprocess.PIPE, text=True)


def smi_read(p):
    p.terminate()
    u = [tuple(map(float, l.split(","))) for l in p.stdout.read().split("\n") if l.strip()]
    u = np.array(u[2:] or u)
    return f"GPU {u[:, 0].mean():.0f}%, {u[:, 1].mean():.0f} W"


# --- the sample: the pass's population, minus every carded image -------------
if (CACHE / "ids.npy").exists():
    ids = list(np.load(CACHE / "ids.npy"))
    paths = dict(db.execute("SELECT id, clean_path FROM images WHERE id = ANY(?)", (ids,)).fetchall())
else:
    carded = {r[0] for r in db.execute(
        "SELECT image_id FROM image_facts WHERE attr IN (?, ?)", (bg.CARD, bg.FG))}
    ids, paths = [], {}
    while len(ids) < N_TRAIN + N_VAL:
        for i, path, lossy in db.execute(
                "WITH p AS (SELECT DISTINCT (random() * (SELECT max(id) FROM images))"
                "                  ::bigint id FROM generate_series(1, 2000))"
                " SELECT i.id, i.clean_path, i.was_lossy FROM p JOIN images i ON i.id = p.id"
                " WHERE i.state = 'live' AND i.clean_path IS NOT NULL AND EXISTS"
                "   (SELECT 1 FROM image_facts m WHERE m.image_id = i.id"
                "     AND m.attr = 'medium:pixel' AND m.conf >= 0.5)").fetchall():
            if i in carded or i in paths or len(ids) >= N_TRAIN + N_VAL:
                continue
            try:
                if bg.detect(bg.open_rgba(path), bool(lossy))[0] == "alpha":
                    continue
            except Exception:
                continue
            ids.append(i)
            paths[i] = path
        print(f"  sample {len(ids):,}", flush=True)
    np.save(CACHE / "ids.npy", np.array(ids))
N = len(ids)


def run(model, size, batch=1, keep=None, what=None):
    """P(subject) at 512 for `ids`, as uint8, and the model-only img/s."""
    out = np.zeros((len(what), 512, 512), np.uint8)
    p = next(model.parameters())
    gpu, t0, mon = 0.0, time.time(), smi()
    chunks = [what[k:k + batch] for k in range(0, len(what), batch)]
    load = lambda c: torch.stack([bg.model_x(paths[i], size) for i in c])
    k = 0
    for x in util.tmap(load, chunks, workers=8):
        torch.cuda.synchronize()
        t = time.time()
        with torch.no_grad():
            pr = model(x.to(dev, p.dtype))[-1].sigmoid().float()
            pr = F.interpolate(pr, size=(512, 512), mode="area")[:, 0]
        torch.cuda.synchronize()
        gpu += time.time() - t
        out[k:k + len(x)] = (pr.cpu().numpy() * 255).round()
        k += len(x)
    wall = time.time() - t0
    return out, f"{len(what) / gpu:.1f} img/s on the model, {len(what) / wall:.1f} wall, {smi_read(mon)}"


def lite():
    return AutoModelForImageSegmentation.from_pretrained(
        "ZhengPeng7/BiRefNet_lite", trust_remote_code=True).float().eval().to(dev)


# --- teacher -------------------------------------------------------------------
if (CACHE / "teacher.npy").exists():
    T = np.load(CACHE / "teacher.npy")
    toon = bg.toonout()
else:
    toon = bg.toonout()
    T, rate = run(toon, 1024, 1, what=ids)
    np.save(CACHE / "teacher.npy", T)
    print(f"teacher ToonOut@1024 batch 1: {rate}", flush=True)
if "--teacher-only" in sys.argv:   # the masks for probes/bg_student.py
    sys.exit()
tr, va = np.arange(N_TRAIN), np.arange(N_TRAIN, N)
val_ids = [ids[k] for k in va]
for b in (1, 8):
    _, rate = run(toon, 1024, b, what=val_ids[:200])
    print(f"ToonOut@1024 batch {b}: {rate}", flush=True)
toon512, rate = run(toon, 512, 1, what=val_ids)
print(f"ToonOut@512 batch 1: {rate}", flush=True)
_, rate = run(toon, 512, 8, what=val_ids)
print(f"ToonOut@512 batch 8: {rate}", flush=True)


def iou(a, b):
    u = (a | b).sum()
    return 1.0 if u == 0 else (a & b).sum() / u


def val_line(name, P):
    v = np.array([iou(T[k] < 128, P[j] < 128) for j, k in enumerate(va)])
    print(f"  {name:22s} held-out IoU median {np.median(v):.3f}, >= 0.9 {(v >= .9).mean():.0%},"
          f" < 0.5 {(v < .5).sum()}", flush=True)


fg = dict(db.execute("""SELECT DISTINCT ON (image_id) image_id, value FROM answers
  WHERE task = 'f:fg' ORDER BY image_id, at DESC""").fetchall())
right = [i for i, v in fg.items() if v == "right"]
fgp = dict(db.execute("SELECT id, clean_path FROM images WHERE id = ANY(?)", (right,)).fetchall())


def fg_line(name, model, size=512):
    ok = [iou(bg.fg_mask(i), bg.subject(model, fgp[i], bg.fg_mask(i).shape, size) < 128) for i in right]
    print(f"  {name:22s} f:fg rights {sum(x >= .9 for x in ok)}/{len(ok)} at IoU >= 0.9,"
          f" median {np.median(ok):.3f}", flush=True)


print("\nagainst the teacher:")
val_line("ToonOut@512", toon512)
fg_line("ToonOut@512", toon)
toon384, rate = run(toon, 384, 8, what=val_ids)
print(f"ToonOut@384 batch 8: {rate}", flush=True)
val_line("ToonOut@384", toon384)
fg_line("ToonOut@384", toon, 384)
del toon
torch.cuda.empty_cache()

stu = lite()
P0, rate = run(stu, 512, 1, what=val_ids)
print(f"lite@512 batch 1: {rate}", flush=True)
_, rate = run(stu, 512, 8, what=val_ids)
print(f"lite@512 batch 8: {rate}", flush=True)
val_line("lite@512 zero-shot", P0)
fg_line("lite@512 zero-shot", stu)

# --- distil -----------------------------------------------------------------------
print(f"\ncaching {N_TRAIN:,} student inputs", flush=True)
X = torch.stack(list(util.tmap(lambda i: bg.model_x(paths[i], 512).half(), [ids[k] for k in tr],
                               workers=8)))
Tt = torch.from_numpy(T[tr])
opt = torch.optim.AdamW(stu.parameters(), lr=LR, weight_decay=1e-2)
scaler = torch.amp.GradScaler()
rng = np.random.default_rng(0)
for ep in range(EPOCHS):
    t0, tot = time.time(), 0.0
    perm = rng.permutation(N_TRAIN)
    for s in range(0, N_TRAIN - BATCH + 1, BATCH):
        b = perm[s:s + BATCH]
        x = X[b].to(dev).float()
        t = Tt[b].to(dev).float()[:, None] / 255
        if rng.random() < 0.5:
            x, t = x.flip(-1), t.flip(-1)
        if rng.random() < 0.5:
            x, t = x.flip(-2), t.flip(-2)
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
        tot += loss.item()
    P1, _ = run(stu, 512, 8, what=val_ids)
    print(f"epoch {ep + 1}: loss {tot / (N_TRAIN // BATCH):.4f}, {time.time() - t0:.0f}s", flush=True)
    val_line(f"lite@512 distilled e{ep + 1}", P1)
fg_line("lite@512 distilled", stu)
torch.save(stu.state_dict(), CACHE / "lite_distilled.pt")
