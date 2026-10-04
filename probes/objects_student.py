"""Entry 118's student: `bg.student` (SegFormer-b0@512) with a second output
channel for the seams between touching objects, so the islands of a mask
without alpha part neighbours the subject mask alone cannot (17 of the
student cards' 22 wrongs were merges, § 14he).

No teacher model. SAM 3 is worse than the stored cut on the deck (§ 14he), and
the alpha source is already right on 98 of 100 cards, so its single-object
sprites are exact labels: `objects.compose` lays them out touching,
overlapping, as sheets and lineups and on framed cards, over a flat, checker
or scene backdrop. Half of each batch is instead `bg_distill`'s 20,000 real
images with ToonOut@1024's mask; the subject loss is on those alone and the
seam loss on the composites alone, so the subject channel stays what
`bg:subject` was measured on.

    ./gpu-job.sh obj-student .venv/bin/python probes/objects_student.py [steps]
    PAD_DEVICE=cpu .venv/bin/python probes/objects_student.py --smoke    # a few steps, every code path

Yardsticks, the first two every EVAL steps:
  * held-out composites (sprites and scenes never trained on): share whose
    decoded pieces `objects.match` the truth, against bg.student's mask with
    `pieces(bridge=None)` and against this model's mask without its seams;
  * held-out real images: subject IoU against ToonOut@1024 (bg.student 0.969);
  * at the end, the owner's f:fg rights at IoU >= 0.9 (non-inferiority
    against bg.student), and the obj deck's 100 student cards: which cuts
    move, with a sheet and the label PNGs for a re-ask of exactly those;
  * img/s at batch 32 beside nvidia-smi.
"""
import subprocess, sys, time
from pathlib import Path

import numpy as np
sys.path.insert(0, ".")
import torch
import torch.nn.functional as F
from PIL import Image

from pad import db as d, bg, objects, util
from pad.db import STORE

SMOKE = "--smoke" in sys.argv
LOAD = next((a[7:] for a in sys.argv if a.startswith("--load=")), None)   # decks only, on saved weights
SWEEP = "--sweep" in sys.argv       # with --load: the seam threshold, and where the seams go wrong
CEILING = "--ceiling" in sys.argv   # what a perfect head could score on the val composites, CPU, no training
args = [a for a in sys.argv[1:] if not a.startswith("--")]
STEPS = 0 if LOAD or CEILING else 4 if SMOKE else int(args[0]) if args else 20_000
BATCH = 4 if SMOKE else 16          # half real, half composite
EVAL = 2 if SMOKE else 2_000
N_VAL = 8 if SMOKE else 500
LR, SIZE = 1e-4, 512
SEAM_W = 5.0                        # seams are ~1% of a composite's pixels
# seams reach across `cut`'s glue: at near=1 they marked only touching borders,
# objects 1-4 px apart were glued anyway, and a perfect head capped at 320/500
# against islands' 312; near=5 caps at 383 (--ceiling, § 14he)
NEAR = 5
CACHE = Path("scratchpad/bg_distill_20000")   # probes/bg_distill.py's teacher masks
OUT = Path("scratchpad/obj_student")
OUT.mkdir(parents=True, exist_ok=True)
dev = util.device(fallback=not CEILING)
amp = dict(device_type=str(dev).split(":")[0], dtype=torch.float16, enabled=str(dev).startswith("cuda"))
db = d.connect()

# --- data -------------------------------------------------------------------------

def bank(sql, n):
    """Ids split by hash: a tenth is held out, so a val composite's sprites
    and backdrop were never trained on. Ordered, or every run draws other
    sprites and the baseline moved 158 -> 191 -> 166 of the same 500."""
    ids = [r[0] for r in db.execute(sql + " ORDER BY 1 LIMIT ?", (n,)).fetchall()]
    paths = dict(db.execute("SELECT id, clean_path FROM images WHERE id = ANY(?)", (ids,)).fetchall())
    return ([(i, paths[i]) for i in ids if i % 10], [(i, paths[i]) for i in ids if not i % 10])


# alpha images that are pixel art and not on a deck: the pieces `islands` cut
# from them are right on 98 of 100 cards
SPR = bank("SELECT f.image_id FROM image_facts f JOIN images i ON i.id = f.image_id"
           " WHERE f.attr = 'bg:subject' AND f.source = 'alpha' AND i.state = 'live'"
           " AND i.clean_path IS NOT NULL AND hashint4(i.id::int # 7) % 20 = 0"
           " AND NOT EXISTS (SELECT 1 FROM image_facts c WHERE c.image_id = i.id AND c.attr = 'obj:card')"
           " AND EXISTS (SELECT 1 FROM image_facts m WHERE m.image_id = i.id AND m.attr = 'medium:pixel'"
           "   AND m.conf >= 0.5)", 400 if SMOKE else 60_000)
BACK = bank("SELECT image_id FROM image_facts WHERE attr = 'bg:scene' AND source = 'head' AND conf >= 0.9"
            " AND hashint4(image_id::int # 7) % 50 = 0", 100 if SMOKE else 5_000)
REAL = np.load(CACHE / "ids.npy")
T = np.load(CACHE / "teacher.npy", mmap_mode="r")
N_REAL = 20_000                     # bg_distill's split: the last 300 are held out
real_paths = dict(db.execute("SELECT id, clean_path FROM images WHERE id = ANY(?)",
                             ([int(i) for i in REAL],)).fetchall())
print(f"{len(SPR[0]):,} sprite files train / {len(SPR[1]):,} val, {len(BACK[0]):,} / {len(BACK[1]):,}"
      f" scenes, {N_REAL:,} real", flush=True)


def sprite(path):
    """(RGBA cropped to its subject, its pieces) or None. A file over 384px is
    a scene or a sheet too big to lay out several of."""
    a = bg.open_rgba(path)
    if max(a.shape[:2]) > 384 or min(a.shape[:2]) < 4:
        return None
    lab = objects.pieces(a[..., 3] > 0)
    if not lab.any():
        return None
    ys, xs = np.flatnonzero(lab.any(1)), np.flatnonzero(lab.any(0))
    box = (slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1))
    return a[box], lab[box]


def scene(path):
    a = bg.open_rgba(path)[..., :3]
    return a[:512, :512]


def composite(rng, split):
    """(model input, native instance labels). A quarter are one alpha file
    whole, with its own pieces - real sheets and lineups, real spacing - and
    the rest are 1-9 single-object sprites laid out by `compose`."""
    spr, back = SPR[split], BACK[split]
    b = scene(back[rng.integers(len(back))][1]) if rng.random() < 0.4 else None
    while True:
        if rng.random() < 0.25:
            s = sprite(spr[rng.integers(len(spr))][1])
            if s is None:
                continue
            im, inst = objects.compose([s[0]], rng, b, parts=[s[1]])
        else:
            n = int(rng.choice([1, 2, 2, 3, 3, 4, 5, 6, 8, 9]))
            got = []
            while len(got) < n:
                s = sprite(spr[rng.integers(len(spr))][1])
                if s is not None and s[1].max() == 1:      # one object, or it is not one sprite
                    got.append(s[0])
            im, inst = objects.compose(got, rng, b, panel=0.15)
        if max(inst.shape) <= 1024 and inst.any():
            return bg.model_x(im, SIZE), inst


def targets(inst):
    """Subject and seam at the input's size: NEAREST, these are labels."""
    up = lambda m: np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((SIZE, SIZE), Image.NEAREST))
    return np.stack([up(inst > 0), up(objects.seams(inst, NEAR))])


def batch(step):
    rng = np.random.default_rng(step)
    h = BATCH // 2
    real = rng.integers(0, N_REAL, h)
    xs = [bg.model_x(real_paths[int(REAL[k])], SIZE) for k in real]
    ts = [np.stack([T[k], np.zeros((SIZE, SIZE), np.uint8)]) for k in real]
    for _ in range(h):
        x, inst = composite(rng, 0)
        xs.append(x)
        ts.append(targets(inst))
    return torch.stack(xs), torch.from_numpy(np.stack(ts))


# --- model --------------------------------------------------------------------------

stu = bg.student()                  # bg_student.pt: the subject channel starts where bg:subject is
old = stu.m.decode_head.classifier
new = torch.nn.Conv2d(old.in_channels, 2, 1).to(old.weight.device)
with torch.no_grad():
    new.weight[:1], new.bias[:1] = old.weight, old.bias
    new.weight[1:].zero_()
    new.bias[1:] = -4.0             # P(seam) starts near 0, as it mostly is
stu.m.decode_head.classifier = new
base = bg.student()                 # the baseline, frozen
if LOAD:
    stu.load_state_dict(torch.load(LOAD, map_location=dev))


def predict(model, xs, shapes):
    """Per image (P(subject), P(seam) or None) on its native grid."""
    with torch.no_grad(), torch.autocast(**amp):
        pr = model(xs.to(dev))[-1].float().sigmoid()
    out = []
    for p, s in zip(pr, shapes):
        p = F.interpolate(p[None], size=s, mode="area")[0].cpu().numpy()
        out.append((p[0], p[1] if len(p) > 1 else None))
    return out


val_rng = np.random.default_rng(10**9)
VAL = [composite(val_rng, 1) for _ in range(N_VAL)]


def at_output(t, shape, w=1.0):
    """What a perfect head can say about target `t` (at the input's size):
    SegFormer answers once per 4x4 cell, so the best it can do is the cell's
    mean - for a binary target under BCE with pos_weight `w`, w*q / (w*q + 1 - q)
    - bilinear up to the input as `bg.student` does, then `predict`'s area
    down to the native grid."""
    q = F.avg_pool2d(torch.as_tensor(t, dtype=torch.float32)[None, None], 4)
    q = w * q / (w * q + 1 - q)
    q = F.interpolate(F.interpolate(q, size=(SIZE, SIZE), mode="bilinear"), size=shape, mode="area")
    return q[0, 0].numpy()


def depth(inst):
    """Each instance's distance to its own border, 1 at its centre: smooth,
    so it survives the 4x4 cell a 1px seam does not."""
    from scipy import ndimage
    d = ndimage.distance_transform_edt((inst > 0) & ~objects.seams(inst))
    top = np.zeros(inst.max() + 1)
    np.maximum.at(top, inst, d)
    return np.where(inst > 0, d / np.maximum(top[inst], 1), 0)


if CEILING:
    hit = {}
    for k, (_, inst) in enumerate(VAL):
        fg = inst > 0
        big = np.asarray(Image.fromarray(inst).resize((SIZE, SIZE), Image.NEAREST))   # the input's grid
        sub = at_output(big > 0, inst.shape) >= 0.5
        d = at_output(depth(big), inst.shape)
        out = lambda r: at_output(np.asarray(Image.fromarray(objects.seams(inst, r)).resize((SIZE, SIZE), Image.NEAREST)),
                                  inst.shape, SEAM_W) >= 0.5
        for name, lab in (("islands, bridge=None", objects.pieces(fg, bridge=None)),
                          ("islands, alpha bridge", objects.pieces(fg)),
                          ("islands, gap 0", objects.pieces(fg, gap=0, bridge=None)),
                          ("seams native, gap 0", objects.cut(fg, objects.seams(inst), gap=0)),
                          *((f"seams near {r}, native", objects.cut(fg, objects.seams(inst, r))) for r in (1, 3, 5)),
                          *((f"seams near {r} at output", objects.cut(fg, out(r))) for r in (1, 3, 5, 7)),
                          (f"subject and seams near {NEAR} at output", objects.cut(sub, out(NEAR))),
                          ("depth at output, cores >= 0.2", objects.cut(fg, fg & (d < 0.2), gap=0))):
            hit[name] = hit.get(name, 0) + objects.match(lab, inst)
        if k % 100 == 99:
            print(f"  {k + 1}/{len(VAL)}", flush=True)
    for name, v in hit.items():
        lo, hi = util.ci(v, len(VAL))
        print(f"{name}: {v}/{len(VAL)} [{lo:.3f}, {hi:.3f}]", flush=True)
    sys.exit()


def val_composites(model):
    hit = {"seams": 0, "no seams": 0}
    for k in range(0, len(VAL), 32):
        chunk = VAL[k:k + 32]
        for (sub, seam), (_, inst) in zip(predict(model, torch.stack([x for x, _ in chunk]),
                                                  [i.shape for _, i in chunk]), chunk):
            fg = sub >= 0.5
            hit["no seams"] += objects.match(objects.pieces(fg, bridge=None), inst)
            if seam is not None:
                hit["seams"] += objects.match(objects.cut(fg, seam >= 0.5), inst)
    return {k: f"{v}/{len(VAL)}" for k, v in hit.items()}


HELD = range(N_REAL, len(REAL)) if not SMOKE else range(N_REAL, N_REAL + 8)


def val_real(model):
    ious = []
    for k in HELD:
        (sub, _), = predict(model, bg.model_x(real_paths[int(REAL[k])], SIZE)[None], [(SIZE, SIZE)])
        t, p = T[k] >= 128, sub >= 0.5
        ious.append((t & p).sum() / (t | p).sum() if (t | p).any() else 1.0)
    return f"median IoU {np.median(ious):.3f}, >= 0.9 {np.mean(np.array(ious) >= 0.9):.0%}"


if SWEEP:
    hit, tp, fp, fn = {}, 0, 0, 0
    for k in range(0, len(VAL), 32):
        chunk = VAL[k:k + 32]
        for (sub, seam), (_, inst) in zip(predict(stu, torch.stack([x for x, _ in chunk]),
                                                  [i.shape for _, i in chunk]), chunk):
            fg, truth = sub >= 0.5, objects.seams(inst, NEAR)
            tp, fp, fn = tp + (truth & (seam >= 0.5)).sum(), fp + (~truth & (seam >= 0.5)).sum(), fn + (truth & (seam < 0.5)).sum()
            for t in (0.5, 0.7, 0.8, 0.9, 0.95):
                hit[t] = hit.get(t, 0) + objects.match(objects.cut(fg, seam >= t), inst)
            hit["truth fg, seams 0.5"] = hit.get("truth fg, seams 0.5", 0) + objects.match(objects.cut(inst > 0, seam >= 0.5), inst)
    print(f"seam px at 0.5: precision {tp / max(1, tp + fp):.3f}, recall {tp / max(1, tp + fn):.3f}", flush=True)
    print({t: f"{v}/{len(VAL)}" for t, v in hit.items()}, flush=True)
    sys.exit()

print("bg.student:", val_composites(base), "| real:", val_real(base), flush=True)

def smi():
    # a step rate means nothing without it: composites are built on the CPU
    return subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip() or "?"


# --- train ---------------------------------------------------------------------------

opt = torch.optim.AdamW(stu.parameters(), lr=LR, weight_decay=1e-2)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=max(1, STEPS), pct_start=0.05)
scaler = torch.amp.GradScaler(enabled=amp["enabled"])
rng = np.random.default_rng(0)
t0, tot = time.time(), 0.0
for step, (x, t) in enumerate(util.tmap(batch, range(STEPS), workers=1 if SMOKE else 10), 1):
    stu.train()
    x, t = x.to(dev), t.to(dev).float() / 255
    # flips and right-angle turns only: pixel art augments inside the medium
    if rng.random() < 0.5:
        x, t = x.flip(-1), t.flip(-1)
    k = int(rng.integers(4))
    x, t = x.rot90(k, (-2, -1)), t.rot90(k, (-2, -1))
    with torch.autocast(**amp):
        logit = stu(x)[-1]
    logit = logit.float()
    p = logit.sigmoid()
    # the subject only on real images: with it on composites too, the seam run
    # kept 182 of bg.student's 200/216 f:fg rights (§ 14he) - a pasted sprite's
    # edge is not a drawn one
    real, syn = slice(None, BATCH // 2), slice(BATCH // 2, None)
    ts, ps = t[real, :1], p[real, :1]
    inter = (ps * ts).sum((2, 3))
    loss = F.binary_cross_entropy_with_logits(logit[real, :1], ts) + \
        (1 - (inter + 1) / (ps.sum((2, 3)) + ts.sum((2, 3)) - inter + 1)).mean()
    # the seam only on composites: a real image's seams are unknown, not absent
    tz, pz = t[syn, 1:], p[syn, 1:]
    dice = 1 - (2 * (pz * tz).sum((2, 3)) + 1) / (pz.sum((2, 3)) + tz.sum((2, 3)) + 1)
    loss = loss + F.binary_cross_entropy_with_logits(
        logit[syn, 1:], tz, pos_weight=torch.tensor(SEAM_W, device=dev)) + dice.mean()
    opt.zero_grad()
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    sched.step()
    tot += loss.item()
    if step % 100 == 0 or SMOKE:
        print(f"step {step}/{STEPS}: loss {tot / (100 if not SMOKE else 1):.4f}, "
              f"{(time.time() - t0) / step:.2f}s/step, GPU {smi()}", flush=True)
        tot = 0.0
    if step % EVAL == 0 or step == STEPS:
        stu.eval()
        print(f"  step {step}:", val_composites(stu), "| real:", val_real(stu), flush=True)
        torch.save(stu.state_dict(), OUT / "obj_student.pt")

# --- the owner's decks ------------------------------------------------------------------

stu.eval()
fg = dict(db.execute("SELECT DISTINCT ON (image_id) image_id, value FROM answers"
                     " WHERE task = 'f:fg' ORDER BY image_id, at DESC").fetchall())
right = [i for i, v in fg.items() if v == "right"][:5 if SMOKE else None]
fgp = dict(db.execute("SELECT id, clean_path FROM images WHERE id = ANY(?)", (right,)).fetchall())
kept = {"bg.student": [], "obj student": []}
for i in right:
    m = bg.fg_mask(i)
    for name, model in (("bg.student", base), ("obj student", stu)):
        (sub, _), = predict(model, bg.model_x(fgp[i], SIZE)[None], [m.shape])
        u = (m | (sub < 0.5)).sum()
        kept[name].append((m & (sub < 0.5)).sum() / max(1, u) >= 0.9)
a, b = np.array(kept["bg.student"]), np.array(kept["obj student"])
print(f"f:fg rights at IoU >= 0.9: bg.student {a.sum()}/{len(a)}, obj student {b.sum()}/{len(b)}"
      f" ({(b & ~a).sum()} gained, {(a & ~b).sum()} lost)", flush=True)

rows = db.execute(
    "SELECT c.image_id, i.clean_path, i.was_lossy, s.meta->'grid',"
    " (SELECT a.value FROM answers a WHERE a.image_id = c.image_id AND a.task = 'f:obj' ORDER BY a.at DESC LIMIT 1)"
    " FROM image_facts c JOIN images i ON i.id = c.image_id LEFT JOIN image_side s ON s.image_id = i.id"
    " WHERE c.attr = 'obj:card' AND pad_json(c.value)->>'source' = 'student' ORDER BY c.image_id"
    + (" LIMIT 5" if SMOKE else "")).fetchall()
(OUT / "obj").mkdir(exist_ok=True)
moved = []
for i, path, lossy, grid, ans in rows:
    a = bg.open_rgba(path)
    (sub, seam), = predict(stu, bg.model_x(path, SIZE)[None], [a.shape[:2]])
    lab = np.zeros(a.shape[:2], np.int32)
    for ys, xs in objects.cells(lab.shape, grid):
        p = objects.cut(sub[ys, xs] >= 0.5, seam[ys, xs] >= 0.5)
        lab[ys, xs] = np.where(p > 0, p + lab.max(), 0)
    stored = np.asarray(Image.open(objects._dir() / f"{i}.png")).astype(np.int32)
    if not objects.match(lab, stored):
        moved.append((i, ans))
        Image.fromarray(lab.astype(np.uint16)).save(OUT / "obj" / f"{i}.png")
print(f"obj deck student cards: {len(moved)}/{len(rows)} cuts move -",
      ", ".join(f"{i} {a}" for i, a in moved), flush=True)

# --- rate ----------------------------------------------------------------------------------

mon = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-lms", "500"],
                       stdout=subprocess.PIPE, text=True)
xs = torch.stack([x for x, _ in VAL[:32]])
t1 = time.time()
for _ in range(1 if SMOKE else 20):
    predict(stu, xs, [(SIZE, SIZE)] * len(xs))
rate = (1 if SMOKE else 20) * len(xs) / (time.time() - t1)
mon.terminate()
u = [float(l) for l in mon.stdout.read().split() if l.strip()]
print(f"{rate:.0f} img/s on the model at batch {len(xs)}, GPU {np.mean(u[2:] or u or [0]):.0f}%", flush=True)
torch.save(stu.state_dict(), OUT / "obj_student.pt")
