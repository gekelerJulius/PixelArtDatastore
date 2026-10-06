"""Entry 118's instance model: Mask2Former (Swin-tiny, COCO instance weights)
fine-tuned on `objects_bank`'s exact composites to two classes, "object" and
"text": lettering standing on the backdrop is not an object (entry 126), and
a class of its own leaves it out of the cut in the same forward pass.

The seam channel on bg.student failed twice: its head marked drawn edges, not
object borders (precision 0.196), because telling where one object ends takes
knowing what the objects are (§ 14he). A query-based instance model answers
"which pixels are one thing" directly, and the alpha composites label that
exactly. Real images have no instance labels, so they are not trained on; the
student's mask is kept as the subject in the `split` decode for that reason.

The first run (40k steps, stopped at 20k) learned the composites, 382/500, but
not real images: on the deck it took a real sheet's flat backdrop for an object
and moved 33 of 78 rights (§ 14he). `--init=` fine-tunes from those weights
with real images in every batch. Their ToonOut mask has no instances, but it
does say which pixels no object may claim, so the loss there is BCE + dice of
the instances' union (noisy-or of class prob x mask prob over the queries)
against it. And ToonOut's backdrop is a real one: a third of composites are
laid on a subject-free rectangle cut from a training real image, in place of
a flat, checker or scene backdrop.

    ./gpu-job.sh obj-m2f .venv/bin/python probes/objects_m2f.py [steps]
    ./gpu-job.sh obj-m2f-real .venv/bin/python probes/objects_m2f.py 8000 --init=scratchpad/obj_m2f/step20000.pt
    PAD_DEVICE=cpu .venv/bin/python probes/objects_m2f.py --smoke     # every code path
    .venv/bin/python probes/objects_m2f.py --load=PATH                # decks only
    .venv/bin/python probes/objects_m2f.py --load=PATH --deck         # the owner's deck only
    .venv/bin/python probes/objects_m2f.py --load=PATH --deal=N       # N fresh cards cut by it, to /label?q=obj
    .venv/bin/python probes/objects_m2f.py --load=PATH --deal=N --deck=m2f2   # a new model's uniform deck
    .venv/bin/python probes/objects_m2f.py --load=PATH --deal=N --hard        # the N it is least sure of of 4N
    ./gpu-job.sh obj-m2f-cards3 .venv/bin/python probes/objects_m2f.py 8000 --cards --queries=200 --init=PATH
    .venv/bin/python probes/objects_m2f.py --load=PATH --montage      # GIF montages: whole sheet vs per frame
    .venv/bin/python probes/objects_m2f.py --load=PATH --tiles        # the m2f deck: what overlapping tiles add

Yardsticks: the 500 held-out composites (bg.student's islands 180/500, a
perfect seam head 425), decoded as the model's own instances (`m2f`) and as
the student's pieces parted by them (`split`); subject IoU of the instances'
union on bg_distill's held-out real images; at the end, which of the obj
deck's 100 student cards move (stored 78 right) and img/s beside nvidia-smi.
"""
import functools, json, string, subprocess, sys, time
from pathlib import Path

import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "probes")
import torch
import torch.nn.functional as F
from PIL import Image

from pad import bg, objects, util
import objects_bank
from objects_bank import SMOKE, SIZE, VAL, HELD, REAL, T, N_REAL, real_paths, composite, db

LOAD = next((a[7:] for a in sys.argv if a.startswith("--load=")), None)
INIT = next((a[7:] for a in sys.argv if a.startswith("--init=")), None)
args = [a for a in sys.argv[1:] if not a.startswith("--")]
STEPS = 0 if LOAD else 4 if SMOKE else int(args[0]) if args else 40_000
BATCH = 2 if SMOKE else 4        # 8 ran out of the card's 12 GB on its first step
EVAL = 2 if SMOKE else 2_000 if INIT else 4_000
LR = 5e-5 if INIT else 1e-4
UNION = 5.0         # the union loss's weight: Mask2Former's own mask and dice weights are 5
REPO = "facebook/mask2former-swin-tiny-coco-instance"
DECK = "--deck" in sys.argv
CARDS = "--cards" in sys.argv
MONTAGE = "--montage" in sys.argv
TILES = "--tiles" in sys.argv
DENSE = 40      # with --tiles: pieces in the whole cut before a sheet is tiled
HARD = "--hard" in sys.argv     # with --deal: the cards the model is least sure of
# with --deal: the deck's tag. A new model's uniform deck gets its own, so its rate is its own
DECK_TAG = next((a[7:] for a in sys.argv if a.startswith("--deck=")), "hard" if HARD else "m2f")
DEAL = int(next((a[7:] for a in sys.argv if a.startswith("--deal=")), 0))   # with --load: deal N cards cut by the model
SHARE = float(next((a[8:] for a in sys.argv if a.startswith("--share=")), 0.2))     # with --load: only the deck, which the CPU reads in minutes
# a --load writes its deck cuts beside the weights it read, so no run's cuts overwrite another's
OUT = Path(LOAD).with_suffix("") / f"share{SHARE}" if LOAD else Path("scratchpad/obj_m2f_cards" if CARDS else "scratchpad/obj_m2f_real" if INIT else "scratchpad/obj_m2f")
OUT.mkdir(parents=True, exist_ok=True)
dev = util.device()
amp = dict(device_type=str(dev).split(":")[0], dtype=torch.bfloat16, enabled=str(dev).startswith("cuda"))
torch.set_float32_matmul_precision("high")   # TF32 for what autocast leaves in fp32 (the union loss)

from transformers import Mask2FormerForUniversalSegmentation
QK = ("model.transformer_module.queries_embedder.weight", "model.transformer_module.queries_features.weight")
SD = torch.load(LOAD or INIT, map_location="cpu") if LOAD or INIT else None
# a scene with more objects than queries is not trained on, and cut it leaves
# the rest dark: the COCO head's 100 were all 9 of the m2f deck's MISSED
# (--queries=200). A loaded model keeps the count it was trained with
QUERIES = len(SD[QK[0]]) if LOAD else int(next((a[10:] for a in sys.argv if a.startswith("--queries=")), 100))
# text is the second class (entry 126). A one-class checkpoint gains its row
# between object and no-object as a copy of the object row 4 logits down, so
# at step 0 nothing is text and the object cut is the checkpoint's own
LABELS = len(SD["class_predictor.bias"]) - 1 if LOAD else 2
if SD is not None and len(SD["class_predictor.bias"]) - 1 < LABELS:
    w, b, e = SD["class_predictor.weight"], SD["class_predictor.bias"], SD["criterion.empty_weight"]
    SD["class_predictor.weight"] = torch.cat([w[:1], w[:1], w[1:]])
    SD["class_predictor.bias"] = torch.cat([b[:1], b[:1] - 4, b[1:]])
    SD["criterion.empty_weight"] = torch.cat([e[:1], e[:1], e[1:]])
NAMES = ["object", "text"][:LABELS]
m2f = Mask2FormerForUniversalSegmentation.from_pretrained(
    REPO, num_labels=LABELS, id2label=dict(enumerate(NAMES)), label2id={n: k for k, n in enumerate(NAMES)},
    num_queries=QUERIES, ignore_mismatched_sizes=True).to(dev)
if SD is not None:
    for k in QK:
        # new queries start random at the trained ones' scale. Near-copies of
        # trained ones (noise 0.01 sd) cut the same object twice: held cards
        # 23 -> 10 of 30 before a step, against 22 random
        old = SD[k]
        if len(old) < QUERIES:
            SD[k] = torch.cat([old, old.std() * torch.randn(QUERIES - len(old), old.shape[1])])
    m2f.load_state_dict(SD)
base = bg.student()


def masks(inst, txt=frozenset()):
    """((n, SIZE, SIZE) float instance masks at the input's size, NEAREST,
    (n,) classes, 1 for the ids in `txt`), or None."""
    big = np.asarray(Image.fromarray(inst.astype(np.int32)).resize((SIZE, SIZE), Image.NEAREST))
    ks = [k for k in np.unique(big) if k]
    return (torch.from_numpy(np.stack([big == k for k in ks]).astype(np.float32)),
            torch.tensor([int(k in txt) for k in ks])) if ks else None


def backdrop(rng):
    """A subject-free rectangle of a training real image, or None: the best
    of 64 random boxes that miss ToonOut's mask (dilated 2 px) by an
    integral image, from the first of 8 images that has one (46 of 200 do;
    they are mostly flat or gradient). 32 px is the least a layout tiles from
    without the tile repeat being the picture."""
    for _ in range(8):
        b = _backdrop(rng)
        if b is not None:
            return b


def _backdrop(rng):
    from scipy import ndimage
    k = int(rng.integers(N_REAL))
    a = bg.open_rgba(real_paths[int(REAL[k])])[..., :3]
    H, W = a.shape[:2]
    t = np.asarray(Image.fromarray(np.asarray(T[k])).resize((W, H), Image.NEAREST)) >= 128
    ii = np.pad(ndimage.binary_dilation(t, iterations=2).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best, area = None, 32 * 32 - 1
    for _ in range(64):
        y0, y1 = np.sort(rng.integers(0, H + 1, 2))
        x0, x1 = np.sort(rng.integers(0, W + 1, 2))
        if (y1 - y0) * (x1 - x0) > area and y1 - y0 >= 32 and x1 - x0 >= 32 \
                and ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0] == 0:
            best, area = a[y0:y1, x0:x1], (y1 - y0) * (x1 - x0)
    return best


def batch(step):
    rng = np.random.default_rng(step)
    xs, ms = [], []
    while len(xs) < (BATCH // 2 if CARDS else BATCH):
        x, inst = composite(rng, 0, backdrop(rng) if INIT and rng.random() < 1 / 3 else None)
        m = masks(inst)
        if m is not None and len(m[0]) <= QUERIES:
            xs.append(x)
            ms.append(m)
    if not INIT:
        return torch.stack(xs), ms, None, None
    ks = rng.integers(N_REAL, size=BATCH)
    rx = torch.stack([bg.model_x(real_paths[int(REAL[k])], SIZE) for k in ks])
    rt = torch.from_numpy(np.stack([T[k] for k in ks]).astype(np.float32) / 255)[:, None]
    if not CARDS:
        return torch.stack(xs), ms, rx, rt, None, None
    cs = [card_sample(rng) for _ in range(BATCH)]
    return torch.stack(xs), ms, rx, rt, torch.stack([c for c, _ in cs]), [m for _, m in cs]


# --- the owner's graded cards --------------------------------------------------------------

def _right(where):
    return [(i, p) for i, p, a in db.execute(
        "SELECT c.image_id, i.clean_path,"
        " (SELECT a.value FROM answers a WHERE a.image_id = c.image_id AND a.task = 'f:obj' ORDER BY a.at DESC LIMIT 1)"
        " FROM image_facts c JOIN images i ON i.id = c.image_id"
        f" WHERE c.attr = 'obj:card' AND pad_json(c.value)->>'source' = 'student' AND {where} ORDER BY 1").fetchall()
        if a == "right"]


# the training decks' rights (islands' cuts and the model's own) are real
# images with exact instances; an eighth
# is held out to say whether the model reproduces a cut it never saw
RIGHT = _right("(pad_json(c.value)->>'deck' IN ('train', 'hard', 'tiles') OR pad_json(c.value)->>'deck' LIKE 'm2f%')") \
    if CARDS or LOAD else []
# graded wrongs whose right cut is plain from the wrong one, written by hand
# and checked by eye (`objects._dir() / "fixed"`), 14 of the m2f deck's 49:
# 7 splits as one piece (hair, a held sword, a leaf parted from the bearer)
# and 6629506 as its two panels, 2 montages cut per cell (`by_cell`), and 4
# MISSED sheets as `tiles` cut them - failures a right cannot teach, since
# no right holds such a piece to keep whole or a sheet past the queries
FIXED = objects._dir() / "fixed"
# a fix is a label when the owner's last answer is "right" (joined on the card,
# then graded: 48 of the m2f2 and hard decks, a figure's hat, hair or clothes
# parted from it) or came before the fix (written by hand after grading). A
# join answered wrong afterwards is still wrong: 11 were
_fix = {int(f.stem): f.stat().st_mtime for f in FIXED.glob("*.png")}
RIGHT += [(i, p) for i, p, a, at in db.execute(
    "SELECT i.id, i.clean_path, a.value, extract(epoch FROM a.at)::float8 FROM images i LEFT JOIN LATERAL"
    " (SELECT value, at FROM answers WHERE image_id = i.id AND task = 'f:obj' ORDER BY at DESC LIMIT 1) a ON true"
    " WHERE i.id = ANY(?) ORDER BY 1", (list(_fix),)).fetchall()
    if a != "right" and (at is None or at < _fix[i])] if CARDS or LOAD else []
TRAIN_C = [r for r in RIGHT if r[0] % 8][:8 if SMOKE else None]
# OCR boxes on the graded cards in label pixels (`probes/objects_text.py`):
# where the cards' lettering is, which the cut coloured as objects
_tf = objects._dir() / "text.json"
TEXTBOX = json.loads(_tf.read_text()) if _tf.exists() and (CARDS or LOAD) else {}
# its false hits, by eye over all 237 cards with text pieces (2026-10-05):
# 20 where whole sprites, panels or blobs fell inside a box - feet, sprite rows,
# flames, hearts, jars, a cactus. Dropped whole: their real lettering stays an object
TEXTBOX = {k: v for k, v in TEXTBOX.items() if int(k) not in {
    168140, 3174639, 3186221, 3196652, 3221216, 3222247, 3474171, 5753735, 5813187,
    6070225, 7122608, 7157536, 7415015, 7553225, 8158813, 8276093, 8545671, 9055625,
    11498611, 14311806}}
# a fixed wrong is the failure itself, one in ~80 cards: drawn 4x as often
TRAIN_C += [r for r in TRAIN_C if (FIXED / f"{r[0]}.png").exists()] * 3
HELD_C = [r for r in RIGHT if not r[0] % 8][:4 if SMOKE else None]
# held cards whose label no candidate model cut: m2f2, hard and tiles were
# dealt as cards2 cut them, so a right there is cards2's own output and its
# 133/170 against cards3's 117 measured the label - 81 vs 80 on the rest
FAIR_C = {i for i, d in db.execute(
    "SELECT image_id, pad_json(value)->>'deck' FROM image_facts WHERE attr = 'obj:card' AND image_id = ANY(?)",
    ([i for i, _ in HELD_C],)).fetchall() if d in ("train", "m2f")} if HELD_C else set()


def text_of(i, lab):
    """(`lab` without its text pieces, text instances): a piece is text when
    half its pixels lie inside the card's OCR boxes, and the text pieces of
    one box are one instance. Lettering drawn on a sprite (a shirt's logo) is
    under half of that sprite, so the sprite keeps it whole - the instance
    decides, never the pixel, so no sprite gets a hole (entry 126)."""
    polys = TEXTBOX.get(str(i))
    if not polys:
        return lab, np.zeros_like(lab)
    from PIL import ImageDraw
    bx = Image.new("I", (lab.shape[1], lab.shape[0]))
    for k, b in enumerate(polys, 1):
        ImageDraw.Draw(bx).polygon([tuple(p) for p in b], fill=k)
    bx = np.asarray(bx).astype(np.int64)
    n, nb = int(lab.max()) + 1, len(polys) + 1
    hit = np.bincount((lab * nb + bx).ravel(), minlength=n * nb).reshape(n, nb)
    txt = hit[:, 1:].sum(1) * 2 >= np.maximum(hit.sum(1), 1)
    txt[0] = False
    box = hit[:, 1:].argmax(1) + 1
    return np.where(txt[lab], 0, lab), np.where(txt[lab], box[lab], 0)


@functools.cache
def card(i, path):
    """(RGBA, label, text instances) on the native grid: an upscaled file
    goes down by its exact scale, so every crop and layout below is whole
    pixels. The label holds no text: laid on a sheet or cut out, a card's
    lettering is backdrop, and only a crop keeps it as text."""
    from pad import features
    a = bg.open_rgba(path)
    f = FIXED / f"{i}.png"
    lab, tl = text_of(i, np.asarray(Image.open(f if f.exists() else objects._dir() / f"{i}.png")).astype(np.int32))
    k = features.pixel_scale(a)
    return a[::k, ::k], lab[::k, ::k], tl[::k, ::k]


def card_sample(rng):
    """(model input, labels) built from a right card. The 61 wrongs of the
    training deck were ~25 panels, tiles, frames and screenshots kept as one
    subject and ~20 touching neighbours blobbed, so beside a plain grid-aligned
    crop the cards are laid out as a sheet of cards - each card's own backdrop
    now a tile that is backdrop, with `compose`'s panels round some - and their
    pieces are cut out and laid touching on a real backdrop. Colour moves
    only by channel order and inversion, which keep the palette a palette."""
    while True:
        r, txt = rng.random(), set()
        if r < 0.1:
            im, inst = closeup(rng)
        elif r < 0.38:
            a, lab, tl = card(*TRAIN_C[rng.integers(len(TRAIN_C))])
            H, W = lab.shape
            h, w = (int(rng.integers(max(8, s * 2 // 5), s + 1)) if rng.random() < 0.7 else s for s in (H, W))
            y, x = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
            im, inst = objects.compose([a[y:y + h, x:x + w]], rng, backdrop(rng) if rng.random() < 0.3 else None,
                                       parts=[objects._renumber(lab[y:y + h, x:x + w])])
            t = tl[y:y + h, x:x + w]
            if t.any():
                # one sprite is laid at its margin unscaled, so the crop's text sits there too
                t = np.pad(t, (inst.shape[0] - h) // 2)
                top = inst.max()
                inst = np.where(t > 0, t + top, inst)
                txt = {int(k) + top for k in np.unique(t) if k}
        elif r < 0.7:
            got = [card(*SMALL[j]) for j in style(rng, len(SMALL), NB_SMALL, int(rng.choice([2, 3, 4, 4, 6, 9])))]
            im, inst = objects.compose([g[0] for g in got], rng, backdrop(rng) if rng.random() < 0.3 else None,
                                       parts=[g[1] for g in got], panel=0.3, sheet=0.3)
        else:
            from scipy import ndimage
            spr = []
            for j in style(rng, len(TRAIN_C), NB_TRAIN, int(rng.integers(1, 4))):
                a, lab, _ = card(*TRAIN_C[j])
                for k, sl in enumerate(ndimage.find_objects(lab), 1):
                    if sl is not None and max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) <= 256:
                        s = a[sl].copy()
                        s[..., 3] = np.where(lab[sl] == k, s[..., 3], 0)
                        spr.append(s)
            if not spr:
                continue
            spr = [spr[j] for j in rng.permutation(len(spr))[:int(rng.integers(2, 10))]]
            im, inst = objects.compose(spr, rng, backdrop(rng) if rng.random() < 0.6 else None, panel=0.15, sheet=0.3)
        if rng.random() < TEXT_P:
            im, inst, more = lettering(rng, im, inst)
            txt |= more
        if not inst.any() or inst.max() > QUERIES or max(inst.shape) > 2048:
            continue
        x = np.asarray(im)[..., rng.permutation(3)]
        if rng.random() < 0.1:
            x = 255 - x
        m = masks(inst, txt)
        if m is not None:
            return bg.model_x(Image.fromarray(np.ascontiguousarray(x)), SIZE), m


# a sheet of cards is laid out from the ones a sheet can hold
SMALL = [r for r in TRAIN_C if max(card(*r)[1].shape) <= 256] if CARDS else []
# objects that share a sheet share a style (`objects_bank.neighbours`): of
# ~700 cards a card's 8 nearest are the closest the deck holds
NB_TRAIN = objects_bank.neighbours([i for i, _ in TRAIN_C], 8) if CARDS and not SMOKE else None
NB_SMALL = objects_bank.neighbours([i for i, _ in SMALL], 8) if CARDS and not SMOKE else None


TEXT_P = 0.3     # card samples given pixel-font lettering
FONTS = sorted((objects._dir() / "fonts").glob("*.ttf"))     # OFL pixel fonts from google/fonts
WORDS = ["HP", "MP", "LV", "EXP", "Idle", "Walk", "Run", "Jump", "Attack", "Hurt", "Dead", "Climb",
         "GAME OVER", "PRESS START", "SCORE", "LEVEL", "Frame", "Sprite sheet", "by", "Credits",
         "Items", "Weapons", "Tiles", "Enemies", "Boss", "v1.0", "Free", "x2", "NEW!"]


def lettering(rng, im, inst):
    """(image, labels, text ids): 1-3 lines in a pixel font at an integer
    scale. On the backdrop a line is one text instance; one in four is drawn
    inside a sprite and stays that sprite's (a shirt's logo, the robot's
    "R"), so the class is learnt from where letters stand as well as from
    their shapes."""
    from PIL import ImageDraw, ImageFont
    rgb, inst, txt = np.asarray(im.convert("RGB")).copy(), inst.copy(), set()
    H, W = inst.shape
    for _ in range(int(rng.integers(1, 4))):
        s = (str(rng.choice(WORDS)) if rng.random() < 0.5 else
             "".join(rng.choice(list(string.ascii_letters + string.digits + "    .:!?-@"), int(rng.integers(2, 16)))))
        s = s.upper() if rng.random() < 0.3 else s
        f = ImageFont.truetype(str(FONTS[rng.integers(len(FONTS))]), int(rng.choice([8, 8, 10, 12, 16, 24])))
        l, t, r_, b = f.getbbox(s)
        if r_ <= l or b <= t:
            continue
        g = Image.new("1", (r_, b))
        d = ImageDraw.Draw(g)
        d.fontmode = "1"     # no antialiasing: letters made of whole pixels
        d.text((0, 0), s, font=f, fill=1)
        k = int(rng.choice([1, 1, 2, 3]))
        g = np.asarray(g)[t:, l:].repeat(k, 0).repeat(k, 1)
        h, w = g.shape
        if not g.any() or h >= H or w >= W:
            continue
        logo = rng.random() < 0.25 and inst.any()
        for _ in range(20):
            y, x = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
            u = inst[y:y + h, x:x + w][g]
            if (u.min() > 0 and (u == u[0]).all()) if logo else not inst[y:y + h, x:x + w].any():
                break
        else:
            continue
        c = rng.integers(0, 256, 3)
        if abs(c.mean() - rgb[y:y + h, x:x + w].mean()) < 64:
            c = 255 - c       # letters nobody could read are not text to anyone
        rgb[y:y + h, x:x + w][g] = c
        if not logo:
            top = inst.max() + 1
            inst[y:y + h, x:x + w][g] = top
            txt.add(int(top))
    return Image.fromarray(rgb), inst, txt


def style(rng, n, nb, k):
    """`k` row indices of `n`: mostly one row and its style neighbours."""
    j = int(rng.integers(n))
    pool = [j] + [int(c) for c in nb[j] if c >= 0] if nb is not None and rng.random() < objects_bank.STYLE else []
    return [pool[rng.integers(len(pool))] if pool else int(rng.integers(n)) for _ in range(k)]


def closeup(rng):
    """(RGB, labels) of one alpha sprite crossing the frame on a backdrop
    that hugs it. 8 of the m2f deck's 49 wrongs were full-bleed close-ups -
    a portrait, a dragon's head, a reindeer - whose flat or striped backdrop
    was coloured with the subject: no training layout ever put a sprite
    against the frame, so a backdrop round a frame-filling subject was never
    backdrop. The crop cuts the sprite on some sides and leaves backdrop on
    others, and the sprite stays one object however the crop parts it."""
    spr = objects_bank.SPR[0]
    while True:
        s = objects_bank.sprite(spr[rng.integers(len(spr))][1])
        if s is None or s[1].max() != 1 or min(s[0].shape[:2]) < 16:
            continue
        a = s[0]
        H, W = a.shape[:2]
        p = [int(rng.integers(0, max(1, d // 4) + 1)) for d in (H, H, W, W)]
        a = np.pad(a, ((p[0], p[1]), (p[2], p[3]), (0, 0)))
        H, W = a.shape[:2]
        h, w = (int(rng.integers(d * 11 // 20, d + 1)) for d in (H, W))
        y, x = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
        a = a[y:y + h, x:x + w]
        on = a[..., 3] > 0
        if on.mean() < 0.3:
            continue
        b = backdrop(rng) if rng.random() < 0.3 else None
        if b is not None:
            rgb = np.tile(b, (-(-h // b.shape[0]), -(-w // b.shape[1]), 1))[:h, :w].astype(np.float32)
        elif rng.random() < 0.5:
            # two-colour patterns: the m2f2 and hard decks' MASK cards stood on a
            # checkerboard (391555), polka rows (12724911), a diagonal split
            # (11498611) and a dithered gradient (12491054)
            yy, xx = np.mgrid[:h, :w]
            c = rng.integers(0, 256, (2, 3))
            n = int(rng.integers(2, max(3, min(h, w) // 4)))
            kind = rng.integers(4)
            idx = ((yy // n + xx // n) % 2 if kind == 0 else
                   (yy % (2 * n) - n) ** 2 + (xx % (2 * n) - n) ** 2 < (0.6 * n) ** 2 if kind == 1 else
                   xx / w + (yy / h if rng.random() < 0.5 else 1 - yy / h) > rng.uniform(0.6, 1.4) if kind == 2 else
                   yy * 16 / h > np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])[yy % 4, xx % 4])
            rgb = c[idx.astype(int)].astype(np.float32)
        else:
            c = rng.integers(0, 256, (int(rng.choice([1, 2, 6])), 3))
            # flat, two halves (the reindeer's green over red) or bands (the portrait's stripes)
            rows = np.arange(h) * len(c) // h if rng.random() < 0.5 else \
                (np.arange(h) // int(rng.integers(1, max(2, h // 6)))) % len(c)
            rgb = c[rows][:, None].repeat(w, 1).astype(np.float32)
        al = a[..., 3:] / 255.0
        rgb = rgb * (1 - al) + a[..., :3] * al
        return Image.fromarray(rgb.astype(np.uint8)), objects.pieces(on).clip(max=1).astype(np.int32)


def val_cards(model):
    """Held-out rights the model's own cut, and the student's subject parted
    by it, reproduce - their text pieces left out, since text is not an
    object - and (text instances the cut colours as an object, all of them):
    entry 126's yardstick, a covered half counting as coloured."""
    own = fl = tx = tn = fair = 0
    for i, path in HELD_C:
        f = objects._fixed(i) if objects._fixed(i).exists() else objects._dir() / f"{i}.png"
        stored, tl = text_of(i, np.asarray(Image.open(f)).astype(np.int32))
        x = bg.model_x(path, SIZE)[None]
        (p, ml), = predict(model, x)
        fg, = student_fg(x, [stored.shape])
        inst = instances(p, ml, stored.shape)
        ok = objects.match(inst, stored)
        own, fair = own + ok, fair + ok * (i in FAIR_C)
        fl += objects.match(fill(fg, p, ml), stored)
        for k in np.unique(tl)[1:]:
            tx += (inst[tl == k] > 0).mean() >= 0.5
            tn += 1
    return own, fl, int(tx), tn, int(fair)


def union_loss(o, t):
    """BCE + dice of the instances' union against the real mask: no query may
    claim backdrop, and together they must cover the subject."""
    # anything but no-object: ToonOut's subject takes lettering in with the art
    p = 1 - o.class_queries_logits.float().softmax(-1)[..., -1]
    m = o.masks_queries_logits.float().sigmoid()
    u = 1 - torch.exp(torch.log1p(-(p[..., None, None] * m).clamp(max=1 - 1e-6)).sum(1))
    t = F.interpolate(t, size=u.shape[-2:], mode="area")[:, 0]
    u = u.clamp(1e-6, 1 - 1e-6)
    bce = F.binary_cross_entropy(u, t)
    dice = 1 - (2 * (u * t).sum((1, 2)) + 1) / (u.sum((1, 2)) + t.sum((1, 2)) + 1)
    return bce + dice.mean()


# --- decode -----------------------------------------------------------------------

def predict(model, xs):
    """(object probability per query, mask logits per query at 128) per image."""
    with torch.no_grad(), torch.autocast(**amp):
        o = model(pixel_values=xs.to(dev))
    p = o.class_queries_logits.float().softmax(-1)[..., 0]
    return list(zip(p, o.masks_queries_logits.float()))


def _grid(m, shape):
    """Kept masks on `shape`, capped at SIZE per axis, and the index arrays that
    take a label from that grid up to `shape` (NEAREST). Every kept query at a
    big sheet's native size was one 5.6 GB tensor at 200 queries, which OOMed
    cards4's --deck; past SIZE the area resize only repeated pixels anyway."""
    g = (min(shape[0], SIZE), min(shape[1], SIZE))
    m = F.interpolate(F.interpolate(m[None], size=(SIZE, SIZE), mode="bilinear"), size=g, mode="area")[0]
    return m, np.ix_(np.arange(shape[0]) * g[0] // shape[0], np.arange(shape[1]) * g[1] // shape[1])


def instances(p, ml, shape, thr=0.5):
    """The model's own cut on the native grid: queries scored as Mask2Former's
    instance post-process does (class prob x mean mask prob inside the mask),
    each pixel to the kept query that claims it most."""
    m = ml.sigmoid()
    s = p * ((m * (m > 0.5)).sum((1, 2)) / (m > 0.5).sum((1, 2)).clamp(min=1))
    keep = s >= thr
    lab = np.zeros(shape, np.int32)
    if not keep.any():
        return lab
    # bilinear up to the input as bg.student does, then area to the grid
    m, up = _grid(m[keep], shape)
    w = m * s[keep][:, None, None]
    best = w.argmax(0)
    on = m.gather(0, best[None])[0] >= 0.5
    lab = np.where(on.cpu().numpy(), best.cpu().numpy() + 1, 0)
    return objects._renumber(lab[up])


def fill(fg, p, ml, thr=0.5):
    """The student's subject, each pixel to the kept query that claims it most:
    the outline is the one f:fg measured (real IoU 0.941 against the model's
    own 0.841 at step 4,000), and only the parting is the model's."""
    m = ml.sigmoid()
    s = p * ((m * (m > 0.5)).sum((1, 2)) / (m > 0.5).sum((1, 2)).clamp(min=1))
    keep = s >= thr
    if not keep.any():
        return objects.pieces(fg, bridge=None)
    m, up = _grid(m[keep], fg.shape)
    best = (m * s[keep][:, None, None]).argmax(0).cpu().numpy()[up]
    return objects._renumber(np.where(fg, best + 1, 0))


def split(stored, inst, share=0.2, inside=0.6):
    """`stored` pieces, each parted where two or more of `inst`'s objects hold
    `share` of it and lie mostly inside it: the model only parts, so the
    student's subject, which f:fg measured, stays the subject (as SAM 3's
    split did, § 14he)."""
    from scipy import ndimage
    out, n = np.zeros_like(stored), 0
    for k in range(1, stored.max() + 1):
        P = stored == k
        ks = [j for j in np.unique(inst[P]) if j and (inst[P] == j).sum() >= share * P.sum()
              and (inst[P] == j).sum() >= inside * (inst == j).sum()]
        if len(ks) < 2:
            n += 1
            out[P] = n
            continue
        held = np.where(P & np.isin(inst, ks), inst, 0)
        iy, ix = ndimage.distance_transform_edt(held == 0, return_indices=True)[1]
        for j in ks:
            n += 1
            out[P & (held[iy, ix] == j)] = n
    return objects._renumber(out)


def zoom(model, path, stored, share=SHARE, least=64):
    """`stored` with each piece parted by the model run on that piece alone,
    its box enlarged to the input: on a sheet the whole image at 512 leaves a
    sprite a few px, and the model merged or dropped them (step 4,000 broke
    ~10 sheet rights), while on one piece it sees one object. A piece under
    `least` px is left alone."""
    from scipy import ndimage
    im = Image.open(path).convert("RGB")
    H, W = stored.shape
    if im.size != (W, H):           # the stored cut is on the native grid; a capped file is not
        im = im.resize((W, H), Image.NEAREST)
    jobs = []
    for k, sl in enumerate(ndimage.find_objects(stored), 1):
        if sl is None or (stored[sl] == k).sum() < least:
            continue
        y0, y1 = max(0, sl[0].start - 4), min(H, sl[0].stop + 4)
        x0, x1 = max(0, sl[1].start - 4), min(W, sl[1].stop + 4)
        jobs.append((k, y0, y1, x0, x1))
    out, n = np.zeros_like(stored), 0
    parted = {}
    for c in range(0, len(jobs), 16):
        chunk = jobs[c:c + 16]
        xs = torch.stack([bg.model_x(im.crop((x0, y0, x1, y1)), SIZE) for _, y0, y1, x0, x1 in chunk])
        for (k, y0, y1, x0, x1), (p, ml) in zip(chunk, predict(model, xs)):
            inst = instances(p, ml, (y1 - y0, x1 - x0))
            sub = split((stored[y0:y1, x0:x1] == k).astype(np.int32), inst, share)
            if sub.max() >= 2:
                parted[k] = (y0, y1, x0, x1, sub)
    for k in range(1, stored.max() + 1):
        if k in parted:
            y0, y1, x0, x1, sub = parted[k]
            for j in range(1, sub.max() + 1):
                n += 1
                out[y0:y1, x0:x1][sub == j] = n
        else:
            n += 1
            out[stored == k] = n
    return objects._renumber(out)


def student_fg(xs, shapes):
    with torch.no_grad(), torch.autocast(**amp):
        pr = base(xs.to(dev))[-1].float().sigmoid()
    return [F.interpolate(p[None], size=s, mode="area")[0, 0].cpu().numpy() >= 0.5 for p, s in zip(pr, shapes)]


def val_composites(model, thrs=(0.5,)):
    hit = {}
    for k in range(0, len(VAL), 16):
        chunk = VAL[k:k + 16]
        xs = torch.stack([x for x, _ in chunk])
        shapes = [i.shape for _, i in chunk]
        for (p, ml), fg, (_, inst) in zip(predict(model, xs), student_fg(xs, shapes), chunk):
            isl = objects.pieces(fg, bridge=None)
            hit["islands"] = hit.get("islands", 0) + objects.match(isl, inst)
            for t in thrs:
                own = instances(p, ml, inst.shape, t)
                hit[f"m2f@{t}"] = hit.get(f"m2f@{t}", 0) + objects.match(own, inst)
                hit[f"split@{t}"] = hit.get(f"split@{t}", 0) + objects.match(split(isl, own), inst)
                hit[f"fill@{t}"] = hit.get(f"fill@{t}", 0) + objects.match(fill(fg, p, ml, t), inst)
    return {k: f"{v}/{len(VAL)}" for k, v in hit.items()}


def val_real(model):
    ious = []
    for k in HELD:
        (p, ml), = predict(model, bg.model_x(real_paths[int(REAL[k])], SIZE)[None])
        t, q = T[k] >= 128, instances(p, ml, (SIZE, SIZE)) > 0
        ious.append((t & q).sum() / (t | q).sum() if (t | q).any() else 1.0)
    return float(np.median(ious)), float(np.mean(np.array(ious) >= 0.9))


def real_str(r):
    return f"union median IoU {r[0]:.3f}, >= 0.9 {r[1]:.0%}"


def smi():
    return subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip() or "?"


# --- train -----------------------------------------------------------------------------

if STEPS:
    bb = [p for n, p in m2f.named_parameters() if ".encoder." in n and "pixel_level_module" in n]
    ids = {id(p) for p in bb}
    rest = [p for p in m2f.parameters() if id(p) not in ids]
    # the backbone at a tenth of the rate, as Mask2Former's own recipe trains it
    opt = torch.optim.AdamW([{"params": bb, "lr": LR / 10}, {"params": rest, "lr": LR}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [LR / 10, LR], total_steps=STEPS, pct_start=0.03)
    rng = np.random.default_rng(0)
    t0, tot, utot, ctot, best, oom = time.time(), 0.0, 0.0, 0.0, -1, 0
    print(f"{len(bb)} backbone tensors at lr {LR / 10}, {len(rest)} at {LR}", flush=True)
    for step, (x, ms, rx, rt, cx, cms) in enumerate(util.tmap(batch, range(STEPS), workers=1 if SMOKE else 10), 1):
        m2f.train()
        # flips and right-angle turns only: pixel art augments inside the medium
        k, fl = int(rng.integers(4)), rng.random() < 0.5
        aug = lambda t: (t.flip(-1) if fl else t).rot90(k, (-2, -1))
        x, ms = aug(x).to(dev), [(aug(m).to(dev), c.to(dev)) for m, c in ms]
        opt.zero_grad()
        try:
            with torch.autocast(**amp):
                loss = m2f(pixel_values=x, mask_labels=[m for m, _ in ms], class_labels=[c for _, c in ms]).loss
            loss.backward()
            if rx is not None:
                # its own backward, so the two halves' graphs never share the card
                with torch.autocast(**amp):
                    o = m2f(pixel_values=aug(rx).to(dev))
                ul = union_loss(o, aug(rt).to(dev))      # in fp32: BCE refuses autocast
                (UNION * ul).backward()
                utot += ul.item()
            if cx is not None:
                with torch.autocast(**amp):
                    cl = m2f(pixel_values=aug(cx).to(dev), mask_labels=[aug(m).to(dev) for m, _ in cms],
                             class_labels=[c.to(dev) for _, c in cms]).loss
                cl.backward()
                ctot += cl.item()
        except torch.OutOfMemoryError:
            # a batch of crowded sheets: skipped and counted, not hours of run lost
            oom += 1
            del x, ms
            opt.zero_grad()
            torch.cuda.empty_cache()
            continue
        torch.nn.utils.clip_grad_norm_(m2f.parameters(), 1.0)
        opt.step()
        sched.step()
        tot += loss.item()
        if step % 100 == 0 or SMOKE:
            print(f"step {step}/{STEPS}: loss {tot / (1 if SMOKE else 100):.3f}, "
                  f"union {utot / (1 if SMOKE else 100):.3f}, cards {ctot / (1 if SMOKE else 100):.3f}, "
                  f"{(time.time() - t0) / step:.2f}s/step, GPU {smi()}, {oom} batches skipped", flush=True)
            tot = utot = ctot = 0.0
        if step % EVAL == 0 or step == STEPS:
            m2f.eval()
            v, r = val_composites(m2f), val_real(m2f)
            c = val_cards(m2f) if CARDS else None
            print(f"  step {step}:", v, "| real:", real_str(r),
                  f"| held cards m2f {c[0]}/{len(HELD_C)} (fair {c[4]}/{len(FAIR_C)}), fill {c[1]}/{len(HELD_C)}, text as object {c[2]}/{c[3]}"
                  if c else "", flush=True)
            torch.save(m2f.state_dict(), OUT / f"step{step}.pt")
            # the fine-tune is for the real outline; the composites only must not fall
            # with cards, the held rights decide and the real outline breaks ties
            score = c[0] + r[0] if CARDS else r[0] if INIT else int(v["m2f@0.5"].split("/")[0])
            if score > best:
                best = score
                torch.save(m2f.state_dict(), OUT / "best.pt")
    m2f.load_state_dict(torch.load(OUT / "best.pt", map_location=dev))

m2f.eval()
if not (DECK or DEAL or MONTAGE or TILES):
    print("final:", val_composites(m2f, (0.3, 0.5, 0.7)), "| real:", real_str(val_real(m2f)), flush=True)
if HELD_C and not (DEAL or MONTAGE or TILES):
    c = val_cards(m2f)
    print(f"held training-deck rights: m2f {c[0]}/{len(HELD_C)}, fill {c[1]}/{len(HELD_C)},"
          f" text as object {c[2]}/{c[3]}, fair m2f {c[4]}/{len(FAIR_C)}", flush=True)

# --- a GIF montage frame by frame -------------------------------------------------------------

def cut(path, grid=None):
    """The model's own cut, one montage frame at a time. Whole, a 38-frame
    GIF is ~230 sprites against 100 queries, each frame squeezed to a few
    pixels of the input: 589577 came back 75 coloured and the rest dark."""
    a = bg.open_rgba(path)
    lab = np.zeros(a.shape[:2], np.int32)
    for ys, xs in objects.cells(a.shape[:2], grid):
        if not a[ys, xs].size:
            continue
        (p, ml), = predict(m2f, bg.model_x(Image.fromarray(np.ascontiguousarray(a[ys, xs])), SIZE)[None])
        c = instances(p, ml, a[ys, xs].shape[:2])
        lab[ys, xs] = np.where(c > 0, c + lab.max(), 0)
    return lab


def tiles(path):
    """[(rows, cols, labels)] of the model's cut of overlapping square tiles,
    half a side apart, minus every piece touching a tile edge that is not
    the image's - its neighbour tile holds it whole. A sheet past 100 objects
    left most of them dark however it was squeezed: 7 of the m2f deck's 9
    MISSED are not montages (3397844's beads, 4396615's crewmates). On the
    m2f deck it adds pieces to 8 of them and to 16 of 351 rights, 2 of those
    by the dozen (backdrop tufts, text), so it is not the default decode;
    its near-complete cuts of four MISSED sheets are training labels."""
    from scipy import ndimage
    a = bg.open_rgba(path)
    H, W = a.shape[:2]
    s = max(64, min(H, W, -(-max(H, W) // 2)))
    starts = lambda n: sorted({*range(0, max(1, n - s + 1), s // 2), max(0, n - s)})
    out = []
    for y in starts(H):
        for x in starts(W):
            ys, xs = slice(y, y + s), slice(x, x + s)
            (p, ml), = predict(m2f, bg.model_x(Image.fromarray(np.ascontiguousarray(a[ys, xs])), SIZE)[None])
            c = instances(p, ml, a[ys, xs].shape[:2])
            h, w = c.shape
            inner = np.zeros_like(c, bool)
            inner[0, :], inner[-1, :], inner[:, 0], inner[:, -1] = y > 0, y + h < H, x > 0, x + w < W
            c[np.isin(c, np.unique(c[inner & (c > 0)]))] = 0
            out.append((ys, xs, c))
    return out


def by_cell(lab, grid):
    """`lab` with no piece across a montage cell, as `objects.islands` cuts:
    the whole sheet's cut joined touching frames (559786's heads, 5496472's
    sheep, 4 of the m2f deck's 18 MERGED)."""
    out = np.zeros_like(lab)
    for ys, xs in objects.cells(lab.shape, grid):
        c = lab[ys, xs]
        inv = np.unique(c, return_inverse=True)[1].reshape(c.shape) + (c.min() > 0)     # 1.. for pieces
        out[ys, xs] = np.where(c > 0, inv + out.max(), 0)
    return objects._renumber(out)


def missed(whole, parts, cover=0.2, least=0.5):
    """`whole` plus each piece of `parts` (rows, cols, labels - a montage's
    frames, or `tiles`) it left dark (under `cover` of it coloured, counting
    what an earlier tile added, so an overlap is added once) and at least
    `least` of its median piece. Per frame alone fixes 589577 but parts a
    panel graded right as one piece into its icons (493620: 16 -> 216); a
    piece the whole sheet already coloured is never re-cut here. Without
    `least`, 367976 (graded right) gained ~48 specks."""
    out = whole.copy()
    sizes = np.bincount(whole.ravel())[1:]
    floor = least * np.median(sizes[sizes > 0]) if (sizes > 0).any() else 0
    for ys, xs, lab in parts:
        o = out[ys, xs]                 # a view: writes land in `out`
        for k in range(1, lab.max() + 1):
            m = lab == k
            if m.sum() >= max(floor, 1) and (o[m] > 0).mean() < cover:
                o[m & (o == 0)] = out.max() + 1
    return out


if MONTAGE:
    # every student card that is a montage: against a graded-right islands cut
    # (exact labels) it is a match; on the m2f deck, whose stored cut is the
    # whole-sheet one, pieces whole vs per frame and a render for the eye
    rows = db.execute(
        "SELECT c.image_id, i.clean_path, s.meta->'grid', pad_json(c.value)->>'deck', jsonb_exists(pad_json(c.value), 'cut'),"
        " (SELECT a.value FROM answers a WHERE a.image_id = c.image_id AND a.task = 'f:obj' ORDER BY a.at DESC LIMIT 1)"
        " FROM image_facts c JOIN images i ON i.id = c.image_id JOIN image_side s ON s.image_id = i.id"
        " WHERE c.attr = 'obj:card' AND pad_json(c.value)->>'source' = 'student'"
        " AND jsonb_exists(s.meta->'grid', 'cells') ORDER BY 1" + (" LIMIT 3" if SMOKE else "")).fetchall()
    (OUT / "montage").mkdir(exist_ok=True)
    hit = {"whole": 0, "frames": 0, "missed": 0}
    n_right = 0
    for i, path, grid, deck, m2f_cut, ans in rows:
        stored = np.asarray(Image.open(objects._dir() / f"{i}.png")).astype(np.int32)
        whole = cut(path)
        frames = cut(path, grid)
        both = missed(whole, [(slice(None), slice(None), frames)])
        if ans == "right" and not m2f_cut:
            # match's default `minor` (2% of the subject) is above every piece
            # of a 200-sprite sheet; half the mean piece keeps them graded
            n_right += 1
            minor = 0.5 / max(1, stored.max())
            hit["whole"] += bool(objects.match(whole, stored, minor=minor))
            hit["frames"] += bool(objects.match(frames, stored, minor=minor))
            hit["missed"] += bool(objects.match(both, stored, minor=minor))
        Image.fromarray(frames.astype(np.uint16)).save(OUT / "montage" / f"{i}_frames.png")
        Image.fromarray(both.astype(np.uint16)).save(OUT / "montage" / f"{i}_missed.png")
        print(f"  {i} {deck or 'yard'} {ans}: stored {stored.max()}, whole {whole.max()}, frames {frames.max()},"
              f" whole+missed {both.max()}"
              f" pieces, {len(objects.cells(stored.shape, grid))} frames", flush=True)
    print(f"montage cards {len(rows)}; on {n_right} graded-right islands cuts the cut matches:"
          f" whole {hit['whole']}, per frame {hit['frames']}, whole+missed {hit['missed']}", flush=True)
    sys.exit()

if TILES:
    # the m2f deck's stored cut is this model's whole one (a montage's plus its
    # frames): what tiles add to a right is a break, to a MISSED a fix
    # every model-cut deck; only cuts of at least DENSE pieces are tiled. On
    # the 800 graded m2f/m2f2/hard cards that gate holds 51 of the 60 missed
    # and merged sheets and 22 of ~700 rights
    rows = db.execute(
        "SELECT c.image_id, i.clean_path, s.meta->'grid', pad_json(c.value)->>'deck',"
        " (SELECT a.value FROM answers a WHERE a.image_id = c.image_id AND a.task = 'f:obj' ORDER BY a.at DESC LIMIT 1)"
        " FROM image_facts c JOIN images i ON i.id = c.image_id LEFT JOIN image_side s ON s.image_id = i.id"
        " WHERE c.attr = 'obj:card' AND (pad_json(c.value)->>'deck' LIKE 'm2f%' OR pad_json(c.value)->>'deck' = 'hard')"
        " ORDER BY 1" + (" LIMIT 3" if SMOKE else "")).fetchall()
    (OUT / "tiles").mkdir(exist_ok=True)
    moved = {}
    for i, path, grid, deck, ans in rows:
        if grid and "cells" in grid:
            continue
        stored = np.asarray(Image.open(objects._dir() / f"{i}.png")).astype(np.int32)
        if stored.max() < DENSE:
            continue
        t = tiles(path)
        both, alone = missed(stored, t), missed(np.zeros_like(stored), t, least=0)
        moved.setdefault(ans, []).append((i, int(stored.max()), int(both.max()), int(alone.max()),
                                          bool(objects.match(alone, stored))))
        Image.fromarray(np.minimum(both, 65535).astype(np.uint16)).save(OUT / "tiles" / f"{i}_both.png")
        Image.fromarray(np.minimum(alone, 65535).astype(np.uint16)).save(OUT / "tiles" / f"{i}_alone.png")
    for ans, v in sorted(moved.items()):
        print(f"{len(v)} {ans} (stored -> whole+tiles, tiles alone, alone matches stored):",
              ", ".join(f"{i} {a}->{b},{c}{'=' if m else ''}" for i, a, b, c, m in v), flush=True)
    sys.exit()

# --- a deck of the model's own cuts -------------------------------------------------------

if DEAL:
    # fresh uniform student images, cut by the model: graded, the right share
    # is m2f's rate measured rather than read by eye off the moved deck cards,
    # and its rights are training labels, including the ones islands got wrong
    # a montage adds what each frame cut alone finds and the sheet left dark
    # (`missed`: 589577's ~60 dark birds, no graded right moved - --montage)
    def m2f_cut(i, path, grid):
        whole = cut(path)
        if grid and "cells" in grid:
            return by_cell(missed(whole, [(slice(None), slice(None), cut(path, grid))]), grid)
        # `tiles` alone past DENSE pieces: ungated it made objects of a right
        # card's grass tufts and text (426854 36 -> 71, 9055624 12 -> 45), but
        # at 40 it re-cuts 47 of the 60 dense MISSED and MERGED sheets of the
        # m2f, m2f2 and hard decks sprite by sprite, for 12 of ~1000 rights,
        # mostly text parted into words (--tiles)
        if whole.max() >= DENSE:
            return missed(np.zeros_like(whole), tiles(path), least=0)
        return whole
    def unsure(path):
        """How many of three flipped or turned reads cut the image unlike the
        plain one (0-3): a uniform deck is 88% right, so most graded cards
        teach nothing new, and a cut the model changes its mind about under a
        flip is where its wrongs are."""
        shape = bg.open_rgba(path).shape[:2]
        x = bg.model_x(path, SIZE)[None]
        back = [lambda t: t, lambda t: t.flip(-1), lambda t: t.rot90(-1, (-2, -1)), lambda t: t.rot90(1, (-2, -1))]
        got = predict(m2f, torch.cat([x, x.flip(-1), x.rot90(1, (-2, -1)), x.rot90(-1, (-2, -1))]))
        labs = [instances(p, f(ml), shape) for (p, ml), f in zip(got, back)]
        return sum(not objects.match(l, labs[0]) for l in labs[1:])
    # --hard: a deck of unsure cuts, tagged apart so the uniform rate stays clean
    print(objects.deal(db, DEAL, seed=2 if HARD else 1, sources=("student",), deck=DECK_TAG, cutter=m2f_cut,
                       rank=unsure if HARD else None),
          "cards dealt to /label?q=obj", flush=True)
    sys.exit()

# --- the owner's deck ---------------------------------------------------------------------

# the held-out deck, then the training deck's wrongs: no right of theirs was
# trained on, so a decode that moves one is a candidate fix to look at
for deck in ("IS NULL", "= 'train'"):
    rows = db.execute(
        "SELECT * FROM (SELECT c.image_id, i.clean_path, i.was_lossy, s.meta->'grid',"
        " (SELECT a.value FROM answers a WHERE a.image_id = c.image_id AND a.task = 'f:obj' ORDER BY a.at DESC LIMIT 1) ans"
        " FROM image_facts c JOIN images i ON i.id = c.image_id LEFT JOIN image_side s ON s.image_id = i.id"
        f" WHERE c.attr = 'obj:card' AND pad_json(c.value)->>'source' = 'student' AND pad_json(c.value)->>'deck' {deck}) d"
        + (" WHERE ans <> 'right'" if "train" in deck else "") + " ORDER BY 1" + (" LIMIT 5" if SMOKE else "")).fetchall()
    (OUT / "obj").mkdir(exist_ok=True)
    moved = {"m2f": [], "split": [], "fill": [], "zoom": []}
    for i, path, lossy, grid, ans in rows:
        a = bg.open_rgba(path)
        x = bg.model_x(path, SIZE)[None]
        (p, ml), = predict(m2f, x)
        fg, = student_fg(x, [a.shape[:2]])
        stored = np.asarray(Image.open(objects._dir() / f"{i}.png")).astype(np.int32)
        own = instances(p, ml, a.shape[:2])
        for name, lab in (("m2f", own), ("split", split(stored, own, SHARE)), ("fill", fill(fg, p, ml)),
                          ("zoom", zoom(m2f, path, stored))):
            if not objects.match(lab, stored):
                moved[name].append((i, ans))
                Image.fromarray(lab.astype(np.uint16)).save(OUT / "obj" / f"{i}_{name}.png")
    for name, v in moved.items():
        print(f"obj {'training-deck wrongs' if 'train' in deck else 'deck student cards'}, {name}: {len(v)}/{len(rows)} move -",
              ", ".join(f"{i} {a}" for i, a in v), flush=True)
if DECK:
    sys.exit()

# --- rate ----------------------------------------------------------------------------------

mon = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-lms", "500"],
                       stdout=subprocess.PIPE, text=True)
xs = torch.stack([x for x, _ in VAL[:16]])
t1 = time.time()
for _ in range(1 if SMOKE else 20):
    predict(m2f, xs)
    torch.cuda.synchronize() if amp["enabled"] else None
rate = (1 if SMOKE else 20) * len(xs) / (time.time() - t1)
mon.terminate()
u = [float(l) for l in mon.stdout.read().split() if l.strip()]
print(f"{rate:.0f} img/s on the model at batch {len(xs)}, GPU {np.mean(u[2:] or u or [0]):.0f}%", flush=True)
