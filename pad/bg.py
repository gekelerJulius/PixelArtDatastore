"""Which pixels are the canvas fill rather than the drawing.

Four answers: `alpha` (the file is transparent), `flat` (one colour the artist
filled the canvas with), `checker` (a transparency preview baked into the
pixels) and `none` - abstain, which covers scenes, gradients and a sprite that
fills its own border. A painted backdrop is content, not background: this
finds the fill, not the layer behind the subject.

`groups._bg_mask` is the global mode and has two holes this closes: on a sprite
bigger than its gutters the mode is a sprite colour, and every sprite pixel
that happens to share the fill colour is taken with it. Here the fill is read
off the border and has to be connected to it, so an eye the colour of the
background stays an eye - unless the enclosed region is at least HOLE_MIN
pixels, which is the gap between two legs rather than a highlight.
"""
import numpy as np

ALPHA_MIN = 0.02    # transparent share that makes alpha the answer, as in groups._bg_mask
BORDER_FLAT = 0.5   # share of the border ring one colour must hold to be the fill
CHECK_EACH = 0.2    # ...each of a checker's two colours
CHECK_FIT = 0.9     # ...and how much of the border the periodic model must explain
HOLE_MIN = 16       # ponytail: an absolute pixel count; a hole's shape is a better
                    # test than its size if the deck shows eyes being eaten


def _ring(a):
    return np.concatenate([a[0], a[-1], a[1:-1, 0], a[1:-1, -1]])


def _ring_yx(h, w):
    ys = np.r_[np.zeros(w, int), np.full(w, h - 1), np.arange(1, h - 1), np.arange(1, h - 1)]
    xs = np.r_[np.arange(w), np.arange(w), np.zeros(h - 2, int), np.full(h - 2, w - 1)]
    return ys, xs


def _close(a, c, tol):
    return np.abs(a.astype(np.int16) - c.astype(np.int16)).max(-1) <= tol


def _connected(match):
    """`match`, kept where it touches the border or encloses HOLE_MIN pixels."""
    from scipy import ndimage
    lab, n = ndimage.label(match)
    if not n:
        return match
    edge = np.unique(_ring(lab))
    size = np.bincount(lab.ravel())
    keep = size >= HOLE_MIN
    keep[edge] = True
    keep[0] = False
    return keep[lab]


def _period(ring_ids):
    """The checker square's side: the commonest run length along the border,
    first and last runs dropped because the crop cuts them."""
    runs = np.diff(np.flatnonzero(np.r_[True, ring_ids[1:] != ring_ids[:-1], True]))[1:-1]
    return int(np.bincount(runs).argmax()) if len(runs) else 0


def _checker(a, c1, c2, tol):
    """The pixels that match a two-colour checkerboard at their own position,
    or None if the border is not one."""
    h, w = a.shape[:2]
    ring = _ring(a)
    ids = np.where(_close(ring, c1, tol), 1, np.where(_close(ring, c2, tol), 2, 0))
    # the top row alone: the ring's corners join two runs into one
    p = _period(ids[:w])
    # 32: past it the phase search is 1k+ border passes, and a preview square
    # that big on the native grid has not been seen
    if not p or p > min(32, min(h, w) // 2):
        return None
    ys, xs = _ring_yx(h, w)
    best = None
    for oy in range(p):
        for ox in range(p):
            par = ((ys + oy) // p + (xs + ox) // p) % 2
            fit = (ids == np.where(par == 0, 1, 2)).mean()
            if best is None or fit > best[0]:
                best = (fit, oy, ox)
    fit, oy, ox = best
    if fit < CHECK_FIT:
        return None
    yy, xx = np.mgrid[:h, :w]
    par = ((yy + oy) // p + (xx + ox) // p) % 2 == 0
    return np.where(par, _close(a, c1, tol), _close(a, c2, tol)), p


def _peel(a, lossy, depth, got):
    """A frame is whole border rings struck with nothing struck inside them, so
    the canvas is inside it: look again there. The frame stays struck - struck
    with the fill is slightly better to the owner (§ 14fg). Only the peel of
    probes/bg_proto.py: its border palette broke 4 of 17 right cards."""
    kind, colour, m = got
    h, w = m.shape
    t = 0
    while t < min(h, w) // 6 and _ring(m[t:h - t, t:w - t]).mean() > 0.95:
        t += 1
    if not t or depth >= 3 or m[t:h - t, t:w - t].mean() >= 0.1:
        return got
    k2, c2, inner = detect(a[t:h - t, t:w - t], lossy, depth + 1)
    if k2 == "none":
        return got
    m = m.copy()
    m[t:h - t, t:w - t] |= inner
    return k2, c2, m


def detect(a, lossy=False, depth=0):
    """(kind, colour as '#rrggbb' or None, mask). `a` is RGBA uint8 on the
    native grid - clean_path, not the original - and `lossy` is
    images.was_lossy: tolerance is only for a file that was compressed. Behind
    a frame, the kind and colour are the canvas's inside it."""
    from .clean import FLAT_TOL
    tol = FLAT_TOL if lossy else 0
    h, w = a.shape[:2]
    if (a[..., 3] == 0).mean() > ALPHA_MIN:
        return "alpha", None, a[..., 3] == 0
    if min(h, w) < 3:
        return "none", None, np.zeros((h, w), bool)
    ring = _ring(a)
    from .features import _as_uint32
    vals, counts = np.unique(_as_uint32(ring), return_counts=True)
    order = counts.argsort()[::-1]
    share = counts[order] / len(ring)
    unpack = lambda v: np.array([v >> 24, (v >> 16) & 255, (v >> 8) & 255, v & 255], np.uint8)
    c1 = unpack(int(vals[order[0]]))
    # a lossy fill is many near colours, so the shares are of what matches the
    # top one within tol, not of the exact value
    s1 = _close(ring, c1, tol).mean()
    if len(order) > 1:
        rest = ~_close(ring, c1, tol)
        if rest.any():
            v2, n2 = np.unique(_as_uint32(ring[rest]), return_counts=True)
            c2 = unpack(int(v2[n2.argmax()]))
            s2 = _close(ring, c2, tol).mean()
            if s1 >= CHECK_EACH and s2 >= CHECK_EACH:
                got = _checker(a, c1, c2, tol)
                if got is not None:
                    return _peel(a, lossy, depth,
                                 ("checker", "#%02x%02x%02x" % tuple(c1[:3]), _connected(got[0])))
    if s1 >= BORDER_FLAT:
        return _peel(a, lossy, depth,
                     ("flat", "#%02x%02x%02x" % tuple(c1[:3]), _connected(_close(a, c1, tol))))
    return "none", None, np.zeros((h, w), bool)


FAMILIES = ("black", "white", "grey", "red", "yellow", "green", "cyan", "blue", "magenta")


def family(colour):
    """A fill colour's name, for stratifying a sample: the deck needs some of
    each, and 'green' is how a person says which."""
    import colorsys
    r, g, b = (int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
    hue, lum, sat = colorsys.rgb_to_hls(r, g, b)
    if lum < 0.15:
        return "black"
    if lum > 0.9:
        return "white"
    if sat < 0.2:
        return "grey"
    return FAMILIES[3 + int((hue * 6 + 0.5) % 6)]


def overlay(a, mask, gap=4):
    """The image and the image with its background struck through, side by
    side at one integer NEAREST scale: what the deck shows. The stripes are two
    colours so that one of them shows on any fill, magenta included."""
    from PIL import Image
    h, w = a.shape[:2]
    k = max(1, min(16, 384 // max(h, w)))
    big = a.repeat(k, 0).repeat(k, 1)
    m = mask.repeat(k, 0).repeat(k, 1)
    yy, xx = np.mgrid[:h * k, :w * k]
    stripe = np.where((((yy + xx) // 6) % 2 == 0)[..., None], [255, 0, 255, 255], [0, 255, 0, 255]).astype(np.uint8)
    struck = big.copy()
    # half the original under the stripe, so what was called background is still visible
    struck[m] = (stripe[m].astype(np.uint16) + np.where(big[m][:, 3:] == 0, stripe[m], big[m])) // 2
    out = np.zeros((h * k, 2 * w * k + gap, 4), np.uint8)
    out[:, :w * k], out[:, w * k + gap:] = big, struck
    return Image.fromarray(out, "RGBA")


CARD = "bg:card"
QUOTA = 20          # cards per bucket: a kind, or a flat fill's colour family
SCAN_MAX = 40_000   # checker is 0.2% of a uniform draw, so it sets how far this reads


def open_rgba(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGBA"))


def deal(db, per=QUOTA, scan=SCAN_MAX, seed=0):
    """Deal /label?q=bg: up to `per` random live images of each bucket, read
    until every bucket is full or `scan` images have been read. Stratified,
    so the rare kinds get judged at all - which also means the deck's accuracy
    is per bucket, never a corpus rate."""
    import json
    from . import pg
    from .db import utcnow
    have = {r[0] for r in db.execute("SELECT image_id FROM image_facts WHERE attr = ?", (CARD,))}
    got, seen, rows = {}, 0, []
    rng = np.random.default_rng(seed)
    buckets = ["alpha", "none", "checker"] + ["flat:" + f for f in FAMILIES]
    full = lambda: all(len(got.get(b, ())) >= per for b in buckets)
    while seen < scan and not full():
        batch = db.execute(
            "WITH p AS (SELECT DISTINCT (random() * (SELECT max(id) FROM images))"
            "                  ::bigint id FROM generate_series(1, 4000))"
            " SELECT i.id, i.clean_path, i.was_lossy FROM p JOIN images i ON i.id = p.id"
            " WHERE i.state = 'live' AND i.clean_path IS NOT NULL").fetchall()
        for r in batch:
            if r[0] in have:
                continue
            seen += 1
            try:
                a = open_rgba(r[1])
            except Exception:
                continue
            kind, colour, mask = detect(a, bool(r[2]))
            b = kind + (":" + family(colour) if kind == "flat" else "")
            if len(got.setdefault(b, [])) < per:
                got[b].append((r[0], {"kind": kind, "colour": colour, "bucket": b,
                                      "frac": round(float(mask.mean()), 3)}))
        print(f"  {seen:,} read, " + ", ".join(f"{k} {len(v)}" for k, v in sorted(got.items())),
              flush=True)
    cards = [c for v in got.values() for c in v]
    now, order = utcnow(), rng.permutation(len(cards))
    n = db.executemany(pg.FACT_KEEP, [(i, CARD, "probe:bg", json.dumps(v), float(k), now)
                                      for k, (i, v) in zip(order, cards)]).rowcount
    db.commit()
    return n


# The second definition: what is behind a clear main subject, painted or not.
# `detect` cannot answer it and a learned mask can - ToonOut (BiRefNet
# fine-tuned on anime) kept a median 100% of the detector's fill on the cards
# the detector got right, and it is the one that splits a scene into subject
# and backdrop. SAM 3's "background" prompt draws the same line at 5.5 img/s
# against 7.7, so it is not the candidate. The mask is too slow for a request
# (a GPU pass), so a card's is computed at deal time and kept beside the store.
FG = "fg:card"
FG_KINDS = ("none", "flat")   # alpha already has its answer; a scene is the question


def _fg_dir():
    from .db import STORE
    return STORE / "fg"


def toonout():
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForImageSegmentation
    from .util import device
    m = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True)
    sd = torch.load(hf_hub_download("joelseytre/toonout", "birefnet_finetuned_toonout.pth"),
                    map_location="cpu")
    # the checkpoint was saved from a DataParallel, compiled model on an older
    # BiRefNet, whose squeeze block had another name
    m.load_state_dict({k.replace("module.", "").replace("_orig_mod.", "")
                       .replace("squeeze_0.", "squeeze_module.0."): v for k, v in sd.items()})
    dev = device()
    # float() first: the hub weights load half and BiRefNet's convs then disagree
    m = m.float().eval().to(dev)
    return m.half() if dev == "cuda" else m


def model_x(path, size=1024):
    """The (3, size, size) input BiRefNet reads. 1024 bilinear is the model's
    own resize; `caption.prepare` is ours."""
    import torch
    from PIL import Image
    from . import caption
    im = caption.prepare(path).resize((size, size), Image.BILINEAR)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float() / 255 - mean) / std


def subject(model, path, shape, size=1024):
    """P(subject) per native pixel, as uint8. `size` is for a 512 input."""
    import torch
    x = model_x(path, size)[None]
    p = next(model.parameters())
    with torch.no_grad():
        pr = model(x.to(p.device, p.dtype))[-1].sigmoid().float()
        # area, not NEAREST: this is a probability going down to the grid, not a colour
        pr = torch.nn.functional.interpolate(pr, size=shape, mode="area")[0, 0]
    return (pr.cpu().numpy() * 255).round().astype(np.uint8)


def fg_mask(id_):
    """The stored card's backdrop, or None."""
    from PIL import Image
    f = _fg_dir() / f"{id_}.png"
    return np.asarray(Image.open(f)) < 128 if f.exists() else None


def deal_fg(db, per=75, scan=20_000, seed=0):
    """Deal /label?q=fg: `per` random live images the medium head calls pixel
    art, of each FG_KINDS, with the student's mask stored for the card. GPU.
    The first 150 were ToonOut@1024's (source probe:toonout); the same draw
    again makes the two right shares comparable."""
    import json
    from PIL import Image
    from . import pg
    from .db import utcnow
    have = {r[0] for r in db.execute("SELECT image_id FROM image_facts WHERE attr = ?", (FG,))}
    got, seen = {k: [] for k in FG_KINDS}, 0
    model, out = student(), _fg_dir()
    out.mkdir(exist_ok=True)
    while seen < scan and any(len(v) < per for v in got.values()):
        batch = db.execute(
            "WITH p AS (SELECT DISTINCT (random() * (SELECT max(id) FROM images))"
            "                  ::bigint id FROM generate_series(1, 2000))"
            " SELECT i.id, i.clean_path, i.was_lossy FROM p JOIN images i ON i.id = p.id"
            " WHERE i.state = 'live' AND i.clean_path IS NOT NULL AND EXISTS"
            # the gates reject what is not pixel art, so its failures cost nothing
            "   (SELECT 1 FROM image_facts m WHERE m.image_id = i.id"
            "     AND m.attr = 'medium:pixel' AND m.conf >= 0.5)").fetchall()
        for i, path, lossy in batch:
            if i in have:
                continue
            seen += 1
            try:
                a = open_rgba(path)
            except Exception:
                continue
            kind = detect(a, bool(lossy))[0]
            if kind not in got or len(got[kind]) >= per:
                continue
            pr = subject(model, path, a.shape[:2], 512)
            Image.fromarray(pr).save(out / f"{i}.png")
            got[kind].append((i, {"kind": kind, "frac": round(float((pr < 128).mean()), 3)}))
        print(f"  {seen:,} read, " + ", ".join(f"{k} {len(v)}" for k, v in got.items()), flush=True)
    cards = [c for v in got.values() for c in v]
    now, order = utcnow(), np.random.default_rng(seed).permutation(len(cards))
    n = db.executemany(pg.FACT_KEEP, [(i, FG, "probe:student", json.dumps(v), float(k), now)
                                      for k, (i, v) in zip(order, cards)]).rowcount
    db.commit()
    return n


# Entry 106's scene head: P(the image is a scene, not a subject on a canvas),
# a logistic on the stored SigLIP2 vectors. Its labels are wd-tagger's, not the
# owner's: 20k weak labels a side beat the same logistic on the 102 card
# answers by AUC +0.071 [+0.006, +0.149] (§ 14fg). `scenery` alone missed the
# sprite on a sky that the card calls a scene. Adding those answers to the fit
# at any weight from 1 to 300 ties the tagger alone, within -0.010..+0.004 AUC
# at 10 (probes/scene_weight.py), so they stay the test set.
SCENE = "bg:scene"
SCENE_TAGS, CANVAS_TAGS = "sky|outdoors|indoors|scenery", "simple background"


def _tag(t):
    return f"(^|, )({t})(,|$)"


def scene_data(db, per=20_000):
    """(ids, y): the tagger's weak labels, none of them a carded image."""
    held = {r[0] for r in db.execute("SELECT image_id FROM answers WHERE task = 'f:bg'")}
    ids, y = [], []
    for lab, pos, neg in ((1, SCENE_TAGS, CANVAS_TAGS), (0, CANVAS_TAGS, SCENE_TAGS)):
        got = [r[0] for r in db.execute(
            "SELECT image_id FROM captions WHERE model = 'wd-tagger'"
            " AND text ~ ? AND text !~ ? ORDER BY random() LIMIT ?",
            (_tag(pos), _tag(neg), per)) if r[0] not in held]
        ids += got
        y += [lab] * len(got)
    return ids, np.array(y)


def scene_fit(X, y, w=None):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=1.0, max_iter=2000).fit(X, y, sample_weight=w)


# The head as fitted, frozen: the `scene` stage scores an arriving row with
# the weights every stored score came from. Fitted per call instead, a row's
# score depended on the day it arrived, and the pass was manual: 1,691,066
# gated rows scraped after 2026-09-30 had none, so `caption-qwen3-vl` never
# saw them (§ 14hw).
SCENE_HEAD = "scene_head.npz"


def scene_head(db=None, refit=False):
    """(w, b). `refit` fits on today's tagger labels and replaces the file."""
    from .db import STORE
    path = STORE / SCENE_HEAD
    if refit or not path.exists():
        from . import suspects
        ids, y = scene_data(db)
        got = suspects.vectors(db, ids)
        keep = [k for k, i in enumerate(ids) if i in got]
        head = scene_fit(np.stack([got[ids[k]] for k in keep]), y[keep])
        np.savez(path, w=head.coef_[0], b=head.intercept_[0])
    d = np.load(path)
    return d["w"], float(d["b"])


def scene_write(db, head, ids, chunk=20_000):
    """P(scene) for `ids` as the `bg:scene` fact and `images.scene_p`, a chunk
    per commit. Yields (done, total)."""
    from scipy.special import expit

    from . import pg, suspects
    from .db import utcnow
    w, b = head
    for k in range(0, len(ids), chunk):
        v = suspects.fetch(db, ids[k:k + chunk])
        part = [i for i in ids[k:k + chunk] if i in v]
        gone = [i for i in ids[k:k + chunk] if i not in v]
        if part:
            p = expit(np.stack([v[i] for i in part]).astype(np.float32) @ w + b)
            db.executemany(pg.FACT, [(i, SCENE, "head", str(round(float(a), 3)), float(a), utcnow())
                                     for i, a in zip(part, p)])
            # the column the LLM stages pend on and are ordered by (pg.SCENE_FIRST)
            db.executemany("UPDATE images SET scene_p = ? WHERE id = ?",
                           [(float(a), i) for i, a in zip(part, p)])
        if gone:
            # stamped embedded with no vector: back to `embed-image`, or the
            # row pends here forever (the starvation rule)
            db.execute("UPDATE images SET embedded_at = NULL WHERE id = ANY(?)", (gone,))
        db.commit()
        yield min(k + chunk, len(ids)), len(ids)


def scene_run(db, limit=None):
    """The pipeline's half: embedded rows with no score, on the frozen head."""
    from . import dupes, pg
    rows = db.execute(dupes.first("SELECT id FROM images i", pg.pending("scene"), limit)).fetchall()
    yield from scene_write(db, scene_head(db), [r[0] for r in rows])


def scene_score(db):
    """Refit the head and rescore every live image with a vector: a refit
    moves every score, so it is the whole corpus or nothing."""
    head = scene_head(db, refit=True)
    live = [r[0] for r in db.execute(
        "SELECT id FROM images WHERE state = 'live' AND embedded_at IS NOT NULL ORDER BY id")]
    yield from scene_write(db, head, live)


# ToonOut@1024 distilled into SegFormer-b0 at 512 (probes/bg_student.py, 20k
# teacher masks, 20 epochs): 87/107 of the owner's fg rights against
# ToonOut@512's 86, +0.009 [-0.065, +0.084], at 162 img/s wall against 28.8 -
# the corpus pass is ~2.8 h of card instead of ~15.5 (§ 14fg). Its held-out
# tail is a little worse (37 against 30 below IoU 0.5), which is what the fg
# deck dealt on its own masks is for.
STUDENT_PT = "models/bg_student.pt"
SUBJECT = "bg:subject"


def student():
    import torch
    import torch.nn.functional as F
    from transformers import SegformerConfig, SegformerForSemanticSegmentation
    from .db import STORE
    from .util import device

    class Student(torch.nn.Module):
        # SegFormer's logits come out at a quarter of the input; `subject`
        # reads model(x)[-1] at the input's size, as it does BiRefNet's
        def __init__(self):
            super().__init__()
            self.m = SegformerForSemanticSegmentation(SegformerConfig.from_pretrained(
                "nvidia/segformer-b0-finetuned-ade-512-512", num_labels=1))

        def forward(self, x):
            return [F.interpolate(self.m(pixel_values=x).logits, size=x.shape[-2:], mode="bilinear")]

    m = Student()
    m.load_state_dict(torch.load(STORE / STUDENT_PT, map_location="cpu"))
    return m.float().eval().to(device(fallback=False))


def _box(m):
    """([x0, y0, x1, y1] exclusive, or None, frac) of a boolean subject mask."""
    ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    box = [int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1] if len(ys) else None
    return box, round(float(m.mean()), 4)


def mask_pending(db):
    """What the head calls a canvas and nothing has boxed yet: the subject is
    a question only where there is a backdrop to take away."""
    return db.execute(
        "SELECT i.id, i.clean_path FROM images i JOIN image_facts s ON s.image_id = i.id"
        " AND s.attr = ? AND s.source = 'head' AND s.conf < 0.5"
        " WHERE i.state = 'live' AND i.clean_path IS NOT NULL AND NOT EXISTS"
        " (SELECT 1 FROM image_facts m WHERE m.image_id = i.id AND m.attr = ?)"
        " ORDER BY i.id", (SCENE, SUBJECT)).fetchall()


def _mask_in(row):
    """(id, source, box or input). A transparent file is boxed by its own
    alpha; the header says which files can be, so an opaque one is decoded
    once, by `model_x`."""
    from PIL import Image
    i, path = row
    try:
        im = Image.open(path)
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            a = np.asarray(im.convert("RGBA"))[..., 3]
            if (a == 0).mean() > ALPHA_MIN:
                return i, "alpha", _box(a > 0)
        return i, "student", (model_x(path, 512), (im.height, im.width))
    except Exception:
        # it leaves the pending set; a re-clean moves clean_path and a
        # deliberate re-run can target source = 'unreadable'
        return i, "unreadable", (None, 0.0)


def mask_pass(db, batch=32, commit=1024):
    """Store the subject's bbox and fraction as `bg:subject` for every pending
    image: {"bbox": [x0, y0, x1, y1], "frac": share of pixels that are
    subject}. The box is on the grid of the file at clean_path, which
    images.width does not give when clean left the original in place. conf is the frac. GPU. Yields (done, total)."""
    import json
    import torch
    from . import pg, util
    from .db import utcnow
    rows = mask_pending(db)
    model = student()
    dev = next(model.parameters()).device
    chunks = [rows[k:k + batch] for k in range(0, len(rows), batch)]
    out, done = [], 0
    for got in util.tmap(lambda c: [_mask_in(r) for r in c], chunks, workers=10):
        ready = [g for g in got if g[1] != "student"]
        todo = [g for g in got if g[1] == "student"]
        if todo:
            x = torch.stack([g[2][0] for g in todo]).to(dev)
            with torch.no_grad(), torch.autocast(dev.type, torch.float16, enabled=dev.type == "cuda"):
                pr = model(x)[-1].float().sigmoid()
            for g, p in zip(todo, pr):
                # area, not NEAREST: a probability going down to the grid
                p = torch.nn.functional.interpolate(p[None], size=g[2][1], mode="area")[0, 0]
                ready.append((g[0], "student", _box((p >= 0.5).cpu().numpy())))
        now = utcnow()
        out += [(i, SUBJECT, src, json.dumps({"bbox": b, "frac": f}), f, now) for i, src, (b, f) in ready]
        done += len(got)
        if len(out) >= commit or done == len(rows):
            db.executemany(pg.FACT, out)
            db.commit()
            out = []
            yield done, len(rows)
