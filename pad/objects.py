"""The top level of an image's objects: its subject mask split into islands.

A sheet's frames, a lineup's characters and a lone sprite are each a
connected piece of the foreground, so the first level of the object hierarchy
needs no model - the mask is the file's alpha on 3.0M images and the
`bg.student` mask on 2.6M more (`bg:subject`). On 200 images 73% came out as
one piece, sheets and lineups split per figure, and the failures were two
objects touching (a hand holding a pistol), text as a piece of its own, and
the student keeping a noisy backdrop (probes/objects.py). Parts - a head, a
hand - are not islands, so they are not here; this is what the deck at
/label?q=obj scores before a corpus pass is booked.
"""
import functools
import threading

import numpy as np

# native px: a sword held a pixel off the hand, a floating eye.
GAP = 2
# ...but on an alpha mask only a *small* piece crosses it. Two pieces each at
# least BRIDGE of the largest in their gap-group are two objects: GAP alone
# merged frames 1px apart and a mech's parts, and a smaller GAP is no answer -
# gap=1 moved 10 of the owner's 64 rights, gap=0 17. A model's mask has seams
# where the drawing has none, so there GAP still merges: on the student's it
# fixed 4 merges and broke 4 rights (a figure cut at the waist, words into
# letters, a crystal from its tree) on 84 graded cards (2026-10-04)
BRIDGE = 0.2
SPECK = 4       # pieces under this many pixels are dust
FULL = 0.95     # a montage cell this much "subject" is an opaque frame, not a sprite
# what `compose(hard=True)` may do to a training composite, each with a label
# that stays exact because it moves with the pixels and with nothing else:
#   near     a ground, fill or panel in a sprite's own shade. A uniform RGB
#            ground lands within 40 of a given shade on ~3% of draws and
#            artists do it all the time: ~8 of hard2/3's 27 wrong masks were a
#            part the ground's shade (a black hoodie on dark purple), and 5 of
#            the 8 measurable ones closed when only the ground was recoloured
#   cells    every cell of a sheet on its own ground
#   nest     panels of several sprites, each panel its own ground, laid out as
#            a sheet: 383080's frames, whose icon panel was missed in each
#   clutter  frames, grid lines, a floor, a disc or diamond behind a figure,
#            drop shadows and glows, all backdrop: 18847738 and 385814 took
#            them for the subject. Under `near` they take a sprite's shade too
#   tex      a mottled ground, 2-4 colours in 1-8 px blocks: with `near` they
#            are the sprites' own colours, so no single shade parts the two
#   repeat   one or two sprites many times, flipped and channel-swapped: a
#            sheet's instances are counted, not its kinds (40+ pieces: 64% right).
#            Copies never overlap: one buried under its twin left a rim the
#            owner read as a wrong label, and nothing in the picture says otherwise
#   scale    integer scales to 6x, a small icon beside a large figure
#   outline  the outer ring taken off, or a 1 px sticker outline put on
#   crop     the image edge through the layout, never to under 32 px: a 35 px
#            sprite cropped to 16 and then JPEG'd was unreadable to the owner
#   crowd    neighbours touching or overlapping, never apart: merged is the
#            largest wrong class of hard2/3 (58 of 112). A row's overlap is up
#            to half a sprite's width: 12 px was nothing on a 6x figure
#   drop     rectangles painted over the picture, and 1-2 px lines right
#            across it - a sheet's grid drawn over its sprites. One that
#            shows what is behind the sprites is a gap, and the object under
#            it keeps its label: it is the same picture as a part drawn in the
#            ground's shade, which `near` labels as the object, and a viewer
#            completes both. It is the backdrop as painted and not the flat
#            ground's colour, which on a card, a cell or a scene was one more
#            coloured rectangle that kept the label. A flat colour is a thing laid
#            on top, and what it hides leaves the label - as does a gap over
#            more than half of an object, which is no longer there to complete
#   lossy    JPEG, a non-integer bilinear resize, a 2-12 colour palette, or
#            all three where the picture is 96 px or more. The one that leaves the medium on purpose (CLAUDE.md, "augment inside
#            the medium"): the owner asked for the damage real files carry
# The owner read ten all-on composites twice: the first ten as too easy, and
# of the second "1-8 are good ... could even be made harder", which is `tex`,
# the lines and the deeper overlap. (entry 127, 2026-10-07)
HARD = ("near", "cells", "nest", "clutter", "tex", "repeat", "scale", "outline", "crowd", "crop", "drop", "lossy")
POST = {"crop", "drop", "lossy"}


def dial(rng):
    """Which of HARD one training composite gets: none on 10% - the easy
    images, which keep a clean sprite's cut exact - one on 20%, two to four
    on 35% and all of them on 35%. The owner read ten all-on composites of a
    15% top level with milder settings as too easy (2026-10-07)."""
    r = rng.random()
    k = 0 if r < 0.1 else 1 if r < 0.3 else int(rng.integers(2, 5)) if r < 0.65 else len(HARD)
    return set(rng.choice(HARD, k, replace=False).tolist())


CARD = "obj:card"


def pieces(fg, gap=GAP, speck=SPECK, bridge=BRIDGE):
    """Label image of `fg`'s objects: 0 is background, 1 the largest.
    `bridge=None` merges every piece within `gap`, for a mask that is not exact."""
    from scipy import ndimage
    eight = np.ones((3, 3))
    group, _ = ndimage.label(ndimage.binary_dilation(fg, iterations=gap) if gap else fg, eight)
    if bridge is None:
        lab, n = group * fg, group.max()
    else:
        lab, n = ndimage.label(fg, eight)
    g = np.zeros(n + 1, np.int64)
    g[lab.ravel()] = group.ravel()
    g[0] = 0
    size = np.bincount(lab.ravel(), minlength=n + 1)
    size[0] = 0
    top = np.zeros(group.max() + 1, np.int64)
    np.maximum.at(top, g, size)
    anchor = size >= (bridge or 0) * top[g]   # one piece per group when None
    anchor[0] = False
    if n and not anchor[1:].all():
        # a small piece joins the anchor nearest it; one whose nearest anchor
        # is across a wider gap (another group) stays its own piece
        held = np.where(anchor[lab], lab, 0)
        iy, ix = ndimage.distance_transform_edt(held == 0, return_indices=True)[1]
        near = held[iy, ix]
        lab = np.where(anchor[lab] | (g[near] != g[lab]), lab, near) * fg
    return _renumber(lab, speck)


def _renumber(lab, speck=SPECK):
    """Pieces under `speck` px dropped, the rest numbered largest first."""
    size = np.bincount(lab.ravel())
    size[0] = 0
    keep = np.flatnonzero(size >= max(1, speck))
    remap = np.zeros(len(size), np.int32)
    remap[keep[np.argsort(-size[keep])]] = np.arange(1, len(keep) + 1)
    return remap[lab]


def seams(inst, near=1):
    """Where one instance comes within `near` px of another: what `cut` keeps
    two objects apart along. The subject mask cannot draw it - the student's
    merges on the deck are neighbours with no backdrop between them (TODO 118)."""
    from scipy import ndimage
    hi = ndimage.maximum_filter(inst, 2 * near + 1)
    lo = ndimage.minimum_filter(np.where(inst > 0, inst, inst.max() + 1), 2 * near + 1)
    return (inst > 0) & ((hi != inst) | (lo != inst))


def cut(fg, seam, gap=GAP, speck=SPECK):
    """`pieces` of a model's subject mask, glued over its noise gaps as
    `bridge=None` does but never across a predicted `seam`. The seam is
    widened by `gap`, so the glue cannot reach over it, and the pixels under
    it go back to the nearest piece."""
    from scipy import ndimage
    wall = ndimage.binary_dilation(seam, np.ones((3, 3)), iterations=gap) if gap else seam
    core = pieces(fg & ~wall, gap, 0, None)
    if core.any() and (fg & (core == 0)).any():
        iy, ix = ndimage.distance_transform_edt(core == 0, return_indices=True)[1]
        core = np.where(fg, core[iy, ix], 0)
    return _renumber(core, speck)


def match(a, b, iou=0.5, minor=0.02):
    """Whether two cuts part the subject the same way: the subjects agree
    and every piece over `minor` of either pairs one-to-one at IoU >= `iou`.
    `same` is pixel-exact, which two models' edges never are."""
    fa, fb = a > 0, b > 0
    if (fa & fb).sum() < 0.8 * max(1, (fa | fb).sum()):
        return False
    big = lambda l, f: [k for k in range(1, l.max() + 1) if (l == k).sum() >= minor * f.sum()]
    pa, pb = big(a, fa), big(b, fb)
    if len(pa) != len(pb):
        return False
    free = set(pb)
    for k in pa:
        m = a == k
        ious = {j: (m & (b == j)).sum() / (m | (b == j)).sum() for j in free}
        j = max(ious, key=ious.get, default=None)
        if j is None or ious[j] < iou:
            return False
        free.discard(j)
    return True


def found(a, b, iou=0.5, minor=0.02):
    """(pieces of `b` over `minor` that `a` cuts one-to-one at IoU >= `iou`,
    all of them): `match` per piece. A card is all or nothing, so the 89
    multi-piece held cards, where the misses are, carry 547 pieces of
    evidence but only 89 card outcomes (entry 127)."""
    big = lambda l: [k for k in range(1, l.max() + 1) if (l == k).sum() >= minor * (l > 0).sum()]
    free, hit, pb = set(big(a)), 0, big(b)
    for k in pb:
        m = b == k
        ious = {j: (m & (a == j)).sum() / (m | (a == j)).sum() for j in free}
        j = max(ious, key=ious.get, default=None)
        if j is not None and ious[j] >= iou:
            hit += 1
            free.discard(j)
    return hit, len(pb)


def parted(a, b, share=0.2, minor=0.02):
    """How many of `b`'s pieces over `minor` cut `a` divides: two or more of
    `a`'s pieces each hold `share` of it. `match` says a card is wrong and not
    which way; `parted(cut, gold)` counts objects cut apart and
    `parted(gold, cut)` pieces that merge two - the pair deck dealt from a
    model's cut shows only the first kind (2026-10-08)."""
    n = 0
    for k in range(1, b.max() + 1):
        m = b == k
        if m.sum() >= minor * (b > 0).sum():
            n += (np.bincount(a[m])[1:] >= share * m.sum()).sum() >= 2
    return int(n)


def compose(sprites, rng, back=None, parts=None, panel=0.0, sheet=0.0, cols=None, near=0.0, hard=None):
    """(RGB image, instance labels) of `sprites` (RGBA arrays, each one
    object) laid out as a sheet, a lineup or a pile on an opaque backdrop:
    the student-mask failures the deck found - neighbours touching, drawn
    overlap, a framed card - with exact labels, because an alpha sprite's
    own pieces are right on 98 of 100 cards (TODO 118). `back` is an RGB
    scene to crop the backdrop from, else it is flat or a checker; `parts`
    gives a sprite's own label image (a whole alpha file of several
    objects); `panel` is the chance each sprite sits on a flat card, which
    is backdrop. `sheet` is the chance the layout sits on one sheet's
    panels - a grid's cells tiled flush with their border lines, or one band
    behind a row - which the m2f deck's merges were (~10 of 49 wrongs: a
    ripped sheet's cells and bands coloured as the object). It draws from
    `rng` only when set, so the held-out composites stay the ones every run
    was scored on, and so does `near`: the chance a flat ground, a sheet's fill
    or a panel takes a shade of a sprite it sits behind, off by at most 0-32 a
    channel - 0 is the black-on-black case only the shape can part. `hard` is
    True for `dial`'s draw of HARD, or the set itself. `cols` forces a grid that many cells wide - 1 is a tall
    strip, n a wide one - at one scale, as a real sheet is drawn. Integer
    scales and whole-pixel offsets only."""
    from PIL import Image
    on = dial(rng) if hard is True else set(hard or ())
    near = near or float("near" in on)
    n = len(sprites)
    sprites = list(sprites)
    parts = [p if p is None else np.repeat(np.repeat(p, a.shape[0] // p.shape[0], 0), a.shape[1] // p.shape[1], 1)
             for a, p in zip(sprites, parts or [None] * n)]
    if "nest" in on and n >= 4 and not cols:
        # a panel is an opaque sprite with its own labels, which the paint
        # loop below already takes (a whole real card is one)
        k = int(rng.integers(2, min(4, n // 2) + 1))
        tiles = [compose([sprites[i] for i in g], rng, parts=[parts[i] for i in g], panel=panel, near=near,
                         hard=on - POST - {"nest"}) for g in np.array_split(rng.permutation(n), k)]
        sprites = [np.dstack([np.asarray(im), np.full(lab.shape, 255, np.uint8)]) for im, lab in tiles]
        parts = [lab for _, lab in tiles]
        n, cols, on, panel, sheet = k, int(rng.integers(1, k + 1)), on & POST, 0.0, 0.0
    twin = False
    if "repeat" in on:
        if n > 2 and not cols:
            twin = True
            pick = rng.integers(int(rng.integers(1, 3)), size=n)
            sprites, parts = [sprites[i] for i in pick], [parts[i] for i in pick]
        for i in range(n):
            sprites[i] = sprites[i][..., [*rng.permutation(3), 3]]
            if rng.random() < 0.5:
                sprites[i], parts[i] = sprites[i][:, ::-1], parts[i] if parts[i] is None else parts[i][:, ::-1]
    if "outline" in on:
        from scipy import ndimage
        grow = rng.random() < 0.5
        oc = rng.integers(0, 256, 3) if rng.random() < 0.5 else np.full(3, rng.choice([0, 255]))
        for i, (a, p) in enumerate(zip(sprites, parts)):
            fg = a[..., 3] > 0
            core = ndimage.binary_erosion(fg, border_value=0)
            if fg.all() or (not grow and core.sum() * 2 < fg.sum()):
                continue        # a whole card has no outline, and a thin sprite is all outline
            if grow:
                a, fg = np.pad(a, ((1, 1), (1, 1), (0, 0))), np.pad(fg, 1)
                new = ndimage.binary_dilation(fg) & ~fg
                a[new] = (*oc, 255)
                if p is not None:
                    p = np.pad(p, 1)
                    p = np.where(new, ndimage.maximum_filter(p, 3), p)
            else:
                a = a.copy()
                a[..., 3] = np.where(core, a[..., 3], 0)
                p = p if p is None else np.where(core, p, 0)
            sprites[i], parts[i] = a, p
    if n > 1 and not cols:
        ks = [min(k, max(1, 256 // max(a.shape[:2]))) for a, k in zip(sprites, rng.choice([1, 1, 2, 3, 4, 6, 8], n))] \
            if "scale" in on else rng.choice([1, 1, 1, 1, 1, 2], n)
        sprites = [np.repeat(np.repeat(a, k, 0), k, 1) for a, k in zip(sprites, ks)]
    parts = [(a[..., 3] > 0).astype(np.int32) if p is None else
             np.repeat(np.repeat(p, a.shape[0] // p.shape[0], 0), a.shape[1] // p.shape[1], 1)
             for a, p in zip(sprites, parts)]
    hs, ws = np.array([a.shape[0] for a in sprites]), np.array([a.shape[1] for a in sprites])
    # gap between neighbours: negative overlaps, 0-2 touches or nearly
    gap = lambda w=0: max(0 if twin else float("-inf"), int(-w * rng.choice([0.5, 0.35, 0.25, 0.15, 0.1, 0.05, 0, 0]) if "crowd" in on
                                                   else rng.choice([-6, -3, -1, 0, 0, 1, 1, 2, 4, 8])))
    mode = "one" if n == 1 else "grid" if cols else rng.choice(["row", "grid", "pile"])
    if twin and mode == "pile":
        mode = "grid"
    if mode == "one":
        at = [(0, 0)]
    elif mode == "row":
        x, at = 0, []
        for h, w in zip(hs, ws):
            at.append((hs.max() - h, x))           # standing on one line
            x = max(0, x + w + gap(w))
    elif mode == "grid":
        cols = cols or int(np.ceil(np.sqrt(n)))
        g = max(0, gap())
        ch, cw = hs.max() + g, ws.max() + g
        at = [((k // cols) * ch + (ch - g - h) // 2, (k % cols) * cw + (cw - g - w) // 2)
              for k, (h, w) in enumerate(zip(hs, ws))]
    else:
        side = int(np.sqrt((hs * ws).sum()) * (1.0 if "crowd" in on else 1.2))
        at = [(int(rng.integers(0, max(1, side - h + 1))), int(rng.integers(0, max(1, side - w + 1))))
              for h, w in zip(hs, ws)]
    m = int(rng.choice([0, 1, 2, 4, 8, 16]))

    def shade(c, a=None):
        if not near or rng.random() >= near:
            return c
        a = sprites[int(rng.integers(n))] if a is None else a
        px = a[a[..., 3] > 0][:, :3]
        if not len(px):
            return c
        j = int(rng.choice([0, 0, 4, 8, 16] if on else [0, 8, 16, 32]))
        return np.clip(px[int(rng.integers(len(px)))].astype(int) + rng.integers(-j, j + 1, 3), 0, 255)

    H = max(y + h for (y, _), h in zip(at, hs)) + 2 * m
    W = max(x + w for (_, x), w in zip(at, ws)) + 2 * m
    if back is not None:
        reps = (-(-H // back.shape[0]), -(-W // back.shape[1]), 1)
        b = np.tile(back, reps)
        y0, x0 = int(rng.integers(0, b.shape[0] - H + 1)), int(rng.integers(0, b.shape[1] - W + 1))
        rgb = b[y0:y0 + H, x0:x0 + W, :3].astype(np.float32)
    else:
        c1, c2 = rng.integers(0, 256, (2, 3))
        c1 = shade(c1)
        rgb = np.broadcast_to(c1, (H, W, 3)).astype(np.float32)
        if "tex" in on and rng.random() < 0.5:
            cs, p = np.array([shade(c) for c in rng.integers(0, 256, (int(rng.integers(2, 5)), 3))]), int(rng.choice([1, 2, 4, 8]))
            rgb = np.kron(cs[rng.integers(len(cs), size=(-(-H // p), -(-W // p)))], np.ones((p, p, 1)))[:H, :W].astype(np.float32)
        elif rng.random() < 0.25:
            p = int(rng.choice([4, 8, 16]))
            yy, xx = np.mgrid[:H, :W]
            rgb = np.where((((yy // p) + (xx // p)) % 2 == 1)[..., None], c2, rgb).astype(np.float32)
    rgb = np.array(rgb)     # the flat ground is a read-only broadcast
    inst = np.zeros((H, W), np.int32)

    def card(ys, xs, fill, line):
        rgb[ys, xs] = fill
        rgb[ys, xs][[0, -1]] = rgb[ys, xs][:, [0, -1]] = line

    if "clutter" in on:
        for _ in range(int(rng.integers(1, 7))):
            kind, c, t = rng.choice(["frame", "lines", "floor"]), shade(rng.integers(0, 256, 3)), int(rng.integers(1, 4))
            if kind == "frame":
                y0, x0 = int(rng.integers(0, H // 2 + 1)), int(rng.integers(0, W // 2 + 1))
                v = rgb[y0:int(rng.integers(y0, H)) + 1, x0:int(rng.integers(x0, W)) + 1]
                v[:t] = v[-t:] = v[:, :t] = v[:, -t:] = c
            elif kind == "lines":
                q = int(rng.choice([8, 16, 24, 32]))
                rgb[::q] = c
                if rng.random() < 0.7:
                    rgb[:, ::q] = c
            else:
                rgb[int(rng.integers(H // 2, H)):] = c
    if mode in ("grid", "row") and ("cells" in on or (sheet and rng.random() < sheet)):
        fill, line = rng.integers(0, 256, (2, 3))
        fill = shade(fill)
        if mode == "grid":
            for k in range(n):
                y0, x0 = m + (k // cols) * ch, m + (k % cols) * cw
                f = shade(rng.integers(0, 256, 3), sprites[k]) if "cells" in on else fill
                card(slice(y0, y0 + ch), slice(x0, x0 + cw), f, f if "cells" in on and rng.random() < 0.5 else line)
        else:
            card(slice(m, H - m), slice(m, W - m), fill, line)
    for (y, x), a in zip(at, sprites):
        if rng.random() < (max(panel, 0.7) if "cells" in on and mode != "grid" else panel):
            # a card behind the sprite, border and all: backdrop, so every
            # card goes down before any sprite does
            pad, (h, w) = int(rng.integers(1, 5)), a.shape[:2]
            ys, xs = slice(max(0, y + m - pad), y + m + h + pad), slice(max(0, x + m - pad), x + m + w + pad)
            card(ys, xs, shade(rng.integers(0, 256, 3), a), rng.integers(0, 256, 3))
    if "clutter" in on:
        # a flat disc or diamond behind a figure, backdrop as a card is: the
        # hard3 merges read by eye were a figure fused with the sun or circle
        # behind it, and a card's straight border is the one shape a panel
        # ever taught. It may reach past the figure, as a sun does
        yy, xx = np.mgrid[:H, :W]
        for (y, x), a in zip(at, sprites):
            if rng.random() < 0.3:
                h, w = a.shape[:2]
                ry, rx = (max(2.0, d * rng.uniform(0.3, 0.9)) for d in (h, w))
                if rng.random() < 0.5:
                    ry = rx = max(ry, rx)
                u, v = np.abs(yy - (y + m + h / 2)) / ry, np.abs(xx - (x + m + w / 2)) / rx
                rgb[u + v <= 1 if rng.random() < 0.3 else u * u + v * v <= 1] = shade(rng.integers(0, 256, 3), a)
    if "clutter" in on and rng.random() < 0.7:
        from scipy import ndimage
        sh = np.zeros((H, W), bool)
        for (y, x), a in zip(at, sprites):
            if not (a[..., 3] > 0).all():
                sh[y + m:y + m + a.shape[0], x + m:x + m + a.shape[1]] |= a[..., 3] > 0
        if rng.random() < 0.5:      # a drop shadow, down and to a side
            sh, c = ndimage.shift(sh.astype(np.uint8), (int(rng.integers(1, 5)), int(rng.integers(-3, 4))), order=0) > 0, 0
        else:                       # a glow
            sh, c = ndimage.binary_dilation(sh, iterations=int(rng.integers(1, 4))), rng.integers(128, 256, 3)
        rgb[sh] = rgb[sh] * 0.5 + c * 0.5
    bare = rgb.round().astype(np.uint8) if "drop" in on else None
    for (y, x), a, p in zip(at, sprites, parts):
        y, x = y + m, x + m
        h, w = a.shape[:2]
        al = a[..., 3:4] / 255.0
        rgb[y:y + h, x:x + w] = a[..., :3] * al + rgb[y:y + h, x:x + w] * (1 - al)
        # an opaque sprite's own backdrop (a whole real card) hides what it covers
        inst[y:y + h, x:x + w] = np.where(p > 0, p + inst.max(), np.where(a[..., 3] > 0, 0, inst[y:y + h, x:x + w]))
    rgb = rgb.round().astype(np.uint8)
    if "crop" in on and min(H, W) >= 16:
        h, w = int(rng.integers(max(H // 3, min(H, 32)), H + 1)), int(rng.integers(max(W // 3, min(W, 32)), W + 1))
        y, x = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
        rgb, inst, H, W = np.ascontiguousarray(rgb[y:y + h, x:x + w]), inst[y:y + h, x:x + w].copy(), h, w
        bare = bare if bare is None else bare[y:y + h, x:x + w]
    if "drop" in on:
        gap = np.zeros((H, W), bool)
        for _ in range(int(rng.integers(2, 11))):
            h, w = int(rng.integers(1, max(2, H // 3))), int(rng.integers(1, max(2, W // 3)))
            if rng.random() < 0.3:
                h, w = (min(H, int(rng.integers(1, 3))), W) if rng.random() < 0.5 else (H, min(W, int(rng.integers(1, 3))))
            y, x = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
            if rng.random() < 0.5:
                rgb[y:y + h, x:x + w], gap[y:y + h, x:x + w] = bare[y:y + h, x:x + w], True
            else:
                rgb[y:y + h, x:x + w], inst[y:y + h, x:x + w], gap[y:y + h, x:x + w] = rng.integers(0, 256, 3), 0, False
        size, hid = np.bincount(inst.ravel()), np.bincount(inst[gap], minlength=inst.max() + 1)
        inst[gap & (hid * 2 > size)[inst]] = 0
    im = Image.fromarray(rgb)
    # all three on a 32x76 strip of ships left a smear I could not count the ships in: one kind under 48 px, two under 96
    for kind in rng.permutation(["jpeg", "resize", "palette"])[:min(int(rng.integers(1, 4)), 1 + (min(inst.shape) >= 48) + (min(inst.shape) >= 96))] \
            if "lossy" in on else ():
        if kind == "jpeg":
            import io
            buf = io.BytesIO()
            # 8x8 blocks at quality 8 leave nothing of a picture a few blocks wide
            im.save(buf, "JPEG", quality=max(int(rng.integers(8, 60)), 40 * (min(inst.shape) < 48)))
            im = Image.open(buf).convert("RGB")
        elif kind == "resize":
            f = min(max(rng.uniform(0.4, 2.2), min(1.0, 32 / min(inst.shape))), 2048 / max(inst.shape))
            size = max(8, round(inst.shape[1] * f)), max(8, round(inst.shape[0] * f))
            im, inst = im.resize(size, Image.BILINEAR), np.asarray(Image.fromarray(inst).resize(size, Image.NEAREST))
        else:
            im = im.quantize(int(rng.integers(2, 13)), dither=Image.Dither(int(rng.choice([0, 3])))).convert("RGB")
    return im, _renumber(inst)


def cells(shape, grid):
    """(rows, cols) slices of a GIF montage's frames (`image_side.meta.grid`
    with `cells`, which `clean.montage` tiles from 0,0), else the whole image.
    A `groups.record_grid` sheet stores no offset, and its gutters already
    part its frames."""
    h, w = shape
    if not grid or "cells" not in grid:
        return [(slice(0, h), slice(0, w))]
    return [(slice(r * grid["ch"], (r + 1) * grid["ch"]), slice(c * grid["cw"], (c + 1) * grid["cw"]))
            for r in range(grid["rows"]) for c in range(grid["cols"])]


LONG = 1.5      # the aspect past which a square input fails: 9 of 45 held cards missed against 2 of 195


def windows(shape):
    """(rows, cols) slices of a long image's square windows, the short side
    each, half a side apart along the long axis and the last flush with the
    end; the whole image when it is under LONG. Letterboxed, a 4:1 strip is a
    quarter of the model's input and its 100 queries; squashed, it is drawn 4x
    narrow - 6 of the 11 objb misses were a collapsed subject, 5 of them long."""
    h, w = shape
    s, n = min(h, w), max(h, w)
    if n < LONG * s:
        return [(slice(0, h), slice(0, w))]
    starts = sorted({*range(0, n - s + 1, max(1, s // 2)), n - s})
    return [(slice(0, h), slice(o, o + s)) if w > h else (slice(o, o + s), slice(0, w)) for o in starts]


def stitch(shape, cuts, held=0.5):
    """One label image from each window's cut, [(rows, cols, labels)]. A
    piece clear of the window's inner edges is placed first, since its window
    saw it whole; a piece meeting one may be half an object, so it is placed
    after and joined to the piece already there when it covers `held` of that
    piece's part of the window - the overlap, where both windows saw the same
    pixels. Otherwise it is a new piece on the pixels still free, when most
    of it is free - mostly covered, it is pieces already placed, merged."""
    H, W = shape
    first, after = [], []
    for ys, xs, lab in cuts:
        h, w = lab.shape
        inner = np.zeros((h, w), bool)
        inner[0, :], inner[-1, :] = ys.start > 0, ys.start + h < H
        inner[:, 0] |= xs.start > 0
        inner[:, -1] |= xs.start + w < W
        for k in range(1, lab.max() + 1):
            m = lab == k
            if m.any():
                (after if (m & inner).any() else first).append((-int(m.sum()), ys, xs, m))
    out, n = np.zeros(shape, np.int32), 0
    for _, ys, xs, m in sorted(first, key=lambda t: t[0]) + sorted(after, key=lambda t: t[0]):
        o = out[ys, xs]                 # a view: writes land in `out`
        under = o[m]
        j = np.bincount(under[under > 0]).argmax() if (under > 0).any() else 0
        if j and (m & (o == j)).sum() >= held * (o == j).sum():
            o[m & (o == 0)] = j
        elif (under == 0).mean() >= held:
            n += 1
            o[m & (o == 0)] = n
    return _renumber(out)


def islands(a, fg, exact, lossy=False, grid=None):
    """`pieces` of the subject mask `fg` of RGBA `a`, never across a montage
    cell. A GIF's frames keep their own opaque backdrop, so its montage is
    "alpha" only through its empty cells and each frame was one piece; a
    cell that is all subject gets its backdrop from `bg.detect`. Not the
    student mask's: the flat backdrop swapped in for it everywhere moved ~15
    of 64 rights, a white cake leaking into a white backdrop (2026-10-04).
    `exact` says `fg` is the file's alpha, whose gaps `BRIDGE` may trust."""
    from . import bg
    lab = np.zeros(fg.shape, np.int32)
    for ys, xs in cells(fg.shape, grid):
        f, ok = fg[ys, xs], exact
        if not f.size:
            continue
        if f.mean() > FULL:
            kind, _, back = bg.detect(a[ys, xs], lossy)
            if kind in ("flat", "checker"):
                f, ok = ~back, False
        p = pieces(f, bridge=BRIDGE if ok else None)
        lab[ys, xs] = np.where(p > 0, p + lab.max(), 0)
    return lab


def _dir():
    from .db import STORE
    return STORE / "obj"


def same(a, b):
    """Whether two label images cut the same pieces, whatever their numbers:
    a montage numbers per cell, so a recut can renumber without moving any."""
    if a.shape != b.shape:
        return False
    pairs = np.unique(np.stack([a.ravel(), b.ravel()]).astype(np.int64), axis=1)
    return len(pairs[0]) == len(np.unique(pairs[0])) == len(np.unique(pairs[1]))


def _cut(source, path, lossy, grid, model):
    """(pieces, subject mask) of one card. `model` is a one-slot list, so the
    student loads on the first card that needs it."""
    from . import bg
    a = bg.open_rgba(path)
    if source == "alpha":
        fg = a[..., 3] > 0
    else:
        model[:] = model or [bg.student()]
        fg = bg.subject(model[0], path, a.shape[:2], 512) >= 128
    return islands(a, fg, source == "alpha", bool(lossy), grid), fg


def _save(id_, lab, source, fg, sub=""):
    from PIL import Image
    (_dir() / sub).mkdir(exist_ok=True)
    Image.fromarray(np.minimum(lab, 65535).astype(np.uint16)).save(_dir() / sub / f"{id_}.png")
    return {"source": source, "n": int(lab.max()), "frac": round(float(fg.mean()), 3)}


def deal(db, per=100, seed=0, sources=("alpha", "student"), deck=None, cutter=None, rank=None, pool=4, width=1):
    """Deal /label?q=obj: `per` random pixel-art images of each `bg:subject`
    source, with their pieces stored beside the store as a 16-bit label PNG -
    the student's mask is a model pass, so the card's is computed now. Uniform
    within a source, so each source's right share is a rate, not a stratum.
    `deck` tags the cards (`"train"`: real student cuts graded as training
    labels, which the probes' yardstick - the first 100 - leaves out).
    `cutter(id, path, grid)` replaces `islands` with another model's labels, stamped
    as the card's `cut` so `recut` leaves it alone (`probes/objects_m2f.py --deal=`).
    `rank(path)` deals the `per` highest-scored of `pool` x `per` candidates
    instead: a deck of the cuts a model is least sure of, whose right share is
    not a rate, so it carries its own `deck` tag.
    Only images past the captioners' gate (`pg.gate_sql`): 2,552 of the first
    3,002 cards were suspects' `reject` tier, which the owner graded as images
    that should not be there (2026-10-07). With that tier in it the gate
    kept about one student image in seven; the tier left the gate the same
    day (pg.GATE). `width` widens the id slice, in thousandths, to fill a
    deck."""
    import json
    from . import bg, pg
    from .db import utcnow
    _dir().mkdir(exist_ok=True)
    model, cards = [], []
    for source in sources:
        rows = db.execute(
            "SELECT i.id, i.clean_path, i.was_lossy, s.meta->'grid' FROM image_facts f"
            " JOIN images i ON i.id = f.image_id LEFT JOIN image_side s ON s.image_id = i.id"
            " WHERE f.attr = ? AND f.source = ? AND i.state = 'live' AND i.clean_path IS NOT NULL"
            f" AND {pg.gate_sql()} AND hashint4(i.id::int # ?) % 1000 < ? AND NOT EXISTS (SELECT 1 FROM image_facts c"
            "   WHERE c.image_id = i.id AND c.attr = ?) AND EXISTS (SELECT 1 FROM image_facts m"
            "   WHERE m.image_id = i.id AND m.attr = 'medium:pixel' AND m.conf >= 0.5)"
            " LIMIT ?", (bg.SUBJECT, source, seed, width, CARD, per * (pool if rank else 1))).fetchall()
        if rank:
            score = []
            for k, r in enumerate(rows):
                try:
                    score.append(rank(r[1]))
                except Exception:
                    score.append(-1)
                if k % 100 == 99:
                    print(f"  ranked {k + 1}/{len(rows)}, {sum(x > 0 for x in score)} unsure", flush=True)
            rows = [rows[k] for k in np.argsort(score, kind="stable")[::-1][:per]]
        for k, (i, path, lossy, grid) in enumerate(rows):
            try:
                if cutter:
                    lab = cutter(i, path, grid)
                    fg = lab > 0
                else:
                    lab, fg = _cut(source, path, lossy, grid, model)
            except Exception:
                continue
            cards.append((i, _save(i, lab, source, fg) | ({"deck": deck} if deck else {})
                          | ({"cut": cutter.__name__} if cutter else {})))
            if k % 25 == 24:
                print(f"  {source}: {k + 1}/{len(rows)}", flush=True)
    now, order = utcnow(), np.random.default_rng(seed).permutation(len(cards))
    n = db.executemany(pg.FACT_KEEP, [(i, CARD, "probe:pieces", json.dumps(v), float(k), now)
                                      for k, (i, v) in zip(order, cards)]).rowcount
    db.commit()
    return n


def recut(db):
    """Cut every dealt card again with the current `islands`. A card whose
    pieces moved is re-stamped, which puts it back in the deck - its answer
    graded pieces that are gone - and one that did not keeps its answer.
    Returns (cards, re-asked)."""
    import json
    from PIL import Image
    from . import pg
    from .db import utcnow
    rows = db.execute(
        "SELECT c.image_id, c.value, c.conf, i.clean_path, i.was_lossy, s.meta->'grid'"
        " FROM image_facts c JOIN images i ON i.id = c.image_id"
        " LEFT JOIN image_side s ON s.image_id = i.id WHERE c.attr = ? ORDER BY c.image_id",
        (CARD,)).fetchall()
    model, moved = [], []
    for k, (i, v, conf, path, lossy, grid) in enumerate(rows):
        v = json.loads(v) if isinstance(v, str) else v
        if "cut" in v:
            continue    # another model's cut, not islands'
        f = _dir() / f"{i}.png"
        if k % 25 == 24:
            print(f"  {k + 1}/{len(rows)}, {len(moved)} moved", flush=True)
        try:
            lab, fg = _cut(v["source"], path, lossy, grid, model)
        except Exception:
            continue
        if f.exists() and same(np.asarray(Image.open(f)), lab):
            continue
        moved.append((i, CARD, "probe:pieces", json.dumps(v | _save(i, lab, v["source"], fg)), conf, utcnow()))
    db.executemany(pg.FACT, moved)
    db.commit()
    return len(rows), len(moved)


def card_png(id_, path, sub="", key=None):
    """The image and its pieces side by side at one integer NEAREST scale,
    each piece one flat colour over a dimmed copy, the background darkened.
    None when the card was not dealt or the file has changed shape since.
    `sub` is a second cut's folder (`B`), which no fix applies to; `key` is
    the crop of a join card (`crops`)."""
    import io
    from PIL import Image
    from . import bg
    f = _jfile(id_) if sub == J else _dir() / sub / f"{id_}.png"
    if not f.exists():
        return None
    # a card fixed by `join` shows the fix, so a second tap builds on the first
    src = _jfile(id_, True) if sub == J and _jfile(id_, True).exists() else \
        _fixed(id_) if _fixed(id_).exists() and not sub else f
    # keyed on the label's mtime, so a `join` fix re-renders and nothing else does
    ck = (id_, sub, key, str(src), src.stat().st_mtime_ns)
    if ck in _CARDS:
        return _CARDS[ck]
    st = join_state(id_) if sub == J else None
    lab = st["obj"] if st else np.asarray(Image.open(src))
    # a tap card is one object, and what the owner checks is the part a tap
    # made: coloured by object it was a darker line inside one colour
    hue = st["piece"] if st else lab
    a = bg.open_rgba(path)
    if lab.shape != a.shape[:2]:
        return None
    if st:
        y0, y1, x0, x1 = st["boxes"][int(key) - 1]
        own = st["card"][y0:y1, x0:x1] == int(key)
        a, lab, hue, st = a[y0:y1, x0:x1], lab[y0:y1, x0:x1], hue[y0:y1, x0:x1], {k: st[k][y0:y1, x0:x1] for k in ("piece", "bad")}
    # golden-angle hues, so neighbouring labels never share a colour
    h = (np.arange(int(hue.max()) + 1) * 0.618) % 1
    pal = (np.stack([np.cos(2 * np.pi * (h - t)) for t in (0, 1 / 3, 2 / 3)], 1) * 90 + 150).astype(np.uint16)
    # integer blends (piece 179/256, image 77/256, backdrop a quarter): the
    # float64 version took 1.45s of a 4.5 MP sheet's 2.2s card, which with
    # the PNG's 0.54s was the owner's wait between big cards; this is 0.4s
    # and differs by at most 1 in a channel
    al = a[..., 3:4].astype(np.uint16)
    base = ((a[..., :3] * al + 40 * (255 - al)) // 255).astype(np.uint8)
    over = np.where(lab[..., None] > 0, ((77 * base.astype(np.uint16) + 179 * pal[hue]) >> 8).astype(np.uint8),
                    base >> 2)
    if st:
        # a join card colours by object; a part is a darker line inside its
        # object's colour, and a piece marked bad is flat grey
        p, edge = st["piece"], np.zeros(lab.shape, bool)
        edge[:, 1:] |= (p[:, 1:] != p[:, :-1]) & (lab[:, 1:] == lab[:, :-1])
        edge[1:] |= (p[1:] != p[:-1]) & (lab[1:] == lab[:-1])
        over = np.where((edge & (lab > 0))[..., None], over >> 1, over)
        over = np.where(st["bad"][..., None], np.uint8(110), over)
        # a neighbouring crop's pieces, in view for a join across the cut: dimmed, they are that card's to grade
        over = np.where((own | (lab == 0))[..., None], over, over >> 1)
    k = max(1, min(16, 384 // max(lab.shape)))
    both = np.concatenate([base, np.full((lab.shape[0], max(1, 4 // k), 3), 255, np.uint8), over], 1)
    im = Image.fromarray(both)
    buf = io.BytesIO()
    # level 3: 0.4s against level 6's 0.7s on that sheet, for an 11% larger file
    im.resize((im.width * k, im.height * k), Image.NEAREST).save(buf, "PNG", compress_level=3)
    while len(_CARDS) >= 48:
        _CARDS.pop(next(iter(_CARDS)), None)
    _CARDS[ck] = buf.getvalue()
    return _CARDS[ck]


# rendered cards, oldest first: `warm` fills it ahead of the deck, so a big
# sheet's render is paid while the owner grades the card before it
# ponytail: 48 cards in process memory (~3 MB each at worst); a disk cache if browse restarts often
_CARDS = {}


def warm(ids_paths, sub=""):
    """Render cards into `_CARDS` ahead of being asked for them."""
    for i, path in ids_paths:
        try:
            card_png(i, path, sub)
        except Exception:
            pass


# a second model's cut of an image whose card is already graded (/label?q=objb,
# entry 127): its own fact, answer task and label folder, so the graded card,
# its label and its fix - which are training labels - are never touched
CARD_B, B = "objb:card", "b"


# every objb cut the owner graded right, kept past the next deal, which
# rewrites `B`: the held yardstick's other answers (entry 127). Of the 73
# held misses graded, 50 were right - 19 a different subject extent, 22 a
# coarser level of the same tree - so one stored cut per card scored a
# convention, not an error
ALT = "alt"


def keep_rights(db):
    """Copy each `B` cut whose last answer since its deal is right into
    `ALT` as `<id>-<hash>.png` - named by content, so it is idempotent and
    two models' right cuts of one card both stay. Returns how many are kept."""
    import hashlib
    (_dir() / ALT).mkdir(exist_ok=True)
    for i, in db.execute(
            "SELECT f.image_id FROM image_facts f WHERE f.attr = ? AND (SELECT a.value FROM answers a"
            " WHERE a.image_id = f.image_id AND a.task = 'f:objb' AND a.at >= f.at ORDER BY a.at DESC LIMIT 1) = 'right'",
            (CARD_B,)).fetchall():
        b = (_dir() / B / f"{i}.png").read_bytes()
        out = _dir() / ALT / f"{i}-{hashlib.sha1(b).hexdigest()[:8]}.png"
        if not out.exists():
            out.write_bytes(b)
    return len(list((_dir() / ALT).glob("*.png")))


def refs(id_):
    """A card's right cuts as label PNGs: its own (the fix when there is one)
    first, then every kept objb right (`keep_rights`)."""
    return [_fixed(id_) if _fixed(id_).exists() else _dir() / f"{id_}.png",
            *sorted((_dir() / ALT).glob(f"{id_}-*.png"))]


def _fixed(id_):
    """A card's hand-fixed label: `probes/objects_m2f.py --cards` trains on it
    in place of the dealt cut, and draws it 4x."""
    return _dir() / "fixed" / f"{id_}.png"


def _taps(shape, pts):
    """`pts` - (x, y) in `card_png`'s pixels, either half - as (row, column)
    of the label, those off the image dropped."""
    H, W = shape
    # card_png's geometry: image | separator | overlay, at one integer scale
    k = max(1, min(16, 384 // max(H, W)))
    sep = max(1, 4 // k)
    out = []
    for x, y in pts:
        u, v = int(x) // k, int(y) // k
        u = u - W - sep if u >= W + sep else u
        if 0 <= v < H and 0 <= u < W:
            out.append((v, u))
    return out


def join(id_, path, pts):
    """Join the pieces under `pts` - (x, y) in `card_png`'s pixels, either half
    - into one, written as the card's fixed label; `pts` empty drops the fix.
    The m2f deck's splits (hair, a held sword) were fixed by hand at 14 of 49
    wrongs, which a tap on the card does while it is graded. Returns whether
    anything changed."""
    from PIL import Image
    f = _fixed(id_)
    if not pts:
        if f.exists():
            f.unlink()
        return True
    lab = np.asarray(Image.open(f if f.exists() else _dir() / f"{id_}.png")).astype(np.int32)
    got = {int(lab[v, u]) for v, u in _taps(lab.shape, pts) if lab[v, u]}
    if len(got) < 2:
        return False
    lab = np.where(np.isin(lab, list(got)), min(got), lab)
    f.parent.mkdir(exist_ok=True)
    Image.fromarray(_renumber(lab).astype(np.uint16)).save(f)
    return True


# --- join cards: the model proposes, the owner joins ------------------------------------------

# /label?q=objj (entry 127, 2026-10-08): the model's top-level cut with the
# finer one under it, and the owner's taps make the label - the whole-card
# grades could only say a cut was wrong, and a pair card asked about pieces a
# rule had chosen. Two levels, because "these are one" has two meanings the
# owner asked to keep apart: `join` (the split was useless: one piece) and
# `group` (each piece is right, together they are one object: its parts).
# Dealt top level and not finest: on the 374 held cards the finest cut is
# right after joins on 306 against 284, at a median of 8 taps a card against
# 0, so the fine pieces are one tap away (`open`) instead of on every card.
# Its own fact, answer task and folder, like `B`: `obj/<id>.png` and its fix
# are training labels `merged_card` still reads
CARD_J, J = "objj:card", "j"
OPS = ("tap", "join", "group", "open", "cut", "line", "bad", "drop")
# A join card is a crop of its image, and an image is as many cards as it
# takes: the owner grades on a phone, and of the 280 whole-image cards first
# dealt 84 had over 12 pieces and 48 were over 1024 px (p50 48 pieces, the
# largest 1,162) - "not really possible" (2026-10-08). Cut by where the pieces
# lie and not by the sheet's grid, which 30 of the 280 had stored.
CROP_N = 12         # pieces on a card
# ...and a card's side in its smaller pieces' sides (their lower quartile): a
# piece is a thumb's width of half a phone screen. A fixed 384 px instead
# made 3,198 cards of the 279 images at a median of ONE piece each
CROP_REACH = 10
CROP_SIDE = 384     # an object under this is never cut by its parts
CROP_PER = 8                    # cards dealt of one image: a sheet's 100th crop is its first again


def _jfile(id_, fixed=False):
    return _dir() / J / ("fixed" if fixed else "") / f"{id_}.npz"


def crops(top, fine, n=CROP_N, reach=CROP_REACH, side=CROP_SIDE):
    """(card, boxes): the 1-based crop that owns each piece's pixels, and each
    crop's (y0, y1, x0, x1) with a margin. The pieces are halved along their
    longer spread until a group is `n` of them no further apart than `reach`
    of their own sides, so no proposed object is cut by a card's edge -
    except one wider than `side` whose finer pieces would not fit a card
    either, which is cut by those: it is a merged sheet as often as one big
    drawing, and `open` on it is otherwise `fine.max()` pieces on one card."""
    from scipy import ndimage
    tb, fb = ndimage.find_objects(top), ndimage.find_objects(fine)
    under, m = {}, int(fine.max()) + 1
    # one scalar key: `np.unique(axis=1)` over the pixel pairs was most of 140 s for 279 images
    for v in np.unique(top[top > 0].astype(np.int64) * m + fine[top > 0]):
        under.setdefault(int(v // m), []).append(int(v % m))
    card, k = np.zeros(top.shape, np.uint16), 0

    def go(us):
        ext = [max(u[2][ax].stop for u in us) - min(u[2][ax].start for u in us) for ax in (0, 1)]
        if len(us) == 1 and us[0][0] is top and max(ext) > side:
            fs = [(fine, f, fb[f - 1]) for f in under[us[0][1]]]
            return go(fs) if wide(fs, ext) else leaf(us)
        if wide(us, ext):
            ax = ext[1] > ext[0]
            us = sorted(us, key=lambda u: u[2][ax].start + u[2][ax].stop)
            return go(us[:len(us) // 2]), go(us[len(us) // 2:])
        leaf(us)

    def wide(us, ext):
        small = np.percentile([max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) for _, _, sl in us], 25)
        return len(us) > n or len(us) > 1 and max(ext) > reach * small

    def leaf(us):
        nonlocal k
        k += 1
        for lab, i, sl in us:
            card[sl][lab[sl] == i] = k

    if top.max():
        go([(top, i + 1, sl) for i, sl in enumerate(tb) if sl])
    boxes = []
    for ys, xs in ndimage.find_objects(card):
        # enough ground to see what a lone 15 px piece is a piece of
        m = max(8, max(ys.stop - ys.start, xs.stop - xs.start) // 4)
        boxes.append((max(ys.start - m, 0), min(ys.stop + m, top.shape[0]), max(xs.start - m, 0), min(xs.stop + m, top.shape[1])))
    return card, np.array(boxes, np.int32).reshape(-1, 4)


def solid(top, fine):
    """`fine` with every piece a connected blob that has an interior: a
    component under 16 px, under 2% of its object, or with under a fifth of
    its pixels surviving a 3x3 erosion goes to the nearest piece that passes,
    and an object left with one is not opened at all. Of the 10,255 pieces
    first dealt under 1,656 objects 56% were disconnected and 32% a rim: the
    part queries mostly claim an object whole, and what they leave at its
    edge was dealt as a second piece ("a weird outline around the parent",
    2026-10-08)."""
    # ponytail: a real part 1-2 px wide (a sword, a whip) has no interior and is lost; a part head trained on joins is the upgrade
    from scipy import ndimage
    out, n, eight = np.zeros_like(fine), 0, np.ones((3, 3), bool)
    for t, sl in enumerate(ndimage.find_objects(top), 1):
        if sl is None:
            continue
        m, f = top[sl] == t, fine[sl]
        keep, k = np.zeros(m.shape, np.int32), 0
        for v in np.unique(f[m]):
            cc, c = ndimage.label(m & (f == v), eight)
            for j, s in enumerate(ndimage.find_objects(cc), 1):
                p = np.pad(cc[s] == j, 1)
                if p.sum() >= max(16, 0.02 * m.sum()) and ndimage.binary_erosion(p, eight).sum() >= 0.2 * p.sum():
                    k += 1
                    keep[s][p[1:-1, 1:-1]] = k
        if k > 1:
            iy, ix = ndimage.distance_transform_edt(keep == 0, return_distances=False, return_indices=True)
            keep = keep[iy, ix]
        out[sl][m] = (keep[m] if k > 1 else 1) + n
        n += max(k, 1)
    return out


def save_join(id_, top, fine, keep=False, **how):
    """Deal one image's join cards: the proposal's objects, the finer pieces
    `open` shows (each inside one object) and the crops (`how` is `crops`'s).
    Returns a fact value for each crop, `key` its number. `keep` leaves the
    owner's taps: the same proposal, cut into cards differently."""
    _jfile(id_).parent.mkdir(parents=True, exist_ok=True)
    fine = solid(top, fine)
    card, boxes = crops(top, fine, **how)
    np.savez_compressed(_jfile(id_), top=top.astype(np.uint16), fine=fine.astype(np.uint16), card=card, boxes=boxes)
    if not keep and _jfile(id_, True).exists():     # a re-deal is a new proposal; the old taps name its pieces
        _jfile(id_, True).unlink()
    return [{"key": str(g + 1), "source": "student", "n": len(np.unique(top[card == g + 1])), "of": len(boxes)}
            for g in range(len(boxes))]


def deal_join(db, cards, seed=0, per=CROP_PER):
    """Write the join deck's facts, [(image id, `save_join`'s values)]: at
    most `per` crops an image, drawn at random, in one shuffled order.
    Returns the (image id, value) dealt."""
    import json
    from . import pg
    from .db import utcnow
    rng = np.random.default_rng(seed)
    rows = [(i, v) for i, vs in cards for g in sorted(rng.permutation(len(vs))[:per]) for v in [vs[g]]]
    now, order = utcnow(), rng.permutation(len(rows))
    db.executemany(pg.FACT, [(i, CARD_J, v["key"], json.dumps(v), float(o), now) for o, (i, v) in zip(order, rows)])
    db.commit()
    return rows


# --- tap parts: three taps say where, SAM 3 says which pixels -------------------------------

# The join gestures made a part out of what the model or a colour already
# held, and the owner found them "really tedious" (2026-10-08). On 50 graded
# parts SAM 3's tracker found 36 from three taps zero-shot and 43 with the
# right one of its three masks picked, against 15 for `cut`'s colour regions
# and 12 for its own text prompts (probes/parts_teachers.py) - so a tap card
# is one object, three taps are a part, and `alt` walks the other masks.
SAM = "facebook/sam3"
TAP_SIDE = 1024         # the probe's input: the crop enlarged by an integer towards this
TAP_MIN = 256           # an object under 16x16 px has no part a finger can tap three times
_SAM, _TAP = {}, {}
_SAM_LOCK = threading.Lock()


def _sam(dev):
    # locked: browse warms it on one thread while the first tap asks on another, and two loads are 2x 3 GB
    with _SAM_LOCK:
        if dev not in _SAM:
            from transformers import Sam3TrackerModel, Sam3TrackerProcessor
            model = Sam3TrackerModel.from_pretrained(SAM).eval()
            if _heads().exists():
                import torch
                torch.nn.ModuleList([model.prompt_encoder, model.mask_decoder]).load_state_dict(torch.load(_heads(), map_location="cpu"))
            _SAM[dev] = model.to(dev), Sam3TrackerProcessor.from_pretrained(SAM)
    return _SAM[dev]


def _heads():
    """SAM's prompt encoder and mask decoder as probes/parts_sam_ft.py
    trained them on exact pixel-art parts. The vision encoder is the
    download's, so the features `tap_feats` stored serve either."""
    return _dir() / J / "heads.pt"


def _tfile(id_, key):
    return _dir() / J / "feat" / f"{id_}-{key}.npz"


def _tap_view(a):
    """A crop as SAM sees it: on grey 40 (alpha is not a colour), enlarged by
    an integer with NEAREST. Returns (image, factor)."""
    from PIL import Image
    al = a[..., 3:4].astype(np.uint16)
    im = Image.fromarray(((a[..., :3] * al + 40 * (255 - al)) // 255).astype(np.uint8))
    k = max(1, TAP_SIDE // max(im.size))
    return im.resize((im.width * k, im.height * k), Image.NEAREST), k


def tap_feats(id_, key, a, dev=None):
    """Store SAM's image features of crop `a` (RGBA): the encoder is the
    whole cost of a tap and wants the card, the decoder that reads them runs
    on a core while the pipeline keeps the GPU."""
    import torch
    from . import util
    dev = dev or util.device()
    model, proc = _sam(dev)
    px = proc(images=_tap_view(a)[0], return_tensors="pt")["pixel_values"].to(dev)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=str(dev).startswith("cuda")):
        emb = model.get_image_embeddings(px)
    _tfile(id_, key).parent.mkdir(parents=True, exist_ok=True)
    np.savez(_tfile(id_, key), *[e.float().cpu().numpy().astype(np.float16) for e in emb])


def tap_masks(id_, key, a, pts):
    """SAM's masks of crop `a` for the taps `pts` (row, column), on the
    crop's own grid, the one it scores highest first."""
    import torch
    from PIL import Image
    if not _tfile(id_, key).exists():       # a card dealt before features were: ~10 s of encoder on the CPU, once
        tap_feats(id_, key, a, "cpu")
    model, proc = _sam("cpu")
    z = np.load(_tfile(id_, key))
    k = max(1, TAP_SIDE // max(a.shape[:2]))
    size = [[a.shape[0] * k, a.shape[1] * k]]
    inp = proc(input_points=[[[[u * k + k / 2, v * k + k / 2] for v, u in pts]]], input_labels=[[[1] * len(pts)]],
               original_sizes=size, return_tensors="pt")
    with torch.no_grad():
        o = model(image_embeddings=[torch.from_numpy(z[f]).float() for f in z.files], input_points=inp["input_points"],
                  input_labels=inp["input_labels"], multimask_output=True)
    ms = proc.post_process_masks(o.pred_masks, size)[0][0].numpy() > 0
    # a native pixel is in when most of it is
    return [np.asarray(Image.fromarray(ms[i].astype(np.uint8) * 255).resize(a.shape[1::-1], Image.BOX)) >= 128
            for i in o.iou_scores[0, 0].argsort(descending=True).tolist()]


def deal_taps(db, per=CROP_PER, seed=0):
    """Deal the dropped join deck's proposals again as tap cards, one object
    a card, with SAM's features beside each (GPU). The proposal is the stored
    one - no model is run for it - and an image with a join card the owner
    answered keeps that card. Returns how many were dealt."""
    from . import bg, pg
    rows = db.execute(
        "SELECT DISTINCT c.image_id, i.clean_path FROM image_facts c JOIN images i ON i.id = c.image_id"
        f" WHERE c.attr = ? AND i.state = 'live' AND {pg.gate_sql()} AND NOT EXISTS"
        " (SELECT 1 FROM image_facts j WHERE j.image_id = c.image_id AND j.attr = ?)", (CARD_J + ":void", CARD_J)).fetchall()
    cards, arts = [], {}
    for i, path in rows:
        z, a = np.load(_jfile(i)), bg.open_rgba(path)
        if z["top"].shape != a.shape[:2]:
            continue
        # side past any image: an object is never cut by its parts here, the parts are what the taps make
        vals = save_join(i, z["top"], z["fine"], n=1, side=1 << 30)
        card = np.load(_jfile(i))["card"]
        size = np.bincount(card.ravel(), minlength=len(vals) + 1)
        cards.append((i, [v | {"cut": "tap"} for v in vals if size[int(v["key"])] >= TAP_MIN]))
        arts[i] = a
    dealt = deal_join(db, cards, seed, per)
    for n, (i, v) in enumerate(dealt):
        y0, y1, x0, x1 = join_state(i)["boxes"][int(v["key"]) - 1]
        tap_feats(i, v["key"], arts[i][y0:y1, x0:x1])
        if n % 100 == 99:
            print(f"  features {n + 1}/{len(dealt)}", flush=True)
    return len(dealt)


def join_state(id_):
    """A join card as it stands: `obj` (the object each pixel belongs to),
    `piece` (the finest graded unit - an object's parts when it has several),
    `bad` (pieces whose outline is wrong: training ignores them), `taps`
    (what the owner pressed for each tapped part, see `edit`) and the dealt
    `top`, `fine`, `card` and `boxes`. Untouched, every proposed object is
    one piece."""
    z = np.load(_jfile(id_))
    top = z["top"].astype(np.int32)
    st = {"top": top, "fine": z["fine"].astype(np.int32), "card": z["card"], "boxes": z["boxes"]}
    f = _jfile(id_, True)
    if f.exists():
        e = np.load(f)
        # cards edited before 2026-10-13 hold the parts and not the taps that made them
        taps = e["taps"] if "taps" in e.files else np.zeros((0, 5), np.int32)
        return st | {"obj": e["obj"].astype(np.int32), "piece": e["piece"].astype(np.int32), "bad": e["bad"], "taps": taps}
    return st | {"obj": top.copy(), "piece": top.copy(), "bad": np.zeros(top.shape, bool), "taps": np.zeros((0, 5), np.int32)}


# ponytail: one lock for every card; a lock per image if two people ever label at once
_EDIT = threading.Lock()


def _serial(f):
    """`edit` reads a card, changes it and writes it back, and browse answers
    each request on its own thread: two taps 60 ms apart wrote 5695987's file
    at once and left it unreadable (2026-10-08)."""
    @functools.wraps(f)
    def g(*a, **k):
        with _EDIT:
            return f(*a, **k)
    return g


@_serial
def edit(id_, op, pts, key=1, path=None, alt=0):
    """One gesture on crop `key` of a join card, `pts` as `join` takes them.
    `tap`: SAM's mask for the taps, clipped to the object under the first,
    becomes a part of it - a parent contains its child because the child is
    cut out of it; `alt` > 0 takes the last tap back and makes SAM's next
    mask the part instead. The taps are kept beside the part - rows of
    `taps`: crop, the part's label in `piece`, which of SAM's masks, row,
    column in the image - because the part alone cannot score a tap model or
    train one: only the result was stored, so the owner's first taps are a
    mask with no prompt (entry 127). `join`: the two tapped pieces become one piece. `group`: their objects
    become one, the pieces kept as its parts. `open`: the tapped piece is
    replaced by the finer pieces dealt under it, each its own object. `cut`:
    the one-colour region under the tap (of the image at `path`) leaves its
    piece as a part of the same object - a foot the model left in the body
    had no gesture: `open` found nothing finer, and grouping the loose foot
    to it made "body + a foot" a part (2026-10-08). `line`: the piece the
    stroke between the two taps crosses most falls apart along it, into parts
    of the same object - `cut` reads colour, and a foot is the body's colour
    ("does not work if foot is the same colour", 2026-10-08). `bad`:
    the tapped piece's outline is wrong (again: it is not). `drop`: the
    crop's pieces back to the deal. Returns whether anything changed."""
    st = join_state(id_)
    obj, piece, bad, taps = st["obj"], st["piece"], st["bad"], st["taps"]
    y0, y1, x0, x1 = st["boxes"][int(key) - 1]
    at = [(v + y0, u + x0) for v, u in _taps((y1 - y0, x1 - x0), pts) if piece[v + y0, u + x0]]
    if op == "drop":
        # ponytail: a neighbour's piece joined to one of these stays joined to it; whole-image undo if that bites
        own = st["card"] == int(key)
        obj[own] = piece[own] = st["top"][own]
        bad[own] = False
        taps = taps[taps[:, 0] != int(key)]
    elif op == "tap" and at and path:
        from . import bg
        a = bg.open_rgba(path)
        if a.shape[:2] != piece.shape:
            return False
        # ponytail: the piece map before the last tap lives in this process, so `alt` after a restart stacks a second part; `x` clears it
        if alt and (id_, int(key)) in _TAP:
            piece = _TAP[id_, int(key)].copy()
        _TAP.clear()
        _TAP[id_, int(key)] = piece.copy()
        own = obj == obj[at[0]]
        ms = [(i, own[y0:y1, x0:x1] & m) for i, m in enumerate(tap_masks(id_, key, a[y0:y1, x0:x1], [(v - y0, u - x0) for v, u in at]))]
        # all of an object is not a part of it: tapped high on a milk carton, SAM's first mask was the carton less 20 px
        ms = [(i, m) for i, m in ms if m.any() and m.sum() < FULL * own.sum()]
        if not ms:
            return False
        which, m = ms[alt % len(ms)]
        new = max(int(obj.max()), int(piece.max())) + 1
        piece[y0:y1, x0:x1][m] = new
        # `alt` and `drop` hand a label out again, and its old taps made a part that is gone
        taps = np.concatenate([taps[taps[:, 1] != new], [(int(key), new, which, v, u) for v, u in at]]).astype(np.int32)
    elif op in ("join", "group") and len(at) >= 2:
        (a, b) = at[:2]
        if (obj if op == "group" else piece)[a] == (obj if op == "group" else piece)[b]:
            return False
        obj[obj == obj[b]] = obj[a]
        if op == "join":
            piece[piece == piece[b]] = piece[a]
    elif op == "open" and at:
        m = piece == piece[at[0]]
        new = np.unique(st["fine"][m], return_inverse=True)[1] + max(int(obj.max()), int(piece.max())) + 1
        if new.max() == new.min():
            return False
        obj[m] = piece[m] = new
    elif op == "cut" and at and path:
        # ponytail: exact colour, so an outline is one region round the whole sprite and a lossy file's is a pixel; a drawn lasso if that bites
        from scipy import ndimage
        from . import bg
        a = bg.open_rgba(path)
        if a.shape[:2] != piece.shape:
            return False
        m = piece == piece[at[0]]
        cc = ndimage.label(m & (a == a[at[0]]).all(-1))[0]
        if (cc == cc[at[0]]).sum() == m.sum():
            return False
        piece[cc == cc[at[0]]] = max(int(obj.max()), int(piece.max())) + 1
    elif op == "line" and len(pts) >= 2:
        from PIL import Image, ImageDraw
        from scipy import ndimage
        ends = _taps((y1 - y0, x1 - x0), pts)[:2]      # either end may be off every piece: a stroke has to overshoot to sever
        if len(ends) < 2:
            return False
        im = Image.new("1", piece.shape[::-1])
        ImageDraw.Draw(im).line([(u + x0, v + y0) for v, u in ends], fill=1)
        seg = np.array(im)
        under = piece[seg & (piece > 0)]
        if not under.size:
            return False
        m = piece == np.bincount(under).argmax()
        # 4-connected, which a one-pixel diagonal stroke still separates
        cc, n = ndimage.label(m & ~seg)
        if n < 2:
            return False
        # the stroke's own pixels go to whichever side is nearest
        near = ndimage.distance_transform_edt(cc == 0, return_distances=False, return_indices=True)
        cc = np.where(m, cc[tuple(near)], 0)
        keep = np.bincount(cc[m]).argmax()
        piece[m & (cc != keep)] = cc[m & (cc != keep)] + max(int(obj.max()), int(piece.max()))
    elif op == "bad" and at:
        m = piece == piece[at[0]]
        bad[m] = ~bad[m].any()
    else:
        return False
    f = _jfile(id_, True)
    f.parent.mkdir(exist_ok=True)
    # written beside and renamed: a reader that met the half-written file died of "Bad CRC-32 for file 'piece.npy'"
    tmp = f.with_name(f.stem + ".tmp.npz")
    np.savez_compressed(tmp, obj=obj.astype(np.uint16), piece=piece.astype(np.uint16), bad=bad, taps=taps)
    tmp.replace(f)
    return True


def join_card(id_, a, keys):
    """(RGBA, top level, parts) of a join card's crops `keys` as the owner
    left them, the triple `merged_card` returns: an object of one piece is
    itself at the parts level, an object of several has each as its own label
    there, and a piece marked bad goes transparent - its object is real and
    its outline is not, which is neither an object's label nor the
    backdrop's. So does every piece of a crop not in `keys`: not graded."""
    st = join_state(id_)
    out = st["bad"] | (st["card"] > 0) & ~np.isin(st["card"], [int(k) for k in keys])
    top = np.where(out, 0, st["obj"])
    # an object's piece count: its distinct (object, piece) pairs
    pairs = np.unique(np.stack([top.ravel(), st["piece"].ravel()]), axis=1)
    many = np.bincount(pairs[0], minlength=int(top.max()) + 1) > 1
    many[0] = False
    a = a.copy()
    a[out, 3] = 0
    return a, top, np.where(many[top], st["piece"] + int(top.max()), top)


# --- pair cards: how two pieces relate ------------------------------------------------------

# /label?q=objp asks one thing about two highlighted pieces, zoomed to their
# box: the same thing cut in two, one a part of the other, both parts of one
# thing, or separate objects. A whole card's "merged" or "split" forces one
# flat level on a tree and was the owner's intuition at the moment of grading
# (2026-10-07); a pair has a stable answer, gives the parent pointer directly,
# and a 60-piece sheet need not be perfect to yield a label. Each pair is its
# own fact (`source` is its key) and its own 1/2 mask, so a later join or
# re-deal of the card it came from cannot move what was graded
PAIR = "objp:card"
RELS = ("same", "a_of_b", "b_of_a", "parts", "separate", "mask")


def pair_path(id_, key):
    return _dir() / "pairs" / f"{id_}-{key}.png"


def deal_joins(db, seed=0):
    """Deal the owner's joins as pair cards: every piece a `join` fix put back
    (A), against the largest piece of its group (B). A join is a top-level
    label only - some put a hat back on its wearer, others repair a cut whose
    halves mean nothing - and the answer here is what tells the two apart, so
    a part loss can train on them. Gated like every label deck."""
    from PIL import Image
    from . import pg
    pair_path(0, 0).parent.mkdir(exist_ok=True)
    live = {r[0] for r in db.execute(
        f"SELECT i.id FROM images i WHERE i.id = ANY(?) AND i.state = 'live' AND {pg.gate_sql()}",
        ([int(f.stem) for f in (_dir() / "fixed").glob("*.png")],)).fetchall()}
    cards = []
    for i in sorted(live):
        cut = _dir() / f"{i}.png"
        if not cut.exists():
            continue
        a, b = np.asarray(Image.open(cut)).astype(np.int64), np.asarray(Image.open(_fixed(i))).astype(np.int64)
        if a.shape != b.shape:
            continue
        m = (a > 0) & (b > 0)
        size, k = np.bincount(a.ravel()), 0
        for g in np.unique(b[m]):
            got = sorted(np.unique(a[m & (b == g)]), key=lambda p: -size[p])
            for p in got[1:]:
                Image.fromarray(((a == p) + 2 * (a == got[0])).astype(np.uint8)).save(pair_path(i, f"join-{k}"))
                cards.append((i, f"join-{k}"))
                k += 1
    return _deal_pairs(db, cards, "joins", seed)


def _deal_pairs(db, cards, deck, seed):
    import json
    from . import pg
    from .db import utcnow
    now, order = utcnow(), np.random.default_rng(seed).permutation(len(cards))
    n = db.executemany(pg.FACT_KEEP, [(i, PAIR, key, json.dumps({"key": key, "deck": deck}), float(o), now)
                                      for o, (i, key) in zip(order, cards)]).rowcount
    db.commit()
    return n


def sprites(a, piece, lossy=False):
    """Label image of the drawings inside `piece` (a mask over RGBA `a`): its
    `pieces` once each one's own backdrop is peeled off. A sheet's cells carry
    a second backdrop colour the image's border never shows, and a model's
    mask clips one to a blob, so the fill is read off the island's own rim,
    not a box's: the one colour on half of it (`bg.BORDER_FLAT`), where it is
    connected to that rim. An outline is one colour on the rim as well and
    is what the 3x3 opening spares - it is a pixel wide and a fill is not.
    ponytail: a sprite drawn flat to its edge with no outline would be peeled
    too, so a peel that leaves under a fifth of the island is made only of a
    box (`FULL`), which is a cell however small its sprite, and a white ghost
    keeps its body; a colour model of the sheet if that bites."""
    from scipy import ndimage
    from . import bg
    from .clean import FLAT_TOL
    fg, eight, tol = piece.copy(), np.ones((3, 3), bool), FLAT_TOL if lossy else 0
    for _ in range(4):      # a sheet's gutters, a cell's frame, its fill, a panel inside it
        p = pieces(fg)
        for j, sl in enumerate(ndimage.find_objects(p), 1):
            m = p[sl] == j
            if m.sum() < 64:
                continue
            rim, box = m & ~ndimage.binary_erosion(m, eight), m.mean() > FULL
            cols, n = np.unique(a[sl][rim], axis=0, return_counts=True)
            back = np.zeros_like(m)
            # two cells side by side are one box with two fills on its rim, so
            # a box peels each colour on a fifth of it; a blob only the one on half
            for c in cols[n >= (0.2 if box else bg.BORDER_FLAT) * rim.sum()]:
                fill = bg._close(a[sl], c, tol) & m
                cc, _ = ndimage.label(fill, eight)
                fill &= np.isin(cc, np.unique(cc[fill & rim]))
                # a box's own pixel-wide line is a cell's frame, not a sprite's outline
                wide = ndimage.binary_opening(fill, eight)
                if box:
                    back |= fill
                elif 2 * wide.sum() >= fill.sum():
                    # only the ground's wide part: a figure outlined in the
                    # ground's colour was cut along every line inside it
                    back |= ndimage.binary_dilation(wide, eight) & fill
            if back.any() and (box or 5 * (m & ~back).sum() >= m.sum()):
                fg[sl] &= ~back
    return pieces(fg)


def _flat(a, m):
    """Whether over half of mask `m` is the commonest colour on its own rim."""
    from scipy import ndimage
    cols, n = np.unique(a[m & ~ndimage.binary_erosion(m, np.ones((3, 3), bool))], axis=0, return_counts=True)
    return 2 * (a[m] == cols[n.argmax()]).all(-1).sum() > m.sum()


def deal_merged(db, seed=0, share=0.2, per=4, key="merged", only=None):
    """Deal the cards graded `merged` as pair cards: inside each stored piece,
    two neighbouring `sprites` (A and the one nearest it), at most `per` a
    card. A join repairs a split and nothing repaired a merge - 247 of 3,275
    gated grades trained nothing - and `separate` on one of these is the cut
    the join tool cannot make. An image dealt once under `key` is skipped: its
    masks are what the answers were given against.
    Both sides are cut by the backdrop, not by a model. Three deals took a
    newer model's cut of the piece, and a card graded `merged` is one the
    model family cannot cut: A was an outline, then half a skull, and B, "the
    rest of the piece", was still three ships - the owner graded 11 of 14,
    10 of 17 and 13 of 16 `mask` (2026-10-08). A sprite is dealt when it holds
    `share` of the piece's largest and a 3x3 opening leaves half of it, so
    dust and line work stay out. `only` is a preview: those ids' masks are
    written under `key` and nothing is dealt.
    Returns (pairs dealt, merged cards read, cards with a pair)."""
    from scipy import ndimage
    from PIL import Image
    from . import bg, pg
    pair_path(0, 0).parent.mkdir(exist_ok=True)
    rows = db.execute(
        "SELECT c.image_id, i.clean_path, i.was_lossy FROM image_facts c JOIN images i ON i.id = c.image_id"
        f" WHERE c.attr = ? AND i.state = 'live' AND {pg.gate_sql()} AND (SELECT a.value FROM answers a"
        " WHERE a.image_id = c.image_id AND a.task = 'f:obj' ORDER BY a.at DESC LIMIT 1) = 'merged' ORDER BY 1",
        (CARD,)).fetchall()
    cards, hit, eight = [], 0, np.ones((3, 3), bool)
    for r, (i, path, lossy) in enumerate(rows):
        cut = _dir() / f"{i}.png"
        if not cut.exists() or (only is None and pair_path(i, f"{key}-0").exists()) or (only is not None and i not in only):
            continue
        lab, a = np.asarray(Image.open(cut)).astype(np.int32), bg.open_rgba(path)
        if lab.shape != a.shape[:2]:
            continue
        back, k = bg.detect(a, bool(lossy))[2], 0
        for g, sl in enumerate(ndimage.find_objects(lab), 1):
            if sl is None or k >= per:
                continue
            p = sprites(a[sl], (lab[sl] == g) & ~back[sl], bool(lossy))
            size, box = np.bincount(p.ravel()), ndimage.find_objects(p)
            # a side that fills its box is a cell `sprites` could not peel (a
            # textured or gradient fill), and one that is mostly its own rim's
            # colour is a cell it would not (a small sprite on a large fill), a
            # letter or line art: 72 previewed box sides were 60-odd of those
            big = [j for j in range(1, len(size)) if size[j] >= max(4 * SPECK, share * size[1])
                   and 2 * ndimage.binary_opening(np.pad(p[box[j - 1]] == j, 1), eight).sum() >= size[j]
                   and size[j] <= 0.8 * p[box[j - 1]].size and not _flat(a[sl][box[j - 1]], p[box[j - 1]] == j)]
            if len(big) < 2:
                continue
            at, seen = np.array(ndimage.center_of_mass(p > 0, p, big)), set()
            for n, j in enumerate(big):
                d = ((at - at[n]) ** 2).sum(1)
                d[n] = np.inf
                b = big[int(d.argmin())]
                if k < per and (b, j) not in seen:
                    seen.add((j, b))
                    m = np.zeros(lab.shape, np.uint8)
                    m[sl] = (p == j) + 2 * (p == b)
                    Image.fromarray(m).save(pair_path(i, f"{key}-{k}"))
                    cards.append((i, f"{key}-{k}"))
                    k += 1
        hit += k > 0
        if r % 50 == 49:
            print(f"  merged cards: {r + 1}/{len(rows)} read, {len(cards)} pairs on {hit}", flush=True)
    return (cards if only is not None else _deal_pairs(db, cards, "merged", seed)), len(rows), hit


def pair_answers(db):
    """{image id: [(pair key, the owner's last answer since its deal)]} of the
    graded pair cards, gated as the deck is."""
    from . import pg
    out = {}
    for i, key, v in db.execute(
            "SELECT p.image_id, p.source, (SELECT a.value FROM answers a WHERE a.image_id = p.image_id"
            " AND a.task = 'f:objp:' || p.source AND a.at >= p.at ORDER BY a.at DESC LIMIT 1)"
            " FROM image_facts p JOIN images i ON i.id = p.image_id"
            f" WHERE p.attr = ? AND i.state = 'live' AND {pg.gate_sql()} ORDER BY 1, 2", (PAIR,)).fetchall():
        if v in RELS:
            out.setdefault(i, []).append((key, v))
    return out


PART = ("a_of_b", "b_of_a", "parts")


def pair_levels(id_, lab, rels):
    """(top level, parts) label images of a joined card from its pair answers
    (`rels`, `pair_answers`' list). A piece graded `separate` leaves the join
    at both levels: 20 of 342 joins were two things. One graded a part is its
    own label under the join at the second level, and the rest of the join is
    its sibling - which piece bears which is not kept, since the composites'
    trees name a bearer's remainder a part as well (`tree_masks`), so
    `a_of_b`, `b_of_a` and `parts` are one target. `same` stays inside its
    neighbour, and a `mask` piece belongs to no part: its join was graded
    right, its outline was not."""
    from PIL import Image
    top, fine, n = lab.copy(), lab.copy(), int(lab.max())
    for key, rel in rels:
        f = pair_path(id_, key)
        a = np.asarray(Image.open(f)) == 1 if f.exists() else None
        if a is None or a.shape != lab.shape or rel == "same":
            continue
        a &= lab > 0
        if rel == "mask":
            fine[a] = 0
            continue
        n += 1
        fine[a] = n
        if rel == "separate":
            top[a] = n
    return top, fine


def merged_card(id_, a, lab, rels, lossy=False):
    """(RGBA, top level, parts) of a card graded `merged`, from the pair cards
    dealt on it (`deal_merged`; `rels` is `pair_answers`' list): the label a
    merged grade never had. Sides graded `separate` are an object each, and a
    pair graded a part relation is one object with A a part of it. Every other
    sprite of the card is one nobody graded, so it goes transparent rather
    than into the backdrop's label; what `sprites` peeled (a cell's fill, a
    frame) stays, since that ground is what the cut merged the sprites with.
    None when no pair says what a piece is (`same`, `mask`)."""
    from PIL import Image
    from scipy import ndimage
    from . import bg
    top, fine, n = np.zeros(lab.shape, np.int32), np.zeros(lab.shape, np.int32), 0
    for key, rel in rels:
        f = pair_path(id_, key)
        m = np.asarray(Image.open(f)) if f.exists() else None
        if m is None or m.shape != lab.shape or rel not in PART + ("separate",):
            continue
        for s in ([m == 1, m == 2] if rel == "separate" else [m > 0]):
            # a sprite is A on one card and its neighbour's B on the next
            if s.any() and 2 * (top[s] > 0).sum() < s.sum():
                n += 1
                top[s & (top == 0)] = fine[s & (top == 0)] = n
        if rel != "separate":
            n += 1
            fine[(m == 1) & (top > 0)] = n
    if not n:
        return None
    a, back = a.copy(), bg.detect(a, lossy)[2]
    for g, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is not None:
            a[sl][(sprites(a[sl], (lab[sl] == g) & ~back[sl], lossy) > 0) & (top[sl] == 0), 3] = 0
    return a, top, fine


def pair_png(id_, path, key):
    """A pair card: the image cropped to the two pieces' box with a margin,
    beside the same with A orange and B blue and the rest dimmed by half -
    context, since "part of" is read off what surrounds a piece. One integer
    NEAREST scale, as `card_png`."""
    import io
    from PIL import Image
    from . import bg
    f = pair_path(id_, key)
    if not f.exists():
        return None
    lab, a = np.asarray(Image.open(f)), bg.open_rgba(path)
    if lab.shape != a.shape[:2] or not lab.any():
        return None
    ys, xs = np.nonzero(lab)
    pad = max(4, (max(ys.max() - ys.min(), xs.max() - xs.min()) + 1) // 4)
    sl = (slice(max(0, ys.min() - pad), ys.max() + pad + 1), slice(max(0, xs.min() - pad), xs.max() + pad + 1))
    lab, a = lab[sl], a[sl]
    al = a[..., 3:4].astype(np.uint16)
    base = ((a[..., :3] * al + 40 * (255 - al)) // 255).astype(np.uint8)
    pal = np.array([[0, 0, 0], [255, 140, 0], [60, 140, 255]], np.uint16)
    over = np.where(lab[..., None] > 0, ((77 * base.astype(np.uint16) + 179 * pal[lab]) >> 8).astype(np.uint8), base >> 1)
    k = max(1, min(16, 448 // max(lab.shape)))
    im = Image.fromarray(np.concatenate([base, np.full((lab.shape[0], max(1, 4 // k), 3), 255, np.uint8), over], 1))
    buf = io.BytesIO()
    im.resize((im.width * k, im.height * k), Image.NEAREST).save(buf, "PNG", compress_level=3)
    return buf.getvalue()


PIECES = "obj:pieces"


def piece_path(id_):
    """The stored label PNG of a live image's pieces, a thousand ids to a
    directory: 3.0M files in one is a directory nothing can list."""
    return _dir() / "pieces" / str(id_ // 1000) / f"{id_}.png"


def _store_one(row):
    """(id, value) for one alpha image, its pieces written as 8-bit when they
    fit, or (id, None) when the file does not decode."""
    from PIL import Image
    from . import bg
    i, path, lossy, grid = row
    try:
        a = bg.open_rgba(path)
        lab = islands(a, a[..., 3] > 0, True, bool(lossy), grid)
    except Exception:
        return i, None
    f = piece_path(i)
    f.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(lab.astype(np.uint8) if lab.max() < 256 else np.minimum(lab, 65535).astype(np.uint16)).save(f)
    return i, {"n": int(lab.max()), "frac": round(float((lab > 0).mean()), 4)}


def store(db, workers=12, commit=2000):
    """Write every live alpha image's pieces: the label PNG at `piece_path`
    and an `obj:pieces` fact {"n", "frac"} (source alpha, conf n). Only the
    alpha source, which the deck passed at 98/100; the student's pieces are
    not stored until a cut of its masks passes too (TODO 118). Resumable: the
    pending set is the alpha `bg:subject` rows with no `obj:pieces`. CPU, in
    processes - `ndimage.label` holds the GIL. Yields (done, total)."""
    import json
    from multiprocessing import get_context
    from . import bg, dupes, pg
    from .db import utcnow
    rows = db.execute(
        "SELECT i.id, i.clean_path, i.was_lossy, s.meta->'grid' FROM image_facts f"
        " JOIN images i ON i.id = f.image_id LEFT JOIN image_side s ON s.image_id = i.id"
        " WHERE f.attr = ? AND f.source = 'alpha' AND i.state = 'live' AND i.clean_path IS NOT NULL"
        " AND NOT EXISTS (SELECT 1 FROM image_facts p WHERE p.image_id = i.id AND p.attr = ?)"
        f" ORDER BY {dupes.last()}, i.id", (bg.SUBJECT, PIECES)).fetchall()
    out, done = [], 0
    with get_context("forkserver").Pool(workers) as pool:
        for i, v in pool.imap(_store_one, [tuple(r) for r in rows], chunksize=64):
            done += 1
            # an undecodable file is recorded with n = 0, or it stays pending forever
            v = v or {"n": 0, "frac": 0.0, "unreadable": True}
            out.append((i, PIECES, "alpha", json.dumps(v), float(v["n"]), utcnow()))
            if len(out) >= commit or done == len(rows):
                db.executemany(pg.FACT, out)
                db.commit()
                out = []
                yield done, len(rows)
