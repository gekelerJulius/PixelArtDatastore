"""Entry 78's input side: the native-pixel cache and the views cut from it.

Numpy only, so the loader's workers never import torch. The model, the loss
and the training loop are `visreg.py`.

**The cache.** A PNG decode + crop fed 298 img/s on cores 8-19, below the
~450 img/s the model trains at, and a 128px memmap cannot feed native-grid
locals. So every live image is stored once as its own pixels: an index plane
(uint8, or uint16 past 256 colours) plus its RGBA palette, zstd'd per image,
in shards of SHARD images. Every colour op in the augmentations is then an
edit of a palette table before one gather. RGB under alpha 0 is zeroed at
build (5.5% of live files carry junk there, and alpha is an input channel).

Two caps, both NEAREST so no colour is invented: a native side over CAP is
shrunk to CAP (6% of live images, mostly maps and screenshots; uncapped the
cache was 5.0 TB by the sample), and an image with more than 65,536 colours is
shrunk to 256 so the uint16 plane can hold it (0.37%, photos and paintings).

**The views.** One G1 (the canonical fit to 128 the SigLIP2 map is scored
against, never augmented), one G2 and LOCALS locals at 64px, all under
TODO entry 78's rule: every output pixel is an input pixel, a one-to-one
palette mapping of one, or alpha 0.
"""
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from .db import STORE

ROOT = Path(os.environ.get("PAD_VISREG") or STORE / "visreg")
SHARD = 50_000
CAP = 1024              # native side kept verbatim; bigger is NEAREST-shrunk
WIDE = 65_536           # colours a uint16 plane holds
G = 128                 # global view side
L = 64                  # local view side
LOCALS = 6
LEVEL = 3               # zstd; see ROOT/README in the sizing probe's output


# ---------------------------------------------------------------- the cache

def encode(path, source=None, sheet=0):
    """(frame bytes, h, w, n colours, grid bands or None) for one file, or for an
    image already in hand (`clean.restore`'s, for a row the pipeline never cleaned).

    The frame is the palette (n x 4 uint8) then the index plane, uncompressed;
    the builder zstd's it. `grid` is groups.geometry's lattice in the stored
    image's coordinates, for the sheet augmentations and the cell locals.
    """
    from . import groups

    im = path if isinstance(path, Image.Image) else Image.open(path)
    im.seek(0)
    im = im.convert("RGBA")     # a P image's transparency index becomes alpha here
    grid = None
    if sheet and sheet > 0:
        # the raw lattice, not `geometry`'s verdict: the row already says sheet, and
        # today's detector finds no grid at all in 161 of 200 flagged rows
        # (2026-09-25), so the weak and suspect lattices are most of what is left.
        a = np.asarray(im)
        grid = (groups.fixed_grid(a, *groups.SOURCE_GRIDS[source]) if source in groups.SOURCE_GRIDS
                else groups._grid(a, groups._bg_mask(a)))
    side = max(im.size)
    if side > CAP:
        f = CAP / side
        im = im.resize((max(1, round(im.width * f)), max(1, round(im.height * f))),
                       Image.NEAREST)
        if grid:
            grid = tuple([(int(a * f), int(b * f)) for a, b in axis] for axis in grid)
    a, pal, idx = _palettise(np.asarray(im))
    if pal is None:             # > WIDE colours: shrink until a uint16 plane holds it
        im = im.resize((min(im.width, 256), min(im.height, 256)), Image.NEAREST)
        grid = None
        a, pal, idx = _palettise(np.asarray(im))
    h, w = idx.shape
    return pal.tobytes() + idx.tobytes(), h, w, len(pal), _flat(grid)


def _palettise(a):
    a = a.copy()
    a[a[..., 3] == 0] = 0
    u = a.view(np.uint32)[..., 0]
    pal, inv = np.unique(u, return_inverse=True)
    if len(pal) > WIDE:
        return a, None, None
    idx = inv.reshape(u.shape).astype(np.uint8 if len(pal) <= 256 else np.uint16)
    return a, pal.view(np.uint8).reshape(-1, 4), idx


def _flat(grid):
    """Bands as one int32 run: [nrows, ncols, r0, r1, ..., c0, c1, ...]."""
    if not grid:
        return None
    rows, cols = grid
    return np.array([len(rows), len(cols), *np.ravel(rows), *np.ravel(cols)], np.int32)


def _job(args):
    import zstandard
    id_, path, source, sheet = args
    try:
        frame, h, w, n, grid = encode(path, source, sheet)
    except Exception as e:      # a file the pipeline has not marked yet; skip, say so
        return id_, None, str(e)
    return id_, (zstandard.ZstdCompressor(level=LEVEL).compress(frame), h, w, n, grid), None


def listing(db):
    """The frozen row list: (ids, paths, sources, sheets). Frozen on first use so a
    resumed build's shards still mean the same rows; arrivals wait for a rebuild."""
    f = ROOT / "rows.npz"
    if not f.exists():
        ROOT.mkdir(parents=True, exist_ok=True)
        r = db.execute("SELECT id, clean_path, coalesce(source, ''), coalesce(sheet, 0)"
                       " FROM images WHERE state = 'live' AND clean_path IS NOT NULL"
                       " ORDER BY id").fetchall()
        np.savez(f, ids=np.array([x[0] for x in r], np.int64),
                 paths=np.array([x[1] for x in r]), sources=np.array([x[2] for x in r]),
                 sheets=np.array([x[3] for x in r], np.int32))
    z = np.load(f)
    return z["ids"], z["paths"], z["sources"], z["sheets"]


def build(db, limit=None, progress=print):
    """Write every shard not yet on disk. Resumable per shard; prints every 10k."""
    import time
    from .util import imap

    ids, paths, sources, sheets = listing(db)
    n = len(ids) if limit is None else min(limit, len(ids))
    t0, done = time.time(), 0
    for s in range(0, n, SHARD):
        out = ROOT / f"shard-{s // SHARD:04d}"
        if out.with_suffix(".npz").exists():
            continue
        e = min(s + SHARD, n)
        jobs = [(int(ids[i]), paths[i], sources[i], int(sheets[i])) for i in range(s, e)]
        off, hw, npal, gri, gr, bad = [0], [], [], [], [0], []
        with open(out.with_suffix(".bin.tmp"), "wb") as fh:
            for k, (id_, got, err) in enumerate(imap(_job, jobs, chunksize=32)):
                if got is None:
                    bad.append((id_, err))
                    got = (b"", 0, 0, 0, None)
                blob, h, w, npl, grid = got
                fh.write(blob)
                off.append(off[-1] + len(blob))
                hw.append((h, w))
                npal.append(npl)
                gri.append(len(gr) - 1 if grid is not None else -1)
                if grid is not None:
                    gr.extend(grid)
                done += 1
                if done % 10_000 == 0:
                    r = done / (time.time() - t0)
                    progress(f"  visreg cache: {s + k + 1:,}/{n:,} {r:.0f} img/s,"
                             f" {(n - s - k - 1) / r / 3600:.1f}h left")
        os.replace(out.with_suffix(".bin.tmp"), out.with_suffix(".bin"))
        # npz last: its existence is what marks the shard done
        np.savez(out, ids=ids[s:e], off=np.array(off, np.int64),
                 hw=np.array(hw, np.int32).reshape(-1, 2), npal=np.array(npal, np.int32),
                 gri=np.array(gri, np.int32), gr=np.array(gr[1:], np.int32),
                 bad=json.dumps(bad))
        if bad:
            progress(f"  shard {s // SHARD}: {len(bad)} unreadable, e.g. {bad[0]}")


class Cache:
    """Random access to the built shards: `get(i)` -> (index plane, palette, grid)."""

    def __init__(self, root=None):
        self.files = sorted(Path(root or ROOT).glob("shard-*.npz"))
        z = [np.load(f) for f in self.files]
        self.ids = np.concatenate([a["ids"] for a in z])
        self.shard = np.concatenate([np.full(len(a["ids"]), k, np.int32) for k, a in enumerate(z)])
        self.pos = np.concatenate([np.arange(len(a["ids"]), dtype=np.int32) for a in z])
        self.off = [a["off"] for a in z]
        self.hw = np.concatenate([a["hw"] for a in z])
        self.npal = np.concatenate([a["npal"] for a in z])
        self.gri = [a["gri"] for a in z]
        self.gr = [a["gr"] for a in z]
        self._mm, self._dz = {}, None

    def __len__(self):
        return len(self.ids)

    def get(self, i):
        import zstandard
        k, p = self.shard[i], self.pos[i]
        if k not in self._mm:   # opened lazily: each loader worker gets its own map
            self._mm[k] = np.memmap(self.files[k].with_suffix(".bin"), np.uint8, "r")
        if self._dz is None:
            self._dz = zstandard.ZstdDecompressor()
        a, b = self.off[k][p], self.off[k][p + 1]
        (h, w), n = self.hw[i], self.npal[i]
        raw = np.frombuffer(self._dz.decompress(self._mm[k][a:b].tobytes()), np.uint8)
        pal = raw[:n * 4].reshape(n, 4)
        idx = raw[n * 4:].view(np.uint8 if n <= 256 else np.uint16).reshape(h, w)
        g = self.gri[k][p]
        grid = None
        if g >= 0:
            r = self.gr[k]
            nr, nc = r[g], r[g + 1]
            rows = r[g + 2:g + 2 + 2 * nr].reshape(-1, 2)
            grid = (rows, r[g + 2 + 2 * nr:g + 2 + 2 * nr + 2 * nc].reshape(-1, 2))
        return idx, pal, grid


def targets(db, cache):
    """SigLIP2's stored vector per cache row, as a (N, 1152) fp16 memmap in cache
    order, plus a mask of the rows that have one. Built once, from one COPY."""
    from . import dupes

    f, m = ROOT / "targets.npy", ROOT / "targets-has.npy"
    if not m.exists() or len(np.load(m)) != len(cache):   # built on a partial cache
        ids, v = dupes.vectors(db, device="cpu")
        j = np.searchsorted(ids, cache.ids)
        j = np.minimum(j, len(ids) - 1)
        has = ids[j] == cache.ids
        out = np.lib.format.open_memmap(f, "w+", np.float16, (len(cache), v.shape[1]))
        v = v.numpy()
        for s in range(0, len(cache), 500_000):   # chunked: one fancy index is a copy of it all
            e = min(s + 500_000, len(cache))
            out[s:e] = np.where(has[s:e, None], v[j[s:e]], 0)
        out.flush()
        np.save(m, has)
    return np.load(f, mmap_mode="r"), np.load(m)


def held_out(db, cache, share=10):
    """Mask of cache rows whose pixilart author is held out: 1 in `share` of the
    authors with >= 5 live images, by a hash of the name so it never moves."""
    f = ROOT / "held.npy"
    if not f.exists() or len(np.load(f)) != len(cache):
        r = db.execute(
            "WITH a AS (SELECT s.image_id, s.meta->>'author' au FROM image_side s"
            " JOIN images i ON i.id = s.image_id WHERE i.state = 'live'"
            " AND i.source = 'pixilart' AND s.meta->>'author' IS NOT NULL)"
            " SELECT image_id FROM a WHERE au IN (SELECT au FROM a GROUP BY au"
            f"  HAVING count(*) >= 5) AND ('x' || substr(md5(au), 1, 8))::bit(32)::int % {share} = 0"
        ).fetchall()
        np.save(f, np.isin(cache.ids, np.array([x[0] for x in r], np.int64)))
    return np.load(f)


# ------------------------------------------------------------ OKLab (palette)

_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])
_M1i, _M2i = np.linalg.inv(_M1), np.linalg.inv(_M2)


def to_lab(rgb):
    """sRGB uint8 (n, 3) -> OKLab (n, 3), L in [0, 1]. Björn Ottosson's matrices;
    no installed package has OKLab and this is two of them."""
    c = rgb / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return np.cbrt(c @ _M1.T) @ _M2.T


def to_rgb(lab):
    c = ((lab @ _M2i.T) ** 3) @ _M1i.T
    c = np.clip(c, 0, 1)
    c = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
    return np.clip(np.rint(c * 255), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- the views

SIZES = ((16, 4), (32, 2), (64, 1))     # local window side, NEAREST factor to L


def _with_t(idx, pal):
    """The palette with a transparent entry T, so padding, cut cells and cutouts are
    an index like any other. Appended only if no colour already has alpha 0."""
    z = np.flatnonzero(pal[:, 3] == 0)
    if len(z):
        return idx, pal, int(z[0])
    pal = np.vstack([pal, np.zeros((1, 4), np.uint8)])
    if len(pal) == 257:
        idx = idx.astype(np.uint16)
    elif len(pal) > WIDE:
        idx = idx.astype(np.int32)
    return idx, pal, len(pal) - 1


def _pos(n, step, phase, m):
    p = np.floor(phase + step * np.arange(m)).astype(np.int64)
    return p[p < n]


def fit(plane, t, side, rng=None):
    """(side x side plane, integer factor). With no `rng` it is the canonical view:
    the largest integer NEAREST enlargement, or a NEAREST shrink sampling pixel
    centres, centred. With one, G2's placement: factor kmax or kmax-1, or a shrink
    at a random sampling phase so each epoch drops different rows, at a random
    integer offset."""
    h, w = plane.shape
    s = max(h, w)
    if s <= side:
        kmax = side // s
        k = kmax if rng is None else int(rng.choice((max(1, kmax - 1), kmax)))
        p = plane.repeat(k, 0).repeat(k, 1) if k > 1 else plane
    else:
        step, k = s / side, 1
        ph = step / 2 if rng is None else rng.uniform(0, step)
        m = int(np.ceil(s / step))
        p = plane[np.ix_(_pos(h, step, ph, m), _pos(w, step, ph, m))]
    out = np.full((side, side), t, plane.dtype)
    ph_, pw_ = p.shape
    y = (side - ph_) // 2 if rng is None else int(rng.integers(0, side - ph_ + 1))
    x = (side - pw_) // 2 if rng is None else int(rng.integers(0, side - pw_ + 1))
    out[y:y + ph_, x:x + pw_] = p
    return out, k


def _crop(plane, y, x, s, t):
    h, w = plane.shape
    out = np.full((s, s), t, plane.dtype)
    y0, x0, y1, x1 = max(y, 0), max(x, 0), min(y + s, h), min(x + s, w)
    if y1 > y0 and x1 > x0:
        out[y0 - y:y1 - y, x0 - x:x1 - x] = plane[y0:y1, x0:x1]
    return out


def local(plane, t, vis, rng, tries=4):
    """A native-grid window, NEAREST xk to L. A window under 10% opaque is redrawn:
    an empty view is identical across images and would teach a false invariance."""
    h, w = plane.shape
    ok = [z for z in SIZES if z[0] <= max(h, w)] or [SIZES[0]]
    best = (-1.0, None, 1)
    for _ in range(tries):
        s, k = ok[rng.integers(len(ok))]
        y = int(rng.integers(min(0, h - s), max(0, h - s) + 1))
        x = int(rng.integers(min(0, w - s), max(0, w - s) + 1))
        win = _crop(plane, y, x, s, t)
        f = vis[win].mean()
        if f > best[0]:
            best = (f, win, k)
        if f >= 0.1:
            break
    _, win, k = best
    return (win.repeat(k, 0).repeat(k, 1) if k > 1 else win), k


def _cells(grid):
    rows, cols = grid
    return [(int(r0), int(r1), int(c0), int(c1)) for r0, r1 in rows for c0, c1 in cols]


def sheet(plane, t, cells, rng):
    """p 0.2 permute the cells when all are one size; p 0.3 drop 10-30% of them to
    alpha 0, keeping >= 2."""
    if len(cells) < 3:
        return plane
    plane = plane.copy()
    if rng.random() < 0.2 and len({(r1 - r0, c1 - c0) for r0, r1, c0, c1 in cells}) == 1:
        tiles = [plane[r0:r1, c0:c1].copy() for r0, r1, c0, c1 in cells]
        for (r0, r1, c0, c1), j in zip(cells, rng.permutation(len(cells))):
            plane[r0:r1, c0:c1] = tiles[j]
    if rng.random() < 0.3:
        n = min(len(cells) - 2, max(1, round(rng.uniform(0.1, 0.3) * len(cells))))
        for j in rng.choice(len(cells), n, replace=False):
            r0, r1, c0, c1 = cells[j]
            plane[r0:r1, c0:c1] = t
    return plane


def key(plane, t):
    """An opaque image whose four corners share one colour: that colour's
    border-connected region becomes alpha 0, if it is 10-90% of the area."""
    from scipy import ndimage

    c = plane[0, 0]
    if not (plane[0, -1] == c and plane[-1, 0] == c and plane[-1, -1] == c):
        return plane
    lab, _ = ndimage.label(plane == c)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    reg = np.isin(lab, edge[edge > 0])
    if not 0.1 <= reg.mean() <= 0.9:
        return plane
    return np.where(reg, plane.dtype.type(t), plane)


def remargin(plane, t, bbox, rng):
    """Trim to the alpha bbox and re-pad 0-25% of the side per edge: upload margins
    are arbitrary, so the model should drop them."""
    y0, y1, x0, x1 = bbox
    core = plane[y0:y1, x0:x1]
    h, w = core.shape
    a, b = rng.integers(0, int(0.25 * h) + 1, 2)
    c, d = rng.integers(0, int(0.25 * w) + 1, 2)
    out = np.full((h + a + b, w + c + d), t, plane.dtype)
    out[a:a + h, c:c + w] = core
    return out


def _u32(p):
    return np.ascontiguousarray(p).view(np.uint32)[:, 0]


def recolour(pal, rng, tries=4):
    """p 0.8 of a view: nudge 10-30% of the colours (dL +-0.04, chroma x0.85-1.15,
    hue fixed) or one global map (contrast, brightness, saturation), in OKLab over
    alpha > 0 entries. Redrawn if the L-order of the colours flips - the shading
    ramps - or two colours collide after rounding; after `tries`, unchanged."""
    vis = pal[:, 3] > 0
    if not 1 <= vis.sum() <= 256:
        return pal
    lab = to_lab(pal[vis, :3].astype(np.float64))
    order = np.argsort(lab[:, 0], kind="stable")
    strict = np.diff(lab[order, 0]) > 1e-6
    before = len(np.unique(_u32(pal[vis])))
    for _ in range(tries):
        new = lab.copy()
        if rng.random() < 0.5:
            pick = rng.choice(len(new), max(1, round(rng.uniform(0.1, 0.3) * len(new))), replace=False)
            new[pick, 0] += rng.uniform(-0.04, 0.04, len(pick))
            new[pick, 1:] *= rng.uniform(0.85, 1.15, (len(pick), 1))
        else:
            mu = new[:, 0].mean()
            new[:, 0] = mu + (new[:, 0] - mu) * rng.uniform(0.85, 1.15) + rng.uniform(-0.03, 0.03)
            new[:, 1:] *= rng.uniform(0.85, 1.15)
        rgb = to_rgb(new)
        got = to_lab(rgb.astype(np.float64))[order, 0]
        if (np.diff(got)[strict] < 0).any():
            continue
        out = pal.copy()
        out[vis, :3] = rgb
        if len(np.unique(_u32(out[vis]))) == before:
            return out
    return pal


def merge(pal, counts, rng):
    """The 1-2 closest same-alpha pairs under dE 0.03 fold into the more frequent:
    a smaller palette of the same drawing, which is how artists revise."""
    vis = np.flatnonzero((pal[:, 3] > 0) & (counts > 0))
    if not 8 <= len(vis) <= 256:
        return pal
    lab = to_lab(pal[vis, :3].astype(np.float64))
    d = np.linalg.norm(lab[:, None] - lab[None], axis=-1)
    d[pal[vis, 3][:, None] != pal[vis, 3][None]] = np.inf
    d[np.tril_indices(len(vis))] = np.inf
    out, used, pairs = pal.copy(), set(), int(rng.integers(1, 3))
    for f in np.argsort(d, axis=None)[:8]:
        i, j = divmod(int(f), len(vis))
        if d[i, j] >= 0.03 or len(used) >= 2 * pairs:
            break
        if i in used or j in used:
            continue
        a, b = vis[i], vis[j]
        lo, hi = (a, b) if counts[a] < counts[b] else (b, a)
        out[lo] = pal[hi]
        used |= {i, j}
    return out


def flatten(pal, rng):
    """Composite every entry over black, white, or the image's darkest or lightest
    colour, as a browser would: a glow becomes one blended colour, alpha 0 becomes
    the background, never its RGB. The view goes out opaque."""
    vis = pal[:, 3] > 0
    c = int(rng.integers(4))
    if c < 2 or not vis.any():
        bg = np.full(3, 255.0 * (c % 2))
    else:
        l = to_lab(pal[vis, :3].astype(np.float64))[:, 0]
        bg = pal[vis][np.argmin(l) if c == 2 else np.argmax(l), :3].astype(np.float64)
    a = pal[:, 3:4] / 255.0
    out = np.empty_like(pal)
    out[:, :3] = np.rint(pal[:, :3] * a + bg * (1 - a))
    out[:, 3] = 255
    return out


def cutout(v, k, rng):
    """1-3 rectangles aligned to the view's factor k, <= 30% of its opaque area,
    to alpha 0 and RGB 0."""
    s = v.shape[0]
    budget = 0.3 * (v[..., 3] > 0).sum()
    for _ in range(int(rng.integers(1, 4))):
        rh, rw = (rng.integers(1, max(1, s // k // 3) + 1, 2) * k)
        if rh * rw > budget:
            continue
        y, x = rng.integers(0, s - rh + 1) // k * k, rng.integers(0, s - rw + 1) // k * k
        v[y:y + rh, x:x + rw] = 0
        budget -= rh * rw
    return v


def g1(idx, pal):
    """The canonical view alone: what the stored vector and the map are of."""
    idx, pal, t = _with_t(idx, pal)
    return pal[fit(idx, t, G)[0]]


def views(idx, pal, grid, rng):
    """(globals (2, G, G, 4), locals (LOCALS, L, L, 4)) uint8 for one image."""
    has_alpha = pal[:, 3].min() < 255     # every cached entry is used: np.unique made it
    idx, pal, t = _with_t(idx, pal)
    g = [pal[fit(idx, t, G)[0]]]
    wide = len(pal) > 257
    plane = idx
    if not has_alpha and rng.random() < 0.1:
        plane = key(plane, t)
        has_alpha = plane is not idx
    cells = _cells(grid) if grid is not None else []
    if cells:
        plane = sheet(plane, t, cells, rng)
    vis = pal[:, 3] > 0
    bbox, counts = None, None
    if has_alpha:
        m = vis[plane]
        r, c = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
        if len(r):
            bbox = (r[0], r[-1] + 1, c[0], c[-1] + 1)

    def colours():
        nonlocal counts
        p = pal
        if not wide and rng.random() < 0.15:
            if counts is None:
                counts = np.bincount(plane.ravel(), minlength=len(pal))
            p = merge(p, counts, rng)
        if not wide and rng.random() < 0.8:
            p = recolour(p, rng)
        if has_alpha and rng.random() < 0.1:
            p = flatten(p, rng)
        return p

    def base():
        return remargin(plane, t, bbox, rng) if bbox and rng.random() < 0.5 else plane

    v, k = fit(base(), t, G, rng)
    v = colours()[v]
    g.append(cutout(v, k, rng) if rng.random() < 0.3 else v)
    loc = []
    for j in range(LOCALS):
        if cells and j % 2:
            r0, r1, c0, c1 = cells[rng.integers(len(cells))]
            v, k = fit(plane[r0:r1, c0:c1], t, L, rng)
        else:
            v, k = local(base(), t, vis, rng)
        v = colours()[v]
        loc.append(cutout(v, k, rng) if rng.random() < 0.5 else v)
    return np.stack(g), np.stack(loc)


class Views:
    """Map-style dataset over cache rows for torch's DataLoader, which takes any
    object with __len__/__getitem__ - so the workers never import torch here."""

    def __init__(self, cache, rows, train=True):
        self.cache, self.rows, self.train, self.rng = cache, rows, train, None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        idx, pal, grid = self.cache.get(r)
        if not self.train:
            return g1(idx, pal), r
        if self.rng is None:    # per worker, from fresh entropy: forked workers must differ
            self.rng = np.random.default_rng()
        a, b = views(idx, pal, grid, self.rng)
        return a, b, r
