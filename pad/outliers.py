"""Outlier scoring: which images are statistically unlike the rest of the corpus.

Two halves. `measure()` reads one cleaned image and records plain colour and
structure statistics; `scores()` turns every axis into a robust z-score
(median/MAD, not mean/sigma — a corpus full of oddities would otherwise widen
its own yardstick until nothing looks odd) and combines them.

The combination is deliberately not a max: an image that is mildly weird on
eight axes deserves review as much as one that is extreme on a single axis.
Only deviation past MILD counts, so ordinary variation contributes nothing.
"""
import contextlib

import numpy as np
from PIL import Image

from .features import _as_uint32, fit

MILD = 2.0          # |z| below this is not evidence of anything
STRONG = 3.5        # |z| above this is what the viewer calls out per image
# Discrete axes (aspect, pixel_scale, alpha_ratio) are constant across well over
# 95% of the corpus, so any deviation divides by a near-zero scale and produces
# z in the hundreds - one such axis would then order the whole view by itself.
# The cap says "as rare as this axis can tell us", which is all it can mean.
Z_MAX = 8.0

# name -> (SQL expression, log-scale?, what it measures, what LOW means, what HIGH
# means). Anything already in `images` is read from there; the rest from `stats`.
AXES = {
    "brightness":   ("s.brightness", 0, "mean luminance of the opaque pixels, 0-1",
                     "near-black art, or a sprite that is mostly shadow",
                     "washed-out or blown-out art, screenshots of white UI"),
    "contrast":     ("s.contrast", 0, "standard deviation of luminance",
                     "flat, low-contrast washes with no shading",
                     "harsh 1-bit or high-key art, or hard screenshot edges"),
    "luma_range":   ("s.luma_range", 0, "2nd-to-98th percentile luminance spread",
                     "art confined to a sliver of the tonal range",
                     "art that spans pure black to pure white"),
    "sat_mean":     ("s.sat_mean", 0, "mean HSV saturation",
                     "greyscale, lineart, or a scanned sketch",
                     "neon or fully saturated palettes"),
    "sat_std":      ("s.sat_std", 0, "spread of saturation",
                     "uniformly saturated art",
                     "a grey scene with one loud object, or a saturation gradient"),
    "cast_rg":      ("s.cast_rg", 0, "red-minus-green colour cast",
                     "a green cast — filters, screen photos, damaged scans",
                     "a red cast — same causes"),
    "cast_yb":      ("s.cast_yb", 0, "yellow-minus-blue colour cast",
                     "a blue cast, e.g. blue-hour or CRT photos",
                     "a sepia or yellowed cast, e.g. aged scans"),
    "colorfulness": ("s.colorfulness", 0, "Hasler-Susstrunk colourfulness",
                     "monochrome or near-monochrome images",
                     "rainbow palette tests and colour charts"),
    "hue_conc":     ("s.hue_conc", 0, "hue concentration (0 = every hue, 1 = one hue)",
                     "hue chaos: noise, photos, or a palette dump",
                     "a single-hue study, or a tinted screenshot"),
    "edge_density": ("s.edge_density", 0, "fraction of neighbouring pixels that differ",
                     "near-empty canvases and large flat fills",
                     "dithering, noise, JPEG mush, or a photograph"),
    "noise":        ("s.noise", 0, "median distance of a pixel from its own 3x3 median",
                     "flat art between its edges — the corpus norm, and 0 for 95% of it",
                     "a per-pixel noise or grain overlay sitting on top of the drawing"),
    "entropy":      ("s.entropy", 0, "Shannon entropy of the colour histogram, bits",
                     "one- or two-colour images with nothing in them",
                     "continuous-tone images — usually not pixel art at all"),
    "dom_share":    ("s.dom_share", 0, "share of the single most common colour",
                     "no dominant colour: busy, photographic images",
                     "mostly one background with a speck of art"),
    "aspect":       ("1.0 * i.width / NULLIF(i.height, 0)", 1, "width/height",
                     "tall strips: character sheets, vertical banners",
                     "wide strips: palette bars, horizontal banners, film strips"),
    "area":         ("1.0 * i.width * i.height", 1, "pixel count of the stored file",
                     "tiny thumbnails, favicons, cropped fragments",
                     "wallpapers, atlases, and non-sprite artwork"),
    "n_colors":     ("1.0 * COALESCE(i.true_colors, i.n_colors)", 1,
                     "distinct colours after cleaning",
                     "1-2 colour images: masks, silhouettes, blanks",
                     "thousands of colours: photos, gradients, uncleaned lossy files"),
    "pixel_scale":  ("1.0 * i.pixel_scale", 1, "detected upscale factor",
                     "native-resolution art (the norm)",
                     "heavily upscaled sprites — often re-saved, re-uploaded junk"),
    "alpha_ratio":  ("i.alpha_ratio", 0, "fraction of fully transparent pixels",
                     "fully opaque images (the norm)",
                     "a speck of art on a huge empty canvas"),
    "bytes_px":     ("1.0 * i.bytes / NULLIF(i.width * i.height, 0)", 1, "file bytes per pixel",
                     "hard-recompressed files: expect artefacts",
                     "uncompressed or noisy files, often not pixel art"),
    "emb_iso":      ("s.emb_iso", 0, "1 - mean cosine to its 8 nearest neighbours in "
                     "SigLIP2 space",
                     "one of many near-identical images: a duplicate cluster",
                     "no visual neighbours at all: the semantic odd ones out"),
    "cap_iso":      ("s.cap_iso", 0, "the same isolation measure over description "
                     "embeddings",
                     "a caption shared by a whole cluster of images",
                     "a description unlike every other in the corpus"),
}


def measure(path, im=None) -> dict:
    """Colour and structure statistics for one image. Pure function of the file.

    `im` is an already-open image, for the merged `measure` stage: this and
    `dither`/`aa` were two stages opening the same file, 16.30ms of decode paid
    twice against 10.47ms paid once (probes/stats_pixels_decode.py, n=400).
    `fit` thumbnails in place, so it has to run *after* whatever else wanted
    the full-size pixels - which is why the caller passes the image and not an
    array.
    """
    with contextlib.nullcontext(im) if im is not None else Image.open(path) as im:
        a = np.asarray(fit(im).convert("RGBA"))   # capped, not refused: see features.fit

    rgb = a[..., :3].astype(np.float32) / 255.0
    # colour statistics over the artwork, not the empty space around it: a
    # sprite on a transparent canvas is otherwise scored as "very dark".
    opaque = a[..., 3] > 127
    px = rgb[opaque] if opaque.any() else rgb.reshape(-1, 3)

    luma = px @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    # elementwise over the channels, not `px.max(1)`: numpy's reduce along a
    # 3-wide axis is a generic loop per pixel, and this and the edge max below
    # were 3.6ms an image against 0.9, bit-identical on 100 live images
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    mx, mn = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    lo, hi = np.percentile(luma, [2, 98])

    rg = px[:, 0] - px[:, 1]
    yb = 0.5 * (px[:, 0] + px[:, 1]) - px[:, 2]
    # hue as an angle in the opponent plane, weighted by how colourful the pixel
    # is: the hue of a near-grey pixel is noise and must not vote.
    w = np.hypot(rg, yb)
    hue_conc = float(np.hypot((w * rg).sum(), (w * yb).sum()) / max(w.sum(), 1e-6))

    # edges over the whole grid including alpha, so a hard cutout counts as edge
    s = a.astype(np.int16)
    d = []
    for ax in (0, 1):
        e = np.abs(np.diff(s, axis=ax))
        d.append(np.maximum(np.maximum(e[..., 0], e[..., 1]),
                            np.maximum(e[..., 2], e[..., 3])).ravel())
    d = np.concatenate([x for x in d if x.size]) if any(x.size for x in d) else np.zeros(1)

    # Per-pixel noise: how far the median pixel sits from its own 3x3 median.
    # Pixel art is flat between its edges, so this is 0 at the corpus p95 and 1
    # at the p99 (300 random images) - but a grain overlay reads 8 to 18, and no
    # other axis separates that from "a drawing with many colours": 639583 and
    # 487193 sat in the outlier list scored on n_colors and entropy, which is
    # what a painting scores too. A median filter, not a box or a Laplacian,
    # because an edge survives it and isolated noise does not.
    # Nine windows rather than the whole frame: a median over 330k pixels is
    # already stable and the full-frame filter is 120ms an image against 7.7,
    # which is 28 CPU-hours corpus-wide against 1.8. A single centre window is
    # not enough - 618033 is two game capsules side by side and its centre
    # lands on the clean seam between them (1 against 7 over the frame).
    # OpenCV's 3x3 median, not scipy's rank filter: 0.29ms an image against
    # 13.8 over the nine windows (2026-09-16, 150 random rows), and every one of
    # 672 windows equal - scipy's `reflect` border at width 1 is the edge pixel
    # itself, which is OpenCV's replicate. It was the largest single cost of
    # `stats`, which is the most expensive stage after `clean`.
    import cv2
    cv2.setNumThreads(1)   # one image per pool worker; its own pool only contends
    W, res = 192, []
    for y in sorted(set(np.linspace(0, max(a.shape[0] - W, 0), 3).astype(int))):
        for x in sorted(set(np.linspace(0, max(a.shape[1] - W, 0), 3).astype(int))):
            win = np.ascontiguousarray(a[y:y + W, x:x + W, :3])
            res.append(np.abs(win.astype(np.int16) - cv2.medianBlur(win, 3)).ravel())
    noise = float(np.median(np.concatenate(res)))

    packed = _as_uint32(a[opaque] if opaque.any() else a.reshape(-1, 4))
    counts = np.unique(packed, return_counts=True)[1].astype(np.float64)
    p = counts / counts.sum()

    return {
        "brightness": float(luma.mean()),
        "contrast": float(luma.std()),
        "luma_range": float(hi - lo),
        "sat_mean": float(sat.mean()),
        "sat_std": float(sat.std()),
        "cast_rg": float(rg.mean()),
        "cast_yb": float(yb.mean()),
        "colorfulness": float(np.hypot(rg.std(), yb.std())
                             + 0.3 * np.hypot(rg.mean(), yb.mean())),
        "hue_conc": hue_conc,
        "edge_density": float((d > 8).mean()),
        "noise": noise,
        "entropy": float(-(p * np.log2(p)).sum()),
        "dom_share": float(p.max()),
    }


COLS = ["brightness", "contrast", "luma_range", "sat_mean", "sat_std", "cast_rg",
        "cast_yb", "colorfulness", "hue_conc", "edge_density", "entropy", "dom_share",
        "noise"]


# `run` was here: the `stats` stage. It is `pixels.run` now - one decode, one
# pending predicate, fifteen columns - because both stages opened
# COALESCE(clean_path, path) and both wrote columns of the same row
# (redesign § 8). The z-score machinery below is unchanged and is not a stage.


def isolation(db, table="emb_image", column="emb_iso", k=8, chunk=1024):
    """Fill the embedding-isolation axis: 1 - mean cosine to the k nearest others.

    Not a pipeline stage. It is a property of the whole corpus, so it is only
    meaningful once embedding has caught up, and it is recomputed wholesale.
    An all-pairs matmul in chunks, exactly as dupes.semantic does it.
    """
    import torch

    from .dupes import chunk_sim, sim_rows, vectors

    ids, v = vectors(db, table)
    if len(ids) <= k:
        return 0
    # sized from a byte budget: 1024 was 1.4 GB of fp16 matrix at the 690k rows
    # this was written against and 6.1 GB at 2.99M, which is past what the card
    # *or* the fallback has spare.
    chunk = min(chunk, sim_rows(len(ids)))
    for i in range(0, len(ids), chunk):
        def mean_of_top(sim, i=i):
            # the k values, not the matrix: the matmul already ran in fp16, so
            # an up-cast of the whole chunk buys no precision and doubles it
            sim[torch.arange(sim.shape[0]), torch.arange(i, i + sim.shape[0])] = -2  # self
            return sim.topk(k, dim=1).values.float().mean(1).cpu().numpy()

        # inside chunk_sim's guard, not after it: the .float() doubles the
        # matrix and the topk allocates again, and a full card there aborted
        # the pass that the matmul's own fallback had just saved
        near, v = chunk_sim(v, i, chunk, mean_of_top)
        # UPDATE, never INSERT: a stats row is what marks an image as measured,
        # and conjuring one here would make the stats pass skip that image forever.
        db.executemany(f"UPDATE image_stats SET {column}=? WHERE image_id=?",
                       [(float(1 - b), int(a)) for a, b in zip(ids[i:i + chunk], near)])
        db.commit()
        # 2.2h on the E-cores beside the pipeline (177 rows/s, 1.39M rows on
        # 2026-09-11): silent, it is a lock wait from outside
        if i // chunk % 50 == 0:
            print(f"  {column}: {i + chunk:,}/{len(ids):,}", flush=True)
    return len(ids)


def _robust(x):
    """(median, scale), taking the widest of three robust spread estimates.

    MAD alone collapses to 0 on any axis where most images agree exactly (half
    this corpus is 16x16, so the MAD of `aspect` is 0). The 2.5-97.5 percentile
    range is the same as sigma for a normal but survives that, and the mean
    absolute deviation catches what is left. The widest wins, because a scale
    that is too small is what manufactures false outliers.
    """
    med = np.nanmedian(x)
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    scale = max(np.nanmedian(np.abs(x - med)) * 1.4826, (hi - lo) / 3.92,
                np.nanmean(np.abs(x - med)))
    return med, (scale or np.inf)     # inf -> a constant axis scores every image 0


def matrix(db, where, sample=None):
    """(ids, x log-scaled where the axis is heavy-tailed, raw, names).

    Public because it is the expensive half: a caller that wants both `corpus`
    and `scores` over the same rows reads it once and passes it to each as
    `mat`, rather than paying the fetch twice.

    `sample` is a percentage handed to `TABLESAMPLE SYSTEM`, for a caller that
    wants the corpus's *shape* rather than its rows. It is the only sampling
    here that is not itself a full scan: `i.id % 200 = 0` has no index it can
    use and never will, so it read all 10.5M rows to return 33,791 - 0.92s
    against 0.28s for the same number of rows by page (§ 14eh). SYSTEM samples
    whole pages, so its rows are clustered by insertion order; at 0.5% that is
    ~2,900 pages, which is far more independent draws than a median needs.
    """
    names = list(AXES)
    ts = f" TABLESAMPLE SYSTEM ({float(sample)})" if sample else ""
    # driven from `image_stats`, so TABLESAMPLE samples the narrow table and
    # `images` is reached by primary key. Same rows either way: inner join.
    sql = ("SELECT i.id, " + ", ".join(f"{AXES[k][0]} AS {k}" for k in names) +
           f" FROM image_stats s{ts} JOIN images i ON i.id = s.image_id WHERE ({where})")
    rows = db.execute(sql).fetchall()
    ids = np.array([r[0] for r in rows], dtype=np.int64)
    x = np.array([[r[k] if r[k] is not None else np.nan for k in names] for r in rows],
                 np.float64).reshape(len(rows), len(names))
    raw = x.copy()          # what the viewer shows; x below becomes log-scaled
    for j, k in enumerate(names):
        if AXES[k][1]:                # heavy-tailed by nature: score the exponent
            x[:, j] = np.log10(np.maximum(x[:, j], 1e-9))
    return ids, x, raw, names


def corpus(db, where="true", mat=None):   # "true", not "1": Postgres wants a boolean
    """({axis: (median, scale) or None}, the raw per-axis medians, names).

    Both halves off one scan of the matrix, because every caller that wants the
    scale to z-score against also wants the median to print beside it, and the
    matrix is the whole cost.
    """
    _, x, raw, names = mat if mat is not None else matrix(db, where)
    ref = {k: None if np.isnan(x[:, j]).all() else _robust(x[:, j])
           for j, k in enumerate(names)}
    # per column and guarded: an axis nothing has been measured on yet
    # (emb_iso before the first --iso run) is all-NaN and nanmedian warns.
    med = np.array([np.nanmedian(raw[:, j]) if len(raw) and not np.isnan(raw[:, j]).all()
                    else np.nan for j in range(len(names))])
    return ref, med, names


def robust(db, where="true"):
    """{axis: (median, scale) or None} over every image with stats. A few new
    rows z-scored among themselves would sit at their own median, so a stage
    scoring arrivals passes this to `scores` instead. 6.6s on 689,528 rows."""
    return corpus(db, where)[0]


def scores(db, where="true", ref=None, mat=None):
    """(ids, score, z-matrix, axis names, raw values) over every image with stats.

    z is signed, so the viewer can say "far below the median" rather than just
    "unusual". Score counts only the part of each |z| past MILD, added in
    quadrature: extreme on one axis and mildly odd on many both surface.
    `ref` is `robust(db)`: z against the corpus rather than against `where`.
    """
    ids, x, raw, names = mat if mat is not None else matrix(db, where)
    if not len(ids):
        return (np.empty(0, int), np.empty(0), np.empty((0, len(names))), names,
                np.empty((0, len(names))))
    z = np.zeros_like(x)
    for j, k in enumerate(names):
        col = x[:, j]
        got = ref[k] if ref is not None else None if np.isnan(col).all() else _robust(col)
        if got is None:               # an axis nothing has been computed for yet
            continue
        med, scale = got
        z[:, j] = np.clip(np.nan_to_num((col - med) / scale), -Z_MAX, Z_MAX)
    return ids, np.sqrt((np.maximum(np.abs(z) - MILD, 0) ** 2).sum(1)), z, names, raw

