"""Outlier scoring: which images are statistically unlike the rest of the corpus.

Two halves. `measure()` reads one cleaned image and records plain colour and
structure statistics; `scores()` turns every axis into a robust z-score
(median/MAD, not mean/sigma — a corpus full of oddities would otherwise widen
its own yardstick until nothing looks odd) and combines them.

The combination is deliberately not a max: an image that is mildly weird on
eight axes deserves review as much as one that is extreme on a single axis.
Only deviation past MILD counts, so ordinary variation contributes nothing.
"""
import numpy as np
from PIL import Image

from .features import MAX_PIXELS, _as_uint32
from .util import imap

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
    "entropy":      ("s.entropy", 0, "Shannon entropy of the colour histogram, bits",
                     "one- or two-colour images with nothing in them",
                     "continuous-tone images — usually not pixel art at all"),
    "dom_share":    ("s.dom_share", 0, "share of the single most common colour",
                     "no dominant colour: busy, photographic images",
                     "mostly one background with a speck of art"),
    "aspect":       ("1.0 * i.width / i.height", 1, "width/height",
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
    "bytes_px":     ("1.0 * i.bytes / (i.width * i.height)", 1, "file bytes per pixel",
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


def measure(path) -> dict:
    """Colour and structure statistics for one image. Pure function of the file."""
    with Image.open(path) as im:
        if im.width * im.height > MAX_PIXELS:
            raise ValueError(f"{im.width}x{im.height} > MAX_PIXELS")
        a = np.asarray(im.convert("RGBA"))

    rgb = a[..., :3].astype(np.float32) / 255.0
    # colour statistics over the artwork, not the empty space around it: a
    # sprite on a transparent canvas is otherwise scored as "very dark".
    opaque = a[..., 3] > 127
    px = rgb[opaque] if opaque.any() else rgb.reshape(-1, 3)

    luma = px @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    mx, mn = px.max(1), px.min(1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    lo, hi = np.percentile(luma, [2, 98])

    rg = px[:, 0] - px[:, 1]
    yb = 0.5 * (px[:, 0] + px[:, 1]) - px[:, 2]
    # hue as an angle in the opponent plane, weighted by how colourful the pixel
    # is: the hue of a near-grey pixel is noise and must not vote.
    w = np.hypot(rg, yb)
    hue_conc = float(np.hypot((w * rg).sum(), (w * yb).sum()) / max(w.sum(), 1e-6))

    # edges over the whole grid including alpha, so a hard cutout counts as edge
    d = [np.abs(np.diff(a.astype(np.int16), axis=ax)).max(-1).ravel() for ax in (0, 1)]
    d = np.concatenate([x for x in d if x.size]) if any(x.size for x in d) else np.zeros(1)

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
        "entropy": float(-(p * np.log2(p)).sum()),
        "dom_share": float(p.max()),
    }


COLS = ["brightness", "contrast", "luma_range", "sat_mean", "sat_std", "cast_rg",
        "cast_yb", "colorfulness", "hue_conc", "edge_density", "entropy", "dom_share"]


def _measure_job(args):
    id_, path = args
    try:
        return id_, measure(path), None
    except Exception as e:
        return id_, None, e


def run(db, limit=None, where="1", commit_every=64):
    """Measure every image that has no stats row yet. Resumable; yields (id, err)."""
    rows = db.execute(
        f"SELECT id, COALESCE(clean_path, path) p FROM images WHERE ({where}) AND"
        " clean_path IS NOT NULL AND id NOT IN (SELECT image_id FROM stats)"
        + (f" LIMIT {int(limit)}" if limit else "")
    ).fetchall()
    if not rows:
        return
    # upsert, not INSERT OR REPLACE: the isolation axes live in the same row and
    # a re-measure must not blank them.
    sql = (f"INSERT INTO stats (image_id, {','.join(COLS)}) VALUES (?{',?' * len(COLS)})"
           " ON CONFLICT(image_id) DO UPDATE SET "
           + ", ".join(f"{c}=excluded.{c}" for c in COLS))
    for n, (id_, st, err) in enumerate(
            imap(_measure_job, [(r["id"], r["p"]) for r in rows], chunksize=16), 1):
        if st is None:
            # a row that cannot be measured must not be retried forever, or it
            # starves every later pipeline stage: park it with NULL columns.
            db.execute("INSERT OR REPLACE INTO stats (image_id) VALUES (?)", (id_,))
        else:
            db.execute(sql, [id_] + [st[c] for c in COLS])
        # measuring is milliseconds, so a commit per row was mostly transaction
        # overhead. Still short enough that the scraper is never locked out.
        if n % commit_every == 0:
            db.commit()
        yield id_, err
    db.commit()


def isolation(db, table="emb_image", column="emb_iso", k=8, chunk=1024):
    """Fill the embedding-isolation axis: 1 - mean cosine to the k nearest others.

    Not a pipeline stage. It is a property of the whole corpus, so it is only
    meaningful once embedding has caught up, and it is recomputed wholesale.
    An all-pairs matmul in chunks, exactly as dupes.semantic does it.
    """
    import torch

    from .dupes import vectors

    ids, v = vectors(db, table)
    if len(ids) <= k:
        return 0
    for i in range(0, len(ids), chunk):
        sim = (v[i:i + chunk] @ v.T).float()
        sim[torch.arange(sim.shape[0]), torch.arange(i, i + sim.shape[0])] = -2  # self
        near = sim.topk(k, dim=1).values.mean(1).cpu().numpy()
        # UPDATE, never INSERT: a stats row is what marks an image as measured,
        # and conjuring one here would make the stats pass skip that image forever.
        db.executemany(f"UPDATE stats SET {column}=? WHERE image_id=?",
                       [(float(1 - b), int(a)) for a, b in zip(ids[i:i + chunk], near)])
        db.commit()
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


def scores(db, where="1"):
    """(ids, score, z-matrix, axis names, raw values) over every image with stats.

    z is signed, so the viewer can say "far below the median" rather than just
    "unusual". Score counts only the part of each |z| past MILD, added in
    quadrature: extreme on one axis and mildly odd on many both surface.
    """
    names = list(AXES)
    sql = ("SELECT i.id, " + ", ".join(f"{AXES[k][0]} AS {k}" for k in names) +
           f" FROM images i JOIN stats s ON s.image_id = i.id WHERE ({where})")
    rows = db.execute(sql).fetchall()
    if not rows:
        return (np.empty(0, int), np.empty(0), np.empty((0, len(names))), names,
                np.empty((0, len(names))))
    ids = np.array([r[0] for r in rows])
    x = np.array([[r[k] if r[k] is not None else np.nan for k in names] for r in rows],
                 np.float64)
    raw = x.copy()          # what the viewer shows; x below becomes log-scaled
    for j, k in enumerate(names):
        if AXES[k][1]:                # heavy-tailed by nature: score the exponent
            x[:, j] = np.log10(np.maximum(x[:, j], 1e-9))

    z = np.zeros_like(x)
    for j in range(x.shape[1]):
        col = x[:, j]
        if np.isnan(col).all():       # an axis nothing has been computed for yet
            continue
        med, scale = _robust(col)
        z[:, j] = np.clip(np.nan_to_num((col - med) / scale), -Z_MAX, Z_MAX)
    return ids, np.sqrt((np.maximum(np.abs(z) - MILD, 0) ** 2).sum(1)), z, names, raw


def demo():
    """Synthetic corpus: the planted oddity must come out on top."""
    from . import db as dbmod
    d = dbmod.connect(":memory:")
    rng = np.random.default_rng(0)
    for i in range(60):
        # 59 ordinary 32x32 sprites, one 900x9 near-black banner
        odd = i == 7
        d.execute(
            "INSERT INTO images (id, path, sha256, added_at, width, height, pixel_scale,"
            " n_colors, palette, has_alpha, alpha_ratio, format, bytes, phash, dhash)"
            " VALUES (?,?,'x',0,?,?,1,?,'[]',0,0.0,'PNG',?,0,0)",
            (i, f"/{i}", 900 if odd else 32, 9 if odd else 32,
             2 if odd else 20 + i % 5, 90 if odd else 2000))
        d.execute(
            f"INSERT INTO stats (image_id, {','.join(COLS)}) VALUES (?{',?' * len(COLS)})",
            [i] + [0.01 if odd else 0.5 + rng.normal(0, 0.01) for _ in COLS])
    d.commit()
    ids, score, z, names, raw = scores(d)
    assert ids[score.argmax()] == 7, sorted(zip(score, ids))[-3:]
    row = z[list(ids).index(7)]
    hot = [names[j] for j in np.argsort(-np.abs(row)) if abs(row[j]) >= MILD]
    assert {"aspect", "area", "dom_share"} <= set(hot), hot
    assert score.max() > MILD and (np.abs(z) <= Z_MAX).all()
    assert (score[ids != 7] < score.max() / 2).all()

    a = np.zeros((16, 16, 4), np.uint8)
    a[..., 3] = 255
    a[:8] = [255, 0, 0, 255]
    p = "/tmp/claude-1000/outlier-demo.png"
    Image.fromarray(a).save(p)
    m = measure(p)
    assert abs(m["dom_share"] - 0.5) < 1e-6 and abs(m["entropy"] - 1.0) < 1e-6, m
    assert m["edge_density"] > 0 and m["hue_conc"] > 0.9, m
    print(f"ok: top outlier id 7, score {score.max():.1f}, axes {hot[:3]}")


if __name__ == "__main__":
    demo()
