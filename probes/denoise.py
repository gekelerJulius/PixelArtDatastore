"""Can the grain-overlay images be repaired, and at what resolution?

The question this answers: the outlier `noise` axis says ~0.5% of the corpus
carries a per-pixel noise overlay (docs/measured/README.md), and reddit's own preview
of those files looks clean only because it is downscaled *and* lossily
re-encoded. Recovering the drawing from the copy we already hold means finding
the largest reconstruction whose noise actually falls to the corpus norm - not
the smallest one that looks fine.

Two candidate kinds, and the point of the probe is which one wins how often:

* the artwork was drawn small and upscaled, so the grain sits on top of a k x k
  block grid. Block-median at k is an exact restoration to the resolution the
  artist actually drew at - no loss at all, because the upscale was never
  information. `clean.detect_scale` cannot find that grid: the grain defeats it
  at every safe tolerance (1 at tol<=16, then 64 at tol=32 on 487193). An FFT
  of the per-column edge energy can, because white noise is flat in frequency
  and a grid is a spike.
* it was drawn at native resolution, so the grain and the drawing share the
  pixel. Only averaging helps and it costs real resolution.

The accept test is *not* "the candidate's noise is low". Block-median at the
true grid restores 487193 exactly - and still measures 8, because the artist's
horizontal scanlines are real content that alternates row to row. What actually
separates a repair from a failure is what separated the injected grain from the
drawing in the first place: independence. The grain is independent per channel
(R-G correlation of the residual 0.002) and white (lag-1 -0.15); every real
structure is correlated across channels (0.38 to 1.0 over random corpus images,
0.565 for the restored 487193 with its scanlines). So: accept when the residual
has stopped being channel-independent noise, or has gone to nothing. Run: .venv/bin/python -m probes.denoise [id ...]
"""
import sys
from collections import Counter

import numpy as np
from PIL import Image
from scipy.ndimage import median_filter

from pad import db, outliers

Image.MAX_IMAGE_PIXELS = None

# Both gates are the R-G correlation of the residual, because both questions are
# the same question. Down the ladder it climbs monotonically as the grain is
# averaged away - 487193 reads 0.00, 0.04, 0.18, 0.22, 0.53 - so a repair is
# "the correlation has come back", not "the number is small". `med` cannot do
# it: 618033 at box /2 measures med=1 with rg=+0.05, which is a residual small
# enough to look repaired and still entirely grain.
GRAIN = 0.15     # a raw image below this is carrying injected, channel-independent
                 # noise and is ours to repair. Above it the high-frequency content
                 # is the artist's: 538150 is a deliberate CRT filter and reads 0.48.
CHROMA = 0.50    # ...and a candidate at or above this has had the grain taken out.
MIN_SIDE = 64    # below this we have thrown the picture away to win the argument
SNR = 8.0        # peak-to-mean of the edge-energy spectrum before a grid is believed


def residual(a):
    """(stats.noise, R-G correlation of the residual) for one candidate."""
    w = np.asarray(a[:512, :512, :3], dtype=np.int16)
    r = (w - median_filter(w, size=(3, 3, 1))).astype(float)
    med = float(np.median(np.abs(r)))
    if r[..., 0].std() < 1e-9 or r[..., 1].std() < 1e-9:
        return med, 1.0          # no residual at all: nothing to be independent
    return med, float(np.corrcoef(r[..., 0].ravel(), r[..., 1].ravel())[0, 1])


def repaired(a):
    """Has the grain gone - is what is left correlated across the channels again?"""
    return residual(a)[1] >= CHROMA


def grid(a):
    """(rows, cols) period of the pixel grid, or None where there is no spike.

    Edge energy per column boundary, not the pixels themselves: an upscaled
    image repeats its *edges* on the grid whatever the drawing is, and the
    median filter takes the grain out before the transform so the spectrum is
    the grid against a flat floor rather than against the noise.
    """
    m = median_filter(np.asarray(a[..., :3], float), size=(5, 5, 1)).mean(2)
    out = []
    for sig in (np.abs(np.diff(m, axis=0)).mean(1), np.abs(np.diff(m, axis=1)).mean(0)):
        f = np.abs(np.fft.rfft(sig - sig.mean())) ** 2
        k = np.arange(len(f))
        ok = (k > 0) & (len(sig) / np.maximum(k, 1) >= 2) & (len(sig) / np.maximum(k, 1) <= 64)
        if not ok.any():
            return None
        j = int(np.argmax(np.where(ok, f, 0)))
        if f[j] < SNR * f[ok].mean():
            return None
        out.append(len(sig) / j)
    return out[0], out[1]


def candidates(a):
    """(name, image) reconstructions, highest resolution first.

    The grid restoration is not on the ladder by its pixel count: it is the
    artist's own resolution, so it goes first when it exists even though a 2x
    downscale of the same file is bigger. A bigger wrong answer is still wrong.
    """
    g = grid(a)
    # Square, and the two axes must agree before rounding. An upscale has square
    # pixels; an anisotropic "grid" is the transform locking onto the content's
    # own periodicity - a sprite sheet's rows, a repeated UI element - and
    # restoring on it destroys the image. 11 of the first 28 grid hits were
    # this: 3x42 on an 800x800, 60x32 and 36x3 on 1920-wide screenshots. The
    # refit error cannot catch them (487193 is a true 15x upscale and still
    # refits at 10, because the artist's scanlines vary inside every block), so
    # squareness is the test, not reconstruction.
    if g and abs(g[0] - g[1]) < 0.25 and abs(g[0] - round(g[0])) < 0.15:
        ky = kx = int(round(g[0]))
        h, w = (a.shape[0] // ky) * ky, (a.shape[1] // kx) * kx
        if ky > 1 and h and w:
            b = a[:h, :w, :3].reshape(h // ky, ky, w // kx, kx, 3)
            # median and not mean: the block interior outvotes both the grain
            # and whatever ringing the artist's upscaler left on the border.
            yield f"grid {ky}x{kx}", np.median(b, axis=(1, 3)).astype(np.uint8)
    im = Image.fromarray(a[..., :3])
    for k in (2, 3, 4, 6, 8, 12):
        if min(im.width // k, im.height // k) < MIN_SIDE:
            break
        yield f"box /{k}", np.asarray(im.resize((im.width // k, im.height // k), Image.BOX))


def repair(path):
    """(name, array, (noise, rg)) per candidate, stopping at the first that holds.

    Yields nothing for an image whose high-frequency content is the artist's:
    a CRT filter is not damage and downscaling it would be the vandalism this
    pass exists to undo.
    """
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"))
    if residual(a)[1] >= GRAIN:
        return
    for name, cand in candidates(a):
        yield name, cand, residual(cand)
        if repaired(cand):
            return


def census(d, floor=2.0):
    """Breakdown of what the pass would do to every image at stats.noise >= floor."""
    out = Counter()
    for r in d.execute("SELECT s.image_id id, COALESCE(i.clean_path, i.path) p,"
                       " i.width w, i.height h FROM stats s JOIN images i"
                       " ON i.id = s.image_id WHERE s.noise >= ?", (floor,)):
        try:
            with Image.open(r["p"]) as im:
                a = np.asarray(im.convert("RGB"))
        except Exception:
            out["unreadable"] += 1
            continue
        if residual(a)[1] >= GRAIN:
            out["declined: the structure is the artist's"] += 1
            continue
        cands = list(candidates(a))
        if not cands:
            out[f"grain, but already below {MIN_SIDE}px"] += 1
            continue
        won = next((c for c in cands if repaired(c[1])), None)
        if won is None:
            out["grain, and nothing on the ladder cleaned it"] += 1
        else:
            out["grid: exact, at the artist's own resolution"
                if won[0].startswith("grid") else "box downscale"] += 1
    return out


if __name__ == "__main__":
    d = db.connect()
    ids = [int(x) for x in sys.argv[1:]]
    if not ids:
        n = d.execute("SELECT count(*) FROM stats WHERE noise IS NOT NULL").fetchone()[0]
        c = census(d)
        print(f"{sum(c.values())} images at noise>=2, of {n} measured")
        for k, v in c.most_common():
            print(f"  {v:>5}  {k}")
        sys.exit()
    for i in ids:
        r = d.execute("SELECT COALESCE(clean_path, path) p, width, height"
                      " FROM images WHERE id=?", (i,)).fetchone()
        if not r:
            continue
        with Image.open(r["p"]) as im:
            med, rg = residual(np.asarray(im.convert("RGB")))
        tried = list(repair(r["p"]))
        won = tried[-1] if tried and repaired(tried[-1][1]) else None
        trail = ", ".join(f"{n}->{v[0]:.0f}/rg{v[1]:+.2f}" for n, _, v in tried)
        print(f"{i:>8} {r['width']}x{r['height']} noise={med:.0f}/rg{rg:+.2f}  {trail}")
        print("         => " + (f"{won[0]}, {won[1].shape[1]}x{won[1].shape[0]}"
                                if won else "left alone"))
