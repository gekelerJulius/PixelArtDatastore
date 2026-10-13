"""How a file uses its colours, where `n_colors` only counts them.

The raw count is two measurements in one number (docs/measured/bookkeeping.md
§ 14hz): 62 of the 65 rows the owner called true pixel art above 64 colours
are pixel art, and they are over 64 for three reasons no count can tell apart
from a painting - a scene whose sky takes a ramp per band, a sheet whose
sprites' palettes add up, and a resample or JPEG fringe on a file that was
drawn with 43 colours and stores 63,663. Each column here is one of those
reasons made readable:

* `c50` `c90` `c95` `c99` - colours it takes to cover that share of the opaque
  pixels, and `top16` `top64` - the share the commonest k cover. A fringe is
  many colours on few pixels, so it moves the count and not these.
* `fringe` - share of opaque pixels in a colour that under 0.01% of them use.
* `q5` - colours left at 5 bits a channel, over the colours there were. A
  fringe and an anti-aliased blend collapse; a drawn palette does not.
* `loc8` `loc8_hi` - median and 90th percentile of distinct colours per 8x8
  tile. A pixel-art scene has hundreds of colours and a handful in any one
  place; a painting or a render has them everywhere.
* `run1` `run` - share of horizontal runs one pixel long, and the median run.
  Native pixel art has both short and long runs; a file off its native grid
  (8191x8191) has no run of one, and a photograph has little else.
* `semi` `alphas` - share of visible pixels with 0 < alpha < 255, and how many
  alpha levels the file has. Not a verdict on its own: 31% of transparent live
  files have semi-transparent pixels (§ 14ep).

Read on the file `clean` wrote, masked by alpha, capped by NEAREST and a
centre crop - neither invents a colour.
"""
import numpy as np
from PIL import Image

COLS = ["c50", "c90", "c95", "c99", "top16", "top64", "fringe", "q5",
        "loc8", "loc8_hi", "run1", "run", "semi", "alphas"]
# counts read off at most this many pixels (a NEAREST shrink: an estimate of
# shares, exact for no count), tiles and runs off a centre crop of the native
# grid, because a shrink would break both
MAX_SIDE = 1024
TILE = 8


def of(im):
    """The COLS of one open image, in order; NaN where it has no opaque pixel."""
    im = im.convert("RGBA")   # a P image's transparency index is not a colour
    x, y = max(0, (im.width - MAX_SIDE) // 2), max(0, (im.height - MAX_SIDE) // 2)
    c = np.asarray(im.crop((x, y, min(im.width, x + MAX_SIDE), min(im.height, y + MAX_SIDE))))
    if max(im.size) > MAX_SIDE:
        f = MAX_SIDE / max(im.size)
        im = im.resize((max(1, int(im.width * f)), max(1, int(im.height * f))), Image.NEAREST)
    a = np.asarray(im)
    seen = a[..., 3] > 0
    if not seen.any():
        return (float("nan"),) * len(COLS)
    rgb = a[..., :3].astype(np.uint32)
    px = (rgb[..., 0] << 16 | rgb[..., 1] << 8 | rgb[..., 2])[seen]
    u, n = np.unique(px, return_counts=True)
    n = np.sort(n)[::-1]
    cum = np.cumsum(n) / n.sum()
    cover = [float(np.searchsorted(cum, s - 1e-9) + 1) for s in (0.5, 0.9, 0.95, 0.99)]
    top = [float(cum[min(k, len(cum)) - 1]) for k in (16, 64)]
    fringe = float(n[n < 1e-4 * n.sum()].sum() / n.sum())
    q5 = len(np.unique(u & 0xF8F8F8)) / len(u)

    # the alpha=0 pixels are one colour here, whatever junk their RGB holds
    cr = c[..., :3].astype(np.uint32)
    p = np.where(c[..., 3] > 0, cr[..., 0] << 16 | cr[..., 1] << 8 | cr[..., 2], 1 << 24)
    h, w = p.shape[0] // TILE * TILE, p.shape[1] // TILE * TILE
    if h and w:
        t = np.sort(p[:h, :w].reshape(h // TILE, TILE, w // TILE, TILE)
                    .transpose(0, 2, 1, 3).reshape(-1, TILE * TILE), axis=1)
        k = 1 + (np.diff(t, axis=1) != 0).sum(1)
        k = k[(t != 1 << 24).any(1)]               # an empty tile says nothing
        loc = [float(np.median(k)), float(np.quantile(k, 0.9))] if len(k) else [np.nan] * 2
    else:
        loc = [np.nan] * 2
    # run lengths along each row: every row opens a run, so none crosses rows
    start = np.ones(p.shape, bool)
    start[:, 1:] = p[:, 1:] != p[:, :-1]
    runs = np.diff(np.r_[np.flatnonzero(start.ravel()), p.size])
    vis = a[..., 3][seen]
    return (*cover, *top, fringe, q5, *loc, float((runs == 1).mean()), float(np.median(runs)),
            float(((vis < 255).mean())), float(len(np.unique(a[..., 3]))))
