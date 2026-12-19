"""What happens to a drawn uint8 image after the sampler: a Potts relabel on its own palette, a chroma scale, and
twin colours merged. Last in the chain so the critics judge it too (the trainer's fakes are finished here)."""
import numpy as np


def potts(a, soft, any_, dither=False):
    """The image re-assigned on its own palette under a Potts prior (ICM, Besag 1986): a neighbour pair costs SOFT
    when its colours differ by under colour.SOFT and ANY_ when they differ at all. k-means on a smooth drawing spends
    colours along its gradients, so close shades sit side by side: soft share 0.25 at k 16 against the reals' 0.10.
    Without ANY_, pixels escape a soft pair by jumping to a far colour, which is speckle (TODO 171)."""
    import torch

    from pad.gen import colour
    lab = colour.oklab(torch.from_numpy(a[..., :3].astype(np.float32) / 127.5 - 1))
    out = colour.from_oklab(colour.potts(lab, soft, any_, dither=dither))
    return ((out.clamp(-1, 1) + 1) * 127.5).round().numpy().astype(np.uint8)


def colours(im):
    """(h, w, 3) uint8 -> its colours (k, 3), each pixel's index, each colour's count. A packed 24-bit key, not
    np.unique(axis=0), whose row lexsort plus a per-pixel Oklab pass was 94% of RAFT's finish on the CPU while the
    card sat at 38% (py-spy, 2026-11-08). Both steps below are per-colour functions, so they run on the k colours."""
    k = im.reshape(-1, 3).astype(np.int32) @ np.array([65536, 256, 1], np.int32)
    u, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
    return np.stack([u >> 16, u >> 8 & 255, u & 255], 1).astype(np.uint8), inv, cnt


def chroma(a, f, l=1.0):
    """Oklab chroma x F. CFG 3 draws 1.4-1.5x its matched real's chroma in 81-88% of pairs, most of what the pixel
    critic read (probes/critic_why.py); after the palette, so the colour count stays. L stretches Oklab L about the
    pixel-weighted mean: DMD (gen33) compressed L range 3-6% under the reals', and x1.07 on its 2.5 h draws was
    pixel_ens -0.027 [-0.055, -0.001] at SigLIP -0.003 (todo/190)."""
    import torch

    from pad.gen import colour
    cols, inv, cnt = colours(a)
    lab = colour.oklab(torch.from_numpy(cols.astype(np.float32) / 127.5 - 1))
    lab[..., 1:] *= f
    if l != 1:
        m = float((lab[:, 0] * torch.from_numpy(cnt)).sum() / cnt.sum())
        lab[:, 0] = (m + (lab[:, 0] - m) * l).clamp(0, 1)
    out = ((colour.from_oklab(lab).clamp(-1, 1).numpy() + 1) * 127.5).round().astype(np.uint8)
    return out[inv].reshape(a.shape)


def twins(im, de):
    """Colours within DE of each other (complete linkage in CIELAB, so a gradient is not chained into one) merged
    into their commonest member; nothing is invented. k-means leaves near-identical twins that draw thin contour
    lines across flat areas. Re-finishing DUO hour 17 at dE 3: pixel -0.012 [-0.052, +0.027], SigLIP -0.009
    [-0.017, -0.002], named -0.076 [-0.118, -0.039], median colours 48.5 -> 26 (reals 34.5) (past-ddo.md)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from skimage.color import rgb2lab
    cols, inv, cnt = colours(im)
    if len(cols) < 2:
        return im
    g = fcluster(linkage(rgb2lab(cols[None] / 255.0)[0], "complete"), de, "distance")
    to = np.arange(len(cols))
    for k in np.unique(g):
        m = np.flatnonzero(g == k)
        to[m] = m[cnt[m].argmax()]
    return cols[to][inv.ravel()].reshape(im.shape).astype(np.uint8)


def hold_dither(prompt, s):
    """Whether Potts keeps the drawing's 2x2 checkers: its smoothness term erases a checker, which disagrees with all
    four neighbours. "tagged" holds them on prompts that ask for dither (requested dither tripled, every critic
    unmoved, TODO 169); "all" everywhere, which brings unprompted sky checkers back."""
    return s.dither_hold == "all" or s.dither_hold == "tagged" and "dither" in prompt.lower()


def finish(im, s, dither=False):
    """(h, w, 3) uint8 -> the same, finished by Sampler S, with the rounding between steps the offline probes had."""
    if any(s.potts):  # potts (0, 0) is off: the finish was most of what the critics read (todo/185), so arms drop it
        im = potts(im, *s.potts, dither)
    if s.chroma != 1 or s.lstretch != 1:
        im = chroma(im, s.chroma, s.lstretch)
    return twins(im, s.twin) if s.twin else im
