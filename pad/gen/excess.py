"""Tells the critics left in, asked for directly: a fake's excess over its own real of lone pixels (orphans) and of
neighbours in all but the same shade (near pairs). Each returns a differentiable term on the raw rollout, or None
when the fake has no excess, so a real's dither or ramp stays free."""
from pad.gen.colour import SOFT, oklab


def _shifted(z):
    """(1, 3, h, w) -> its four 4-neighbour views and its four diagonal views, edges replicated."""
    import torch.nn.functional as F
    h, w = z.shape[-2:]
    p = F.pad(z, (1, 1, 1, 1), mode="replicate")
    side = [p[..., a:a + h, b:b + w] for a, b in ((0, 1), (2, 1), (1, 0), (1, 2))]
    diag = [p[..., a:a + h, b:b + w] for a in (0, 2) for b in (0, 2)]
    return side, diag


def orphans(nat):
    """Share of pixels unlike all four neighbours on exact colours (vlm_draw.stats' orphan): speckle, measured."""
    side, _ = _shifted(nat)
    d = [(b - nat).abs().amax(1) > 1e-3 for b in side]
    return float((d[0] & d[1] & d[2] & d[3]).float().mean())


def orphan_excess(raw, hard, real):
    """(1, 3, h, w) rollout before and after the snap, and its real snapped alike -> scalar or None. Only the fake's
    orphans over the real's count: of the raw pixels, the q most unlike their nearest 4-neighbour, q = the excess
    share. Its gradient pulls each to that neighbour - the fix, by construction. A pixel matching 2+ of its diagonals
    is a checkerboard dither, not speckle, and is neither counted nor pulled: ordered dither is the fakes' widest gap
    at hour 3 (per-image p50 0.005 vs the reals' 0.008, the named stat's AUC 0.32) and lone orphans the speckle (0.031
    vs 0.018), so pulling every orphan would cut the one to fix the other. Asked for directly because the pixel critic
    does not carry them: doubling a real crop's orphans moves its logit 0.04 (AUC 0.54, probes/pix_orphan_sense.py).
    ponytail: a whole-image count, so a fake can trade its real's dither for speckle elsewhere; windowed if it does."""
    import torch

    def nb_d(z):  # squared distance to each 4-neighbour
        return torch.stack([((b - z) ** 2).sum(1)[0] for b in _shifted(z)[0]])

    def dith(z):  # matches 2+ diagonals
        return sum(((b - z) ** 2).sum(1)[0] <= 1e-6 for b in _shifted(z)[1]) >= 2

    def lone(z):
        return (nb_d(z) > 1e-6).all(0) & ~dith(z)

    q = float(lone(hard).float().mean() - lone(real).float().mean())
    if q <= 0:
        return None
    d = nb_d(raw).min(0).values.masked_fill(dith(hard), 0).flatten()
    return d.topk(max(1, int(q * d.numel()))).values.mean()


def near_excess(raw, hard, real):
    """(1, 3, h, w) rollout before and after the snap, and its real snapped alike -> scalar or None. Neighbour pairs
    whose snapped colours differ by under colour.SOFT, past the real's share of such pairs: of those pairs, the
    excess share closest in the raw, pulled together - the merge Potts does after the draw, learnt. Distance, not its
    square, so a pair already nearly merged is still pulled the whole way. Deploy draws had 0.69 of differing
    neighbour pairs near against the reals' 0.16, flat over seven hours of critics (owner, 2026-10-31)."""
    import torch

    def pairs(z, eps=0.0):  # Oklab distance of each right and down neighbour pair
        lab = oklab(z[0].permute(1, 2, 0), eps)
        return torch.cat([((lab[1:] - lab[:-1]) ** 2).sum(-1).add(1e-12).sqrt().flatten(),
                          ((lab[:, 1:] - lab[:, :-1]) ** 2).sum(-1).add(1e-12).sqrt().flatten()])

    def near(d):
        return (d > 1e-3) & (d < SOFT)

    with torch.no_grad():
        mask = near(pairs(hard))
        q = float(mask.float().mean() - near(pairs(real)).float().mean())
    if q <= 0:
        return None
    d = pairs(raw, 1e-4)[mask]
    return (-(-d).topk(max(1, min(d.numel(), int(q * mask.numel())))).values).mean()
