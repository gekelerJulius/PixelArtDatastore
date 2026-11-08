"""Where a drawing's colours come from: a k-means fit to the model's own prediction, or the trained palette head's
candidates picked down to the prompt's budget. All in Oklab (pad.gen.colour)."""
import re

from pad.gen.colour import kmeans, lloyd

# PAL_SLOTS = the largest budget a style line asks for (Sampler.rich). The head orders its slots and trains on every
# budget at once, so a k-colour prompt could take the first k; pick() lets the drawing choose instead.
PAL_SLOTS = 128


def pal_head():
    """(b, 2560) caption vector (token- and layer-mean of Iris's text states) -> (b, PAL_SLOTS, 3) raw; tanh is [-1, 1]
    sRGB. The palette chosen with the drawing (TODO 180): k-means on a smooth draft cut ragged near-identical bands,
    the crop critic's surest tell, and nothing upstream of the snap could learn to avoid it."""
    import torch
    return torch.nn.Sequential(torch.nn.LayerNorm(2560), torch.nn.Linear(2560, 1024), torch.nn.GELU(),
                               torch.nn.Linear(1024, PAL_SLOTS * 3), torch.nn.Unflatten(-1, (PAL_SLOTS, 3)))


def interior(lab):
    """lab (b, h, w, 3) -> (b, h*w/2, 3), each image's lower-gradient half."""
    import torch
    g = torch.zeros(lab.shape[:3], device=lab.device)
    g[:, 1:-1] += (lab[:, 2:] - lab[:, :-2]).norm(dim=-1) ** 2
    g[:, :, 1:-1] += (lab[:, :, 2:] - lab[:, :, :-2]).norm(dim=-1) ** 2
    b = len(lab)
    keep = g.reshape(b, -1).topk(g[0].numel() // 2, largest=False).indices
    return torch.gather(lab.reshape(b, -1, 3), 1, keep[..., None].expand(-1, -1, 3))


def fit(lab, n):
    """lab (b, h, w, 3) -> (b, n, 3). A soft drawing's edges are mixtures of the colours either side, and k-means over
    them spends centres on in-between shades. Fitting interiors, then adding the four edge colours interiors explain
    worst, recovered blurred real palettes better on all three, paired over 143 held-out images at sigma 0.9:
    true->fit distance -0.0041 [-0.0061, -0.0019] of 0.0426, invented colours -0.0054 [-0.0071, -0.0038] of 0.0355,
    lightness spread kept 0.939 against 0.862 (probes/palfit.py). Under 5 colours the four edge colours left kmeans
    n - 4 < 1 centres, which it rounds up to one: every "at most 4 colours" draw had 5 (69% of them over the
    caption's cap, 2026-11-08), so a small budget keeps one interior colour and n - 1 edge colours."""
    import torch
    flat = lab.reshape(len(lab), -1, 3)
    inner = interior(lab)
    e = min(4, n - 1)
    c = kmeans(inner, n - e)
    for _ in range(e):
        far = torch.cdist(flat, c).min(-1).values.argmax(-1)
        c = torch.cat([c, flat[torch.arange(len(flat)), far][:, None]], 1)
    return lloyd(inner, c)


def budget(prompt, s):
    """The colour count a style line asks for (pad.gen.style.tag), for Sampler S. "at most" is a cap and every draw
    spent all of it, where reals use under 0.75 of it 26% of the time (hence ncol_scale); "rich palette" reals use a
    median 131 colours."""
    m = re.search(r"at most (\d+) colours", prompt)
    return max(2, round(int(m[1]) * s.ncol_scale)) if m else s.rich if "rich palette" in prompt else s.n_colors


def pick(own, given):
    """(b, n, 3) own and (b, m >= n, 3) given Oklab palettes -> (b, n, 3): n distinct given colours, one per own
    colour, by a one-to-one nearest assignment. The head's 128 candidates cut from the front to the prompt's budget
    kept the commonest greys and dropped the accents, so hour 25's mushrooms, penguins and octopi drew grey (pixel
    +0.141 [+0.055, +0.223] against the fit). The drawing chooses its hues here; the colours stay the head's, and
    gather keeps their gradient."""
    import torch
    from scipy.optimize import linear_sum_assignment
    cost = torch.cdist(own.float(), given.float()).detach().cpu().numpy()
    idx = torch.stack([torch.from_numpy(linear_sum_assignment(c)[1]) for c in cost]).to(given.device)
    return torch.gather(given, 1, idx[..., None].expand(-1, -1, 3))
