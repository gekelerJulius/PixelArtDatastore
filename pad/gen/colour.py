"""Colour in Oklab, where a distance is a seen difference: the conversion, k-means, Lloyd steps, nearest-colour
assignment and the Potts relabelling every part of the generator draws and scores in. Moved from probes/pixcolor.py,
which re-exports it."""

SOFT = 0.06  # Oklab step under which a change between neighbours reads as a ramp, not an edge


def oklab(rgb, eps=0.0):
    """[-1, 1] sRGB (..., 3) -> Oklab (Ottosson 2020). A loss passes eps > 0: the cube
    root's gradient is infinite at 0, and one black pixel made the step NaN."""
    import torch
    c = ((rgb + 1) / 2).clamp(0, 1)
    lin = torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m1 = lin.new_tensor([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                         [0.0883024619, 0.2817188376, 0.6299787005]])
    m2 = lin.new_tensor([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                         [0.0259040371, 0.7827717662, -0.8086757660]])
    return (lin @ m1.T).clamp(min=eps).pow(1 / 3) @ m2.T


def from_oklab(lab):
    import torch
    m2i = lab.new_tensor([[1.0, 0.3963377774, 0.2158037573], [1.0, -0.1055613458, -0.0638541728],
                          [1.0, -0.0894841775, -1.2914855480]])
    m1i = lab.new_tensor([[4.0767416621, -3.3077115913, 0.2309699292], [-1.2684380046, 2.6097574011, -0.3413193965],
                          [-0.0041960863, -0.7034186147, 1.7076147010]])
    lin = ((lab @ m2i.T) ** 3 @ m1i.T).clamp(0, 1)
    c = torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin.clamp(min=1e-12) ** (1 / 2.4) - 0.055)
    return c * 2 - 1


def kmeans(x, n, iters=20, seed=0):
    """x (b, m, 3) -> (b, n, 3) centres. Seeded with k-means++ so a 20-pixel
    accent colour can win a centre against the background's spread."""
    import torch
    g = torch.Generator(x.device).manual_seed(seed)
    b, m, _ = x.shape
    c = x[torch.arange(b), torch.randint(m, (b,), generator=g, device=x.device)][:, None]
    for _ in range(n - 1):
        d = torch.cdist(x, c).min(-1).values ** 2
        pick = torch.multinomial(d + 1e-12, 1, generator=g)[:, 0]
        c = torch.cat([c, x[torch.arange(b), pick][:, None]], 1)
    for _ in range(iters):
        c = lloyd(x, c)
    return c


def lloyd(x, c):
    import torch
    a = torch.cdist(x, c).argmin(-1)
    one = torch.nn.functional.one_hot(a, c.shape[1]).to(x.dtype)
    cnt = one.sum(1)
    new = one.transpose(1, 2) @ x / cnt.clamp(min=1)[..., None]
    return torch.where(cnt[..., None] > 0, new, c)  # an empty centre stays where it was


def potts(lab, soft, any_, iters=8, dither=False):
    """lab (h, w, 3) Oklab on a palette -> (h, w, 3), re-assigned on that palette.

    A checker pixel disagrees with all four neighbours, so the smoothness term erases dither
    by construction: on round 1's style6 bench it halved the share on prompts that ask for
    it (median 0.019 -> 0.009, reals 0.050). dither=True holds every pixel of a 2x2 checker
    the drawing already has (critic_why's dither motif) and relabels the rest."""
    import torch
    import torch.nn.functional as F

    h, w, _ = lab.shape
    pal, lbl = torch.unique(lab.reshape(-1, 3), dim=0, return_inverse=True)
    lbl = lbl.reshape(h, w)
    if len(pal) > 1024:  # not on a palette: the (h, w, n) table below is 50 GB at 512² (SHIFT 8 OOM, 2026-10-28)
        print(f"potts: {len(pal)} colours on {h}x{w}, not a palette image; left as drawn", flush=True)
        return lab
    data = ((lab[:, :, None] - pal) ** 2).sum(-1)
    pd = torch.cdist(pal, pal)
    pen = soft * ((pd < SOFT) & (pd > 0)).float() + any_ * (pd > 0).float()
    yy, xx = torch.meshgrid(torch.arange(h, device=lab.device), torch.arange(w, device=lab.device), indexing="ij")
    free = torch.ones(h, w, dtype=torch.bool, device=lab.device)
    if dither and h > 1 and w > 1:
        tl, tr, bl, br = lbl[:-1, :-1], lbl[:-1, 1:], lbl[1:, :-1], lbl[1:, 1:]
        c = ((tl == br) & (tr == bl) & (tl != tr)).float()[None, None]
        free = F.pad(c, (1, 1, 1, 1)).squeeze().unfold(0, 2, 1).unfold(1, 2, 1).amax((-1, -2)) == 0
    for _ in range(iters):
        for par in (0, 1):  # red-black, so no two neighbours move in the same sweep
            p = F.pad(lbl[None, None].float(), (1, 1, 1, 1), mode="replicate")[0, 0].long()
            nb = torch.stack([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]], -1)
            new = (data + pen[:, nb].permute(1, 2, 3, 0).sum(2)).argmin(-1)
            lbl = torch.where(((yy + xx) % 2 == par) & free, new, lbl)
    return pal[lbl]


def nearest(x, c):
    import torch
    return torch.gather(c, 1, torch.cdist(x, c).argmin(-1)[..., None].expand(-1, -1, 3))
