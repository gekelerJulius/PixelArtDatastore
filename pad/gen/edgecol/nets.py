"""Edge-then-colour's nets and their losses: stage A draws the window's same-colour links (palette-free), stage B colours
the regions those links make. Ported op for op from probes/palette/{mdm,links_mdm3,links_reg,b_region}.py (where the
history and the why of each input live), with the env knobs made an `Arch` and the tests in tests/test_edgecol*.py
holding them bit-equal to the old code. A state dict saved by the old trainers loads as is.

Shapes: a window is G x G tokens (OUTT outside), a link kind joins a pixel to its OFF[k] neighbour, stored at the pixel."""
import dataclasses
import math

import torch
import torch.utils.checkpoint
from torch import nn

G, OUTT, GG = 64, 64, 64 * 64
OFF = [(0, 1), (1, 0), (1, 1), (1, -1)]  # right, down, down-right, down-left
NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
NF = 4 * 3 + 1 + 2 + 4 + 1  # A's region features
NFR = 16  # B's region features a pixel


@dataclasses.dataclass(frozen=True)
class Arch:
    """what a net's weights mean: changing any of these needs a fork, not a resume"""
    d: int           # trunk width (old MD)
    depth: int       # transformer blocks (old MDEPTH)
    w: int           # full-res conv width
    pk: int          # plan codes; pk is 'outside', pk + 1 'dropped'
    nl: int          # A: link kinds, 2 (right, down) or 4 (+ diagonals)
    self_cond: bool  # A: sees its own previous link probabilities (the carried map)
    cnt: bool        # A: the window's colour count as a global token
    det: bool        # A: the window's lone-pixel share (detail(), binned) as a global token, beside the count
    regf: bool       # A: region features from the known links (needs nl 4)
    cover: bool      # B: per-candidate 'no known region uses it yet' inputs
    pf: int = 0      # A: the AR scene prior's per-cell state width, added on each plan cell (todo/209 arm 1); 0 off
    lsd: bool = False  # A: a head predicting each pixel's local shape descriptors (lsds()), trained beside the links
    pal: bool = False  # A: the window's palette (Oklab of the used colours, pal_in()) as a global token (part 29)
    share: bool = False  # B: each candidate's share of the window (shares()), painted so far and still owed
    regn: bool = False  # B: each candidate's region count in the window (colstats()), and how many it still owes
    guide: bool = False  # A: a degraded colour image of the window (guide_in()) through its own zero-start conv (T3, M1)
    zdim: int = 0    # A: a whole-window seed of zdim numbers as a global token: in training a VAE posterior from the real
                     # window's links (LinkNet.encode), at draw N(0, I), so it breaks layout ties (todo/212); 0 off
    cq: int = 0      # A: a learned coarse code (todo/215): cq FSQ numbers of cql levels on each cqs px cell, encoded from
    cqs: int = 8     # the real window's links (LinkNet.code) and added on its plan cells; channels nested (train.py
    cql: int = 5     # keeps the first k), so one net reads every bit budget; 0 off
    cqrep: bool = False  # the code replaces the plan: A always reads the dropped plan (pk + 1)
    cqsig: bool = False  # iFSQ's bound 2 sigmoid(1.6 y) - 1 for tanh (Lin 2026, arXiv 2601.17124): even level use
    fcol: bool = False  # A: provisional colours of the known links' fragments (frag_in()) through a zero-start conv:
                        # in training the real ones, some swapped; at draw B's colouring of A's draw so far (todo/217)

    @classmethod
    def of(cls, sd):
        """-> the Arch a state dict was saved with (LinkNet or RegionB; the old trainers kept it in env vars only)"""
        n = lambda k: sd[k].shape  # noqa: E731
        if "tok.0.weight" in sd:  # arlink.ARLink (option 6): width, depth, plan codes, count
            return cls(d=n("ppos")[1], depth=len({k.split(".")[1] for k in sd if k.startswith("blocks.")}), w=0,
                       pk=n("plan.weight")[0] - 2, nl=4, self_cond=False, cnt=True, det=False, regf=False, cover=False)
        base = dict(d=n("plan.weight")[1], pk=n("plan.weight")[0] - 2, w=n("stem.weight")[0],
                    depth=len({k.split(".")[1] for k in sd if k.startswith("blocks.")}))
        if "cand2.0.weight" in sd:
            return cls(**base, nl=4, self_cond=False, cnt=False, det=False, regf=False,
                       **_bflags(n("cand2.0.weight")[1] - 11))
        nl, rest = n("out.3.weight")[0], n("stem.weight")[1] - 2 * n("out.3.weight")[0] - 1
        return cls(**base, nl=nl, self_cond=rest % NF == nl, cnt="cnt.weight" in sd, det="det.weight" in sd,
                   regf=rest >= NF, cover=False, pf=n("pf.weight")[1] if "pf.weight" in sd else 0,
                   lsd="lsd.1.weight" in sd, pal="pal.0.weight" in sd, guide="gd.weight" in sd, fcol="fc.weight" in sd,
                   zdim=n("zin.weight")[1] if "zin.weight" in sd else 0,
                   **(dict(cq=n("cqin.weight")[1] // 2, cqs=int(sd["cqm"][0]), cql=int(sd["cqm"][1]),
                               cqrep=len(sd["cqm"]) > 2 and bool(sd["cqm"][2]), cqsig=len(sd["cqm"]) > 2 and bool(sd["cqm"][3]))
                      if "cqm" in sd else {}))


# ---- links and regions

def _sl(dy, dx):
    """slices of a link's start pixel and end pixel (links stored at the start)"""
    a = (slice(None), slice(0, -dy if dy else None), slice(max(0, -dx), -dx if dx > 0 else None))
    b = (slice(None), slice(dy, None), slice(max(0, dx), dx if dx < 0 else None))
    return a, b


def pal_in(pv, m):
    """(b, 64, 3) Oklab, (b, G, G) tokens -> (b, 64, 4): each used colour's Oklab and a used flag (A's arch.pal)"""
    u = used(m)[..., None].to(pv.dtype)
    return torch.cat([pv * u, u], -1)


def guide_in(m, pv, sig, shift, noise, g=None):
    """(b, G, G) tokens, (b, 64, 3) Oklab -> (b, 4, G, G): the window's colours under a degradation, as a generated
    soft guide would read (idea-survey M1, T3): a Gaussian blur of sigma ~ U(sig), a sub-pixel shift ~ U(-shift, shift)
    a window, Oklab noise N(0, noise) a pixel, and a flag channel (1). sig is a (lo, hi) pair; lo == hi fixes it.
    The blur is normalised over the window's inside, so the outside does not bleed in"""
    b, dev = len(m), m.device
    ins = (m != OUTT).float()
    c = pv.gather(1, m.clamp(max=pv.shape[1] - 1).flatten(1)[..., None].expand(-1, -1, 3)).view(b, G, G, 3)
    x = torch.cat([c.permute(0, 3, 1, 2) * ins[:, None], ins[:, None]], 1)  # (b, 4, G, G): colour * inside, inside
    s = sig[0] + (sig[1] - sig[0]) * torch.rand(b, device=dev, generator=g)
    r = torch.arange(-4, 5, device=dev, dtype=x.dtype)
    k = torch.exp(-r[None] ** 2 / (2 * s[:, None] ** 2))
    k = (k / k.sum(1, keepdim=True)).repeat_interleave(4, 0)  # (b * 4, 9): one kernel a window, its 4 channels
    y = x.reshape(1, b * 4, G, G)
    y = nn.functional.conv2d(nn.functional.pad(y, (4, 4, 0, 0)), k[:, None, None, :], groups=b * 4)
    y = nn.functional.conv2d(nn.functional.pad(y, (0, 0, 4, 4)), k[:, None, :, None], groups=b * 4).view(b, 4, G, G)
    d = (torch.rand(b, 2, device=dev, generator=g) * 2 - 1) * shift * 2 / G  # grid units: 2 / G a pixel
    th = torch.zeros(b, 2, 3, device=dev, dtype=x.dtype)
    th[:, 0, 0] = th[:, 1, 1] = 1
    th[:, :, 2] = d
    y = nn.functional.grid_sample(y, nn.functional.affine_grid(th, (b, 4, G, G), align_corners=False),
                                  mode="bilinear", padding_mode="border", align_corners=False)
    col = y[:, :3] / y[:, 3:].clamp(min=1e-3) + noise * torch.randn(b, 3, G, G, device=dev, generator=g)
    return torch.cat([col * ins[:, None], torch.ones_like(ins)[:, None]], 1)


def frags(lk, kn, ins, smin):
    """the known joins' fragments: lk, kn (b, G, G, 4), ins (b, G, G) -> (labels (b, G, G), shown (b, G, G) bool: inside
    pixels of fragments of at least smin pixels). An unknown link counts as a cut, as B's regions() reads it"""
    lab = labels((lk * kn > 0.5) & valid(torch.where(ins, 0, OUTT), 4), ins)
    n = torch.zeros(len(lab), GG, device=lab.device).scatter_add_(1, lab.flatten(1), torch.ones(lab.flatten(1).shape,
                                                                                              device=lab.device))
    return lab, ins & (n.gather(1, lab.flatten(1)).view(lab.shape) >= smin)


def frag_in(cm, pv):
    """cm (b, G, G) colour tokens, OUTT where none is shown, pv (b, 64, 3) Oklab -> (b, 4, G, G): the colour where
    shown, and the shown flag (arch.fcol)"""
    sh = (cm != OUTT).float()
    c = pv.gather(1, cm.clamp(max=pv.shape[1] - 1).flatten(1)[..., None].expand(-1, -1, 3)).view(*cm.shape, 3)
    return torch.cat([c.permute(0, 3, 1, 2) * sh[:, None], sh[:, None]], 1)


def frag_real(m, kn, smin, swap, show, g=None):
    """a_loss's provisional colours: the real window m's colour on its known joins' fragments of at least smin pixels,
    in a `show` share of the windows (the rest see none, so the net still draws without); in each window a U(0, swap)
    share of the fragments swapped to a colour drawn by the window's shares, as B's guesses go wrong -> (b, G, G)"""
    b, dev, ins = len(m), m.device, m != OUTT
    lab, shown = frags(alinks(m, 4), kn, ins, smin)
    cm = m.flatten(1).gather(1, lab.flatten(1))  # a fragment of real joins has one colour: its root's
    u = torch.rand(b, 1, device=dev, generator=g) * swap
    sw = (torch.rand(b, GG, device=dev, generator=g) < u).gather(1, lab.flatten(1))
    alt = torch.multinomial(shares(m).clamp(min=1e-9), GG, replacement=True, generator=g).gather(1, lab.flatten(1))
    cm = torch.where(sw, alt, cm).view(m.shape)
    on = shown & (torch.rand(b, 1, 1, device=dev, generator=g) < show)
    return torch.where(on, cm, OUTT)


def _bflags(w):
    """B's candidate inputs past the first 11 -> its flags: 2 cover + 4 share + 3 regn, so regn is the odd part"""
    rest = w - 3 * (w % 2)
    return dict(cover=rest in (2, 6), share=rest >= 4, regn=w % 2 == 1)


def even_map(m):
    """(b, G, G) tokens -> the same inside cycling over m's used colours: each an even share, as B reads the scene
    prior's palette at deploy, where nothing draws shares (e2e_read's stand-in, part 34)"""
    u = shares(m) > 0
    slots = torch.argsort((~u).byte(), dim=1, stable=True)
    k = torch.arange(m[0].numel(), device=m.device).view(m.shape[1:]) % u.sum(1).clamp(min=1)[:, None, None]
    return torch.where(m != OUTT, slots.gather(1, k.flatten(1)).view(m.shape), OUTT)


def colstats(m):
    """(b, G, G) tokens -> (b, OUTT, 2): each colour's shares() and its region count (components of links4()); B's
    allow with arch.regn, and a B without it reads the share only"""
    ins = m != OUTT
    lab = labels(links4(m) > 0, ins).flatten(1)
    root = (lab == torch.arange(lab.shape[1], device=m.device)) & ins.flatten(1)
    n = torch.zeros(len(m), OUTT + 1, device=m.device).scatter_add_(1, m.flatten(1), root.float())[:, :OUTT]
    return torch.stack([shares(m), n], -1)


def turns(lk, v):
    """(b, G, G, nl) links and valid -> (b, G, G, nl) bool: the four axis links around each lattice corner where the
    border turns (one cut across each axis, all four valid). MALIS left A too few turns (part 29); train.corner"""
    c = v & (lk < 0.5)
    t = c[:, :-1, :-1, 0].int() + c[:, 1:, :-1, 0].int()
    s = c[:, :-1, :-1, 1].int() + c[:, :-1, 1:, 1].int()
    turn = (t == 1) & (s == 1) & v[:, :-1, :-1, 0] & v[:, 1:, :-1, 0] & v[:, :-1, :-1, 1] & v[:, :-1, 1:, 1]
    o = torch.zeros_like(v)
    o[:, :-1, :-1, 0] |= turn
    o[:, 1:, :-1, 0] |= turn
    o[:, :-1, :-1, 1] |= turn
    o[:, :-1, 1:, 1] |= turn
    return o


def shares(m):
    """(b, G, G) tokens -> (b, OUTT) float: each colour's share of the inside pixels (> 0 is used(); B's arch.share)"""
    c = torch.zeros(len(m), OUTT + 1, device=m.device).scatter_add_(1, m.flatten(1), torch.ones(m.flatten(1).shape,
                                                                                               device=m.device))
    c = c[:, :OUTT]
    return c / c.sum(1, keepdim=True).clamp(min=1)


def used(m):
    """(b, G, G) tokens -> (b, OUTT) bool: the colours the window uses"""
    u = torch.zeros(len(m), OUTT + 1, dtype=torch.bool, device=m.device)
    u.scatter_(1, m.flatten(1), True)
    return u[:, :OUTT]


def alinks(m, nl):
    """(b, G, G) tokens -> (b, G, G, nl) float: same colour as the OFF neighbour, both inside"""
    o = torch.zeros(*m.shape, 2, device=m.device)
    ins = m != OUTT
    o[:, :, :-1, 0] = ((m[:, :, :-1] == m[:, :, 1:]) & ins[:, :, :-1] & ins[:, :, 1:]).float()
    o[:, :-1, :, 1] = ((m[:, :-1] == m[:, 1:]) & ins[:, :-1] & ins[:, 1:]).float()
    if nl == 2:
        return o
    d = torch.zeros(*m.shape, 2, device=m.device)
    d[:, :-1, :-1, 0] = ((m[:, :-1, :-1] == m[:, 1:, 1:]) & ins[:, :-1, :-1] & ins[:, 1:, 1:]).float()
    d[:, :-1, 1:, 1] = ((m[:, :-1, 1:] == m[:, 1:, :-1]) & ins[:, :-1, 1:] & ins[:, 1:, :-1]).float()
    return torch.cat([o, d], -1)


def extra_cuts(lk, share, g=None, kmax=8):
    """links -> the same with region-shaped extra cuts in a `share` of the windows: a picked window is split into 2 to
    kmax random Voronoi cells and every link across a cell border is cut, so real regions come in pieces whose right
    colour is their neighbour's (option 3's merging B, part 29). Never adds a join"""
    b, n, dev = lk.shape[0], lk.shape[1], lk.device
    pts = torch.rand(b, kmax, 2, device=dev, generator=g) * n
    k = 2 + (torch.rand(b, device=dev, generator=g) * (kmax - 1)).long()
    pick = torch.rand(b, device=dev, generator=g) < share
    yy, xx = torch.meshgrid(torch.arange(n, device=dev), torch.arange(n, device=dev), indexing="ij")
    d = (yy[None, ..., None] - pts[:, None, None, :, 0]) ** 2 + (xx[None, ..., None] - pts[:, None, None, :, 1]) ** 2
    c = d.masked_fill(torch.arange(kmax, device=dev) >= k[:, None, None, None], float("inf")).argmin(-1)
    out = lk.clone()
    for ch, (dy, dx) in enumerate(OFF):
        sa, sb = _sl(dy, dx)
        out[..., ch][sa] = out[..., ch][sa] * ((c[sa] == c[sb]) | ~pick[:, None, None])
    return out


def links4(m):
    """b_region's form of alinks(m, 4), kept because its float ops differ in order (bit-equal either way)"""
    ins, o = m != OUTT, torch.zeros(*m.shape, 4, device=m.device)
    for ch, (dy, dx) in enumerate(OFF):
        sa, sb = _sl(dy, dx)
        o[..., ch][sa] = ((m[sa] == m[sb]) & ins[sa] & ins[sb]).float()
    return o


def valid(m, nl):
    """(b, G, G, nl) bool: the link variables that exist (both pixels inside)"""
    ins = m != OUTT
    v = torch.zeros(*m.shape, nl, dtype=torch.bool, device=m.device)
    v[:, :, :-1, 0] = ins[:, :, :-1] & ins[:, :, 1:]
    v[:, :-1, :, 1] = ins[:, :-1] & ins[:, 1:]
    if nl == 4:
        v[:, :-1, :-1, 2] = ins[:, :-1, :-1] & ins[:, 1:, 1:]
        v[:, :-1, 1:, 3] = ins[:, :-1, 1:] & ins[:, 1:, :-1]
    return v


def ncol(m):
    """(b,) distinct colours among each window's inside pixels, 1..64"""
    h = torch.zeros(len(m), OUTT + 1, device=m.device)
    h.scatter_(1, m.flatten(1).clamp(max=OUTT), 1.0)
    return h[:, :OUTT].sum(1).long().clamp(1, 64)


def lone(lk, v):
    """-> (inside pixels with no 4-neighbour link: lone pixels, inside), each (b, G, G) bool"""
    lk, v = lk[..., :2], v[..., :2]
    ins = v.any(-1)
    p = nn.functional.pad(lk, (0, 0, 1, 1, 1, 1))
    nbl = torch.stack([lk[..., 0], lk[..., 1], p[:, 1:-1, :-2, 0], p[:, :-2, 1:-1, 1]], -1)
    return ins & (nbl.sum(-1) == 0), ins


def stats(lk, v):
    """(link share, share of inside pixels with no 4-neighbour link: lone pixels)"""
    lo, ins = lone(lk, v)
    return float(lk[..., :2][v[..., :2]].mean()), float(lo.sum() / ins.sum())


NDET = 16
DET_EDGES = [1e-3 * 500 ** (i / (NDET - 2)) for i in range(NDET - 1)]  # 0.001..0.5: simple windows ~0.01, busy ~0.1


def detail(m):
    """(b,) each window's lone-pixel share binned to 1..NDET (0 is 'unknown'): A drew one speck rate everywhere, 3x the
    real specks on simple windows and too few on busy ones (part 23), so it is told the window's"""
    lo, ins = lone(alinks(m, 2), valid(m, 2))
    share = lo.flatten(1).sum(1) / ins.flatten(1).sum(1).clamp(min=1)
    return torch.bucketize(share, torch.as_tensor(DET_EDGES, dtype=share.dtype, device=share.device)) + 1


def labels(j, ins, cap=1000):
    """j (b, G, G, 4) bool joins -> (b, G, G) long: each pixel's component as its smallest pixel index (label propagation
    with pointer jumping); outside pixels stay their own"""
    b, g_ = j.shape[:2]
    lab = torch.arange(g_ * g_, device=j.device).view(1, g_, g_).expand(b, g_, g_).clone()
    for _ in range(cap):
        old = lab
        lab = lab.clone()
        for ch, (dy, dx) in enumerate(OFF):
            sa, sb = _sl(dy, dx)
            m = j[..., ch][sa]
            mn = torch.minimum(lab[sa], lab[sb])
            lab[sa] = torch.where(m, torch.minimum(lab[sa], mn), lab[sa])
            lab[sb] = torch.where(m, torch.minimum(lab[sb], mn), lab[sb])
        f = lab.view(b, -1)
        for _ in range(3):
            f = f.gather(1, f)
        lab = f.view(b, g_, g_)
        if torch.equal(lab, old):
            return lab
    raise RuntimeError("label propagation did not converge")


@torch.no_grad()
def regfeat(lk, kn, ins, v):
    """A's region features from the KNOWN links (links_reg.py): per link, ends connected / separated by a known cut / log
    merged size; per pixel, log region size, extent, region count and a random region id. -> (b, NF, G, G)"""
    b, g_ = ins.shape[:2]
    known = kn > 0.5
    lab = labels((lk > 0.5) & known & v, ins)
    gl = (lab + torch.arange(b, device=lab.device)[:, None, None] * g_ * g_).flatten()
    insf = ins.flatten().float()
    size = torch.zeros(b * g_ * g_, device=lab.device).index_add_(0, gl, insf)
    yy, xx = torch.meshgrid(torch.arange(g_, device=lab.device), torch.arange(g_, device=lab.device), indexing="ij")
    yy, xx = yy.expand(b, g_, g_).flatten().float(), xx.expand(b, g_, g_).flatten().float()
    big = torch.full((b * g_ * g_,), 1e9, device=lab.device)
    ext = []
    for c in (yy, xx):
        lo = big.scatter_reduce(0, gl, torch.where(insf > 0, c, 1e9), "amin")
        hi = (-big).scatter_reduce(0, gl, torch.where(insf > 0, c, -1e9), "amax")
        ext.append(((hi - lo + 1)[gl].clamp(min=1).log2() / 6).view(b, g_, g_))
    rid = torch.randn(b * g_ * g_, 4, device=lab.device)[gl].view(b, g_, g_, 4)
    nreg = ((lab.flatten(1) == torch.arange(g_ * g_, device=lab.device)) & ins.flatten(1)).sum(1).float()
    psize = size[gl].view(b, g_, g_)
    la = torch.zeros(b, g_, g_, 4, dtype=torch.long, device=lab.device)
    lb = torch.zeros(b, g_, g_, 4, dtype=torch.long, device=lab.device)
    for ch, (dy, dx) in enumerate(OFF):
        sa, sb = _sl(dy, dx)
        la[..., ch][sa] = gl.view(b, g_, g_)[sa]
        lb[..., ch][sa] = gl.view(b, g_, g_)[sb]
    conn = (la == lb) & v
    lo_, hi_ = torch.minimum(la, lb), torch.maximum(la, lb)
    key = lo_ * (b * g_ * g_) + hi_
    kc = v & known & (lk < 0.5) & ~conn
    u = torch.unique(key[kc])  # sorted region pairs a known cut separates
    sep = ((u.numel() > 0) & (u[torch.searchsorted(u, key).clamp(max=max(u.numel() - 1, 0))] == key) & v & ~conn
           if u.numel() else torch.zeros_like(conn))
    merged = torch.where(conn, size[la], size[la] + size[lb]).clamp(min=1).log2() / 12 * v
    pix = [psize.clamp(min=1).log2() / 12, *ext, (nreg.clamp(min=1).log2() / 12)[:, None, None].expand(b, g_, g_)]
    out = torch.cat([conn.float(), sep.float(), merged, torch.stack(pix, -1) * ins[..., None], rid * ins[..., None]], -1)
    return out.permute(0, 3, 1, 2)


def _shift8(x, fill):
    p = nn.functional.pad(x, (1, 1, 1, 1), value=fill)
    return torch.stack([p[:, 1 + dy:1 + dy + G, 1 + dx:1 + dx + G] for dy, dx in NB8], -1)


@torch.no_grad()
def regions(lk, ins, g=None):
    """B's regions of the link graph, fixed for a whole draw: ids are window * GG + the region's smallest pixel index"""
    b, dev = len(ins), ins.device
    v = torch.zeros(*ins.shape, 4, dtype=torch.bool, device=dev)
    for ch, (dy, dx) in enumerate(OFF):
        sa, sb = _sl(dy, dx)
        v[..., ch][sa] = ins[sa] & ins[sb]
    gl = labels((lk > 0.5) & v, ins) + torch.arange(b, device=dev)[:, None, None] * GG
    N, flat, insf = b * GG, gl.flatten(), ins.flatten()
    size = torch.zeros(N, device=dev).index_add_(0, flat, insf.float())
    nl, nin = _shift8(gl, -1), _shift8(ins, False)
    ok = nin & (nl != gl[..., None]) & ins[..., None]
    src, nbr = gl[..., None].expand_as(nl)[ok], nl[ok]  # touching (region, other region) pairs
    lo = torch.full((N,), N, device=dev).scatter_reduce(0, src, nbr, "amin")
    hi = torch.full((N,), -1, device=dev).scatter_reduce(0, src, nbr, "amax")
    host = torch.where(lo == hi, lo, -1)
    yy, xx = torch.meshgrid(torch.arange(G, device=dev), torch.arange(G, device=dev), indexing="ij")
    ext = []
    for c in (yy.expand(b, G, G).flatten().float(), xx.expand(b, G, G).flatten().float()):
        a = torch.full((N,), 1e9, device=dev).scatter_reduce(0, flat, torch.where(insf, c, 1e9), "amin")
        z = torch.full((N,), -1e9, device=dev).scatter_reduce(0, flat, torch.where(insf, c, -1e9), "amax")
        ext.append((z - a + 1).clamp(min=1).log2() / 6)
    isreg = size > 0
    rid = torch.randn(N, 4, device=dev, generator=g)
    return {"gl": gl, "size": size, "host": host, "ext": torch.stack(ext, 1), "rid": rid, "isreg": isreg,
            "src": src, "nbr": nbr, "lk": lk}


def _state(R, m, known):
    """per region id: known, colour (OUTT unknown)"""
    flat, kf = R["gl"].flatten(), known.flatten() & (m.flatten() != OUTT)
    kreg = torch.zeros(len(R["size"]), dtype=torch.bool, device=m.device)
    kreg[flat[kf]] = True
    col = torch.full((len(R["size"]),), OUTT, dtype=torch.long, device=m.device)
    col[flat[kf]] = m.flatten()[kf]
    return kreg, col


# ---- the shared trunk

class Block(nn.Module):
    """pre-norm attention + MLP through SDPA"""

    def __init__(s, d, h=6):
        super().__init__()
        s.h, s.n1, s.n2 = h, nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(s, z):
        q, k, v = s.qkv(s.n1(z)).view(*z.shape[:2], 3, s.h, -1).permute(2, 0, 3, 1, 4)
        z = z + s.o(nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
        return z + s.mlp(s.n2(z))


class Trunk(nn.Module):
    """full-res dilated convs -> 2x2 patches -> transformer (plan code per 4x4 block, optional global token) -> full-res
    convs. Weights match the old nets by name; a fresh init draws in another order (no run starts from scratch)."""

    def _trunk(s, a, stem_in):
        s.arch = a
        s.stem = nn.Conv2d(stem_in, a.w, 3, padding=1)
        s.c1 = nn.ModuleList([nn.Conv2d(a.w, a.w, 3, padding=d, dilation=d) for d in (1, 2, 1)])
        s.down = nn.Conv2d(a.w, a.d, 2, 2)
        s.pos = nn.Parameter(torch.randn(1, (G // 2) ** 2, a.d) * 0.02)
        s.plan = nn.Embedding(a.pk + 2, a.d)

    def _blocks(s, a):
        s.blocks = nn.ModuleList([Block(a.d) for _ in range(a.depth)])
        s.norm = nn.LayerNorm(a.d)
        s.up = nn.ConvTranspose2d(a.d, a.w, 2, 2)
        s.c2 = nn.ModuleList([nn.Conv2d(a.w, a.w, 3, padding=d, dilation=d) for d in (1, 2, 4, 1)])

    def run(s, x, pl, glob=None, cell=None, extra=None):
        """x (b, C, G, G) stem input, cell (b, 16, 16, d) or None added on each plan cell, extra (b, w, G, G) or None
        added to the stem's output -> (b, w, G, G)"""
        h = s.stem(x) if extra is None else s.stem(x) + extra
        for c in s.c1:
            h = h + nn.functional.gelu(c(nn.functional.gelu(h)))
        z = s.down(h).flatten(2).transpose(1, 2) + s.pos
        pz = s.plan(pl) if cell is None else s.plan(pl) + cell
        z = z + pz.repeat_interleave(2, 1).repeat_interleave(2, 2).flatten(1, 2)
        if glob is not None:
            z = z + glob[:, None, :]
        for blk in s.blocks:  # grad_ckpt: recompute each block in backward (the trainer's --grad-ckpt; the same maths, less memory)
            z = torch.utils.checkpoint.checkpoint(blk, z, use_reentrant=False) if s.training and getattr(s, "grad_ckpt", False) else blk(z)
        h = h + s.up(s.norm(z).transpose(1, 2).reshape(len(x), s.arch.d, G // 2, G // 2))
        for c in s.c2:
            h = h + nn.functional.gelu(c(nn.functional.gelu(h)))
        return h


# ---- stage A

class LinkNet(Trunk):
    """the trunk on (known links, known mask, inside [, own previous probabilities] [, region features]) + the plan
    [+ the colour count]; per pixel nl link logits"""

    def __init__(s, a):
        super().__init__()
        assert not a.regf or a.nl == 4, "region features read all four link kinds"
        s._trunk(a, 2 * a.nl + 1 + a.nl * a.self_cond + NF * a.regf)
        if a.cnt:
            s.cnt = nn.Embedding(66, a.d)  # 0 unknown, 1-64 colours; zero start, so a fork from a count-free net is identical
            nn.init.zeros_(s.cnt.weight)
        if a.det:
            s.det = nn.Embedding(NDET + 1, a.d)  # 0 unknown; zero start as cnt's
            nn.init.zeros_(s.det.weight)
        if a.pf:
            s.pf = nn.Linear(a.pf, a.d)  # zero start: a fork from a net without it is identical
            nn.init.zeros_(s.pf.weight), nn.init.zeros_(s.pf.bias)
        s._blocks(a)
        s.out = nn.Sequential(nn.GELU(), nn.Linear(a.w, a.w), nn.GELU(), nn.Linear(a.w, a.nl))
        if a.pal:  # a set encoder: per colour, then mean and max over the used ones; zero out, so a fork is identical
            s.pal = nn.Sequential(nn.Linear(4, a.d), nn.GELU(), nn.Linear(a.d, a.d))
            s.palo = nn.Linear(2 * a.d, a.d)
            nn.init.zeros_(s.palo.weight), nn.init.zeros_(s.palo.bias)
        if a.lsd:  # one layer, as the paper's 1x1 conv beside the affinities: the trunk, not the head, must learn shape
            s.lsd = nn.Sequential(nn.GELU(), nn.Linear(a.w, NLSD))
        if a.guide:  # zero start, so a fork from a guide-free net is identical
            s.gd = nn.Conv2d(4, a.w, 3, padding=1)
            nn.init.zeros_(s.gd.weight), nn.init.zeros_(s.gd.bias)
        if a.fcol:  # zero start as gd's
            s.fc = nn.Conv2d(4, a.w, 3, padding=1)
            nn.init.zeros_(s.fc.weight), nn.init.zeros_(s.fc.bias)
        if a.zdim:  # the seed's encoder (64 px -> 4x4 cells -> mean, log-variance) and its zero-start token
            c = (2 * a.nl + 1, 64, 128, 192, 256)
            s.enc = nn.Sequential(*[m for i in range(4) for m in (nn.Conv2d(c[i], c[i + 1], 4, 2, 1), nn.GELU())],
                                  nn.Flatten(), nn.Linear(256 * 16, 2 * a.zdim))
            s.zin = nn.Linear(a.zdim, a.d)
            nn.init.zeros_(s.zin.weight), nn.init.zeros_(s.zin.bias)
        if a.cq:  # the coarse code's encoder (64 px -> a cqs px grid of cq numbers) and its zero-start input on the cells
            assert not a.zdim and a.cqs in (4, 8, 16, 32) and a.cql % 2, "cq: no seed beside it, a cell of 4-32 px, odd levels"
            c, k = (2 * a.nl + 1, 64, 128, 192, 256, 256), int(math.log2(a.cqs))
            s.cqe = nn.Sequential(*[m for i in range(k) for m in (nn.Conv2d(c[i], c[i + 1], 4, 2, 1), nn.GELU())],
                                  nn.Conv2d(c[k], a.cq, 1), nn.GroupNorm(a.cq, a.cq))
            # The GroupNorm spreads each channel over the levels from step 0. Without it (cq1) the fresh encoder's
            # outputs sat at 0.02 +- 0.005, every cell rounded to the middle level 0, and with cqin at zero neither got
            # a gradient: a dead code (entropy 0). ponytail: per window, so the window's own mean is not in the code.
            s.cqin = nn.Linear(2 * a.cq, a.d)  # the code and which channels are kept
            nn.init.zeros_(s.cqin.weight), nn.init.zeros_(s.cqin.bias)
            s.register_buffer("cqm", torch.tensor([a.cqs, a.cql] + ([a.cqrep, a.cqsig] if a.cqrep or a.cqsig else [])))  # what Arch.of cannot read off a shape

    @staticmethod
    def _enc_in(m, nl):
        lk, v = alinks(m, nl), valid(m, nl)
        return torch.cat([lk * v, v.float(), (m != OUTT)[..., None].float()], -1).permute(0, 3, 1, 2)

    def encode(s, m):
        """the real windows m (b, G, G) -> the seed's posterior (mean, log-variance), each (b, zdim)"""
        return s.enc(s._enc_in(m, s.arch.nl)).float().chunk(2, -1)

    def code(s, m, keep):
        """the real windows m (b, G, G), keep (b,) channels kept -> (b, G/cqs, G/cqs, 2 cq): the FSQ code (Mentzer 2023:
        bounded, rounded, a straight-through gradient; no codebook, no commitment loss), the channels past `keep` at 0,
        then which are kept. keep 0 is no code."""
        a = s.arch
        y = s.cqe(s._enc_in(m, a.nl)).float().permute(0, 2, 3, 1)
        y = (2 * torch.sigmoid(1.6 * y) - 1 if a.cqsig else torch.tanh(y)) * ((a.cql - 1) / 2)
        q = (y + (y.round() - y).detach()) / ((a.cql - 1) / 2)
        mk = (torch.arange(a.cq, device=m.device) < keep[:, None]).float()[:, None, None, :]
        return torch.cat([q * mk, mk.expand_as(q)], -1)

    def forward(s, lk, kn, ins, pl, at, soft=None, cnt=None, det=None, pf=None, lsd=False, pal=None, guide=None, z=None,
                fcol=None):
        """lk, kn (b, G, G, nl) link values and which are known, ins (b, G, G), pl (b, 16, 16), at (n, 3) or None for
        every pixel, soft (b, G, G, nl) the carried map, cnt (b,), det (b,) detail()'s bins, pf (b, 16, 16, arch.pf)
        the scene prior's cell states or None (zeros), pal (b, 64, 4) pal_in(), guide (b, 4, G, G) guide_in() or None,
        z (b, arch.zdim) the seed, or with arch.cq the coarse code (code()), or None -> (n, nl) logits, or (b, G, G, nl); lsd: also (b, G, G, NLSD)"""
        a = s.arch
        x = [lk * kn, kn, ins[..., None].float()]
        if a.self_cond:
            x.append(torch.zeros_like(lk) if soft is None else soft)
        x = torch.cat(x, -1).permute(0, 3, 1, 2)
        if a.regf:  # the old FeatStem: cat before the conv, at the conv's dtype
            f = regfeat(lk, kn, ins, valid(torch.where(ins, 0, OUTT), 4))
            x = torch.cat([x, f.to(x.dtype)], 1)
        glob = s.cnt(cnt) if a.cnt and cnt is not None else None
        if a.det and det is not None:
            glob = s.det(det) if glob is None else glob + s.det(det)
        if a.pal and pal is not None:
            u, e = pal[..., 3:], s.pal(pal)
            z = s.palo(torch.cat([(e * u).sum(1) / u.sum(1).clamp(min=1), e.masked_fill(u == 0, -1e4).amax(1)], -1))
            glob = z if glob is None else glob + z
        if a.zdim and z is not None:
            glob = s.zin(z.to(x.dtype)) if glob is None else glob + s.zin(z.to(x.dtype))
        ex = s.gd(guide.to(x.dtype)) if a.guide and guide is not None else None
        if a.fcol and fcol is not None:  # (b, 4, G, G) frag_in()
            ex = s.fc(fcol.to(x.dtype)) if ex is None else ex + s.fc(fcol.to(x.dtype))
        cell = s.pf(pf.to(x.dtype)) if a.pf and pf is not None else None
        if a.cq and z is not None:  # each code cell's input on the 4 px plan cells under it
            f = a.cqs // 4
            c = s.cqin(z.to(x.dtype)).repeat_interleave(f, 1).repeat_interleave(f, 2)
            cell = c if cell is None else cell + c
        if a.cqrep:
            pl = torch.full_like(pl, a.pk + 1)
        h = s.run(x, pl, glob, cell, ex).permute(0, 2, 3, 1)
        if at is None:
            o = s.out(h)
        else:
            w, y, x_ = at.unbind(1)
            o = s.out(h[w, y, x_])
        return (o, s.lsd(h)) if lsd else o


NLSD = 6


@torch.no_grad()
def lsds(lk, v, ins, sig=3.0):
    """local shape descriptors (Sheridan 2022, Nat. Methods) of the true regions, 2D: each pixel's own region inside
    a Gaussian window of sigma `sig` -> (b, G, G, 6): the share of the window's mass it fills, its mean offset / sig,
    and its covariance (yy, xx, xy) / sig^2. lk, v (b, G, G, 4), ins (b, G, G)"""
    lab = labels((lk > 0.5) & v, ins).float()  # ids < 4096: exact in fp32
    r = int(2 * sig)
    k, b, G = 2 * r + 1, *lab.shape[:2]
    U = nn.functional.unfold(nn.functional.pad(lab[:, None], (r,) * 4, value=-1), k).view(b, k * k, G, G)
    d = torch.arange(-r, r + 1, device=lab.device, dtype=lab.dtype)
    dy, dx = (t.reshape(1, -1, 1, 1) for t in torch.meshgrid(d, d, indexing="ij"))
    g = torch.exp(-(dy ** 2 + dx ** 2) / (2 * sig ** 2))
    W = g * (U == lab[:, None])  # outside pixels keep their own id, so only p itself matches an outside p
    s = W.sum(1)
    my, mx = (W * dy).sum(1) / s, (W * dx).sum(1) / s
    cyy, cxx, cxy = ((W * q).sum(1) / s - a * c for q, a, c in ((dy * dy, my, my), (dx * dx, mx, mx), (dy * dx, my, mx)))
    return torch.stack([s / g.sum(), my / sig, mx / sig, cyy / sig ** 2, cxx / sig ** 2, cxy / sig ** 2], -1)


def a_loss(net, m, pl, g=None, rate=None, nmax=16384, cdrop=0.0, rp=1.0, rmin=0.0, flip=0.0, self_flip=0.0, map_noise=0.0, pf=None,
           per=False, malis=0.0, lsd=0.0, malis_pow=1.0, malis_rate=False, pv=None, ref=None, corner=0.0,
           corner_bal=False, per_rate=False, guide=(0.5, 2.0, 0.5, 0.03), z=None, deep_k=0, deep_grad=2,
           fcol=(4, 0.3, 0.5)):
    """BCE on a U^(1/rp) share of the links hidden (or `rate`); SELF nets take a gradient-free first guess half the time.
    flip > 0 (the revision loss, GIDD-like): a U * flip share of the known links is shown flipped, and the BCE also
    covers known links (as many as hidden ones), so A learns which of its committed links are wrong.
    self_flip > 0: that share is instead re-drawn from A's own gradient-free guess with it hidden, so the wrong links
    shown are A's plausible errors, not random breaks (uniform flips taught smoothing, rev2); only the re-drawn links
    are scored, at weight self_flip beside the hidden links' BCE
    map_noise t > 0: the self-conditioning first guess is fed as draw.py's `map = noise:t` feeds it,
    sigmoid((logit + n) / t) with n logistic a link, so A learns to read a sampled map, not the average (todo/207)
    per: each window's mean BCE (b,), for DDO's likelihood ratio on a mask shared through `g`; not with self_flip
    malis > 0: adds, at this weight, every hidden link's BCE weighted by the pixel pairs it decides (pad.gen.edgecol.malis)
    in the graph of the known links and A's guesses (no truth: it would move A's rate), normalised a window: the plain
    BCE weighs a leak that merges two large regions like a link inside one, and the judges see the merge (part 29)
    malis_rate: each window's MALIS scaled by its hidden share over the batch mean, as its plain BCE grows with it
    ref: a frozen net whose probabilities replace the truth as the plain term's target (train.anchor): with malis, the
    truth reaches A only through the links that set the layout, and the rest stay where ref has them
    lsd > 0: adds, at this weight, the MSE of the arch's LSD head against lsds() of the true regions, inside pixels:
    an auxiliary task that makes the trunk read the shape of the region a link belongs to (Sheridan 2022, part 29)
    corner > 0: adds, at this weight, the mean BCE of the hidden links around the real border turns (turns()).
    corner_bal: cut turn links weighted by the window's hidden cut rate r, joined ones by 1 - r (mc1 moved the rate)
    per_rate (with per): also each window's mean join probability per link kind (b, nl), on the same sampled links,
    for train.ddo_rate's hold on the rate DDO otherwise shifts (part 30)
    guide: arch.guide's degradation (sigma lo, sigma hi, shift, noise), drawn afresh a window (guide_in)
    fcol: arch.fcol's (smallest fragment shown, top swap share, share of windows shown) for frag_real()
    z: (b, arch.zdim) the windows' seeds (train.py samples them from net.encode and adds the KL)
    deep_k > 0 (todo/213): the map is the draw's, carried over deep_k gradient-free passes and then deep_grad passes with
    gradient (the last one scored), each on a nested share (i / (n - 1))^2 of the window's known links, the draw's sq
    schedule: pass 0 knows nothing, the last knows them all; the plain BCE on the hidden links"""
    a = net.arch
    assert not lsd or (a.lsd and a.nl == 4 and not per), "LSD: the arch's head, all four link kinds, not DDO"
    assert not corner or not (per or flip or ref is not None), "corner is for the plain loss"
    lk, v = alinks(m, a.nl), valid(m, a.nl)
    cnt = ncol(m).masked_fill(torch.rand(len(m), device=m.device, generator=g) < cdrop, 0) if a.cnt else None
    det = detail(m).masked_fill(torch.rand(len(m), device=m.device, generator=g) < cdrop, 0) if a.det else None
    assert not a.pal or pv is not None, "arch.pal: a_loss needs the windows' palettes (pv)"
    pal = pal_in(pv, m) if a.pal else None
    assert not a.guide or pv is not None, "arch.guide: a_loss needs the windows' palettes (pv)"
    gd = guide_in(m, pv, guide[:2], guide[2], guide[3], g) if a.guide else None
    r = rmin + (1 - rmin) * torch.rand(len(m), 1, 1, 1, device=m.device, generator=g) ** (1 / rp) if rate is None else rate
    hid = v & (torch.rand(v.shape, device=m.device, generator=g) < r)
    at4 = hid.nonzero()
    if len(at4) > nmax:
        at4 = at4[torch.randperm(len(at4), device=m.device, generator=g)[:nmax]]
    kn, soft, x, at_s = (v & ~hid).float(), None, lk, None
    if a.fcol:
        assert a.nl == 4 and pv is not None, "arch.fcol: four link kinds, and the palettes (pv)"
        fc = frag_in(frag_real(m, kn, *fcol, g), pv)
    else:
        fc = None
    if deep_k:
        assert a.self_cond and deep_grad >= 1 and not (flip or per or malis or lsd or corner or map_noise or ref is not None), \
            "deep: a self_cond A's plain loss"
        u, n = torch.rand(v.shape, device=m.device, generator=g), deep_k + deep_grad
        with torch.autocast(m.device.type, torch.bfloat16, enabled=m.device.type == "cuda"):
            for i in range(n):
                ki, last = kn * (u < (i / (n - 1)) ** 2), i == n - 1
                with torch.set_grad_enabled(i >= deep_k and torch.is_grad_enabled()):
                    lo = net(lk, ki, m != OUTT, pl, at4[:, :3] if last else None, soft, cnt, det, pf, pal=pal, guide=gd,
                             z=z, fcol=fc)
                    if not last:
                        soft = lo.float().sigmoid() * (1 - ki)
        lo = lo.float().gather(1, at4[:, 3:])[:, 0]
        return nn.functional.binary_cross_entropy_with_logits(lo, lk[at4[:, 0], at4[:, 1], at4[:, 2], at4[:, 3]])
    if flip and self_flip:
        f = flip * torch.rand(len(m), 1, 1, 1, device=m.device, generator=g)
        S = (kn > 0) & (torch.rand(v.shape, device=m.device, generator=g) < f)
        with torch.no_grad(), torch.autocast(m.device.type, torch.bfloat16, enabled=m.device.type == "cuda"):
            p = net(lk, kn * ~S, m != OUTT, pl, None, cnt=cnt, det=det, pf=pf, pal=pal, guide=gd, z=z, fcol=fc).float().sigmoid()
        x = torch.where(S, (torch.rand(p.shape, device=m.device, generator=g) < p).float(), lk)
        at_s = S.nonzero()
        at_s = at_s[torch.randperm(len(at_s), device=m.device, generator=g)[:nmax]]
    elif flip:
        f = flip * torch.rand(len(m), 1, 1, 1, device=m.device, generator=g)
        x = torch.where((kn > 0) & (torch.rand(v.shape, device=m.device, generator=g) < f), 1 - lk, lk)
        at_k = (kn > 0).nonzero()
        at_k = at_k[torch.randperm(len(at_k), device=m.device, generator=g)[:max(len(at4), 1)]]
        at4 = torch.cat([at4, at_k])
    with torch.autocast(m.device.type, torch.bfloat16, enabled=m.device.type == "cuda"):
        if a.self_cond and torch.rand(1, generator=g, device=m.device) < 0.5:
            with torch.no_grad():
                soft = net(x, kn, m != OUTT, pl, None, cnt=cnt, det=det, pf=pf, pal=pal, guide=gd, z=z, fcol=fc).float()
                if map_noise:
                    u = torch.rand(soft.shape, device=m.device, generator=g).clamp(1e-6, 1 - 1e-6)
                    soft = soft + u.logit()
                soft = (soft / (map_noise or 1.0)).sigmoid() * (1 - kn)
        at = at4 if at_s is None else torch.cat([at4, at_s])
        # malis: the whole map, for the graph; the plain BCE reads its sampled links from it
        lo = net(x, kn, m != OUTT, pl, None if malis or corner else at[:, :3], soft, cnt, det, pf, lsd=bool(lsd), pal=pal,
                 guide=gd, z=z, fcol=fc)
    lo, sh = lo if lsd else (lo, None)
    lo = full = lo.float()
    if malis or corner:
        lo = full[at[:, 0], at[:, 1], at[:, 2]]
    lo, y = lo.gather(1, at[:, 3:])[:, 0], lk[at[:, 0], at[:, 1], at[:, 2], at[:, 3]]
    if ref is not None:
        assert not (per or flip or lsd), "anchor is for the plain loss"
        with torch.no_grad(), torch.autocast(m.device.type, torch.bfloat16, enabled=m.device.type == "cuda"):
            ro = ref(x, kn, m != OUTT, pl, None if malis else at[:, :3], soft, cnt, det, pf, pal=pal).float()
        y = (ro[at[:, 0], at[:, 1], at[:, 2]] if malis else ro).gather(1, at[:, 3:])[:, 0].sigmoid()
    aux = lsd * ((sh.float() - lsds(lk, v, m != OUTT)) ** 2).mean(-1)[m != OUTT].mean() if lsd else 0.0
    if corner:
        cw = (turns(lk, v) & hid).float()
        cb = nn.functional.binary_cross_entropy_with_logits(full, lk, reduction="none")
        if corner_bal:  # the term's mean target is the window's own cut rate, so it moves where turns go, not how many
            hf, d = hid.float(), (1, 2, 3)
            r = ((1 - lk) * hf).sum(d) / hf.sum(d).clamp(min=1)
            cc, cj = cw * (1 - lk), cw * lk
            mc = (cc * cb).sum(d) / cc.sum(d).clamp(min=1)
            mj = (cj * cb).sum(d) / cj.sum(d).clamp(min=1)
            aux = aux + corner * (r * mc + (1 - r) * mj).mean()
        else:
            aux = aux + corner * ((cw * cb).sum((1, 2, 3)) / cw.sum((1, 2, 3)).clamp(min=1)).mean()
    if malis:
        assert not (per or flip), "MALIS is for the plain loss"
        import numpy as np
        from pad.gen.edgecol import malis as M
        aff = torch.where(kn > 0, lk, full.detach().sigmoid())
        # the weight reads A's own map only, no truth (every link a join candidate): a link's pairs are those it merges
        # in the maximin forest of the known links and A's guesses. A weight from the truth moves a sampler's rate
        # (malis1 cut half its links; class shares still pushed +0.059 at 90% hidden, probes/palette/malis_bias.py);
        # one from the input alone leaves each link's optimum at P(y | x) and only says which errors set the layout
        w = torch.from_numpy(M.weights(aff.cpu().numpy(), np.ones(aff.shape, np.float32), v.cpu().numpy(),
                                       np.array(OFF[:a.nl], np.int64))).to(m.device) ** malis_pow * hid
        bce = nn.functional.binary_cross_entropy_with_logits(full, lk, reduction="none")
        mal = (w / w.sum((1, 2, 3), keepdim=True).clamp(min=1) * bce).sum((1, 2, 3))
        if malis_rate:  # a window sums to 1 at any hidden share r: ~1/r strong against the BCE on the detail steps
            r_w = hid.sum((1, 2, 3)) / v.sum((1, 2, 3)).clamp(min=1)
            mal = mal * r_w / r_w.mean().clamp(min=1e-6)
        mal = mal.sum() / len(m)
        return nn.functional.binary_cross_entropy_with_logits(lo, y) + malis * mal + aux
    if per:
        assert at_s is None, "per is not for self_flip"
        bce = _per_window(nn.functional.binary_cross_entropy_with_logits(lo, y, reduction="none"), at[:, 0], len(m))
        if not per_rate:
            return bce
        return bce, _per_window(lo.sigmoid(), at[:, 0] * a.nl + at[:, 3], len(m) * a.nl).view(len(m), a.nl)
    if at_s is None:
        return nn.functional.binary_cross_entropy_with_logits(lo, y) + aux
    bce = nn.functional.binary_cross_entropy_with_logits(lo, y, reduction="none")
    return bce[:len(at4)].mean() + self_flip * (bce[len(at4):].mean() if len(at_s) else 0.0) + aux


# ---- stage B (region-native)

class RegionB(Trunk):
    """colours regions: pixel features pooled over each region, one colour drawn a region, candidates scored with
    their Oklab and how near / dense / common they are among the known colours; a known touching region's colour is
    never offered"""

    def __init__(s, a):
        super().__init__()
        s.nc = 8 + 2 * a.cover + 4 * a.share + 3 * a.regn
        s._trunk(a, 5 + 4 + NFR)
        s._blocks(a)
        s.out = nn.Sequential(nn.GELU(), nn.Linear(a.w, a.w), nn.GELU(), nn.Linear(a.w, 1))
        s.cand2 = nn.Sequential(nn.Linear(3 + s.nc, a.w), nn.GELU(), nn.Linear(a.w, a.w))  # after out, as the old net: Adam's state resumes by order

    def load_state_dict(s, sd, *args, **kw):
        w = sd["cand2.0.weight"]
        if w.shape[1] < 3 + s.nc:  # a B without COVER's inputs: they start at zero
            sd = dict(sd)
            sd["cand2.0.weight"] = torch.cat([w, w.new_zeros(w.shape[0], 3 + s.nc - w.shape[1])], 1)
        return super().load_state_dict(sd, *args, **kw)

    def forward(s, m, pv, known, allow, pl, R, q, merge=False):
        """m (b, G, G) tokens, pv (b, 64, 3) Oklab, known (b, G, G), allow (b, 64), pl (b, 16, 16), R regions(),
        q (n,) region ids -> logits (n, 64). merge: a known touching region's colour is offered too (option 3)"""
        b, dev, N = len(m), m.device, len(R["size"])
        assert not s.arch.share or allow.is_floating_point(), "arch.share: allow is shares(), not used()"
        assert not s.arch.regn or allow.dim() == 3, "arch.regn: allow is colstats()"
        nr = allow[..., 1].float() if allow.dim() == 3 else None
        allow = allow[..., 0] if allow.dim() == 3 else allow
        sh, allow = allow.float(), allow > 0
        ins = m != OUTT
        kn = known & ins
        kreg, col = _state(R, m, kn)
        gl, host, size = R["gl"], R["host"], R["size"]
        win = torch.arange(N, device=dev) // GG
        hk = (host >= 0) & kreg[host.clamp(min=0)]
        hcol = pv[win, col[host.clamp(min=0)].clamp(max=OUTT - 1)] * hk[:, None]
        enc = (size <= 4) & (host >= 0)
        hrid = R["rid"][host.clamp(min=0)] * (host >= 0)[:, None]
        reg = torch.cat([(size.clamp(min=1).log2() / 12)[:, None], R["ext"], R["rid"], hrid, enc[:, None].float(),
                         hcol, hk[:, None].float()], 1)
        lab = torch.gather(pv, 1, m.clamp(max=OUTT - 1).flatten(1)[..., None].expand(-1, -1, 3)).view(*m.shape, 3)
        k = kn[..., None].float()
        x = torch.cat([lab * k, ins[..., None].float(), k, R["lk"], reg[gl] * ins[..., None]], -1)
        h = s.run(x.permute(0, 3, 1, 2), pl)
        flat, insf = gl.flatten(), ins.flatten()
        hp = h.permute(0, 2, 3, 1).reshape(N, -1).float()
        hr = torch.zeros(N, hp.shape[1], device=dev).index_add_(0, flat[insf], hp[insf]) / size.clamp(min=1)[:, None]
        oh = nn.functional.one_hot(torch.where(kn, m, OUTT), OUTT + 1)[..., :OUTT].permute(0, 3, 1, 2).float()
        cf = []
        for r in (2, 4, 8):
            d = nn.functional.max_pool2d(oh, 2 * r + 1, 1, r).permute(0, 2, 3, 1).reshape(N, OUTT)
            cf.append(torch.zeros(N, OUTT, device=dev).scatter_reduce_(0, flat[insf, None].expand(-1, OUTT), d[insf], "amax")[q])
        d = nn.functional.avg_pool2d(oh, 9, 1, 4, count_include_pad=False).permute(0, 2, 3, 1).reshape(N, OUTT)
        cf.append((torch.zeros(N, OUTT, device=dev).index_add_(0, flat[insf], d[insf]) / size.clamp(min=1)[:, None])[q])
        kd = kreg & enc  # known dots, by host
        sib = torch.zeros(N, OUTT, device=dev)
        sib.index_put_((host[kd], col[kd]), torch.ones(int(kd.sum()), device=dev), accumulate=True)
        sq = sib[host[q].clamp(min=0)] * (host[q] >= 0)[:, None]
        cf += [sq / sq.sum(1, keepdim=True).clamp(min=1), sq.log1p() / 3]
        wpx = oh.sum((2, 3))
        wreg = torch.zeros(b, OUTT + 1, device=dev).index_put_((win[kreg], col[kreg]), torch.ones(int(kreg.sum()), device=dev),
                                                               accumulate=True)[:, :OUTT]
        cf += [wpx.log1p()[win[q]] / 8, wreg.log1p()[win[q]] / 5]
        if s.arch.cover:
            hid = R["isreg"] & ~kreg
            nh = torch.zeros(b, device=dev).index_add_(0, win[hid], torch.ones(int(hid.sum()), device=dev))
            un = (allow & (wreg == 0)).float()
            owed = un.sum(1) / nh.clamp(min=1)
            cf += [un[win[q]], (un * owed.clamp(max=2)[:, None] / 2)[win[q]]]
        if s.arch.share:  # without it a 1-pixel colour is as likely as the background on any region
            nin = ins.flatten(1).sum(1).clamp(min=1).float()[:, None]
            done = wpx / nin
            owe = ((sh - done).clamp(min=0) * nin + 1).log2()[win[q]] - (size[q].float() + 1).log2()[:, None]
            cf += [sh.sqrt()[win[q]], done.sqrt()[win[q]], (sh - done)[win[q]], owe / 12]
        if s.arch.regn:  # the share says how much, not in how many pieces: one colour as a field or as many dots
            hid = R["isreg"] & ~kreg
            nh = torch.zeros(b, device=dev).index_add_(0, win[hid], torch.ones(int(hid.sum()), device=dev))
            ow = (nr - wreg).clamp(min=0)
            cf += [nr.log1p()[win[q]] / 5, ow.log1p()[win[q]] / 5, (ow / nh.clamp(min=1)[:, None]).clamp(max=2)[win[q]] / 2]
        cf = torch.stack(cf, -1)
        lo = s.out(hr[q][:, None] + s.cand2(torch.cat([pv[win[q]], cf], -1)))[..., 0].float()
        tk = kreg[R["nbr"]]
        forb = torch.zeros(N, OUTT + 1, dtype=torch.bool, device=dev)
        forb[R["src"][tk], col[R["nbr"][tk]]] = True
        ok = allow[win[q]]
        f = forb[q, :OUTT] & ok
        f &= (ok & ~f).any(1, keepdim=True) & (not merge)
        return lo.masked_fill(~ok, -1e4).masked_fill(f, -1e4)


def _per_window(loss, win, b):
    """per-term losses -> each window's mean (b,); a window with no term reads 0"""
    n = torch.zeros(b, device=loss.device).index_add_(0, win, torch.ones_like(loss))
    return torch.zeros(b, device=loss.device).index_add_(0, win, loss) / n.clamp(min=1)


def jitter(allow, s, g=None):
    """shares() (b, OUTT) or colstats() (b, OUTT, 2) -> the same, each used colour's share scaled by exp(N(0, u)), u ~
    U(0, s) a window, renormalised: deploy's shares come from a prior and do not fit A's regions (train.bnoise)"""
    sh = allow[..., 0] if allow.dim() == 3 else allow
    u = s * torch.rand(len(sh), 1, device=sh.device, generator=g)
    w = sh * torch.exp(u * torch.randn(sh.shape, device=sh.device, generator=g))
    w = w / w.sum(1, keepdim=True).clamp(min=1e-12)
    return torch.stack([w, allow[..., 1]], -1) if allow.dim() == 3 else w


def majority(gl, m, ins, n):
    """per-pixel region ids gl (b, G, G), real tokens m, inside, n ids -> (n,) the most common real token per region
    (0 for an empty id): a drawn region's target is what most of its pixels really are (train.bdrawn)"""
    k = OUTT + 1
    c = torch.bincount(gl[ins] * k + m[ins], minlength=n * k).view(n, k)
    return c.argmax(1)


def b_loss(net, m, pv, pl, g=None, rate=None, nmax=6144, rp=1.0, per=False, cut=0.0, own=0.0, noise=0.0, lk=None):
    """CE on each hidden region's colour, one term a region; a U^(1/rp) share of each window's regions hidden.
    per: each window's mean CE (b,), as a_loss's. cut > 0: extra_cuts in that share of the windows and the touch rule
    off, so B learns when a touching region is the same real region (option 3). own > 0: a U(0, own) share of each
    window's known regions carries B's own one-shot draw, not the real colour (train.bself, b_step_acc). lk (b, G, G, 4):
    the regions come from these links (A's draws, train.bdrawn), each region's target its majority real colour"""
    ins = m != OUTT
    base = links4(m) if lk is None else lk
    R = regions(extra_cuts(base, cut, g) if cut else base, ins, g)
    N, dev = len(R["size"]), m.device
    win = torch.arange(N, device=dev) // GG
    r = torch.rand(len(m), device=dev, generator=g) ** (1 / rp) if rate is None else torch.full((len(m),), rate, device=dev)
    hidreg = R["isreg"] & (torch.rand(N, device=dev, generator=g) < r[win])
    q = hidreg.nonzero()[:, 0]
    if len(q) > nmax:
        q = q[torch.randperm(len(q), device=dev, generator=g)[:nmax]]
    tcol = torch.zeros(N, dtype=torch.long, device=dev)
    if lk is None:
        tcol[R["gl"][ins]] = m[ins]
        mi = m
    else:  # known drawn regions read as painted in their majority colour, as B would have painted them right
        tcol = majority(R["gl"], m, ins, N)
        mi = torch.where(ins, tcol[R["gl"]], m)
    allow = colstats(m) if net.arch.regn else shares(m)
    if noise:  # B reads inexact shares, as from a prior at deploy
        allow = jitter(allow, noise, g)
    if own:  # the bookkeeping B reads at draw time includes its own errors; real colours only taught it to trust it
        u = own * torch.rand(len(m), device=dev, generator=g)
        S = R["isreg"] & ~hidreg & (torch.rand(N, device=dev, generator=g) < u[win])
        qs = S.nonzero()[:, 0]
        if len(qs):
            with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                ls = net(m, pv, ~(hidreg | S)[R["gl"]], allow, pl, R, qs, merge=cut > 0).float()
            sc = tcol.clone()
            sc[qs] = torch.multinomial(ls.softmax(-1), 1, generator=g)[:, 0]
            mi = torch.where(ins, sc[R["gl"]], mi)
    with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        lo = net(mi, pv, ~hidreg[R["gl"]], allow, pl, R, q, merge=cut > 0)
    if not own and lk is None:
        if per:
            return _per_window(nn.functional.cross_entropy(lo.float(), tcol[q], reduction="none"), win[q], len(m))
        return nn.functional.cross_entropy(lo.float(), tcol[q])
    ce = nn.functional.cross_entropy(lo.float(), tcol[q], reduction="none")
    ok = lo.float().gather(1, tcol[q][:, None])[:, 0] > -1e3
    if per:
        return _per_window(ce[ok], win[q][ok], len(m))
    return ce[ok].mean() if ok.any() else ce.sum() * 0


def widen(sd, seed=0):
    """a trunk state dict at width d -> one at 2d computing the same function (the width fork, owner 2026-11-22): every
    residual channel is copied, each head keeps its place with its dims copied (q scaled by 1/sqrt 2, as twice the dims
    double q.k), the MLP hidden is copied. A weight that reads a copied pair is split by a random share a, 1 - a: the
    sum is exact, and the split gives the copies different gradients, so they come apart in training (an even split
    keeps them tied for ever)"""
    g = torch.Generator().manual_seed(seed)
    d = sd["plan.weight"].shape[1]
    h = 6  # Block's heads
    i = torch.arange(2 * d)
    res = i % d, i // d                                       # (old index, copy) per new residual channel
    hd = d // h
    j, e = i // (2 * hd), i % (2 * hd)
    head = j * hd + e % hd, e // hd                           # within a head: its hd dims, then their copies
    hid = torch.arange(8 * d) % (4 * d), torch.arange(8 * d) // (4 * d)
    qkv = torch.cat([head[0] + p * d for p in range(3)]), head[1].repeat(3)

    def grow(t, dim, m):  # an axis that writes the copies: gather
        return t.index_select(dim, m[0])

    def read(t, dim, m):  # an axis that reads the copies: gather, then split each weight a / 1 - a over its pair
        a = torch.rand(t.shape, generator=g).to(t.dtype).index_select(dim, m[0])  # one share per pair
        t = t.index_select(dim, m[0])
        cp = m[1].view([-1 if k == dim else 1 for k in range(t.dim())]).bool()
        return t * torch.where(cp, 1 - a, a)

    out = dict(sd)
    for k, dim in (("down.weight", 0), ("down.bias", 0), ("plan.weight", 1), ("cnt.weight", 1), ("det.weight", 1), ("norm.weight", 0),
                   ("norm.bias", 0)):
        if k in sd:
            out[k] = grow(sd[k], dim, res)
    out["pos"] = grow(sd["pos"], 2, res)
    out["up.weight"] = read(sd["up.weight"], 0, res)
    for b in range(len({k.split(".")[1] for k in sd if k.startswith("blocks.")})):
        p = f"blocks.{b}."
        for n in ("n1", "n2"):
            for t in ("weight", "bias"):
                out[p + f"{n}.{t}"] = grow(sd[p + f"{n}.{t}"], 0, res)
        q = torch.ones(6 * d)
        q[:2 * d] = 2 ** -0.5
        out[p + "qkv.weight"] = read(grow(sd[p + "qkv.weight"], 0, qkv), 1, res) * q[:, None]
        out[p + "qkv.bias"] = grow(sd[p + "qkv.bias"], 0, qkv) * q
        out[p + "o.weight"] = read(grow(sd[p + "o.weight"], 0, res), 1, head)
        out[p + "o.bias"] = grow(sd[p + "o.bias"], 0, res)
        out[p + "mlp.0.weight"] = read(grow(sd[p + "mlp.0.weight"], 0, hid), 1, res)
        out[p + "mlp.0.bias"] = grow(sd[p + "mlp.0.bias"], 0, hid)
        out[p + "mlp.2.weight"] = read(grow(sd[p + "mlp.2.weight"], 0, res), 1, hid)
        out[p + "mlp.2.bias"] = grow(sd[p + "mlp.2.bias"], 0, res)
    return out


def ema_weights(ck):
    """a checkpoint's EMA as a plain state dict (AveragedModel keeps a `module.` prefix and an n_averaged)"""
    return {k[7:]: v for k, v in ck["ema"].items() if k.startswith("module.")}
