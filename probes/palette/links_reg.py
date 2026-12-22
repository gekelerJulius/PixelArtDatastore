# Region features for stage A (owner, 2026-11-20): A sees only links, so which pixels already form one region, how big it
# has grown and which regions a known cut already separates are global facts it must infer. These features hand them to it
# from the KNOWN links at every forward (training and each draw step alike); nothing is forced, A still decides every link.
# Per link (x4): ends already connected; ends' regions already separated by a known cut (a join would be a forbidden merge);
# log size of the region a join would make. Per pixel: log region size, log bbox height and width, a random 4-d region id
# (equal within a region, fresh each call, so attention can match a region across the window), log regions in the window.
import torch
from torch import nn

OFF = [(0, 1), (1, 0), (1, 1), (1, -1)]
NF = 4 * 3 + 1 + 2 + 4 + 1


def _sl(dy, dx):
    """slices of the link's start pixel and end pixel (links stored at the start)"""
    a = (slice(None), slice(0, -dy if dy else None), slice(max(0, -dx), -dx if dx > 0 else None))
    b = (slice(None), slice(dy, None), slice(max(0, dx), dx if dx < 0 else None))
    return a, b


def labels(j, ins, cap=1000):
    """j (b, G, G, 4) bool joins -> (b, G, G) long: the smallest pixel index of each pixel's component (label propagation
    with pointer jumping); outside pixels stay their own"""
    b, G = j.shape[:2]
    lab = torch.arange(G * G, device=j.device).view(1, G, G).expand(b, G, G).clone()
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
        lab = f.view(b, G, G)
        if torch.equal(lab, old):
            return lab
    raise RuntimeError("label propagation did not converge")


@torch.no_grad()
def regfeat(lk, kn, ins, v):
    """lk, kn (b, G, G, 4) float, ins (b, G, G) bool, v (b, G, G, 4) bool -> (b, NF, G, G)"""
    b, G = ins.shape[:2]
    known = kn > 0.5
    lab = labels((lk > 0.5) & known & v, ins)
    gl = (lab + torch.arange(b, device=lab.device)[:, None, None] * G * G).flatten()  # global label per pixel
    insf = ins.flatten().float()
    size = torch.zeros(b * G * G, device=lab.device).index_add_(0, gl, insf)
    yy, xx = torch.meshgrid(torch.arange(G, device=lab.device), torch.arange(G, device=lab.device), indexing="ij")
    yy, xx = yy.expand(b, G, G).flatten().float(), xx.expand(b, G, G).flatten().float()
    big = torch.full((b * G * G,), 1e9, device=lab.device)
    ext = []
    for c in (yy, xx):
        lo = big.scatter_reduce(0, gl, torch.where(insf > 0, c, 1e9), "amin")
        hi = (-big).scatter_reduce(0, gl, torch.where(insf > 0, c, -1e9), "amax")
        ext.append(((hi - lo + 1)[gl].clamp(min=1).log2() / 6).view(b, G, G))
    rid = torch.randn(b * G * G, 4, device=lab.device)[gl].view(b, G, G, 4)
    nreg = ((lab.flatten(1) == torch.arange(G * G, device=lab.device)) & ins.flatten(1)).sum(1).float()
    psize = size[gl].view(b, G, G)
    # per link: start and end labels, padded to (b, G, G)
    la, lb = torch.zeros(b, G, G, 4, dtype=torch.long, device=lab.device), torch.zeros(b, G, G, 4, dtype=torch.long, device=lab.device)
    for ch, (dy, dx) in enumerate(OFF):
        sa, sb = _sl(dy, dx)
        la[..., ch][sa] = gl.view(b, G, G)[sa]
        lb[..., ch][sa] = gl.view(b, G, G)[sb]
    conn = (la == lb) & v
    lo_, hi_ = torch.minimum(la, lb), torch.maximum(la, lb)
    key = lo_ * (b * G * G) + hi_
    kc = v & known & (lk < 0.5) & ~conn
    u = torch.unique(key[kc])  # sorted region pairs a known cut separates
    sep = (u.numel() > 0) & (u[torch.searchsorted(u, key).clamp(max=max(u.numel() - 1, 0))] == key) & v & ~conn if u.numel() else torch.zeros_like(conn)
    merged = torch.where(conn, size[la], size[la] + size[lb]).clamp(min=1).log2() / 12 * v
    pix = [psize.clamp(min=1).log2() / 12, *ext, (nreg.clamp(min=1).log2() / 12)[:, None, None].expand(b, G, G)]
    out = torch.cat([conn.float(), sep.float(), merged, torch.stack(pix, -1) * ins[..., None], rid * ins[..., None]], -1)
    return out.permute(0, 3, 1, 2)


class FeatStem(nn.Conv2d):
    """LinkNet's stem conv with NF more input channels, fed from .feat (set by RegLinkNet.forward before the trunk)"""

    def forward(self, x):
        return super().forward(torch.cat([x, self.feat.to(x.dtype)], 1))


def make_net():
    from links_mdm3 import LinkNet, valid
    from mdm import OUTT

    class RegLinkNet(LinkNet):
        def __init__(s):
            super().__init__()
            old = s.stem
            s.stem = FeatStem(old.in_channels + NF, old.out_channels, 3, padding=1)

        def forward(s, lk, kn, ins, pl, at, soft=None, cnt=None):
            s.stem.feat = regfeat(lk, kn, ins, valid(torch.where(ins, 0, OUTT)))
            return super().forward(lk, kn, ins, pl, at, soft, cnt)
    return RegLinkNet()


def pad_stem(sd, prefix=""):
    """an old LinkNet state dict -> one for RegLinkNet: the new stem channels start at zero, so the fork starts identical"""
    w = sd[prefix + "stem.weight"]
    sd[prefix + "stem.weight"] = torch.cat([w, w.new_zeros(w.shape[0], NF, *w.shape[2:])], 1)
    return sd


def _check():
    """labels against scipy on random sparse maps, and the feature shapes"""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g = torch.Generator().manual_seed(0)
    b, G = 4, 64
    j = torch.rand(b, G, G, 4, generator=g) < 0.45
    ins = torch.ones(b, G, G, dtype=torch.bool)
    v = torch.ones(b, G, G, 4, dtype=torch.bool)
    v[:, :, -1, 0] = v[:, -1, :, 1] = v[:, -1, :, 2] = v[:, :, -1, 2] = v[:, -1, :, 3] = v[:, :, 0, 3] = False
    j &= v
    lab = labels(j, ins).numpy()
    idx = np.arange(G * G).reshape(G, G)
    for w in range(b):
        a_, b_ = [], []
        for ch, (dy, dx) in enumerate(OFF):
            ys, xs = np.nonzero(j[w, ..., ch].numpy())
            a_.append(idx[ys, xs]); b_.append(idx[ys + dy, xs + dx])
        a_, b_ = np.concatenate(a_), np.concatenate(b_)
        _, comp = connected_components(coo_matrix((np.ones(len(a_)), (a_, b_)), shape=(G * G,) * 2), directed=False)
        f = lab[w].ravel()
        assert (comp[:, None] == comp[None, :]).sum() == (f[:, None] == f[None, :]).sum(), "partition differs"
        assert len(np.unique(comp)) == len(np.unique(f))
    kn = (torch.rand(b, G, G, 4, generator=g) < 0.5).float()
    out = regfeat(j.float(), kn, ins, v)
    assert out.shape == (b, NF, G, G) and torch.isfinite(out).all()
    # on a real-like map (links = same colour, colours in blobs) a connected link is always a join and a separated one
    # always a cut, whatever is hidden: the features never lie about real data
    col = torch.nn.functional.interpolate(torch.randint(0, 3, (b, 1, 8, 8), generator=g).float(), size=G)[:, 0]
    col = (col + (torch.rand(b, G, G, generator=g) < 0.05)) % 3
    lk = torch.zeros(b, G, G, 4, dtype=torch.bool)
    for ch, (dy, dx) in enumerate(OFF):
        sa, sb = _sl(dy, dx)
        lk[..., ch][sa] = col[sa] == col[sb]
    lk &= v
    out = regfeat(lk.float(), kn, ins, v)
    conn, sep, hid = out[:, :4].permute(0, 2, 3, 1) > 0, out[:, 4:8].permute(0, 2, 3, 1) > 0, v & (kn < 0.5)
    assert lk[conn & hid].all() and not lk[sep & hid].any() and (sep & hid).sum() > 100 and (conn & hid).sum() > 100
    print("links_reg ok", out.shape, int((conn & hid).sum()), "connected", int((sep & hid).sum()), "separated hidden links")


if __name__ == "__main__":
    _check()
