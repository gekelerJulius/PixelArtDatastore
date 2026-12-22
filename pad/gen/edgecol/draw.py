"""Edge-then-colour's draws: A commits links on a schedule while carrying its soft map, region B colours the regions, and a
donor palette paints the tokens. One `ADraw` holds every variant the old wrappers patched in (link_ladder's KEEP and
SCHED, soft_warm_read's warm / settle / SOFTX map modes, step_cal's per-band calibration), so a variant is a field."""
import dataclasses

import numpy as np
import torch

from pad.gen.edgecol import nets as N


@dataclasses.dataclass(frozen=True)
class ADraw:
    steps: int = 512
    sched: str = "sq"         # see schedule(); warm:W:base and settle:k:base keep base's commits over fewer steps
    temp: float = 1.0
    bias: float = 0.0
    keep: float = 0.0         # this share of the steps' commits preset to the real links (the redraw ladder)
    keep_pass: bool = False   # with keep, A still runs those first passes and their commits take the real values, so
                              # its carried map forms on them (keep alone skips the passes: ladder2, part 26)
    map: tuple = ()           # what A is fed of its carried map: off, stale, reset:P, ema:a, sharp:t, noise:t (in this
                              # order); noise:t feeds sigmoid((logit + n) / t), n one logistic draw a link kept all draw,
                              # so the map leans to one option a link instead of averaging them (todo/207)
    cal: str = ""             # an npz of per-band (edges, temp, bias): sampling reads sigmoid(lo / T + b)
    cal_map: bool = False     # the carried map is made from the calibrated logits too
    revise: float = 0.0       # each step, a committed link whose own value A now gives below this is flipped (A trained
                              # with a_loss's flip); A then reads every pixel a step, not only those with hidden links
    revise_cut: float = -1.0  # the threshold for committed links that are on (a cut), -1 = revise's; revise is then
                              # the join threshold: revision mostly joins, and A over-joins already
    belief: float = 0.0       # > 0: revision reads an EMA (this weight on the past) of A's probability a link, kept on
                              # after it is committed, not one step's: a flip follows lasting doubt (todo/207)
    area: float = 0.0         # > 0: once, at this share of the steps, each 5x5 patch where A doubts at least area_k
    area_doubt: float = 0.5   # committed links (own value's probability below area_doubt) is hidden and redrawn
    area_k: int = 4           # jointly over area_steps steps: revise a layout, not a link (todo/207 arm 3)
    area_steps: int = 32
    guide_sig: float = 1.0    # an arch.guide A: its guide's blur sigma, shift and Oklab noise (nets.guide_in), read off
    guide_shift: float = 0.5  # the bench's real window: T3's oracle, the upper bound of a generated guide
    guide_noise: float = 0.03
    z: str = "prior"          # an arch.zdim A's seed: prior N(0, I) from its own stream, post the encoder's mean on the
                              # real window (the ceiling: a seed that knows the layout), zero the prior's mean.
                              # An arch.cq A's coarse code: post the real window's, zero none, shuf another window's,
                              # file the prior's draws in `codes`
    cqk: int = -1             # an arch.cq A: the code's channels kept (-1 all)
    codes: str = ""           # z file: {draw seed: (b, cells, cells, cq) levels} (probes/palette/code_prior.py draw)
    branch: tuple = ()        # (step, seed, reset): from that step the commits draw from a new seed, and reset drops
                              # the carried map once; same order, so branches differ only in values (map_anatomy)
    order: str = "random"     # which links a step commits (the schedule still says how many; order1, owner 2026-12-09):
                              # random; raster (top-left to bottom-right); center (out from the middle, a flood fill);
                              # lattice (every 32nd lattice point, then 16th, ... 1st: far apart first); conf:t (the
                              # hidden links A is surest of now, |logit| + t * Gumbel noise: the Sudoku order)
    fcol: str = "b"           # an arch.fcol A's provisional colours: b, B colours the fragments of A's draw so far every
                              # fcol_every steps (B and allow given to draw_a); real, the real window's colours on them
                              # (the oracle); off, none (todo/217)
    fcol_every: int = 32
    fcol_smin: int = 4        # fragments under this many pixels are shown no colour, as in training (a_loss fcol)
    fcol_temp: float = 0.3    # B's draw of the provisional colours: its temperature and steps
    fcol_steps: int = 8
    pcfg: float = 1.0         # plan guidance: logits = dropped + pcfg * (plan - dropped), A trained with plan_drop (the
    pcfg_end: float = 1.0     # whole plan pk + 1); for the first pcfg_end share of the steps only (idea-survey I10)


@dataclasses.dataclass(frozen=True)
class BDraw:
    steps: int = 16
    temp: float = 1.0
    border: bool = False      # regions in size order (largest first) instead of random
    merge: bool = False       # a known touching region's colour is offered too: a B trained with train.cut
    minp: float = 0.0         # drop colours under minp * the top one's probability: cuts the tail without cooling
    share: float = 0.0        # logit += share * log(the colour's unspent share): a cold draw keeps the palette's shares
    revise: float = 0.0       # a second pass re-reads each region with the rest known; below this p it is redrawn


def _base(n, T, name):
    """draw_order_probe.schedule: cumulative commits after each of T steps, at least one a step"""
    u = np.arange(1, T + 1) / T
    if name == "ramp":  # doubling every 8 steps, capped at an even share of what is left
        c, out = 0, []
        for t in range(T):
            c += min(2 ** (t // 8), -(-(n - c) // (T - t)))
            out.append(c)
        return np.array(out)
    if name.startswith("pow:"):
        f = u ** float(name[4:])
    elif name.startswith("knee:"):  # share p committed by step fraction q, linear in between
        p, q = map(float, name.split(":")[1:])
        f = np.where(u <= q, p * u / q, p + (1 - p) * (u - q) / (1 - q))
    else:
        f = {"linear": u, "cos": 1 - np.cos(np.pi * u / 2), "sq": u ** 2, "sig": 3 * u ** 2 - 2 * u ** 3,
             "front": 1 - (1 - u) ** 2}[name]
    return np.minimum(np.maximum(np.round(n * f).astype(int), np.arange(1, T + 1)), n)


def schedule(n, T, name):
    """-> (T,) cumulative commits; warm:W:base starts with W passes that commit nothing (the map forms on the empty mask),
    settle:k:base follows each commit step with k such passes"""
    if name.startswith("warm:"):
        _, w, base = name.split(":", 2)
        return np.r_[np.zeros(int(w), int), _base(n, T - int(w), base)]
    if name.startswith("settle:"):
        _, k, base = name.split(":", 2)
        return np.repeat(_base(n, T // (int(k) + 1), base), int(k) + 1)
    return _base(n, T, name)


def _cum(n, steps, sched, dev):
    """(b, steps + 1) cumulative commits from 0. linear is the integer split the first draws used, not _base's rounding"""
    if sched == "linear":
        return n.view(-1, 1) * torch.arange(steps + 1, device=dev) // steps
    return torch.tensor(np.array([[0, *schedule(int(k), steps, sched)] for k in n.flatten().tolist()]), device=dev)


class _Feed:
    """the map transforms of soft_warm_read.wrap, with its pass counter and ema memory"""

    def __init__(s, modes, g=None):
        s.modes, s.t, s.ema, s.g, s.noise = modes, 0, None, g, None

    def __call__(s, soft, kn):
        if soft is not None:
            for x in s.modes:
                if x == "stale" or x.startswith("ema:"):
                    soft = soft * (1 - kn)
                if x.startswith("ema:"):
                    a = float(x[4:])
                    soft = soft if s.ema is None else (a * s.ema + (1 - a) * soft) * (1 - kn)
                    s.ema = soft
                if x.startswith("sharp:"):
                    soft = (soft.clamp(1e-4, 1 - 1e-4).logit() / float(x[6:])).sigmoid() * (soft > 0)
                if x.startswith("noise:"):
                    if s.noise is None:
                        u = torch.rand(soft.shape, generator=s.g, device=soft.device).clamp(1e-6, 1 - 1e-6)
                        s.noise = u.logit()
                    soft = ((soft.clamp(1e-4, 1 - 1e-4).logit() + s.noise) / float(x[6:])).sigmoid() * (soft > 0)
                if x.startswith("jit:"):  # jit:s[:c] fresh noise each pass, as a diffusion sampler re-noises (owner,
                    sd, c = (x[4:] + ":1").split(":")[:2]  # 2026-12-06): std sd in logits, one draw per c x c px
                    c, (b, H) = int(c), (soft.shape[0], soft.shape[1] // int(c))
                    n = torch.randn(b, H, H, soft.shape[3] if c == 1 else 1, generator=s.g, device=soft.device)
                    n = n.repeat_interleave(c, 1).repeat_interleave(c, 2)  # c 1: per link, 64: one for the window
                    soft = (soft.clamp(1e-4, 1 - 1e-4).logit() + float(sd) * n).sigmoid() * (soft > 0)
            if any(x.startswith("reset:") and s.t % int(x[6:]) == 0 for x in s.modes):
                soft = None
        s.t += 1
        return None if "off" in s.modes else soft


@torch.no_grad()
def draw_a(net, ins_m, pl, d, seed=0, pf=None, pv=None, rec=None, known=None, init=None, bnet=None, allow=None):
    """ins_m (b, G, G) the real tokens (their inside, count and, with keep, links), pl (b, 16, 16), pf the scene prior's
    cell states (nets.LinkNet), pv (b, 64, 3) the palette's Oklab (arch.pal) -> (b, G, G, nl) links.
    A random order per window; each step commits the schedule's next links, every hidden link is re-guessed (SELF).
    rec {"steps": set, "out": []}: at those steps the state A read is appended (grpo.py re-runs A on it), None off.
    known (b, G, G, nl) bool: links preset to the real ones and never revised; the schedule runs over the rest only
    (the hole test, probes/palette/hole_ladder.py). None: every link is drawn. init (b, G, G, nl): the known links'
    values in place of the real ones (a redraw of holes in A's own draw, probes/palette/critic_revise.py).
    bnet, allow: B and its allow list, for an arch.fcol A's provisional colours (ADraw.fcol b)"""
    # regfeat's random region ids come from the global RNG: seeded here, or a read's first seed and every in-training
    # eval drew unrepeatable links (seed 0 read DINO 4.74-5.75 on one model); forked, so a trainer's stream is untouched
    if hasattr(net, "draw"):  # arlink.ARLink: raster order, its own KV-cached sampler; of ADraw it reads temp
        return net.draw(ins_m, pl, d.temp, seed)
    cuda = ins_m.device.type == "cuda"
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if cuda else []):
        torch.manual_seed(seed)
        return _draw_a(net, ins_m, pl, d, seed, pf, pv, rec, known, init, bnet, allow)


def _fcol(d, lk, kn, ins_m, pv, pl, bnet, allow, seed):
    """an arch.fcol A's input at this point of its draw: the fragments of its committed joins, coloured"""
    ins = ins_m != N.OUTT
    lab, shown = N.frags(lk, kn, ins, d.fcol_smin)
    if not shown.any():  # the draw's start: only fragments too small to show
        cm = ins_m
    elif d.fcol == "real":
        cm = ins_m
    else:  # B on the fragments: every hidden link a cut, as B's training on over-cut links (train.cut) saw them
        bd = BDraw(steps=d.fcol_steps, temp=d.fcol_temp, merge=True)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if ins.device.type == "cuda" else []):
            cm = draw_b(bnet, pv, ins, allow, pl, lk * kn, bd, seed)
    return N.frag_in(torch.where(shown, cm, N.OUTT), pv)


def _draw_a(net, ins_m, pl, d, seed, pf, pv=None, rec=None, known=None, init=None, bnet=None, allow=None):
    a, dev = net.arch, ins_m.device
    g = torch.Generator(dev).manual_seed(seed)
    v, real = N.valid(ins_m, a.nl), N.alinks(ins_m, a.nl)
    assert init is None or (known is not None and not d.keep), "init gives the known links' values"
    real = real if init is None else init.float() * v
    cnt = N.ncol(ins_m) if a.cnt else None
    assert not a.pal or pv is not None, "arch.pal: draw_a needs the palette (pv)"
    pal = N.pal_in(pv, ins_m) if a.pal else None
    assert not a.fcol or d.fcol == "off" or (pv is not None and (d.fcol == "real" or bnet is not None)), \
        "arch.fcol: draw_a needs pv, and B and allow for fcol b"
    fc = None
    assert not a.guide or pv is not None, "arch.guide: draw_a needs the palette (pv)"
    gd = N.guide_in(ins_m, pv, (d.guide_sig, d.guide_sig), d.guide_shift, d.guide_noise,
                    torch.Generator(dev).manual_seed(seed + 1)) if a.guide else None  # its own stream: g's is unmoved
    zv = None
    if a.zdim:
        zv = {"prior": lambda: torch.randn(len(ins_m), a.zdim, device=dev, generator=torch.Generator(dev).manual_seed(seed + 2)),
              "post": lambda: net.encode(ins_m)[0], "zero": lambda: torch.zeros(len(ins_m), a.zdim, device=dev)}[d.z]()
    if a.cq:  # no prior over the codes yet: the oracle (post), none, or a mismatched window's (todo/215)
        assert d.z in ("post", "zero", "shuf", "file"), "an arch.cq A draws with a.z post, zero, shuf or file"
        keep = torch.full((len(ins_m),), a.cq if d.cqk < 0 else d.cqk, device=dev) * (d.z != "zero")
        if d.z == "file":  # code() on given levels: the same scale and nesting
            h = (a.cql - 1) / 2
            q = (torch.load(d.codes)[seed].to(dev).float() - h) / h
            mk = (torch.arange(a.cq, device=dev) < keep[:, None]).float()[:, None, None, :]
            zv = torch.cat([q * mk, mk.expand_as(q)], -1)
        else:
            zv = net.code(ins_m.roll(1, 0) if d.z == "shuf" else ins_m, keep)
    det = N.detail(ins_m) if a.det else None  # the real window's, as the count: at deploy the scene prior's to give
    assert known is None or not (d.area or hasattr(net, 'draw')), 'known: the masked draw without area revision'
    hid = v if known is None else v & ~known
    conf = d.order.startswith("conf")
    assert not (conf and (d.area or d.keep or d.branch)), "conf order: the plain draw"
    pri = torch.rand(v.shape, generator=g, device=dev)  # in [0, 1): the random order, and the tie-break of the others
    G = v.shape[1]
    yy, xx = torch.meshgrid(torch.arange(G, device=dev), torch.arange(G, device=dev), indexing="ij")
    if d.order == "raster":
        pri = (yy * G + xx)[None, ..., None] + pri
    elif d.order == "center":
        pri = ((yy - (G - 1) / 2) ** 2 + (xx - (G - 1) / 2) ** 2).sqrt()[None, ..., None] + pri
    elif d.order == "lattice":  # level: the largest power of two (up to 32) dividing both y and x, coarse first
        lvl = sum(((yy % s == 0) & (xx % s == 0)).long() for s in (2, 4, 8, 16, 32))
        pri = (5 - lvl)[None, ..., None] + pri
    else:
        assert d.order == "random" or conf, d.order
    rank = pri.masked_fill(~hid, 1e9).flatten(1).argsort(1).argsort(1).view(v.shape)
    cum = _cum(hid.flatten(1).sum(1), d.steps, d.sched, dev)
    if d.cal:
        z = np.load(d.cal)
        edges, TT, BB = z["edges"], torch.tensor(z["temp"]).to(dev), torch.tensor(z["bias"]).to(dev)
    feed, soft, mem = _Feed(d.map, g), None, None
    st0 = round(d.keep * d.steps)
    kn = (v & (rank < cum[:, 0 if d.keep_pass else st0, None, None, None]))
    kn = (kn if known is None else kn | (v & known)).float()
    lk = real * kn
    pm, redo = torch.zeros_like(lk), None  # A's latest probability a link; the step each hidden patch link recommits
    for st in range(0 if d.keep_pass else st0, d.steps):
        if d.branch and st == d.branch[0]:
            g = torch.Generator(dev).manual_seed(d.branch[1])
            soft = None if d.branch[2] else soft
        if d.area and st == round(d.area * d.steps):
            doubt = ((kn > 0) & torch.where(lk > 0, pm < d.area_doubt, 1 - pm < d.area_doubt)).float().sum(-1)
            hot = torch.nn.functional.avg_pool2d(doubt[:, None], 5, 1, 2) * 25 >= d.area_k - 0.5
            hid = (kn > 0) & (torch.nn.functional.max_pool2d(hot.float(), 5, 1, 2)[:, 0, ..., None] > 0)
            redo = torch.where(hid, st + torch.randint(0, d.area_steps, hid.shape, generator=g, device=dev), -1)
            kn, lk = kn * ~hid, lk * ~hid
        sel = v & (rank >= cum[:, st, None, None, None]) & (rank < cum[:, st + 1, None, None, None])
        if redo is not None:
            sel = sel | (redo == st)
        rev = d.revise > 0 or d.revise_cut > 0
        at = v.any(-1).nonzero() if rev or conf else (v & (kn == 0)).any(-1).nonzero() if a.self_cond else sel.any(-1).nonzero()
        if not len(at):
            continue
        w, y, x = at.unbind(1)
        fs = feed(soft, kn)
        if rec is not None and st in rec["steps"]:  # the RNG state too: regfeat's random region ids are part of the input
            rec["out"].append({"st": st, "lk": lk.bool(), "kn": kn.bool(), "soft": None if fs is None else fs.clone(),
                               "sel": sel.clone(), "rng": torch.cuda.get_rng_state() if dev.type == "cuda" else torch.get_rng_state()})
        if a.fcol and d.fcol != "off" and st % d.fcol_every == 0:
            fc = _fcol(d, lk, kn, ins_m, pv, pl, bnet, allow, seed + st)
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            lo = net(lk, kn, ins_m != N.OUTT, pl, at, fs, cnt, det, pf, pal=pal, guide=gd, z=zv, fcol=fc).float()
            if d.pcfg != 1.0 and st < d.pcfg_end * d.steps:
                lu = net(lk, kn, ins_m != N.OUTT, torch.full_like(pl, a.pk + 1), at, fs, cnt, det, None, pal=pal,
                         guide=gd, z=zv, fcol=fc).float()
                lo = lu + d.pcfg * (lo - lu)
        lc = lo
        if d.cal:
            k = int(np.searchsorted(edges, st, "right")) - 1
            lc = lo / TT[k] + BB[k]
        if a.self_cond:
            soft = torch.zeros_like(lk)
            soft[w, y, x] = (lc if d.cal_map else lo).sigmoid() * (1 - kn[w, y, x])
        b = (torch.rand(lc.shape, generator=g, device=dev) < ((lc + d.bias) / d.temp).sigmoid()).float()
        if st < st0:
            b = real[w, y, x]
        pm[w, y, x] = lc.sigmoid()
        if conf:  # this step's share goes to the open links A is surest of, read before this step's revision
            t = float(d.order[5:] or 0)
            u = torch.rand(lc.shape, generator=g, device=dev).clamp(1e-9, 1 - 1e-9)
            sc = torch.full(v.shape, -1e9, device=dev)
            sc[w, y, x] = lc.abs() - t * (-u.log()).log()
            sc = sc.masked_fill(~v | (kn > 0), -1e9).flatten(1)
            k = cum[:, st + 1] - cum[:, st]
            sel = (sc.argsort(1, descending=True).argsort(1) < k[:, None]).view(v.shape) & v & (kn == 0)
        if rev:  # committed links A now disagrees with: their own value's probability below `revise`
            own, p = lk[w, y, x], lc.sigmoid()
            if d.belief > 0:
                mem = torch.zeros_like(lk) if mem is None else mem
                p = mem[w, y, x] = torch.where(mem[w, y, x] > 0, d.belief * mem[w, y, x] + (1 - d.belief) * p, p)
            cut = d.revise if d.revise_cut < 0 else d.revise_cut
            bad = (kn[w, y, x] > 0) & torch.where(own > 0, p < cut, 1 - p < d.revise)
            if known is not None:  # the preset context stays real
                bad = bad & ~known[w, y, x]
            lk[w, y, x] = torch.where(bad, 1 - own, own)
        lk[w, y, x] = torch.where(sel[w, y, x], b, lk[w, y, x])
        if rec is not None and st in rec["steps"]:
            rec["out"][-1]["val"] = lk.bool()  # the commits' values are val[sel]; revision is a threshold, not sampled
            rec["out"][-1]["sel"] = sel.clone()  # conf chooses its commits after the forward
            rec["out"][-1]["pm"] = pm.clone()  # A's probability a link joins, as read at this step
        kn = kn + sel.float()
    return lk


@torch.no_grad()
def draw_b(net, pv, ins, allow, pl, lk, d, seed=0):
    """region B: a share of each window's regions committed a step, one colour each -> (b, G, G) tokens"""
    dev, b = ins.device, len(ins)
    g = torch.Generator(dev).manual_seed(seed)
    R = N.regions(lk.float(), ins, g)
    n = b * N.GG
    score = torch.rand(n, device=dev, generator=g) - (R["size"] if d.border else 0)
    rank = score.masked_fill(~R["isreg"], float("inf")).view(b, N.GG).argsort(1).argsort(1).flatten()
    nreg = R["isreg"].view(b, N.GG).sum(1).repeat_interleave(N.GG)
    m, known = torch.where(ins, 0, N.OUTT), torch.zeros_like(ins)
    col = torch.full((n,), -1, dtype=torch.long, device=dev)
    sh = (allow[..., 0] if allow.dim() == 3 else allow).float()
    nin = ins.flatten(1).sum(1).clamp(min=1).float()[:, None]
    for st in range(d.steps * (2 if d.revise else 1)):
        rev, s = st >= d.steps, st % d.steps
        q = (R["isreg"] & (rank >= nreg * s // d.steps) & (rank < nreg * (s + 1) // d.steps)).nonzero()[:, 0]
        if not len(q):
            continue
        if rev:  # hide this slice again, so B reads it with every other region known
            old = col[q].clone()
            col[q] = -1
            got = (col[R["gl"]] >= 0) & ins
            m, known = torch.where(got, col[R["gl"]].clamp(min=0), m), got
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            lo = net(m, pv, known, allow, pl, R, q, merge=d.merge).float() / d.temp
        if d.share:
            done = N.shares(torch.where(known, m, N.OUTT)) * known.flatten(1).sum(1, keepdim=True) / nin
            left = ((sh - done) / sh.clamp(min=1e-6)).clamp(1e-3, 1)
            lo = lo + d.share * left.log()[q // N.GG]
        p = lo.softmax(-1)
        if d.minp:
            p = p * (p >= d.minp * p.max(-1, keepdim=True).values)
        new = torch.multinomial(p, 1, generator=g)[:, 0]
        if rev:  # keep a colour B still gives at least d.revise, at the temperature drawn
            new = torch.where(p.gather(1, old[:, None])[:, 0] >= d.revise, old, new)
        col[q] = new
        got = (col[R["gl"]] >= 0) & ins
        m, known = torch.where(got, col[R["gl"]].clamp(min=0), m), got
    return m
