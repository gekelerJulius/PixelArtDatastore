# Stage A's draw with the link logic enforced exactly (docs: A's samples contradict themselves, 17-23% of cuts, 0% in real maps). Real link maps come
# from colourings, so joins are transitive and a cut never sits inside a joined region. links_mdm3.draw samples each link from its own marginal
# and the net cannot see a long join path around a cut. Here every committed link goes through a union-find with the cut pairs kept between
# components: a join between components that a committed cut separates is forced to a cut, a cut inside one component is forced to a join.
# The links of a step are resolved one after another in their random order, so they cannot contradict each other either.
import torch
from links_mdm3 import valid, ncol, CNT, SELF, OFF, STEPS


def find(par, i):
    while par[i] != i:
        par[i] = par[par[i]]
        i = par[i]
    return i


def resolve(par, adj, p, q, val):
    """commit link (p, q) with the sampled val (1 join / 0 cut) -> the value the logic allows"""
    rp, rq = find(par, p), find(par, q)
    if rp == rq:
        return 1  # a cut inside one region is a contradiction: they are joined
    if val == 0:
        adj.setdefault(rp, set()).add(rq); adj.setdefault(rq, set()).add(rp)
        return 0
    if rq in adj.get(rp, ()):
        return 0  # a committed cut separates the two regions
    if len(adj.get(rp, ())) < len(adj.get(rq, ())):
        rp, rq = rq, rp
    par[rq] = rp
    for x in adj.pop(rq, ()):  # the absorbed region's cuts now belong to the survivor
        adj[x].discard(rq); adj[x].add(rp); adj.setdefault(rp, set()).add(x)
    return 1


@torch.no_grad()
def draw(net, ins_m, pl, steps=STEPS, temp=1.0, seed=0, bias=0.0, stats=None):
    """links_mdm3.draw, with each step's committed links resolved by `resolve`; stats (a list) gets [links, forced to cut, forced to join]"""
    dev = ins_m.device
    g = torch.Generator(dev).manual_seed(seed)
    v = valid(ins_m)
    G = ins_m.shape[1]
    lk, kn = torch.zeros(v.shape, device=dev), torch.zeros(v.shape, device=dev)
    soft = None
    cnt = ncol(ins_m) if CNT else None
    rank = torch.rand(v.shape, generator=g, device=dev).masked_fill(~v, 2).flatten(1).argsort(1).argsort(1).view(v.shape)
    n = v.flatten(1).sum(1)[:, None, None, None]
    par, adj = [list(range(G * G)) for _ in range(len(ins_m))], [{} for _ in range(len(ins_m))]
    tot = [0, 0, 0]
    for st in range(steps):
        sel = v & (rank >= n * st // steps) & (rank < n * (st + 1) // steps)
        at = (v & (kn == 0)).any(-1).nonzero() if SELF else sel.any(-1).nonzero()
        if not len(at):
            continue
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            lo = net(lk, kn, ins_m != OUTT_, pl, at, soft, cnt).float()
        if SELF:
            soft = torch.zeros_like(lk)
            soft[at[:, 0], at[:, 1], at[:, 2]] = lo.sigmoid() * (1 - kn[at[:, 0], at[:, 1], at[:, 2]])
        s = sel[at[:, 0], at[:, 1], at[:, 2]]
        b = (torch.rand(lo.shape, generator=g, device=dev) < ((lo + bias) / temp).sigmoid()).float()
        cur = lk[at[:, 0], at[:, 1], at[:, 2]]
        lk[at[:, 0], at[:, 1], at[:, 2]] = torch.where(s, b, cur)
        idx = sel.nonzero()[rank[sel].argsort()]  # this step's links in their random order
        w, y, x, k = idx.T.tolist()
        val = lk[sel][rank[sel].argsort()].tolist()
        out = []
        for i in range(len(w)):
            dy, dx = OFF[k[i]]
            r = resolve(par[w[i]], adj[w[i]], y[i] * G + x[i], (y[i] + dy) * G + x[i] + dx, int(val[i]))
            tot[0] += 1; tot[1] += int(val[i] == 1 and r == 0); tot[2] += int(val[i] == 0 and r == 1)
            out.append(r)
        lk[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]] = torch.tensor(out, dtype=lk.dtype, device=dev)
        kn = kn + sel.float()
    if stats is not None:
        stats.append(tot)
    return lk


from mdm import OUTT as OUTT_  # noqa: E402


if __name__ == "__main__":  # self-check: random proposals through resolve never leave a cut inside a region
    import random
    random.seed(0)
    for _ in range(200):
        n = 40; par, adj = list(range(n)), {}
        edges = []
        for _ in range(120):
            p, q = random.sample(range(n), 2)
            edges.append((p, q, resolve(par, adj, p, q, random.random() < 0.5)))
        root = [find(par, i) for i in range(n)]
        assert all(root[p] != root[q] for p, q, r in edges if r == 0), "a committed cut ended inside a region"
        assert all(root[p] == root[q] for p, q, r in edges if r == 1), "a committed join is not one region"
    print("resolve ok")
