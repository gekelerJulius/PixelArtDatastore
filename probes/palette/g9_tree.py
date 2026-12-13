# G9 (owner, 2026-11-11): two tokens a block, and compute only where the detail is. pyr_loss.py: 21% of pixels sit
# on 1 px lines and carry 69% of G6's last-hop nats, and the block mode shows half of them; a block's two commonest
# tokens name 90%. So a block is (commonest, second) and the second may be U, "uniform": a uniform block is never
# opened again (a quadtree; 59% of 2 px blocks, 2.7x fewer pixels drawn in the last hop). One net draws every hop
# 8 -> 4 -> 2 -> 1 px: dilated convs read the dense parent map, and a causal transformer runs over the mixed
# blocks alone, each emitting its four children's (a, b) one symbol after another, so the joint is exact.
#   g9_tree.py train | bench [temp ...] | check        START=8|4|2 picks the real map the bench begins from
import json, math, os, pickle, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g2_index as G
import tok as T
OUT = os.environ.get("G9_OUT", "scratchpad/g9")
TRAIN_S, SAVE_S = float(os.environ.get("TRAIN_S", "5400")), 1800
D, DEPTH, CROP, U = int(os.environ.get("D", "384")), int(os.environ.get("DEPTH", "8")), 128, T.NT
# child cell size -> (batch, most mixed parents a row keeps): a step costs about the same at every level. The cap
# cuts the tail of a busy crop's last hop (p90 is 2,718 of 4,096), which a causal model allows.
HOPS = {k: (max(1, int(v[0] * float(os.environ.get("BS", "1")))), v[1]) for k, v in {4: (64, 256), 2: (48, 1024), 1: (12, 3072)}.items()}
ORDER = [1, 2, 1, 4]  # the last hop holds most of the nats
os.makedirs(OUT, exist_ok=True)


def two(x, s):
    """(b, h, w) pixel tokens -> (b, h/s, w/s, 2): each block's commonest token and its second, U when it has one
    token only. Ties go to the lower token, so the training target and the bench's start agree."""
    import torch
    if s == 1:
        return torch.stack([x, torch.full_like(x, U)], -1)
    b, h, w = x.shape
    blk = x.reshape(b, h // s, s, w // s, s).permute(0, 1, 3, 2, 4).reshape(b, h // s, w // s, s * s)
    cnt = torch.zeros(b, h // s, w // s, T.NT, dtype=torch.long, device=x.device).scatter_add_(-1, blk, torch.ones_like(blk))
    top = (cnt * T.NT + T.NT - 1 - torch.arange(T.NT, device=x.device)).topk(2, -1).indices
    return torch.stack([top[..., 0], torch.where(cnt.gather(-1, top[..., 1:])[..., 0] > 0, top[..., 1], U)], -1)


def mixed(par, cap=None):
    """(b, n, n, 2) -> idx (b, m) the mixed blocks in raster order, valid (b, m): rows are padded at the end."""
    import torch
    mx = par[..., 1].flatten(1) != U
    m = min(int(mx.sum(1).max()), cap or 1 << 30)
    idx = (~mx).float().argsort(dim=1, stable=True)[:, :m]
    return idx, torch.arange(m, device=par.device) < mx.sum(1, keepdim=True)


def kids_of(child):
    """(b, 2n, 2n, 2) -> (b, n*n, 8): a parent's four children in raster order, (a, b) each."""
    b, n = len(child), child.shape[1] // 2
    return child.reshape(b, n, 2, n, 2, 2).permute(0, 1, 3, 2, 4, 5).reshape(b, n * n, 8)


def expand(par, idx, valid, kids):
    """The child map: a uniform parent's children are (A, U), a mixed one's are the drawn `kids` (b, m, 8)."""
    import torch
    b, n = par.shape[:2]
    ch = torch.stack([par[..., 0], torch.full_like(par[..., 0], U)], -1).reshape(b, n * n, 1, 2).repeat(1, 1, 4, 1)
    bi = torch.arange(b, device=par.device)[:, None].expand_as(idx)
    ch[bi[valid], idx[valid]] = kids[valid].reshape(-1, 4, 2)
    return ch.reshape(b, n, n, 2, 2, 2).permute(0, 1, 3, 2, 4, 5).reshape(b, 2 * n, 2 * n, 2)


def net(d=None, depth=None):
    import torch
    from torch import nn
    d, depth = d or D, depth or DEPTH

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1, self.n2, self.qkv, self.proj = nn.LayerNorm(d), nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

        def forward(self, x, cache=None):
            """cache: this layer's [keys, values] of the prefix, grown in place; x is then the new position only."""
            b, n, _ = x.shape
            q, k, v = self.qkv(self.n1(x)).reshape(b, n, 3, 6, d // 6).permute(2, 0, 3, 1, 4)
            if cache is not None:
                if cache:
                    k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
                cache[:] = [k, v]
            a = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
            x = x + self.proj(a.transpose(1, 2).reshape(b, n, d))
            return x + self.mlp(self.n2(x))

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.pa, self.pb = nn.Embedding(T.NT, d), nn.Embedding(T.NT + 1, d)
            self.lay = nn.Sequential(*[s for dl in (1, 2, 4, 8) for s in (nn.Conv2d(d, d, 3, padding=dl, dilation=dl), nn.GELU())])
            self.txt, self.pres, self.lvl = nn.Linear(1152, d), nn.Linear(T.NT, d), nn.Embedding(4, d)
            self.row, self.col, self.prow, self.pcol = (nn.Embedding(CROP // 2, d) for _ in range(4))
            self.kid, self.hk = nn.Embedding(8 * (T.NT + 1), d), nn.Embedding(8 * (T.NT + 1), d)  # one row a (slot, symbol)
            self.register_buffer("off", torch.arange(8) * (T.NT + 1))
            self.start, self.slot = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(8, d))
            self.blocks, self.out = nn.ModuleList(Block() for _ in range(depth)), nn.LayerNorm(d)
            self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, T.NT + 1))

        def query(self, par, idx, txt, pal, s):
            """What each mixed block knows before anything at this level is drawn: the dense parent map through the
            convs, the caption, the palette's tokens, the level, its place. (b, m, d)."""
            n = par.shape[1]
            c = (self.pa(par[..., 0]) + self.pb(par[..., 1])).permute(0, 3, 1, 2)
            c = c + self.lay(c) + (self.txt(txt.float()) + self.pres(pal.float()) + self.lvl.weight[s.bit_length() - 1])[:, :, None, None]
            return c.flatten(2).transpose(1, 2).gather(1, idx[..., None].expand(-1, -1, d)) + self.row(idx // n) + self.col(idx % n)

        def told(self, idx, kids, n):
            """A drawn block as the next position's input: its symbols and where it was."""
            return self.kid(kids + self.off).sum(2) + self.prow(idx // n) + self.pcol(idx % n)

        def allow(self, pal, kids):
            """(b, m, 8, NT + 1): an `a` is a palette token; a `b` is one too, or U, and never its own `a`."""
            b, m = kids.shape[:2]
            al = torch.cat([pal[:, None, None].expand(b, m, 8, T.NT),
                            (torch.arange(8, device=pal.device) % 2 == 1)[None, None, :, None].expand(b, m, 8, 1)], -1).clone()
            al[:, :, 1::2] = al[:, :, 1::2].scatter(-1, kids[:, :, 0::2, None], False)
            return al

        def forward(self, par, idx, kids, txt, pal, s):
            """Teacher-forced: kids (b, m, 8) the mixed blocks' true symbols -> (b, m, 8, NT + 1)."""
            n = par.shape[1]
            z = self.query(par, idx, txt, pal, s)
            z = z + torch.cat([self.start.expand(len(z), 1, -1), self.told(idx, kids, n)[:, :-1]], 1)
            for blk in self.blocks:
                z = blk(z)
            e = self.hk(kids + self.off)
            z = self.out(z)[:, :, None] + self.slot + e.cumsum(2) - e  # a slot reads the block's slots before it
            return self.head(z).float().masked_fill(~self.allow(pal, kids), -1e4)
    return M()


def slots(s):
    return range(8) if s > 1 else (0, 2, 4, 6)  # a pixel is (token, U): its b is not drawn


def sample(m, par, txt, pal, seed, temp, s, force=None):
    """One hop, exact: the mixed blocks in raster order, a block a step with cached keys, a symbol a head call.
    par (b, n, n, 2) -> (b, 2n, 2n, 2). Rows shorter than the longest run on and their surplus is dropped. `force`
    (b, 2n, 2n, 2) fixes every child's a: another model's colours, this one's second tokens and uniform calls."""
    import torch
    g = torch.Generator(par.device).manual_seed(seed)
    idx, valid = mixed(par)
    b, mlen, n = len(par), idx.shape[1], par.shape[1]
    kids = torch.full((b, mlen, 8), U, dtype=torch.long, device=par.device)
    if force is not None:
        fk = kids_of(force).gather(1, idx[..., None].expand(-1, -1, 8))
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        q, cache = m.query(par, idx, txt, pal, s), [[] for _ in m.blocks]
        prev = m.start.expand(b, 1, -1)
        for i in range(mlen):
            z = q[:, i:i + 1] + prev
            for blk, c in zip(m.blocks, cache):
                z = blk(z, c)
            z = m.out(z)
            for k in range(8):
                if k in slots(s):  # a pixel's b stays U, and the head still reads it, as in training
                    lg = m.head(z + m.slot[k]).float().masked_fill(~m.allow(pal, kids[:, i:i + 1])[:, :, k], -1e4)[:, 0]
                    kids[:, i, k] = torch.multinomial(torch.softmax(lg / temp, -1), 1, generator=g)[:, 0]
                    if force is not None and k % 2 == 0:
                        kids[:, i, k] = fk[:, i, k]
                z = z + m.hk(kids[:, i:i + 1, k] + m.off[k])
            prev = m.told(idx[:, i:i + 1], kids[:, i:i + 1], n)
    return expand(par, idx, valid, kids)


def step_loss(m, x, txt, pal, s, cap=None):
    """Mean CE a drawn symbol for the hop to cell size s, and how many symbols a crop that is."""
    import torch
    par = two(x, 2 * s)
    idx, valid = mixed(par, cap)
    kids = kids_of(two(x, s)).gather(1, idx[..., None].expand(-1, -1, 8))
    with torch.autocast("cuda", torch.bfloat16):
        lg = m(par, idx, kids, txt, pal, s)
    sl = list(slots(s))
    ce = torch.nn.functional.cross_entropy(lg[:, :, sl].flatten(0, 2), kids[:, :, sl].flatten(), reduction="none").reshape(len(x), -1, len(sl))
    return (ce * valid[..., None]).sum() / (valid.sum() * len(sl)).clamp(min=1), float(valid.sum()) * len(sl) / len(x)


def train():
    import torch
    from pad.gen import reward
    torch.set_float32_matmul_precision("high")
    dev = "cuda"
    Dd = pickle.load(open(f"{G.SRC}/data.pkl", "rb"))
    E = torch.from_numpy(reward.text(Dd["caps"], dev)).to(dev)
    maps = Dd["maps"]
    PL = torch.from_numpy(np.stack([np.bincount(a.ravel(), minlength=T.NT)[:T.NT] > 0 for a in maps])).to(dev)
    n_ev = max(len(maps) // 100, 64)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(maps))
    ev, tr = perm[:n_ev], perm[n_ev:]
    G.CROP = CROP
    crop = lambda idx, r: torch.from_numpy(G.crops([maps[i] for i in idx], r, len(idx))).long().to(dev)
    ev_x = crop(ev, np.random.default_rng(1))
    m = net().to(dev)
    print(f"{sum(p.numel() for p in m.parameters()) / 1e6:.1f}M params, {len(tr)} train, {n_ev} held out", flush=True)
    opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=0.01)
    step, t_train, last_save, best = 0, 0.0, 0.0, 1e9

    def evaluate():
        """Held-out nats a 128 crop, hop by hop: CE a symbol x symbols drawn. No cap, so the busy crops count."""
        m.eval()
        tot = 0.0
        with torch.no_grad():
            for s in sorted(HOPS, reverse=True):
                r = [step_loss(m, ev_x[i:i + 8], E[ev[i:i + 8]], PL[ev[i:i + 8]], s) for i in range(0, n_ev, 8)]
                ce, n = float(np.mean([float(a) for a, _ in r])), float(np.mean([c for _, c in r]))
                tot += ce * n
                print(f"held-out hop to {s} px: CE a symbol {ce:.4f}, {n:.0f} symbols a crop, {ce * n:.0f} nats", flush=True)
        m.train()
        print(f"held-out nats a crop from the real 8 px map {tot:.0f} (G6 from the 4 px mode: 7246)", flush=True)
        return tot

    if os.environ.get("GAP"):  # the train / held-out gap of best.pt: is data the limit (cause 4)?
        m.load_state_dict(torch.load(f"{OUT}/best.pt")["m"])
        evaluate()
        print("the same on as many train images (printed as held-out):", flush=True)
        ev = tr[:n_ev]
        ev_x = crop(ev, np.random.default_rng(1))
        evaluate()
        return
    t0 = time.time()
    while t_train < TRAIN_S:
        s = ORDER[step % len(ORDER)]
        idx = rng.choice(tr, HOPS[s][0])
        for gp in opt.param_groups:
            gp["lr"] = 3e-4 * min(1, (step + 1) / 500) * (0.55 + 0.45 * math.cos(math.pi * min(t_train / TRAIN_S, 1)))
        l, _ = step_loss(m, crop(idx, rng), E[idx], PL[idx], s, HOPS[s][1])
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 50:
            continue
        torch.cuda.synchronize()
        t_train += time.time() - t0
        if step % 200 == 0:
            print(f"step {step} train {t_train / 60:.1f} min loss {float(l):.4f} (hop to {s} px)", flush=True)
        t0 = time.time()
        # the 30-minute clock of train time, and one early eval at 10 min
        if t_train - last_save >= (600 if last_save == 0 else SAVE_S) or t_train >= TRAIN_S:
            last_save = t_train
            e = evaluate()
            torch.save({"m": m.state_dict(), "step": step, "t": t_train, "ev": e}, f"{OUT}/last.pt")
            if e < best:
                best = e
                torch.save({"m": m.state_dict(), "step": step, "t": t_train, "ev": e}, f"{OUT}/best.pt")
            print(f"save step {step} (best {best:.0f})", flush=True)
            t0 = time.time()
    print("train done", flush=True)


def bench():
    """The 128 bench reals' own two-token map at START px and their palettes, drawn down to 1 px: DINO and
    named-stat C2ST against the reals, and each level's share of mixed blocks beside the reals'."""
    import torch
    from sklearn.metrics import roc_auc_score
    from probes import dino_c2st as dc
    from pad.gen.evaluate import STATS, pixel_stats
    from pad.gen import reward
    dev = "cuda"
    m = net().to(dev).eval()
    m.load_state_dict(torch.load(f"{OUT}/best.pt")["m"])
    want = json.load(open(G.BENCH_IDS))[:int(os.environ.get("N", "128"))]
    data = {r[0]: r[1] for r in pickle.load(open("scratchpad/scene128/data.pkl", "rb"))}
    caps = [p[0] for p in json.load(open("scratchpad/scene128_retr/prompts.json"))][:len(want)]
    e = torch.from_numpy(reward.text(caps, dev)).to(dev)
    own = [T.tokens(np.ascontiguousarray(data[i][..., :3]))[1] for i in want]
    G.CROP = CROP
    rm = torch.from_numpy(np.stack([T.tokens(G.centre(data[i]))[0] for i in want])).long().to(dev)
    START = int(os.environ.get("START", "8"))
    pal = torch.zeros(len(own), T.NT, dtype=torch.bool, device=dev)
    for j, o in enumerate(own):
        pal[j, list(o)] = True
    sm = rm
    if os.environ.get("SRC"):  # finish another model's drawing: its START px two-token map, its palette and colours
        src = list(np.load(os.environ["SRC"], allow_pickle=True)["pal"])[:len(want)]
        sm = torch.from_numpy(np.stack([T.tokens(G.centre(a))[0] for a in src])).long().to(dev)
        own_d = [T.tokens(np.ascontiguousarray(a))[1] for a in src]
        pal[:] = False
        for j, o in enumerate(own_d):
            pal[j, list(o)] = True
        globals()["OUT"] = f"{OUT}/" + os.path.basename(os.path.dirname(os.environ["SRC"])) + ("_forcea" if os.environ.get("FORCE_A") else "")
        os.makedirs(OUT, exist_ok=True)
        src_ims = [T.fill(t, o) for t, o in zip(sm.cpu().numpy().astype(np.uint8), own_d)]
    share = lambda t: float((t[..., 1] != U).float().mean())
    real = [T.fill(t, o) for t, o in zip(rm.cpu().numpy().astype(np.uint8), own)]
    Xr, Pr = dc.feats(real), np.array([pixel_stats(a) for a in real])
    print("real " + " ".join(f"{n} {v:.4f}" for n, v in zip(STATS, np.median(Pr, 0))), flush=True)
    keep = {}
    if os.environ.get("SRC"):
        own, lab = own_d, np.r_[np.ones(len(src_ims)), np.zeros(len(real))]
        print(f"source as drawn, tokenised: DINO {roc_auc_score(lab, dc.c2st(np.r_[dc.feats(src_ims), Xr], lab)):.3f}", flush=True)
    for temp in sys.argv[2:] or ["1.0"]:
        t0, out, drawn = time.time(), [], 0
        for i in range(0, len(rm), 32):
            mp = two(sm[i:i + 32], START)
            s = START // 2
            while s >= 1:
                drawn += int((mp[..., 1] != U).sum()) * len(slots(s))
                f = two(sm[i:i + 32], s) if os.environ.get("FORCE_A") and s > 1 else None  # ponytail: forced a's still count as drawn
                mp = sample(m, mp, e[i:i + 32], pal[i:i + 32], i, float(temp), s, f)
                if i == 0 and s > 1:
                    print(f"T{temp} mixed {s} px blocks: drawn {share(mp):.3f}, real {share(two(rm[:32], s)):.3f}, source {share(two(sm[:32], s)):.3f}", flush=True)
                s //= 2
            out.append(mp[..., 0])
        mp = torch.cat(out).cpu().numpy().astype(np.uint8)
        ims = [T.fill(t_, o_) for t_, o_ in zip(mp, own)]
        keep[temp] = ims
        lab = np.r_[np.ones(len(ims)), np.zeros(len(real))]
        P = np.array([pixel_stats(a) for a in ims])
        print(f"T{temp} from {START} px {time.time() - t0:.0f} s, {drawn / len(rm):.0f} symbols a crop, DINO "
              f"{roc_auc_score(lab, dc.c2st(np.r_[dc.feats(ims), Xr], lab)):.3f} named {roc_auc_score(lab, dc.c2st(np.r_[P, Pr], lab)):.3f} "
              + " ".join(f"{n} {v:.4f}" for n, v in zip(STATS, np.median(P, 0))), flush=True)
        pickle.dump(keep, open(f"{OUT}/bench_from{START}.pkl", "wb"))
    from PIL import Image
    Image.fromarray(np.concatenate([np.concatenate([np.asarray(a)[..., :3] for a in v[:8]], 1) for v in (real, *keep.values())], 0)).resize(
        (8 * 128 * 3, (1 + len(keep)) * 128 * 3), Image.NEAREST).save(f"{OUT}/sheet_from{START}.png")
    print("bench done", flush=True)


def check():
    """two() on a hand case; the real map rebuilt exactly through expand(); the cached sampler's near-greedy draw
    equal to the argmax of the teacher-forced logits, which is causality as well."""
    import torch
    torch.manual_seed(0)
    t = two(torch.tensor([[[5, 5, 3, 3], [5, 2, 3, 3]]]), 2)
    assert t.tolist() == [[[[5, 2], [3, U]]]], t
    x = torch.randint(0, 3, (2, 4, 4)).repeat_interleave(8, 1).repeat_interleave(8, 2)  # flat 8 px blocks ...
    x[:, 5:20, 7:30] = torch.randint(0, 6, (2, 15, 23))  # ... and a busy patch
    for s in (4, 2, 1):
        par, ch = two(x, 2 * s), two(x, s)
        idx, valid = mixed(par)
        assert (expand(par, idx, valid, kids_of(ch).gather(1, idx[..., None].expand(-1, -1, 8))) == ch).all()
    m = net(48, 2).eval()
    txt, pal = torch.randn(2, 1152), torch.ones(2, T.NT, dtype=torch.bool)
    for s in (2, 1):
        par = two(x, 2 * s)
        ch = sample(m, par, txt, pal, 0, 1e-7, s)
        idx, valid = mixed(par)
        kids = kids_of(ch).gather(1, idx[..., None].expand(-1, -1, 8))
        sl = list(slots(s))
        assert (m(par, idx, kids, txt, pal, s).argmax(-1)[:, :, sl] == kids[:, :, sl])[valid].all()
        assert (two(ch[..., 0], 1) == ch).all() if s == 1 else True
    print("check ok")


if __name__ == "__main__":
    {"train": train, "bench": bench, "check": check}[sys.argv[1]]()
