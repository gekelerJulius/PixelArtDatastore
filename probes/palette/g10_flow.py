# G10 (2026-11-11): the 2 px two-token map drawn by flow matching, finished by G9's last hop. G9 draws real detail
# from the real 2 px map (DINO 0.652) and garbles objects from 4 px at every size and temperature; Iris keeps objects
# but its 2 px map is speckle (mixed 0.485 against 0.377). So a model that draws structure whole draws the 2 px map
# alone, at 64x64 a 128 crop, and G9's 2 -> 1 hop finishes it. A token is continuous in lightness and discrete in hue
# slot, so it goes in as analog bits (Chen et al. 2022): (band as a scalar, two slot bits) for a, the same plus a
# "uniform" flag for b, 7 channels; a draw snaps each cell to the nearest token the palette allows.
#   g10_flow.py train | bench [steps ...] | check
import json, math, os, pickle, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g2_index as G
import g9_tree as N
import tok as T
OUT = os.environ.get("G10_OUT", "scratchpad/g10")
D, DEPTH, P = int(os.environ.get("D", "384")), int(os.environ.get("DEPTH", "8")), 2  # patch 2 -> 32x32 tokens
TRAIN_S, SAVE_S, BATCH, L = float(os.environ.get("TRAIN_S", "5400")), 1800, int(os.environ.get("BATCH", "64")), 64
os.makedirs(OUT, exist_ok=True)


def codes():
    """(NT + 1, 4): a token's (band, slot bit 0, slot bit 1, uniform flag), all in [-1, 1]; row NT is U."""
    t = np.arange(T.NT)
    c = np.stack([np.divmod(t, T.NS)[0] / (T.NB - 1) * 2 - 1, (t % 2) * 2 - 1, (t // 2 % 2) * 2 - 1, -np.ones(T.NT)], 1)
    return np.concatenate([c, [[0, 0, 0, 1]]]).astype(np.float32)


def encode(two):
    """(b, L, L, 2) two-token map -> (b, 7, L, L)."""
    import torch
    C = torch.from_numpy(codes()).to(two.device)
    return torch.cat([C[two[..., 0]][..., :3], C[two[..., 1]]], -1).permute(0, 3, 1, 2)


def decode(x, pal):
    """(b, 7, L, L) -> (b, L, L, 2): a = nearest palette token; b = U if the flag says so, else the nearest palette
    token that is not a."""
    import torch
    C = torch.from_numpy(codes()).to(x.device)
    z = x.permute(0, 2, 3, 1)
    da = torch.cdist(z[..., :3].flatten(1, 2), C[:T.NT, :3][None].expand(len(z), -1, -1)).view(*z.shape[:3], T.NT)
    a = da.masked_fill(~pal[:, None, None], 1e9).argmin(-1)
    db = torch.cdist(z[..., 3:6].flatten(1, 2), C[:T.NT, :3][None].expand(len(z), -1, -1)).view(*z.shape[:3], T.NT)
    db = db.masked_fill(~pal[:, None, None], 1e9).scatter(-1, a[..., None], 1e9)
    b = torch.where((z[..., 6] > 0) | (db.min(-1).values >= 1e9), T.NT, db.argmin(-1))
    return torch.stack([a, b], -1)


def net():
    import torch
    from torch import nn

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            n = (L // P) ** 2
            self.inp, self.pos = nn.Linear(7 * P * P, D), nn.Parameter(torch.randn(n, D) * 0.02)
            self.t = nn.Sequential(nn.Linear(64, D), nn.GELU(), nn.Linear(D, D))
            self.txt, self.pres = nn.Linear(1152, D), nn.Linear(T.NT, D)
            layer = nn.TransformerEncoderLayer(D, 6, 4 * D, 0.0, "gelu", batch_first=True, norm_first=True)
            self.tr, self.out = nn.TransformerEncoder(layer, DEPTH), nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 7 * P * P))
            nn.init.zeros_(self.out[1].weight), nn.init.zeros_(self.out[1].bias)

        def forward(self, x, t, txt, pal, keep):
            """x (b, 7, L, L) at time t (b,) -> velocity. keep (b,) False drops the condition (for guidance)."""
            b, g = len(x), L // P
            f = torch.exp(torch.linspace(0, math.log(1000), 32, device=x.device))
            te = self.t(torch.cat([torch.sin(t[:, None] * f), torch.cos(t[:, None] * f)], 1))
            c = (self.txt(txt.float()) + self.pres(pal.float())) * keep[:, None]
            z = x.reshape(b, 7, g, P, g, P).permute(0, 2, 4, 1, 3, 5).reshape(b, g * g, 7 * P * P)
            z = self.inp(z) + self.pos
            z = self.tr(torch.cat([(te + c)[:, None], z + te[:, None]], 1))[:, 1:]
            return self.out(z).reshape(b, g, g, 7, P, P).permute(0, 3, 1, 4, 2, 5).reshape(b, 7, L, L)
    return M()


def draw(m, txt, pal, seed, steps=50, cfg=1.0):
    """Euler on the flow from noise (t 0) to data (t 1), then snapped to the palette. (b, L, L, 2)."""
    import torch
    g = torch.Generator(txt.device).manual_seed(seed)
    x = torch.randn(len(txt), 7, L, L, generator=g, device=txt.device)
    on, off = torch.ones(len(txt), device=txt.device), torch.zeros(len(txt), device=txt.device)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for i in range(steps):
            t = torch.full((len(x),), i / steps, device=x.device)
            v = m(x, t, txt, pal, on).float()
            if cfg != 1.0:
                u = m(x, t, txt, pal, off).float()
                v = u + cfg * (v - u)
            x = x + v / steps
    return decode(x, pal)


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
    ev, tr = perm[:n_ev], perm[n_ev:]  # G9's split, so its last hop never saw the held-out scenes either
    G.CROP = 2 * L
    crop = lambda idx, r: N.two(torch.from_numpy(G.crops([maps[i] for i in idx], r, len(idx))).long().to(dev), 2)
    ev_x = encode(crop(ev, np.random.default_rng(1)))
    gen = torch.Generator(dev).manual_seed(2)
    ev_n, ev_t = torch.randn(ev_x.shape, generator=gen, device=dev), torch.rand(len(ev_x), generator=gen, device=dev)
    m = net().to(dev)
    if os.environ.get("RESUME"):  # weights only: a longer run from a finished one, with a fresh warm-up
        m.load_state_dict(torch.load(os.environ["RESUME"])["m"])
    print(f"{sum(p.numel() for p in m.parameters()) / 1e6:.1f}M params, {len(tr)} train, {n_ev} held out", flush=True)
    opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=0.01)
    step, t_train, last_save, best = 0, 0.0, 0.0, 1e9

    def loss(x1, idx, x0, t, keep):
        xt = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * x1
        with torch.autocast("cuda", torch.bfloat16):
            v = m(xt, t, E[idx], PL[idx], keep)
        return ((v.float() - (x1 - x0)) ** 2).mean()

    b = setup(dev) if os.environ.get("SUITE", "1") == "1" else None

    def evaluate():
        m.eval()
        with torch.no_grad():
            e = float(np.mean([float(loss(ev_x[i:i + 64], ev[i:i + 64], ev_n[i:i + 64], ev_t[i:i + 64],
                                          torch.ones(len(ev_x[i:i + 64]), device=dev))) for i in range(0, n_ev, 64)]))
            if b:  # the cheap suite, ~1 min a 30-min checkpoint, so a stop is decided on graded numbers
                r = b["suite"].cheap(draw_bench(m, b, 1.0)[0])[0]
                print("suite " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()),
                      flush=True)
        m.train()
        print(f"held-out flow loss {e:.4f}", flush=True)
        return e

    t0 = time.time()
    while t_train < TRAIN_S:
        idx = rng.choice(tr, BATCH)
        x1 = crop(idx, rng)
        if rng.random() < 0.5:
            x1 = x1.flip(2)  # a mirror is still pixel art; nothing finer is
        x1 = encode(x1)
        for gp in opt.param_groups:
            gp["lr"] = 3e-4 * min(1, (step + 1) / 500) * (0.55 + 0.45 * math.cos(math.pi * min(t_train / TRAIN_S, 1)))
        keep = (torch.rand(BATCH, device=dev) > 0.1).float()  # one in ten unconditioned, so guidance is there to try
        # logit-normal t, which spends the steps mid-flow where the layout is decided (SD3)
        l = loss(x1, idx, torch.randn_like(x1), torch.sigmoid(torch.randn(BATCH, device=dev)), keep)
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 50:
            continue
        torch.cuda.synchronize()
        t_train += time.time() - t0
        if step % 500 == 0:
            print(f"step {step} train {t_train / 60:.1f} min loss {float(l):.4f}", flush=True)
        t0 = time.time()
        if t_train - last_save >= (600 if last_save == 0 else SAVE_S) or t_train >= TRAIN_S:
            last_save = t_train
            e = evaluate()
            torch.save({"m": m.state_dict(), "step": step, "t": t_train, "ev": e}, f"{OUT}/last.pt")
            if e < best:
                best = e
                torch.save({"m": m.state_dict(), "step": step, "t": t_train, "ev": e}, f"{OUT}/best.pt")
            print(f"save step {step} (best {best:.4f})", flush=True)
            t0 = time.time()
    print("train done", flush=True)


def setup(dev):
    """The 128 bench prompts and the reals' palettes, G9's last hop, the metric suite on DEV."""
    import torch
    from pad.gen import reward
    from probes.gen_metrics import Suite, bench_reals
    hop = N.net().to(dev).eval()
    hop.load_state_dict(torch.load(os.environ.get("HOP", "scratchpad/g9/best.pt"), map_location=dev)["m"])
    want = json.load(open(G.BENCH_IDS))
    data = {r[0]: r[1] for r in pickle.load(open("scratchpad/scene128/data.pkl", "rb"))}
    real, caps = bench_reals()
    e = torch.from_numpy(reward.text(caps, dev)).to(dev)
    own = [T.tokens(np.ascontiguousarray(data[i][..., :3]))[1] for i in want]
    G.CROP = 2 * L
    rm = torch.from_numpy(np.stack([T.tokens(G.centre(data[i]))[0] for i in want])).long().to(dev)
    pal = torch.zeros(len(own), T.NT, dtype=torch.bool, device=dev)
    for j, o in enumerate(own):
        pal[j, list(o)] = True
    return dict(hop=hop, e=e, own=own, rm=rm, pal=pal, real=real, suite=Suite(real, caps, dev))


def draw_bench(m, b, cfg, steps=50):
    """-> (finished draws, one a bench prompt, the drawn 2 px maps)"""
    import torch
    out, two2 = [], []
    for i in range(0, len(b["rm"]), 32):
        mp = draw(m, b["e"][i:i + 32], b["pal"][i:i + 32], i, steps, cfg)
        two2.append(mp)
        out.append(N.sample(b["hop"], mp, b["e"][i:i + 32], b["pal"][i:i + 32], i, 0.9, 1)[..., 0])
    mp = torch.cat(out).cpu().numpy().astype(np.uint8)
    return [T.fill(t_, o_) for t_, o_ in zip(mp, b["own"])], torch.cat(two2)


def bench():
    """A 2 px map drawn whole from each bench prompt, G9's last hop, the full metric suite (probes/gen_metrics.py);
    the drawn 2 px mixed share beside the reals'. argv: cfg scales."""
    import torch
    dev = "cuda"
    m = net().to(dev).eval()
    m.load_state_dict(torch.load(f"{OUT}/best.pt")["m"])
    b = setup(dev)
    real = b["real"]
    share = lambda t: float((t[..., 1] != T.NT).float().mean())
    print(f"real 2 px mixed {share(N.two(b['rm'], 2)):.3f}", flush=True)
    keep = {}
    for cfg in sys.argv[2:] or ["1.0"]:
        t0 = time.time()
        ims, two2 = draw_bench(m, b, float(cfg), int(os.environ.get("STEPS", "50")))
        keep[cfg] = ims
        r = b["suite"].full(ims)
        print(f"cfg {cfg} {time.time() - t0:.0f} s, 2 px mixed {share(two2):.3f}, "
              + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)
        pickle.dump(keep, open(f"{OUT}/bench.pkl", "wb"))
    from PIL import Image
    Image.fromarray(np.concatenate([np.concatenate([np.asarray(a)[..., :3] for a in v[:8]], 1) for v in (real, *keep.values())], 0)).resize(
        (8 * 128 * 3, (1 + len(keep)) * 128 * 3), Image.NEAREST).save(f"{OUT}/sheet.png")
    print("bench done", flush=True)


def check():
    """encode -> decode is the identity on a real two-token map; the net runs and keeps shapes."""
    import torch
    D_ = pickle.load(open(f"{G.SRC}/data.pkl", "rb"))["maps"][:4]
    G.CROP = 2 * L
    x = N.two(torch.from_numpy(G.crops(D_, np.random.default_rng(0), 4)).long(), 2)
    pal = torch.zeros(4, T.NT, dtype=torch.bool)
    for j in range(4):
        pal[j, x[j, ..., 0].unique()] = True
        pal[j, x[j, ..., 1][x[j, ..., 1] < T.NT].unique()] = True
    assert (decode(encode(x), pal) == x).all()
    globals().update(D=48, DEPTH=1)
    m = net()
    assert m(encode(x), torch.rand(4), torch.randn(4, 1152), pal, torch.ones(4)).shape == (4, 7, L, L)
    print("check ok")


if __name__ == "__main__":
    {"train": train, "bench": bench, "check": check}[sys.argv[1]]()
