# A learned corrector for stage A (2026-11-22, part 22; Token-Critic, Lezama et al. 2022). A is calibrated on real context
# (ECE 0.0008 at 50% hidden) yet its draws join 0.72-0.79 against real 0.683: the drift builds along the draw, on A's own
# context, which its training never shows it. A critic that tells A's drawn links from real ones, given everything around
# them, gives a signal on exactly those states without a "true" value: a plausible draw reads about 0.5 and stays, a draw
# real images do not make reads high and is redrawn. Its target is drawn-or-real, never the real value, which would punish
# valid alternatives.
#   MODE=gen    hide a share r ~ U(0.1, 0.95) of real training windows' links, A (CK_A) draws them on the tail of its
#               deploy schedule (sq, 512 steps); OUT/fills_*.npz, the held split from A's eval windows. GEN_S seconds.
#   MODE=train  critic = A's architecture, warm from A's EMA, a fresh output layer; BCE on drawn-or-real over every link,
#               the input fully known. Under pad.gen.harness: held BCE (key), AUC, a sheet of drawn / critic / differs.
#   MODE=draw   A's deploy draw, then CRIT_ROUNDS (shares, e.g. 0.2,0.1): re-hide the share the critic scores most drawn
#               (CRIT_MODE=rand: a random share, the extra-pass control) and A redraws them with the rest kept. Env and
#               outputs as revise_read.py (SWEEP=512:1.0 SCHED=sq KEEP=0, FORBID 1). CRIT_DIL=d re-hides every
#               link within d px of the worst pixels instead (a lone re-hidden link is pinned by its kept neighbours).
#   MODE=ladder (CPU) how far must a critic see? Small conv critics on the links alone (no plan, count or region
#               features), receptive field 3 / 7 / 15 / 31 / 63 px, each trained LADDER_STEPS on the same fills; the same
#               held metrics as train. Where AUC stops rising is the scale of A's errors. auc_known*: drawn links by
#               the known share when A committed them (the earliest commits saw almost nothing), against real links.
# Env: A's (queue_rp3.sh) plus CK_A, OUT; CRITIC=<critic best.pt> for draw.
#   python probes/palette/link_critic.py check     (CPU, NL=4 SELF=1 CNT=1: fill keeps known links, commits all; a step)
import os
import runpy
import sys
import time

import numpy as np
import torch
from torch import nn

os.environ.setdefault("KEEP", "0")
os.environ.setdefault("LINKS", "1")
sys.path[:0] = [".", "scratchpad", os.path.dirname(os.path.abspath(__file__))]
import link_ladder as LL  # noqa: E402
import revise_read as RV  # noqa: E402

# link_ladder put probes/palette first: its l4_ar / g10e_flow are older copies (no canvas, a fixed 256 px window), and
# links_mdm6's data and bench are scratchpad's, as its own path order has them
sys.path.insert(0, "scratchpad")

L3 = LL.L3


def load_ema(net, path, dev):
    net.load_state_dict({k[7:]: v for k, v in torch.load(path, map_location=dev)["ema"].items() if k.startswith("module.")})
    return net


@torch.no_grad()
def fill(net, lk, kn, v, ins, pl, cnt, g, steps=512):
    """draw every valid link with kn 0, kept ones fixed, from where A's deploy schedule has that many committed"""
    from draw_order_probe import schedule
    dev = lk.device
    hid = v & (kn < 0.5)
    n, nh = v.flatten(1).sum(1), hid.flatten(1).sum(1)
    k0 = n - nh
    cum = torch.tensor(np.array([[0, *schedule(int(k), steps, LL.SCHED)] for k in n.tolist()]), device=dev)
    st0 = int(((cum <= k0[:, None]).sum(1) - 1).min())
    rank = RV._rank(torch.rand(v.shape, generator=g, device=dev), hid)  # hidden links first, in a random order
    soft, lk, kn = None, lk.clone(), kn.clone()
    when = torch.zeros(v.shape, dtype=torch.uint8, device=dev)  # known share of the window when a link was committed
    for st in range(st0, steps):
        lo_c = (cum[:, st] - k0).clamp(min=0)[:, None, None, None]
        hi_c = (cum[:, st + 1] - k0).clamp(min=0)[:, None, None, None]
        sel = hid & (rank >= lo_c) & (rank < hi_c)
        at = (v & (kn == 0)).any(-1).nonzero()  # SELF: every hidden link is re-guessed
        if not len(at):
            break
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            lo = net(lk, kn, ins, pl, at, soft, cnt).float()
        soft = torch.zeros_like(lk)
        soft[at[:, 0], at[:, 1], at[:, 2]] = lo.sigmoid() * (1 - kn[at[:, 0], at[:, 1], at[:, 2]])
        s = sel[at[:, 0], at[:, 1], at[:, 2]]
        b = (torch.rand(lo.shape, generator=g, device=dev) < lo.sigmoid()).float()
        lk[at[:, 0], at[:, 1], at[:, 2]] = torch.where(s, b, lk[at[:, 0], at[:, 1], at[:, 2]])
        kn = kn + sel.float()
        known = (torch.maximum(cum[:, st], k0).float() / n * 255).round().to(torch.uint8)[:, None, None, None]
        when = torch.where(sel, known, when)
    fill.when = when
    return lk


def critic_logits(crit, lk, v, ins, pl, cnt):
    with torch.autocast(lk.device.type, torch.bfloat16, enabled=lk.device.type == "cuda"):
        return crit(lk, v.float(), ins, pl, None, None, cnt).float()


def fresh_out(crit):
    nn.init.zeros_(crit.out[3].weight); nn.init.zeros_(crit.out[3].bias)  # p 0.5 everywhere at the start
    return crit


def data(dev):
    """links_mdm6.train's data, windows and plans: -> batch(idx, rng), ev, pool"""
    import l4_ar as L4
    import g10e_flow as F
    from mdm import OUTT, PK, G
    from pad.gen.colour import from_oklab
    maps, n1, ids, TASTE, PARTS, PV, tr2 = L4.load(dev)
    perm = np.random.default_rng(0).permutation(n1)
    ev, tr = perm[:max(n1 // 100, 64)], perm[max(n1 // 100, 64):]
    pool = np.concatenate([tr, tr2]) if tr2 is not None else tr
    dino = F.Dino(dev)
    KC = nn.functional.normalize(torch.from_numpy(np.load(os.environ["PLAN_K"])).float().to(dev), dim=-1)

    def batch(idx, r):
        tk, ins, _, _ = L4.canvas([maps[i] for i in idx], r, True)
        tk, ins = torch.from_numpy(tk).to(dev), torch.from_numpy(ins).to(dev)
        lab = PV[idx][..., 1:].float()[torch.arange(len(tk), device=dev)[:, None, None], tk.clamp(max=OUTT - 1)]
        im = torch.where(ins[..., None], (from_oklab(lab) + 1) / 2, 0.5).permute(0, 3, 1, 2)
        with torch.no_grad():
            c = (nn.functional.normalize(dino(im).float(), dim=-1) @ KC.T).argmax(-1).view(-1, 16, 16)
        pl = torch.where(nn.functional.avg_pool2d(ins[:, None].float(), G // 16)[:, 0] > 0.5, c, PK)
        return torch.where(ins, tk, OUTT), pl
    return batch, ev, pool


def gen():
    from links_reg import make_net
    from mdm import OUTT
    dev, OUT = "cuda", os.environ["OUT"]
    os.makedirs(OUT, exist_ok=True)
    batch, ev, pool = data(dev)
    A = load_ema(make_net().to(dev).eval(), os.environ["CK_A"], dev)
    g = torch.Generator(dev).manual_seed(int(os.environ.get("SEED", "0")))
    rng = np.random.default_rng(int(os.environ.get("SEED", "0")) + 11)
    t0, k, buf = time.time(), 0, []

    def flush(name):
        c = {key: np.concatenate([x[key] for x in buf]) for key in buf[0]}
        np.savez_compressed(f"{OUT}/{name}.npz", **{key: np.packbits(a, -1) if a.dtype == bool else a for key, a in c.items()})
        print(f"{name}: {len(c['r'])} windows, drawn share {c['drawn'].mean():.3f}, of them differing from real "
              f"{(c['lk'] != c['real'])[c['drawn']].mean():.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        buf.clear()

    for split, idx_src, limit in (("held", ev, 512), ("fills", pool, None)):
        n = 0
        while (limit is None and time.time() - t0 < float(os.environ.get("GEN_S", "3600"))) or (limit and n < limit):
            idx = idx_src[n:n + 64] if limit else rng.choice(idx_src, 64)
            m, pl = batch(idx, rng)
            v, ins, real = L3.valid(m), m != OUTT, L3.alinks(m)
            r = float(rng.uniform(0.1, 0.95))
            hid = v & (torch.rand(v.shape, generator=g, device=dev) < r)
            kn = (v & ~hid).float()
            cnt = L3.ncol(m)
            lk = fill(A, real * kn, kn, v, ins, pl, cnt, g)
            buf.append({"lk": (lk > 0.5).cpu().numpy(), "real": (real > 0.5).cpu().numpy(), "drawn": hid.cpu().numpy(),
                        "valid": v.cpu().numpy(), "ins": ins.cpu().numpy(), "pl": pl.short().cpu().numpy(),
                        "cnt": cnt.short().cpu().numpy(), "r": np.full(len(m), r, np.float32),
                        "when": fill.when.cpu().numpy()})
            n += len(m)
            if limit is None and n % 2048 == 0:
                flush(f"fills_{k:03d}"); k += 1
        if buf:
            flush("held" if limit else f"fills_{k:03d}")


def load_fills(paths, dev):
    import glob
    out = {}
    for p in sorted(sum((glob.glob(x) for x in paths), [])):
        z = np.load(p)
        for key in z.files:
            a = z[key]
            if key in ("lk", "real", "drawn", "valid", "ins"):
                a = np.unpackbits(a, -1, count=64 if key == "ins" else 4).astype(bool)
            out.setdefault(key, []).append(a)
    return {k: torch.from_numpy(np.concatenate(v)).to(dev) for k, v in out.items()}


def metrics(p, y, dif, r, w):
    from sklearn.metrics import roc_auc_score
    m = {"auc": roc_auc_score(y, p)}
    for lo_, hi_ in ((0.1, 0.4), (0.4, 0.7), (0.7, 0.95)):
        k = (r >= lo_) & (r < hi_ + 1e-6)
        m[f"auc_r{lo_:.1f}"] = roc_auc_score(y[k], p[k])
    for lo_, hi_ in ((0, 85), (85, 170), (170, 256)):  # drawn links by the known share at their commit, against real
        k = ~y | ((w >= lo_) & (w < hi_))
        m[f"auc_known{lo_ / 255:.1f}"] = roc_auc_score(y[k], p[k]) if (y[k]).any() else float("nan")
    k = y & ~dif  # drawn links equal to the real value against real links: a plausible draw should read as real
    m["auc_same_vs_real"] = roc_auc_score(np.r_[np.ones(k.sum()), np.zeros((~y).sum())], np.r_[p[k], p[~y]])
    m["p_drawn_same"], m["p_drawn_diff"], m["p_real"] = p[k].mean(), p[y & dif].mean(), p[~y].mean()
    return m


def ladder():
    """conv critics of growing receptive field on the fills, CPU"""
    torch.set_num_threads(int(os.environ.get("THREADS", "12")))
    OUT, dev = os.environ["OUT"], "cpu"
    D, H = load_fills([f"{OUT}/fills_*.npz"], dev), load_fills([f"{OUT}/held.npz"], dev)
    x_of = lambda X, i: torch.cat([X["lk"][i].float(), X["valid"][i].float(), X["ins"][i, ..., None].float()], -1).permute(0, 3, 1, 2)
    for name, dil in (("rf3", [1]), ("rf7", [1, 1, 1]), ("rf15", [1, 2, 4]), ("rf31", [1, 2, 4, 8]), ("rf63", [1, 2, 4, 8, 16])):
        W = 48
        layers = [nn.Conv2d(9, W, 3, padding=dil[0], dilation=dil[0]), nn.GELU()]
        for d in dil[1:]:
            layers += [nn.Conv2d(W, W, 3, padding=d, dilation=d), nn.GELU()]
        net = nn.Sequential(*layers, nn.Conv2d(W, W, 1), nn.GELU(), nn.Conv2d(W, 4, 1))
        opt = torch.optim.AdamW(net.parameters(), 1e-3)
        g, t0 = np.random.default_rng(0), time.time()
        for it in range(int(os.environ.get("LADDER_STEPS", "3000"))):
            i = torch.from_numpy(g.choice(len(D["r"]), 32))
            lo, v = net(x_of(D, i)).permute(0, 2, 3, 1), D["valid"][i]
            l = nn.functional.binary_cross_entropy_with_logits(lo[v], D["drawn"][i][v].float())
            opt.zero_grad(); l.backward(); opt.step()
        P, Y, Dif, R, Wn = [], [], [], [], []
        with torch.no_grad():
            for s_ in range(0, len(H["r"]), 64):
                i = torch.arange(s_, min(s_ + 64, len(H["r"])))
                v = H["valid"][i]
                P.append(net(x_of(H, i)).permute(0, 2, 3, 1)[v].sigmoid()); Y.append(H["drawn"][i][v])
                Dif.append((H["lk"][i] != H["real"][i])[v]); R.append(H["r"][i][:, None, None, None].expand_as(v)[v])
                Wn.append(H["when"][i][v])
        m = metrics(*(torch.cat(x).numpy() for x in (P, Y, Dif, R, Wn)))
        print(f"{name} ({(time.time() - t0) / 60:.1f} min, last train bce {float(l):.4f}): "
              + "  ".join(f"{a} {b:.4f}" for a, b in m.items()), flush=True)


def train():
    from links_reg import make_net
    from pad.gen import harness
    dev, OUT = os.environ.get("DEV", "cuda"), os.environ["OUT"]
    D = load_fills([f"{OUT}/fills_*.npz"], dev)
    H = load_fills([f"{OUT}/held.npz"], dev)
    print(f"critic: {len(D['r'])} train windows, {len(H['r'])} held", flush=True)
    crit = fresh_out(load_ema(make_net().to(dev), os.environ["CK_A"], dev))
    ema = torch.optim.swa_utils.AveragedModel(crit, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    opt = torch.optim.AdamW(crit.parameters(), float(os.environ.get("LR", "1e-4")), betas=(0.9, 0.95), weight_decay=0.05)
    BATCH = int(os.environ.get("BATCH", "32"))

    def loss(net, X, idx):
        lo = critic_logits(net, X["lk"][idx].float(), X["valid"][idx], X["ins"][idx], X["pl"][idx].long(), X["cnt"][idx].long())
        v = X["valid"][idx]
        return nn.functional.binary_cross_entropy_with_logits(lo[v], X["drawn"][idx][v].float()), lo, v

    def step(i):
        g = np.random.default_rng(1000003 * i + 7)
        l = loss(crit, D, torch.from_numpy(g.choice(len(D["r"]), BATCH)).to(dev))[0]
        opt.zero_grad(set_to_none=True); l.backward()
        nn.utils.clip_grad_norm_(crit.parameters(), 1.0); opt.step(); ema.update_parameters(crit)
        return l

    def evaluate(step_, t):
        e = ema.module.eval()
        P, Y, Dif, R, Wn, bce = [], [], [], [], [], []
        for i in range(0, len(H["r"]), 64):
            idx = torch.arange(i, min(i + 64, len(H["r"])), device=dev)
            l, lo, v = loss(e, H, idx)
            bce.append(float(l) * int(v.sum()))
            P.append(lo[v].sigmoid().cpu()); Y.append(H["drawn"][idx][v].cpu())
            Dif.append((H["lk"][idx] != H["real"][idx])[v].cpu())
            R.append(H["r"][idx][:, None, None, None].expand_as(v)[v].cpu()); Wn.append(H["when"][idx][v].cpu())
        m = {"held_bce": sum(bce) / sum(len(x) for x in P), **metrics(*(torch.cat(x).numpy() for x in (P, Y, Dif, R, Wn)))}
        print(f"eval step {step_} ({t / 60:.0f} train-min): " + "  ".join(f"{a} {b:.4f}" for a, b in m.items()), flush=True)
        n = min(32, len(H["r"]))
        with torch.no_grad():
            pm = critic_logits(e, H["lk"][:n].float(), H["valid"][:n], H["ins"][:n], H["pl"][:n].long(), H["cnt"][:n].long()).sigmoid()
        grey = lambda a: (a.float().mean(-1)[..., None].expand(-1, -1, -1, 3) * 255).byte().cpu().numpy()
        sheet = {"links": list(grey(H["lk"][:n])), "drawn": list(grey(H["drawn"][:n])),
                 "critic p": list(grey(pm * H["valid"][:n])), "differs": list(grey(H["lk"][:n] != H["real"][:n]))}
        return harness.Eval(m, "held_bce", sheet)

    recipe = {k: os.environ.get(k) for k in ("NL", "SELF", "CNT", "REGF", "CK_A", "LR", "BATCH")}
    harness.run(OUT, float(os.environ.get("TRAIN_S", "3600")), recipe, crit, ema, opt, step=step, evaluate=evaluate)


def main_draw():
    from links_reg import make_net
    rounds = [float(x) for x in os.environ.get("CRIT_ROUNDS", "").split(",") if x]
    mode = os.environ.get("CRIT_MODE", "critic")
    DIL = int(os.environ.get("CRIT_DIL", "0"))  # patch radius in px
    _c = {}

    @torch.no_grad()
    def draw(net, ins_m, pl, steps=L3.STEPS, temp=1.0, seed=0, bias=0.0):
        dev = ins_m.device
        lk = RV.draw(net, ins_m, pl, steps, temp, seed, bias, revise="")
        g = torch.Generator(dev).manual_seed(seed + 99)
        v, ins, cnt = L3.valid(ins_m), ins_m != L3.OUTT, L3.ncol(ins_m)
        n = v.flatten(1).sum(1)[:, None, None, None]
        for share in rounds:
            if mode == "rand":
                lo = torch.rand(v.shape, generator=g, device=dev)
            else:
                if "c" not in _c:
                    _c["c"] = load_ema(make_net().to(dev).eval(), os.environ["CRITIC"], dev)
                lo = critic_logits(_c["c"], lk, v, ins, pl, cnt)
            if DIL:  # a lone link among kept neighbours is pinned by them: re-hide the patch around the worst pixels
                px = lo.masked_fill(~v, -1e9).amax(-1)[:, None]
                lo = nn.functional.max_pool2d(px, 2 * DIL + 1, 1, DIL)[:, 0, ..., None] + 1e-3 * lo
            R = v & (RV._rank(-lo, v) < (n * share).long())  # most drawn-looking first
            kn = (v & ~R).float()
            lk = fill(net, lk * kn, kn, v, ins, pl, cnt, g, steps)
        return lk

    print(f"critic redraw: {mode} rounds {rounds or 'none'} patch radius {DIL}", flush=True)
    if os.environ.get("FORBID", "1") == "1":
        import b_forbid_read as BF
        BF.BR.draw = BF.draw
    LL.D.draw_c = LL.draw_reg
    L3.draw = draw
    sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "links_mdm6.py"), "train"]
    runpy.run_path(sys.argv[0], run_name="__main__")


def check():
    from links_reg import make_net
    from mdm import OUTT, PK, G
    torch.manual_seed(0)
    A = make_net().eval()
    m = torch.randint(0, 8, (2, G, G)); m[1, 40:] = OUTT
    pl, v, ins, cnt = torch.randint(0, PK, (2, 16, 16)), L3.valid(m), m != OUTT, L3.ncol(m)
    real = L3.alinks(m)
    hid = v & (torch.rand(v.shape) < 0.3)
    kn = (v & ~hid).float()
    lk = fill(A, real * kn, kn, v, ins, pl, cnt, torch.Generator().manual_seed(1), steps=32)
    assert torch.equal(lk[kn > 0.5], real[kn > 0.5]) and (lk[~v] == 0).all() and set(lk.unique().tolist()) <= {0.0, 1.0}
    crit = fresh_out(make_net())
    lo = critic_logits(crit, lk, v, ins, pl, cnt)
    l = nn.functional.binary_cross_entropy_with_logits(lo[v], hid[v].float()); l.backward()
    assert abs(float(l) - 0.6931) < 1e-3, float(l)
    print(f"check ok: fill keeps {int(kn.sum())} known links, draws {int(hid.sum())}; critic starts at BCE {float(l):.4f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
    else:
        {"gen": gen, "train": train, "draw": main_draw, "ladder": ladder}[os.environ["MODE"]]()
