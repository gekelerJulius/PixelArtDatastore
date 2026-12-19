# Does a critic's verdict hold what A's loss misses? (part 26, 2026-11-24.) A critic that tells reals from draws estimates
# log p_real / p_draw, so keeping each window's draw the critic finds most real tilts A's draws toward the data. A
# pixel critic (ConvNeXt-T, as judges.pixel_auc) learns reals against the deploy chain's draws on NTR training windows,
# never the bench; the chain then draws K times on each bench window and the judges read the critic's pick, its
# worst, and the first draw (the control, the plain seed-0 read). DINO and CLIP are not the critic's feature space
# (learning 18), so they read the pick honestly; pixel_auc shares the critic's kind and reads it optimistically. The
# critic only ranks, so it should be as strong as it can be: a saturated ranker still ranks, and the weak-critic guard
# (learning 19) is for following its gradient. So it fits to its best held AUC, not a fixed short schedule.
# A pick ≥ 0.5 DINO under the control with CLIP and struct no worse: the verdict carries the gap, and an RL fine-tune
# of A on it is the amortised form. A tie: a pixel critic cannot see what DINO sees, and the tilt is closed.
# pick1 (2026-11-24): the RGB critic's pick tied DINO (5.78 / 5.79) and won struct, stat_gap and colour; its worst
# lost everything. VIEW=links shows the critic A's links alone (right, down, the diagonals' mean as RGB), so it can only
# rank A's layout; the oracle arm picks each window's draw nearest its own real in the DINO judge's space (it reads the
# real, so it is a ceiling for selection among K, never a result). Draws are cached in OUT/draws.npz, so a second VIEW
# on the same OUT costs only the critic. REAL_LINKS=1 gives B the real links in place of A's (pick3): B's own gap alone.
#   .venv/bin/python probes/palette/critic_pick.py OUT [A.pt B.pt]   env NTR (2048), K (8), STEPS (4000), VIEW (rgb), SEED (0), EXTRA (OUT dirs
#   whose cached training draws also train the critic), ASTEPS (512); SMOKE=1 is a quick
#   check of the code path (4 A steps, 64 bench windows, no pixel judge), its numbers meaningless
import json
import os
import pickle
import sys

import numpy as np

sys.path[:0] = ["."]
NTR, K, STEPS, SMOKE = (int(os.environ.get(k, d)) for k, d in (("NTR", 2048), ("K", 8), ("STEPS", 4000), ("SMOKE", 0)))
NB = 64 if SMOKE else 256  # bench windows read
VIEW = os.environ.get("VIEW", "rgb")
REAL_LINKS = int(os.environ.get("REAL_LINKS", 0))
EXTRA = [d for d in os.environ.get("EXTRA", "").split(",") if d]  # other OUTs whose cached training draws join the critic's
ASTEPS = int(os.environ.get("ASTEPS", 512))  # A's draw steps: 64 x K=8 costs one 512-step draw (pick8, 2026-12-09)
# B's deploy knobs (pick9, 2026-12-10): BT temperature, MERGE, BREV revise; defaults are pick1-8's B
BOPT = {"temp": float(os.environ.get("BT", 1.0)), "merge": bool(int(os.environ.get("MERGE", 0))),
        "revise": float(os.environ.get("BREV", 0.0))}
SEED = int(os.environ.get("SEED", 0))  # a replicate: fresh training draws, critic and bench draws; 0 is pick1-3's
assert VIEW in ("rgb", "links") and not (REAL_LINKS and VIEW == "links"), VIEW


def main(out, a_path="scratchpad/hold1/best.pt", b_path="scratchpad/coolb1/best.pt"):
    import timm
    import torch
    from sklearn.metrics import roc_auc_score
    from PIL import Image
    from pad.gen import config, harness, tokens as T
    from pad.gen.colour import from_oklab
    from pad.gen.edgecol import draw as D, eval as E, nets as N, train as TR
    from pad.gen.edgecol.data import Data
    from pad.gen.judges import Judges
    F_ = torch.nn.functional
    torch.set_float32_matmul_precision("high")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(out, exist_ok=True)
    r = config.load("pad/gen/recipes/edgecol_a.toml", TR.Train)
    A, _ = E.load_net(a_path, dev)
    B, _ = E.load_net(b_path, dev)
    da, db = D.ADraw(revise=0.3, steps=4 if SMOKE else ASTEPS), D.BDraw(**({"steps": 2} if SMOKE else {}), **BOPT)

    def chain(m, pv, pl, seed):  # the deploy chain on real plans, palettes and counts, as eval.evaluate draws -> tokens, links
        with torch.no_grad():
            lk = N.alinks(m, 4) if REAL_LINKS else \
                torch.cat([D.draw_a(A, m[i:i + 64], pl[i:i + 64], da, seed=i + seed) for i in range(0, len(m), 64)])
            ins, allow = m != N.OUTT, N.colstats(m)  # as eval.evaluate: shares and counts (bmshare1 needs them)
            return torch.cat([D.draw_b(B, pv[i:i + 64], ins[i:i + 64], allow[i:i + 64], pl[i:i + 64], lk[i:i + 64], db,
                                       seed=i + seed) for i in range(0, len(m), 64)]), lk

    def view(tk, pv, lk):  # what the critic sees: RGB by the window's own palette, or A's links alone
        if VIEW == "links":
            lk = torch.as_tensor(lk, device=dev).float()
            return (torch.stack([lk[..., 0], lk[..., 1], lk[..., 2:].mean(-1)], 1) * 255).byte().cpu()
        return render(torch.as_tensor(tk, device=dev).long(), pv)

    def render(tk, pv):  # (b, G, G) tokens -> (b, 3, G, G) uint8 by each window's own Oklab palette, 0 outside
        lab = pv[torch.arange(len(tk), device=dev)[:, None, None], tk.clamp(max=N.OUTT - 1)]
        rgb = ((from_oklab(lab) + 1) / 2).clamp(0, 1) * 255
        return torch.where((tk != N.OUTT)[..., None], rgb, 0).round().byte().permute(0, 3, 1, 2).cpu()

    # 1. every draw, cached: reals and one chain draw each on training windows, K chain draws a bench window
    bench = E.load_bench(dev)
    btk, bpv, bpl, reals = bench["btk"][:NB], bench["bpv"][:NB], bench["bpl"][:NB], bench["reals"][:NB]
    cache = f"{out}/draws.npz"
    if not os.path.exists(cache):
        data = Data(r.data, r.plan_k, dev)
        rng = np.random.default_rng(1 + SEED)
        idx = rng.choice(data.pool, NTR + NB, replace=False)
        C = {k: [] for k in ("tm", "tpv", "tlk", "fm", "flk")}
        for i in range(0, len(idx), 256):
            m, pv, pl = data.batch(idx[i:i + 256], rng)
            dm, lk = chain(m, pv, pl, 10_000 + i + 1_000_003 * SEED)
            for k, v in zip(C, (m, pv, N.alinks(m, 4), dm, lk)):
                C[k].append(v.cpu().numpy())
        del data
        C = {k: np.concatenate(v) for k, v in C.items()}
        bd = [chain(btk, bpv, bpl, 100 * k + 1_000_003 * SEED) for k in range(K)]  # SEED 0: draw 0 is the eval's seed-0 read
        C["bm"], C["blk"] = (np.stack([x[j].cpu().numpy() for x in bd]) for j in (0, 1))
        np.savez(cache, **C)
    C = dict(np.load(cache))
    assert len(C["tm"]) == NTR + NB and len(C["bm"]) == K, "the cache was drawn with another NTR or K"
    tpv = torch.as_tensor(C["tpv"], device=dev)
    Xr, Xf = view(C["tm"], tpv, C["tlk"]), view(C["fm"], tpv, C["flk"])
    torch.cuda.empty_cache() if dev == "cuda" else None

    # 2. the critic: judges.pixel_auc's model and augmentations, kept at its best AUC on NB held training windows;
    # logit > 0 says draw
    torch.manual_seed(SEED)
    net = timm.create_model("convnext_tiny", pretrained=True, num_classes=1).to(dev)
    c = net.pretrained_cfg
    mean, std = (torch.tensor(v, device=dev)[:, None, None] for v in (c["mean"], c["std"]))
    fwd = lambda x: net((x.float().to(dev).repeat_interleave(2, 2).repeat_interleave(2, 3) / 255 - mean) / std)[:, 0]  # noqa: E731
    opt = torch.optim.AdamW(net.parameters(), 1e-4, weight_decay=0.05)
    g = torch.Generator().manual_seed(SEED)
    xf, xr = [Xf[:NTR]], [Xr[:NTR]]
    for o in EXTRA:  # a stronger critic from more draws: only their training split, so this OUT's held windows stay held
        E_ = np.load(f"{o}/draws.npz")
        epv = torch.as_tensor(E_["tpv"][:NTR], device=dev)
        xf.append(view(E_["fm"][:NTR], epv, E_["flk"][:NTR])), xr.append(view(E_["tm"][:NTR], epv, E_["tlk"][:NTR]))
    n = sum(map(len, xf))
    X, y = torch.cat(xf + xr), torch.cat([torch.ones(n), torch.zeros(n)])
    def score(x):
        with torch.no_grad(), torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            return torch.cat([fwd(x[j:j + 128]).float().cpu() for j in range(0, len(x), 128)]).numpy()

    yh = np.r_[np.ones(NB), np.zeros(NB)]
    held_auc, best = -1.0, None
    for step in range(1, STEPS + 1):
        net.train()
        i = torch.randint(len(X), (32,), generator=g)
        x = torch.rot90(X[i], int(torch.randint(4, (1,), generator=g)), (2, 3))
        x = x.flip(3) if torch.rand(1, generator=g) < 0.5 else x
        with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            o = fwd(x)
        loss = F_.binary_cross_entropy_with_logits(o.float(), y[i].to(dev))
        opt.zero_grad(), loss.backward(), opt.step()
        if step % 250 and step != STEPS:
            continue
        net.eval()
        auc = float(roc_auc_score(yh, np.r_[score(Xf[NTR:]), score(Xr[NTR:])]))
        print(f"critic step {step}: held AUC {auc:.3f} (train loss {float(loss):.3f})", flush=True)
        if auc > held_auc:
            held_auc, best = auc, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best)
    net.eval()
    print(f"critic: best held AUC {held_auc:.3f} on {NB} training-split windows (picked on them, so a little high)",
          flush=True)

    # 3. the K bench draws, scored by the critic, read by the judges
    dms = C["bm"]
    S = np.stack([score(view(dms[k], bpv, C["blk"][k])) for k in range(K)])  # (K, NB), high = drawn
    bench_auc = float(roc_auc_score(np.r_[np.ones(NB), np.zeros(NB)], np.r_[S[0], score(view(btk, bpv, N.alinks(btk, 4)))]))
    print(f"critic ({VIEW}): bench AUC {bench_auc:.3f} (draw 0 against the bench reals)", flush=True)
    J = Judges(reals, dev, real_f=bench["real_f"][:NB], pixel=not SMOKE)
    fill = lambda k, j: np.asarray(T.fill(dms[k, j, :reals[j].shape[0], :reals[j].shape[1]].astype(np.uint8),  # noqa: E731
                                          bench["own"][j]))[..., :3].astype(np.uint8)
    Dk = np.stack([J._dino([fill(k, j) for j in range(NB)]) for k in range(K)])  # (K, NB, f): the oracle's distances
    near = np.linalg.norm(Dk - J.D[None], axis=-1).argmin(0)
    keys = ("dino_fd32", "clip_fd32", "struct_auc", "stroke_auc", "stat_gap", "lone1", "clip_probe", "dino_probe", "colour_auc", "pixel_auc")
    res = {"seed": SEED, "extra": EXTRA, "view": VIEW, "held_auc": held_auc, "bench_auc": bench_auc, "K": K, "NTR": NTR}
    sheet = {"real": reals[:harness.SHEET_ROWS]}
    for arm, pick in (("control", np.zeros(NB, int)), ("best", S.argmin(0)), ("worst", S.argmax(0)), ("oracle", near)):
        ims = [fill(pick[j], j) for j in range(NB)]
        m = J(ims)
        res[arm] = {k: float(m[k]) for k in keys if k in m}
        print(f"{arm:8s} " + "  ".join(f"{k} {m[k]:.3f}" for k in keys if k in m), flush=True)
        sheet[arm] = ims[:harness.SHEET_ROWS]
        with open(f"{out}/{VIEW}_{arm}.pkl", "wb") as f:
            pickle.dump({"draw": ims, "real": reals, "pick": pick}, f)
    json.dump(res, open(f"{out}/{VIEW}_metrics.json", "w"), indent=1)
    Image.fromarray(harness.tile(sheet)).save(f"{out}/{VIEW}_sheet.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
