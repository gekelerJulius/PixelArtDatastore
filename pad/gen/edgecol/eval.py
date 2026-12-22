"""The one edge-then-colour eval: A draws the bench's links, region B colours them, the bench real's own palette paints
the tokens, and pad.gen.judges reads the draws. It replaces links_mdm6.evaluate and its wrappers (link_ladder,
soft_warm_read, step_cal, the queue scripts' env): a variant is a `Spec`, and the output dir is named by the spec and
the two checkpoints, so the same eval is never run twice and two evals never share a dir.

    python -m pad.gen.edgecol.eval A.pt B.pt [--seeds 0,100] [--set a.temp=0.9 --set a.map=stale+sharp:2 ...]
    python -m pad.gen.edgecol.eval real B.pt     (B alone on the real links, with its held CE)

Each eval dir holds spec.json, metrics.json, links.npz (drawn / real / valid), draws.pkl and sheet.png."""
import argparse
import dataclasses
import hashlib
import json
import os
import pickle
import time

import numpy as np

from pad.gen.edgecol import draw as D

BENCH = "scratchpad/edgecol/bench64.pt"  # probes/palette/freeze_bench.py: the 256 bench windows and the 4 held batches


@dataclasses.dataclass(frozen=True)
class Spec:
    a: D.ADraw = D.ADraw()
    b: D.BDraw = D.BDraw()
    seed: int = 0          # added to each 64-window chunk's draw seed: the same weights read twice
    oracle: bool = False   # the real links instead of A's: the ceiling of a perfect A
    cut: float = 0.0       # with oracle: nets.extra_cuts in this share of the windows (a merging B's test)
    even: bool = False     # B reads an even share of each used colour, as at deploy (nets.even_map; todo/208 arm 2)


def load_bench(dev, path=BENCH):
    import torch
    b = torch.load(path, map_location=dev, weights_only=False)
    b["held"] = [(m.to(dev), pl.to(dev)) for m, pl in b["held"]]
    b["path"] = path
    return b


def load_net(path, dev):
    """-> (eval-mode EMA net, its step); the Arch is read off the weights"""
    import torch
    from pad.gen.edgecol import nets as N
    ck = torch.load(path, map_location=dev, weights_only=False)
    sd = N.ema_weights(ck)
    a = N.Arch.of(sd)
    from pad.gen.edgecol.arlink import ARLink
    net = (N.RegionB if "cand2.0.weight" in sd else ARLink if "tok.0.weight" in sd else N.LinkNet)(a).to(dev)
    net.load_state_dict(sd)
    return net.eval(), ck["step"]


def held_bce(A, bench):
    """A's held link BCE at 10 / 50 / 90 % hidden (one generator through all of it), and at 50 % with the count dropped"""
    import torch
    from pad.gen.edgecol import nets as N
    dev = bench["btk"].device
    g = torch.Generator(dev).manual_seed(1)
    pvs = [pv.to(dev) for _, _, pv in bench["held_raw"]]
    if hasattr(A, "draw"):  # arlink: its exact likelihood, nats a token, every link known before it
        from pad.gen.edgecol import arlink as R
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            return {"ar_nll": float(np.mean([float(R.loss(A, m, pl)) for m, pl in bench["held"]]))}
    out = {f"bce{int(r * 100)}": float(np.mean([float(N.a_loss(A, m, pl, g, r, pv=pv))
                                                for (m, pl), pv in zip(bench["held"], pvs)]))
           for r in (0.1, 0.5, 0.9)}
    if A.arch.cnt:
        out["bce50_nocount"] = float(np.mean([float(N.a_loss(A, m, pl, torch.Generator(dev).manual_seed(1), 0.5, cdrop=1.0,
                                                                pv=pv)) for (m, pl), pv in zip(bench["held"], pvs)]))
    return out


def held_ce(B, bench):
    """B's held per-region colour CE at 10 / 50 / 90 % of the regions hidden, on the real links (one generator through all)"""
    import torch
    from pad.gen.edgecol import nets as N
    dev = bench["btk"].device
    g = torch.Generator(dev).manual_seed(1)
    pvs = [pv.to(dev) for _, _, pv in bench["held_raw"]]
    return {f"ce{int(r * 100)}": float(np.mean([float(N.b_loss(B, m, pv, pl, g, r)) for (m, pl), pv in zip(bench["held"], pvs)]))
            for r in (0.1, 0.5, 0.9)}


WATCH = ("clip_fd32", "struct_auc", "bce50", "ce50", "ar_nll")  # the stall rule's metrics past the key (owner 2026-11-21)


def key(spec, a_id, b_id, bench):
    s = json.dumps({"spec": dataclasses.asdict(spec), "a": a_id, "b": b_id, "bench": bench}, sort_keys=True)
    return hashlib.sha1(s.encode()).hexdigest()[:10]


def _regmap(lk, ins, h, w, rng):
    """a random colour per link component, grey outside the window"""
    from pad.gen.edgecol import nets as N
    lab = np.unique(N.labels(lk[None] > 0.5, ins[None])[0].cpu().numpy(), return_inverse=True)[1].reshape(ins.shape)
    col = rng.random((lab.max() + 1, 3))
    return (np.where(ins.cpu().numpy()[:h, :w, None], col[lab[:h, :w]], 0.5) * 255).astype(np.uint8)


def evaluate(A, B, bench, judges, spec, out, links=None):
    """-> harness.Eval with the judges' metrics, A's held BCE and the link stats; writes OUT's files. A None reads B
    alone on the real links (spec.oracle), with B's held CE. links (256, G, G, nl): read these in place of A's draw
    (a probe that draws them its own way; A still gives the held BCE)"""
    import torch
    from pad.gen import harness
    from pad.gen import tokens as T
    from pad.gen.edgecol import nets as N
    os.makedirs(out, exist_ok=True)
    btk, bins, bpv, bpl = bench["btk"], bench["bins"], bench["bpv"], bench["bpl"]
    reals = bench["reals"]
    with torch.no_grad():
        assert A is not None or spec.oracle, "a draw of A's links needs an A"
        m = held_bce(A, bench) if A is not None else held_ce(B, bench)
        t0 = time.time()
        nl = A.arch.nl if A is not None else 4
        real_lk, v = N.alinks(btk, nl), N.valid(btk, nl)
        bpf = bench.get("bpf")  # the scene prior's cell states for the bench's plans (nets.LinkNet's pf), if A reads them
        allow = N.colstats(N.even_map(btk) if spec.even else btk)
        lk = real_lk if spec.oracle else links if links is not None else torch.cat([D.draw_a(A, btk[i:i + 64], bpl[i:i + 64], spec.a, seed=i + spec.seed, pv=bpv[i:i + 64],
                                                             pf=None if bpf is None else bpf[i:i + 64],
                                                             bnet=B, allow=allow[i:i + 64])
                                                    for i in range(0, len(btk), 64)])
        if spec.oracle and spec.cut:
            lk = N.extra_cuts(lk, spec.cut, torch.Generator(lk.device).manual_seed(spec.seed))
        m["link_draw_s"] = time.time() - t0
        dm = torch.cat([D.draw_b(B, bpv[i:i + 64], bins[i:i + 64], allow[i:i + 64], bpl[i:i + 64], lk[i:i + 64], spec.b,
                                 seed=i + spec.seed) for i in range(0, len(btk), 64)]).cpu().numpy()
    ims = [T.fill(dm[j, :r.shape[0], :r.shape[1]].astype(np.uint8), bench["own"][j]) for j, r in enumerate(reals)]
    ims = [np.asarray(x)[..., :3].astype(np.uint8) for x in ims]
    m["link_share"], m["link_lone"] = N.stats(lk, v)
    m["real_share"], m["real_lone"] = N.stats(real_lk, v)
    g = torch.Generator(lk.device).manual_seed(spec.seed)  # regions per window: the draw's shortfall (part 32)
    m["regions"], m["real_regions"] = (float(N.regions(x.float(), bins, g)["isreg"].view(len(btk), N.GG).sum(1).float().mean())
                                       for x in (lk, real_lk))
    m.update(judges(ims))
    np.savez_compressed(f"{out}/links.npz", drawn=lk.bool().cpu().numpy(), real=real_lk.bool().cpu().numpy(), valid=v.cpu().numpy())
    with open(f"{out}/draws.pkl", "wb") as f:
        pickle.dump({"draw": ims, "real": reals}, f)
    with open(f"{out}/metrics.json", "w") as f:
        json.dump(m, f, indent=1)
    rng, n = np.random.default_rng(0), min(len(reals), harness.SHEET_ROWS)
    sheet = {"real": reals[:n], "real regions": [_regmap(real_lk[j], bins[j], *reals[j].shape[:2], rng) for j in range(n)],
             "drawn regions": [_regmap(lk[j], bins[j], *reals[j].shape[:2], rng) for j in range(n)], "draw": ims[:n]}
    e = harness.Eval(m, "dino_fd32", sheet, tuple(k for k in WATCH if k in m))
    from PIL import Image
    Image.fromarray(harness.tile(sheet)).save(f"{out}/sheet.png")
    return e


# the guards of `guarded` (todo/214): how far a fork may move from its own step-0 read before its DINO stops counting.
# AUCs and |link share| are differences, regions a ratio (the draw already ends short of real's, part 32)
GUARDS = {"link_share": 0.02, "pixel_auc": 0.03, "stroke_auc": 0.03, "struct_auc": 0.03, "regions": 0.05}
BROKEN = 100.0  # added to a guard-broken read's key, so best.pt never follows it


def ref_metrics(out):
    """the step-0 read of a run (OUT/metrics.jsonl's first untagged line), None before it"""
    try:
        with open(f"{out}/metrics.jsonl") as f:
            return next((json.loads(l)["metrics"] for l in f if l.strip() and not json.loads(l).get("tag")), None)
    except FileNotFoundError:
        return None


def broken(m, ref):
    """-> the guards m breaks against ref"""
    out = [k for k in ("pixel_auc", "stroke_auc", "struct_auc") if k in m and k in ref and m[k] - ref[k] > GUARDS[k]]
    if abs(m["link_share"] - ref["link_share"]) > GUARDS["link_share"]:
        out.append("link_share")
    if "regions" in m and "regions" in ref and m["regions"] < ref["regions"] * (1 - GUARDS["regions"]):
        out.append("regions")
    return out


def guarded(A, B, bench, judges, spec, out, seeds, ref=None):
    """the multi-seed guarded read (todo/214): A read on each seed, the metrics averaged; key `guarded` is the mean
    dino_fd32, plus BROKEN when a guard against ref (the run's step-0 read) breaks. ref None: this read is the ref"""
    outs = [evaluate(A, B, bench, judges, dataclasses.replace(spec, seed=s), f"{out}_s{s}") for s in seeds]
    m = {k: float(np.mean([o.metrics[k] for o in outs])) for k in outs[0].metrics if not isinstance(outs[0].metrics[k], str)}
    d = [o.metrics["dino_fd32"] for o in outs]
    m["dino_se"] = float(np.std(d, ddof=1) / len(d) ** 0.5) if len(d) > 1 else 0.0  # the mean's standard error
    bad = broken(m, ref) if ref else []
    m["guarded"] = m["dino_fd32"] + (BROKEN if bad else 0.0)
    m["guards"] = ",".join(bad) or "ok"
    return dataclasses.replace(outs[0], metrics=m, key="guarded")


def line(m):
    keys = ("dino_fd32", "clip_fd32", "struct_auc", "stroke_auc", "stat_gap", "lone1", "clip_probe", "dino_probe", "clip_probe_g", "dino_probe_g",
            "colour_auc", "pixel_auc", "bce50", "ce50")
    return "  ".join(f"{k} {m[k]:.4f}" if k in ("lone1", "bce50", "ce50") else f"{k} {m[k]:.3f}" for k in keys if k in m) + \
        f"  (links {m['link_share']:.3f} / {m['link_lone']:.4f}, real {m['real_share']:.3f} / {m['real_lone']:.4f})" + \
        (f"  regions {m['regions']:.1f} / real {m['real_regions']:.1f}" if "regions" in m else "") + \
        (f"  [guards {m['guards']}, dino se {m['dino_se']:.3f}]" if "guards" in m else "")


def _set(spec, kv):
    """'a.temp=0.9' -> a Spec with that field replaced, cast to the default's type ('+' separates a tuple)"""
    path, val = kv.split("=", 1)
    *outer, f = path.split(".")
    obj = getattr(spec, outer[0]) if outer else spec
    t = type(getattr(obj, f))
    val = tuple(x for x in val.split("+") if x) if t is tuple else (val in ("1", "true", "True")) if t is bool else t(val)
    new = dataclasses.replace(obj, **{f: val})
    return dataclasses.replace(spec, **{outer[0]: new}) if outer else new


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("a"), ap.add_argument("b")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--bench", default=BENCH)
    ap.add_argument("--out", help="the dir the eval dirs go in (default: evals/ beside A's checkpoint)")
    args = ap.parse_args()
    import torch
    from pad.gen.judges import Judges
    torch.set_float32_matmul_precision("high")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    spec = Spec()
    for kv in args.set:
        spec = _set(spec, kv)
    bench = load_bench(dev, args.bench)
    if args.a == "real":
        spec = dataclasses.replace(spec, oracle=True)
    A, sa = load_net(args.a, dev) if args.a != "real" else (None, "real")
    B, sb = load_net(args.b, dev)
    J = Judges(bench["reals"], dev, real_f=bench["real_f"])
    root = args.out or f"{os.path.dirname(args.a if A is not None else args.b)}/evals"
    rows = []
    for s in (int(x) for x in args.seeds.split(",")):
        sp = dataclasses.replace(spec, seed=s)
        a_id = [os.path.abspath(args.a), sa] if A is not None else "real"
        out = f"{root}/{sa if A is not None else sb}_{key(sp, a_id, [os.path.abspath(args.b), sb], args.bench)}"
        if os.path.exists(f"{out}/metrics.json"):
            m = json.load(open(f"{out}/metrics.json"))
            print(f"seed {s} (cached {out})")
        else:
            os.makedirs(out, exist_ok=True)
            with open(f"{out}/spec.json", "w") as f:
                json.dump({"spec": dataclasses.asdict(sp), "a": [args.a, sa], "b": [args.b, sb], "bench": args.bench}, f, indent=1)
            m = evaluate(A, B, bench, J, sp, out).metrics
            print(f"seed {s} -> {out}")
        print("  " + line(m), flush=True)
        rows.append(m)
    if len(rows) > 1:
        print("mean  " + line({k: float(np.mean([r[k] for r in rows])) for k in rows[0] if not isinstance(rows[0][k], str)}))


if __name__ == "__main__":
    main()
