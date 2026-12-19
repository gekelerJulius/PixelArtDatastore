"""Why does B draw better at T 0.3 than at 1.0 (btemp2, 2026-12-09)? Two reads that split the theories.
1. Calibration: B's CE on the real colours of hidden regions, teacher-forced on real links as trained (merge, cut 0.5),
   with each window's colours known outside the hidden share, at logits / T. If the CE is lowest near T 1, B's
   probabilities are calibrated where it was trained, and cooling's gain is a draw-time effect, not a too-flat B.
2. The draw: B paints the bench's real links (16 steps, merge), at each T: pixel-weighted accuracy against the real
   colour, the share painted in a window's rare colours (under 0.5 %) against the real share, and distinct colours a
   window against the real count; also the tail cuts of todo/216 (min-p, the share bias).

taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.palette.b_temp_calib B.pt [n] [parts]
parts: 1 the CE, 2 the draw, 3 both"""
import dataclasses
import sys

TEMPS = (1.0, 0.8, 0.5, 0.3, 0.1)
RATES = (0.3, 0.7, 0.95)


class Cooled:
    """B's logits / t; b_loss reads net.arch"""
    def __init__(s, net, t):
        s.net, s.t, s.arch = net, t, net.arch

    def __call__(s, *a, **k):
        return s.net(*a, **k) / s.t


def main(path, n=512, parts=3):
    import torch
    from pad.gen.edgecol import draw as D, nets as N
    from pad.gen.edgecol.eval import load_bench, load_net
    torch.set_num_threads(12)
    bench = load_bench("cpu")
    btk, bins, bpv, bpl = (bench[k][:n] for k in ("btk", "bins", "bpv", "bpl"))
    B = load_net(path, "cpu")[0]
    print(path, f"{len(btk)} windows")
    with torch.no_grad():
      if parts & 1:
        print("1. teacher-forced CE (nats a region) by hidden share and T")
        print("   rate " + " ".join(f"{t:>6}" for t in TEMPS))
        for r in RATES:
            ce = []
            for t in TEMPS:
                tot = 0.0
                for i in range(0, len(btk), 64):
                    g = torch.Generator().manual_seed(i)
                    torch.manual_seed(i)  # nets' region features draw random ids from the global RNG
                    tot += float(N.b_loss(Cooled(B, t), btk[i:i + 64], bpv[i:i + 64], bpl[i:i + 64], g, rate=r,
                                          cut=0.5)) * len(btk[i:i + 64])
                ce.append(tot / len(btk))
            print(f"   {r:4.2f} " + " ".join(f"{v:6.3f}" for v in ce), flush=True)
      if parts & 2:
        print("2. B's draw on real links, merge on")
        lk = N.alinks(btk, 4).float()
        allow = N.colstats(btk)
        sh = N.shares(btk)
        rare_real = float((sh * ((sh > 0) & (sh < 0.005))).sum(1).mean())
        ncol_real = float((sh > 0).sum(1).float().mean())
        print(f"   real: rare share {rare_real:.4f}, colours a window {ncol_real:.2f}")
        arms = [(f"T {t:4.2f}", {"temp": t}) for t in TEMPS] + [
            ("min-p 0.2", {"minp": 0.2}), ("min-p 0.4", {"minp": 0.4}), ("T 0.3 + share 1", {"temp": 0.3, "share": 1.0}),
            ("T 0.3 + revise 0.1", {"temp": 0.3, "revise": 0.1})]
        for name, k in arms:
            d = dataclasses.replace(D.BDraw(), merge=True, **k)
            torch.manual_seed(0)
            dm = torch.cat([D.draw_b(B, bpv[i:i + 64], bins[i:i + 64], allow[i:i + 64], bpl[i:i + 64], lk[i:i + 64],
                                     d, seed=i) for i in range(0, len(btk), 64)])
            ins = bins
            acc = float((dm[ins] == btk[ins]).float().mean())
            ds = N.shares(torch.where(ins, dm, N.OUTT))
            rare = float((ds * ((sh > 0) & (sh < 0.005))).sum(1).mean())
            ncol = float((ds > 0).sum(1).float().mean())
            print(f"   {name}: pixel acc {acc:.3f}, rare share {rare:.4f}, colours a window {ncol:.2f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:]))
