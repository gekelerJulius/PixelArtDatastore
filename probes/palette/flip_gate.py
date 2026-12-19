"""Kill-gate for single-link revision chosen by A (owner 2026-12-08): A reads a 16 px cell's links hidden, in one
pass from the surround (draw_a known + init, steps 1, rec's pm). If its strongest disagreements with the cell's values
were drawing errors, they would be stronger on A's own draws than on the real links. On 8 bench windows (cell 16-32,
a 128-step sq draw, revise 0.3) they were not: top-8 disagreement 0.918 on real against 0.866 drawn, share above 0.9
1.0% against 0.3%. A one-pass guess is a blend, so it flips the real window's unpredictable detail first.

    taskset -c 8-19 env PAD_DEVICE=cpu python probes/palette/flip_gate.py [--n 8]
"""
import argparse
import sys

sys.path[:0] = ["."]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--a", default="scratchpad/hold1/best.pt")
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    import torch
    from pad.gen.edgecol import draw as D, eval as E, nets as N
    b = E.load_bench("cpu")
    A, _ = E.load_net(args.a, "cpu")
    n = args.n
    btk, bpl, bpv = b["btk"][:n], b["bpl"][:n], b["bpv"][:n]
    real, v = N.alinks(btk, A.arch.nl), N.valid(btk, A.arch.nl)
    with torch.no_grad():
        dr = D.draw_a(A, btk, bpl, D.ADraw(revise=0.3, steps=128, sched="sq"), seed=1, pv=bpv)
    hid = torch.zeros_like(v)
    hid[:, 16:32, 16:32] = True
    hid &= v
    for nm, L in (("real", real), ("drawn", dr)):
        rec = {"steps": {0}, "out": []}
        with torch.no_grad():
            D.draw_a(A, btk, bpl, D.ADraw(steps=1, revise=0.0), seed=1, pv=bpv, known=v & ~hid, init=L, rec=rec)
        pm = rec["out"][0]["pm"]
        dis = torch.where(L > 0.5, 1 - pm, pm).masked_fill(~hid, 0).flatten(1)
        t, nh = dis.topk(8, 1).values, hid.flatten(1).sum(1)
        print(f"{nm}: top8 mean {t.mean():.3f}, share > 0.5 {((dis > 0.5).sum(1) / nh).mean():.3f}, "
              f"share > 0.9 {((dis > 0.9).sum(1) / nh).mean():.4f}")


if __name__ == "__main__":
    main()
