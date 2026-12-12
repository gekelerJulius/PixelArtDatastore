# Where the chain's variety goes (2026-11-14): two thirds of L4's draws land in three landscape clusters that hold
# 7% of training scenes. Each stage is fed the bench's real input in turn, so the first stage whose output collapses
# is the one losing it: real 2 px cells -> G9 alone; real 4 px layouts -> L2 -> G9; L4's own draws -> L2 -> G9.
#   CLU=1 l4_where.py <L4 ckpt>   (the card to itself, ~10 min)
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l2_ar as L2
import l4_ar as L4
import g10e_flow as F
import tok as T


def main():
    import torch
    torch.set_float32_matmul_precision("high")
    dev = "cuda"
    b, _ = L2.bench(dev)
    l2 = L2.net().to(dev).eval()
    l2.load_state_dict(torch.load(os.environ.get("L2W", "scratchpad/l4/l2_eval.pt"), map_location=dev)["ema"])
    l4 = L4.net().to(dev).eval()
    l4.load_state_dict(torch.load(sys.argv[1], map_location=dev)["ema"])
    bcl = torch.from_numpy(b["suite"].Sc[0]).long().to(dev)
    nb = len(b["ins"])

    def chain(arm, t2=0.85):
        ims = []
        with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
            for i in range(0, nb, 32):
                s = slice(i, i + 32)
                keep = torch.ones(len(b["pv"][s]), device=dev)
                if arm == "real2":
                    cells = b["two"][s]
                else:
                    if arm == "real4":
                        t4 = b["t4"][s]
                    else:
                        cl = bcl[s] if arm == "l4" else torch.full_like(bcl[s], L4.NC)
                        t4 = l4.sample(b["f4"][s], b["pooled"][s], b["words"][s], b["pv"][s], keep, b["geo"][s], 1.0, i, 3.0, cl)
                    cells = l2.sample(b["fl2"][s], b["pooled"][s], b["words"][s], b["pv"][s], keep, b["geo2"][s], t4, b["yx"][s], t2, i)
                ims += [T.fill(t_, o_) for t_, o_ in zip(L2.hop(b, cells, i), b["own"][s])]
        return ims

    arms = [(a, 0.85) for a in ("real2", "real4", "l4", "l4_nocode")]
    if len(sys.argv) > 2:  # L2's temperature on real layouts: T2S=1.0,0.7
        arms = [("real4", float(t)) for t in sys.argv[2].split(",")]
    for arm, t2 in arms:
        t0 = time.time()
        s_ = b["suite"].cheap(chain(arm, t2))[0]
        arm = f"{arm} T2 {t2}"
        print(f"{arm} {time.time() - t0:.0f} s " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                                         for k, v in s_.items() if k.startswith(("sig", "stat", "dino_fd", "cap"))), flush=True)
    print("where done", flush=True)


if __name__ == "__main__":
    main()
