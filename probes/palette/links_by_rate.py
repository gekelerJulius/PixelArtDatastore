# Stage A's loss by masking rate, on held-out vs train windows: where is it worst (almost everything masked?) and does held-out
# sit above train (overfit)? Same BCE as links_mdm3.loss, rate fixed per column.
# CPU: DEV=cpu N=256 CKPT_A=scratchpad/cpu_an/A.pt DIAG_OUT=... scratchpad/rate.sh
import json, os, sys
import numpy as np
import torch

os.environ.setdefault("LINKS", "1")
sys.path[:0] = [".", "scratchpad", "probes/palette"]
import mdm_diag, links_mdm3 as L3
from links_mismatch import load

RATES = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.98, 1.0]
REP = int(os.environ.get("REP", "3"))


def main():
    A = load(L3.LinkNet(), os.environ["CKPT_A"])
    held, train, _ = mdm_diag.data()
    res = {}
    for name, bs in (("held", held), ("train", train)):
        for r in RATES:
            g = torch.Generator(device=mdm_diag.DEV).manual_seed(5)
            v = [float(L3.loss(A, m, pl, g=g, rate=r, nmax=10 ** 9)) for _ in range(REP) for m, pv, pl in bs]
            res[f"{name}@{r}"] = float(np.mean(v))
        print(name, "  ".join(f"{r}:{res[f'{name}@{r}']:.4f}" for r in RATES), flush=True)
    d = os.environ.get("DIAG_OUT", "scratchpad/cpu_an"); os.makedirs(d, exist_ok=True)
    json.dump(res, open(f"{d}/links_by_rate.json", "w"), indent=1)


if __name__ == "__main__":
    main()
