# The coarse code of every cached plan window (todo/215, owner 2026-12-09: the code's prior sees all the chain drew), so
# the AR prior (prior_ar.py) can learn the code after the plan and palette. Per cached window, rebuilt with the exact
# crop plan_cache drew, as cond_cache.py does (same rng and canvas calls, checked against the cached plan's outside
# cells); the code is the arch.cq A's full code on it, stored as FSQ level indices 0..cql-1.
#   CQ_A=scratchpad/cq3/best.pt <plan_cache.sh's env> [DEV=cpu LIMIT=1] .venv/bin/python probes/palette/code_cache.py
import glob, os, re, sys, time
import numpy as np
import torch

os.environ.setdefault("LINKS", "1")
sys.path[:0] = [".", "scratchpad", "probes/palette"]
import l4_ar as L4
from mdm import OUTT, PK, G
from cond_cache import SETS, LIMIT

DEV = os.environ.get("DEV", "cuda")


def main():
    from pad.gen.edgecol import eval as E
    A, step = E.load_net(os.environ["CQ_A"], DEV)
    a = A.arch
    assert a.cq, "an arch.cq A"
    tag = os.environ.get("CODE_TAG", "code")
    maps = L4.load("cpu")[0]
    for spec in SETS.split(","):
        d, seed = spec.rsplit(":", 1)
        out = f"{d}_{tag}"
        os.makedirs(out, exist_ok=True)
        for f in sorted(glob.glob(f"{d}/part_*.npz"))[:LIMIT or None]:
            p = int(re.search(r"part_(\d+)", f)[1])
            path = f"{out}/part_{p:04d}.npz"
            if os.path.exists(path):
                continue
            z, t0 = np.load(f), time.time()
            idx, rng = z["idx"], np.random.default_rng(p + 1000003 * int(seed))
            codes = []
            for i in range(0, len(idx), 16):  # plan_cache's chunks, so its rng draws repeat exactly
                tk, ins, _, _ = L4.canvas([maps[j] for j in idx[i:i + 16]], rng, True)
                tk, ins = torch.from_numpy(tk), torch.from_numpy(ins)
                pl = torch.from_numpy(z["plan"][i:i + 16].astype(np.int64))
                assert ((torch.nn.functional.avg_pool2d(ins[:, None].float(), G // 16)[:, 0] > 0.5) == (pl != PK)).all(), f"{f}: crop differs"
                m = torch.where(ins, tk, OUTT).to(DEV)
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=DEV == "cuda"):
                    q = A.code(m, torch.full((len(m),), a.cq, device=DEV))[..., :a.cq]
                codes.append((q.float() * ((a.cql - 1) / 2) + (a.cql - 1) / 2).round().to(torch.int8).cpu().numpy())
            np.savez(path + ".tmp.npz", idx=idx, code=np.concatenate(codes), a=os.environ["CQ_A"], step=step)
            os.replace(path + ".tmp.npz", path)
            print(f"{path}: {len(idx)} windows, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
