# Best-of-k scene plans (owner end order 2026-11-21, step 3; part 18): the scene prior draws K (palette, plan) pairs per
# window and plan_scorer.py's contrastive score against the window's caption keeps one. The chain read as cold_start.py,
# whose sampler draws each candidate; BOK_K=1 is cold_start.py exactly. Env as cold_start.py plus BOK_K and
# BOK_SCORER (plan_scorer's checkpoint; its EMA is used).
import os
import runpy
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cold_start as CS  # noqa: E402
import plan_scorer as PS  # noqa: E402

K = int(os.environ.get("BOK_K", "1"))


def bok(inner):
    sc = {}

    @torch.no_grad()
    def draw(net, cells_real, geo, c, keep, temp=1.0, seed=0, **kw):
        if K == 1:
            return inner(net, cells_real, geo, c, keep, temp=temp, seed=seed, **kw)
        if "n" not in sc:
            n = PS.Scorer().to(cells_real.device).eval()
            n.load_state_dict({k[7:]: v for k, v in torch.load(os.environ["BOK_SCORER"], map_location=cells_real.device)["ema"].items()
                               if k.startswith("module.")})
            sc["n"] = n
        cand = [inner(net, cells_real, geo, c, keep, temp=temp, seed=seed * 1000 + j, **kw) for j in range(K)]
        s = torch.stack([sc["n"].score(p, q, geo.float(), c.float()).float() for p, q in cand])  # (K, b)
        best = s.argmax(0)
        print(f"best-of-{K}: score of the kept {float(s.max(0)[0].mean()):.2f}, of a random candidate {float(s.mean()):.2f}", flush=True)
        pick = lambda i: torch.stack([cd[i] for cd in cand])[best, torch.arange(len(best))]  # noqa: E731
        return pick(0), pick(1)
    return draw


if __name__ == "__main__":
    print(f"best-of-{K} over cold start: A {os.environ.get('COLD_A', 'off')}, prior {os.environ.get('COLD_P', 'off')}", flush=True)
    CS.SP.draw, CS.LL.draw_kept = bok(CS.draw_p), CS.draw_a
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "scene_read.py"), run_name="__main__")
