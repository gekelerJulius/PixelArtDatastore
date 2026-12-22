# Freezes the 64 px bench and the held windows exactly as links_mdm6.train builds them (run under the queue scripts'
# env), so pad/gen/edgecol's eval reads one file instead of re-running the l2_ar / g10e_flow / g10_flow setup chain.
# On the card: the plans are bf16 DINO argmaxes, and only the card's numerics give the plans every old eval drew with.
#   saved: btk, bins, bpv, bpl (the bench's real tokens, inside, palettes, plans), own (fill palettes), reals, real_f
#   (structure feats), held: 4 x (tokens, plans) at 64 windows (the held BCE), held_raw: their (tk, ins, pv) so a port of
#   plan() can be checked against held's plans.
import os
import sys

import numpy as np
import torch
from torch import nn

os.environ.setdefault("LINKS", "1")
sys.path[:0] = [".", "scratchpad", "probes/palette"]
from mdm import OUTT, PK, G  # noqa: E402


def main(out):
    import json, pickle
    import l4_ar as L4, l2_ar as L2
    import g10e_flow as F
    import tok as T
    from pad.gen.colour import from_oklab
    torch.set_float32_matmul_precision("high")
    dev = "cuda"
    maps, n1, ids, TASTE, PARTS, PV, tr2 = L4.load(dev)
    perm = np.random.default_rng(0).permutation(n1)
    ev = perm[:max(n1 // 100, 64)]
    dino = F.Dino(dev)
    KC = nn.functional.normalize(torch.from_numpy(np.load(os.environ["PLAN_K"])).float().to(dev), dim=-1)

    def plan(tk, ins, pv):
        lab = pv[torch.arange(len(tk), device=dev)[:, None, None], tk.clamp(max=OUTT - 1)]
        im = torch.where(ins[..., None], (from_oklab(lab) + 1) / 2, 0.5).permute(0, 3, 1, 2)
        c = (nn.functional.normalize(dino(im).float(), dim=-1) @ KC.T).argmax(-1).view(-1, 16, 16)
        return torch.where(nn.functional.avg_pool2d(ins[:, None].float(), G // 16)[:, 0] > 0.5, c, PK)

    rh = np.random.default_rng(1)
    held, raw = [], []
    for i in range(0, 256, 64):
        idx = ev[i:i + 64]
        tk, ins, _, _ = L4.canvas([maps[j] for j in idx], rh, True)
        tk, ins = torch.from_numpy(tk).to(dev), torch.from_numpy(ins).to(dev)
        pv = PV[idx][..., 1:].float()
        held.append((torch.where(ins, tk, OUTT).cpu(), plan(tk, ins, pv).cpu()))
        raw.append((tk.cpu(), ins.cpu(), pv.cpu()))
    b, _ = L2.bench(dev)
    reals = [np.asarray(v.convert("RGB") if hasattr(v, "convert") else v)[..., :3] for v in b["real"]]
    data_ = {r_[0]: r_[1] for r_ in pickle.load(open(f"{F.G.BENCH}/data.pkl", "rb"))}
    btk = np.full((len(reals), G, G), OUTT, np.int64)
    for j, i in enumerate(json.load(open(F.G.BENCH_IDS))):
        h, w = data_[i].shape[:2]
        ch, cw = min(h, G) // 2 * 2, min(w, G) // 2 * 2
        y, x = (h - ch) // 2, (w - cw) // 2
        btk[j, :ch, :cw] = T.tokens(np.ascontiguousarray(data_[i][..., :3]))[0][y:y + ch, x:x + cw]
    del data_
    bins = b["ins"].repeat_interleave(2, 1).repeat_interleave(2, 2)
    btk = torch.where(bins, torch.from_numpy(btk).to(dev), OUTT)
    bpv = b["pv"][..., 1:].float()
    bpl = torch.cat([plan(btk[i:i + 64], bins[i:i + 64], bpv[i:i + 64]) for i in range(0, len(btk), 64)])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({"btk": btk.cpu(), "bins": bins.cpu(), "bpv": bpv.cpu(), "bpl": bpl.cpu(), "own": b["own"], "reals": reals,
                "real_f": b["real_f"], "held": held, "held_raw": raw, "ids": json.load(open(F.G.BENCH_IDS)),
                "env": {k: os.environ.get(k) for k in ("BENCH", "DATA2", "PLAN_K", "SRC", "WIN", "CROP", "PK")}}, out)
    print(f"froze {len(reals)} bench windows and {len(held)} held batches to {out}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
