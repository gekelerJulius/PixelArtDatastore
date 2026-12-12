# Where pad.gen.edgecol's A draw leaves the old one on the card (ecparity, 2026-11-22: links differ, CPU goldens equal):
# A 45852 on the first 64 bench windows, the old ladder draw (link_ladder.draw_kept, KEEP 0, sq) and draw_a, each twice
# (is either deterministic?), and the two nets' logits on one shared mid-draw state under bf16 autocast.
# usage (queue_mapT1.sh's E A R env): python probes/palette/edgecol_card_diff.py [steps]
import os
import sys

import torch

sys.path[:0] = [".", "scratchpad", os.path.dirname(os.path.abspath(__file__))]
import link_ladder as LL  # noqa: E402
from links_reg import make_net  # noqa: E402
from pad.gen.edgecol import draw as D  # noqa: E402
from pad.gen.edgecol import nets as N  # noqa: E402
from pad.gen.edgecol.eval import load_bench, load_net  # noqa: E402

dev, steps = "cuda", int(sys.argv[1]) if len(sys.argv) > 1 else 64
torch.set_float32_matmul_precision("high")
P = "scratchpad/linksrp3/best.pt"
new, _ = load_net(P, dev)
old = make_net().to(dev).eval()
old.load_state_dict(N.ema_weights(torch.load(P, map_location=dev, weights_only=False)))
b = load_bench(dev)
m, pl = b["btk"][:64], b["bpl"][:64]
d = D.ADraw(steps=steps)
o1, o2 = (LL.draw_kept(old, m, pl, steps=steps, seed=0) for _ in range(2))
n1, n2 = (D.draw_a(new, m, pl, d, seed=0) for _ in range(2))
v = N.valid(m, 4)
f = lambda x, y: int(((x != y) & v).sum())  # noqa: E731
print(f"{steps} steps, {int(v.sum())} valid links: old/old {f(o1, o2)}  new/new {f(n1, n2)}  old/new {f(o1, n1)}")
# one mid-draw state: half the links known (real), every hidden one asked, soft from a first pass
g = torch.Generator(dev).manual_seed(5)
kn = (v & (torch.rand(v.shape, generator=g, device=dev) < 0.5)).float()
lk, ins, cnt = N.alinks(m, 4) * kn, m != N.OUTT, N.ncol(m)
at = (v & (kn == 0)).any(-1).nonzero()
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    so, sn = (net(lk, kn, ins, pl, at, None, cnt).float() for net in (old, new))
    print(f"no soft: logits equal {torch.equal(so, sn)}, max |diff| {float((so - sn).abs().max()):.3g}")
    soft = torch.zeros_like(lk)
    soft[at[:, 0], at[:, 1], at[:, 2]] = so.sigmoid() * (1 - kn[at[:, 0], at[:, 1], at[:, 2]])
    lo_, ln_ = (net(lk, kn, ins, pl, at, soft, cnt).float() for net in (old, new))
    print(f"soft: logits equal {torch.equal(lo_, ln_)}, max |diff| {float((lo_ - ln_).abs().max()):.3g}")
    fo = old.stem.feat
    fn = N.regfeat(lk, kn, ins, N.valid(torch.where(ins, 0, N.OUTT), 4))
    print(f"regfeat equal {torch.equal(fo.float(), fn.float())}")
