# KEEP4 check: random weights, 8x8-cell crops at odd and even offsets, part of the scene outside; every whole 2x2 block
# inside the crop must give back its 4 px parent as blocks4 counts it (argmax over inside cells, ties to the lower slot)
import os, sys
os.environ["KEEP4"] = "1"
sys.path[:0] = [".", os.path.dirname(os.path.abspath(__file__))]
import torch
import l2_ar as L2
import l4_ar as L4
import tok as T
L2.G2 = G = 8
torch.manual_seed(0)
n = 6
m = L2.net().eval()
t4 = torch.randint(0, T.NT, (n, 64, 64))
t4[:, :, 40:] = L4.OUTT
yx = torch.tensor([[0, 0], [1, 1], [3, 0], [0, 5], [7, 33], [11, 37]])
fl = torch.ones(n, G, G, dtype=torch.bool)
fl[4:, :, 5:] = False  # cells outside the scene, where t4 is OUTT (x >= 80 cells)
for j in range(4, 6):
    fl[j] = ((yx[j, 1] + torch.arange(G)) < 80)[None, :]
pv = torch.rand(n, T.NT, 4); pv[..., 0] = 1
with torch.no_grad():
    cells = m.sample(fl, torch.zeros(n, 1152), torch.zeros(n, 64, 1152), pv, torch.zeros(n), torch.zeros(n, 7), t4, yx, 1.0, 0)
a = cells[..., 0]
bad = tot = 0
for j in range(n):
    y0, x0 = yx[j].tolist()
    for r in range(G):
        for k in range(G):
            if (y0 + r) % 2 or (x0 + k) % 2 or r + 1 >= G or k + 1 >= G:
                continue
            P = int(t4[j, (y0 + r) // 2, (x0 + k) // 2])
            f = fl[j, r:r + 2, k:k + 2]
            if P == L4.OUTT or not f.any():
                continue
            cnt = torch.bincount(a[j, r:r + 2, k:k + 2][f], minlength=T.NT)
            tot += 1
            bad += int(cnt.argmax()) != P
print(f"KEEP4: {bad} of {tot} whole blocks lost their parent")
assert tot > 50 and bad == 0
os.environ["KEEP4"] = "0"
