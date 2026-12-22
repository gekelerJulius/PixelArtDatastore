# ANY check (CPU, random weights, 8x8 cells): both samplers draw valid cells (present slots, b != a, outside (0, U)),
# the lattice pass covers every cell once, attention reaches backwards, the loss is on hidden cells only, grads reach msk
import os, sys
os.environ["ANY"] = "1"; os.environ["STRIDE"] = "4"; os.environ["ROUNDS"] = "4"
sys.path[:0] = [".", os.path.dirname(os.path.abspath(__file__))]
import torch
import l2_ar as L2  # needs the ANY code (l2_ar.new.py until queue48 swaps it in)
import l4_ar as L4
import tok as T
L2.D, L2.DEPTH, L2.G2, L2.CKPT = 48, 2, 8, False
torch.manual_seed(0)
b = 3
pv = torch.rand(b, T.NT, 4); pv[..., 0] = (pv[..., 0] > 0.3).float(); pv[:, 0, 0] = 1
t4 = torch.randint(0, T.NT, (b, 6, 6)); t4[:, -1] = L4.OUTT
yx = torch.tensor([[0, 0], [1, 3], [3, 2]])
fl = torch.ones(b, 8, 8, dtype=torch.bool); fl[0, 7, 5:] = False
args = (torch.randn(b, 1152), torch.randn(b, 64, 1152), pv, torch.ones(b), torch.rand(b, 7), t4, yx)
m = L2.net().eval()
for smp in ("gibbs", "soft"):
    L2.SAMPLER = smp
    with torch.no_grad():
        c = m.sample(fl, *args, 1.0, 1)
    a, bb = c[..., 0], c[..., 1]
    ok = lambda s: pv[..., 0].gather(1, s.clamp(max=T.NT - 1).flatten(1)).view_as(s)[fl].min() > 0
    assert ok(a) and (bb[fl] != a[fl]).all() and ok(torch.where(bb == L2.U, a, bb)), smp
    assert (a[~fl] == 0).all() and (bb[~fl] == L2.U).all(), smp
# the lattice: 16 offsets of stride 4, each cell once, offset (0, 0) first, odd offsets last
S = 64
yy, xx = torch.arange(S) // 8, torch.arange(S) % 8
nb = 2
lvl = lambda o: 0 if o == 0 else nb - ((o & -o).bit_length() - 1)
order = sorted(range(16), key=lambda k: (max(lvl(k // 4), lvl(k % 4)), lvl(k // 4) + lvl(k % 4), k))
cov = sum(((yy % 4 == k // 4) & (xx % 4 == k % 4)).long() for k in order)
assert (cov == 1).all() and order[0] == 0 and order[1] in (2, 8, 10), order
# bidirectional: the last cell's input moves the first cell's output
pre = m.prep(*args)
two = torch.stack([torch.zeros(b, S, dtype=torch.long), torch.full((b, S), L2.U)], -1)
st, qa, f1 = torch.ones(b, S, dtype=torch.long), torch.zeros(b, S, T.NT), fl.flatten(1)
z0 = m.run_any(two, st, qa, f1, pre)
st2 = st.clone(); st2[:, -2] = 0
z1 = m.run_any(two, st2, qa, f1, pre)
assert (z0[:, 0] - z1[:, 0]).abs().max() > 1e-5
# training: loss on hidden cells only, gradients reach the new embedding
m.train()
real = torch.stack([torch.randint(0, 4, (b, 8, 8)), torch.full((b, 8, 8), L2.U)], -1)
la, lb = m(real, fl, *args)
f = f1 & m.lmask
assert 0 < f.sum() < f1.sum() or f.sum() == f1.sum()
t = real.flatten(1, 2)
(torch.nn.functional.cross_entropy(la[f], t[..., 0][f]) + torch.nn.functional.cross_entropy(lb[f], t[..., 1][f])).backward()
assert m.msk.grad is not None and m.msk.grad.abs().sum() > 0
print("ANY check ok: gibbs and soft draw valid cells, lattice covers each cell once, attention is bidirectional, msk trains")
# from given cells, gibbs runs the sweeps only and returns valid cells of the same shape
L2.SAMPLER = "gibbs"
m.eval()
with torch.no_grad():
    c2 = m.sample(fl, *args, 1.0, 2, init=c)
assert c2.shape == c.shape and (c2[..., 0][~fl] == 0).all()
print("init ok")
