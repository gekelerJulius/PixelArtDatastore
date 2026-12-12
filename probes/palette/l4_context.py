"""How far back does L4 look? Held-out CE of the EMA weights with full causal attention against attention cut to the
last W tokens (64 = one row of 4 px blocks). If cutting to a few rows costs little, the model is a local texture model
and cannot place objects, whatever it is conditioned on (review 2026-11-15, 8-any-vs-raster/03).
Unconditional path (caption, nouns, cluster and vector dropped), as cfg's second half; v1's held-out split.
  taskset -c 8-19 env CUDA_VISIBLE_DEVICES= <l4 env> python probes/palette/l4_context.py CKPT [N]"""
import os, sys
import numpy as np
sys.path.insert(0, "scratchpad")
import torch
import l4_ar as A
F, N, T = A.F, A.N, A.T

ck, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 32
D2 = os.environ["DATA2"]
ix, blob = np.load(f"{D2}/index.npy"), np.memmap(f"{D2}/maps.bin", np.uint8, "r")
import zlib
mp = lambda i: np.frombuffer(zlib.decompress(blob[ix[i][0]:ix[i][0] + ix[i][1]]), np.uint8).reshape(ix[i][2], ix[i][3])
n1 = int(np.load(f"{D2}/n_v1.npy"))
ev = np.random.default_rng(0).permutation(n1)[:n]  # the trainer's held-out rows
pals = np.load(f"{D2}/pals.npy", mmap_mode="r")
tk, ins, geo = F.canvas([mp(i) for i in ev], np.random.default_rng(1), False)
taste = F.taste(np.load(f"{D2}/taste.npy"))[ev]
tk, ins = torch.from_numpy(tk), torch.from_numpy(ins)
tok, fl = A.blocks4(N.two(tk, 2), ins[:, ::2, ::2].contiguous())
geo = torch.from_numpy(np.concatenate([geo, taste[:, None]], 1))
pv = torch.from_numpy(pals[ev].astype(np.float32))

m = A.net().eval()
m.load_state_dict(torch.load(ck, map_location="cpu")["ema"])
S = A.G4 * A.G4
sdpa = torch.nn.functional.scaled_dot_product_attention
W = [None]


def banded(q, k, v, attn_mask=None, is_causal=False, **kw):
    if is_causal and W[0]:
        i = torch.arange(S)
        return sdpa(q, k, v, attn_mask=(i[None] <= i[:, None]) & (i[:, None] - i[None] < W[0]))
    return sdpa(q, k, v, attn_mask=attn_mask, is_causal=is_causal, **kw)


torch.nn.functional.scaled_dot_product_attention = banded
t = tok.flatten(1)
up = torch.cat([t.new_full((len(t), A.G4), -2), t[:, :-A.G4]], 1)
left = torch.cat([t.new_full((len(t), 1), -2), t[:, :-1]], 1)
new = (t != up) & (t != left) & fl.flatten(1)  # a block that copies neither its left nor its upper neighbour
z = torch.zeros(n)
print(f"{n} held-out windows, {int(fl.sum())} inside blocks, {float(new.sum() / fl.sum()):.1%} copy neither neighbour")
for w in (None, 4096, 1024, 256, 128, 64, 16):
    W[0] = w
    ls = []
    with torch.no_grad():
        for k in range(0, n, 8):
            s = slice(k, k + 8)
            lo = m(tok[s], fl[s], torch.zeros(len(ev[s]), 1152), torch.zeros(len(ev[s]), 1, 1152), pv[s], z[s], geo[s])
            ls.append(torch.nn.functional.cross_entropy(lo.flatten(0, 1), t[s].flatten().clamp(max=T.NT - 1), reduction="none").view(len(ev[s]), -1))
    l = torch.cat(ls)
    print(f"window {w or 'full':>5}  ce {float(l[fl.flatten(1)].mean()):.4f}  on new blocks {float(l[new].mean()):.4f}", flush=True)
