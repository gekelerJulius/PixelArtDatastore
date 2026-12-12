"""todo/192: palette_ar at several sampling temperatures on the first H (1,000) of its held-out rows, from last.pt. CPU, from the repo root:
  taskset -c 8-19 nice -n 19 env -u PYTHONPATH PYTHONPATH=.:probes CUDA_VISIBLE_DEVICES= .venv/bin/python probes/palette_temp.py"""
import os
import numpy as np, torch
import palette_complete as pc, palette_ar as pa
from pad.gen import colour, evaluate as ge
CLIP = os.environ.get("CLIP") == "1"
torch.set_num_threads(4)
pal, n, v = pc.load()
perm = np.random.default_rng(0).permutation(len(pal)); te, tr = perm[:pc.HOLD], perm[pc.HOLD:]
vt = torch.from_numpy(v.astype(np.float32)); vt = vt / vt.norm(dim=1, keepdim=True)
erng = np.random.default_rng(1); eks = np.array([erng.integers(0, n[i]) for i in te])
eg, egm, em, emm, enq = pc.split(pal[te], n[te], np.random.default_rng(2), eks)
H = int(os.environ.get("H", "1000"))
TEMPS = [float(t) for t in os.environ.get("TEMPS", "1.0,0.85,0.7,0.5,0.3").split(",")]
te, eks, eg, em, enq = te[:H], eks[:H], eg[:H], em[:H], enq[:H]
nbr = tr[(vt[te] @ vt[tr].T).topk(pa.NBR, 1).indices.numpy()]
near = lambda c, nb: np.min([pc.matched(c, torch.from_numpy(pal[nb[:, j]]), enq, n[nb[:, j]]).numpy() for j in range(pa.NBR)], 0)
net = pa.AR(); net.load_state_dict(torch.load("scratchpad/palette_ar/last.pt")["net"]); net.eval()
ek, en = torch.from_numpy(eks), torch.from_numpy(n[te])
mask = torch.arange(pc.NMAX)[None] < enq[:, None]
print("true: chroma %.4f plausible %.4f" % (float((em[..., 1:].norm(dim=-1) * mask).sum() / mask.sum()), near(em, nbr).mean()), flush=True)
st = ge.palette_stats(torch.from_numpy(pal[te]), n[te]).mean(0)
print(f"true whole palette: near-dup {st[0]:.3f}  L range {st[1]:.3f}  chroma {st[2]:.4f}", flush=True)
for T in TEMPS:
    torch.manual_seed(0)
    d = torch.cat([net.sample(vt[te][i:i + 500], eg[i:i + 500], ek[i:i + 500], en[i:i + 500], temp=T) for i in range(0, H, 500)])
    if CLIP:  # project every drawn colour to the sRGB colour it would be shown as
        d = colour.oklab(colour.from_oklab(d))
    c = torch.zeros_like(d)
    for j in range(H):
        c[j, :int(enq[j])] = d[j, int(ek[j]):int(en[j])]
    ch = float((c[..., 1:].norm(dim=-1) * mask).sum() / mask.sum())
    print(f"T {T}: matched {pc.matched(c, em, enq).numpy().mean():.4f}  plausible {near(c, nbr).mean():.4f} | other caption {near(c, np.roll(nbr, 1, 0)).mean():.4f}"
          f"  chroma {ch:.4f}  out of gamut {ge.out_of_gamut(c[mask]):.3f}", flush=True)
    full = eg.clone()  # given + drawn, the palette a draw would use
    for j in range(H):
        full[j, int(ek[j]):int(en[j])] = d[j, int(ek[j]):int(en[j])]
    st = ge.palette_stats(full, n[te]).mean(0)
    print(f"   whole palette: near-dup {st[0]:.3f}  L range {st[1]:.3f}  chroma {st[2]:.4f}", flush=True)
