"""Is the reward head adversarial in pixel space? (todo/186, 2026-11-08). On 8 sduo4_h2g bench draws: a step along
grad r at RMS 2/255 and 8/255 (raw, its 4x4 low-pass, and an EOT mean over 0-2 px rolls), read raw and after
student_swap.finish. Both are against r of the unperturbed raw draw, so "fin" is an upper bound on what survives the
finish. The EOT rolls were unseeded in the cited run. CPU: CUDA_VISIBLE_DEVICES= env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/head_adversarial.py"""
import json, numpy as np, torch, torch.nn.functional as F
from pad.gen import reward
from probes import student_swap as sw
caps = [p[0] for p in json.load(open("scratchpad/scene128/prompts.json"))]
z = np.load("scratchpad/student_bench/sduo4_h2g/samples.npz", allow_pickle=True)
E = torch.from_numpy(reward.text(caps)); f = reward.Feats("cpu")
h = reward._head()(); h.load_state_dict(torch.load("scratchpad/eam_reward/head_fakes_sduo4h2.pt")["head"]); h.requires_grad_(False)
def r(x, e):  # x (3,H,W) in [-1,1]
    s, d = f([x.clamp(-1, 1)]); return h(s, d, e[None])[0]
rows = []
for i in [1, 2, 3, 5, 8, 13, 21, 34]:
    cap, e = caps[int(z["jobs"][i][0])], E[int(z["jobs"][i][0])]
    x = torch.from_numpy(np.ascontiguousarray(z["student"][i][..., :3])).permute(2, 0, 1).float() / 127.5 - 1
    x.requires_grad_(); r0 = r(x, e); g, = torch.autograd.grad(r0, x); x = x.detach()
    lo = F.interpolate(F.avg_pool2d(g[None], 4), scale_factor=4, mode="nearest")[0]
    hf = 1 - (lo ** 2).sum() / (g ** 2).sum()
    gs = []
    for k in range(6):  # EOT: the gradient averaged over random 0-2 px rolls, read back in place
        dy, dx = np.random.randint(-2, 3, 2); xr = torch.roll(x, (int(dy), int(dx)), (1, 2)).requires_grad_()
        gk, = torch.autograd.grad(r(xr, e), xr); gs.append(torch.roll(gk, (-int(dy), -int(dx)), (1, 2)))
    G = {"raw": g, "lo4": lo, "eot": torch.stack(gs).mean(0)}
    out = [float(r0.detach()), float(hf)]
    for nm, gg in G.items():
      for a in (2, 8):
        d = gg / gg.pow(2).mean().sqrt() * a / 127.5
        xa = (x + d).clamp(-1, 1)
        u8 = ((xa + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
        fin = torch.from_numpy(sw.finish([u8], [cap], "cpu")[0][..., :3].astype(np.float32)).permute(2, 0, 1) / 127.5 - 1
        with torch.no_grad():
            out += [float(r(xa, e)), float(r(fin, e))]
    rows.append(out); print(i, " ".join(f"{v:7.3f}" for v in out), flush=True)
a = np.array(rows); d = a[:, 2:] - a[:, :1]
print("r0 %.2f hf %.2f" % (a[:, 0].mean(), a[:, 1].mean()))
for j, nm in enumerate(["raw", "lo4", "eot"]):
    print(nm, "  2/255 raw %+.2f fin %+.2f   8/255 raw %+.2f fin %+.2f" % tuple(d[:, 4 * j + q].mean() for q in range(4)))
