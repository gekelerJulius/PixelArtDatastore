"""The teacher's bias per t: how much of Iris-LoRA's held-out x0 error is the irreducible part a real target
carries anyway, which sets the student's distillation weight per t (current-recipe.md, "the teacher's weight
per t is measured"; student-architecture.md's kill-gate 3).

The student lives on the native grid and Iris on its K x NEAREST display. The bridge is exact: Iris's display
noise eps_d pooled K x K and scaled by K is unit native noise eps_n, and avg_pool of Iris's x_t at its t' is the
student's x_t at t of equal SNR, t'/(1-t') = K t/(1-t). So per student t on the held-out scenes:

  L_T  = mean over native pixels of (avg_pool(x0_Iris) - x0)^2
  V    = the posterior variance a real target carries whatever the model learned, E tr Cov[x0 | x_t] per pixel,
         from Tweedie's second-order identity on the teacher's own denoiser D: Cov = t^2 / (1-t) dD/dx_t, the
         trace by a Rademacher probe and a central difference (Hutchinson). DELTAS are two step sizes, so a bf16
         noise floor (the small one blows up) or curvature (the big one shrinks) shows as disagreement.
  w(t) = V / L_T, capped at 1: the mixing weight of Iris's x0 into the target that minimises the target's error
         against the posterior mean, (1-w)^2 V + w^2 B with B = L_T - V the teacher's bias (L_T = B + V, since
         x0 - E[x0 | x_t] is uncorrelated with anything computed from x_t). A student whose own held-out loss
         at t is under L_T takes w = 0 there (`weight`), so the reals win wherever the domain gap is.

V_gauss is the first try, kept for the record: the Gaussian posterior variance per DFT coefficient of power S,
S t^2 / ((1-t)^2 S + t^2) (CSFlow's r, as probes/loss_bands.py), on the image's own spectrum. It came out over
L_T at every t (0.059 against 0.019 at t 0.5), so w = 1 throughout: a Wiener filter is so much worse than
Iris that it bounds nothing.

    IRIS_K=2 ./gpu-job.sh iris-teacher env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/iris_teacher.py
"""
import json
import os
import pickle
import time

import numpy as np

from probes.iris_head import K
from probes.iris_lora import TARGETS
from probes.iris_roundtrip import config, load

LORA = os.environ.get("LORA", "scratchpad/iris_scene_k2_tmu1/last.pt")  # the best scene model (T_MU 1)
BENCH = os.environ.get("BENCH", "scratchpad/scene128")  # 128 scenes no LoRA trained on (HOLD)
OUT = os.environ.get("IRIS_TEACHER_OUT", "scratchpad/iris_teacher")
TS = (0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95)
SIZES = ((0, 200), (200, 300), (300, 10_000))
DELTAS = (0.05, 0.2)  # probe step as a share of the noise's std t


def t_display(t, k=K):
    """The student's native t -> Iris's display t' of equal SNR."""
    return k * t / (1 - t + k * t)


def noise(j, i, h, w, k=K, device="cuda"):
    """-> (display eps (1, 3, kh, kw), native eps (1, 3, h, w)) for scene j at t index i, seeded so the student's
    eval reads the same draw. The native one is the display one pooled K x K times K: unit variance again."""
    import torch
    import torch.nn.functional as F
    g = torch.Generator(device).manual_seed(1000 * j + i)
    ed = torch.randn((1, 3, k * h, k * w), generator=g, device=device)
    return ed, F.avg_pool2d(ed, k) * k


def posterior_var(rgb, t):
    """Mean over native pixels of the Gaussian posterior variance of x0 given x_t, on the image's own spectrum
    radially smoothed per octave and channel (one image's |c|^2 is one draw of the power)."""
    x = rgb.astype(np.float32) / 127.5 - 1
    h, w = x.shape[:2]
    p = (np.abs(np.fft.fft2(x, axes=(0, 1), norm="ortho")) ** 2).reshape(h * w, -1)
    r = np.hypot(np.fft.fftfreq(h)[:, None] * h, np.fft.fftfreq(w)[None, :] * w).ravel()
    o = np.floor(np.log2(np.maximum(r, 0.5))).astype(int)
    s = np.zeros_like(p)
    for b in np.unique(o):
        s[o == b] = p[o == b].mean(0)
    s[0] = p[0]
    return float((s * t * t / ((1 - t) ** 2 * s + t * t)).mean())


def tweedie(den, z, t, r, rd, d):
    """Mean posterior variance per native element: t^2 / (1-t) tr(dD/dx_t) / n, the trace by the Rademacher probe
    r (native) / rd (the same probe on den's input grid) and a central difference of step d."""
    return float(t * t / (1 - t) * ((den(z + d * rd) - den(z - d * rd)) * r).mean() / (2 * d))


def weight(bias, l_s):
    """{t: L_S} from the student's eval -> {t: w}. bias is this probe's json."""
    return {t: (0.0 if l_s[t] < bias[str(t)]["L_T"] else bias[str(t)]["w"]) for t in l_s}


def main():
    import iris3b.text  # noqa: F401  (registers the encoder)
    import torch
    import torch.nn.functional as F
    from iris3b.registry import TEXT_ENCODERS
    from peft import LoraConfig, inject_adapter_in_model

    os.makedirs(OUT, exist_ok=True)
    with open(f"{BENCH}/data.pkl", "rb") as fh:
        rows = pickle.load(fh)
    cfg = config()
    enc = TEXT_ENCODERS.build(cfg.text_encoder.name, cfg.text_encoder, device="cuda")
    ys = []
    with torch.no_grad():
        for i in range(0, len(rows), 4):
            e = enc.encode([c for _, _, c in rows[i:i + 4]])
            ys += [y[m.bool()].to(torch.bfloat16).cpu() for y, m in zip(e.embeddings, e.mask)]
    del enc
    torch.cuda.empty_cache()
    model = load(cfg).requires_grad_(False)
    ck = torch.load(LORA)
    r = next(v.shape[0] for k, v in ck["lora"].items() if "lora_A" in k)
    model = inject_adapter_in_model(LoraConfig(r=r, lora_alpha=r, target_modules=TARGETS), model)
    model.load_state_dict({k: v.to(torch.bfloat16) for k, v in ck["lora"].items()}, strict=False)
    model = model.to(torch.bfloat16).eval()
    pos = [m._pos_cache for m in model.modules() if hasattr(m, "_pos_cache")]  # see iris_caption.forward
    per = []  # (side, t, L_T, V_gauss, V per delta...)
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for j, ((_, a, _), y) in enumerate(zip(rows, ys)):
            x0 = torch.from_numpy(a).cuda().permute(2, 0, 1)[None].float() / 127.5 - 1
            xd = x0.repeat_interleave(K, 2).repeat_interleave(K, 3)
            for c in pos:  # one table per scene: a rebuild is 0.3 s of CPU, and per forward it left the card idle
                c.clear()

            def den(zd, td):
                """-> the teacher's native x0 estimate, unclamped (a clamp zeroes the derivative it saturates)."""
                v = model(zd, torch.full((1,), td * 1000, device="cuda"), y[None].cuda(),
                          y_mask=torch.ones(1, len(y), dtype=torch.long, device="cuda")).x.float()
                return F.avg_pool2d(zd - td * v, K)

            for i, t in enumerate(TS):
                td = t_display(t)
                ed, _ = noise(j, i, *a.shape[:2])
                zd = (1 - td) * xd + td * ed
                xt = den(zd, td)
                g = torch.Generator("cuda").manual_seed(2 * 10 ** 6 + 1000 * j + i)
                r = torch.randint(0, 2, x0.shape, generator=g, device="cuda").float() * 2 - 1
                rd = r.repeat_interleave(K, 2).repeat_interleave(K, 3)  # pools back to r: a native step of size d
                vs = []
                for dl in DELTAS:
                    vs.append(tweedie(lambda z: den(z, td), zd, t, r, rd, dl * t))
                per.append((max(a.shape[:2]), t, float(F.mse_loss(xt.clamp(-1, 1), x0)), posterior_var(a, t), *vs))
            if j % 16 == 0:
                print(f"{j + 1}/{len(rows)} scenes {time.time() - t0:.0f}s", flush=True)

    def summary(sel):
        out = {}
        for t in TS:
            lt, vg, *vd = (float(np.mean([p[k] for p in sel if p[1] == t])) for k in range(2, 4 + len(DELTAS)))
            v = max(vd[0], 0.0)
            out[str(t)] = {"t_display": round(t_display(t), 4), "L_T": round(lt, 5), "V": round(v, 5),
                           **{f"V_d{dl}": round(x, 5) for dl, x in zip(DELTAS, vd)}, "V_gauss": round(vg, 5),
                           "bias": round(lt - v, 5), "w": round(min(1.0, v / lt), 3)}
        return out

    rep = {"lora": LORA, "k": K, "n": len(rows), **summary(per),
           "by_size": {f"{lo}-{hi}": summary([p for p in per if lo <= p[0] < hi]) for lo, hi in SIZES}}
    with open(f"{OUT}/bias.json", "w") as fh:
        json.dump(rep, fh, indent=1)
    for t in TS:
        print(t, rep[str(t)], flush=True)


if __name__ == "__main__":
    main()
