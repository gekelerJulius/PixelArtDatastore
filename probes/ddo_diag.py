"""Why DDO stops improving: its discriminator read by noise level and by sample set.

DDO's discriminator is d = (err_ref - err) / TAU on one shared x_t, a single-t stand-in for
log p_theta / p_ref. Three sets, each scored by the trained LoRA (LORA) against its reference (WARM):

* real: the trainer's held-out eval rows (iris_caption's first N_EVAL);
* fake: the reference's samples the round trained against (FAKES);
* own: the trained LoRA's own samples (OWN, the next round's fakes). If d were the log-ratio of the
  densities the sampler follows, its mean over the LoRA's own samples would be a KL, so >= 0.

    LORA=scratchpad/iris_scene_k2_ddo/last.pt WARM=scratchpad/iris_scene_k2_tmu1/last.pt \
    FAKES=scratchpad/ddo_scene OWN=scratchpad/ddo_scene2 MIN_SIDE=128 MAX_SIDE=512 IRIS_K=2 \
    ./gpu-job.sh ddo-diag env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/ddo_diag.py
"""
import json
import os

import numpy as np

from probes import iris_caption as ic

N = int(os.environ.get("N", "48"))
TS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
TAU = ic.DDO_TAU
OUT = os.environ.get("DDO_DIAG_OUT", "scratchpad/ddo_diag")


def sample_set(d, n):
    caps = [c for c, _, _ in json.load(open(f"{d}/prompts.json"))]
    z = np.load(f"{d}/samples.npz", allow_pickle=True)
    s = [(caps[p], a) for (p, _), a in zip(z["jobs"], z["snap"]) if a.shape[0] * a.shape[1] <= ic.AREA]
    return s[:n]


def main():
    import iris3b.text  # noqa: F401  (registers the encoder)
    import torch
    import torch.nn.functional as F
    from iris3b.registry import TEXT_ENCODERS
    from peft import LoraConfig, inject_adapter_in_model

    ds = [r for r in ic.data() if r[1].shape[0] * r[1].shape[1] <= ic.AREA]
    ds = ic.tagged(ds) if ic.TAGS else ds
    sets = {"real": [(c, a) for _, a, c in ds[:N]],
            "fake": sample_set(os.environ["FAKES"], N), "own": sample_set(os.environ["OWN"], N)}
    cfg = ic.config()
    enc = TEXT_ENCODERS.build(cfg.text_encoder.name, cfg.text_encoder, device="cuda")
    ys = {}
    with torch.no_grad():
        for k, v in sets.items():
            ys[k] = []
            for i in range(0, len(v), 4):
                e = enc.encode([c for c, _ in v[i:i + 4]])
                ys[k] += [y[m.bool()].to(torch.bfloat16) for y, m in zip(e.embeddings, e.mask)]
    del enc
    torch.cuda.empty_cache()
    model = ic.load(cfg).requires_grad_(False).cpu()
    model = inject_adapter_in_model(LoraConfig(r=ic.RANK, lora_alpha=ic.RANK, target_modules=ic.TARGETS), model)
    model = model.cuda().eval()
    params = dict(model.named_parameters())
    lo = {k: v.float().cuda() for k, v in torch.load(os.environ["LORA"])["lora"].items()}  # the EMA, as sampled
    ref = {k: v.float().cuda() for k, v in torch.load(ic.WARM)["lora"].items()}
    pos = [m._pos_cache for m in model.modules() if hasattr(m, "_pos_cache")]

    def err(w, xt, t, eps, x, y):
        for k, v in w.items():
            params[k].data = v
        for c in pos:
            c.clear()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            v = model(xt, t * 1000, y[None], y_mask=torch.ones(1, len(y), dtype=torch.long, device="cuda")).x
        return float(F.mse_loss(v.float(), eps - x))

    def up(a):
        x = torch.from_numpy(np.ascontiguousarray(a)).cuda().permute(2, 0, 1).float() / 127.5 - 1
        return x.repeat_interleave(ic.K, 1).repeat_interleave(ic.K, 2)[None]

    d = {k: np.zeros((len(v), len(TS))) for k, v in sets.items()}
    for k, v in sets.items():
        for i, ((_, a), y) in enumerate(zip(v, ys[k])):
            x = up(a)
            for j, t in enumerate(TS):  # one noise draw per (image, t), shared by both weights
                eps = torch.randn(x.shape, generator=torch.Generator("cuda").manual_seed(1000 * i + j), device="cuda")
                xt, tt = (1 - t) * x + t * eps, torch.full((1,), t, device="cuda")
                d[k][i, j] = (err(ref, xt, tt, eps, x, y) - err(lo, xt, tt, eps, x, y)) / TAU
            print(f"{k} {i + 1}/{len(v)}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/d.npz", ts=TS, **d)
    rng = np.random.default_rng(0)
    print("set   " + "".join(f"{t:>16}" for t in TS) + "     all-t mean")
    for k, m in d.items():
        cells = []
        for j in range(len(TS)):
            b = rng.choice(m[:, j], (2000, len(m))).mean(1)
            cells.append(f"{m[:, j].mean():6.2f} [{np.quantile(b, .025):.1f},{np.quantile(b, .975):.1f}]")
        b = rng.choice(m.mean(1), (2000, len(m))).mean(1)
        print(f"{k:5} " + "".join(f"{c:>16}" for c in cells)
              + f"     {m.mean():.2f} [{np.quantile(b, .025):.2f}, {np.quantile(b, .975):.2f}]", flush=True)


if __name__ == "__main__":
    main()
