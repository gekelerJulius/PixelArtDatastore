"""Two things DDO's paper did that our rounds did not, checked before a round 3 is booked
(docs/generation/past-ddo.md, step 3).

1. Held-out fakes. The paper samples 50k fakes a round; ours are 512, each seen several
   times an hour. If the LoRA learnt *those* 512 rather than what makes a fake, d on
   fakes it never saw sits near 0 while d on its training fakes is strongly negative,
   and another round on 512 buys memorisation. Reals get the same split for free: the
   LoRA's first 64 (iris_caption.N_EVAL) were never trained on.
2. Precision. The paper turned mixed precision off; the discriminator is a difference of
   two flow errors, and with DDO_TAU = 1e-3 one unit of d is a 0.001 move in a mean MSE.
   If bf16 moves d by a sizeable fraction of d itself, the gradient was partly rounding.
   The base is bf16 in every run (fp32 is the whole card), so the fp32 side runs on the
   idle cores, on the smallest images, at one t.

d = (err_ref - err) / DDO_TAU on one shared x_t, exactly the trainer's: > 0 where the
LoRA thinks an image is more likely than its reference does. A working discriminator
has d > 0 on reals and d < 0 on fakes, on held-out rows as much as on trained ones.

  ./gpu-job.sh ddo-check env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/ddo_check.py
  taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD DEVICE=cpu .venv/bin/python probes/ddo_check.py

The cpu pass reads the caption embeddings the cuda pass cached, and prints the report.
"""
import json
import os
import pickle

import numpy as np

CUR = os.environ.get("CUR", "scratchpad/iris_x0_ddo2/last.pt")
REF = os.environ.get("REF", "scratchpad/iris_x0_ddo/last.pt")  # round 2's WARM, which its fakes were sampled from
TRAIN_FAKES = os.environ.get("TRAIN_FAKES", "scratchpad/ddo2")
# round 1's weights at CFG 1, plain sampler + snap: ddo2's recipe on captions no round saw
HELD_FAKES = os.environ.get("HELD_FAKES", "scratchpad/iris_palsample/ddo_cfg1")
OUT = os.environ.get("DDO_CHECK_OUT", "scratchpad/ddo_check")
DEVICE = os.environ.get("DEVICE", "cuda")
N, TS, N_PREC = 64, (0.2, 0.5, 0.8), 8


def sets():
    from probes import iris_caption as ic
    ds = ic.tagged([r for r in ic.data() if r[1].shape[0] * r[1].shape[1] <= ic.AREA])
    tr = ds[ic.N_EVAL:]
    out = {"real_held": [(c, a) for _, a, c in ds[:N]],
           "real_train": [(tr[i][2], tr[i][1]) for i in np.random.default_rng(0).permutation(len(tr))[:N]]}
    for name, d, prompts in (("fake_train", TRAIN_FAKES, f"{TRAIN_FAKES}/prompts.json"),
                             ("fake_held", HELD_FAKES, "scratchpad/matched/tags2.json")):
        caps = [p[0] for p in json.load(open(prompts))]
        z = np.load(f"{d}/samples.npz", allow_pickle=True)
        out[name] = [(caps[p], a) for (p, _), a in list(zip(z["jobs"], z["snap"]))[:N]]
    return out


def model_on(device):
    import torch
    from iris3b.models.dit import IrisDiT
    from peft import LoraConfig, inject_adapter_in_model
    from safetensors.torch import load_file

    from probes import iris_caption as ic
    from probes.iris_roundtrip import IRIS, config, load
    if device == "cuda":
        model = load(config())
    else:
        with torch.device("meta"):
            model = IrisDiT(config().model)
        model.load_state_dict(load_file(f"{IRIS}/model.safetensors"), strict=True, assign=True)
        model = model.eval().float()
    model = inject_adapter_in_model(LoraConfig(r=ic.RANK, lora_alpha=ic.RANK, target_modules=ic.TARGETS), model)
    return model.requires_grad_(False)


def errors(model, rows, ys, device, ts):
    """{(lora, set, j, t): flow MSE} for both adapters on identical x_t."""
    import torch
    import torch.nn.functional as F

    from probes import iris_caption as ic
    pos = [m._pos_cache for m in model.modules() if hasattr(m, "_pos_cache")]
    dt = torch.bfloat16 if device == "cuda" else torch.float32
    out = {}
    for lora, path in (("cur", CUR), ("ref", REF)):
        # the EMA, as the trainer's reference and every sampler read it
        model.load_state_dict({k: v.to(device, dt) for k, v in torch.load(path, map_location="cpu")["lora"].items()},
                              strict=False)
        for name, js in rows.items():
            for j in js:
                cap, a = sets_[name][j]
                x = torch.from_numpy(a[..., :3]).permute(2, 0, 1).float() / 127.5 - 1
                x = x.repeat_interleave(ic.K, 1).repeat_interleave(ic.K, 2)[None]
                y = ys[cap].to(device, dt)
                for t in ts:
                    eps = torch.randn(x.shape, generator=torch.Generator().manual_seed(
                        10000 * list(sets_).index(name) + 10 * j + round(10 * t)))  # str hash is per-process
                    xt = ((1 - t) * x + t * eps).to(device)
                    for c in pos:
                        c.clear()
                    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=device == "cuda"):
                        v = model(xt, torch.full((1,), t * 1000, device=device), y[None],
                                  y_mask=torch.ones(1, len(y), dtype=torch.long, device=device)).x
                    out[lora, name, j, t] = float(F.mse_loss(v.float().cpu(), eps - x))
            print(f"{device} {lora} {name} done", flush=True)
    return out


def report(gpu, cpu):
    from pad import util
    from probes import iris_caption as ic
    tau = ic.DDO_TAU
    print(f"d = (err_ref - err) / {tau:g}; cur {CUR}, ref {REF}")
    for name in ("real_train", "real_held", "fake_train", "fake_held"):
        for t in TS + ("all",):
            d = np.array([(gpu["ref", n, j, tt] - gpu["cur", n, j, tt]) / tau
                          for (lo, n, j, tt) in gpu if lo == "cur" and n == name and (t == "all" or tt == t)])
            lo, hi = util.boot(lambda v: v.mean(), d)
            print(f"{name:10s} t={t!s:4s} d mean {d.mean():+7.2f} [{lo:+7.2f}, {hi:+7.2f}]  p50 {np.median(d):+7.2f}  "
                  f"share d>0 {np.mean(d > 0):.2f}")
    if cpu:
        k = [(n, j, t) for (lo, n, j, t) in cpu if lo == "cur"]
        dg = np.array([(gpu["ref", *x] - gpu["cur", *x]) / tau for x in k])
        dc = np.array([(cpu["ref", *x] - cpu["cur", *x]) / tau for x in k])
        e = np.array([abs(gpu["cur", *x] - cpu["cur", *x]) for x in k])
        print(f"precision on {len(k)} (smallest per set, t=0.5): |d| fp32 p50 {np.median(np.abs(dc)):.2f}, "
              f"|d_bf16 - d_fp32| p50 {np.median(np.abs(dg - dc)):.2f} max {np.abs(dg - dc).max():.2f}, "
              f"sign agreement {np.mean(np.sign(dg) == np.sign(dc)):.2f}, |err_bf16 - err_fp32| p50 {np.median(e):.2e}")


sets_ = {}


def main():
    import torch
    torch.set_float32_matmul_precision("high")
    os.makedirs(OUT, exist_ok=True)
    sets_.update(sets())
    cache = f"{OUT}/ys.pkl"
    if DEVICE == "cuda":
        import iris3b.text  # noqa: F401  (registers the encoder)
        from iris3b.registry import TEXT_ENCODERS

        from probes.iris_roundtrip import config
        cfg = config()
        enc = TEXT_ENCODERS.build(cfg.text_encoder.name, cfg.text_encoder, device="cuda")
        caps = sorted({c for rows in sets_.values() for c, _ in rows})
        ys = {}
        with torch.no_grad():
            for i in range(0, len(caps), 4):  # iris_caption.encode's batch, which fits beside nothing
                e = enc.encode(caps[i:i + 4])
                ys.update({c: y[m.bool()].to(torch.bfloat16).cpu() for c, y, m in zip(caps[i:i + 4], e.embeddings, e.mask)})
        del enc
        torch.cuda.empty_cache()
        with open(cache, "wb") as fh:
            pickle.dump(ys, fh)
        rows = {name: range(N) for name in sets_}
        gpu = errors(model_on("cuda"), rows, ys, "cuda", TS)
        with open(f"{OUT}/cuda.pkl", "wb") as fh:
            pickle.dump(gpu, fh)
        report(gpu, None)
    else:
        with open(cache, "rb") as fh:
            ys = pickle.load(fh)
        rows = {name: sorted(range(N), key=lambda j: sets_[name][j][1].size)[:N_PREC] for name in sets_}
        cpu = errors(model_on("cpu"), rows, ys, "cpu", (0.5,))
        with open(f"{OUT}/cpu.pkl", "wb") as fh:
            pickle.dump(cpu, fh)
        with open(f"{OUT}/cuda.pkl", "rb") as fh:
            report(pickle.load(fh), cpu)


if __name__ == "__main__":
    main()
