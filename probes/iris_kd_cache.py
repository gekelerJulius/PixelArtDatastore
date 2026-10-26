"""Iris-LoRA's x0 on the student's training images at high t, cached for student.py's KD term (current-recipe.md,
"distilling Iris ... at high t only"; the weight per t is iris_teacher's measured w).

Online, a teacher forward costs more than the student's whole step and both do not fit on the card, so it is
paid once here. Per training image and draw d: a student t from U(T_LO, T_HI), Iris's display noise from
iris_teacher.noise(10**6 + id, d) (the student re-draws the same native noise from the seed), the display x_t
at Iris's t' of equal SNR, and avg_pool K x K of Iris's x0 stored as uint8 at the native size (a level is
2/255: (2/255)^2 / 12 = 5e-6 of variance, far under any L_T). The weight is not cached: it comes from bias.json
at train time, so a re-measured teacher needs no new cache.

The teacher trained on these images, so its x0 here is closer to the real one than on the held-out scenes
bias.json was measured on: w from there is the conservative side.

Biggest images first, since big scenes are what the student is worst at and the owner's priority; the student
uses whatever chunks exist, so the pass can be stopped at any chunk.

    IRIS_K=2 ./gpu-job.sh kd-cache env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/iris_kd_cache.py
"""
import json
import os
import time

import numpy as np

os.environ.setdefault("DATA", "all")  # student.rows() reads it at import

from probes import iris_teacher, student  # noqa: E402
from probes.iris_head import K  # noqa: E402

OUT = os.environ.get("KD_CACHE", "scratchpad/iris_kd")
T_LO, T_HI = float(os.environ.get("KD_T_LO", "0.5")), 0.98
# The teacher's guidance, as iris_palsample mixes it: g = u + CFG (n - u) + STYLE_CFG (c - n). An unguided
# teacher hands the student the spread-out density guidance exists to correct (why-guidance-works.md:
# CFG 1 samples are washed out and off the prompt), so a deploy-grade cache sets both, at three forwards
# per draw. Default 1 / 1 is the one-forward, unguided cache this probe wrote first.
CFG = float(os.environ.get("KD_CFG", "1"))
STYLE_CFG = float(os.environ.get("KD_STYLE_CFG", CFG))
DRAWS, CHUNK = int(os.environ.get("KD_DRAWS", "1")), 512
KD_N = int(os.environ.get("KD_N", "0"))  # stop after this many images (a kill-gate's sample); 0 is all


def seed(rid):
    return 10 ** 6 + int(rid)


def t_of(rid, d):
    return float(np.random.default_rng([seed(rid), d]).uniform(T_LO, T_HI))


def guide(u, c, n, cfg=CFG, style=STYLE_CFG):
    return u + cfg * (n - u) + style * (c - n)


def load(path=OUT):
    """-> ({(id, draw): (t, flat offset, h, w)}, [uint8 memmaps]) over every finished chunk."""
    meta, flat = {}, []
    for f in sorted(os.listdir(path)) if os.path.isdir(path) else []:
        if f.startswith("c") and f.endswith(".json"):  # chunk stamps only
            with open(f"{path}/{f}") as fh:
                for rid, d, t, off, h, w in json.load(fh):
                    meta[(rid, d)] = (t, len(flat), off, h, w)
            flat.append(np.load(f"{path}/{f[:-5]}.npy", mmap_mode="r"))
    return meta, flat


def target(meta, flat, rid, d):
    """-> the cached native x0 in [-1, 1], (h, w, 3) float32."""
    _, c, off, h, w = meta[(rid, d)]
    return flat[c][off:off + h * w * 3].reshape(h, w, 3).astype(np.float32) / 127.5 - 1


def main():
    import iris3b.text  # noqa: F401  (registers the encoder)
    import torch
    import torch.nn.functional as F
    from iris3b.registry import TEXT_ENCODERS
    from peft import LoraConfig, inject_adapter_in_model

    from probes.iris_lora import TARGETS
    from probes.iris_roundtrip import config
    from probes.iris_roundtrip import load as load_iris

    os.makedirs(OUT, exist_ok=True)
    rs = student.rows()[student.N_EVAL:]
    rs.sort(key=lambda r: -r[1].shape[0] * r[1].shape[1])
    guided = (CFG, STYLE_CFG) != (1, 1)
    print(f"{len(rs)} training images, {DRAWS} draw(s), t in [{T_LO}, {T_HI}], cfg {CFG} / {STYLE_CFG}", flush=True)
    cfg = config()
    enc = TEXT_ENCODERS.build(cfg.text_encoder.name, cfg.text_encoder, device="cpu")
    model = load_iris(cfg).requires_grad_(False)
    ck = torch.load(iris_teacher.LORA)
    r = next(v.shape[0] for k, v in ck["lora"].items() if "lora_A" in k)
    model = inject_adapter_in_model(LoraConfig(r=r, lora_alpha=r, target_modules=TARGETS), model)
    model.load_state_dict({k: v.to(torch.bfloat16) for k, v in ck["lora"].items()}, strict=False)
    model = model.to(torch.bfloat16).eval()
    pos = [m._pos_cache for m in model.modules() if hasattr(m, "_pos_cache")]  # see iris_caption.forward
    if guided:
        nl = enc.null("")
        null = nl.embeddings[0][nl.mask[0].bool()].to(torch.bfloat16).cuda()
    t0, done = time.time(), 0
    for c in range(0, min(len(rs), KD_N or len(rs)), CHUNK):
        name = f"{OUT}/c{c // CHUNK:05d}"
        if os.path.exists(f"{name}.json"):
            continue
        part = rs[c:c + CHUNK]
        model.to("cpu")  # the 8 GB encoder and the 6 GB DiT do not share the card: swap per chunk
        enc.to("cuda")
        caps = [cap for _, _, cap in part]
        caps += [cap.rsplit("\n\n", 1)[0] for cap in caps] if guided else []  # less the style paragraph
        ys = []
        with torch.no_grad():
            for i in range(0, len(caps), 4):  # iris_caption: more than 4 long captions OOM beside the encoder
                e = enc.encode(caps[i:i + 4])
                ys += [y[m.bool()].to(torch.bfloat16).cpu() for y, m in zip(e.embeddings, e.mask)]
        ys, yn = (ys[:len(part)], ys[len(part):]) if guided else (ys, ys)
        enc.to("cpu")
        torch.cuda.empty_cache()
        model.to("cuda")
        meta, bufs, off, last = [], [], 0, None
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            for (rid, a, _), y, ny in zip(part, ys, yn):
                x0 = torch.from_numpy(a).cuda().permute(2, 0, 1)[None].float() / 127.5 - 1
                xd = x0.repeat_interleave(K, 2).repeat_interleave(K, 3)
                if a.shape[:2] != last:  # one table per size: a rebuild is 0.29-0.37 s of CPU (512-1024 px, loaded box) per forward
                    last = a.shape[:2]
                    for p in pos:
                        p.clear()
                for d in range(DRAWS):
                    t = t_of(rid, d)
                    td = iris_teacher.t_display(t, K)
                    ed, _ = iris_teacher.noise(seed(rid), d, *a.shape[:2], k=K)
                    zd = (1 - td) * xd + td * ed
                    def fwd(e):  # one row per condition: the three lengths differ, and padding is wasted forward
                        return model(zd, torch.full((1,), td * 1000, device="cuda"), e[None].cuda(),
                                     y_mask=torch.ones(1, len(e), dtype=torch.long, device="cuda")).x.float()
                    v = guide(fwd(null), fwd(y), fwd(ny)) if guided else fwd(y)
                    xt = F.avg_pool2d((zd - td * v).clamp(-1, 1), K)[0].permute(1, 2, 0)
                    q = ((xt + 1) * 127.5).round().clamp(0, 255).byte().cpu().numpy()
                    meta.append((int(rid), d, round(t, 5), off, *a.shape[:2]))
                    bufs.append(q.ravel())
                    off += q.size
        np.save(f"{name}.npy", np.concatenate(bufs))
        with open(f"{name}.json.tmp", "w") as fh:
            json.dump(meta, fh)
        os.replace(f"{name}.json.tmp", f"{name}.json")  # the json is the chunk's done stamp
        done += len(part)
        el = time.time() - t0
        print(f"chunk {c // CHUNK}: {c + len(part)}/{len(rs)} images, {done / el:.2f} img/s, "
              f"eta {(len(rs) - c - len(part)) / (done / el) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
