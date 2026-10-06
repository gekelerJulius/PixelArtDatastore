"""Entry 127's phase 0 and entry 129's first two workloads: EoMT-DINOv3-L on
the 4070, in bf16 and FP8 (torchao), before a run is booked on it.

Per arm: inference img/s at 640 (batch 1 and 8) and training s/step at
batch 2 with gradient checkpointing, each with peak memory and nvidia-smi's
utilisation beside it. FP8 inference is also scored for agreement with bf16:
IoU of the kept instances' union and of each kept query's mask, on 64 held
real images (bg_distill's), so a speedup that moves the cut is visible.

    systemctl --user stop pad-pipeline.scope
    ./gpu-job.sh eomt-gate .venv/bin/python probes/eomt_gate.py
"""
import dataclasses, subprocess, sys, time
sys.path.insert(0, ".")

import numpy as np
import torch

from pad import bg, db as d

REPO = "tue-mps/eomt-dinov3-coco-instance-large-640"
dev = torch.device("cuda")
torch.set_float32_matmul_precision("high")
amp = dict(device_type="cuda", dtype=torch.bfloat16)


class Smi:
    """Mean GPU utilisation over the block, sampled every 200 ms."""
    def __enter__(self):
        self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits",
                                   "-lms", "200"], stdout=subprocess.PIPE, text=True)
        torch.cuda.reset_peak_memory_stats()
        return self

    def __exit__(self, *a):
        self.p.terminate()
        u = [float(x) for x in self.p.stdout.read().split() if x.strip()]
        self.util = np.mean(u[2:] or u or [0])
        self.peak = torch.cuda.max_memory_allocated() / 2**30


def model(fp8=None, train=False, compile_=False, recipe=None):
    from transformers import AutoModelForUniversalSegmentation
    # inference keeps COCO's head, so the agreement test compares real cuts
    m = AutoModelForUniversalSegmentation.from_pretrained(
        REPO, **({"num_labels": 2, "ignore_mismatched_sizes": True} if train else {})).to(dev)
    if not train:
        m = m.to(torch.bfloat16)
    if fp8 == "train":
        from torchao.float8 import convert_to_float8_training, Float8LinearConfig
        # the encoder's own Linears only; the heads are small and odd-shaped.
        # 200 queries + 5 prefix + 1600 patches is 1805 tokens, so the weight
        # gradient's inner dim (batch x tokens) is not a multiple of 16 that
        # the FP8 GEMM needs: padded, or the backward refuses
        # recipe: None is tensorwise (the default), "rowwise" the finer scale
        cfg = Float8LinearConfig.from_recipe_name(recipe) if recipe else Float8LinearConfig()
        cfg = dataclasses.replace(cfg, pad_inner_dim=True)
        convert_to_float8_training(m, config=cfg,
                                   module_filter_fn=lambda mod, fqn: fqn.startswith("layers."))
    elif fp8 == "infer":
        from torchao.quantization import quantize_, Float8DynamicActivationFloat8WeightConfig, PerRow
        quantize_(m, Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()),
                  filter_fn=lambda mod, fqn: isinstance(mod, torch.nn.Linear) and fqn.startswith("layers."))
    if compile_:
        for layer in m.layers:
            layer.compile()
    return m.train(train)


def infer(m, xs, n):
    with torch.no_grad(), torch.autocast(**amp):
        for _ in range(2):
            m(pixel_values=xs)
        torch.cuda.synchronize()
        with Smi() as s:
            t = time.time()
            for _ in range(n):
                m(pixel_values=xs)
            torch.cuda.synchronize()
    return n * len(xs) / (time.time() - t), s


def checkpointed(m):
    # its layers are GradientCheckpointingLayers, but the class does not say
    # so and `gradient_checkpointing_enable` refuses it
    type(m).supports_gradient_checkpointing = True
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return m


def step(m, n, b=2, ckpt=True, fused=False, loss=True):
    """s/step at batch b. loss=False backpropagates the masks' mean instead of
    Mask2Former's matched loss, so the encoder's share of a step is readable."""
    if ckpt:
        checkpointed(m)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-5, fused=fused)
    rng = np.random.default_rng(0)
    xs = torch.randn(b, 3, 640, 640, device=dev)
    ml = []
    for _ in range(b):
        k = int(rng.integers(3, 30))
        lab = torch.zeros(k, 640, 640, device=dev)
        for j in range(k):
            y, x = rng.integers(0, 560, 2)
            lab[j, y:y + 80, x:x + 80] = 1
        ml.append(lab)
    cl = [torch.zeros(len(m_), dtype=torch.long, device=dev) for m_ in ml]

    def one():
        opt.zero_grad()
        with torch.autocast(**amp):
            o = m(pixel_values=xs, mask_labels=ml, class_labels=cl) if loss else m(pixel_values=xs)
        (o.loss if loss else o.masks_queries_logits.float().mean()).backward()
        opt.step()
    for _ in range(3):
        one()
    torch.cuda.synchronize()
    with Smi() as s:
        t = time.time()
        for _ in range(n):
            one()
        torch.cuda.synchronize()
    return (time.time() - t) / n, s


def kept(m, xs):
    """Per image: (kept masks as bool (k, 160, 160), union) at score >= 0.5."""
    with torch.no_grad(), torch.autocast(**amp):
        o = m(pixel_values=xs)
    p = o.class_queries_logits.float().softmax(-1)[..., :-1].max(-1).values
    mk = o.masks_queries_logits.float().sigmoid()
    s = p * ((mk * (mk > 0.5)).sum((2, 3)) / (mk > 0.5).sum((2, 3)).clamp(min=1))
    return [(mk[b] > 0.5, s[b] >= 0.5) for b in range(len(xs))]


if __name__ == "__main__":
    TRAIN = "--infer" not in sys.argv
    db = d.connect()
    ids = np.load("scratchpad/bg_distill_20000/ids.npy")[20_000:20_064]
    paths = dict(db.execute("SELECT id, clean_path FROM images WHERE id = ANY(?)", ([int(i) for i in ids],)).fetchall())
    real = torch.stack([bg.model_x(paths[int(i)], 640) for i in ids]).to(dev)

    INFER = "--train" not in sys.argv
    print("== inference, bf16 weights", flush=True)
    ref = {}
    for fp8, comp in ((None, False), (None, True), ("infer", True)) if INFER else ():
        m = model(fp8, compile_=comp)
        name = f"{fp8 or 'bf16'}{' compiled' if comp else ''}"
        for b in (1, 8):
            r, s = infer(m, real[:b], 40 if b == 1 else 10)
            print(f"  {name} batch {b}: {r:.1f} img/s, GPU {s.util:.0f}%, peak {s.peak:.1f} GiB", flush=True)
        got = [kept(m, real[k:k + 8]) for k in range(0, len(real), 8)]
        got = [g for c in got for g in c]
        if fp8 is None and not comp:
            ref = got
        else:
            u, q = [], []
            for (a, ka), (b, kb) in zip(ref, got):
                ua, ub = a[ka].any(0), b[kb].any(0)
                if (ua | ub).any():
                    u.append(((ua & ub).sum() / (ua | ub).sum()).item())
                # the same query against itself: masks move, or the cut does
                both = ka | kb
                inter = (a[both] & b[both]).sum((1, 2)).float()
                q += (inter / (a[both] | b[both]).sum((1, 2)).clamp(min=1)).tolist()
            print(f"  {name} vs bf16: union IoU median {np.median(u):.4f} (min {min(u):.4f}),"
                  f" per-query IoU median {np.median(q):.4f}, kept {sum(int(k.sum()) for _, k in got)}"
                  f" vs {sum(int(k.sum()) for _, k in ref)}", flush=True)
        del m
        torch.cuda.empty_cache()

    if not TRAIN:
        sys.exit()
    print("== training step, batch 2 at 640, gradient checkpointing, fp32 master weights + AdamW", flush=True)
    for fp8, comp in ((None, False), (None, True), ("train", False), ("train", True)) if "--fp8" not in sys.argv \
            else (("train", False), ("train", True)):
        try:
            m = model(fp8, train=True, compile_=comp)
            t, s = step(m, 10)
            print(f"  {fp8 or 'bf16'}{' compiled' if comp else ''}: {t:.2f} s/step, GPU {s.util:.0f}%,"
                  f" peak {s.peak:.1f} GiB", flush=True)
        except Exception as e:     # an arm that does not run is a result, not the end of the gate
            print(f"  {fp8 or 'bf16'}{' compiled' if comp else ''}: failed - {type(e).__name__}: {str(e)[:300]}", flush=True)
        m = None
        torch.cuda.empty_cache()
