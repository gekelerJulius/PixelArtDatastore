"""Entry 129's workload 3: SigLIP2, the stored embedder, in fp16 (what wrote
`emb_image`), bf16 and FP8 (torchao dynamic activation + weight, PerRow, on
the vision encoder's Linears).

One arm per process - a dropped model's memory is not handed back, which is
what made FP8 training read 12% slow in one process (entry 129). Per arm: the
forward alone at the stage's batch, then the stage's own path
(`embed.image_batches`) over the proved-family eval set, each with the card's
utilisation and peak memory. `--score` reads the three dumps: cosine to the
stored vector (the fp16 arm is the floor a re-run of the same model sets),
and family top-1 with a paired bootstrap over families.

    systemctl --user stop pad-pipeline.scope
    for a in fp16 bf16 fp8 bf16c fp8c; do .venv/bin/python probes/fp8_siglip.py $a; done
    .venv/bin/python probes/fp8_siglip.py --score
"""
import os, sys, time
sys.path.insert(0, ".")

import numpy as np

N, BATCH, ARMS = 2000, 32, ("fp16", "bf16", "fp8", "bf16c", "fp8c")
OUT = "scratchpad/fp8_siglip_%s.npz"


def run(arm):
    import torch
    from pad import bench, db as d, embed
    from probes.eomt_gate import Smi

    torch.set_float32_matmul_precision("high")
    ids, paths, _, fam, _ = bench.evalset(d.connect(), N, source="variants")
    m, _ = embed._load("siglip2")
    if arm != "fp16":
        m.to(torch.bfloat16)
    if arm.startswith("fp8"):
        from torchao.quantization import quantize_, Float8DynamicActivationFloat8WeightConfig, PerRow
        # the encoder blocks only: the pooling head is an nn.MultiheadAttention,
        # whose out_proj is a Linear by inheritance that the functional
        # attention reads as a raw weight
        quantize_(m, Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()),
                  filter_fn=lambda mod, fqn: isinstance(mod, torch.nn.Linear)
                  and fqn.startswith("vision_model.encoder.layers.")
                  # block 0 stays bf16: its fc1 alone, PerRow, turns all 2,000
                  # vectors to NaN (every other Linear quantised alone is finite)
                  and not fqn.startswith("vision_model.encoder.layers.0."))
    if arm.endswith("c"):
        # a trailing c compiles the blocks, as eomt_gate does: eager, torchao's
        # quantised Linear pays its casts in Python and FP8 read 0.61x of bf16
        for layer in m.vision_model.encoder.layers:
            layer.compile()
    x = torch.randn(BATCH, 3, 384, 384, device=embed.DEVICE, dtype=m.dtype)
    with torch.inference_mode():
        for _ in range(3):
            m.get_image_features(pixel_values=x)
        torch.cuda.synchronize()
        with Smi() as fwd:
            t = time.time()
            for _ in range(40):
                m.get_image_features(pixel_values=x)
            torch.cuda.synchronize()
            fwd_rate = 40 * BATCH / (time.time() - t)
    print(f"{arm}: forward {fwd_rate:.1f} img/s, card {fwd.util:.0f}%, peak {fwd.peak:.2f} GiB", flush=True)
    got, vs = [], []
    with Smi() as st:
        t = time.time()
        for chunk, v in embed.image_batches(paths, BATCH):
            got += chunk
            vs.append(v)
            if len(vs) % 16 == 0:
                print(f"  {len(got)}/{len(paths)}", flush=True)
        rate = len(got) / (time.time() - t)
    print(f"{arm}: stage {rate:.1f} img/s, card {st.util:.0f}%, peak {st.peak:.2f} GiB", flush=True)
    at = {p: i for i, p in enumerate(paths)}
    k = [at[p] for p in got]
    np.savez(OUT % arm, ids=np.array(ids)[k], fam=fam[k], v=np.vstack(vs).astype(np.float32))


def score():
    from pad import bench, db as d, dupes

    a = {arm: np.load(OUT % arm) for arm in ARMS}
    ids = a["fp16"]["ids"]
    assert all((a[arm]["ids"] == ids).all() for arm in ARMS)
    sid, sv = dupes.vectors(d.connect(), device="cpu",
                            where=f"image_id IN ({','.join(map(str, ids))})")
    sv = sv.float().numpy()
    at = {int(i): j for j, i in enumerate(sid)}
    keep = np.array([int(i) in at for i in ids])
    stored = sv[[at[int(i)] for i in ids[keep]]]
    rng = np.random.default_rng(129)

    def cos(u, w, name):
        c = (u * w).sum(1)
        # one-sided 95% bound on the mean loss: the half of a TOST that matters,
        # since a cosine cannot come out better than identical
        boot = [1 - c[rng.integers(0, len(c), len(c))].mean() for _ in range(2000)]
        print(f"{name}: n {len(c)}  mean 1-cos {1 - c.mean():.5f} (95% ub {np.quantile(boot, .95):.5f})"
              f"  p50 {np.median(c):.5f}  p1 {np.quantile(c, .01):.5f}  min {c.min():.5f}")

    for arm in ARMS:
        cos(a[arm]["v"][keep], stored, f"{arm} vs stored")
    cos(a["bf16"]["v"], a["fp16"]["v"], "bf16 vs fp16")
    cos(a["fp8"]["v"], a["bf16"]["v"], "fp8 vs bf16")
    cos(a["fp8c"]["v"], a["bf16c"]["v"], "fp8c vs bf16c")

    fam = a["fp16"]["fam"]
    hits = {arm: bench.retrieval_hits(a[arm]["v"], fam)[0] for arm in ARMS}
    # resample families, not images: a family's members hit or miss together
    groups = [np.flatnonzero(fam == g) for g in np.unique(fam)]
    for arm in ARMS:
        print(f"{arm}: family top-1 {hits[arm].mean():.4f} (n {len(fam)}, {len(groups)} families)")
    for arm in ARMS[1:]:
        diff = hits[arm] - hits["fp16"]
        boot = []
        for _ in range(2000):
            k = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            boot.append(diff[k].mean())
        lo, hi = np.quantile(boot, [.05, .95])
        print(f"{arm} - fp16 top-1: {diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] (90%, the TOST interval),"
              f" {int((diff != 0).sum())} items differ")


if __name__ == "__main__":
    score() if "--score" in sys.argv else run(sys.argv[1])
