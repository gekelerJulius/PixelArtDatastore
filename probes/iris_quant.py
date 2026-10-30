"""Can Iris's frozen base sit on the card in int8 or NF4 under the LoRA? (owner, 2026-10-30: DUO skips 1 step in 6 on
big scenes for want of memory, and the bf16 base is 6.0 of the 12 GB.) On CPU, for a few scene128 reals at the
training's 2x NEAREST and three flow levels: the quantised base's velocity error under DUO's LoRA, as a fraction of
what that LoRA itself changes in the velocity (base without LoRA against base with it), and the cosine of the LoRA's
flow-loss gradient to bf16's. A ratio near 0 and a cosine near 1 mean the adapter trains on the same function.

    env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/iris_quant.py   # DEV=cpu works, but bf16 backward there
                                                                               # runs ~1.5 cores: hours, not minutes

2026-10-30, DUO's 2 h LoRA: int8 0.070 (max 0.131) of the LoRA's own effect, grad cos 0.9911 (min 0.9805), base
2.86 GB on the card; DUO trains on it from hour 3 (docs/generation/past-ddo.md, "DUO's first two hours").
"""
import os
import pickle

LORA = os.environ.get("LORA", "scratchpad/iris_scene_k2_duo/last.pt")
DEV = os.environ.get("DEV", "cuda")
N, TS = int(os.environ.get("N", "2")), (0.2, 0.5, 0.8)


def main():
    import iris3b.text  # noqa: F401  (registers the encoder)
    import numpy as np
    import torch
    from iris3b.models.dit import IrisDiT
    from iris3b.registry import TEXT_ENCODERS
    from peft import LoraConfig, inject_adapter_in_model
    from safetensors.torch import load_file

    from probes.iris_lora import RANK, TARGETS
    from probes.iris_roundtrip import IRIS, config, quantize
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    torch.backends.mkldnn.enabled = False  # oneDNN refuses bf16 backward on this CPU (avx2_vnni_2)
    cfg = config()
    rows = pickle.load(open("scratchpad/scene128/data.pkl", "rb"))[:N]
    enc = TEXT_ENCODERS.build(cfg.text_encoder.name, cfg.text_encoder, device=DEV)
    ys = []
    with torch.no_grad():
        for r in rows:
            e = enc.encode([r[2]])
            ys.append(e.embeddings[0][e.mask[0].bool()].to(torch.bfloat16))
    del enc
    torch.cuda.empty_cache() if DEV == "cuda" else None  # the 8 GB encoder and the 6 GB DiT never share the card
    if DEV == "cuda":
        print(f"after the encoder: {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
    g = torch.Generator().manual_seed(0)
    cases = []
    for r, y in zip(rows, ys):
        x = torch.from_numpy(r[1].repeat(2, 0).repeat(2, 1)).permute(2, 0, 1)[None].float() / 127.5 - 1
        for t in TS:
            eps = torch.randn(x.shape, generator=g)
            cases.append((((1 - t) * x + t * eps).to(DEV, torch.bfloat16), torch.tensor([t * 1000.0], device=DEV),
                          y.to(DEV), (eps - x).to(DEV)))
    lora_sd = torch.load(LORA, map_location="cpu")["lora"]
    out = {}
    for kind in os.environ.get("KINDS", "bf16,int8,nf4").split(","):
        # one uncached kind per process (rerun until it prints the table): in one process the bf16 pass left
        # ~10 GB resident through peft's references and int8 OOMed twice, so each pass is cached and read back
        cache = f"scratchpad/iris_quant_{kind}.pt"
        if os.path.exists(cache):
            out[kind] = torch.load(cache)
            continue
        with torch.device("meta"):
            model = IrisDiT(cfg.model)
        model.load_state_dict(load_file(f"{IRIS}/model.safetensors"), strict=True, assign=True)
        model = quantize(model.eval().to(DEV, torch.bfloat16).requires_grad_(False), kind)
        # as iris_caption trains: without it autograd keeps every int8 Linear's dequantised bf16 weight for the
        # backward, the base's 6 GB again (int8 OOMed at 10.3 GB on a 2.86 GB base)
        model.activation_checkpointing = "full"
        model.train()  # dit.py checkpoints only in training mode; Iris has no dropout, so the function is eval's
        if DEV == "cuda":
            print(f"{kind} base on the card: {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
        model = inject_adapter_in_model(LoraConfig(r=RANK, lora_alpha=RANK, target_modules=TARGETS), model)
        model.load_state_dict({k: v.to(torch.bfloat16) for k, v in lora_sd.items()}, strict=False)
        lora = [p for n, p in model.named_parameters() if "lora_" in n]
        for p in lora:
            p.requires_grad_(True)
        vs, gs, v0 = [], [], []
        for xt, t, y, target in cases:
            ym = torch.ones(1, len(y), dtype=torch.long, device=DEV)
            for p in lora:
                p.grad = None
            v = model(xt, t, y[None], y_mask=ym).x.float()
            torch.nn.functional.mse_loss(v, target).backward()
            vs.append(v.detach().cpu())
            gs.append(torch.cat([p.grad.float().flatten() for p in lora]).cpu())
            if kind == "bf16":  # the LoRA's own effect, the denominator
                layers = [m for m in model.modules() if hasattr(m, "lora_A")]
                for m in layers:
                    m.enable_adapters(False)
                with torch.no_grad():
                    v0.append(model(xt, t, y[None], y_mask=ym).x.float().cpu())
                for m in layers:
                    m.enable_adapters(True)
        out[kind] = vs, gs, v0
        torch.save(out[kind], cache)
        if kind != os.environ.get("KINDS", "bf16,int8,nf4").split(",")[-1]:
            return print(f"{kind} cached; rerun for the next kind", flush=True)
        peak = torch.cuda.max_memory_allocated() / 2**30 if DEV == "cuda" else 0
        print(f"{kind} done, peak {peak:.1f} GiB", flush=True)
        del model, lora, p  # and the bf16 pass's adapter list: any live module keeps the whole 6 GB base on the card
        layers = m = None
        import gc
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    vb, gb, v0 = out["bf16"]
    for kind, (vs, gs, _) in out.items():
        if kind == "bf16":
            continue
        ratio = [float((a - b).norm() / (b - c).norm()) for a, b, c in zip(vs, vb, v0)]
        cos = [float(torch.nn.functional.cosine_similarity(a, b, 0)) for a, b in zip(gs, gb)]
        print(f"{kind}: |v_q - v| / |v - v_nolora| mean {np.mean(ratio):.3f} max {np.max(ratio):.3f}   "
              f"LoRA grad cos mean {np.mean(cos):.4f} min {np.min(cos):.4f}", flush=True)


if __name__ == "__main__":
    main()
