"""Iris, the 3B text-to-image DiT the generator is a LoRA on: its config, the frozen base on the card, its text
encoder, the adapter, and the one forward every caller makes. Nothing here knows about training or drawing."""

DIR = "scratchpad/iris"          # config.yaml + model.safetensors
NULL_DIR = "scratchpad/iris_rt"  # where the encoder caches the empty caption's embedding
SHIFT_TRAIN = 4.0                # Iris's own timestep shift, which the LoRA trained under
TARGETS = ["q_proj", "k_proj", "v_proj", "attn_gate", "attn_proj", "q_proj_x", "k_proj_x", "v_proj_x",
           "q_proj_y", "k_proj_y", "v_proj_y", "proj_x", "proj_y", "attn_gate_x", "attn_gate_y",
           "w1", "w2", "w3"]     # every attention and MLP projection of the trunk


class Last(dict):
    """A dict that keeps only the last entry. PixelEmbedder caches a full-resolution sincos table per (H, W) and
    never drops one: 10-36 MB a size, it OOM'd training at step ~1,150, and a 62-size sampling run held 0.6-2.2 GB
    of the card by the end. This still reuses the table while the size stays put."""

    def __setitem__(self, k, v):
        self.clear()
        super().__setitem__(k, v)


def config():
    from iris3b.config import inference_config
    from omegaconf import OmegaConf
    return inference_config(OmegaConf.to_container(OmegaConf.load(f"{DIR}/config.yaml")),
                            [f"text_encoder.null_embed_dir={NULL_DIR}"])


def _big(m, _name=""):
    """The 299 trunk Linears hold 2.985 of Iris's 2.988B; embedders, pixel blocks and the head stay bf16, as QLoRA
    keeps its small layers."""
    import torch
    return isinstance(m, torch.nn.Linear) and m.weight.numel() >= 2**20


def _quantize(model, kind):
    """In place, before the LoRA is injected (peft picks its layer class from the base layer's type). int8 is
    torchao's per-channel weight-only (3.0 GB); nf4 is bitsandbytes' QLoRA layer (1.6 GB)."""
    import torch
    if kind == "int8":
        from torchao.quantization import Int8WeightOnlyConfig, quantize_
        quantize_(model, Int8WeightOnlyConfig(), filter_fn=_big)
    elif kind == "nf4":
        import bitsandbytes as bnb
        for name, m in list(model.named_modules()):
            if _big(m):
                q = bnb.nn.Linear4bit(m.in_features, m.out_features, m.bias is not None, compute_dtype=torch.bfloat16,
                                      quant_type="nf4", device=m.weight.device)
                q.weight = bnb.nn.Params4bit(m.weight.data, requires_grad=False, quant_type="nf4")
                if m.bias is not None:
                    q.bias = m.bias
                q = q.to(m.weight.device)  # Params4bit quantises on its first move
                parent, _, leaf = name.rpartition(".")
                setattr(model.get_submodule(parent), leaf, q)
        model.is_loaded_in_4bit = True  # what peft's dispatcher reads to choose its bnb LoRA layer
    elif kind not in ("", "bf16"):
        raise ValueError(f"quant {kind!r}")
    return model


def load(cfg, quant):
    """-> the frozen bf16 DiT on the card (QUANT "int8" | "nf4" | ""), its position caches holding one table."""
    import torch
    from iris3b.models.dit import IrisDiT
    from safetensors.torch import load_file
    torch.set_float32_matmul_precision("high")
    with torch.device("meta"):
        model = IrisDiT(cfg.model)
    model.load_state_dict(load_file(f"{DIR}/model.safetensors"), strict=True, assign=True)
    # bf16 weights: fp32 is 12 GB, the whole card
    model = _quantize(model.eval().to("cuda", torch.bfloat16), quant).requires_grad_(False)
    for m in model.modules():
        if hasattr(m, "_pos_cache"):
            m._pos_cache = Last()
    return model


def encoder(cfg, device="cuda"):
    import iris3b.text  # noqa: F401  (registers the encoder)
    from iris3b.registry import TEXT_ENCODERS
    return TEXT_ENCODERS.build(cfg.text_encoder.name, cfg.text_encoder, device=device)


def real_tokens(enc, caps, batch=4):
    """-> one (L, 12, 2560) bf16 CPU tensor per caption, its real tokens only. 32 long captions OOM'd beside the
    8 GB encoder, and 8 did once the trainer's fp32 EMA joined it on the card."""
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(caps), batch):
            e = enc.encode(caps[i:i + batch])
            out += [y[m.bool()].to(torch.bfloat16).cpu() for y, m in zip(e.embeddings, e.mask)]
    return out


def add_lora(model, rank, sd=None):
    """Inject a rank-RANK adapter and load SD into it. strict=False is the only way to load an adapter alone, so a
    key that matches nothing is checked here instead of silently dropped."""
    from peft import LoraConfig, inject_adapter_in_model
    model = inject_adapter_in_model(LoraConfig(r=rank, lora_alpha=rank, target_modules=TARGETS), model)
    if sd is not None:
        bad = model.load_state_dict(sd, strict=False).unexpected_keys
        assert not bad, f"{len(bad)} LoRA keys match nothing, e.g. {bad[0]}"
    return model


def rank_of(sd):
    return next(v.shape[0] for k, v in sd.items() if "lora_A" in k)


def forward(model, x, t, y, pad=False):
    """x (b, 3, H, W) display [-1, 1], t (1,) or (b,) in [0, 1], y one caption's real tokens (L, 12, 2560), shared by
    the b rows -> velocity, bf16. PAD zero-pads y to the model's text_len (300) as the encoder and every deploy
    sampler do: the trunk's joint attention reads every text slot whatever the mask says, so the padding is input.
    Real tokens alone move base Iris's v by 16-37% and Turbo's by 24-75%, and plain Turbo draws noise without it.
    Off by default because the LoRAs trained here so far trained without it."""
    import torch
    import torch.nn.functional as F
    b = len(x)
    ym = torch.ones(b, len(y), dtype=torch.long, device=x.device)
    if pad:
        n = model.cfg.text_len - len(y)
        y, ym = F.pad(y, (0, 0, 0, 0, 0, n)), F.pad(ym, (0, n))
    with torch.autocast("cuda", torch.bfloat16):
        return model(x, (t * 1000).expand(b), y[None].to(x.device).expand(b, *y.shape), y_mask=ym).x


def up(a, k):
    """(h, w, 3+) uint8 art pixels -> (1, 3, h k, w k) display x in [-1, 1] on the card, NEAREST."""
    import numpy as np
    import torch
    x = torch.from_numpy(np.ascontiguousarray(a[..., :3])).cuda().permute(2, 0, 1).float() / 127.5 - 1
    return x.repeat_interleave(k, 1).repeat_interleave(k, 2)[None]
