"""The Iris plumbing the generation probes each wrote for themselves: the encoder, captions as their real
tokens, the DiT with a LoRA, an art-pixel image at display scale, and the one forward they all make.
iris_lora, iris_head, iris_caption, iris_palsample, iris_c2st and ddo_check had a copy of most of it."""
from probes.iris_head import K  # display pixels per art pixel, a side; W trained at 4
from probes.iris_lora import RANK, TARGETS
from probes.iris_roundtrip import config  # noqa: F401  (callers take config and load from here)
from probes.iris_roundtrip import load as _load


class Last(dict):
    """A dict that keeps only the last entry. PixelEmbedder caches a full-resolution sincos table per
    (H, W) and never drops one: 10-36 MB a size, it OOM'd iris_caption at step ~1,150, and drawn128's
    62 sizes held 0.6-2.2 GB of the card by the end of a sampling run. Each caller cleared it by hand
    before every forward; this does it once, and still reuses the table while the size stays put."""

    def __setitem__(self, k, v):
        self.clear()
        super().__setitem__(k, v)


def load(cfg):
    """-> the frozen bf16 DiT on the card, its position caches holding one table."""
    model = _load(cfg).requires_grad_(False)
    for m in model.modules():
        if hasattr(m, "_pos_cache"):
            m._pos_cache = Last()
    return model


def encoder(cfg, device="cuda"):
    import iris3b.text  # noqa: F401  (registers the encoder)
    from iris3b.registry import TEXT_ENCODERS
    return TEXT_ENCODERS.build(cfg.text_encoder.name, cfg.text_encoder, device=device)


def real_tokens(enc, caps, batch=4):
    """-> one (L, 12, 2560) bf16 CPU tensor per caption, its real tokens only. 32 long captions OOM'd
    beside the 8 GB encoder, and 8 did once the trainer's fp32 EMA joined it on the card."""
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(caps), batch):
            e = enc.encode(caps[i:i + batch])
            out += [y[m.bool()].to(torch.bfloat16).cpu() for y, m in zip(e.embeddings, e.mask)]
    return out


def with_lora(model, sd, name="default"):
    """Inject a rank-RANK adapter called NAME and load SD into it. strict=False is the only way to load
    an adapter alone, so a key that matches nothing is checked here instead of silently dropped."""
    from peft import LoraConfig, inject_adapter_in_model
    r = next((v.shape[0] for k, v in (sd or {}).items() if "lora_A" in k), RANK)
    model = inject_adapter_in_model(LoraConfig(r=r, lora_alpha=r, target_modules=TARGETS), model,
                                    adapter_name=name)
    if sd is not None:
        bad = model.load_state_dict(sd, strict=False).unexpected_keys
        assert not bad, f"{len(bad)} LoRA keys match nothing, e.g. {bad[0]}"
    return model


def up(a, k=K):
    """(h, w, 3+) uint8 art pixels -> (1, 3, h k, w k) display x in [-1, 1] on the card."""
    import numpy as np
    import torch
    x = torch.from_numpy(np.ascontiguousarray(a[..., :3])).cuda().permute(2, 0, 1).float() / 127.5 - 1
    return x.repeat_interleave(k, 1).repeat_interleave(k, 2)[None]


def forward(model, x, t, y, **kw):
    """One caption's real tokens Y, so the mask is all ones; T in [0, 1]. Returns Iris's output whole."""
    import torch
    return model(x, t * 1000, y[None].to(x.device), y_mask=torch.ones(1, len(y), dtype=torch.long, device=x.device), **kw)
