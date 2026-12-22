"""Frozen SigLIP2 (emb_image's model, so a critic on it reads what the bench reads): a differentiable image tower,
and its text tower for prompt following."""
REPO = "google/siglip2-so400m-patch14-384"


class Sig:
    """The vision tower on embed's preprocessing, differentiable: caption.prepare's integer NEAREST to at least 384
    on the long side, then the processor's bilinear squash to 384x384 (PIL BILINEAR, which antialiases on a
    downscale, as torch's antialias=True does), then (x - 0.5) / 0.5, which is the [-1, 1] the pixels are in."""

    def __init__(self, dev):
        from transformers import AutoModel

        from pad.util import amp_dtype
        self.dt = amp_dtype(dev)  # fp16 on a T4, whose bf16 is emulated
        self.m = AutoModel.from_pretrained(REPO, dtype=self.dt).vision_model.to(dev).eval().requires_grad_(False)
        self.dev = dev

    @staticmethod
    def prep(x):
        """x (h, w, 3) in [-1, 1] -> (1, 3, 384, 384)."""
        import torch.nn.functional as F

        from pad.caption import MIN_PX
        h, w = x.shape[:2]
        k = max(1, -(-MIN_PX // max(h, w)))
        x = x.permute(2, 0, 1)[None].repeat_interleave(k, 2).repeat_interleave(k, 3)
        return F.interpolate(x, (384, 384), mode="bilinear", antialias=True, align_corners=False)

    def vec(self, nat, grad):
        """(3, h, w) native drawing -> its unit image embedding, as emb_image stores it."""
        import torch
        import torch.nn.functional as F
        with torch.autocast("cuda", self.dt), torch.set_grad_enabled(grad):
            return F.normalize(self.m(pixel_values=self.prep(nat.permute(1, 2, 0))).pooler_output.float(), dim=-1)[0]


class Text:
    """The text tower, on the CPU: one 64-token title per generator step is ~0.1 s there, and 1.7 GB of fp16 is not
    free on the card."""

    def __init__(self):
        from functools import lru_cache

        from transformers import AutoModel, AutoTokenizer
        self.m = AutoModel.from_pretrained(REPO).text_model.eval().requires_grad_(False)
        self.tok = AutoTokenizer.from_pretrained(REPO)
        self.vec = lru_cache(4096)(self._vec)

    def _vec(self, title):
        """-> the title's unit vector on the card. no_grad, not inference_mode: the caller's backward saves it."""
        import torch
        import torch.nn.functional as F
        with torch.no_grad():
            b = self.tok([title], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
            return F.normalize(self.m(**b).pooler_output.float(), dim=-1)[0].cuda()
