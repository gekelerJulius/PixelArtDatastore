"""Frozen backbones as one call: `load(name)` gives f(x) -> (1, C, h, w) patch
features for x a (1, 3, 512, 512) ImageNet-normalised batch (`bg.model_x`).
The repo-only ones need `models/fetch.sh` first."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).parent
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def _grid(h, n):
    return h.transpose(1, 2).reshape(1, -1, n, n)


def m2f(repo, sd=None):
    # stride 16, the map our Mask2Former's own decoder reads
    from transformers import Mask2FormerForUniversalSegmentation
    m = Mask2FormerForUniversalSegmentation.from_pretrained(
        repo, **({"num_labels": 2, "num_queries": 200, "ignore_mismatched_sizes": True} if sd else {}))
    if sd:
        m.load_state_dict(torch.load(sd, map_location="cpu"))
    enc = m.model.pixel_level_module.encoder.eval()
    return lambda x: enc(x).feature_maps[2]


def dinov3(repo):
    from transformers import AutoModel
    m = AutoModel.from_pretrained(repo).eval()
    return lambda x: _grid(m(pixel_values=x).last_hidden_state[:, 1 + m.config.num_register_tokens:], 32)


def eomt(repo):
    # the encoder after COCO instance training, read before the last blocks
    # where the queries join; its mask head is built for 640, so it reads at 640
    from transformers import AutoModelForUniversalSegmentation
    m = AutoModelForUniversalSegmentation.from_pretrained(repo).eval()
    c = m.config

    def f(x):
        x = F.interpolate(x, size=(640, 640), mode="bilinear")
        h = m(pixel_values=x, output_hidden_states=True).hidden_states[c.num_hidden_layers - c.num_blocks]
        return _grid(h[:, 1 + c.num_register_tokens:], 40)
    return f


def radio(repo):
    # RADIO normalises inside and wants [0, 1]
    from transformers import AutoModel
    m = AutoModel.from_pretrained(repo, trust_remote_code=True).eval()
    return lambda x: _grid(m(x * STD + MEAN).features, 32)


def eupe(entry, repo, file):
    from huggingface_hub import hf_hub_download
    m = torch.hub.load(str(HERE / "eupe"), entry, source="local", weights=hf_hub_download(repo, file)).eval()
    return lambda x: _grid(m.forward_features(x)["x_norm_patchtokens"], 32)


def lingbot(variant):
    sys.path.insert(0, str(HERE / "lingbot"))
    from lingbot_vision import load_pretrained_backbone
    m, _ = load_pretrained_backbone(variant=variant, device="cpu", dtype=torch.float32)
    return lambda x: _grid(m(x, is_training=True)["x_norm_patchtokens"], 32)


# The newest of each line as of 2026-10: SSL (DINOv3), the same encoder trained
# for instances (EoMT), agglomerative (C-RADIOv4: DINOv3-7B + SAM 3 + SigLIP2),
# boundary-centric SSL (LingBot-Vision, 2026-07), and the light end (EUPE).
ARMS = {
    "swin-t cards4 (ours)": lambda: m2f("facebook/mask2former-swin-tiny-coco-instance",
                                        "scratchpad/obj_m2f_cards4/best.pt"),
    # the same encoder before our fine-tune: what the others are compared to
    "swin-t coco": lambda: m2f("facebook/mask2former-swin-tiny-coco-instance"),
    "eupe-vit-b": lambda: eupe("eupe_vitb16", "facebook/EUPE-ViT-B", "EUPE-ViT-B.pt"),
    "dinov3-large": lambda: dinov3("facebook/dinov3-vitl16-pretrain-lvd1689m"),
    "eomt-dinov3-large coco": lambda: eomt("tue-mps/eomt-dinov3-coco-instance-large-640"),
    "lingbot-vision-large": lambda: lingbot("large"),
    "c-radiov4-h": lambda: radio("nvidia/C-RADIOv4-H"),
}


def load(name):
    return ARMS[name]()
