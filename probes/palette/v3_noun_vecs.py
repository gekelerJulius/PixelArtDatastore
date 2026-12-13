"""The noun head's vocabulary through SigLIP2's text tower, one "It shows <noun>." a noun as v3_side's tags segment
writes it (64 tokens, max_length padding) -> scratchpad/v3/noun_vecs.npy (V, 1152) fp16 unit, in nouns.head()'s
vocab order. one3's crop captions (Data, crop_text) average the vectors of a window's own tags, so a window is
described by what its own pixels show rather than by its source's caption (owner 2026-12-12). Checked against
text_vecs: the first image with a tags segment must find its tags here at cos 1.

    taskset -c 8-19 env -u PYTHONPATH HF_HUB_OFFLINE=1 .venv/bin/python probes/palette/v3_noun_vecs.py
"""
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path[:0] = ["."]
ROOT = "scratchpad/v3"


@torch.no_grad()
def main():
    from transformers import AutoModel, AutoTokenizer

    from pad import nouns
    from pad.gen.siglip import REPO
    torch.set_num_threads(12)
    vocab = [str(w) for w in nouns.head()["vocab"]]
    tm, tok = AutoModel.from_pretrained(REPO).text_model.eval(), AutoTokenizer.from_pretrained(REPO)
    out = []
    for i in range(0, len(vocab), 128):
        b = tok([f"It shows {w}." for w in vocab[i:i + 128]], padding="max_length", max_length=64, truncation=True,
                return_tensors="pt")
        out.append(F.normalize(tm(**b).pooler_output.float(), dim=-1))
    V = torch.cat(out).numpy().astype(np.float16)
    z, tv = np.load(f"{ROOT}/text.npz"), np.load(f"{ROOT}/text_vecs.npy", mmap_mode="r")
    u = next(u for u in range(1000) if (z["part"][z["off"][u]:z["off"][u + 1]] == 3).any())
    seg = z["seg"][z["off"][u]:z["off"][u + 1]][z["part"][z["off"][u]:z["off"][u + 1]] == 3]
    best = (tv[seg].astype(np.float32) @ V.astype(np.float32).T).max(1)
    print(f"{len(vocab)} nouns; image {u}'s {len(seg)} tags segments match at cos {best.min():.4f}-{best.max():.4f}")
    np.save(f"{ROOT}/noun_vecs.npy", V)


if __name__ == "__main__":
    main()
