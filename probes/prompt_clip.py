"""Prompt following read by a model nothing trains against (owner, 2026-10-31). DUO's W_TXT pulls on SigLIP2's image
tower, and the bench's R@1 and cos read that same tower (through pixel_nouns' text tower), so a draw that games SigLIP
- the subject's name written in, say - would score as prompt following there. OpenAI CLIP B/32 shares neither tower.
Per draw dir: CLIP's image-title cosine against the bench real's for the same title, its R@1 over the 128 titles,
and with two dirs the paired difference, each with a bootstrap CI.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu OMP_NUM_THREADS=12 \\
        .venv/bin/python probes/prompt_clip.py DRAWDIR [BASEDIR]
"""
import json
import os
import sys

import numpy as np

BENCH = os.environ.get("BENCH", "scratchpad/scene128")
REPO = "openai/clip-vit-base-patch32"


def load(path):
    """PATH a file, or a draw's (h, w, 3) uint8 array from samples.npz."""
    from PIL import Image
    im = (Image.open(path) if isinstance(path, str) else Image.fromarray(path)).convert("RGBA")  # a P image's transparency index is not a colour
    bg = Image.new("RGBA", im.size, (0, 0, 0, 255))  # composited on black, as caption.run does
    im = Image.alpha_composite(bg, im).convert("RGB")
    k = max(1, -(-224 // max(im.size)))  # integer NEAREST to >= 224; the last resize is CLIP's own
    return im.resize((im.width * k, im.height * k), Image.NEAREST)


def vecs(images, titles):
    import torch
    from transformers import CLIPModel, CLIPProcessor
    m, p = CLIPModel.from_pretrained(REPO).eval(), CLIPProcessor.from_pretrained(REPO)
    f = lambda o: o if torch.is_tensor(o) else o.pooler_output  # noqa: E731 - transformers 5 wraps the projection
    with torch.inference_mode():
        t = f(m.get_text_features(**p(text=titles, return_tensors="pt", padding=True, truncation=True)))
        v = torch.cat([f(m.get_image_features(**p(images=images[i:i + 32], return_tensors="pt")))
                       for i in range(0, len(images), 32)])
    assert t.shape[1] == v.shape[1] == m.config.projection_dim, (t.shape, v.shape)
    n = lambda x: (x / x.norm(dim=-1, keepdim=True)).numpy()  # noqa: E731
    return n(v), n(t)


def boot(x, n=2000):
    rng = np.random.default_rng(0)
    m = [x[rng.integers(len(x), size=len(x))].mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main(dirs):
    from pad import db
    titles = [p[0].split("\n\n")[0] for p in json.load(open(f"{BENCH}/prompts.json"))]
    ids = json.load(open(f"{BENCH}/real_ids.json"))
    conn = db.connect()
    path = {r[0]: r[1] for r in conn.execute(f"SELECT id, clean_path FROM images WHERE id IN ({','.join(map(str, ids))})")}
    R, T = vecs([load(path[i]) for i in ids], titles)
    cr = (R * T).sum(1)
    print(f"reals        cos {cr.mean():.4f}  R@1 {np.mean((R @ T.T).argmax(1) == np.arange(len(T))):.3f}")
    got = {}
    for d in dirs:
        z = np.load(f"{d}/samples.npz", allow_pickle=True)  # bench.py's rule: the first arm drawn, e.g. given_ for a head draw
        arm = next(k for k in z.files if k not in ("jobs", "cfg", "resid") and not k.startswith("raw_"))
        # gen-draw writes only samples.npz since the pad/gen refactor; this read PNGs and died unseen behind the
        # bench's grep, so every bench since has quoted the reals' own R@1 line as the draws'
        F, _ = vecs([np.asarray(z[arm][j]) for j in range(len(ids))], titles)
        got[d] = cf = (F * T).sum(1)
        print(f"{os.path.basename(d.rstrip('/'))}  cos {cf.mean():.4f}  R@1 {np.mean((F @ T.T).argmax(1) == np.arange(len(T))):.3f}"
              "  draw - real %+.4f [%+.4f, %+.4f]" % boot(cf - cr))
    if len(dirs) == 2:
        print("%s - %s  %+.4f [%+.4f, %+.4f]" % (dirs[0], dirs[1], *boot(got[dirs[0]] - got[dirs[1]])))


if __name__ == "__main__":
    main(sys.argv[1:])
