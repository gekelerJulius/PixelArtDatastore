"""Do the stored vectors survive a dependency upgrade?

A torch/transformers bump is only free if the encoder is bit-comparable
afterwards: `emb_image` is 1.19M stored SigLIP2 vectors and every threshold in
`notpix`, `dupes`, the outlier scores, sheetness and `align.GATE` is calibrated
on them. A silent numerical shift would not error anywhere - it would move five
thresholds at once, which is the failure this probe exists to refuse.

Run it before the upgrade to write the baseline, and after to score against it:

    .venv/bin/python probes/depshift.py before
    .venv/bin/python probes/depshift.py after

CLAUDE.md's rule about a null result applies to the answer: report the minimum
cosine over the sample, not the mean, and read it against what a *wrong*
neighbour costs on the same scale (p50 0.98980 between duplicates, § 13).
"""
import subprocess
import sys

import numpy as np

sys.path.insert(0, ".")
from pad import db, embed

OUT = "probes/depshift-%s.npy"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 256
mode = sys.argv[1] if len(sys.argv) > 1 else "before"

d = db.connect()
# ordered by id so the two runs see the same images in the same order without
# storing the paths beside the vectors.
paths = [r[0] for r in d.execute(
    "SELECT COALESCE(clean_path, path) FROM images WHERE clean_path IS NOT NULL"
    f" AND id IN (SELECT image_id FROM emb_image) ORDER BY id LIMIT {N}")]
vecs = np.vstack([v for _, v in embed.image_batches(paths, model_name="siglip2")])
ver = subprocess.run([sys.executable, "-c", "import torch, transformers;"
                      "print(torch.__version__, transformers.__version__)"],
                     capture_output=True, text=True).stdout.strip()
np.save(OUT % mode, vecs)
print(f"{mode}: {vecs.shape} on {ver}")

if mode == "after":
    old = np.load(OUT % "before")
    assert old.shape == vecs.shape, (old.shape, vecs.shape)
    n = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
    cos = (n(old) * n(vecs)).sum(1)
    print(f"cosine old-vs-new over {len(cos)} images:"
          f" min {cos.min():.6f}  p50 {np.median(cos):.6f}  mean {cos.mean():.6f}")
    print("verdict:", "vectors survive" if cos.min() > 0.9999 else
          "SHIFTED - stored vectors are not comparable, do not keep this upgrade")
