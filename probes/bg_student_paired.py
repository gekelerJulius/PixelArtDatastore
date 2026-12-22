"""Entry 106: the distilled SegFormer-b0 against ToonOut@512, paired on the
f:fg cards the owner called right, so a tie in the count gets a bound.

    .venv/bin/python probes/bg_student_paired.py [n_train]

Reads `probes/bg_student.py`'s `segformer_b0_512.pt`. The discordant cards are
what the count hides, and the bootstrap is of the difference in the share kept
at IoU >= 0.9.
"""
import sys

import numpy as np
sys.path.insert(0, ".")
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

from pad import db as d, bg

N_TRAIN = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
db = d.connect()


class Student(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = SegformerForSemanticSegmentation.from_pretrained(
            "nvidia/segformer-b0-finetuned-ade-512-512", num_labels=1, ignore_mismatched_sizes=True)

    def forward(self, x):
        return [F.interpolate(self.m(pixel_values=x).logits, size=x.shape[-2:], mode="bilinear")]


stu = Student()
stu.load_state_dict(torch.load(f"scratchpad/bg_distill_{N_TRAIN}/segformer_b0_512.pt"))
stu = stu.float().eval().to("cuda")
toon = bg.toonout()

fg = dict(db.execute("""SELECT DISTINCT ON (image_id) image_id, value FROM answers
  WHERE task = 'f:fg' ORDER BY image_id, at DESC""").fetchall())
right = [i for i, v in fg.items() if v == "right"]
fgp = dict(db.execute("SELECT id, clean_path FROM images WHERE id = ANY(?)", (right,)).fetchall())


def iou(a, b):
    u = (a | b).sum()
    return 1.0 if u == 0 else (a & b).sum() / u


def keep(model):
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        return np.array([iou(bg.fg_mask(i), bg.subject(model, fgp[i], bg.fg_mask(i).shape, 512) < 128)
                         for i in right])


a, b = keep(toon), keep(stu)
ka, kb = a >= .9, b >= .9
print(f"{len(right)} rights: ToonOut@512 {ka.sum()}, segformer-b0 {kb.sum()};"
      f" ToonOut only {(ka & ~kb).sum()}, segformer only {(kb & ~ka).sum()}")
r = np.random.default_rng(0)
dd = [(kb[k].mean() - ka[k].mean()) for k in (r.integers(0, len(right), len(right)) for _ in range(5000))]
print(f"segformer - ToonOut share kept: {kb.mean() - ka.mean():+.3f}"
      f" [{np.percentile(dd, 2.5):+.3f}, {np.percentile(dd, 97.5):+.3f}]")
print(f"median IoU: ToonOut {np.median(a):.3f}, segformer {np.median(b):.3f}; < 0.5: {(a < .5).sum()} / {(b < .5).sum()}")
for i, x, y in zip(right, a, b):
    if (x >= .9) != (y >= .9):
        print(f"  {i}: ToonOut {x:.3f}, segformer {y:.3f}")
