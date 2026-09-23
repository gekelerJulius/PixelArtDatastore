"""Slot 7: does LocateAnything-3B beat a whole-image cosine at "is it there"?

Same instrument class as SAM3 - a VLM that emits `<box>` - so it arrives with
SAM3's prior and gets SAM3's gate: `verify.triples`' negative control on the
`opus` draw at seed 0, which is the same 200 rows probes/sam3probe.py ran and
§ 14p's 0.9348 cosine was measured on. Nothing here is a new metric.

Two scores per prompt, because § 14n's lesson was that they separate:
`presence` - did it return any box at all - and `area`, the box as a fraction
of the image. SAM3 scored 0.697 on the first and 0.557 on the second.

Writes locateprobe.json in this directory; `pad verify locate` reads it back
and never loads the model (verify.replay).

Presence is 0/1 here, unlike SAM3's clamped sigmoid: this model's confidence
lives inside a parallel-decoded block and the released `generate` does not hand
it out. AUC ranks the ties at 0.5, and `pad verify`'s `dec`/`acc` columns say
how many pairs it separated at all, which is the honest reading of a binary
scorer.
"""
import json
import os
import re
import sys
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pad import bench, caption, db as padb, verify

MODEL = os.environ.get("LOCATE_MODEL", "nvidia/LocateAnything-3B")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
OUT = os.path.join(os.path.dirname(__file__), "locateprobe.json")
DEVICE = os.environ.get("PAD_DEVICE", "cuda")

d = padb.connect()
rows = verify.triples(d, N, "opus", seed=0)

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
proc = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModel.from_pretrained(MODEL, dtype=torch.bfloat16,
                                  trust_remote_code=True).to(DEVICE).eval()


def ask(im, word):
    """One grounding call. Returns (any box, largest box as a fraction of area)."""
    msg = [{"role": "user", "content": [
        {"type": "image", "image": im},
        {"type": "text", "text": "Locate a single instance that matches the"
                                 f" following description: {word}."}]}]
    text = proc.py_apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    images, videos = proc.process_vision_info(msg)
    inp = proc(text=[text], images=images, videos=videos, return_tensors="pt").to(DEVICE)
    with torch.inference_mode():
        resp = model.generate(
            pixel_values=inp["pixel_values"].to(torch.bfloat16),
            input_ids=inp["input_ids"], attention_mask=inp["attention_mask"],
            image_grid_hws=inp.get("image_grid_hws"), tokenizer=tok,
            # the card's own recommendation: hybrid, and enough budget that a
            # truncated answer is not read as an absent object.
            max_new_tokens=2048, use_cache=True, generation_mode="hybrid",
            do_sample=False, verbose=False)
    ans = resp[0] if isinstance(resp, tuple) else resp
    ans = ans if isinstance(ans, str) else str(ans)
    box = [[int(g) / 1000 for g in m.groups()] for m in
           re.finditer(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>", ans)]
    area = max((abs(x2 - x1) * abs(y2 - y1) for x1, y1, x2, y2 in box), default=0.0)
    return float(bool(box)), float(area), ans


out = []
with bench.card() as smi:
    for k, (i, p, w, f) in enumerate(rows):
        im = caption.prepare(p)
        if im is None:
            continue
        # the same 768px cap `caption.llamaswap` feeds the VLM stage: this is
        # a native-resolution tower, and a 2048px sheet is ~5,000 visual
        # tokens, whose logits alone are 2.97 GiB at a 152k vocabulary (OOM on
        # a 12GB card). Capping here keeps the prompt the pipeline's shape.
        if max(im.size) > caption.LLM_MAX_PX:
            im.thumbnail((caption.LLM_MAX_PX, caption.LLM_MAX_PX), Image.NEAREST)
        tp, ta, ans = ask(im, w)
        fp, fa, _ = ask(im, f)
        out.append({"id": i, "true": w, "false": f, "t_presence": tp,
                    "f_presence": fp, "t_area": ta, "f_area": fa, "answer": ans})
        if k % 20 == 0:            # a phase that prints nothing is a phase
            print(f"  {k}/{len(rows)}  {w}->{tp:.0f} {f}->{fp:.0f}", flush=True)
json.dump({"model": MODEL, "n": len(out), "rows": out}, open(OUT, "w"))

# two calls an image, which is what the corpus cost would be: one tag, verified.
print(bench.rate(smi, 2 * len(out), corpus=None))
for field in ("presence", "area"):
    t = np.array([x["t_" + field] for x in out])
    f = np.array([x["f_" + field] for x in out])
    a, n = verify.auc(t, f)
    lo, hi = verify.ci(t, f)
    dec, acc = verify.decided(t, f)
    print(f"{field:9} AUC={a:.4f} [{lo:.3f}, {hi:.3f}]  n={n}"
          f"  decided={dec:.3f} acc={acc:.3f}")
print(f"wrote {OUT}: pad verify cosine,locate,locate:area,sam3 -n {N}")
