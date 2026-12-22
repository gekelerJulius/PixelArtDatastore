"""Does a draw write its prompt into the picture? W_TXT and W_MAT both pull on SigLIP2, which reads lettering, so a
generator can buy prompt alignment by writing the subject's name (owner, 2026-10-31: text is fine "as long as it's not
only text"). Two reads per draw dir, on the bench prompts that quote no text:

  * the share of draws with OCR'd text against the reals' share (RapidOCR, objects_text's boxes), paired per prompt;
  * CLIP B/32 draw - real (prompt_clip) on the draws OCR found no text in, so alignment bought by lettering drops out.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu OMP_NUM_THREADS=12 \\
        .venv/bin/python probes/draw_text.py DRAWDIR [DRAWDIR ...]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from objects_text import ocr_input, text_boxes  # noqa: E402
from prompt_clip import BENCH, boot, load, vecs  # noqa: E402


def has_text(engine, path):
    from pad import bg
    return bool(text_boxes(engine, ocr_input(bg.open_rgba(path))))


def main(dirs):
    from rapidocr import RapidOCR
    from pad import db, util
    engine = RapidOCR(params={"Global.log_level": "error"})
    prompts = [p[0] for p in json.load(open(f"{BENCH}/prompts.json"))]
    titles = [p.split("\n\n")[0] for p in prompts]
    ids = json.load(open(f"{BENCH}/real_ids.json"))
    keep = [j for j, p in enumerate(prompts) if not any(q in p for q in "\"“”")]  # a quoted string asks for text
    path = {r[0]: r[1] for r in db.connect().execute(
        f"SELECT id, clean_path FROM images WHERE id IN ({','.join(map(str, ids))})")}
    rt = np.array([has_text(engine, path[ids[j]]) for j in keep])
    R, T = vecs([load(path[i]) for i in ids], titles)
    cr = (R * T).sum(1)
    print(f"{len(keep)}/{len(ids)} prompts quote no text; reals with text {rt.sum()}/{len(keep)}"
          " [%.3f, %.3f]" % util.ci(int(rt.sum()), len(keep)))
    for d in dirs:
        ft = np.array([has_text(engine, f"{d}/pal_{j:03d}.png") for j in keep])
        F, _ = vecs([load(f"{d}/pal_{j:03d}.png") for j in range(len(ids))], titles)
        clean = np.array([j for j, t in zip(keep, ft) if not t])
        gap = (F * T).sum(1) - cr
        print(f"{os.path.basename(d.rstrip('/'))}  draws with text {ft.sum()}/{len(keep)} [%.3f, %.3f]"
              "  draw - real %+.3f [%+.3f, %+.3f]" % (*util.ci(int(ft.sum()), len(keep)), *boot(ft.astype(float) - rt))
              + "  CLIP draw - real on %d text-free %+.4f [%+.4f, %+.4f]  (all %+.4f)"
              % (len(clean), *boot(gap[clean]), gap.mean()))


if __name__ == "__main__":
    main(sys.argv[1:])
