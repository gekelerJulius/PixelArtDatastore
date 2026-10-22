"""TODO 161's bench: 256 matched captions, so a C2ST interval is about +-0.05 and not +-0.1.

The caption LoRA holds out only its first 64 images (iris_caption.N_EVAL), and on
2026-10-22 every row `iris_caption.rows()` selects was already in `data.pkl` (26,218 of
26,218), so there is no unseen image under the same gate, pref, size and caption model.
The other 192 are training images, drawn with a fixed seed, with the prompt exactly as
training saw it. The leak that risks is memorisation: a training caption pulling its own
image back, which would read as "indistinguishable". It is measured instead of assumed:
`prompt_follow.py` on this bench prints each fake's cos to its own real, held-out rows
against training rows (`HELD` below), and a gap there is the leak's size.

  taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/bench256.py

writes scratchpad/matched256/{prompts,real_ids}.json, data.pkl ([id, rgb, caption], the
reals for c2st's C2ST_DATA) and style.pkl ({id: iris_caption.style}). The first 64 are
tags2.json's prompts unchanged, so the 64 bench is a prefix of this one.
"""
import json
import os
import pickle
import random

import numpy as np

OUT = "scratchpad/matched256"
N, HELD = 256, 64


def main():
    from probes import iris_caption as ic
    ds = [r for r in ic.data() if r[1].shape[0] * r[1].shape[1] <= ic.AREA]
    tg = ic.tagged(ds)
    old = json.load(open("scratchpad/matched/tags2.json"))
    assert [p[0] for p in old] == [c for _, _, c in tg[:HELD]]
    reals = tg[:HELD] + random.Random(0).sample(tg[HELD:], N - HELD)
    os.makedirs(OUT, exist_ok=True)
    json.dump([[c, int(a.shape[0]), int(a.shape[1])] for _, a, c in reals], open(f"{OUT}/prompts.json", "w"))
    json.dump([int(i) for i, _, _ in reals], open(f"{OUT}/real_ids.json", "w"))
    with open(f"{OUT}/data.pkl", "wb") as fh:
        pickle.dump(reals, fh)
    with open(f"{os.path.dirname(ic.DATA)}/style.pkl", "rb") as fh:
        style = pickle.load(fh)
    with open(f"{OUT}/style.pkl", "wb") as fh:
        pickle.dump({i: style[i] for i, _, _ in reals}, fh)
    side = np.array([max(a.shape[:2]) for _, a, _ in reals])
    print(f"{len(reals)} reals, side >= 144: {np.mean(side[:HELD] >= 144):.2f} held out, "
          f"{np.mean(side[HELD:] >= 144):.2f} drawn", flush=True)


if __name__ == "__main__":
    main()
