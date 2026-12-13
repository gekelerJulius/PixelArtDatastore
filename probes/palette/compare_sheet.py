"""Side-by-side sheet of two As' gate reads on the same windows and seeds (paired draws): real | A | B per cell, so the
owner can judge by eye (owner 2026-11-25: visual perception is part of a decision; the judges can be overfit).

taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.palette.compare_sheet \
    OUT.png SEED "name=read_dir[,read_dir]" "name=read_dir" [N=48] [X=3]"""
import glob
import json
import pickle
import sys

import numpy as np


def draws(dirs, seed):
    for d in sorted(sum((glob.glob(f"{r}/*/") for r in dirs.split(",")), [])):
        sp = json.load(open(f"{d}spec.json"))
        if sp.get("spec", sp).get("seed") == seed:
            return pickle.load(open(f"{d}draws.pkl", "rb"))
    raise SystemExit(f"no seed {seed} in {dirs}")


def main(out, seed, a, b, n=48, x=3):
    from PIL import Image, ImageDraw
    (na, da), (nb, db) = (s.split("=", 1) for s in (a, b))
    za, zb = draws(da, int(seed)), draws(db, int(seed))
    n, x, cols, pad = int(n), int(x), 4, 6
    cell = 64 * x
    W, rows = cols * (3 * cell + 2 * 2 + pad * 3), -(-int(n) // cols)
    im = Image.new("RGB", (W, rows * (cell + pad) + 20), (128, 128, 128))
    dr = ImageDraw.Draw(im)
    for c in range(cols):
        x0 = c * (3 * cell + 4 + pad * 3)
        for k, t in enumerate(("real", na, nb)):
            dr.text((x0 + k * (cell + 2) + 4, 4), t, fill=(255, 255, 255))
    for j in range(n):
        assert (za["real"][j] == zb["real"][j]).all(), "the reads are not on the same windows"
        r, c = divmod(j, cols)
        x0, y0 = c * (3 * cell + 4 + pad * 3), 20 + r * (cell + pad)
        for k, t in enumerate((za["real"][j], za["draw"][j], zb["draw"][j])):
            im.paste(Image.fromarray(t).resize((t.shape[1] * x, t.shape[0] * x), Image.NEAREST), (x0 + k * (cell + 2), y0))
    im.save(out)
    print(out, im.size)


if __name__ == "__main__":
    main(*sys.argv[1:])
