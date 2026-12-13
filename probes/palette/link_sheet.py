"""Shapes only, no colours: two As' drawn links as outline drawings on the same windows and seeds, so B's colour
choices cannot sway the read (owner 2026-11-26). Each cell: real | real's links | A1's links | A2's links; a black
line is a cut between two side-by-side pixels (the diagonal links are left out), white is inside, grey outside.

taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.palette.link_sheet \
    OUT.png SEED "name=read_dir[,read_dir]" "name=read_dir" [N=48] [X=4]"""
import glob
import json
import pickle
import sys

import numpy as np


def read(dirs, seed):
    for d in sorted(sum((glob.glob(f"{r}/*/") for r in dirs.split(",")), [])):
        sp = json.load(open(f"{d}spec.json"))
        if sp.get("spec", sp).get("seed") == seed:
            return np.load(f"{d}links.npz"), pickle.load(open(f"{d}draws.pkl", "rb"))["real"]
    raise SystemExit(f"no seed {seed} in {dirs}")


def outline(lk, ok, h, w, x):
    """(64, 64, 4) links, valid -> (h x, w x) grey image: white inside, a black line where a right/down link is cut"""
    im = np.full((h * x, w * x), 255, np.uint8)
    for yy, xx in zip(*np.nonzero(ok[:h, :w, 0] & ~lk[:h, :w, 0])):  # right link cut: line on the shared column
        im[yy * x:(yy + 1) * x + 1, (xx + 1) * x - 1:(xx + 1) * x + 1] = 0
    for yy, xx in zip(*np.nonzero(ok[:h, :w, 1] & ~lk[:h, :w, 1])):  # down link cut: line on the shared row
        im[(yy + 1) * x - 1:(yy + 1) * x + 1, xx * x:(xx + 1) * x + 1] = 0
    return im


def main(out, seed, a, b, n=48, x=4):
    from PIL import Image, ImageDraw
    (na, da), (nb, db) = (s.split("=", 1) for s in (a, b))
    (la, real), (lb, _) = read(da, int(seed)), read(db, int(seed))
    assert (la["real"] == lb["real"]).all(), "the reads are not on the same windows"
    n, x, cols, pad = int(n), int(x), 3, 8
    cell = 64 * x
    W, rows = cols * (4 * (cell + 2) + pad * 3), -(-n // cols)
    im = Image.new("RGB", (W, rows * (cell + pad) + 20), (128, 128, 128))
    dr = ImageDraw.Draw(im)
    for c in range(cols):
        for k, t in enumerate(("real", "real links", na, nb)):
            dr.text((c * (4 * (cell + 2) + pad * 3) + k * (cell + 2) + 4, 4), t, fill=(255, 255, 255))
    for j in range(n):
        r, c = divmod(j, cols)
        x0, y0 = c * (4 * (cell + 2) + pad * 3), 20 + r * (cell + pad)
        h, w = real[j].shape[:2]
        ok = la["valid"][j]
        cells = [np.asarray(Image.fromarray(real[j]).resize((w * x, h * x), Image.NEAREST))] + [
            np.repeat(outline(z, ok, h, w, x)[..., None], 3, -1) for z in (la["real"][j], la["drawn"][j], lb["drawn"][j])]
        for k, t in enumerate(cells):
            im.paste(Image.fromarray(t), (x0 + k * (cell + 2), y0))
    im.save(out)
    print(out, im.size)


if __name__ == "__main__":
    main(*sys.argv[1:])
