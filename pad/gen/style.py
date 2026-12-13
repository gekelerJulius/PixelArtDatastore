"""The style line appended to every caption, measured from the image, so a prompt can ask for dither, crispness,
density and a colour budget. Nothing in a qwen3-vl caption says "dithered" or "crisp", so before this the model
averaged towards smooth shading and no prompt could ask for anything else (16.8% of the set is dithered; the
untagged LoRA drew 0-3%, § 14jx)."""
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pad import util
from pad.gen.colour import SOFT
from pad.gen.data import DIR

DITHER = 0.02  # dither.of above which an image is "dithered"


def style(a):
    """-> (dither share, colour count, soft share, edge share) of a native RGB array; soft is the share of
    neighbour changes smaller than SOFT in Oklab, edge the share of all neighbour pairs that change by more."""
    import torch

    from pad import dither
    from pad.gen.colour import oklab
    lab = oklab(torch.from_numpy(a.astype(np.float32) / 127.5 - 1)).numpy()
    d = np.concatenate([np.linalg.norm(np.diff(lab, axis=0), axis=-1).ravel(),
                        np.linalg.norm(np.diff(lab, axis=1), axis=-1).ravel()])
    edge = float((d >= SOFT).mean()) if len(d) else 0.0
    d = d[d > 1e-6]
    return (dither.of(a.astype(np.int16)), len(np.unique(a.reshape(-1, 3), axis=0)),
            float((d < SOFT).mean()) if len(d) else 0.0, edge)


def tag(st, cuts, ecuts=None):
    """A style line from `style`'s numbers. Softness and detail are by the set's terciles, so each word names a third
    of it and the middle says nothing. The detail words exist because SigLIP's whole fake/real gap was the axis that
    tracks edge share (0.838 -> 0.474 with it projected out, § 14jx), and a word lets a prompt ask for density."""
    dith, n, soft = st[:3]
    parts = ["dithered shading"] if dith > DITHER else []
    if ecuts is not None and len(st) > 3:
        if st[3] >= ecuts[1]:
            parts.append("dense intricate detail")
        elif st[3] <= ecuts[0]:
            parts.append("simple sparse detail")
    if soft <= cuts[0]:
        parts.append("crisp hard-edged shading")
    elif soft >= cuts[1]:
        parts.append("soft smooth shading")
    b = next((b for b in (4, 8, 16, 32, 64) if n <= b), None)
    parts.append(f"a palette of at most {b} colours" if b else "a rich palette")
    s = ", ".join(parts)
    return s[0].upper() + s[1:] + "."


def tagged(ds):
    """[(id, array, caption)] -> the same with the style line as the caption's last paragraph. Per-image numbers are
    cached by id in DIR/style.pkl; the terciles are this set's."""
    import torch
    path = f"{DIR}/style.pkl"
    got = {}
    if os.path.exists(path):
        with open(path, "rb") as f:
            got = pickle.load(f)
    todo = [r for r in ds if len(got.get(r[0], ())) < 4]  # 3-tuples predate the edge share
    # in a pool: serial, the 128-512 px scene set ran under 450 images a minute, 90 min of an idle card for 42k
    with ProcessPoolExecutor(util.cores(), initializer=torch.set_num_threads, initargs=(1,)) as ex:
        for j, (r, st) in enumerate(zip(todo, ex.map(style, (r[1] for r in todo), chunksize=64))):
            got[r[0]] = st
            if j % 5000 == 0:
                print(f"style {j}/{len(todo)}", flush=True)
    if todo:
        with open(path, "wb") as f:
            pickle.dump(got, f)
    cuts = np.percentile([got[r[0]][2] for r in ds], [100 / 3, 200 / 3])
    ecuts = np.percentile([got[r[0]][3] for r in ds], [100 / 3, 200 / 3])
    print(f"style: {np.mean([got[r[0]][0] > DITHER for r in ds]):.3f} dithered, soft terciles {cuts.round(3)}, "
          f"edge terciles {ecuts.round(3)}", flush=True)
    return [(r[0], r[1], f"{r[2]}\n\n{tag(got[r[0]], cuts, ecuts)}") for r in ds]
