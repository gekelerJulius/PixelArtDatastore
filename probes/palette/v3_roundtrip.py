"""G0's gate on data v3 (part 37): rows decode back to their source exactly. For N random rows: every pixel the row
keeps opaque has the source's RGB at the same place with alpha >= 128, and every source pixel with alpha < 128 is
CLEAR (the stand-in fills one_data made clear are the one allowed difference, counted).
    python probes/palette/v3_roundtrip.py [N]"""
import sys

import numpy as np
from PIL import Image

sys.path[:0] = [".", "probes/palette"]
from one_data import OUT, decode


def main(n=400):
    from pad import db
    ids, ix, place = np.load(f"{OUT}/ids.npy"), np.load(f"{OUT}/index.npy"), np.load(f"{OUT}/place.npy")
    pals, blob = np.load(f"{OUT}/pals.npy", mmap_mode="r"), np.memmap(f"{OUT}/maps.bin", np.uint8, "r")
    rows = np.random.default_rng(0).choice(len(ids), n, replace=False)
    path = dict(db.connect().execute("SELECT id, clean_path FROM images WHERE id = ANY(?)",
                                     ([int(i) for i in ids[rows]],)).fetchall())
    exact, made_clear, bad = 0, [], []
    for r in rows:
        o, ln, h, w = ix[r]
        y, x, _, _ = place[r]
        got = decode(blob[o:o + ln], h, w, np.asarray(pals[r]))
        src = np.asarray(Image.open(path[int(ids[r])]).convert("RGBA"))[y:y + h, x:x + w]
        op = got[..., 3] > 0
        ok = src.shape == got.shape and (src[op][:, :3] == got[op][:, :3]).all() and (src[op][:, 3] >= 128).all() \
            and not (op & (src[..., 3] < 128)).any()
        exact += ok
        if ok:
            made_clear.append(((~op) & (src[..., 3] >= 128)).mean())
        else:
            bad.append(int(r))
    print(f"{exact}/{n} rows exact on every opaque pixel; stand-in fill made clear in {np.mean(np.array(made_clear) > 0):.1%} "
          f"of them; failures {bad[:10]}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 400)
