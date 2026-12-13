"""Palette-choice ceiling (TODO 180): re-snap an arm's draws onto each prompt's matched real's own exact palette
(nearest colour in Oklab), written as a new arm for iris_crossplay's frozen critics. If even the oracle palette
leaves the crop critic's AUC where it was, the ragged many-shade gradients are drawn by the network and no learned
or retrieved palette can fix them."""
import json, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from probes.pixcolor import oklab

B = "scratchpad/scene128"


def main(arm):
    from pad import db
    src = Path("scratchpad/iris_palsample") / arm
    out = src.parent / f"{arm}_realpal"
    out.mkdir(exist_ok=True)
    want = json.loads(Path(f"{B}/real_ids.json").read_text())
    paths = dict(db.connect().execute(f"SELECT id, COALESCE(clean_path, path) FROM images WHERE id IN ({','.join(map(str, want))})").fetchall())
    lab = lambda a: oklab(torch.from_numpy(a.astype(np.float32) / 127.5 - 1))  # noqa: E731
    for k, i in enumerate(want):
        a = np.asarray(Image.open(src / f"pal_{k:03d}.png").convert("RGB"))
        r = Image.open(paths[i]).convert("RGBA")
        ra = np.asarray(r)
        pal = np.unique(ra[ra[..., 3] > 0][:, :3], axis=0)  # alpha is not a colour
        idx = torch.cdist(lab(a).reshape(-1, 3), lab(pal)).argmin(1).numpy()
        Image.fromarray(pal[idx].reshape(a.shape).astype(np.uint8)).save(out / f"pal_{k:03d}.png")
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
