"""Entry 127's attachment bank: which training alpha sprites are a thing worn or
held (hat, helmet, weapon, shield, crown, hair) and which are a bearer
(character, creature), by SigLIP2 zero-shot over their stored `emb_image`
vectors. `objects_m2f.py --tree` lays an item overlapping a bearer's edge as
one top-level object with two children - the owner's joins (a hat, hair or a
held item parted from its bearer, ~48 of the m2f2/hard wrongs) with an exact
label. Writes `scratchpad/obj_attach.json` and a contact sheet of 100 items
and 50 bearers to check by eye before anything trains on it.

    .venv/bin/python probes/objects_attach.py
"""
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
sys.path.insert(0, "probes")

import numpy as np
from PIL import Image

from pad import dupes, embed
from objects_bank import SPR, db, sprite

ITEMS = ["sword", "hat", "helmet", "shield", "gun", "bow", "axe", "magic staff", "crown", "spear",
         "hammer", "hood", "wig of hair", "backpack", "cape", "dagger", "wizard hat", "pickaxe"]
BEARERS = ["character", "person", "knight", "warrior", "monster", "animal", "creature", "robot"]
OTHER = ["tree", "building", "tile", "landscape", "text", "food", "potion", "coin", "gem", "rock",
         "furniture", "plant", "vehicle", "icon", "chest", "heart", "bush", "door", "flag", "key"]
OUT = Path("scratchpad/obj_attach.json")

if __name__ == "__main__":
    names = ITEMS + BEARERS + OTHER
    t = embed.query_text([f"pixel art {n}" for n in names])
    # both splits: a sprite keeps its bank's hash split (id % 10), so held-out trees are built from held-out sprites
    ids = [i for i, _ in SPR[0] + SPR[1]]
    vid, v = dupes.vectors(db, where=f"image_id = ANY('{{{','.join(map(str, ids))}}}'::bigint[])")
    s = np.asarray(v, np.float32) @ t.T
    # ranked by the margin over the best other group: by its top score alone
    # the item side was ~85% characters holding the item (contact sheet,
    # 2026-10-06), since "pixel art sword" fits a swordsman too
    a, b = len(ITEMS), len(ITEMS) + len(BEARERS)
    group = {"item": (s[:, :a], np.maximum(s[:, a:b].max(1), s[:, b:].max(1))),
             "bearer": (s[:, a:b], np.maximum(s[:, :a].max(1), s[:, b:].max(1)))}
    path = dict(SPR[0] + SPR[1])
    kind = {}
    for g, (own, other) in group.items():
        margin = own.max(1) - other
        kind[g] = [(int(vid[k]), names[(0 if g == "item" else a) + own[k].argmax()], float(margin[k]))
                   for k in np.argsort(-margin) if margin[k] > 0]
    print({g: len(v) for g, v in kind.items()}, "of", len(vid), "sprites with a vector", flush=True)
    KEEP = {g: int(next((x[7:] for x in sys.argv if x.startswith(f"--{g}=")), 0)) for g in kind}
    OUT.write_text(json.dumps({g: [i for i, _, _ in v[:KEEP[g] or None]] for g, v in kind.items()}))
    # contact sheets: 15 per band of the ranking, so where it degrades shows.
    # By eye (2026-10-06): items are ~13/15 to rank 600, ~9/15 at 800 and
    # characters past 1,200 (--item=880 over both splits, ~800 of them
    # training); bearers are creatures and
    # characters in every band, sheets dropped where a sprite is laid
    cells = []
    for g, bands in (("item", (0, 100, 200, 400, 600, 800, 1200, 1600)), ("bearer", (0, 2000, 5000, 10000))):
        for k in [b0 + j for b0 in bands for j in range(15) if b0 + j < len(kind[g])]:
            i, name, _ = kind[g][k]
            sp = sprite(path[i])
            if sp is None:
                continue
            a = Image.fromarray(sp[0])
            a.thumbnail((64, 64), Image.NEAREST)
            c = Image.new("RGBA", (68, 68), (60, 60, 60, 255) if g == "item" else (30, 60, 90, 255))
            c.alpha_composite(a, ((68 - a.width) // 2, (68 - a.height) // 2))
            cells.append((c, f"{g} #{k} {name}"))
    sheet = Image.new("RGB", (68 * 15, 68 * (-(-len(cells) // 15))))
    for k, (c, _) in enumerate(cells):
        sheet.paste(c.convert("RGB"), ((k % 15) * 68, (k // 15) * 68))
    sheet.save("scratchpad/obj_attach.png")
    print("\n".join(f"{k}: {lbl}" for k, (_, lbl) in enumerate(cells)), flush=True)
