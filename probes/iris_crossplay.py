"""Cross-play of Iris DUO's saved crop critics against every hour's bench draws (TODO 180): does an old critic
regain accuracy on newer draws? Each row is one frozen critic, each column one hour's 128 draws, each cell the AUC of
real bench images against those draws on the per-image mean logit of fixed crops. A generator that only makes
progress drives every row down left to right; one that cycles brings an old row back up. Critics up to h18 trained on
batch statistics (the Up4 BatchNorm bug) and are read here on their running buffers, so their absolute level is
approximate; the shape of a row is what this reads."""
import json, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from probes.iris_caption import DUO_CROP, Up4

CRIT = Path("scratchpad/iris_scene_k2_duo")
DRAWS = "scratchpad/iris_palsample/s128_duo_{}h_retr_c3s6"
B = "scratchpad/scene128"
N_CROPS = 4


def crops(img, rng):
    x = torch.from_numpy(np.asarray(img.convert("RGB"))).permute(2, 0, 1).float() / 127.5 - 1
    c = min(DUO_CROP, *x.shape[1:])
    return [x[:, y:y + c, z:z + c] for y, z in ((rng.integers(x.shape[1] - c + 1), rng.integers(x.shape[2] - c + 1))
                                                for _ in range(N_CROPS))]


def sets(hours):
    from pad import db
    want = json.loads(Path(f"{B}/real_ids.json").read_text())
    paths = dict(db.connect().execute(f"SELECT id, COALESCE(clean_path, path) FROM images WHERE id IN ({','.join(map(str, want))})").fetchall())
    rng = np.random.default_rng(0)  # the same crops for every critic
    out = {"real": [crops(Image.open(paths[i]), rng) for i in want]}
    for h in hours:
        d = Path(DRAWS.format(h)) if str(h).isdigit() else Path(DRAWS).parent / h  # an hour, or an arm's own name
        out[h] = [crops(Image.open(d / f"pal_{k:03d}.png"), rng) for k in range(len(want))]
    return out


@torch.no_grad()
def score(net, imgs):
    return np.array([net(torch.stack(cs)).float().mean().item() for cs in imgs])


def main(crit_hours, draw_hours):
    torch.set_num_threads(12)
    S = sets(draw_hours)
    net = Up4("resnet18.tv_in1k")
    net.eval()
    print("critic\\draws " + " ".join(f"{h:>5}" for h in draw_hours), flush=True)
    for ch in crit_hours:
        sd = torch.load(CRIT / f"crit_{ch}h.pt", map_location="cpu", weights_only=False)["disc"]
        net.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("pix.")})
        r = score(net, S["real"])
        row = [roc_auc_score(np.r_[np.ones(len(r)), np.zeros(len(r))], np.r_[r, score(net, S[h])]) for h in draw_hours]
        print(f"{ch:>12} " + " ".join(f"{a:5.3f}" for a in row), flush=True)


if __name__ == "__main__":
    ch = sys.argv[1].split(",") if len(sys.argv) > 1 else [f"{h}.0" for h in range(6, 22)]
    dh = sys.argv[2].split(",") if len(sys.argv) > 2 else list(map(str, range(4, 22)))
    main(ch, dh)
