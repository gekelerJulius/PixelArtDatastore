"""Every answered suspects card's file through a registered embedder, to an npz.

A kill-gate for a second image model under the suspects head: the cards are the
sample, 10.8k files, so the question "does DINOv3 see what SigLIP2 misses" is
minutes of card and no corpus pass. The path is the one the card snapshotted
when it was drawn - a rejected card's `images` row is gone and its file is not.
Nothing is written to the store.

    ./gpu-job.sh embed-cards env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.suspects_embed_cards dinov3 OUT.npz
"""
import json
import os
import sys
import time

import numpy as np

from pad import db as dbmod
from pad import embed


def main(model_name, out):
    db = dbmod.connect()
    paths = {}
    for i, v in db.execute(
            "SELECT p.image_id, p.value FROM image_probes p JOIN verdicts v"
            " ON v.image_id = p.image_id AND v.model = 'reject_suspect'"
            " WHERE p.attr = 'reject_suspect'"):
        p = json.loads(v).get("path")
        if p and os.path.exists(p):
            paths.setdefault(p, i)
    todo = list(paths)
    print(f"{len(todo)} card files exist", flush=True)
    ids, vecs, t0 = [], [], time.time()
    for chunk, v in embed.image_batches(todo, batch=32, model_name=model_name):
        ids += [paths[p] for p in chunk]
        vecs.append(v)
        if len(ids) % 1600 < 32:
            print(f"  {len(ids)}/{len(todo)}  {len(ids) / (time.time() - t0):.1f} img/s", flush=True)
    np.savez(out, ids=np.array(ids), V=np.vstack(vecs))
    print(f"done: {len(ids)} vectors, {len(ids) / (time.time() - t0):.1f} img/s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
