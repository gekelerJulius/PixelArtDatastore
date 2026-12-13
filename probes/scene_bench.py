"""The scene bench: 128 matched captions from the scene set, laid out like drawn128 for bench.py.

drawn128 is W's own training rows at 64-192 px, and the owner's 5s have a native long side p50 of
400 (4% <= 192), so nothing on it says how a model draws a scene. These 128 come from
iris_caption's scene set (MIN_SIDE / MAX_SIDE / PREF as below), drawn with a fixed seed past its
N_EVAL rows. A scene run passes HOLD=scratchpad/scene128/real_ids.json, so unlike drawn128 none of
them is a training image and no memorisation check is needed.

  taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD MIN_SIDE=128 MAX_SIDE=512 \\
      .venv/bin/python probes/scene_bench.py

writes scratchpad/scene128/{prompts,real_ids}.json, data.pkl and style.pkl; score with
BENCH=scratchpad/scene128 and the same size env, so bench.py's PRDC pool is the scene set.
"""
import json
import os
import pickle
import random
from pathlib import Path

import numpy as np

OUT, N = os.environ.get("SCENE_BENCH", "scratchpad/scene128"), 128


def main():
    from probes import iris_caption as ic
    assert not ic.SPRITES, "set MIN_SIDE / MAX_SIDE / PREF to the scene set"
    tg = ic.tagged(ic.data())  # every size: the bench is what scenes are, not what a K's token cap admits
    reals = random.Random(0).sample(tg[ic.N_EVAL:], N)
    os.makedirs(OUT, exist_ok=True)
    Path(f"{OUT}/prompts.json").write_text(json.dumps([[c, int(a.shape[0]), int(a.shape[1])] for _, a, c in reals]))
    Path(f"{OUT}/real_ids.json").write_text(json.dumps([int(i) for i, _, _ in reals]))
    with open(f"{OUT}/data.pkl", "wb") as fh:
        pickle.dump(reals, fh)
    with open(f"{os.path.dirname(ic.DATA)}/style.pkl", "rb") as fh:
        style = pickle.load(fh)
    with open(f"{OUT}/style.pkl", "wb") as fh:
        pickle.dump({i: style[i] for i, _, _ in reals}, fh)
    side = np.array([max(a.shape[:2]) for _, a, _ in reals])
    area = np.array([a.shape[0] * a.shape[1] for _, a, _ in reals])
    print(f"{len(reals)} reals of {len(tg)}: long side p25/50/75 {np.percentile(side, [25, 50, 75])}, "
          f"under K 2's token cap {np.mean(area <= 1792 * 64):.2f}", flush=True)


if __name__ == "__main__":
    main()
