"""Does telling qwen3-vl what we already measured help it name the subject?

The captioner's prompt was the same for every image, although the row already
knows things the model has to guess from pixels: how small the drawing really
is (`native_w`/`native_h`, which clean restored) and whether most of the canvas
is transparent (`alpha_ratio`) - `prepare` drops alpha, so a clear background
reaches the model as whatever RGB sat under it. Each arm prepends one of those
facts to the stage's PROMPT; the score is `bench.subject_hit` at the 12-word
budget on the hand-labelled subjects (`evalset(source='opus')`), paired
against the bare prompt, with a bootstrap CI on the difference. It also counts
captions that describe a background colour on the mostly-transparent rows.

    PYTHONPATH=$PWD .venv/bin/python probes/caption_facts.py 800
"""
import re
import sys

import numpy as np

from pad import bench, caption, db as dbmod

N = int(sys.argv[1]) if len(sys.argv) > 1 else 800
CLEAR = 0.3   # alpha_ratio above which "transparent background" is stated


def facts(r, size, alpha):
    out = []
    if size:
        out.append(f"It was drawn at {r['w']}x{r['h']} pixels.")
    if alpha and r["alpha_ratio"] > CLEAR:
        out.append("Its background is transparent (it may show as black), "
                   "so do not describe a background colour.")
    return " ".join(out)


def main():
    db = dbmod.connect()
    ids, paths, truth, _, _ = bench.evalset(db, N, source="opus")
    meta = {r["id"]: r for r in db.execute(
        "SELECT id, coalesce(native_w, width) w, coalesce(native_h, height) h,"
        " alpha_ratio FROM images WHERE id = ANY(?)", (list(ids),))}
    ims = [caption.prepare(p) for p in paths]
    keep = [i for i, im in enumerate(ims) if im is not None and bench.subject_words(truth[i])]
    arms = {"base": (0, 0), "size": (1, 0), "alpha": (0, 1), "both": (1, 1)}
    hits, bg = {}, {}
    clear = [i for i in keep if meta[ids[i]]["alpha_ratio"] > CLEAR]
    for name, (s, a) in arms.items():
        pr = []
        for i in keep:
            im = ims[i].copy()
            f = facts(meta[ids[i]], s, a)
            im.info["prompt"] = f"{f} {caption.PROMPT}" if f else caption.PROMPT
            pr.append(im)
        got = list(caption.llamaswap(pr))
        hits[name] = np.array([bench.subject_hit(c, truth[i], bench.BUDGET)
                               for c, i in zip(got, keep)], float)
        bg[name] = np.mean([bool(re.search(r"\b(black|white|dark|solid)\b[^.]{0,20}background", got[keep.index(i)], re.I))
                            for i in clear])
        print(name, f"n={len(keep)} subject={hits[name].mean():.3f}"
              f" bg-colour on {len(clear)} clear rows={bg[name]:.3f}", flush=True)
        if name != "base":
            d = hits[name] - hits["base"]
            rng = np.random.default_rng(0)
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            print(f"  vs base {d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f},"
                  f"{np.percentile(bs, 97.5):+.3f}]", flush=True)


if __name__ == "__main__":
    main()
