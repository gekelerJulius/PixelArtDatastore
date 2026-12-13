"""Entry 2's other half: does the merge name the subject as well from
`<CAPTION>`'s 11 words as from the 86 `<MORE_DETAILED_CAPTION>` gives it?

§ 14dk found the two tokens equal on subj@12 on their own, but `attrs` is what
downstream reads. Two arms over the hand-written subjects, blind, the shipped
`attrs.PROMPT`, paired by image:

* base - the prompt as the stage builds it today, stored `florence2` caption
  included (§ 14dk: the stored rows equal a fresh detailed pass exactly);
* short - the same prompt with that one caption swapped for a fresh
  `<CAPTION>`, every other source untouched.

Nothing is written, as in probes/attrs_arms.py, whose `arm` this reuses.

    ./gpu-job.sh florence-merge env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.florence_merge
"""
import numpy as np

from pad import attrs, bench, caption
from pad import db as dbmod
from probes.attrs_arms import WARM, arm, paired


def main():
    import torch

    db = dbmod.connect()
    ids, paths, truth, _, _ = bench.evalset(db, 10_000, source="opus")
    q = ",".join(map(str, ids))
    rows = {r["id"]: r for r in db.execute(
        "SELECT id, width, height, n_colors, palette, pixel_scale, meta, artist_text, human_medium, alpha_ratio"
        f" FROM images WHERE id IN ({q})")}
    stored = dict(db.execute(f"SELECT image_id, text FROM captions WHERE model = 'florence2' AND image_id IN ({q})"))
    keep = [k for k, i in enumerate(ids) if i in rows and i in stored and bench.subject_words(truth[k])]
    ims = {k: caption.prepare(paths[k]) for k in keep}
    keep = [k for k in keep if ims[k] is not None]

    short = list(caption.florence((ims[k] for k in keep), task="<CAPTION>"))
    caption._loaded.clear()             # qwen3-vl needs the ~9GB Florence is holding
    torch.cuda.empty_cache()

    base, swap = [], []
    for k, s in zip(keep, short):
        p = attrs.build_prompt(db, rows[ids[k]], blind=True)
        old = f"[florence2] {stored[ids[k]]}"
        assert p.count(old) == 1, ids[k]
        base.append(p)
        swap.append(p.replace(old, f"[florence2] {s}"))
    truth = [truth[k] for k in keep]
    print(f"{len(keep)} hand-written subjects with a florence2 row; florence words"
          f" {np.mean([len(stored[ids[k]].split()) for k in keep]):.0f} -> {np.mean([len(s.split()) for s in short]):.0f}",
          flush=True)

    arm(base[:WARM], attrs.CAPTION_SCHEMA)          # the load is not a rate
    hits = {}
    for name, prompts in (("base", base), ("short", swap)):
        caps, secs, smi, (pt, _, et, _, n) = arm(prompts, attrs.CAPTION_SCHEMA)
        hits[name] = np.array([bench.subject_hit(c, t, bench.BUDGET) for c, t in zip(caps, truth)], float)
        line = (f"  {name:<5} subj@12 {hits[name].mean():.3f}  empty {sum(not c for c in caps)}"
                f"  merged words {np.mean([len(c.split()) for c in caps]):.0f}"
                f"  {len(prompts) / secs * 60:.1f} calls/min | card {smi.get('util', 0):.0f}% {smi.get('watts', 0):.0f}W"
                f" | prefill {pt / max(n, 1):.0f} tok/call, decode {et / max(n, 1):.0f} tok/call")
        if name != "base":
            line += "  | vs base {:+.3f} [{:+.3f}, {:+.3f}]".format(*paired(hits[name], hits["base"]))
        print(line, flush=True)
    attrs.unload()


if __name__ == "__main__":
    main()
