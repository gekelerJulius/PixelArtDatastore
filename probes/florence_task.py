"""Entry 2: which Florence-2 task token?

`caption.florence` sends `<MORE_DETAILED_CAPTION>`; on the 150 hardest images
`<CAPTION>` won at half the cost, measured on failures only. Both tokens over
the hand-written subjects, in memory - a backend benched through `pad bench
caption` stores its captions, and challenger rows already leak into merge
prompts and /label cards that way. Three numbers per token, paired:

* subj@12 against the hand-written subject;
* the align cosine (`align.MODEL`'s text tower against the stored image vector)
  - the stage's own grounding score, and what the entry named;
* ms per image, with the card beside it.

The stored `florence2` caption is scored too, as the check that the fresh
`<MORE_DETAILED_CAPTION>` arm reproduces what the corpus holds.

    ./gpu-job.sh florence-task env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.florence_task
"""
import time

import numpy as np

from pad import align, bench, caption, embed
from pad import db as dbmod

TOKENS = ("<MORE_DETAILED_CAPTION>", "<CAPTION>")


def paired(a, b, boots=2000):
    rng = np.random.default_rng(0)
    d = [a[k].mean() - b[k].mean() for k in (rng.integers(0, len(a), len(a)) for _ in range(boots))]
    return a.mean() - b.mean(), *np.percentile(d, [2.5, 97.5])


def main():
    db = dbmod.connect()
    ids, paths, truth, _, _ = bench.evalset(db, 10_000, source="opus")
    keep = [k for k in range(len(ids)) if bench.subject_words(truth[k])]
    ids, paths, truth = [ids[k] for k in keep], [paths[k] for k in keep], [truth[k] for k in keep]
    img = {i: np.frombuffer(e, np.float32) for i, e in db.execute(
        "SELECT image_id, embedding FROM emb_image WHERE image_id IN (%s)" % ",".join(map(str, ids)))}
    stored = dict(db.execute("SELECT image_id, text FROM captions WHERE model = 'florence2'"
                             " AND image_id IN (%s)" % ",".join(map(str, ids))))
    ims = [caption.prepare(p) for p in paths]
    ok = [k for k, im in enumerate(ims) if im is not None and ids[k] in img]
    print(f"{len(ok)} hand-written subjects with a decodable file and a vector", flush=True)

    def score(caps):
        hit = np.array([bench.subject_hit(caps[k], truth[k], bench.BUDGET) for k in ok], float)
        T = embed.query_text([align.phrase("florence2", caps[k]) for k in ok], align.MODEL)
        cos = np.array([img[ids[k]] @ t for k, t in zip(ok, T)])
        return hit, cos

    caps = {"stored": [stored.get(i, "") for i in ids]}
    rates = {}
    list(caption.florence([ims[k] for k in ok[:32]]))              # load + warm, not a rate
    for tok in TOKENS:
        with bench.card() as smi:
            t0 = time.time()
            got = list(caption.florence((ims[k] for k in ok), task=tok))
            secs = time.time() - t0
        caps[tok] = [""] * len(ids)
        for k, c in zip(ok, got):
            caps[tok][k] = c
        rates[tok] = (secs / len(ok) * 1000, smi)
    res = {name: score(c) for name, c in caps.items()}
    base_hit, base_cos = res["<MORE_DETAILED_CAPTION>"]
    for name, (hit, cos) in res.items():
        line = (f"  {name:<24} subj@12 {hit.mean():.3f}  align cos {cos.mean():.4f}"
                f"  words {np.mean([len(caps[name][k].split()) for k in ok]):.0f}")
        if name in rates:
            ms, smi = rates[name]
            line += f"  {ms:.0f} ms/img | card {smi.get('util', 0):.0f}% {smi.get('watts', 0):.0f}W"
        if name != "<MORE_DETAILED_CAPTION>":
            line += ("  | vs detailed: subj {:+.3f} [{:+.3f}, {:+.3f}]".format(*paired(hit, base_hit))
                     + "  cos {:+.4f} [{:+.4f}, {:+.4f}]".format(*paired(cos, base_cos)))
        print(line, flush=True)


if __name__ == "__main__":
    main()
