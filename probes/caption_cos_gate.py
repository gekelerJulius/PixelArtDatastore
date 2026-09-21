"""Does cos(SigLIP2 image, SigLIP2 text of its own caption) find bad captions?

The routing idea: caption everything with the fast model, then spend a slow
second opinion only on the least-similar pairs. That is only worth building if
the cosine ranks a wrong subject below a right one on the *same* labelled draw
subj@12 is scored on - the 0.978 right-vs-wrong AUC in entry 78 is a different,
much easier question (a caption swapped in from another image), and a score
that high there says nothing about a caption that is merely vague.

Note the spaces: `emb_text` is Qwen3-Embedding and is NOT comparable with
`emb_image`. The only shared space is SigLIP2's own text tower,
`embed.query_text`, at 64 tokens - which is why this is a probe and not a join.

    taskset -c 8-19 env PAD_DEVICE=cpu PYTHONPATH=$PWD .venv/bin/python \
        probes/caption_cos_gate.py 300
"""
import sys

import numpy as np

from pad import bench, db, embed


def main(n=300):
    d = db.connect()
    ids, _, truth, _, _ = bench.evalset(d, n, source="opus")
    rows = dict(d.execute(
        "SELECT image_id, COALESCE(max(text) FILTER (WHERE model='merged'),"
        " string_agg(text, ' ')) FROM captions WHERE image_id = ANY(?)"
        " GROUP BY image_id", (list(ids),)).fetchall())
    vecs = dict(d.execute("SELECT image_id, v FROM emb_image"
                          " WHERE image_id = ANY(?)", (list(ids),)).fetchall())
    keep = [(i, y) for i, y in zip(ids, truth)
            if rows.get(i) and vecs.get(i) is not None and bench.subject_words(y)]
    caps = [rows[i] for i, _ in keep]
    img = np.array([vecs[i].to_numpy().astype(np.float32) for i, _ in keep])
    img /= np.linalg.norm(img, axis=1, keepdims=True)
    cos = np.einsum("ij,ij->i", img, embed.query_text(caps))
    hit = np.array([bench.subject_hit(c, y, bench.BUDGET) for c, (_, y) in zip(caps, keep)])

    from scipy.stats import mannwhitneyu
    auc = mannwhitneyu(cos[hit == 1], cos[hit == 0]).statistic / ((hit == 1).sum() * (hit == 0).sum())
    print(f"n={len(keep)}  right {int(hit.sum())}  AUC {auc:.3f}"
          f"  cos {cos.mean():.3f} +- {cos.std():.3f}")
    # what the routing would actually buy: of the worst q%, how many are wrong?
    for q in (0.1, 0.2, 0.3):
        k = cos <= np.quantile(cos, q)
        print(f"  worst {q:.0%}: {(~hit[k].astype(bool)).sum():>3} of {k.sum()} wrong"
              f"  ({1 - hit[k].mean():.2f} vs {1 - hit.mean():.2f} base)"
              f"  catches {(~hit[k].astype(bool)).sum() / max((hit == 0).sum(), 1):.0%} of all wrong")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
