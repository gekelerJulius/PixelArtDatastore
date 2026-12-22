"""Multi-reference gate R0: is there a usable set of up to 8 references per prompt, and does combining it land
where real images live? (2026-10-29, docs/generation/multiref-and-tokens.md)

Retrieval is plan_prompts' text search (pixel_nouns text tower against SigLIP2 image vectors, the LoRA's training
pool, the target, its dupe_edges and anything at image cos >= 0.9 to it banned). Per bench prompt it reports:

* relevance: each rank's text score against the score the prompt's own target gets, which is what a correct image
  scores. The share of ranks above the targets' p10 is how many references a threshold would keep;
* information: image cos to the target from the best single reference, and from the normalised mean of the top k.
  If the mean beats the best single one, the set says more about the target than any one member does;
* the blend worry: the mean vector's nearest pool image (members banned) against what real images score (novelty.py
  level 0.885), for the top-8 set and for two random pool images, the off-manifold control.

    taskset -c 8-19 env PAD_DEVICE=cpu MIN_SIDE=128 MAX_SIDE=512 IRIS_K=2 BENCH=scratchpad/scene128 PYTHONPATH=. \
        .venv/bin/python probes/multiref.py
"""
import json
import os

import numpy as np

K = 8


def main():
    import torch

    from pad import db, dupes, embed
    from probes.plan_prompts import POOL
    bench = os.environ.get("BENCH", "scratchpad/scene128")
    prompts = json.load(open(f"{bench}/prompts.json"))
    want = json.load(open(f"{bench}/real_ids.json"))
    conn = db.connect()
    ban = set(want) | {r[0] for r in conn.execute(
        f"SELECT b_id FROM dupe_edges WHERE a_id IN ({','.join(map(str, want))}) UNION "
        f"SELECT a_id FROM dupe_edges WHERE b_id IN ({','.join(map(str, want))})").fetchall()}
    pool = sorted(set(json.load(open(POOL))) - ban)
    ids, V = dupes.vectors(conn, device="cpu", where=f"image_id IN ({','.join(map(str, pool))})")
    V = torch.nn.functional.normalize(V.float(), dim=1)
    T = dict(zip(*dupes.vectors(conn, device="cpu", where=f"image_id IN ({','.join(map(str, want))})")))
    T = torch.nn.functional.normalize(torch.stack([T[i].float() for i in want]), dim=1)
    heads = [cap.split("\n\n")[0] for cap, _, _ in prompts]
    Q = torch.nn.functional.normalize(torch.from_numpy(embed.query_text(heads, "pixel_nouns")).float(), dim=1)
    S = Q @ V.T
    own = (Q * T).sum(1)  # the score a correct image gets
    p10 = float(own.quantile(0.1))
    print(f"{len(ids)} pool rows; own-target text score p10 {p10:.3f} p50 {float(own.median()):.3f}; "
          f"random pool p50 {float(S.median()):.3f} p99 {float(S.quantile(0.99, dim=1).median()):.3f}", flush=True)

    def nn(v, banned):
        c = V @ torch.nn.functional.normalize(v, dim=0)
        c[banned] = -9
        return float(c.max())

    g = torch.Generator().manual_seed(0)
    rows = []
    for k in range(len(prompts)):
        s = S[k].masked_fill(V @ T[k] >= 0.9, -9)
        top = s.topk(K).indices
        r = {"score": s[top].tolist(), "kept": int((s[top] >= p10).sum()),
             "single": float((V[top] @ T[k]).max()), "pair": float((V[top] @ V[top].T).triu(1).sum() / (K * (K - 1) / 2))}
        for m in (1, 2, 4, 8):
            r[f"mean{m}"] = float(torch.nn.functional.normalize(V[top[:m]].mean(0), dim=0) @ T[k])
        r["nn_set"] = nn(V[top].mean(0), top)
        two = torch.randint(len(ids), (2,), generator=g)
        r["nn_rand2"] = nn(V[two].mean(0), two)
        r["nn_rank1"] = nn(V[top[0]], top[:1])
        rows.append(r)

    def q(key):
        a = np.array([r[key] for r in rows])
        return f"p50 {np.median(a):.3f} [p10 {np.quantile(a, 0.1):.3f}, p90 {np.quantile(a, 0.9):.3f}]"
    kept = np.array([r["kept"] for r in rows])
    print(f"references kept at the own-target p10: mean {kept.mean():.2f} of {K}; none {np.mean(kept == 0):.3f}; "
          f"all {K} {np.mean(kept == K):.3f}")
    for key in ("single", "mean1", "mean2", "mean4", "mean8", "pair", "nn_rank1", "nn_set", "nn_rand2"):
        print(f"  {key:9s} {q(key)}")
    print("  mean8 > single in", f"{np.mean([r['mean8'] > r['single'] for r in rows]):.3f} of prompts")


if __name__ == "__main__":
    main()
