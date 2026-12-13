"""Dense scene plans for scene128's prompts, to test whether a long description fixes the draws' composition. (2026-10-28)

handoff_level put a large part of the tell at 8x8 blocks (pool8 0.790): the draws are simple centred subjects and
the reals busy scenes, which a ~29-word prompt does not ask for. Each mode keeps a prompt's style paragraphs and size.

    oracle    paragraph 1 replaced by the real's own florence2 description (merged where it has none): the ceiling of
              a perfect planner, since it describes the very image the draw is scored against
    retrieve  the prompt kept, plus the florence2 description of the nearest training-pool image to it by text search - a
              plan nobody wrote for this real, distribution-matched by construction. The real itself, its dupe_edges
              neighbours and anything at image cos >= LEAK to it are skipped, so the answer cannot be retrieved

    PYTHONPATH=. .venv/bin/python probes/plan_prompts.py oracle|retrieve
"""
import json
import os
import sys
from pathlib import Path

BENCH = "scratchpad/scene128"
POOL = "scratchpad/iris_caption/ids_128_512_4.json"  # ic.DATA's ids at MIN_SIDE=128 MAX_SIDE=512
# the best text match to a terse prompt is its most typical image, a simple centred subject: argmax picks scored
# pool8 0.682 against their targets at ident 0.554. A planner samples p(plan | prompt), so TOPK > 1 draws uniformly
# from the k best instead
TOPK = int(os.environ.get("TOPK", 1))
# AGREE=n: walk the n best matches for the first florence2 whose subject agrees with the prompt's title, the rule
# training's plans follow; plain retrieval put another subject under 41% of scene128's titles (caption_conflict.py)
AGREE = int(os.environ.get("AGREE", 0))
LEAK = 0.9  # copies, recolours and frames sit at p50 0.990 (duplicates.md § 13); a different drawing well under


def main(mode):
    from pad import db, embed
    conn = db.connect()
    prompts = json.loads(Path(f"{BENCH}/prompts.json").read_text())
    want = json.loads(Path(f"{BENCH}/real_ids.json").read_text())

    def desc(ids, model="florence2"):
        # one paragraph: florence2 writes blank lines inside a description, and the prompt's paragraphs are split on them
        return {i: " ".join(t.split()) for i, t in conn.execute(
            f"SELECT image_id, text FROM captions WHERE model = ? AND image_id IN ({','.join('?' * len(ids))})",
            (model, *ids)).fetchall()}
    out, got, picks = [], 0, []
    if mode == "oracle":
        f2 = desc(want)
        merged = desc(want, "merged")
        for (cap, h, w), i in zip(prompts, want):
            d = f2.get(i) or merged.get(i)
            got += d is not None
            out.append(["\n\n".join([d or cap.split("\n\n")[0], *cap.split("\n\n")[1:]]), h, w])
    else:
        import torch

        from pad import dupes
        ban = set(want) | {r[0] for r in conn.execute(
            f"SELECT b_id FROM dupe_edges WHERE a_id IN ({','.join(map(str, want))}) UNION "
            f"SELECT a_id FROM dupe_edges WHERE b_id IN ({','.join(map(str, want))})").fetchall()}
        # exact search over the LoRA's training pool, not HNSW over the corpus: the bench reals were drawn from
        # that pool, and corpus neighbours were a different population (picks vs targets ident 0.857, pool8 0.818)
        pool = set(json.loads(Path(POOL).read_text()))
        ids, V = dupes.vectors(conn, device="cpu", where=(
            f"image_id IN ({','.join(map(str, sorted(pool)))}) AND image_id IN "
            "(SELECT image_id FROM captions WHERE model = 'florence2')"))
        V = V.float()
        if AGREE:
            from pad import nouns as nh

            from probes import caption_conflict as cc
            vocab = set(nh.head()["vocab"].tolist())
        T = dict(zip(*dupes.vectors(conn, device="cpu", where=f"image_id IN ({','.join(map(str, want))})")))
        g = torch.Generator().manual_seed(0)
        ok = torch.tensor([j not in ban for j in ids.tolist()])
        heads = [cap.split("\n\n")[0] for cap, _, _ in prompts]
        S = torch.from_numpy(embed.query_text(heads, "pixel_nouns")).float() @ V.T
        print(f"retrieving from {len(ids)} pool rows with a florence2 caption ({int(ok.sum())} after bans)")
        for k, ((cap, h, w), i) in enumerate(zip(prompts, want)):
            leak = V @ T[i].float() >= LEAK
            s = S[k].masked_fill(~ok | leak, -9)
            j = int(s.argmax()) if TOPK == 1 else int(s.topk(TOPK).indices[torch.randint(TOPK, (), generator=g)])
            plan = None
            if AGREE:  # training's rule (caption_conflict.plan): the best-ranked neighbour whose florence2 agrees
                for jj in s.topk(AGREE).indices.tolist():
                    if s[jj] > -9 and cc.agrees(heads[k], desc([int(ids[jj])])[int(ids[jj])], vocab):
                        j, plan = jj, desc([int(ids[jj])])[int(ids[jj])]
                        break
            pick = int(ids[j]) if s[j] > -9 else None
            got += pick is not None
            picks.append(pick)
            if AGREE and plan is None and pick:  # none agrees: the top pick's tags, as a training row without one
                plan = cc.plan(heads[k], None, cc.ranked_tags(V[j:j + 1].numpy())[0], vocab)
            body = [heads[k], plan or desc([pick])[pick]] if pick else [heads[k]]
            out.append(["\n\n".join([*body, *cap.split("\n\n")[1:]]), h, w])
            if k % 16 == 0:
                print(f"{k}/{len(prompts)} {heads[k][:50]!r} -> {pick} cos {float(V[j] @ T[i].float()):.3f}", flush=True)
    d = Path(f"{BENCH}_{'dense' if mode == 'oracle' else 'retr' + (f'_k{TOPK}' if TOPK > 1 else '') + ('_agree' if AGREE else '')}")
    d.mkdir(exist_ok=True)
    (d / "prompts.json").write_text(json.dumps(out, indent=1))
    if picks:  # the retrieved images are reals, so they can be scored against the targets with no draw at all
        (d / "picks.json").write_text(json.dumps(picks))
    print(f"{mode}: {got}/{len(out)} prompts carry a plan -> {d}/prompts.json")


if __name__ == "__main__":
    main(*sys.argv[1:])
