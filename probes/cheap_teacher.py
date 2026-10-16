"""Entry 139, after § 14iz: a cheaper qwen3-vl that still reads the pixels.

§ 14iz put the student's subject ceiling on its input (one pooled vector), so
the other way to a faster `caption-qwen3-vl` is a smaller or lower-bit model
on the same pixels. Each candidate is served on CHALLENGER by
probes/serve-gguf.sh with the production endpoint's flags (-np 6, q8 KV,
`build`), captions the corpus ruler with the stage's own prompt and prepare(),
and the rate is read with the card beside it:

    BIN=~/llama.cpp-head/build/bin/llama-server GGUF_ARGS="$PROD" \\
      probes/serve-gguf.sh <model.gguf> <mmproj.gguf> -- \\
      env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/cheap_teacher.py gen <name>

`score` then judges every generated text and stored qwen3-vl on --set corpus
through llama-swap's qwen3-vl (so no challenger may be up), against the 8B Q8
re-generated here: the stored captions were written under older prompts, and
the re-generated 8B is the same harness as the candidates.
"""
import json
import sys
import time
from pathlib import Path

OUT = Path("scratchpad/cheap_teacher")


def rows(db):
    from pad import bench
    ids, paths, truth, _, _ = bench.evalset(db, 1000, source="corpus")
    # the columns caption.run hangs prompt_for() on
    got = {r["id"]: r for r in db.execute(
        "SELECT id, alpha_ratio, (SELECT s.meta->'grid' FROM image_side s WHERE s.image_id = i.id)"
        " grid, (SELECT f.value FROM image_facts f WHERE f.image_id = i.id AND f.attr ="
        " 'medium:kind' AND f.source = 'probe:siglip2') kind FROM images i WHERE id = ANY(?)",
        (list(ids),))}
    return ids, paths, truth, got


def gen(name):
    from pad import bench, caption, util
    from pad import db as dbmod
    db = dbmod.connect()
    ids, paths, _, meta = rows(db)
    db.commit()

    # decoded up front: 546 images, and the stage reads ahead of the card anyway
    ims = [(i, im) for i, im in zip(ids, util.tmap(caption.prepare, paths, workers=4))
           if im is not None]
    for i, im in ims:
        im.info["prompt"] = caption.prompt_for(dict(meta[i]))
    ids = [i for i, _ in ims]
    out = {}
    with bench.card() as smi:
        t0 = time.time()
        for k, (i, text) in enumerate(zip(ids, caption.llamaswap(
                (im for _, im in ims), model="x", host=caption.CHALLENGER, workers=6))):
            out[str(i)] = text
            if k % 100 == 0:
                print(f"  {k}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    line = bench.rate(smi, len(ids))
    print(line)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps({"rate": line, "texts": out}))


def score():
    from pad import bench
    from pad import db as dbmod
    db = dbmod.connect()
    ids, _, truth, _ = rows(db)
    runs = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))}
    for n, r in runs.items():
        words = [len(t.split()) for t in r["texts"].values()]
        print(f"{n:14} {r['rate']} | {sum(words) / len(words):.0f} words")
    cands = {n: [r["texts"].get(str(i), "") for i in ids] for n, r in runs.items()}
    got = dict(db.execute("SELECT image_id, text FROM captions WHERE model = 'qwen3-vl'"
                          " AND image_id = ANY(?)", (list(ids),)))
    cands["qwen3-vl (stored)"] = [got.get(i, "") for i in ids]
    with bench.card() as smi:
        for ref in ("8b-q8", "qwen3-vl (stored)"):
            print(f"\njudged subject on --set corpus, against {ref}\n{bench.JUDGED_HEAD}")
            for r in bench.judged(cands, truth, ref=ref, seed=139):
                print(bench.judged_line(r), flush=True)
    print(bench.judge_rate(smi))


def deck():
    """The 4B passed the subject TOST; its whole-caption cards against stored
    qwen3-vl on the same gated scene rows as prefix_caption's deck, blind."""
    import random

    from pad import pg
    from pad import db as dbmod
    db = dbmod.connect()
    ids, _, _, _ = rows(db)
    gen = json.loads((OUT / "4b-q8.json").read_text())["texts"]
    ref = dict(db.execute("SELECT image_id, text FROM captions WHERE model = 'qwen3-vl'"
                          " AND image_id = ANY(?)", (list(ids),)))
    scene = dict(db.execute(
        "SELECT i.id, f.conf FROM images i JOIN image_facts f ON f.image_id = i.id"
        f" AND f.attr = 'bg:scene' AND f.source = 'head' WHERE i.id = ANY(?) AND {pg.LIVE}"
        f" AND {pg.gate_sql()} AND f.conf >= 0.5", (list(ids),)))
    rng, cards = random.Random(1394), []
    for i in ids:
        if i not in scene or not ref.get(i) or not gen.get(str(i)):
            continue
        a, b = "stored qwen3-vl", "qwen3-vl-4b"
        t = {a: ref[i], b: gen[str(i)]}
        a, b = (a, b) if rng.random() < 0.5 else (b, a)
        cards.append({"id": i, "note": f"P(scene) {scene[i]:.2f}",
                      "rows": [{"model": "teacher4b", "a": t[a], "b": t[b], "a_is": a, "b_is": b}]})
    print(f"{len(scene)} gated scene rows of {len(ids)}, dealing {len(cards)}")
    path = dbmod.STORE / "teacher4b_ab" / "deck.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(cards))


def picks():
    from collections import Counter

    from pad import db as dbmod
    from pad import util
    n = Counter(json.loads(v)["teacher4b"]["pick"] for (v,) in dbmod.connect().execute(
        "SELECT value FROM image_facts WHERE attr = 'teacher4b_ab' AND source = 'human'"))
    k, d = n["qwen3-vl-4b"], n["qwen3-vl-4b"] + n["stored qwen3-vl"]
    lo, hi = util.ci(k, d) if d else (0, 1)
    # the same bar as the student's: the swap is booked if the 4B's lower bound is >= 0.4
    print(f"{dict(n)} | 4B of the decided {k}/{d} = {k / max(d, 1):.2f} [{lo:.2f}, {hi:.2f}]")
    # futility: the fewest of the cards still unlabelled it must win, every one decided,
    # for the bar to be reachable; against its share so far that is how far off it is
    left = len(json.loads((dbmod.STORE / "teacher4b_ab" / "deck.json").read_text())) - sum(n.values())
    need = next((w for w in range(left + 1) if util.ci(k + w, d + left)[0] >= 0.4), None)
    print(f"{left} cards left; the bar needs {need} of them won" if need is not None
          else f"{left} cards left; the bar is out of reach")


if __name__ == "__main__":
    {"gen": lambda: gen(sys.argv[2]), "score": score, "deck": deck, "picks": picks}[sys.argv[1]]()
