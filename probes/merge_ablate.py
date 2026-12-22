"""todo/139 step 1 of the way forward: which of the merge's inputs does the
subject need? florence2 and wd-tagger score 0.51 and 0.53 alone (§ 14hs) and
are 78 h and 22 h of backlog. The stored `merged` on the eval rows is no
reference: 957 of them were merged with the label in the prompt and score
0.741 where the same merge without it scores 0.609 (§ 14hu). qwen3-vl was on
22 of the 1,000 rows before they were drawn, so "no qwen3-vl" is the arm the
backlog gets, and the artist's words are on 986.

Each arm re-merges the `--set corpus` rows with `attrs.build_prompt` as the
stage sends it (not blind: the subjects were written by looking, not from the
artist's text) and some captioners left out, and `bench.judged` reads the
result against the arm the backlog gets today. Nothing is written to the store.
Merges are cached per arm, so an interrupted run resumes.

    ./gpu-job.sh merge-ablate env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu .venv/bin/python probes/merge_ablate.py
"""
import json
import os
import sys
import time

from pad import attrs, bench, util
from pad import db as dbmod

OUT = "scratchpad/merge_ablate.json"
# `build_prompt` takes every caption row that is not `merged`, and the labels
# are caption rows: left in, the merge would be handed the answer
GT = ["gt-corpus", "gt-opus"]
REF = "no qwen3-vl"
ARMS = {"all sources": [],
        REF: ["qwen3-vl"],
        "no qwen, no florence2": ["qwen3-vl", "florence2"],
        "no qwen, no wd-tagger": ["qwen3-vl", "wd-tagger"],
        "artist's words only": ["qwen3-vl", "florence2", "wd-tagger", "joycaption"],
        "qwen3-vl + artist": ["florence2", "wd-tagger", "joycaption"]}


def main():
    db = dbmod.connect()
    ids, _, truth, _, _ = bench.evalset(db, 1000, source="corpus")
    rows = {r["id"]: r for r in db.execute(
        "SELECT i.id, i.width, i.height, i.n_colors, i.pixel_scale, i.alpha_ratio, i.human_medium,"
        " s.palette, s.meta, s.artist_text FROM images i LEFT JOIN image_side s ON s.image_id = i.id"
        " WHERE i.id = ANY(?)", (list(ids),))}
    done = json.load(open(OUT)) if os.path.exists(OUT) else {}
    ask = attrs._attempt(lambda p: attrs.ask(p, schema=attrs.CAPTION_SCHEMA))
    for name, skip in ARMS.items():
        if name in done:
            continue
        attrs.SKIP = GT + skip
        prompts = [attrs.build_prompt(db, rows[i]) if i in rows else None for i in ids]
        live = [p for p in prompts if p]
        # an hour idle in a transaction that has read `images` is an hour
        # every ALTER and CREATE INDEX CONCURRENTLY waits
        db.rollback()
        with bench.card() as smi:
            t0 = time.time()
            got = iter(list(util.tmap(ask, live, attrs.PARALLEL)))
            secs = time.time() - t0
        caps = [((a or {}).get("caption", "") if err is None else "") if p else ""
                for p in prompts for a, err in ([next(got)] if p else [(None, 1)])]
        done[name] = caps
        json.dump(done, open(OUT, "w"))
        print(f"{name}: {len(live)} merges, {sum(not c for c in caps)} empty,"
              f" {len(live) / secs * 60:.0f} calls/min, prompt {sum(map(len, live)) / len(live):.0f} chars"
              f" | card {smi.get('util', 0):.0f}% util, {smi.get('watts', 0):.0f}W", flush=True)
    stored = {m: dict(db.execute("SELECT image_id, text FROM captions WHERE model = ? AND image_id = ANY(?)",
                                 (m, list(ids)))) for m in ("merged", "qwen3-vl")}
    db.rollback()
    cands = {REF: done[REF], **{k: v for k, v in done.items() if k != REF},
             **{f"stored {m}": [g.get(i, "") for i in ids] for m, g in stored.items()}}
    print(bench.JUDGED_HEAD)
    with bench.card() as smi:
        # the probe's own seed: these intervals are cited
        for r in bench.judged(cands, truth, ref=REF, seed=139):
            print(bench.judged_line(r), flush=True)
    print(bench.judge_rate(smi))


def texts():
    """What needs no call at all: the artist's words as stored, alone and in
    front of the subject head's noun and the z-ranked nouns (§ 14ht), read to
    the same 12 words. Run after `main`: the judge's cache is one file."""
    db = dbmod.connect()
    ids, _, truth, _, _ = bench.evalset(db, 1000, source="corpus")
    d = json.load(open("scratchpad/subject_head.json"))
    assert d["ids"] == list(ids)
    side = {r["image_id"]: r for r in db.execute(
        "SELECT image_id, meta, artist_text FROM image_side WHERE image_id = ANY(?)", (list(ids),))}
    db.rollback()
    said = [attrs.unlabel(attrs.source_text(side[i])).replace(attrs.NOTHING, "") if i in side else ""
            for i in ids]
    nouns = [" ".join([h] + [n for n in z if n != h][:11]) if h else ""
             for h, z in zip(d["cands"]["subject linear top-1"], d["z12"])]
    words = [len(s.split()) for s in said if s]
    print(f"artist's words on {len(words)} rows, median {sorted(words)[len(words) // 2]} words,"
          f" {sum(w >= bench.BUDGET for w in words)} fill the {bench.BUDGET}-word read alone")
    cands = {REF: json.load(open(OUT))[REF], "artist's words, no call": said,
             "artist's words + nouns": [f"{s} {n}".strip() for s, n in zip(said, nouns)],
             "subject + z nouns": nouns}
    print(bench.JUDGED_HEAD)
    with bench.card() as smi:
        for r in bench.judged(cands, truth, ref=REF, seed=139):
            print(bench.judged_line(r), flush=True)
    print(bench.judge_rate(smi))


def scene():
    """The same reading on the rows a qwen3-vl stage would caption: gated,
    live, `scene_p` >= 0.5. The judge's cache answers it, so no card."""
    from pad import pg
    db = dbmod.connect()
    ids, _, truth, _, _ = bench.evalset(db, 1000, source="corpus")
    # off the fact, as `deck`: `images.scene_p` was copied only onto rows
    # `attrs` had not answered (revision 0017), and these it had
    keep = {r[0] for r in db.execute(
        "SELECT i.id FROM images i JOIN image_facts f ON f.image_id = i.id AND f.attr = 'bg:scene'"
        f" AND f.source = 'head' WHERE i.id = ANY(?) AND {pg.LIVE} AND {pg.gate_sql()}"
        " AND f.conf >= 0.5", (list(ids),))}
    qwen, merged = (dict(db.execute("SELECT image_id, text FROM captions WHERE model = ?"
                                    " AND image_id = ANY(?)", (m, list(ids)))) for m in ("qwen3-vl", "merged"))
    db.rollback()
    done, d = json.load(open(OUT)), json.load(open("scratchpad/subject_head.json"))
    nouns = [" ".join([h] + [n for n in z if n != h][:11]) if h else ""
             for h, z in zip(d["cands"]["subject linear top-1"], d["z12"])]
    at = [k for k, i in enumerate(ids) if i in keep]
    cands = {REF: done[REF], "stored qwen3-vl": [qwen.get(i, "") for i in ids],
             "all sources": done["all sources"], "subject + z nouns": nouns,
             # re-merged without the label since § 14hu, with qwen3-vl in the prompt
             "stored merged": [merged.get(i, "") for i in ids]}
    print(f"{len(at)} gated scene rows of {len(ids)}")
    print(bench.JUDGED_HEAD)
    for r in bench.judged({k: [v[j] for j in at] for k, v in cands.items()},
                          [truth[j] for j in at], ref=REF, seed=139):
        print(bench.judged_line(r), flush=True)


# (the page's heading for the row, arm, arm): the heading must not name an arm
# One call against the merge the backlog gets today, and against the merge that
# was given the same call and the artist's words. Not the stored `merged`: on
# these rows it was written with the label in its prompt.
PAIRS = (("first pair", "stored qwen3-vl", REF),
         ("second pair", "stored qwen3-vl", "qwen3-vl + artist"))


def deck(n=150):
    """The owner's cards for what the judge cannot read: the whole caption, not
    its subject. Scene rows only (bg.SCENE >= 0.5, read off the fact), because
    only the scene model is trained on a paragraph; gated and live like any
    deck. `/ab?deck=caption` serves it and keeps the sides blind."""
    import random

    from pad import pg
    db = dbmod.connect()
    ids, _, _, _, _ = bench.evalset(db, 1000, source="corpus")
    done = json.load(open(OUT))
    text = {k: dict(zip(ids, v)) for k, v in done.items()}
    for m in ("qwen3-vl",):
        text[f"stored {m}"] = dict(db.execute(
            "SELECT image_id, text FROM captions WHERE model = ? AND image_id = ANY(?)", (m, list(ids))))
    scene = dict(db.execute(
        "SELECT i.id, f.conf FROM images i JOIN image_facts f ON f.image_id = i.id"
        f" AND f.attr = 'bg:scene' AND f.source = 'head' WHERE i.id = ANY(?) AND {pg.LIVE}"
        f" AND {pg.gate_sql()} AND f.conf >= 0.5", (list(ids),)))
    rng = random.Random(139)
    cards = []
    for i in ids:
        if i not in scene or not all(text[arm].get(i) for _, a, b in PAIRS for arm in (a, b)):
            continue
        rows = []
        for name, a, b in PAIRS:
            a, b = (a, b) if rng.random() < 0.5 else (b, a)
            rows.append({"model": name, "a": text[a][i], "b": text[b][i], "a_is": a, "b_is": b})
        cards.append({"id": i, "note": f"P(scene) {scene[i]:.2f}", "rows": rows})
    print(f"{len(scene)} gated scene rows of {len(ids)}, {len(cards)} with every arm, dealing {min(n, len(cards))}")
    path = dbmod.STORE / "caption_ab" / "deck.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(cards[:n]))


def picks():
    """The owner's deck so far: per pair, how often each arm was picked."""
    from collections import Counter
    db = dbmod.connect()
    said = [json.loads(v) for (v,) in db.execute(
        "SELECT value FROM image_facts WHERE attr = 'caption_ab' AND source = 'human'")]
    for name, a, b in PAIRS:
        n = Counter(v[name]["pick"] for v in said if name in v)
        k, d = n[a], n[a] + n[b]
        lo, hi = util.ci(k, d) if d else (0, 1)
        print(f"{name}: {a} {n[a]}, {b} {n[b]}, tie {n['tie']} |"
              f" {a} of the decided {k}/{d} = {k / max(d, 1):.2f} [{lo:.2f}, {hi:.2f}]")


if __name__ == "__main__":
    {"main": main, "texts": texts, "deck": deck, "scene": scene, "picks": picks}[sys.argv[1] if len(sys.argv) > 1 else "main"]()
