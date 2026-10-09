"""todo/139 step 2: is the subject a matmul? The noun head's z-ranked top 12
hold the subject on 0.703 of rows and its top noun on 0.434 (§ 14hs), so the
gap is the order. The label for it is free: the head noun of `merged`'s first
content noun phrase. A softmax over the 2,000 nouns is fitted on the stored
vector and its top 1 / top 3 are scored as the text by `bench.judged` on
`--set corpus`, where the subject was written by looking, not by `merged`.

Beside it: the teacher's own noun on the eval rows (what a perfect student of
this label scores), and the entry's fallback - the text LLM picking one of the
z-ranked top 12 with no image.

The eval rows and every row sharing a variant group with one are out of the
fit. `fit` runs on the idle cores; `score` judges, so stop the pipeline.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu .venv/bin/python probes/subject_head.py fit
    env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu .venv/bin/python probes/subject_head.py score

`labels` judges three other readings of a subject out of `merged` on the eval
rows, and `final` the one-word texts against each other and the head's subject
followed by the z-ranked nouns against `merged` (§ 14ht). Both read `score`'s
file and need the card.
"""
import json
import sys
from pathlib import Path

import numpy as np

from pad import bench, pg
from pad import db as dbmod

sys.path.insert(0, str(Path(__file__).parent))
from content_ridge import load_vectors  # noqa: E402

OUT = "scratchpad/subject_head.json"
PICK = ("These nouns were detected in one pixel-art image, in no order: {nouns}.\n"
        "Which one is most likely the main subject of the image?")


def subjects(texts, V, n_process=10):
    """The head noun of each text's first noun phrase that is a vocabulary
    noun, as an index into V (-1 without one). The first chunk alone is mostly
    the captioner's opener ("A pixel art depiction"), probes/content_distill.py."""
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    at = {v: k for k, v in enumerate(V)}
    out = []
    # 300 chars: the subject is in the first sentence, and the parser is the cost
    for k, d in enumerate(nlp.pipe((t[:300] for t in texts), n_process=n_process, batch_size=1000)):
        out.append(next((at[c.root.lemma_.lower()] for c in d.noun_chunks
                         if c.root.lemma_.lower() in at), -1))
        if k % 50_000 == 0:
            print(f"    parsed {k:,}/{len(texts):,}", flush=True)
    return np.array(out)


def train(X, y, n_out, hidden=0, epochs=8):
    """Minibatch softmax on standardised X; returns logits(X). The last 5% of
    rows are held out and their top-1 agreement with the teacher is printed."""
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(12)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt, yt = torch.from_numpy((X - mu) / sd), torch.from_numpy(y)
    cut = int(len(X) * 0.95)
    net = (torch.nn.Linear(X.shape[1], n_out) if not hidden else torch.nn.Sequential(
        torch.nn.Linear(X.shape[1], hidden), torch.nn.GELU(), torch.nn.Dropout(0.2),
        torch.nn.Linear(hidden, n_out)))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * (cut // 1024 + 1))
    for e in range(epochs):
        net.train()
        for b in torch.randperm(cut).split(1024):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(Xt[b]), yt[b]).backward()
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            top = net(Xt[cut:]).topk(3).indices
        hit = top == yt[cut:, None]
        print(f"    hidden {hidden} epoch {e}: held-out top-1 {hit[:, 0].float().mean():.3f}"
              f" top-3 {hit.any(1).float().mean():.3f} ({len(X) - cut:,} rows)", flush=True)

    def logits(Q):
        with torch.no_grad():
            return net(torch.from_numpy((Q - mu) / sd)).numpy()
    return logits


def fit():
    db = dbmod.connect()
    ids, _, truth, _, _ = bench.evalset(db, 1000, source="corpus")
    h = np.load("scratchpad/content_distill.npz")
    V = [str(v) for v in h["vocab"]]
    rows = db.execute(
        "SELECT c.image_id, c.text FROM captions c JOIN images i ON i.id = c.image_id"
        f" WHERE c.model = 'merged' AND c.text <> '' AND i.state = 'live' AND {pg.gate_sql()}"
        " AND c.image_id <> ALL(?) AND NOT EXISTS (SELECT 1 FROM membership m JOIN membership e"
        " ON e.group_id = m.group_id WHERE m.image_id = c.image_id AND e.image_id = ANY(?))"
        " ORDER BY md5(c.image_id::text)", (list(ids), list(ids))).fetchall()
    print(f"{len(rows):,} gated live merged captions outside the eval families", flush=True)
    y = subjects([r[1] for r in rows], V)
    X, ok = load_vectors(db, [r[0] for r in rows])
    keep = ok & (y >= 0)
    X, y = X[keep], y[keep]
    top = np.bincount(y, minlength=len(V))
    print(f"{keep.sum():,} with a vector and a vocabulary subject; {(top > 0).sum()} nouns used,"
          f" most common: {', '.join(f'{V[j]} {top[j] / len(y):.3f}' for j in np.argsort(-top)[:8])}")

    Q, qok = load_vectors(db, list(ids))
    texts = {r[0]: r[1] for r in db.execute(
        "SELECT image_id, text FROM captions WHERE model = 'merged' AND image_id = ANY(?)",
        (list(ids),))}
    teach = subjects([texts.get(i, "") for i in ids], V)
    cands = {"merged": [texts.get(i, "") for i in ids],
             "merged's first noun": [V[j] if j >= 0 else "" for j in teach]}
    for name, hidden in (("linear", 0), ("mlp", 2048)):
        order = np.argsort(-train(X, y, len(V), hidden)(Q), axis=1)
        for k in (1, 3):
            cands[f"subject {name} top-{k}"] = [" ".join(V[j] for j in order[r, :k]) if qok[r] else ""
                                                for r in range(len(ids))]
    # the same z-ranked list as probes/vector_text.py, standardised over this pool
    Zp = X[:20_000] @ h["vlm_W"] + h["vlm_b"]
    z = np.argsort(-((Q @ h["vlm_W"] + h["vlm_b"]) - Zp.mean(0)) / Zp.std(0), axis=1)[:, :12]
    cands["nouns-z top-1"] = [V[j[0]] if qok[r] else "" for r, j in enumerate(z)]
    for r in range(12):
        print(f"  [{truth[r]}] " + " | ".join(f"{k}: {v[r][:50]}" for k, v in cands.items() if k != "merged"))
    json.dump({"ids": list(ids), "truth": list(truth), "cands": cands,
               "z12": [[V[j] for j in row] if qok[r] else [] for r, row in enumerate(z)]}, open(OUT, "w"))


def score():
    from pad import attrs, util
    d = json.load(open(OUT))
    cands = d["cands"]

    def pick(nouns):
        if not nouns:
            return ""
        return attrs.ask(PICK.format(nouns=", ".join(sorted(nouns))), max_tokens=20, schema={
            "type": "object", "required": ["pick"],
            "properties": {"pick": {"type": "string", "enum": nouns}}})["pick"]
    # the probe's own seed: these intervals are cited
    print(bench.JUDGED_HEAD)
    with bench.card() as smi:
        cands["llm pick of z top-12"] = list(util.tmap(pick, d["z12"], workers=attrs.PARALLEL))
        for r in bench.judged(cands, d["truth"], seed=139):
            print(bench.judged_line(r), flush=True)
    print(bench.judge_rate(smi))


# What a caption is of, not what it shows: "a screenshot of", "a sprite sheet of"
STOP = set("screenshot sheet panel image scene depiction illustration art style pixel sprite"
           " background collection set series grid row view picture drawing frame strip page"
           " animation artwork game design graphic icon".split())
NAME = ("Caption of a pixel-art image: {text}\n"
        "Name the main subject of the image in one to three words.")
CHOOSE = ("Caption of a pixel-art image: {text}\n"
          "Which of these words is the main subject of the image?")


def labels():
    """The student scored what its teacher scored (0.551 against 0.546), so the
    label is the ceiling. Three other ways to read a subject out of `merged`,
    judged on the eval rows before any of them is paid for on 265k."""
    import spacy

    from pad import attrs, util
    d = json.load(open(OUT))
    V = [str(v) for v in np.load("scratchpad/content_distill.npz")["vocab"]]
    Vs = set(V)
    texts = d["cands"]["merged"]
    docs = list(spacy.load("en_core_web_sm", disable=["ner"]).pipe(t[:300] for t in texts))
    cands = {"merged": texts, "merged's first noun": d["cands"]["merged's first noun"]}
    cands["first noun, no containers"] = [
        next((c.root.lemma_.lower() for c in doc.noun_chunks
              if c.root.lemma_.lower() in Vs - STOP), "") for doc in docs]
    inV = [sorted({t.lemma_.lower() for t in doc if t.pos_ in ("NOUN", "PROPN")} & Vs) for doc in docs]
    print(f"vocabulary nouns per caption: median {np.median([len(v) for v in inV]):.0f},"
          f" none on {sum(not v for v in inV)}")

    def name(t):
        try:
            return attrs.ask(NAME.format(text=t[:600]), max_tokens=40, schema={
                "type": "object", "required": ["subject"],
                "properties": {"subject": {"type": "string", "maxLength": 40}}})["subject"] if t else ""
        except json.JSONDecodeError:  # a free string can run past max_tokens and never close
            return ""

    def choose(tv):
        return attrs.ask(CHOOSE.format(text=tv[0][:600]), max_tokens=20, schema={
            "type": "object", "required": ["pick"],
            "properties": {"pick": {"type": "string", "enum": tv[1]}}})["pick"] if tv[1] else ""
    print(bench.JUDGED_HEAD)
    with bench.card() as smi:
        cands["llm names merged's subject"] = list(util.tmap(name, texts, workers=attrs.PARALLEL))
        cands["llm picks a vocabulary noun"] = list(util.tmap(choose, list(zip(texts, inV)), workers=attrs.PARALLEL))
        for r in bench.judged(cands, d["truth"], seed=139):
            print(bench.judged_line(r), flush=True)
    print(bench.judge_rate(smi))
    d["labels"] = {k: v for k, v in cands.items() if k != "merged"}
    json.dump(d, open(OUT, "w"))


def final():
    """The one-word texts against each other rather than against 12 words of
    caption (no reduction of `merged` to a subject scores over 0.60, so 0.741
    was never a one-word bar), and the text the sprite model would read: the
    head's subject, then the z-ranked nouns."""
    d = json.load(open(OUT))
    head = d["cands"]["subject linear top-1"]
    one = {"llm picks a vocabulary noun": d["labels"]["llm picks a vocabulary noun"],
           "llm names merged's subject": d["labels"]["llm names merged's subject"],
           "merged's first noun": d["cands"]["merged's first noun"],
           "subject linear top-1": head, "nouns-z top-1": d["cands"]["nouns-z top-1"]}
    text = {"merged": d["cands"]["merged"],
            "subject + z nouns": [" ".join([h] + [n for n in z if n != h][:11]) if h else ""
                                  for h, z in zip(head, d["z12"])],
            "nouns-z top-12": [" ".join(z) for z in d["z12"]]}
    print(bench.JUDGED_HEAD)
    with bench.card() as smi:
        for cands, ref in ((one, "llm picks a vocabulary noun"), (text, "merged")):
            for r in bench.judged(cands, d["truth"], ref=ref, seed=139):
                print(bench.judged_line(r), flush=True)
    print(bench.judge_rate(smi))


if __name__ == "__main__":
    {"fit": fit, "score": score, "labels": labels, "final": final}[sys.argv[1]]()
