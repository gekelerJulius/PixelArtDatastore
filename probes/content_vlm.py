"""Entry 101: qwen3-vl's own next-token probabilities as a content scorer.

A caption names a noun or it does not - one point on the ROC, nothing to tune.
The probabilities behind it are a score. Every variant but `yesno` is one
request per image asking for a comma list, greedy, with the top `K`
alternatives at every position; a noun scores the most probability any one
position put on a token that starts it, summed over the tokens that do
("sword", " Sword", "swords"), read two ways:

* **:first** - the first position only, the "image subject:" reading. One
  softmax over one answer, so a second object competes with the first.
* **:list** - any position, which is what lets the cat and the sword both
  score.

Variants (`VARIANTS`):

* **list** - "list every thing it shows". Pads with body parts and drawing
  words ("face, eyes, sprite, pixel") and sometimes loops.
* **strict** - the same ask, told what a thing is and what is not one.
* **refine** - a second turn on the same image: the model's own list handed
  back with the strict rules, probabilities read off the rewrite. The `merged`
  idea, but in the model that saw the picture, so the probabilities survive -
  a text-only LLM pass returns a list, which is a caption chip again.
* **yesno** - one request per answered chip, "is there a <noun>?", P(yes) of
  yes+no. No competition between objects; a forward pass per noun, so it
  scores the deck and could never score the corpus.
* **yesno-img** - the same question with the image *before* it, so every
  noun's request shares the image as a prefix and llama-server's prompt cache
  can skip re-reading it. `prompt_n` (tokens actually prefilled) says whether
  it did.
* **verify** - yesno-img over the plain head's top `TOPK` nouns instead of the
  answered chips: the heads propose, the VLM checks. The only shape of yesno
  that could run corpus-wide; a chip outside the top `TOPK` is never asked.

A token shorter than 3 characters never counts as a noun's prefix ("s" would
start 200 of them), so a noun the tokenizer splits early reads 0.

Only the answered images are asked: the tally reads nothing else, so a variant
is ~1 minute. Re-run after more answers.

    systemctl --user stop pad-pipeline.scope     # qwen3-vl needs the card
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/content_vlm.py list strict ...
    ./run-all.sh

writes `out(variant)`, which `content_chips.py --tally` scores beside the heads.
"""
import base64
import io
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image

from pad import attrs, caption, util
from pad import db as dbmod

sys.path.insert(0, str(Path(__file__).parent))
from content_chips import judged, load_vocab  # noqa: E402

SCRATCH = Path(os.environ.get("PAD_SCRATCH", "scratchpad"))
K = 20                  # llama-server's top_logprobs ceiling
MAX_TOKENS = 48
LIST = ("Pixel art, shown enlarged. List every thing it shows - characters, "
        "creatures, objects, scenery - as lowercase nouns separated by commas, "
        "the main subject first.")
STRICT = ("Pixel art, shown enlarged. Name the concrete things depicted in it: "
          "characters, creatures, people, objects, items, weapons, vehicles, "
          "buildings, plants, terrain, food. Most important first.\n"
          "Rules:\n"
          "- one common noun per thing, singular, lowercase (\"knight\", not \"armored knight\")\n"
          "- each thing once, at most 10\n"
          "- no body parts or clothing of a figure already named (no eyes, hair, hand, boots)\n"
          "- no colours, no art terms (sprite, pixel, frame, animation, character, art, image)\n"
          "Output only the nouns separated by commas, e.g.: knight, sword, castle, tree")
REFINE = ("Rewrite your list following these rules.\n" + STRICT.split("\n", 1)[1])
YESNO = "Pixel art, shown enlarged. Does it show a {}? Answer yes or no."
TOPK = 10
VARIANTS = ("list", "strict", "refine", "yesno", "yesno-img", "verify")
PREFILL = []            # prompt_n per request, appended from the workers


def out(variant):
    return SCRATCH / f"content_vlm-{variant}.json"


def image_part(path):
    im = caption.prepare(path)
    if im is None:
        return None
    im.thumbnail((caption.LLM_MAX_PX, caption.LLM_MAX_PX), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64,"
                                               + base64.b64encode(buf.getvalue()).decode()}}


def chat(messages, max_tokens=MAX_TOKENS):
    """(text, [[(token, logprob)] per position])."""
    body = json.dumps({
        "model": attrs.MODEL, "temperature": 0, "max_tokens": max_tokens,
        "logprobs": True, "top_logprobs": K,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": messages}).encode()
    req = urllib.request.Request(f"{attrs.LLM}/chat/completions", body,
                                 {"Content-Type": "application/json"})
    r = json.loads(util.urlopen_retry(req))
    PREFILL.append(r.get("timings", {}).get("prompt_n", 0))
    ch = r["choices"][0]
    return ch["message"]["content"], [[(t["token"], t["logprob"]) for t in pos["top_logprobs"]]
                                      for pos in ch["logprobs"]["content"]]


def ask(variant, path, nouns):
    img = image_part(path)
    if img is None:
        return None
    if variant in ("yesno", "yesno-img", "verify"):
        yes = {}
        for n in nouns:
            q = {"type": "text", "text": YESNO.format(n)}
            _, pos = chat([{"role": "user", "content": [q, img] if variant == "yesno" else [img, q]}],
                          max_tokens=1)
            p = {w: sum(math.exp(lp) for t, lp in pos[0] if t.strip().lower() == w)
                 for w in ("yes", "no")}
            yes[n] = p["yes"] / (p["yes"] + p["no"] or 1)
        return {"yes": yes}
    first = [{"role": "user", "content": [
        {"type": "text", "text": LIST if variant == "list" else STRICT}, img]}]
    text, pos = chat(first)
    if variant == "refine":
        text, pos = chat(first + [{"role": "assistant", "content": text},
                                  {"role": "user", "content": REFINE}])
    return {"text": text, **scores(pos, IX)}


def index(V):
    """token text -> nouns it starts: the noun itself, its plural, and every
    prefix of 3+ characters."""
    ix = {}
    for w in V:
        for k in range(3, len(w) + 1):
            ix.setdefault(w[:k], set()).add(w)
        for pl in (w + "s", w + "es"):
            ix.setdefault(pl, set()).add(w)
    return ix


IX = index(load_vocab(wide=True))


def scores(positions, ix):
    """{"first": {noun: p} at the first position, "list": max p over positions}."""
    per = []
    for top in positions:
        s = {}
        for tok, lp in top:
            for w in ix.get(tok.strip().lower(), ()):
                s[w] = s.get(w, 0.0) + math.exp(lp)
        per.append(s)
    best = {}
    for s in per:
        for w, p in s.items():
            best[w] = max(best.get(w, 0.0), p)
    return {"first": per[0] if per else {}, "list": best}


def topk(db, ids, k=TOPK):
    """{id: the plain head's k highest-scoring nouns}."""
    import numpy as np
    import content_heads as ch
    from pad import suspects
    h = np.load(ch.HEADS)
    V = list(h["vocab"])
    vec = suspects.vectors(db, ids)
    have = [i for i in ids if i in vec]
    Z = ch.score("plain", np.stack([vec[i] for i in have]), None, h)
    return {i: [V[j] for j in np.argsort(-z)[:k]] for i, z in zip(have, Z)}


def main():
    db = dbmod.connect()
    chips = {}
    for i, n, _, _ in judged(db):
        chips.setdefault(i, []).append(n)
    top = topk(db, list(chips))
    paths = dict(db.execute("SELECT id, COALESCE(clean_path, path) FROM images WHERE id = ANY(?)",
                            (list(chips),)).fetchall())
    for variant in sys.argv[1:] or VARIANTS:
        res, t0 = {}, time.time()
        PREFILL.clear()
        ask_ = (lambda i: ask(variant, paths[i], top.get(i, []))) if variant == "verify" else \
            (lambda i: ask(variant, paths[i], chips[i]))
        for i, r in util.tmap(lambda i: (i, ask_(i)), list(chips), workers=attrs.PARALLEL):
            if r:
                res[str(i)] = r
        out(variant).write_text(json.dumps(res))
        dt = time.time() - t0
        print(f"{variant}: {len(res)} images, {len(chips) / dt * 60:.0f} img/min,"
              f" {len(PREFILL) / dt:.1f} req/s, prefill {sum(PREFILL) / max(len(PREFILL), 1):.0f}"
              f" tok/req -> {out(variant)}", flush=True)


if __name__ == "__main__":
    main()
