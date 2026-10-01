"""Entry 101: qwen3-vl's own next-token probabilities as a content scorer.

A caption names a noun or it does not - one point on the ROC, nothing to tune.
The probabilities behind it are a score: one request per carded image, asking
for a comma list of what it shows, greedy, with the top `K` alternatives at
every position. A noun scores the most probability any one position put on a
token that starts it, summed over the tokens that do ("sword", " Sword",
"swords"):

* **vlm:first** - the first position only, the "image subject:" reading. One
  softmax over one answer, so a second object competes with the first.
* **vlm:list** - any position, which is what lets the cat and the sword both
  score.

A token shorter than 3 characters never counts as a noun's prefix ("s" would
start 200 of them), so a noun the tokenizer splits early reads 0; the tally
says how often that bites by comparing to the caption chips.

    systemctl --user stop pad-pipeline.scope     # qwen3-vl needs the card
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/content_vlm.py
    ./run-all.sh

writes `OUT`, which `content_chips.py --tally` scores beside the heads.
"""
import base64
import io
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image

from pad import attrs, caption, util
from pad import db as dbmod

sys.path.insert(0, str(Path(__file__).parent))
from content_chips import CARD, load_vocab  # noqa: E402

OUT = Path(os.environ.get("PAD_SCRATCH", "scratchpad")) / "content_vlm.json"
K = 20                  # llama-server's top_logprobs ceiling
MAX_TOKENS = 48
PROMPT = ("Pixel art, shown enlarged. List every thing it shows - characters, "
          "creatures, objects, scenery - as lowercase nouns separated by commas, "
          "the main subject first.")


def request(path):
    im = caption.prepare(path)
    if im is None:
        return None
    im.thumbnail((caption.LLM_MAX_PX, caption.LLM_MAX_PX), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    body = json.dumps({
        "model": attrs.MODEL, "temperature": 0, "max_tokens": MAX_TOKENS,
        "logprobs": True, "top_logprobs": K,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": url}}]}],
    }).encode()
    req = urllib.request.Request(f"{attrs.LLM}/chat/completions", body,
                                 {"Content-Type": "application/json"})
    ch = json.loads(util.urlopen_retry(req))["choices"][0]
    return ch["message"]["content"], [[(t["token"], t["logprob"]) for t in pos["top_logprobs"]]
                                      for pos in ch["logprobs"]["content"]]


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


def scores(positions, ix):
    """({noun: p} at the first position, {noun: max p over positions})."""
    import math
    per = []
    for top in positions:
        s = {}
        for tok, lp in top:
            for w in ix.get(tok.strip().lower(), ()):
                s[w] = s.get(w, 0.0) + math.exp(lp)
        per.append(s)
    first = per[0] if per else {}
    best = {}
    for s in per:
        for w, p in s.items():
            best[w] = max(best.get(w, 0.0), p)
    return first, best


def main():
    db = dbmod.connect()
    ix = index(load_vocab(wide=True))
    todo = db.execute("SELECT f.image_id, COALESCE(i.clean_path, i.path) FROM image_facts f"
                      " JOIN images i ON i.id = f.image_id WHERE f.attr = ?", (CARD,)).fetchall()
    out, t0 = {}, time.time()
    got = util.tmap(lambda r: (r[0], request(r[1])), todo, workers=attrs.PARALLEL)
    for k, (i, r) in enumerate(got, 1):
        if r:
            first, best = scores(r[1], ix)
            out[str(i)] = {"text": r[0], "first": first, "list": best}
        if k % 50 == 0 or k == len(todo):
            print(f"  {k}/{len(todo)} ({k / (time.time() - t0) * 60:.0f} img/min)", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out))
    print(f"-> {OUT}: {len(out)} images")


if __name__ == "__main__":
    main()
