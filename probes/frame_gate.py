"""TODO entry 39's gate: can qwen3-vl tell an animation frame from a different sprite?

`variants.relation()` answers neither class and both towers are chance on them
(§ 14bk: base 0.536, fine-tuned 0.429 - its positives were copies and
recolours, so it learned "same drawing, other palette", and a frame is where
the palette holds and the drawing moves). So the only route left is to show a
VLM both images in one request.

**The gate, written before the run.** The entry priced it on 23 pairs (16
frame / 7 different) as "17 of 23 clears chance". `/pairs` holds 22 frame and 32
different by now, and against a 32/54 majority "clears chance" is the wrong
bar: a model that always answers `different` scores 0.593. So the gate is
**balanced accuracy** - the mean of the two per-class recalls, chance 0.5
whatever the class split - with a 95% bootstrap interval over pairs, and it
passes only if the **lower bound is above 0.5**. Accuracy with its exact
interval and the majority rate are printed beside it, never instead of it.
Below the bar the route is closed and entry 39 is spent.

**Added after the gate ran, and read as exploratory:** the answer is one word
and 41 of 54 came back `same`, so the argmax hides a threshold. The request
also asks for the first token's top logprobs, and P(same) against P(different)
is scored as an AUC with a bootstrap interval - the threshold-free version of
the same question, not a second chance at the gate.

One request per pair, both images in it, in path order (the order `/pairs`
stores them), temperature 0, the /pairs buttons' own wording as the two
answers. Each image goes through `caption.prepare` and the 768px cap
`caption.llamaswap` uses, so the model sees what the captioner sees.

  .venv/bin/python probes/frame_gate.py            # llama-swap must be up
"""
import base64
import io
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from PIL import Image

from pad import attrs, caption
from pad import db as padb
from pad.util import tmap, urlopen_retry

OUT = os.path.join(os.path.dirname(__file__), "frame_gate.json")
PROMPT = ("Two pixel art images. Are they the same subject in another frame or"
          " pose (for example two frames of one animation, or one character"
          " facing another way), or are they two different images? Answer with"
          " exactly one word: same or different.")


def png(path):
    im = caption.prepare(path)
    if im is None:
        return None
    if max(im.size) > caption.LLM_MAX_PX:
        im = im.copy()
        im.thumbnail((caption.LLM_MAX_PX, caption.LLM_MAX_PX), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def ask(pair):
    a, b, kind = pair
    ia, ib = png(a), png(b)
    if ia is None or ib is None:
        return kind, None, "undecodable", None
    body = json.dumps({
        "model": attrs.MODEL, "max_tokens": 4, "temperature": 0,
        "logprobs": True, "top_logprobs": 10,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Image 1:"},
            {"type": "image_url", "image_url": {"url": ia}},
            {"type": "text", "text": "Image 2:"},
            {"type": "image_url", "image_url": {"url": ib}},
            {"type": "text", "text": PROMPT}]}],
    }).encode()
    import urllib.request
    req = urllib.request.Request(f"{attrs.LLM}/chat/completions", body,
                                 {"Content-Type": "application/json"})
    choice = json.loads(urlopen_retry(req))["choices"][0]
    out = choice["message"]["content"]
    word = out.strip().lower()
    said = "frame" if word.startswith("same") else (
        "different" if word.startswith("diff") else None)
    # P(same) from the first token's alternatives: the mass on tokens that
    # begin "same" against those that begin "diff", renormalised over the two
    lp = ((choice.get("logprobs") or {}).get("content") or [{}])[0].get("top_logprobs", [])
    same = sum(np.exp(t["logprob"]) for t in lp if t["token"].strip().lower().startswith("same"))
    diff = sum(np.exp(t["logprob"]) for t in lp if t["token"].strip().lower().startswith("diff"))
    p = float(same / (same + diff)) if same + diff > 0 else None
    return kind, said, out, p


def balanced(truth, said):
    rec = [np.mean(said[truth == k] == k) for k in ("frame", "different")]
    return float(np.mean(rec)), rec


def main():
    from scipy.stats import binomtest

    d = padb.connect()
    pairs = [tuple(r) for r in d.execute(
        "SELECT coalesce(ia.clean_path, ia.path), coalesce(ib.clean_path, ib.path), v.kind"
        "  FROM pair_verdicts v JOIN images ia ON ia.id = v.a_id"
        "  JOIN images ib ON ib.id = v.b_id"
        " WHERE v.kind IN ('frame', 'different') ORDER BY v.a_id, v.b_id")]
    got = list(tmap(ask, pairs, workers=caption.PARALLEL))
    json.dump([{"a": p[0], "b": p[1], "kind": k, "said": s, "raw": r, "p_same": ps}
               for p, (k, s, r, ps) in zip(pairs, got)], open(OUT, "w"), indent=1)

    rows = [(k, s) for k, s, _, _ in got if s is not None]
    truth = np.array([k for k, _ in rows])
    said = np.array([s for _, s in rows])
    n, hit = len(rows), int((truth == said).sum())
    bal, rec = balanced(truth, said)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(10000):
        i = rng.integers(n, size=n)
        if len(set(truth[i])) == 2:
            boots.append(balanced(truth[i], said[i])[0])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    alo, ahi = binomtest(hit, n).proportion_ci()
    major = max(np.mean(truth == "frame"), np.mean(truth == "different"))
    print(f"pairs {len(pairs)}, answered {n} ({len(pairs) - n} unparsed/undecodable)")
    print(f"  frame {int((truth == 'frame').sum())}  different"
          f" {int((truth == 'different').sum())}")
    print(f"  said frame {int((said == 'frame').sum())}  different"
          f" {int((said == 'different').sum())}")
    print(f"recall frame {rec[0]:.3f}  recall different {rec[1]:.3f}")
    print(f"balanced accuracy {bal:.3f} [{lo:.3f}, {hi:.3f}]  -> gate"
          f" {'PASSES' if lo > 0.5 else 'FAILS'} (lower bound > 0.5)")
    print(f"accuracy {hit}/{n} = {hit / n:.3f} [{alo:.3f}, {ahi:.3f}]"
          f" against a majority rate of {major:.3f}")

    from sklearn.metrics import roc_auc_score
    scored = [(k == "frame", ps) for k, _, _, ps in got if ps is not None]
    if len({y for y, _ in scored}) == 2:
        y = np.array([s[0] for s in scored])
        ps = np.array([s[1] for s in scored])
        aucs = []
        for _ in range(10000):
            i = rng.integers(len(y), size=len(y))
            if y[i].any() and not y[i].all():
                aucs.append(roc_auc_score(y[i], ps[i]))
        lo, hi = np.percentile(aucs, [2.5, 97.5])
        print(f"exploratory: AUC of P(same) {roc_auc_score(y, ps):.3f}"
              f" [{lo:.3f}, {hi:.3f}] over {len(y)} pairs with a logprob")


if __name__ == "__main__":
    main()
