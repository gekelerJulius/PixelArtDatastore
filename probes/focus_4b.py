"""todo/144 before the switch: `artist-focus` on Qwen3-VL-4B, its text path.

The 4B passed the image path (§ 14ja); one llama-swap entry serves both, and
text is not a proxy for vision nor the reverse (CLAUDE.md). 300 distinct post
texts over FOCUS_MIN that the 8B already distilled; each is asked again of
the 8B (the noise floor: the stored answers were written under the same
prompt, but sampling and slot batching move them) and of the 4B, and both are
read against the stored answer:

* empty agreement - does it also say NONE where the 8B did, and not where it
  did not; 144's bar is the lower bound clear of 0.9;
* word Jaccard of the non-empty pairs, against the 8B re-run's own.

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/focus_4b.py
"""
import random
import re

from pad import attrs, util
from pad import db as dbmod


def words(t):
    return set(re.findall(r"[a-z0-9']+", t.lower()))


def main(n=300):
    db = dbmod.connect()
    seen = {}
    for meta, out in db.execute(
            "SELECT s.meta, s.artist_text FROM image_side s JOIN images i ON i.id = s.image_id"
            " WHERE i.focus_at IS NOT NULL AND s.artist_text IS NOT NULL"
            " AND i.state = 'live' ORDER BY md5(i.id::text) LIMIT 20000"):
        t = attrs.raw_text(meta)
        if len(t) >= attrs.FOCUS_MIN:
            seen.setdefault(t, out)
    db.commit()
    texts = random.Random(144).sample(sorted(seen), min(n, len(seen)))
    print(f"{len(seen)} distinct texts over FOCUS_MIN, asking {len(texts)}")

    def ask(model):
        def one(t):
            out = attrs.ask(attrs.FOCUS_PROMPT.format(text=t), model, schema=None,
                            max_tokens=200).strip()
            return "" if out.upper().startswith("NONE") else out
        return list(util.tmap(one, texts, workers=attrs.PARALLEL))

    for name, model in (("8b rerun", "qwen3-vl-8b"), ("4b", "qwen3-vl-4b")):
        got = ask(model)
        agree = sum((not g) == (not seen[t]) for t, g in zip(texts, got))
        lo, hi = util.ci(agree, len(texts))
        both = [(words(g), words(seen[t])) for t, g in zip(texts, got) if g and seen[t]]
        jac = [len(a & b) / len(a | b) for a, b in both if a | b]
        print(f"{name:9} empty agreement {agree}/{len(texts)} = {agree / len(texts):.3f}"
              f" [{lo:.3f}, {hi:.3f}] | Jaccard {sum(jac) / max(len(jac), 1):.3f} on {len(jac)}"
              f" | empty {sum(not g for g in got)}, stored empty {sum(not seen[t] for t in texts)}",
              flush=True)


if __name__ == "__main__":
    main()
