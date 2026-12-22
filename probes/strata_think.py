"""Strata with thinking on, first 80 opus rows that also have a qwen3-vl caption (todo/139)."""
import base64, io, json, os, time, urllib.request
import numpy as np
from pad import bench, caption, db as d
db = d.connect()
ids, paths, truth, _, _ = bench.evalset(db, 400, source="opus")
q = dict(db.execute("SELECT image_id,text FROM captions WHERE model='qwen3-vl' AND image_id=ANY(?)", (list(ids),)))
off = {r["id"]: r["text"] for r in map(json.loads, open("scratchpad/strata_caption.jsonl"))}
rows = [(i, p, t) for i, p, t in zip(ids, paths, truth) if i in q and bench.subject_words(t)][:50]
out, toks, t0 = {}, [], time.time()
for k, (i, p, t) in enumerate(rows, 1):
    im = caption.prepare(p); im.thumbnail((768, 768), 0)
    b = io.BytesIO(); im.save(b, format="PNG")
    body = json.dumps({"model": "swift-1.5-iq2_xs", "temperature": 0, "max_tokens": 1500,
        "chat_template_kwargs": {"enable_thinking": True},
        "messages": [{"role": "user", "content": [{"type": "text", "text": caption.PROMPT},
          {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}]}]}).encode()
    r = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8085/v1/chat/completions", body,
        {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["PAD_LLM_KEY"]}), timeout=300).read())
    out[i] = (r["choices"][0]["message"].get("content") or "").strip(); toks.append(r["usage"]["completion_tokens"])
    if k % 10 == 0: print(k, f"{k/(time.time()-t0)*60:.1f} img/min, {np.mean(toks):.0f} tok/answer", flush=True)
json.dump(out, open("scratchpad/strata_think.json", "w"))
h = lambda m: np.array([bench.subject_hit(m[i], t, 12) for i, _, t in rows], float)
a, b, c = h(out), h(off), h(q)
rng = np.random.default_rng(139)
for name, x in (("think - nothink", a - b), ("think - qwen3-vl", a - c)):
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    print(name, f"{x.mean():+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}] n={len(x)}")
print("subj@12 think", a.mean(), "nothink", b.mean(), "qwen3-vl", c.mean(), "empty", sum(not v for v in out.values()))
