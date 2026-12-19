"""Entry 15, arms 3 and 4: what a merge call costs, on the rows that keep it.

Three arms over the hand-written subjects (`bench.evalset(..., 'opus')`), all
blind (no artist text, no dataset caption - they carry the answer), one
qwen3-vl entry as the pipeline runs it, `attrs.PARALLEL` in flight:

* base  - `OLD` and `CAPTION_SCHEMA`, what the stage sent until § 14dj;
* order - the same pieces with every literal first and every interpolation
          after, so consecutive prompts share a long prefix and llama.cpp's slot
          skips its prefill (§ 14c priced it at 21% of the call on the old model).
          It won, and is `attrs.PROMPT` now;
* plain - `OLD` with the JSON block replaced by "write the caption",
          sent with no schema: the constrained decode removed.

Yardstick: subj@12, paired against base with a bootstrap over images, and
calls/min with the card beside it. The prefill and decode split is read off the
`print_timing` lines llama-server appends during each arm. Nothing is written:
`pad bench caption merged` overwrites the live `merged` rows of these images and
drops their text vectors, which a measurement has no business doing.

    ./gpu-job.sh attrs-arms env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.attrs_arms
"""
import os
import re
import time

import numpy as np

from pad import attrs, bench, util
from pad import db as dbmod

LOG = os.path.expanduser("~/llm/logs/llama-server.log")
WARM = 12

# attrs.PROMPT until § 14dj adopted the `order` arm: the quoted base arm
OLD = """Several sources describe the same pixel art image and they
disagree. Resolve every disagreement by trusting them in this order:

{artist_rule}
{sources}

Describe only what the sources support: never invent a detail of your own, and
never state what the image does *not* contain.

Commit to a subject. The sources will disagree about what the image depicts -
that is why they are ranked. Take the subject named by the highest-ranked
source above that names one, and write it as a plain statement. Do NOT retreat to "two shapes",
"an abstract arrangement" or "several objects" merely because the sources
disagree: a named subject that turns out wrong is more useful than a
description of coloured rectangles, which is true of every image here. Only if
no source names any subject at all should you describe shapes and colours.

Measured facts (authoritative, never contradict these):
{facts}

What the artist said:
{source}

Model descriptions, most trustworthy first:
{captions}

Write the caption as a plain description of the image: never mention the
sources, the artist or this instruction, and never quote a hex colour code.

Not everything here is pixel art. The corpus holds digital paintings, vector
illustration, sketches and screenshots too, and they are wanted as themselves.
Say what the image actually is, never "pixel art" by default.

{fields}
"""

PLAIN = """Reply with the caption only - two or three sentences describing the image,
the reconciled description. Say what the image is of and what kind of thing it
is; if the image has a setting, a time of day or a mood, they belong in this
sentence. No JSON, no preamble."""


def timings(start):
    """(prompt tokens, prompt ms, decode tokens, decode ms, requests) logged since byte `start`."""
    with open(LOG, "rb") as f:
        f.seek(start)
        text = f.read().decode("utf-8", "replace")
    p = re.findall(r"prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens", text)
    e = re.findall(r"\s eval time =\s+([\d.]+) ms /\s+(\d+) tokens", text)
    return (sum(int(t) for _, t in p), sum(float(m) for m, _ in p),
            sum(int(t) for _, t in e), sum(float(m) for m, _ in e), len(p))


def arm(prompts, schema):
    ask = attrs._attempt(lambda p: attrs.ask(p, schema=schema, max_tokens=400))
    start = os.path.getsize(LOG)
    with bench.card() as smi:
        t0 = time.time()
        got = list(util.tmap(ask, prompts, attrs.PARALLEL))
        secs = time.time() - t0
    out = []
    for a, err in got:
        if err is not None:
            out.append("")
        elif isinstance(a, dict):
            out.append(a.get("caption", ""))
        else:
            out.append(str(a).strip())
    return out, secs, smi, timings(start)


def paired(hit, base, boots=2000):
    rng = np.random.default_rng(0)
    d = [hit[k].mean() - base[k].mean() for k in (rng.integers(0, len(hit), len(hit)) for _ in range(boots))]
    return hit.mean() - base.mean(), *np.percentile(d, [2.5, 97.5])


def main():
    db = dbmod.connect()
    ids, _, truth, _, _ = bench.evalset(db, 10_000, source="opus")
    rows = {r["id"]: r for r in db.execute(
        "SELECT id, width, height, n_colors, palette, pixel_scale, meta, artist_text, human_medium, alpha_ratio"
        " FROM images WHERE id IN (%s)" % ",".join(map(str, ids)))}
    keep = [k for k, i in enumerate(ids) if i in rows and bench.subject_words(truth[k])]
    ids, truth = [ids[k] for k in keep], [truth[k] for k in keep]
    print(f"{len(ids)} hand-written subjects", flush=True)

    base_prompts = [attrs.build_prompt(db, rows[i], blind=True, template=OLD) for i in ids]
    arms = {"base": (base_prompts, attrs.CAPTION_SCHEMA),
            "order": ([attrs.build_prompt(db, rows[i], blind=True) for i in ids], attrs.CAPTION_SCHEMA),
            "plain": ([attrs.build_prompt(db, rows[i], blind=True, fields=PLAIN, template=OLD) for i in ids], None)}
    arm(base_prompts[:WARM], attrs.CAPTION_SCHEMA)          # the load is not a rate
    hits = {}
    for name, (prompts, schema) in arms.items():
        caps, secs, smi, (pt, pms, et, ems, n) = arm(prompts, schema)
        hits[name] = np.array([bench.subject_hit(c, t, bench.BUDGET) for c, t in zip(caps, truth)], float)
        line = (f"  {name:<5} subj@12 {hits[name].mean():.3f}  empty {sum(not c for c in caps)}"
                f"  {len(prompts) / secs * 60:.1f} calls/min"
                f" | card {smi.get('util', 0):.0f}% {smi.get('watts', 0):.0f}W"
                f" | prefill {pt / max(n, 1):.0f} tok/call at {pt / max(pms, 1) * 1000:.0f} tok/s,"
                f" decode {et / max(n, 1):.0f} tok/call at {et / max(ems, 1) * 1000:.0f} tok/s/slot"
                f" ({n} timed)")
        if name != "base":
            line += "  | vs base {:+.3f} [{:+.3f}, {:+.3f}]".format(*paired(hits[name], hits["base"]))
        print(line, flush=True)
    attrs.unload()


if __name__ == "__main__":
    main()
