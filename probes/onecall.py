"""Can one qwen3-vl call replace florence2 + joycaption + focus + the merge?

The kill-gate for the ensemble collapse (TODO entry 40). Eight stages currently
produce one caption; `attrs` exists to reconcile models that *disagree*, and
qwen3-vl already outranks every other describer in `attrs.DESCRIBERS` (0.389
against florence2's 0.299, docs/measured/captioners.md § 2d). With one describer there is
nothing left to reconcile - so the question is whether the merge is adding
anything the single call does not, and it is a few hundred rows, not a booking.

Three arms, on the same images, scored with the same instrument bench uses
(`subject_hit` at BUDGET=12 - unbudgeted the metric rewards length and
florence2's 89 words tie qwen3-vl's 22 by accident):

  merged     the stored `merged` caption. The incumbent, exactly as production
             writes it - sighted, and costing no calls here because it is
             already in the table.
  onecall    one qwen3-vl call over the image, with the artist's distilled text
             in the prompt. The proposed replacement.
  blind      the same call with the artist's text withheld, so the difference
             between it and `onecall` is what `artist-focus` is worth inside
             the collapsed stage rather than beside it.

`--set opus` is 866 hand-written subjects (`gt-opus` + `gt-human`). They are
written by looking at the image and are not in `meta`, so the stored `merged`
arm is not reading its own answer - which is why this probe uses the stored
caption where `bench.captioners` has to re-run the merge with `blind=True`.
That does not hold for `--set pixelgpt`, whose "caption" is the prompt the
sprite was generated from and does live in the source's own fields; on that set
run the merge blind or do not quote it.

    .venv/bin/python -m probes.onecall -n 300
    .venv/bin/python -m probes.onecall -n 300 --set pixelgpt

Needs llama-swap up with `qwen3-vl` resident: stop the pipeline first
(CLAUDE.md, "Taking the GPU"), or the two contend for the same 9GB.
"""
import argparse
import base64
import io
import json
import urllib.request

import numpy as np
from PIL import Image

from pad import attrs, bench, caption, util
from pad.db import connect

# Same shape as caption.PROMPT - name the subject first, never say "sprite" -
# plus the one slot the ensemble ranks above every model. The rule is lifted
# verbatim from attrs.ARTIST_FIRST rather than paraphrased: it is what stops a
# fluent paragraph outvoting three correct words, and § 2f says it only holds
# above the align gate, which is why `attrs` demotes rather than drops.
PROMPT = """Describe this pixel art image. Name what it depicts in the first
sentence, then describe its colours and composition. Do not say "pixel art",
"sprite" or "sheet"."""

WITH_ARTIST = PROMPT + """

The artist who made it said: "{text}"

If that names a subject and you see a different one, THE ARTIST IS RIGHT: use
the artist's subject, in the artist's words. It is often terse and sometimes
says nothing about the image at all - only then ignore it."""


def ask(im, text, host="http://127.0.0.1:8090/v1", model="qwen3-vl",
        max_new=160):
    """One captioner call. Inlined rather than routed through
    `caption.llamaswap`, which takes one prompt for the whole batch and this
    needs one per image - a probe is the wrong place to change that signature.
    Everything else (the 768px cap, enable_thinking off) is copied from it and
    the comments there say why each one matters."""
    if max(im.size) > caption.LLM_MAX_PX:
        im = im.copy()
        im.thumbnail((caption.LLM_MAX_PX,) * 2, Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    prompt = WITH_ARTIST.format(text=text) if text else PROMPT
    body = json.dumps({
        "model": model, "max_tokens": max_new, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {
                "url": "data:image/png;base64,"
                       + base64.b64encode(buf.getvalue()).decode()}}]}],
    }).encode()
    req = urllib.request.Request(f"{host}/chat/completions", body,
                                 {"Content-Type": "application/json"})
    resp = util.urlopen_retry(req)
    return json.loads(resp)["choices"][0]["message"]["content"].strip()


def artist_text(row):
    """What `artist-focus` distilled, falling back to the raw post.

    `""` is a real answer there (the post said nothing about the picture) and
    must stay distinguishable from the NULL that means focus never reached the
    row - on a NULL the raw text is the honest stand-in, because that is what
    `attrs.source_text` would have used.
    """
    if row["artist_text"] is not None:
        return row["artist_text"]
    return attrs.raw_text(row["meta"]) if row["meta"] else ""


def boot(hit, n=10_000, seed=0):
    """Percentile bootstrap over images. Not a Wald half-width: it is
    identically zero at 0 and at 1, which is the case a small arm spends most
    of its life in (docs/measured/duplicates.md § 14bh)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(hit), (n, len(hit)))
    m = hit[idx].mean(1)
    return hit.mean(), *np.percentile(m, [2.5, 97.5])


def paired(a, b, n=10_000, seed=0):
    """The difference, resampled on the *same* images - which is the number the
    gate is read off. Two independent CIs can overlap while the paired
    difference is unambiguous, and both arms see the same pictures here."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = (a - b)[idx].mean(1)
    return (a - b).mean(), *np.percentile(d, [2.5, 97.5])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-n", type=int, default=300)
    ap.add_argument("--set", dest="evalset", default="opus")
    ap.add_argument("--budget", type=int, default=bench.BUDGET)
    ap.add_argument("--workers", type=int, default=caption.PARALLEL)
    args = ap.parse_args(argv)

    db = connect()
    ids, paths, truth, _fam, _cat = bench.evalset(db, args.n,
                                                  source=args.evalset)
    assert ids is not None, "a directory eval set has no stored merge to compare"

    rows = {r["id"]: r for r in db.execute(
        "SELECT id, artist_text, meta FROM images WHERE id IN (%s)"
        % ",".join(map(str, ids)))}
    merged = dict(db.execute(
        "SELECT image_id, text FROM captions WHERE model='merged'"
        " AND image_id IN (%s)" % ",".join(map(str, ids))))

    # every image is loaded once and both arms share it: decode is ~0.7s on the
    # big ones and this is the half of the probe that is not the card.
    ims = {i: caption.prepare(p) for i, p in zip(ids, paths)}
    keep = [i for i in ids if ims.get(i) is not None]
    print(f"{len(keep)} of {len(ids)} images decoded; "
          f"{sum(1 for i in keep if merged.get(i))} have a merged caption",
          flush=True)

    got = {}
    for arm, sighted in (("onecall", True), ("blind", False)):
        jobs = [(ims[i], artist_text(rows[i]) if sighted else "") for i in keep]
        out = list(util.tmap(lambda a: ask(*a), jobs, args.workers))
        got[arm] = dict(zip(keep, out))
        print(f"{arm}: {sum(1 for t in out if t)} answered", flush=True)

    label = {i: t for i, t in zip(ids, truth)}
    arms = {"merged": {i: merged.get(i, "") for i in keep}, **got}
    hits = {}
    print(f"\n{'arm':<10}{'subj@' + str(args.budget):>10}"
          f"{'95% CI':>20}{'answered':>10}")
    for name, cands in arms.items():
        h = np.array([bench.subject_hit(cands.get(i, ""), label[i], args.budget)
                      for i in keep], float)
        hits[name] = h
        m, lo, hi = boot(h)
        cov = sum(1 for i in keep if cands.get(i)) / len(keep)
        print(f"{name:<10}{m:10.4f}   [{lo:.4f}, {hi:.4f}]{cov:10.2f}")

    print("\npaired differences, resampled on the same images:")
    for a, b in (("onecall", "merged"), ("onecall", "blind")):
        d, lo, hi = paired(hits[a], hits[b])
        verdict = "" if lo < 0 < hi else "  <- resolved"
        print(f"  {a} - {b:<8}{d:+.4f}   [{lo:+.4f}, {hi:+.4f}]{verdict}")
    print("\nThe gate: `onecall - merged` above zero retires four stages. Inside"
          "\nzero it is a *bound*, not a null - quote the interval and what it is"
          "\na fraction of (docs/measured/throughput.md § 14s), because equivalence is the"
          "\nresult that retires them just as well at a fourteenth of the cost.")


if __name__ == "__main__":
    main()
