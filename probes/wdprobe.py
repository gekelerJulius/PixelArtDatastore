"""Entry 23's kill-gate: is wd-tagger's own probability a tag verifier?

The entry proposes storing the probability the 0.35 threshold throws away, on
the argument that it is "the strongest per-tag prior available". That is a
schema change, a migration and a 4h30m corpus re-tag, and none of it is worth
starting if the number does not clear the bar - so the probability is measured
here on `verify.triples`' negative control first, which is the same forward
pass over a few hundred images and needs no column at all.

The bar is § 14p's: AUC against the true tag versus one stolen from another
image. Run on both draws, because they answer different questions - `opus` is
comparable with SAM3's 0.6967 and the cosine's 0.9348, and `tags` is the
population a verifier would actually police, where everything collapsed.

A word is scored by the *highest* probability among the tags that reduce to it
(`verify._tag_words`: `english text` -> `text`), because that is the mapping
every other scorer in verify.py is ranked through. A word no tag reduces to
scores 0 rather than dropping out: silence is an answer here, and § 14p's
lesson was that it has to be a term rather than a low score.
"""
import sys, json, os, hashlib, numpy as np
sys.path.insert(0, ".")
from pad import db, verify, caption

N = int(sys.argv[1]) if len(sys.argv) > 1 else 400

d = db.connect()
for source in ("opus", "tags"):
    rows = verify.triples(d, N, source, seed=0)
    # keyed on the draw, not on (source, N). The first version of this cached
    # under the loose name and `triples`' tags branch was not seedable, so the
    # second run zipped a stored score vector against a *different* set of
    # images and printed 0.7940 for it. The draw is now reproducible and the
    # key proves it rather than assuming it.
    key = hashlib.sha1(repr(rows).encode()).hexdigest()[:12]
    cache = f"probes/wdprobe-{source}-{N}-{key}.json"
    if os.path.exists(cache):
        per = json.load(open(cache))
    else:
        ims = caption.tmap(caption.prepare, [p for _, p, _, _ in rows], workers=4)
        per = []
        for text, sc in caption.tagger(ims, scores=True):
            best = {}
            for tag, prob in sc.items():
                for w in verify._tag_words(tag):
                    best[w] = max(best.get(w, 0.0), prob)
            per.append(best)
        json.dump(per, open(cache, "w"))
    t = np.array([b.get(w, 0.0) for b, (_, _, w, _) in zip(per, rows)])
    f = np.array([b.get(w, 0.0) for b, (_, _, _, w) in zip(per, rows)])
    a, k = verify.auc(t, f)
    lo, hi = verify.ci(t, f)
    print(f"{source:5s} n={k:4d}  AUC={a:.4f} [{lo:.3f}, {hi:.3f}]"
          f"  true>0 {np.mean(t>0):.1%}  false>0 {np.mean(f>0):.1%}")
    # The only non-circular subset. On the `tags` draw "true" *is* "wd wrote
    # it", so t>0 holds by construction and a pooled AUC is scoring the
    # threshold decision the label was taken from, not the probability. Where
    # both words fired, the threshold has said nothing and the number is the
    # probability's own.
    for label, m in (("both spoke", (t > 0) & (f > 0)),
                     ("either spoke", (t > 0) | (f > 0))):
        if m.sum() < 10:
            print(f"        {label}: n={int(m.sum())}, too few")
            continue
        a2, k2 = verify.auc(t[m], f[m])
        lo2, hi2 = verify.ci(t[m], f[m])
        print(f"        {label:12s} AUC={a2:.4f} [{lo2:.3f}, {hi2:.3f}]"
              f"  n={k2}  ({m.mean():.1%} of pairs)")
