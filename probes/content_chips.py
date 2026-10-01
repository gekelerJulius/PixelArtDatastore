"""Entry 101 part 1: the content chip deck - human truth per (image, noun).

Nothing here scores a noun against a person. The subject deck grades whole
captions and `tagconf` grades wd-tagger's own chips, so a content tagger built
from caption nouns (part 2) has no ruler - and one scored on caption agreement
measures its own construction (§ 14u). This deals that ruler.

**The vocabulary** is the `EVAL_N` commonest nouns of the `merged` captions:
spaCy NOUN lemmas after `content_ridge`'s medium/colour/viewpoint strip (§ 14fd),
less `NOT_CONTENT` - the layout and abstraction nouns ("view", "scene", "pose",
"mood") no person can call present or absent. `--vocab` writes it to
`content_vocab.json` beside this file, and the deck, the tally and the heads
all read that one list. It is a closed set on purpose: a per-noun AUC needs
positives *and* negatives of the same noun, and chips spread over 2k nouns
would leave almost every noun with one side empty.

**A card** is one image and `PER_CARD` chips, mixed so no scorer owns the deck
(the entry's own worry): up to `CAPS` nouns any captioner named, `WD_HI` nouns
wd-tagger calls above the stage's 0.35 cut, `WD_LO` from below it, and decoys
to fill - the vocabulary nouns dealt least so far, which evens the per-noun
counts. The card stores each chip's sources, wd's score for every vocabulary
noun and which nouns each captioner named, so the tally scores wd, the
captioners and (later) the noun heads on the same chips with no second pass. wd
scores a noun by its best tag whose last word lemmatises to it ("fake antlers"
-> antler): one-word matches alone would hand it only the plurals it spells
the same.

**The size, written before any card is answered.** ±0.02 on a noun-stratified
AUC near 0.75 (wd is 0.68-0.76 per tag) is Hanley-McNeil's var ~0.118/n: about
**1,130 positive and 1,130 negative chips**, before the design effect of
chips sharing an image. At the expected ~half positive a card, that is ~300
cards of 8. `--tally` prints the bootstrap half-width it actually got, so a
short deck says so rather than being assumed enough.

Answers are `noun:<noun>` verdicts, never `tag:`: `bench.tag_precision` counts
every `tag:` row as a shipped wd tag. A noun a person types in is the same
verdict with ok=true.

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/content_chips.py --vocab
    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu OMP_NUM_THREADS=12 \\
        .venv/bin/python probes/content_chips.py --draw 300
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/content_chips.py --tally
"""
import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from pad import db as dbmod, pg

sys.path.insert(0, str(Path(__file__).parent))
from content_ridge import BG, RX  # noqa: E402
from tag_confidence import SHIPPED, tag  # noqa: E402

VOCAB = Path(__file__).with_name("content_vocab.json")
CARD, PREFIX = "content:card", "noun:"
SOURCES = ("merged", "florence2", "qwen3-vl", "dataset")
EVAL_N = 100
VOCAB_SAMPLE = 30_000
PER_CARD, CAPS, WD_HI, WD_LO = 8, 3, 2, 1
MIN_SIDE = 5            # a noun's AUC needs this many chips on each side
# Read off the top 400 lemmas of 30k merged captions: layout, framing, mood and
# the words the strip leaves behind ("spiky", "four", "t"). Ambiguous ones go
# too - "tank" is mostly "tank top", "short" is shorts or an adjective - since a
# chip nobody can read the same way twice measures the reader.
NOT_CONTENT = set("""
character figure creature object item element thing view side scene pose
background viewer top short grid expression design appearance front game pattern
dot accent square effect line stance profile setting angle art right portrait
edge border mood atmosphere left spiky aesthetic corner bottom structure shape
back scheme detail form environment row feature composition bar surface base
four circle formation option layout title space illustration sense build theme
pixel digital frame foreground display depth standing motion cross focus
gradient action set number section other collection life size reading distance
area contrast arrangement posture manner triangular group collage range
grayscale indoor lighting variation overall middle name control icon tank light
battle combat gameplay fantasy horror parody energy health level mechanic user
player enemy gold silver brown purple blue green red gray dark fi backdrop
silhouette tile
""".split())


def _nlp():
    import spacy
    return spacy.load("en_core_web_sm", disable=["parser", "ner"])


def nouns(texts, nlp=None, n_process=1):
    """[set of content noun lemmas] per text; None or "" is an empty set."""
    nlp = nlp or _nlp()
    clean = (RX.sub(" ", BG.sub(" ", t or "")) for t in texts)
    return [{w.lemma_.lower() for w in doc if w.pos_ == "NOUN" and w.lemma_.isalpha()
             and w.lemma_.lower() not in NOT_CONTENT}
            for doc in nlp.pipe(clean, batch_size=256, n_process=n_process)]


def vocab(db):
    txt = [t for t, in db.execute(
        "SELECT c.text FROM captions c JOIN images i ON i.id = c.image_id"
        " WHERE c.model = 'merged' AND i.state = 'live'"
        " ORDER BY (c.image_id * 2654435761) % 1000003 LIMIT ?", (VOCAB_SAMPLE,))]
    df = Counter()
    for s in nouns(txt, n_process=6):
        df.update(s)
    top = [w for w, _ in df.most_common(EVAL_N)]
    VOCAB.write_text(json.dumps({"n": len(txt), "nouns": top,
                                 "df": {w: df[w] for w in top}}, indent=1) + "\n")
    print(f"{len(df):,} nouns over {len(txt):,} captions; top {EVAL_N} from"
          f" {top[0]} ({df[top[0]]}) to {top[-1]} ({df[top[-1]]}) -> {VOCAB.name}")


def load_vocab():
    return json.loads(VOCAB.read_text())["nouns"]


def wd_nouns(scores, V, lemma):
    """{noun: wd's best probability over tags whose last word lemmatises to it}."""
    out = {}
    for t, p in scores.items():
        n = lemma.get(t.split()[-1])
        if n in V and p > out.get(n, 0):
            out[n] = round(float(p), 4)
    return out


def deal(caps, wd, V, dealt, rng):
    """{noun: [sources]} for one image. `caps` {model: set}, `wd` {noun: p},
    `dealt` the running per-noun chip count, updated in place."""
    named = set().union(*caps.values())
    hi = [n for n, p in wd.items() if p >= SHIPPED]
    lo = [n for n, p in wd.items() if p < SHIPPED]
    chips = {}
    for pool, k in ((sorted(named), CAPS), (hi, WD_HI), (lo, WD_LO)):
        pool = [n for n in pool if n not in chips]
        for n in rng.sample(pool, min(k, len(pool))):
            chips[n] = []
    # decoys: nothing on this image named them, least-dealt first
    free = [n for n in V if n not in chips and n not in named and n not in wd]
    rng.shuffle(free)
    for n in sorted(free, key=lambda n: dealt[n])[:PER_CARD - len(chips)]:
        chips[n] = ["decoy"]
    for n in chips:
        chips[n] += [m for m in caps if n in caps[m]]
        if n in wd:
            chips[n].append("wd-hi" if wd[n] >= SHIPPED else "wd-lo")
        dealt[n] += 1
    return chips


def draw(db, n):
    V = load_vocab()
    Vs = set(V)
    ids = [i for i, in db.execute(
        "SELECT i.id FROM images i JOIN captions c ON c.image_id = i.id AND c.model = 'merged'"
        " WHERE i.state = 'live' AND i.clean_path IS NOT NULL"
        "   AND NOT EXISTS (SELECT 1 FROM verdicts v WHERE v.image_id = i.id"
        "                    AND v.model = 'is_pixel_art' AND NOT v.ok)"
        "   AND NOT EXISTS (SELECT 1 FROM image_facts f WHERE f.image_id = i.id AND f.attr = ?)"
        " ORDER BY (i.id * 2654435761) % 1000003 LIMIT ?", (CARD, n))]
    text = {}
    for i, m, t in db.execute("SELECT image_id, model, text FROM captions"
                              " WHERE image_id = ANY(?) AND model = ANY(?)",
                              (ids, list(SOURCES))):
        text[i, m] = t
    nlp = _nlp()
    keys = list(text)
    caps = {}
    for (i, m), s in zip(keys, nouns([text[k] for k in keys], nlp)):
        caps.setdefault(i, {})[m] = sorted(s & Vs)
    scored = tag(db, ids)
    words = sorted({t.split()[-1] for _, s in scored for t in s})
    lemma = {w: d[0].lemma_.lower() for w, d in zip(words, nlp.pipe(words)) if len(d)}
    dealt = Counter(w for v, in db.execute("SELECT value FROM image_facts WHERE attr = ?", (CARD,))
                    for w in json.loads(v)["tags"])
    rng, now, rows = random.Random(0), time.time(), []
    for i, s in scored:
        wd = wd_nouns(s, Vs, lemma)
        c = {m: set(v) for m, v in caps.get(i, {}).items()}
        chips = deal(c, wd, V, dealt, rng)
        rows.append((i, CARD, "probe:content", json.dumps(
            {"tags": chips, "wd": wd, "cap": caps.get(i, {})}), 0.0, dbmod.utcnow()))
    db.executemany(pg.FACT_KEEP, rows)
    db.commit()
    src = Counter(s for _, _, _, v, _, _ in rows for ss in json.loads(v)["tags"].values() for s in ss)
    print(f"{len(rows)} cards, {sum(len(json.loads(r[3])['tags']) for r in rows)} chips,"
          f" by source {dict(src)}; nouns dealt min {min(dealt[w] for w in V)}"
          f" max {max(dealt.values())}. Answer them at /label?q=content")


def judged(db):
    """[(image, noun, ok, card)] for every answered chip; the newest answer wins."""
    cards = {i: json.loads(v) for i, v in db.execute(
        "SELECT image_id, value FROM image_facts WHERE attr = ?", (CARD,))}
    out = {}
    for i, m, ok in db.execute("SELECT image_id, model, ok FROM verdicts"
                               " WHERE model LIKE 'noun:%' AND image_id = ANY(?) ORDER BY at",
                               (list(cards),)):
        out[i, m[len(PREFIX):]] = ok
    return [(i, n, bool(ok), cards[i]) for (i, n), ok in out.items()]


def auc(rows, score, boots=1000):
    """Macro and positive-weighted noun-stratified AUC, each with a 95%
    bootstrap interval over images; nouns short of MIN_SIDE a side are out."""
    from sklearn.metrics import roc_auc_score
    by = {}
    for i, n, ok, c in rows:
        by.setdefault(n, []).append((i, ok, score(n, c)))
    imgs = sorted({r[0] for r in rows})

    def point(w):
        a, k = [], []
        for n, rs in by.items():
            y = np.array([ok for _, ok, _ in rs])
            wt = np.array([w.get(i, 0) for i, _, _ in rs])
            if (wt * y).sum() < MIN_SIDE or (wt * ~y).sum() < MIN_SIDE:
                continue
            a.append(roc_auc_score(y, [s for _, _, s in rs], sample_weight=wt))
            k.append((wt * y).sum())
        return (np.mean(a), np.average(a, weights=k), len(a)) if a else (np.nan, np.nan, 0)

    m, f, nn = point({i: 1 for i in imgs})
    rng = np.random.default_rng(0)
    bs = np.array([point(Counter(rng.choice(imgs, len(imgs))))[:2] for _ in range(boots)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    return m, f, nn, lo, hi


def pairs(rows, score, boots=1000):
    """Share of same-noun (present, absent) chip pairs the scorer orders right,
    ties half, with a 95% bootstrap over images. Needs no MIN_SIDE, so it reads
    before any noun can be scored alone; comparing within a noun keeps one
    noun's score offset (a zero-shot cosine's, say) out of another's pairs."""
    by = {}
    for i, n, ok, c in rows:
        by.setdefault(n, []).append((i, ok, score(n, c)))
    imgs = sorted({r[0] for r in rows})

    def point(w):
        hit = tot = 0.0
        for rs in by.values():
            P = [(w.get(i, 0), s) for i, ok, s in rs if ok and w.get(i, 0)]
            N = [(w.get(i, 0), s) for i, ok, s in rs if not ok and w.get(i, 0)]
            for a, x in P:
                for b, y in N:
                    tot += a * b
                    hit += a * b * ((x > y) + 0.5 * (x == y))
        return hit / tot if tot else np.nan, tot

    v, k = point({i: 1 for i in imgs})
    rng = np.random.default_rng(0)
    bs = np.array([point(Counter(rng.choice(imgs, len(imgs))))[0] for _ in range(boots)])
    return v, int(k), *np.nanpercentile(bs, [2.5, 97.5]), bs


def heads(db, rows):
    """content_heads.py's arms and its zero-shot baseline as scorers, once its
    file exists. The score is stored on the card dict (`c["heads"]`), which is
    all a scorer is handed."""
    import content_heads as ch
    if not ch.HEADS.exists():
        return {}
    from pad import suspects
    h = np.load(ch.HEADS)
    V = list(h["vocab"])
    cards = {i: c for i, _, _, c in rows}
    vec = suspects.vectors(db, list(cards))
    ids = [i for i in cards if i in vec]
    X = np.stack([vec[i] for i in ids])
    named = {m: [set(cards[i]["cap"][m]) if m in cards[i]["cap"] else None for i in ids]
             for m in ("merged", *ch.WITNESS)}
    A = ch.agreement(named, V)
    Z = {a: ch.score(a, X, A, h) for a in ch.ARMS}
    Z["zeroshot"] = X / np.linalg.norm(X, axis=1, keepdims=True) @ h["zeroshot_T"]
    col = {w: j for j, w in enumerate(V)}
    for k, i in enumerate(ids):
        cards[i]["heads"] = {a: Z[a][k] for a in Z}
    return {f"head:{a}": lambda n, c, a=a: float(c["heads"][a][col[n]]) if "heads" in c else 0.0
            for a in Z}


def tally(db):
    rows = judged(db)
    pos = sum(ok for *_, ok, _ in rows)
    print(f"{len(rows)} judged chips on {len({r[0] for r in rows})} images, {pos} present")
    V = set(load_vocab())
    typed = [r for r in rows if r[1] not in r[3]["tags"]]
    print(f"  {len(typed)} typed in ({sum(r[1] in V for r in typed)} in the vocabulary)")
    first = Counter()
    for _, n, ok, c in rows:
        if n in c["tags"]:
            for s in set(c["tags"][n]):
                first[s, ok] += 1
    print("  present by chip source: " + ", ".join(
        f"{s} {first[s, True]}/{first[s, True] + first[s, False]}"
        for s in sorted({s for s, _ in first})))
    rows = [r for r in rows if r[1] in V]
    scorers = {"wd-tagger": lambda n, c: c["wd"].get(n, 0.0)}
    for m in SOURCES:
        scorers[m] = lambda n, c, m=m: float(n in c["cap"].get(m, ()))
    scorers.update(heads(db, rows))
    print("  scorer       macro [95%]              weighted [95%]           nouns"
          "   same-noun pairs [95%]")
    boot = {}
    for name, f in scorers.items():
        # a captioner is scored only on the images it captioned
        rs = rows if name not in SOURCES else [r for r in rows if name in r[3]["cap"]]
        if rs:
            m, w, nn, lo, hi = auc(rs, f)
            v, k, plo, phi, boot[name] = pairs(rs, f)
            print(f"  {name:13s}  {m:.3f} [{lo[0]:.3f}, {hi[0]:.3f}]   {w:.3f} [{lo[1]:.3f}, {hi[1]:.3f}]   {nn:<5d}"
                  f"   {v:.3f} [{plo:.3f}, {phi:.3f}] of {k}")
    # paired: every scorer on all rows draws the same seeded resamples of the
    # same images, so the difference per resample is the paired bootstrap
    for name in [n for n in boot if n.startswith("head:")]:
        d = boot[name] - boot["wd-tagger"]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        print(f"  {name} - wd-tagger, same-noun pairs: {np.nanmean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", action="store_true")
    ap.add_argument("--draw", type=int)
    ap.add_argument("--tally", action="store_true")
    args = ap.parse_args()
    db = dbmod.connect()
    if args.vocab:
        vocab(db)
    if args.draw:
        draw(db, args.draw)
    if args.tally:
        tally(db)


if __name__ == "__main__":
    main()
