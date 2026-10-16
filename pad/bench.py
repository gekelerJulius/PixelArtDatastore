"""Score embedders and captioners against sprites whose labels we already have.

The corpus contains 20k pixelgpt sprites carrying a human caption, a family
(19) and a category (133), with the dataset's own train/test split. That is a
ground truth for both halves of the pipeline at once, and it needs no judge:

  embeddings  leave-one-out retrieval over the eval set. A model that puts the
              same kind of sprite next to itself scores; one that clusters by
              background colour does not. Reported as top-1 accuracy and mAP@10
              on the *category*, the harder of the two labels.

  captions    both the candidate caption and the ground-truth caption are put
              through one fixed text embedder, and every candidate is matched
              against every ground truth. R@1 is "the caption describes this
              sprite better than it describes the other 499" - a paraphrase
              still wins, a confident hallucination does not. `fam` is the same
              match scored leniently: the nearest ground truth only has to be
              from the same family.

Four eval sets, all local:

  pixelgpt  20k 24x24 sprites, ground-truth caption + 19 families + 133
            categories, with the dataset's own test split. Its caption is the
            prompt the sprite was generated *from*, so it is a ceiling of maybe
            0.6, not 1.0 - fine for ranking models against each other.
  a directory  every subdirectory is a class and every filename is the subject
            (`--set ~/Projects/TheKnownWorld/assets`: 154 game sprites,
            16-32px, 8 folders). The cleanest labels here.
  lpc       50k 128x128 four-view characters whose generated caption names
            body, skin, clothing, hair and weapon. The only set that is not a
            tiny sprite.
  gt        every image in the store carrying a ground-truth caption, whichever
            source supplied it (`gt:knownworld` for one of them). The same
            images as the first two, but read from the store: the captions are
            stored, so re-scoring a captioner costs no GPU at all, and align
            and attrs can be scored on the same rows. `pad ingest --gt <dir>`
            is how a labelled tree joins it.

What it measured, August 2026 (`pad bench embed ...` / `pad bench caption ...`):

  embedders, cat@1 on pixelgpt / class@1 on the asset set
    siglip2-naflex      0.210 / 0.922    <- best; a stage until 2026-09-14 (pipeline.STAGES)
    siglip2-384         0.188 / 0.870    <- the corpus's existing vectors
    dinov3-vitl16       0.168 / 0.857
    dinov2-large        0.128 / 0.797
    siglip2+naflex      0.210 / 0.903    concatenated: better on one set, worse
                                         on the other, i.e. not worth a stage
    wemm                0.128 / 0.851    WeMM-Embedding-2B, a VLM embedder
                                         (§ 14cd): -0.056 [-0.090, -0.024]
                                         paired on pixelgpt, tie on the assets
  captioners, R@1 / family, asset set (pixelgpt) [lpc, 128px]
    florence2   0.221 / 0.435  (0.125 / 0.250)  [0.073 / 0.287]  ~0.1s an image
    joycaption  0.175 / 0.442  (0.075 / 0.190)  [0.080 / 0.313]  ~5s, 8B at NF4
    qwen3-vl:8b 0.130 / 0.351  (0.090 / 0.190)                   ~10s, Q4_K_M
    wd-tagger   0.071 / 0.286                            anime tagger, wrong domain
    merged                     (0.110 / 0.250)   the ensemble, artist's words hidden

  The captioners are ranked on `--set opus` now, by subject accuracy rather
  than by this cosine (§ 2c). Newest there, on 200 rows (§ 14cd): qwen3-vl
  0.376, eagle2.5-8b 0.365 - a pooled tie that is +0.114 below 32px and -0.119
  above it - joycaption 0.296, qwen3.8-27b (IQ2_XS) 0.275, florence2 0.243.
  probes/capgate.py is what turns two of those into a difference with a bound.

  Read from the store rather than the directory, the asset set scores
  0.875 class@1 for siglip2 (0.870 as files) and 0.229/0.472 for florence2
  (0.221/0.435): the same numbers, so `gt:knownworld` is the cheaper way to ask.
  Ten of its 154 files are not in it - eight below MIN_SIDE, and grass.png and
  water.png are single-colour tiles that `blank` catches.

  The captioner ranking flips with sprite size - florence2 wins at 16-32px,
  joycaption at 128px - which is why attrs.rank() is size-conditional. The
  merge was *below* its best member (0.075 / 0.190) until the prompt told it to
  commit to a subject instead of retreating to "two shapes" when its sources
  disagreed; that one paragraph is worth more than the choice of second model.

Two of the research document's headline recommendations did not survive this:
DINOv3 loses to SigLIP2 on both sets, and the big art-domain captioners lose to
the 0.77B generalist on pixel art. The nearest-neighbour upscale it insists on
made no measurable difference to either encoder (top-1 identical at 16x, 24x
and 48x on the asset set) - it is kept because it is free and cannot hurt, not
because it was the win.

ponytail: retrieval on labelled slices only. It says nothing about style or
duplicate-detection quality, which is the one thing DINO is supposed to be for.
"""
import collections
import contextlib
import glob
import itertools
import os
import re
import subprocess
import threading
import time

import numpy as np

from . import embed, ingest, util

EVAL_N = 500
# first-N-words the subject metric is allowed to see, so a 89-word caption
# and a 5-word one are asked the same question.
BUDGET = 12


@contextlib.contextmanager
def card(every=1.0):
    """Sample nvidia-smi for as long as the block runs; yields a dict it fills.

    CLAUDE.md's rule, as three lines a probe can wrap around anything: a rate
    is not a measurement without the card's utilisation beside it, and the
    failure it catches - a stage that owns the GPU and does not saturate it -
    is invisible in a single reading taken after the work has stopped. The
    captioner sat at 85 img/min and 45% for two weeks (§ 14f).
    """
    out, stop = {}, threading.Event()
    seen = []

    def watch():
        while not stop.wait(every):
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,memory.used",
                 "--format=csv,noheader,nounits"], capture_output=True, text=True)
            if r.stdout.strip():
                seen.append([float(x) for x in r.stdout.strip().split(", ")])

    t = threading.Thread(target=watch, daemon=True)
    t.start()
    t0 = time.time()
    try:
        yield out
    finally:
        stop.set()
        out["seconds"] = time.time() - t0
        out["samples"] = len(seen)
        if seen:
            a = np.array(seen)
            out["util"], out["watts"], out["vram"] = a.mean(0).round(1)
            out["peak_vram"] = a[:, 2].max()


def rate(out, n, corpus=None):
    """One line: images/s, what it implies corpus-wide, and the card beside it."""
    r = n / max(out.get("seconds", 0), 1e-9)
    s = f"{n} in {out['seconds']:.1f}s = {r:.2f} img/s ({r * 60:.1f} img/min)"
    if corpus:
        s += f" -> {corpus / r / 3600:.1f}h over {corpus:,} rows"
    if out.get("samples"):
        s += (f" | card {out['util']:.0f}% util, {out['watts']:.0f}W,"
              f" {out['peak_vram']:.0f}MiB peak")
    return s


def evalset(db, n=EVAL_N, split="test", source="pixelgpt"):
    """(ids, paths, captions, family, category) for the held-out labelled slice.

    A `source` that is a directory is a second eval set: every immediate
    subdirectory is a class (TheKnownWorld's 154 game sprites, 8 folders). No
    ground-truth captions there, so it scores embedders only.
    """
    if os.path.isdir(source):
        # any extension ingest would take, not just .png: a directory of jpegs
        # matched nothing and fell over inside retrieval() with an empty array
        # rather than saying so.
        paths = sorted(p for p in glob.glob(os.path.join(source, "*", "*"))
                       if os.path.splitext(p)[1].lower() in ingest.EXTS)
        assert paths, f"no images under {source}/*/"
        # a fixed shuffle before the cap: sorted order is grouped by folder, so
        # a small -n would otherwise be one or two classes and score nothing.
        rng = np.random.default_rng(0)
        paths = [paths[i] for i in rng.permutation(len(paths))[:n]]
        lab = np.array([p.split(os.sep)[-2] for p in paths])
        # the filename is the ground-truth subject, minus the variant suffix a
        # set of sprites carries: rider_b, face_13, archer_d -> rider, face,
        # archer. Cleaner than pixelgpt's, whose caption is the prompt the
        # sprite was generated *from* rather than a description of the result.
        stem = [re.sub(r"_(\d+|[a-z])$", "", os.path.basename(p)[:-4]) for p in paths]
        return None, paths, [s.replace("-", " ").replace("_", " ") for s in stem], lab, lab
    if source == "variants":
        # The label-free embedder set: `variants.py` already proved which live
        # images are copies/recolours/frames of each other, so the group id IS
        # the class and nothing needs labelling. 95k families of size >= 2 on
        # human art, against 143 in the only class-labelled human set left
        # after the generated sources were retired - and it is the retrieval
        # question the corpus actually asks (find me the rest of this sheet),
        # not a taxonomy someone wrote down.
        rows = db.execute(
            "SELECT i.id, COALESCE(i.clean_path, i.path) p, m.group_id g"
            " FROM membership m JOIN images i ON i.id = m.image_id"
            " JOIN groups g ON g.id = m.group_id"
            " WHERE i.state='live' AND i.clean_path IS NOT NULL"
            " AND g.kind IN ('variant','copy','animation')"
            " AND m.group_id IN (SELECT m2.group_id FROM membership m2"
            "  JOIN images i2 ON i2.id=m2.image_id WHERE i2.state='live'"
            "  AND i2.clean_path IS NOT NULL"
            "  GROUP BY m2.group_id HAVING count(*) BETWEEN 2 AND 8)"
            " ORDER BY md5(m.group_id::text), i.id").fetchall()
        # whole families, in that fixed shuffled order: a truncated family
        # leaves a singleton whose only correct neighbour is not in the set,
        # and retrieval() would score it as a miss the embedder cannot win.
        out, seen = [], None
        for r in rows:
            if len(out) >= n and r["g"] != seen:
                break
            out.append(r)
            seen = r["g"]
        lab = np.array([str(r["g"]) for r in out])
        # no ground-truth captions: an embedder set only, like the directory one
        return ([r["id"] for r in out], [r["p"] for r in out],
                [""] * len(out), lab, lab)
    if source in ("opus", "corpus"):
        # 'corpus' is the same measurement on the population the pipeline
        # actually captions: 'opus' was drawn 40 per source and has no row
        # from pixilart or spriters, which are 76.5% and 16.8% of the gated
        # live corpus. 1,000 gated live family representatives drawn uniformly
        # (probes/corpus_subjects.py), each labelled `primary; alt; alt` -
        # every way a reader might fairly name the subject, since a caption
        # saying "monster" for "oni; demon; monster" is not wrong
        # (docs/measured/captioners.md § 14hs).
        # The hand-labelled set: 826 subjects written by looking at the image,
        # 40 per source over the 14 sources with >200 images, then a second
        # draw aimed at sprites drawn below 32px, which is where the open
        # question was (docs/measured/captioners.md § 2c, § 2d). The other GT sets label
        # with a filename or a generation prompt, which is not what a captioner
        # is asked to produce - `stall` and `crop` are correct filenames and no
        # captioner will ever say them. 47 images had no determinable subject
        # and carry the label '?', which subject_words() drops from scoring.
        # 'gt-human' is the same measurement written a second way: subjects
        # typed one image at a time in `pad browse`'s /label view rather than
        # 25 to a montage sheet. Pooled because they are the same thing; kept
        # under two names so a difference in character stays visible.
        rows = db.execute(
            "SELECT i.id, COALESCE(i.clean_path,i.path) p, c.text, i.source"
            " FROM images i JOIN captions c ON c.image_id=i.id"
            " AND c.model = ANY(?)"
            # live only, and this is not cosmetic: 160 of the 777 hand-labelled
            # subjects sit on the generated sources retired on 2026-09-20 and
            # more on purged sheet cells, so without it 73 of a 300-row draw
            # were paths that no longer exist - and a captioner scored on a
            # hole is scored on nothing.
            " WHERE i.state='live' ORDER BY i.id",
            (["gt-corpus"] if source == "corpus" else ["gt-opus", "gt-human"],)).fetchall()
        rng = np.random.default_rng(0)
        rows = [rows[i] for i in rng.permutation(len(rows))[:n]]
        lab = np.array([r["source"] for r in rows])
        return ([r["id"] for r in rows], [r["p"] for r in rows],
                [r["text"] for r in rows], lab, lab)
    if source.startswith("gt"):
        # every image carrying a ground-truth caption, whatever put it there:
        # `pad ingest --gt` writes the same 'dataset' caption the pixelgpt
        # sprites already had, so the eval set grows with each labelled source
        # instead of bench needing a branch per corpus. The sample is uniform,
        # so it is dominated by whichever source is largest: `gt:<source>`
        # scores one of them on its own (`gt:knownworld`).
        rows = db.execute(
            "SELECT i.id, COALESCE(i.clean_path, i.path) p, c.text,"
            " COALESCE(s.meta->>'gt_class', s.meta->>'family', '?') cls"
            " FROM images i LEFT JOIN image_side s ON s.image_id = i.id"
            " JOIN captions c ON c.image_id=i.id"
            " AND c.model='dataset' WHERE i.source LIKE ?"
            " AND i.state='live' ORDER BY i.id",
            (source[3:] or "%",)).fetchall()
        rng = np.random.default_rng(0)
        rows = [rows[i] for i in rng.permutation(len(rows))[:n]]
        lab = np.array([r["cls"] for r in rows])
        return ([r["id"] for r in rows], [r["p"] for r in rows],
                [r["text"] for r in rows], lab, lab)
    if source == "lpc":
        # 50k 128x128 four-view characters, each with a unique generated caption
        # naming body, skin, clothing, hair and weapon. The third eval set, and
        # the only one that is not a tiny sprite: a captioner that is good at
        # 24x24 icons and bad at 128px characters shows up as the gap between
        # this and pixelgpt.
        rows = db.execute(
            "SELECT i.id, COALESCE(i.clean_path, i.path) p, s.meta FROM images i"
            " JOIN image_side s ON s.image_id = i.id"
            " WHERE i.source='hf:lpc-4view' AND i.clean_path IS NOT NULL"
            " ORDER BY i.id LIMIT ?", (n,)).fetchall()
        truth = [r["meta"]["text"] for r in rows]
        # the body phrase is the class: "male dark-elf", "female human"
        lab = np.array([(re.search(r"with (\S+ \S+) body", t) or [None, "?"])[1]
                        for t in truth])
        return [r["id"] for r in rows], [r["p"] for r in rows], truth, lab, lab
    rows = db.execute(
        "SELECT i.id, COALESCE(i.clean_path, i.path) p, s.meta, c.text FROM images i"
        " JOIN image_side s ON s.image_id = i.id"
        " JOIN captions c ON c.image_id = i.id AND c.model = 'dataset'"
        " WHERE i.source = ? ORDER BY i.id", (source,)).fetchall()
    rows = [r for r in rows if (r["meta"] or {}).get("split") == split][:n]
    meta = [r["meta"] for r in rows]
    return ([r["id"] for r in rows], [r["p"] for r in rows], [r["text"] for r in rows],
            np.array([m["family"] for m in meta]), np.array([m["category"] for m in meta]))


def retrieval_hits(v, labels, k=10):
    """Per-item (top-1 correct, AP@k) - what retrieval() averages.

    Split out so a challenger's difference can be bootstrapped over *items*:
    two encoders scored on the same sprites are paired, and a mean with no
    interval cannot separate "the same" from "not measured" (CLAUDE.md)."""
    # a model that overflows its dtype returns NaN, and NaN sorts *after* the
    # -inf that excludes an item from its own neighbours - so every item
    # retrieves itself and a broken model scores a perfect 1.000. Say so
    # instead.
    assert np.isfinite(v).all(), "embedder returned NaN/inf - wrong dtype?"
    sim = v @ v.T
    np.fill_diagonal(sim, -np.inf)
    nn = np.argsort(-sim, axis=1)[:, :k]
    hit = labels[nn] == labels[:, None]
    prec = np.cumsum(hit, 1) / np.arange(1, k + 1)
    # mAP over the k retrieved, not over every relevant item in the set: with
    # 133 categories the class sizes here are small and wildly uneven, and
    # normalising by them would score the rare categories as noise.
    ap = (prec * hit).sum(1) / np.maximum(hit.sum(1), 1)
    return hit[:, 0].astype(float), ap


def retrieval(v, labels, k=10):
    """(top-1 accuracy, mAP@k) of each vector's neighbours, itself excluded."""
    top1, ap = retrieval_hits(v, labels, k)
    return float(top1.mean()), float(ap.mean())


# Words that never carry the subject, so a caption naming a "red sword" still
# scores against the label "sword". Two groups: colour and the domain's own
# filler, plus the meta nouns a label falls back on when the image is a
# picture of a thing rather than the thing ("sword icon", "forest scene").
# Spot-checking the judge against a human read, `game` and `icon` were where it
# over-credited: "a game scene with two characters" was scored a hit on the
# label "pong game".
FILLER = set("of and with a an the in on at is are two three four small large "
             "dark light red blue green yellow purple orange white black brown "
             "grey gray pink gold golden silver pixel art pixelated sprite "
             "icon icons scene screenshot screenshots photo texture artwork "
             "banner advertisement game style view".split())


def subject_words(label):
    """Content words of `label`, or [] when it is all filler.

    A label that reduces to nothing ("game screenshot") does not name a
    subject, and scoring against it would credit any caption containing the
    word `game`. score_subjects() drops those rows instead of guessing."""
    return [w for w in re.findall(r"[a-z]+", label.lower())
            if w not in FILLER and len(w) > 2]


def subject_hit(cand, label, budget=None):
    """Does `cand` name the subject `label`? Any content word counts.

    Deliberately not a cosine. score_captions() judges by embedding both
    captions with Qwen3-Embedding-0.6B (embed.texts) and asking which ground
    truth is nearest - a general text embedder that has never seen this domain,
    and it put florence2 above qwen3-vl where a blind human read had
    7-right/12-wrong against 11/4. Whatever it is measuring, it is not this.

    `budget` truncates the candidate to its first N words. Without it the
    metric rewards length: florence2 averages 89 words against qwen3-vl's 22,
    and a long enough caption names the subject by accident. Unbudgeted the two
    tie at 0.48; at 12 words it is 0.389 to 0.299.
    """
    ws = re.findall(r"[a-z0-9]+", (cand or "").lower())
    c = " " + " ".join(ws[:budget] if budget else ws) + " "
    return any(f" {f} " in c for w in subject_words(label)
               for f in (w, w + "s", w.rstrip("s"), w + "es"))


def content_words(text, budget=None):
    ws = re.findall(r"[a-z]+", (text or "").lower())
    return {w for w in (ws[:budget] if budget else ws)
            if w not in FILLER and len(w) > 2}


def agreement(cand, others, budget=BUDGET):
    """How many of `others` name something `cand` also names.

    A free trust signal, and the strongest one measured here: on the
    hand-labelled subjects qwen3-vl is right 0.544 of the time when both
    florence2 and joycaption share a content word with it, 0.389 overall, and
    0.226 when florence2 does not (docs/measured/captioners.md § 2e). Independence is what
    buys it - wd-tagger agreement is worth as much as florence2's despite
    wd-tagger scoring 0.129 on its own.

    `cand` is read to `budget` words because that is where its subject is;
    `others` are read whole, since the question is only whether they mention it.
    """
    c = content_words(cand, budget)
    return sum(bool(c & content_words(o)) for o in others)


def tag_precision(db, top=12):
    """Per-tag human precision for wd-tagger, from /label's tag chips.

    Entry 12's yardstick without the re-tag it asks for. The stage stores tag
    *names* and drops the confidences, so nothing downstream can filter by
    them; re-running to keep them is ~3h of card. This measures the thing that
    threshold was wanted for directly - of the tags it puts on an image, how
    many a person says belong - and it costs nothing, because the tags are
    already on screen next to the image while the subject is being judged.

    Returns overall first, then the `top` most-judged tags.
    """
    rows = db.execute(
        "SELECT substr(model, 5) tag, count(*) n, count(*) FILTER (WHERE ok) k"
        " FROM verdicts"
        " WHERE model LIKE 'tag:%' GROUP BY 1 ORDER BY 2 DESC").fetchall()
    n = sum(r["n"] for r in rows)
    out = [{"tag": "(all tags)", "n": n,
            "prec": (sum(r["k"] for r in rows) / n) if n else None}]
    return out + [{"tag": r["tag"], "n": r["n"], "prec": r["k"] / r["n"]}
                  for r in rows[:top]]


def score_subjects(cands, truth, budget=None):
    """Fraction of captions naming their subject, over the labels that have one."""
    hits = [subject_hit(c, t, budget) for c, t in zip(cands, truth)
            if subject_words(t)]
    return float(np.mean(hits)) if hits else float("nan")


# The lexical hit above agrees with a person on 0.583 of 115 verdicts and
# scores wd-tagger 0.263 for writing `1girl` where the label says "woman". This
# prompt agrees on 0.791 and holds the lexical false-positive floor (0.047
# against 0.042 on another image's `merged` caption). Naming the subject
# *before* comparing is what does it: asked only "is it the same thing", the
# model said yes to 25-39% of shuffled pairs ("Pikachu" for "dragon artwork"),
# and with stricter rules alone still 15.5% (§ 14hs). It also asks every text
# for one main thing, so a twelve-noun list no longer gets twelve guesses.
JUDGE = ('A description of a picture reads: "{text}"\n\n'
         'Someone else looked at the same picture and wrote down its subject: "{label}"\n\n'
         "First write, in a few words, the main thing the description names (`names`). "
         "Then say whether that is the subject the other person wrote (`ok`).\n"
         "Answer yes when they are the same thing under another name, or closely "
         "related names for it (rat / mouse, wizard / mage, rider on a horse / mounted "
         "lancer, sword / dagger). Answer no when the description names a different "
         "thing (a bird for a dragon, a robot for a man), and no when all it shares with "
         "the subject is a word that fits most pictures (character, figure, creature, "
         "person, object, item, scene, image, game), a body part, a colour or the style.")
JUDGE_SCHEMA = {"type": "object", "required": ["names", "ok"],
                "properties": {"names": {"type": "string"}, "ok": {"type": "boolean"}}}
# keyed by the pair, so a second method scored on the same set pays only for
# its own texts: 296 calls/min at 90% of the card is 22 minutes for five
# methods on the corpus set and nothing on a re-run
JUDGE_CACHE = "scratchpad/subject-judge.json"
# The 8B, by name: the pipeline's `qwen3-vl` became the 4B on 2026-10-16
# (§ 14ja), and every judged number in docs/measured and the cache above were
# read by the 8B, so a judge that followed the stage would move the ruler
JUDGE_MODEL = "qwen3-vl-8b"


def judge(pairs):
    """[(text, label)] -> [bool]: does `text` name the subject `label`?

    Needs the llama-swap endpoint, so the card: stop the pipeline first."""
    import json

    from . import attrs
    seen = json.load(open(JUDGE_CACHE)) if os.path.exists(JUDGE_CACHE) else {}
    key = lambda t, l: f"{l}\x1f{t}"  # noqa: E731
    todo = sorted({(t, l) for t, l in pairs if key(t, l) not in seen})

    def one(tl):
        return attrs.ask(JUDGE.format(text=tl[0][:600], label=tl[1].replace(";", " or")),
                         JUDGE_MODEL, schema=JUDGE_SCHEMA, max_tokens=60)["ok"]
    for k, (tl, ok) in enumerate(zip(todo, util.tmap(one, todo, workers=attrs.PARALLEL)), 1):
        seen[key(*tl)] = bool(ok)
        if k % 500 == 0 or k == len(todo):
            print(f"  judge {k}/{len(todo)}", flush=True)
            with open(JUDGE_CACHE + ".tmp", "w") as f:
                json.dump(seen, f)
            os.replace(JUDGE_CACHE + ".tmp", JUDGE_CACHE)
    judge.calls += len(todo)
    return [seen[key(t, l)] for t, l in pairs]


judge.calls = 0


def judge_rate(smi):
    """The judge's own rate with the card beside it; nothing on a cached run."""
    if not judge.calls or not smi.get("samples"):
        return f"{judge.calls} judge calls (the rest cached)"
    return (f"{judge.calls} judge calls in {smi['seconds']:.0f}s ="
            f" {judge.calls / smi['seconds'] * 60:.0f}/min"
            f" | card {smi['util']:.0f}% util, {smi['watts']:.0f}W")


def judged(cands, truth, ref="merged", floor_n=300, seed=0, judge=None):
    """The table two caption methods are compared on: one dict per name in
    `cands` ({name: [text per row]}), every text read to BUDGET words.

    `subj` is the judge's rate with its exact interval and `lex` the lexical
    hit beside it. `floor` is the judge on the *next row's* text, over the
    first `floor_n` rows: what a caption written for another picture scores,
    which is the judge's leniency plus the chance two pictures share a subject
    ("girl"), and the number any rate has to be read above. `diff` is
    name - ref on the rows both have a text for, with a paired bootstrap
    interval - its half-width is the smallest difference this set can see, so
    a tie is only a tie to within that.
    """
    judge = judge or globals()["judge"]
    keep = [k for k, t in enumerate(truth) if subject_words(t)]
    lab = [truth[k] for k in keep]
    text = {m: [" ".join((c[k] or "").split()[:BUDGET]) for k in keep] for m, c in cands.items()}
    nxt = {m: t[1:] + t[:1] for m, t in text.items()}
    pairs = [(t, l) for m in text for t, l in zip(text[m], lab) if t]
    pairs += [(t, l) for m in nxt for t, l in zip(nxt[m][:floor_n], lab) if t]
    ans = dict(zip(pairs, judge(pairs)))
    hit = {m: np.array([float(ans[t, l]) if t else np.nan for t, l in zip(text[m], lab)])
           for m in text}
    rng = np.random.default_rng(seed)
    for m in text:
        ok = ~np.isnan(hit[m])
        fl = [ans[t, l] for t, l in zip(nxt[m][:floor_n], lab) if t]
        row = {"name": m, "n": int(ok.sum()), "cov": float(ok.mean()),
               "subj": float(np.nanmean(hit[m])) if ok.any() else float("nan"),
               "ci": util.ci(int(np.nansum(hit[m])), int(ok.sum())),
               "lex": float(np.mean([subject_hit(t, l) for t, l in zip(text[m], lab) if t] or [np.nan])),
               "floor": float(np.mean(fl)) if fl else float("nan"), "floor_n": len(fl)}
        if ref in hit and m != ref:
            d = (hit[m] - hit[ref])[ok & ~np.isnan(hit[ref])]
            if len(d):
                bs = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
                row.update(diff=float(d.mean()), diff_n=len(d),
                           diff_ci=tuple(float(x) for x in np.percentile(bs, [2.5, 97.5])))
        yield row


def judged_line(r):
    s = (f"{r['name']:18}{r['n']:>5}{r['cov']:>6.2f}{r['subj']:>7.3f}"
         f" [{r['ci'][0] or 0:.3f}, {r['ci'][1] or 0:.3f}]{r['lex']:>7.3f}{r['floor']:>7.3f}")
    if "diff" in r:
        s += f"   {r['diff']:+.3f} [{r['diff_ci'][0]:+.3f}, {r['diff_ci'][1]:+.3f}] n={r['diff_n']}"
    return s


JUDGED_HEAD = (f"{'text':18}{'n':>5}{'cov':>6}{'subj':>7} {'[95%]':^14}{'lex':>7}{'floor':>7}"
               "   text - ref on shared rows [95%]")


def compare(db, models, n=EVAL_N, source="opus", ref="merged"):
    """judged() over stored captions. Like by_source(), it captions nothing."""
    ids, _, truth, _, _ = evalset(db, n, source=source)
    cands = {m: dict(db.execute("SELECT image_id, text FROM captions WHERE model=?"
                                " AND image_id = ANY(?)", (m, list(ids)))) for m in models}
    return judged({m: [g.get(i, "") for i in ids] for m, g in cands.items()}, truth, ref)


def verdicts(db, source=None):
    """Per-model human accuracy from the `verdicts` table, with an exact CI.

    The direct reading of what score_subjects() estimates: a person looked at
    the image and said whether that caption names its subject. No proxy label,
    no word matching, and no length effect - the 12-word BUDGET exists only
    because an 89-word caption names the subject by accident, and a human
    reading it is not fooled that way.

    It scores only the models that were on screen, so a new captioner still
    needs the written subjects (`evalset(..., 'opus')`). Both grow from the
    same clicks in `pad browse`'s /label view.
    """
    rows = db.execute(
        "SELECT v.model, count(*) n, count(*) FILTER (WHERE v.ok) k FROM verdicts v"
        + (" JOIN images i ON i.id=v.image_id AND i.source=?" if source else "")
        # `is_pixel_art` is a class, not a caption; `tag:%` is one wd-tagger
        # tag rather than its whole line, and `dupe:%` is about a *pair* of
        # images. Pooling any of them in would report their precision under the
        # name of a captioner's subject accuracy.
        + " WHERE v.model NOT IN ('is_pixel_art') AND v.model NOT LIKE 'tag:%'"
        + " AND v.model NOT LIKE 'dupe:%'"
        + " GROUP BY 1 ORDER BY 3 DESC",
        (source,) if source else ()).fetchall()
    # The exact binomial interval, not Wald: Wald's half-width is *identically
    # zero* at 0 and at 1, so `qwen3-vl-noun` reported 0.000 +/- 0.000 off three
    # cards and read as the most precisely measured captioner on the page. The
    # half-width is kept as the return shape because it is what the tally prints
    # and what entry 14's bar (+/-0.022) is stated in; it is only symmetric now
    # by construction, which near the ends is the honest direction to err.
    out = []
    for r in rows:
        n, k = r["n"], r["k"] or 0
        lo, hi = util.ci(k, n)
        out.append((r["model"], k / n, (hi - lo) / 2, n))
    return out


def score_captions(cands, truth, family):
    """(R@1, family accuracy) of candidate captions against the ground truth."""
    n = len(cands)
    truth = np.asarray(truth)
    v = embed.texts([c or "" for c in cands] + list(truth))
    sim = v[:n] @ v[n:].T
    best = sim.argmax(1)
    # matched on the ground-truth *text*, not its index: eighteen sprites in the
    # asset set are all truthfully captioned "face", and picking the wrong one
    # of them is not a mistake.
    return float((truth[best] == truth).mean()), float((family[best] == family).mean())


def _score(cands, truth, fam, coverage, cosine):
    """The subject metric always; the cosine one only when asked for.

    score_captions() loads Qwen3-Embedding-0.6B, ~1GB of VRAM on a card that one
    captioner already fills - so the default `pad bench caption` used to OOM
    against any running caption job. It is also the ruler § 2c replaced, so
    paying for it by default is paying for the wrong answer.
    """
    return ((score_captions(cands, truth, fam) if cosine else ()) +
            (coverage, score_subjects(cands, truth),
             score_subjects(cands, truth, BUDGET)))


def by_source(db, models, n=EVAL_N, source="opus"):
    """subj@12 per source, which is entry 0's yardstick and not the pooled one.

    The pooled score hides the shape of the answer: qwen3-vl is +0.43 on
    `hf:lpc-4view` and -0.05 on `searx:things`, and averaging those says to
    recaption a slice where the model is worse. Reads stored captions only -
    unlike captioners(), it will not caption what is missing, so `coverage`
    is reported per source and a low one is a reason to distrust the row.
    """
    ids, _, truth, lab, _ = evalset(db, n, source=source)
    got = {m: dict(db.execute(
        "SELECT image_id, text FROM captions WHERE model=?"
        " AND image_id = ANY(?)", (m, list(ids)))) for m in models}
    idx = collections.defaultdict(list)
    for k, s in enumerate(lab):
        idx[s].append(k)
    for src, ks in sorted(idx.items(), key=lambda kv: -len(kv[1])):
        cands = {m: [got[m].get(ids[k], "") for k in ks] for m in models}
        tr = [truth[k] for k in ks]
        yield src, len(ks), [x for m in models for x in
                             (score_subjects(cands[m], tr, BUDGET),
                              sum(map(bool, cands[m])) / len(ks))]


def embedders(db, names, n=EVAL_N, k=10, source="pixelgpt"):
    _, paths, _, fam, cat = evalset(db, n, source=source)
    vs = {}
    for name in names:
        vs[name] = embed.images(paths, model_name=name)
        yield name, retrieval(vs[name], cat, k) + retrieval(vs[name], fam, k)
    # every combination, not just the full stack: on this corpus the best pair
    # beat the triple, and a model that helps one partner can hurt another.
    for r in range(2, len(names) + 1):
        for combo in itertools.combinations(names, r):
            # concatenated unit vectors scaled by 1/sqrt(n): the cosine of the
            # stack is then the plain mean of the models' cosines.
            v = np.hstack([vs[c] for c in combo]) / np.sqrt(r)
            yield "+".join(combo), retrieval(v, cat, k) + retrieval(v, fam, k)


def captioners(db, models, n=EVAL_N, source="pixelgpt", cosine=False):
    """Caption the eval set with each model (resumable: reuses stored captions).

    A directory eval set has no rows in the db, so its images are captioned in
    memory and nothing is stored - it is small on purpose.
    """
    from . import caption
    ids, paths, truth, fam, _ = evalset(db, n, source=source)
    if ids is None:
        for m in models:
            got = list(caption.BACKENDS[m](
                x for x in map(caption.prepare, paths) if x is not None))
            yield m, _score(got, truth, fam, 1.0, cosine)
        return
    where = f"id IN ({','.join(map(str, ids))})"
    for m in models:
        if m in caption.BACKENDS:
            for _ in caption.run(db, m, where=where):
                pass
        elif m == "merged":   # the whole ensemble, scored end to end
            from . import attrs
            for _ in attrs.run(db, where=where, redo=True, blind=True):
                pass
        got = dict(db.execute(
            "SELECT image_id, text FROM captions WHERE model=?"
            " AND image_id = ANY(?)", (m, list(ids))))
        cands = [got.get(i, "") for i in ids]
        yield m, _score(cands, truth, fam, sum(map(bool, cands)) / len(ids), cosine)

